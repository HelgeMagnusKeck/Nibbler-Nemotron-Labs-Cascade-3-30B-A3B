// grammar_cross_tests.cpp - the grammar engine (src/grammar/gbnf.h) against the reference recognizer (gbnf_oracle.h),
// two parts written apart, on the grammars the server writes: the response_format grammar of every schema in schemas/,
// any JSON value and any object, and the tool grammars of tool_set.h. Paths of real token ids, picked from fill() or
// tokenized from the oracle's own sentences: at every state the engine allows exactly the ids whose bytes keep the
// text a viable prefix for the oracle (all 248,320 ids compared), and a path that reaches done() matches the oracle and
// holds to its schema (schema_check.h), or for tool calls is read back by chat::Parser with arguments valid by the
// strict tools' schemas. Then what each grammar costs: writing, compiling, the Program's bytes, fill times (README.md's
// targets: compile < 100 ms, fill median < 50 us, p99 < 0.5 ms; misses are reported, not failed).
// Usage: grammar_cross_tests [model folder] [--paths N] [--seconds S] [--only NAME] (default: NIBBLER_MODEL_DIR).
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "src/chat/call_names.h"
#include "src/chat/parser.h"
#include "src/grammar/gbnf.h"
#include "src/grammar/gbnf_state.h"
#include "src/grammar/json_schema.h"
#include "src/grammar/tool_calls.h"
#include "src/json/json.h"
#include "src/model/devdirs.h"
#include "src/text/tokenizer.h"
#include "tests/grammar/gbnf_oracle.h"
#include "tests/grammar/schema_check.h"
#include "tests/grammar/tool_set.h"

#ifndef FP4_REPO_DIR
#error FP4_REPO_DIR must be set by CMake
#endif

namespace {

using namespace fp4;
using grammar::kMaskWords;
using grammar::kVocab;
using grammar::oracle::kToken;

constexpr int32_t kOpen = 248058, kEnd = 248046;
constexpr int kMaxSteps = 400;   // tokens per path at most

// A tool whose strings carry the guard against </parameter> and </function> (README.md "Tool calls"): a pattern with
// '<' and '>', a short maxLength, a minLength loop, short JSON strings in an array; a strict tool of one string of
// up to 40 characters (once a lattice of counted characters and tag states); and long guarded strings, state loops
// over the tag states: raw text of up to 300 characters, a pattern whose last copies are peeled off the count (a tag
// begun that what follows would complete), a repeated group with '<' in it, and JSON strings in an array.
constexpr const char* kGuarded = R"(,
 {"type": "function", "function": {"name": "guarded", "strict": true, "parameters": {"type": "object",
   "properties": {"tag": {"type": "string", "pattern": "^<[a-z/]{1,12}>$"},
                  "short": {"type": "string", "maxLength": 8},
                  "code": {"type": "string", "minLength": 2},
                  "lines": {"type": "array", "items": {"type": "string", "maxLength": 6}, "maxItems": 2}},
   "required": ["tag", "short", "code", "lines"], "additionalProperties": false}}},
 {"type": "function", "function": {"name": "short40", "strict": true, "parameters": {"type": "object",
   "properties": {"x": {"type": "string", "maxLength": 40}}, "required": ["x"], "additionalProperties": false}}},
 {"type": "function", "function": {"name": "long_tags", "strict": true, "parameters": {"type": "object",
   "properties": {"body": {"type": "string", "maxLength": 300},
                  "tail": {"type": "string", "pattern": "^.{0,30}parameter>$"},
                  "html": {"type": "string", "pattern": "^(<[a-z/]{1,11}>|[a-z ]){4,60}$"},
                  "notes": {"type": "array", "items": {"type": "string", "minLength": 3, "maxLength": 120}, "maxItems": 3}},
   "required": ["body", "tail", "html", "notes"], "additionalProperties": false}}}
)";

std::atomic<long long> g_checks{0}, g_failed{0};
std::mutex g_print;

bool check(bool ok) {
    g_checks.fetch_add(1, std::memory_order_relaxed);
    return ok;
}

void fail(const std::string& what) {
    if (g_failed.fetch_add(1) < 60) {
        std::lock_guard lock(g_print);
        std::printf("  FAIL %s\n", what.c_str());
    }
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string read_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Bytes for a message: printable ASCII as it is, the rest escaped; the last n characters.
std::string show(std::string_view s, size_t n = 100) {
    std::string t;
    for (const char ch : s) {
        const auto c = static_cast<unsigned char>(ch);
        if (c == '\n') {
            t += "\\n";
        } else if (c < 0x20 || c >= 0x7F) {
            char b[8];
            std::snprintf(b, sizeof b, "\\x%02X", c);
            t += b;
        } else {
            t += ch;
        }
    }
    return t.size() > n ? "..." + t.substr(t.size() - n) : t;
}

struct Parsed {
    std::string text;
    json::Document doc;
    bool parse(std::string t) {
        text = std::move(t);
        return doc.parse(text);
    }
};

struct Env {
    text::Tokenizer tok;
    std::unique_ptr<chat::TokenIndex> index;
    std::vector<int32_t> all;   // every TokenIndex position, in order
    std::vector<uint32_t> short_ids, closing_ids;   // bits: special or at most 2 bytes; special or a closing character
    json::Document tools_doc;
    std::vector<grammar::ToolSpec> grammar_tools;   // every tool of tool_set.h and kGuarded's
    std::vector<chat::ToolSpec> chat_tools;
};

struct Times {
    std::vector<double> us;
    void add(double v) { us.push_back(v); }
    double at(double q) {
        if (us.empty()) return 0;
        std::sort(us.begin(), us.end());
        return us[std::min(us.size() - 1, static_cast<size_t>(q * static_cast<double>(us.size())))];
    }
};

struct Case {
    std::string name;
    enum Kind : uint8_t { answer, json, calls } kind = answer;
    std::string gbnf;
    double write_ms = 0;
    const json::Value* schema = nullptr;   // the schema a finished answer must hold to (with strict)
    bool strict = true, object_only = false;
    bool body = false;   // the text after <tool_call>: one call's body (tool_call_rules)
    std::shared_ptr<const grammar::Program> prog;
    grammar::CompileStats first, best;
    grammar::oracle::Grammar oracle;
    Times warm, cold;
    int speed_states = 0;
    double worst_us = 0;      // the slowest fill on a request's own State, and the text before it
    std::string worst_text;
    // the cross-check
    std::atomic<long long> paths{0}, guided{0}, states{0}, ids{0}, done{0}, mismatches{0}, batch{0}, skipped{0}, cut{0};
    std::atomic<long long> us{0}, state_us_max{0};   // time in the paths; the slowest state (both masks)
};

// ---- the oracle's view of a state: which ids keep the text viable ----

// Walks the tokens at `pos` (TokenIndex positions, sorted by bytes, all sharing their first d bytes, which the chart
// holds and finds viable) and sets the bit of every viable one. Tokens with a common prefix share its pushes.
void oracle_walk(const chat::TokenIndex& index, std::span<const int32_t> pos, size_t d, grammar::oracle::Chart& chart,
                 std::vector<uint32_t>& viable) {
    size_t i = 0;
    for (; i < pos.size() && index.bytes(pos[i]).size() == d; ++i) {
        const int32_t id = index.id(pos[i]);
        viable[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
    }
    while (i < pos.size()) {
        const auto b = static_cast<uint8_t>(index.bytes(pos[i])[d]);
        size_t j = i + 1;
        while (j < pos.size() && static_cast<uint8_t>(index.bytes(pos[j])[d]) == b) ++j;
        if (chart.push(b)) oracle_walk(index, pos.subspan(i, j - i), d + 1, chart, viable);
        chart.pop();
        i = j;
    }
}

// The oracle's mask after the chart's text: base tokens through the walk, special tokens one by one.
void oracle_mask(const Env& env, grammar::oracle::Chart& chart, std::vector<uint32_t>& viable) {
    std::fill(viable.begin(), viable.end(), 0u);
    oracle_walk(*env.index, env.all, 0, chart, viable);
    for (int32_t id = env.tok.base_tokens(); id < kVocab; ++id) {
        if (chart.push(kToken + id)) viable[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
        chart.pop();
    }
}

bool has(const std::vector<uint32_t>& bits, int32_t id) { return (bits[static_cast<size_t>(id) >> 5] >> (id & 31)) & 1u; }

void append_symbols(const text::Tokenizer& tok, int32_t id, std::vector<int32_t>& syms) {
    if (id >= tok.base_tokens()) {
        syms.push_back(kToken + id);
        return;
    }
    for (const char c : tok.token_bytes(id)) syms.push_back(static_cast<uint8_t>(c));
}

std::string syms_text(std::span<const int32_t> syms) { return grammar::oracle::text(syms); }

// Symbols to token ids: text runs tokenized as the model's tokenizer splits them, token markers as they are.
std::vector<int32_t> to_tokens(const text::Tokenizer& tok, std::span<const int32_t> syms) {
    std::vector<int32_t> out;
    std::string run;
    for (const int32_t s : syms) {
        if (s < kToken) {
            run += static_cast<char>(s);
            continue;
        }
        if (!run.empty()) tok.encode(run, out);
        run.clear();
        out.push_back(s - kToken);
    }
    if (!run.empty()) tok.encode(run, out);
    return out;
}

// A random allowed id: any, a short one (at most 2 bytes, or special), or one with a character that closes or
// separates (quotes, brackets, '<', '>', line breaks), so that strings end and paths reach done().
int32_t pick(const Env& env, const std::vector<uint32_t>& allowed, std::mt19937_64& rng) {
    const int mode = static_cast<int>(rng() % 10);
    const uint32_t* cat = mode < 4 ? nullptr : mode < 7 ? env.short_ids.data() : env.closing_ids.data();
    for (int attempt = 0; attempt < 2; ++attempt, cat = nullptr) {
        uint64_t total = 0;
        for (size_t w = 0; w < static_cast<size_t>(kMaskWords); ++w)
            total += static_cast<uint64_t>(std::popcount(allowed[w] & (cat ? cat[w] : ~0u)));
        if (total == 0) continue;
        uint64_t k = rng() % total;
        for (size_t w = 0; w < static_cast<size_t>(kMaskWords); ++w) {
            uint32_t bits = allowed[w] & (cat ? cat[w] : ~0u);
            const auto c = static_cast<uint64_t>(std::popcount(bits));
            if (k >= c) {
                k -= c;
                continue;
            }
            for (; k > 0; --k) bits &= bits - 1;
            return static_cast<int32_t>(w * 32 + static_cast<size_t>(std::countr_zero(bits)));
        }
    }
    return -1;
}

// The engine's allowed ids as bits, with list_cap chosen at random so both of fill's forms are seen; checks the
// contract (ascending list of at most cap ids, else a mask of more than cap).
int engine_mask(grammar::State& st, std::vector<uint32_t>& bits, std::vector<int32_t>& list, std::mt19937_64& rng,
                const std::string& where) {
    static constexpr int kCaps[] = {-1, 16, 2048, kVocab};
    const int cap = kCaps[rng() % 4];
    const int n = st.fill(bits, list, cap);
    if (n < 0) {
        long long count = 0;
        for (const uint32_t w : bits) count += std::popcount(w);
        if (!check(count > cap)) fail(where + ": fill wrote a mask of " + std::to_string(count) + " ids for cap " + std::to_string(cap));
        return static_cast<int>(count);
    }
    std::fill(bits.begin(), bits.end(), 0u);
    bool sorted = (n <= cap || n == 0) && static_cast<int>(list.size()) == n;   // 0 only once done(), any cap
    for (int i = 0; i < n && sorted; ++i) {
        const int32_t id = list[static_cast<size_t>(i)];
        sorted = id >= 0 && id < kVocab && (i == 0 || list[static_cast<size_t>(i) - 1] < id);
        if (sorted) bits[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
    }
    if (!check(sorted)) fail(where + ": fill's list is not " + std::to_string(n) + " ascending ids within cap " + std::to_string(cap));
    return n;
}

// The finished text of a path (c): the oracle's whole match, then its meaning.
void check_final(const Env& env, Case& c, std::span<const int32_t> syms, std::span<const int32_t> ids, const std::string& where) {
    if (!check(c.oracle.match(syms))) fail(where + ": done() but the oracle does not match the whole text: " + show(syms_text(syms), 300));
    if (c.kind == Case::calls) {
        // read back as the server reads a reply
        chat::Parser p(env.tok);
        p.reset(false, env.chat_tools);
        std::vector<chat::Event> ev;
        std::vector<int32_t> reply;
        if (c.body) reply.push_back(kOpen);
        reply.insert(reply.end(), ids.begin(), ids.end());
        if (c.body) reply.push_back(kEnd);
        int calls = 0, good = 0, opens = 0;
        std::string why;
        for (const int32_t id : reply) opens += id == kOpen;
        for (const int32_t id : reply) {
            const bool ended = p.push(id, ev);
            for (const chat::Event& e : ev) {
                if (e.kind != chat::EventKind::tool_end) continue;
                ++calls;
                const grammar::ToolSpec* spec = nullptr;
                for (const grammar::ToolSpec& t : env.grammar_tools)
                    if (t.name == e.name) spec = &t;
                bool ok = e.complete && spec != nullptr;
                if (ok && spec->strict && spec->parameters) {
                    grammar::check::Node n;
                    std::string w;
                    ok = grammar::check::read_json(e.text, n) && grammar::check::validate(*spec->parameters, *spec->parameters, n, w);
                    if (!ok) why = std::string(e.name) + " " + w + " " + show(e.text, 200);
                } else if (!ok) {
                    why = "call " + std::string(e.name) + (e.complete ? " not offered" : " not complete");
                }
                good += ok;
            }
            if (ended) break;
        }
        if (!check(calls == opens && good == calls))
            fail(where + ": " + std::to_string(opens) + " calls written, " + std::to_string(calls) + " read, " +
                 std::to_string(good) + " valid " + why + ": " + show(syms_text(syms), 300));
        return;
    }
    // one JSON value between white space, then <|im_end|>
    std::string text = syms_text(syms.first(syms.size() - 1));
    const size_t a = text.find_first_not_of(" \t\n"), b = text.find_last_not_of(" \t\n");
    text = a == std::string::npos ? std::string() : text.substr(a, b - a + 1);
    grammar::check::Node n;
    json::Document d;
    std::string why;
    bool ok = d.parse(text) && grammar::check::read_json(text, n);
    if (ok && c.object_only && n.kind != grammar::check::Node::object) {
        ok = false;
        why = "not an object";
    }
    if (ok && c.schema && c.strict) ok = grammar::check::validate(*c.schema, *c.schema, n, why);
    if (!check(ok)) fail(where + ": the finished answer is not valid: " + why + ": " + show(text, 300));
}

// One path through a case's grammar, checked at every state. guided: the tokens of an oracle sentence.
void run_path(const Env& env, Case& c, int path, double deadline, std::vector<uint32_t>& eng, std::vector<uint32_t>& orc) {
    std::mt19937_64 rng(0x9E3779B97F4A7C15ull * static_cast<uint64_t>(path + 1) + std::hash<std::string>{}(c.name));
    const bool guided = path % 3 == 0;
    std::vector<int32_t> plan;
    if (guided) {
        grammar::oracle::Grammar::GenOptions o;
        o.max_len = 300;
        o.bmp_only = sizeof(wchar_t) == 2;   // std::wregex (schema_check's patterns) on Windows is UTF-16
        plan = to_tokens(env.tok, c.oracle.generate(rng, o));
        c.guided.fetch_add(1, std::memory_order_relaxed);
    }
    const std::string label = c.name + " path " + std::to_string(path);
    const double t_path = now_ms();
    std::unique_ptr<grammar::State> st = c.prog->start();
    grammar::oracle::Chart chart(c.oracle);
    std::vector<int32_t> syms, ids, list;
    long long states = 0, compared = 0, batch = 0, mism = 0;
    for (int step = 0; step <= kMaxSteps; ++step) {
        const std::string where = label + " step " + std::to_string(step);
        const double t_state = now_ms();
        const int n = engine_mask(*st, eng, list, rng, where);
        // (a) and (b): the engine's mask against the oracle's over every id
        oracle_mask(env, chart, orc);
        ++states;
        compared += kVocab;
        int shown = 0;
        for (size_t w = 0; w < static_cast<size_t>(kMaskWords); ++w) {
            const uint32_t diff = eng[w] ^ orc[w];
            if (diff == 0) continue;
            for (uint32_t bits = diff; bits != 0; bits &= bits - 1) {
                const auto id = static_cast<int32_t>(w * 32 + static_cast<size_t>(std::countr_zero(bits)));
                ++mism;
                if (shown++ < 3)
                    fail(where + ": id " + std::to_string(id) + " \"" + show(env.tok.token_bytes(id), 40) + "\" " +
                         (has(eng, id) ? "allowed by the engine, not viable for the oracle" : "viable for the oracle, refused by the engine") +
                         " after \"" + show(syms_text(syms)) + "\"");
            }
        }
        g_checks.fetch_add(1, std::memory_order_relaxed);
        const auto state_us = static_cast<long long>((now_ms() - t_state) * 1000);
        for (long long m = c.state_us_max.load(); state_us > m && !c.state_us_max.compare_exchange_weak(m, state_us);) {
        }
        if (!check(st->done() == chart.complete()))
            fail(where + ": done() " + std::to_string(st->done()) + ", the oracle's match " + std::to_string(chart.complete()));
        // the chart against the oracle's own whole-text recognizer, now and then
        if (step % 16 == 0) {
            ++batch;
            if (!check(chart.viable() == c.oracle.prefix(syms) && chart.complete() == c.oracle.match(syms)))
                fail(where + ": the oracle's chart and its whole-text run disagree after \"" + show(syms_text(syms)) + "\"");
        }
        if (st->done()) {
            if (!check(n == 0)) fail(where + ": done() but fill allows " + std::to_string(n) + " ids");
            check_final(env, c, syms, ids, label);
            c.done.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        if (!check(n > 0)) {
            fail(where + ": fill allows nothing before done() after \"" + show(syms_text(syms)) + "\"");
            break;
        }
        if (now_ms() > deadline) {   // out of time: the path ends here, its states checked
            c.cut.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        if (step == kMaxSteps || (guided && static_cast<size_t>(step) >= plan.size())) {
            if (guided) fail(where + ": the oracle's sentence ran out before done()");
            break;
        }
        const int32_t id = guided ? plan[static_cast<size_t>(step)] : pick(env, eng, rng);
        if (guided && !check(has(eng, id))) {
            fail(where + ": the oracle's sentence goes on with id " + std::to_string(id) + " \"" + show(env.tok.token_bytes(id), 40) +
                 "\", which fill refuses, after \"" + show(syms_text(syms)) + "\"");
            break;
        }
        if (!check(id >= 0 && st->accept(id))) {
            fail(where + ": accept refused id " + std::to_string(id) + ", which fill allowed");
            break;
        }
        const size_t had = syms.size();
        append_symbols(env.tok, id, syms);
        ids.push_back(id);
        for (size_t k = had; k < syms.size(); ++k) chart.push(syms[k]);
    }
    c.us.fetch_add(static_cast<long long>((now_ms() - t_path) * 1000), std::memory_order_relaxed);
    c.paths.fetch_add(1, std::memory_order_relaxed);
    c.states.fetch_add(states, std::memory_order_relaxed);
    c.ids.fetch_add(compared, std::memory_order_relaxed);
    c.batch.fetch_add(batch, std::memory_order_relaxed);
    c.mismatches.fetch_add(mism, std::memory_order_relaxed);
}

// ---- the cost of each grammar ----

void speed(const Env& env, Case& c) {
    std::mt19937_64 rng(77);
    std::vector<uint32_t> bits(static_cast<size_t>(kMaskWords));
    std::vector<int32_t> list, path;
    for (int p = 0; p < 12; ++p) {
        std::unique_ptr<grammar::State> st = c.prog->start();
        path.clear();
        for (int step = 0; step < 120; ++step) {
            // the fill a request pays on its own State (the last fills are cached by configuration set)
            double t0 = now_ms();
            const int n = st->fill(bits, list, 2048);
            const double us = (now_ms() - t0) * 1000;
            c.warm.add(us);
            if (us > c.worst_us) {
                c.worst_us = us;
                c.worst_text.clear();
                env.tok.decode(path, c.worst_text);
            }
            // a fresh State at the same place: no cache, best of 2
            if (step % 4 == 0) {
                double best = 1e30;
                for (int rep = 0; rep < 2; ++rep) {
                    std::unique_ptr<grammar::State> f = c.prog->start();
                    for (const int32_t id : path) f->accept(id);
                    t0 = now_ms();
                    f->fill(bits, list, 2048);
                    best = std::min(best, (now_ms() - t0) * 1000);
                }
                c.cold.add(best);
            }
            ++c.speed_states;
            if (n == 0 || st->done()) break;
            if (n > 0) {
                std::fill(bits.begin(), bits.end(), 0u);
                for (const int32_t id : list) bits[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
            }
            const int32_t id = pick(env, bits, rng);
            if (id < 0 || !st->accept(id)) break;
            path.push_back(id);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string model = model::dev_model_dir();
    int paths = 6;
    double seconds = 45;
    std::string only;
    for (int a = 1; a < argc; ++a) {
        const std::string_view s = argv[a];
        if (s == "--paths" && a + 1 < argc) paths = std::atoi(argv[++a]);
        else if (s == "--seconds" && a + 1 < argc) seconds = std::atof(argv[++a]);
        else if (s == "--only" && a + 1 < argc) only = argv[++a];
        else model = argv[a];
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const double t_start = now_ms();
    Env env;
    std::string err;
    if (!env.tok.load(model, &err)) {
        std::printf("FAIL load the tokenizer from %s: %s\n(give the model folder as the argument or set NIBBLER_MODEL_DIR)\n",
                    model.c_str(), err.c_str());
        return 1;
    }
    env.index = std::make_unique<chat::TokenIndex>(env.tok);
    env.all.resize(static_cast<size_t>(env.index->size()));
    for (int i = 0; i < env.index->size(); ++i) env.all[static_cast<size_t>(i)] = i;
    {
        const auto t0 = now_ms();
        grammar::compile_gbnf("root ::= \"x\"", *env.index, err);   // builds the vocabulary trie once
        std::printf("tokenizer %s; vocabulary trie %.0f ms\n", model.c_str(), now_ms() - t0);
    }
    // tool_set.h's tools and kGuarded's; "usable": tool_set.h's but the two with long guarded strings (create_event,
    // write_markup), which get grammars of their own and join the rest in "all of tool_set.h"
    const std::string tools_text = std::string(grammar::test::kTools).insert(std::string(grammar::test::kTools).rfind(']'), kGuarded);
    if (!check(env.tools_doc.parse(tools_text))) fail("the tool set does not parse");
    std::vector<grammar::ToolSpec> usable, all_tools;
    for (const json::Value& t : env.tools_doc.root().items()) {
        const json::Value& f = t["function"];
        const grammar::ToolSpec spec{f["name"].as_string(), f.find("parameters"), f["strict"].as_bool()};
        env.grammar_tools.push_back(spec);
        env.chat_tools.push_back({f["name"].as_string(), f});
        if (spec.name == "guarded" || spec.name == "short40" || spec.name == "long_tags") continue;
        all_tools.push_back(spec);
        if (spec.name != "create_event" && spec.name != "write_markup") usable.push_back(spec);
    }
    const grammar::ToolSpec *guarded = nullptr, *short40 = nullptr, *long_tags = nullptr;
    for (const grammar::ToolSpec& t : env.grammar_tools) {
        if (t.name == "guarded") guarded = &t;
        if (t.name == "short40") short40 = &t;
        if (t.name == "long_tags") long_tags = &t;
    }
    if (!check(guarded && short40 && long_tags)) {
        fail("kGuarded's tools are missing");
        return 1;
    }
    env.short_ids.assign(static_cast<size_t>(kMaskWords), 0u);
    env.closing_ids.assign(static_cast<size_t>(kMaskWords), 0u);
    for (int32_t id = 0; id < kVocab; ++id) {
        const std::string_view b = env.tok.token_bytes(id);
        const bool special = id >= env.tok.base_tokens() && !b.empty();
        if (special || (!b.empty() && b.size() <= 2)) env.short_ids[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
        if (special || b.find_first_of("\"{}[],:<>\n") != std::string_view::npos)
            env.closing_ids[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
    }

    // the grammars
    std::vector<std::unique_ptr<Case>> cases;
    std::vector<std::unique_ptr<Parsed>> docs;
    const auto add = [&](std::string name, Case::Kind kind, auto&& write) {
        if (!only.empty() && name.find(only) == std::string::npos) return;
        auto c = std::make_unique<Case>();
        c->name = std::move(name);
        c->kind = kind;
        std::string e;
        const double t0 = now_ms();
        const bool ok = write(*c, e);
        c->write_ms = now_ms() - t0;
        if (!check(ok)) {
            fail(c->name + ": the grammar was not written: " + e);
            return;
        }
        cases.push_back(std::move(c));
    };
    std::vector<std::filesystem::path> files;
    for (const auto& e : std::filesystem::directory_iterator(std::string(FP4_REPO_DIR) + "/tests/grammar/schemas"))
        if (e.path().extension() == ".json") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    if (!check(files.size() >= 20)) fail("the corpus has " + std::to_string(files.size()) + " schemas");
    for (const auto& f : files) {
        docs.push_back(std::make_unique<Parsed>());
        Parsed& d = *docs.back();
        if (!check(d.parse(read_file(f)))) {
            fail(f.string() + " does not parse");
            continue;
        }
        add(f.stem().string(), Case::answer, [&](Case& c, std::string& e) {
            c.schema = &d.doc.root()["schema"];
            c.strict = d.doc.root().find("strict") ? d.doc.root()["strict"].as_bool() : true;
            return grammar::response_format_gbnf(c.schema, {c.strict}, kEnd, c.gbnf, e);
        });
    }
    add("any JSON value", Case::json, [&](Case& c, std::string&) {
        c.gbnf = "root ::= value <[248046]>\n";
        grammar::any_json_rules("value", false, c.gbnf);
        return true;
    });
    add("any JSON object", Case::json, [&](Case& c, std::string&) {
        c.object_only = true;
        c.gbnf = "root ::= object <[248046]>\n";
        grammar::any_json_rules("object", true, c.gbnf);
        return true;
    });
    add("tools: one call's body", Case::calls, [&](Case& c, std::string& e) {
        c.body = true;
        return grammar::tool_call_rules(usable, "root", {}, c.gbnf, e);
    });
    add("tools: choice 1..1", Case::calls, [&](Case& c, std::string& e) {
        return grammar::tool_choice_gbnf(usable, 1, 1, {}, c.gbnf, e);
    });
    add("tools: choice 0..3", Case::calls, [&](Case& c, std::string& e) {
        return grammar::tool_choice_gbnf(usable, 0, 3, {}, c.gbnf, e);
    });
    add("tools: named read_file", Case::calls, [&](Case& c, std::string& e) {
        const grammar::ToolSpec one[1] = {usable[1]};
        return grammar::tool_choice_gbnf(one, 1, 1, {}, c.gbnf, e);
    });
    add("tools: guarded strings", Case::calls, [&](Case& c, std::string& e) {
        return grammar::tool_choice_gbnf(std::span(guarded, 1), 1, 2, {}, c.gbnf, e);
    });
    add("tools: strict maxLength 40", Case::calls, [&](Case& c, std::string& e) {
        return grammar::tool_choice_gbnf(std::span(short40, 1), 1, 1, {}, c.gbnf, e);
    });
    add("tools: long guarded strings", Case::calls, [&](Case& c, std::string& e) {
        return grammar::tool_choice_gbnf(std::span(long_tags, 1), 1, 1, {}, c.gbnf, e);
    });
    add("tools: all of tool_set.h", Case::calls, [&](Case& c, std::string& e) {
        c.body = true;
        return grammar::tool_call_rules(all_tools, "root", {}, c.gbnf, e);
    });
    for (const grammar::ToolSpec& t : all_tools)
        if (t.name == "create_event" || t.name == "write_markup")
            add("tools: " + std::string(t.name), Case::calls, [&](Case& c, std::string& e) {
                return grammar::tool_choice_gbnf(std::span(&t, 1), 1, 1, {}, c.gbnf, e);
            });

    // compile (timed one at a time: a compile uses every core) and load into the oracle
    std::printf("compile and fill (one at a time; fill: a request's own State along random paths, list cap 2048; cold: a "
                "fresh State at every 4th place, best of 2)\n");
    std::printf("  %-26s %8s %7s %9s %9s %10s %7s %7s | %-24s | %-24s\n", "grammar", "GBNF", "write", "compile", "best of 3",
                "Program", "nodes", "unc", "fill median / p99 / max", "cold median / p99 / max");
    std::vector<std::string> misses;
    for (auto& cp : cases) {
        Case& c = *cp;
        std::string e;
        c.prog = grammar::compile_gbnf(c.gbnf, *env.index, e, &c.first);
        if (!check(c.prog != nullptr)) {
            fail(c.name + ": does not compile: " + e);
            continue;
        }
        c.best = c.first;
        if (c.first.ms < 2000)
            for (int rep = 0; rep < 2; ++rep) {
                grammar::CompileStats s;
                if (grammar::compile_gbnf(c.gbnf, *env.index, e, &s) && s.ms < c.best.ms) c.best = s;
            }
        if (!check(c.oracle.load(c.gbnf, e))) {
            fail(c.name + ": the oracle does not load it: " + e);
            c.prog = nullptr;
            continue;
        }
        speed(env, c);
        const double wm = c.warm.at(0.5), wp = c.warm.at(0.99), wx = c.warm.at(1.0);
        const double cm = c.cold.at(0.5), cp99 = c.cold.at(0.99), cx = c.cold.at(1.0);
        // unc: the most stack-dependent ids of one node, which fill checks against the real stacks one by one
        const size_t unc = static_cast<const grammar::gbnf::Compiled&>(*c.prog).masks.unc_max;
        std::printf("  %-26s %7.1fK %5.1fms %7.1fms %7.1fms %8.1fKB %7d %7zu | %6.1f / %6.1f / %6.0f us | %6.1f / %6.1f / %6.0f us\n",
                    c.name.c_str(), static_cast<double>(c.gbnf.size()) / 1024.0, c.write_ms, c.first.ms, c.best.ms,
                    static_cast<double>(c.best.bytes) / 1024.0, c.best.states, unc, wm, wp, wx, cm, cp99, cx);
        if (c.worst_us >= 500)
            std::printf("  %-26s the slowest fill (%.0f us) came after \"%s\"\n", "", c.worst_us, show(c.worst_text, 160).c_str());
        std::string m;
        if (c.best.ms >= 100) m += " compile " + std::to_string(static_cast<int>(c.best.ms)) + " ms";
        if (std::max(wm, cm) >= 50) m += " fill median " + std::to_string(static_cast<int>(std::max(wm, cm))) + " us";
        if (std::max(wp, cp99) >= 500) m += " fill p99 " + std::to_string(static_cast<int>(std::max(wp, cp99))) + " us";
        if (!m.empty()) misses.push_back(c.name + ":" + m);
    }
    std::printf("  targets (README.md): compile < 100 ms, fill median < 50 us, p99 < 0.5 ms; %s\n",
                misses.empty() ? "all met" : "missed by:");
    for (const std::string& m : misses) std::printf("    %s\n", m.c_str());

    // the cross-check, every core
    struct Job {
        Case* c;
        int path;
    };
    std::vector<Job> jobs;
    for (int p = 0; p < paths; ++p)
        for (auto& c : cases)
            if (c->prog) jobs.push_back({c.get(), p});
    const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    std::printf("cross-check: %zu grammars, %d paths each (every third tokenized from an oracle sentence), %u threads\n",
                cases.size(), paths, threads);
    const double t_cross = now_ms(), deadline = t_cross + seconds * 1000;
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
        pool.emplace_back([&] {
            std::vector<uint32_t> eng(static_cast<size_t>(kMaskWords)), orc(static_cast<size_t>(kMaskWords));
            for (size_t j; (j = next.fetch_add(1)) < jobs.size();) {
                if (now_ms() > deadline) {
                    jobs[j].c->skipped.fetch_add(1);
                    continue;
                }
                run_path(env, *jobs[j].c, jobs[j].path, deadline, eng, orc);
            }
        });
    for (std::thread& t : pool) t.join();
    long long states = 0, ids = 0, done = 0, mism = 0, batch = 0, skipped = 0, cut = 0, npaths = 0;
    std::printf("  %-26s %6s %5s %7s %14s %6s %10s %9s %10s\n", "grammar", "paths", "done", "states", "ids compared", "chart",
                "mismatches", "time", "slowest");
    for (auto& cp : cases) {
        const Case& c = *cp;
        if (!c.prog) continue;
        std::string note;
        if (c.cut) note += " (" + std::to_string(c.cut.load()) + " paths cut short: time)";
        if (c.skipped) note += " (" + std::to_string(c.skipped.load()) + " paths left out: time)";
        std::printf("  %-26s %6lld %5lld %7lld %14lld %6lld %10lld %7.1f s %7.1f ms%s\n", c.name.c_str(), c.paths.load(), c.done.load(),
                    c.states.load(), c.ids.load(), c.batch.load(), c.mismatches.load(), static_cast<double>(c.us.load()) / 1e6,
                    static_cast<double>(c.state_us_max.load()) / 1e3, note.c_str());
        states += c.states;
        ids += c.ids;
        done += c.done;
        mism += c.mismatches;
        batch += c.batch;
        skipped += c.skipped;
        cut += c.cut;
        npaths += c.paths;
    }
    std::printf("cross-check: %lld paths (%lld reached done(), checked whole; %lld cut short, %lld left out), %lld states, %lld ids "
                "compared, %lld mismatches, the oracle's chart against its whole-text run %lld times, %.1f s\n",
                npaths, done, cut, skipped, states, ids, mism, batch, (now_ms() - t_cross) / 1000);
    std::printf("%lld checks, %lld failed, %.1f s\n%s\n", g_checks.load(), g_failed.load(), (now_ms() - t_start) / 1000,
                g_failed.load() ? "FAIL" : "PASS");
    return g_failed.load() ? 1 : 0;
}
