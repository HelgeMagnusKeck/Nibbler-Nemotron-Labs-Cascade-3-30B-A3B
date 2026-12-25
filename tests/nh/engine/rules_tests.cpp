// rules_tests.cpp - nh_rules_tests: src/nh/engine's Constraint walked by a made-up model that chooses and drafts at
// random (every reply must follow the grammar, admit() must not move the state), resample() against the exact masked
// distribution, and HostTier against a plain model of what it must hold. No GPU.
// Usage: nh_rules_tests [model folder with tokenizer.json] (default: NIBBLER_MODEL_DIR / NIBBLER_MODELS).
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "src/chat/call_names.h"
#include "src/grammar/gbnf.h"
#include "src/grammar/json_schema.h"
#include "src/grammar/tool_calls.h"
#include "src/json/json.h"
#include "src/model/devdirs.h"
#include "src/nh/engine/constraint.h"
#include "src/nh/engine/host_tier.h"
#include "src/text/tokenizer.h"

namespace {

using namespace fp4;
using nh::Constraint;
using Spec = RequestSpec::GrammarSpec;

long long g_checks = 0, g_fails = 0;
bool expect(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (ok) return true;
    if (++g_fails <= 30) {
        std::va_list ap;
        va_start(ap, fmt);
        std::printf("  FAIL ");
        std::vprintf(fmt, ap);
        std::printf("\n");
        va_end(ap);
    }
    return false;
}

struct Env {
    text::Tokenizer tok;
    std::unique_ptr<chat::TokenIndex> index;
    std::vector<int32_t> enc(std::string_view s) const {
        std::vector<int32_t> ids;
        tok.encode_with_special(s, ids);
        return ids;
    }
    std::string dec(std::span<const int32_t> ids) const {
        std::string s;
        tok.decode(ids, s);
        return s;
    }
};

std::shared_ptr<const grammar::Program> compile(const Env& env, const std::string& gbnf) {
    std::string err;
    auto p = grammar::compile_gbnf(gbnf, *env.index, err);
    expect(p != nullptr, "grammar does not compile: %s", err.c_str());
    return p;
}

// A reply written the way the engine writes one (engine.cpp run): rounds of k drafts and the model's own choice. The
// model wants `plan`'s next token with probability p_plan, else any id; what the rules refuse is redrawn from the
// allowed ids. Stops at the rules' end, <|im_end|> while no rule is on, or `cap` tokens.
std::vector<int32_t> write(Constraint& c, const std::vector<int32_t>& plan, double p_plan, int cap, std::mt19937& rng,
                           int& refused, int& drafted, int& kept) {
    std::vector<int32_t> out;
    std::vector<float> logits(static_cast<size_t>(grammar::kVocab));
    const auto want = [&](size_t at) {
        if (at < plan.size() && std::uniform_real_distribution<>(0, 1)(rng) < p_plan) return plan[at];
        return static_cast<int32_t>(rng() % static_cast<uint32_t>(grammar::kVocab));
    };
    while (static_cast<int>(out.size()) < cap) {
        std::vector<int32_t> d;
        const int k = static_cast<int>(rng() % 8);
        for (int i = 0; i < k; ++i) d.push_back(want(out.size() + d.size()));
        std::vector<int32_t> before;
        if (c.on()) {
            const auto a = c.allowed();
            before.assign(a.begin(), a.end());
            const int n = c.admit(d);
            expect(n >= 0 && n <= k, "admit: %d of %d", n, k);
            const auto b = c.allowed();
            expect(std::equal(before.begin(), before.end(), b.begin(), b.end()), "admit moved the state");
            if (n < k && n == 0 && !before.empty())
                expect(!std::binary_search(before.begin(), before.end(), d[0]), "admit refused an allowed id %d", d[0]);
            d.resize(static_cast<size_t>(n));
        }
        drafted += static_cast<int>(d.size());
        const int keep = d.empty() ? 0 : static_cast<int>(rng() % (d.size() + 1));   // drafts the model agrees with
        kept += keep;
        d.resize(static_cast<size_t>(keep));
        d.push_back(want(out.size() + d.size()));
        for (size_t i = 0; i < d.size(); ++i) {
            if (!c.take(d[i])) {
                if (!expect(i + 1 == d.size(), "an admitted draft was refused")) return out;
                ++refused;
                for (float& v : logits) v = static_cast<float>(rng() % 1000) * 0.01f;
                nh::SampleParams p{};
                p.top_p = 1.0f, p.repetition = 1.0f, p.temperature = 1.0f, p.seed = rng();
                const auto a = c.allowed();
                if (!expect(!a.empty() && std::is_sorted(a.begin(), a.end()), "nothing allowed")) return out;
                expect(!std::binary_search(a.begin(), a.end(), d[i]), "a refused id is in the allowed list");
                const int32_t id = nh::resample(logits, a, p, out, static_cast<uint32_t>(refused));
                expect(std::binary_search(a.begin(), a.end(), id), "the redraw %d is not allowed", id);
                if (!expect(c.take(id), "the redraw %d is refused", id)) return out;
                d[i] = id;
            }
            out.push_back(d[i]);
            if (c.finished()) return out;
            if (!c.on() && d[i] == 11) return out;
        }
    }
    return out;
}

void test_grammars(const Env& env) {
    std::mt19937 rng(7);
    json::Document schema;
    expect(static_cast<bool>(schema.parse(R"({"type":"object","properties":{"city":{"type":"string","maxLength":24},"n":{"type":"integer"},
        "tags":{"type":"array","items":{"enum":["a","b","c"]},"maxItems":4}},"required":["city","n","tags"],"additionalProperties":false})")),
           "schema");
    std::string gbnf, err;
    expect(grammar::response_format_gbnf(&schema.root(), {.strict = true}, 11, gbnf, err), "format: %s", err.c_str());
    const auto json = compile(env, gbnf);
    const std::vector<int32_t> doc = env.enc(R"({"city": "Paris", "n": 12, "tags": ["a", "b"]}<|im_end|>)");
    int refused = 0, drafted = 0, kept = 0, whole = 0;
    const auto is_doc = [&](std::span<const int32_t> ids) {
        if (ids.empty() || ids.back() != 11) return false;
        json::Document d;
        return static_cast<bool>(d.parse(env.dec(ids.first(ids.size() - 1)))) && d.root().is_object() && d.root()["city"].is_string() &&
               d.root()["n"].is_number() && d.root()["tags"].is_array();
    };
    // now: the whole reply is the document
    for (int r = 0; r < 300; ++r) {
        Constraint c;
        c.start({json, Spec::Start::now, -1}, nullptr, false);
        expect(c.on(), "a grammar that starts now is on");
        const auto out = write(c, doc, r % 3 == 0 ? 0.0 : 0.97, 400, rng, refused, drafted, kept);
        if (c.finished()) ++whole, expect(is_doc(out), "not the schema's JSON: %s", env.dec(out).c_str());
    }
    expect(whole > 200, "only %d of 300 replies came to their end", whole);
    // after_think: free until </think>, then the document
    int bound = 0;
    std::vector<int32_t> thought = env.enc("The user wants a city.");
    thought.push_back(nh::kThinkEndId);
    const size_t head = thought.size();
    thought.insert(thought.end(), doc.begin(), doc.end());
    for (int r = 0; r < 200; ++r) {
        Constraint c;
        c.start({json, Spec::Start::after_think, -1}, nullptr, true);
        const auto out = write(c, thought, 0.99, 400, rng, refused, drafted, kept);
        const auto at = std::find(out.begin(), out.end(), nh::kThinkEndId);
        if (at == out.end() || !c.finished()) continue;
        ++bound;
        expect(is_doc(std::span<const int32_t>(out).subspan(static_cast<size_t>(at - out.begin()) + 1)), "after the thinking: %s",
               env.dec(out).c_str());
    }
    expect(bound > 100 && head > 2, "only %d of 200 thinking replies came to their document", bound);
    {   // a prompt that does not think: from the start
        Constraint c;
        c.start({json, Spec::Start::after_think, -1}, nullptr, false);
        expect(!c.take(env.enc("Hello")[0]), "after_think without thinking binds at once");
    }
    // on_trigger: free text, each call held to its schema, free again after it
    json::Document params;
    expect(static_cast<bool>(params.parse(R"({"type":"object","properties":{"path":{"type":"string"},"line":{"type":"integer"}},"required":["path","line"]})")), "params");
    const grammar::ToolSpec tool{"read_file", &params.root(), true};
    std::string call;
    expect(grammar::tool_call_rules(std::span(&tool, 1), "root", grammar::ToolIds{}, call, err), "call: %s", err.c_str());
    const auto calls = compile(env, call);
    const std::vector<int32_t> text = env.enc("Let me look.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/a.cpp\n</parameter>\n"
                                              "<parameter=line>\n12\n</parameter>\n</function>\n</tool_call>\nAnd again.<|im_end|>");
    int closed = 0;
    for (int r = 0; r < 200; ++r) {
        Constraint c;
        c.start({calls, Spec::Start::on_trigger, 14}, nullptr, false);
        const auto out = write(c, text, 0.99, 300, rng, refused, drafted, kept);
        expect(!c.finished(), "an on_trigger grammar never ends the reply");
        // every closed call must be one the grammar takes from its trigger to </tool_call>
        for (size_t i = 0; i < out.size(); ++i) {
            if (out[i] != 14) continue;
            const auto s = calls->start();
            size_t j = i + 1;
            while (j < out.size() && !s->done() && s->accept(out[j])) ++j;
            expect(j == out.size() || s->done(), "a call left its grammar: %s", env.dec(std::span<const int32_t>(out).subspan(i)).c_str());
            closed += s->done();
            i = j - 1;
        }
    }
    expect(closed > 100, "only %d calls were closed", closed);
    // a forced call's name, then free text
    chat::CallNames names;
    const std::string_view offered[] = {"read_file", "read_dir", "web_search"};
    expect(names.build(*env.index, offered), "names");
    const auto shared = std::make_shared<const chat::CallNames>(names);
    std::set<std::string> seen;
    for (int r = 0; r < 300; ++r) {
        Constraint c;
        c.start({}, shared, false);
        const auto out = write(c, env.enc("=read_dir>\n"), r % 2 ? 0.8 : 0.0, 40, rng, refused, drafted, kept);
        const std::string s = env.dec(out);
        bool ok = false;
        for (const std::string_view n : offered)
            if (s.starts_with("=" + std::string(n) + ">")) ok = true, seen.insert(std::string(n));
        expect(ok, "a forced call's name: %s", s.substr(0, 40).c_str());
    }
    expect(seen.size() == 3, "%zu of 3 names came up", seen.size());
    // no rules: nothing refused, nothing cut
    Constraint c;
    c.start({}, nullptr, true);
    expect(!c.on() && c.take(5000) && c.admit(doc) == static_cast<int>(doc.size()) && c.allowed().empty(), "no rules");
    std::printf("rules: %d replies ended, %d after thinking, %d calls; %d drafts admitted, %d kept, %d choices redrawn\n", whole, bound,
                closed, drafted, kept, refused);
}

void test_thinking() {
    using V = std::vector<int32_t>;
    expect(nh::ends_in_thinking(V{10, 5000, 12}), "an open <think>");
    expect(nh::ends_in_thinking(V{12, 13, 11, 10, 12, 1010}), "a new one");
    expect(!nh::ends_in_thinking(V{12, 13}), "an empty one");
    expect(!nh::ends_in_thinking(V{5000}) && !nh::ends_in_thinking(V{}), "none");
}

void test_resample() {
    std::mt19937 rng(3);
    std::vector<float> logits(1000);
    for (float& v : logits) v = std::normal_distribution<float>(0, 2)(rng);
    logits[17] = -INFINITY, logits[18] = NAN;
    std::vector<int32_t> allowed;
    for (int i = 0; i < 1000; i += 7) allowed.push_back(i);
    allowed.push_back(17), allowed.push_back(18);
    std::sort(allowed.begin(), allowed.end());
    nh::SampleParams p{};
    p.top_p = 1.0f, p.repetition = 1.0f;
    // greedy: the masked argmax
    int32_t best = -1;
    for (const int32_t id : allowed)
        if (const float v = logits[static_cast<size_t>(id)]; std::isfinite(v) && (best < 0 || v > logits[static_cast<size_t>(best)])) best = id;
    expect(nh::resample(logits, allowed, p, {}, 0) == best, "greedy is the masked argmax");
    // the penalty moves it
    p.last_n = -1, p.presence = 100.0f;
    const std::vector<int32_t> window = {3, best, 4};
    expect(nh::resample(logits, allowed, p, window, 0) != best, "a presence penalty of 100 leaves the best");
    p.last_n = 1;
    expect(nh::resample(logits, allowed, p, window, 0) == best, "outside a window of 1 it stays");
    p.last_n = 0, p.presence = 0;
    // sampled: draw frequencies against the exact distribution
    const struct { float t; int k; float top_p, min_p; } sets[] = {{1.0f, 0, 1.0f, 0.0f}, {0.7f, 20, 1.0f, 0.0f}, {1.0f, 0, 0.9f, 0.0f}, {1.3f, 0, 1.0f, 0.1f}, {0.8f, 40, 0.95f, 0.02f}};
    for (const auto& q : sets) {
        p.temperature = q.t, p.top_k = q.k, p.top_p = q.top_p, p.min_p = q.min_p, p.seed = 12345;
        std::vector<std::pair<double, int32_t>> c;
        for (const int32_t id : allowed)
            if (const float v = logits[static_cast<size_t>(id)]; std::isfinite(v)) c.push_back({v, id});
        std::sort(c.rbegin(), c.rend());
        if (q.k > 0) c.resize(std::min(c.size(), static_cast<size_t>(q.k)));
        const double top = c[0].first;
        double sum = 0;
        for (auto& [v, id] : c) v = std::exp((v - top) / q.t), sum += v;
        size_t keep = 0;
        for (double acc = 0; keep < c.size() && acc < q.top_p * sum; ++keep) acc += c[keep].first;
        while (keep > 1 && c[keep - 1].first < q.min_p) --keep;
        c.resize(keep);
        double mass = 0;
        for (const auto& [v, id] : c) mass += v;
        std::map<int32_t, int> n;
        constexpr int kDraws = 40000;
        for (int i = 0; i < kDraws; ++i) ++n[nh::resample(logits, allowed, p, {}, static_cast<uint32_t>(i))];
        double chi = 0;
        int cells = 0, inside = 0;
        for (const auto& [v, id] : c) {
            const double want = v / mass * kDraws;
            inside += n[id];
            if (want >= 5) chi += (n[id] - want) * (n[id] - want) / want, ++cells;
        }
        expect(inside == kDraws, "%d draws fell outside the kept set", kDraws - inside);
        const double df = std::max(1, cells - 1), z = (chi - df) / std::sqrt(2 * df);
        expect(z < 5, "T %.1f top-k %d top-p %.2f min-p %.2f: chi-square %.0f over %d cells (z %.1f)", static_cast<double>(q.t), q.k,
               static_cast<double>(q.top_p), static_cast<double>(q.min_p), chi, cells, z);
    }
    expect(nh::resample(logits, allowed, p, {}, 9) == nh::resample(logits, allowed, p, {}, 9), "the same seed and counter draw the same");
    expect(nh::resample(logits, std::vector<int32_t>{17}, p, {}, 0) == -1, "only -inf left");
    double s = 0;
    std::vector<float> small(logits.begin(), logits.begin() + 16);
    for (int i = 0; i < 16; ++i) s += std::exp(static_cast<double>(nh::logprob_of(small, i)));
    expect(std::abs(s - 1) < 1e-5, "logprobs sum to %f", s);
    std::printf("redraws: masked argmax, penalties, %zu sampled settings\n", std::size(sets));
}

// The tier against a copy of what each block should hold: the ids saved into it.
void test_host_tier() {
    std::mt19937 rng(11);
    long long saves = 0, finds = 0, evicted = 0;
    for (int round = 0; round < 40; ++round) {
        nh::HostTier t;
        const int blocks = 4 + static_cast<int>(rng() % 20);
        t.init(blocks);
        std::vector<std::vector<int32_t>> memory(static_cast<size_t>(blocks));   // per block: the ids it was written with
        std::vector<std::vector<int32_t>> talks;
        for (int step = 0; step < 200; ++step) {
            std::vector<int32_t> ids;
            if (!talks.empty() && rng() % 3) {   // a known conversation goes on, or forks
                ids = talks[rng() % talks.size()];
                if (rng() % 4 == 0) ids.resize(1 + rng() % ids.size());
            }
            const size_t more = 1 + rng() % 5000;
            for (size_t i = 0; i < more; ++i) ids.push_back(static_cast<int32_t>(rng() % 3));
            talks.push_back(ids);
            const std::string salt = rng() % 5 ? "" : "s";
            size_t common = 0;
            nh::HostTier::Conv* keep = nullptr;
            std::vector<int32_t> keep_ids;
            if (rng() % 2 && !t.all().empty()) keep = const_cast<nh::HostTier::Conv*>(&t.all()[rng() % t.all().size()]), keep_ids = keep->ids;
            const auto before = t.evictions();
            int first = 0;
            nh::HostTier::Conv* c = t.store(salt, ids, static_cast<uint64_t>(step) + 1, &keep, &first);
            evicted += t.evictions() - before;
            if (keep) expect(keep->ids == keep_ids, "store moved or dropped what it was told to keep");
            if (c) {
                ++saves;
                expect(c->ids == ids && c->salt == salt, "the entry is not what was stored");
                for (int i = first; i < static_cast<int>(c->blocks.size()); ++i) {
                    const auto [p0, p1] = c->range(i);
                    memory[static_cast<size_t>(c->blocks[static_cast<size_t>(i)])].assign(ids.begin() + p0, ids.begin() + p1);
                }
            }
            // every entry: its blocks hold its ids, no block twice, none lost
            std::set<int> used;
            for (const auto& e : t.all()) {
                expect(e.blocks.size() == (e.ids.size() + nh::HostTier::kBlock - 1) / nh::HostTier::kBlock, "blocks of an entry");
                for (int i = 0; i < static_cast<int>(e.blocks.size()); ++i) {
                    const int b = e.blocks[static_cast<size_t>(i)];
                    expect(b >= 0 && b < blocks && used.insert(b).second, "block %d is held twice", b);
                    const auto [p0, p1] = e.range(i);
                    const auto& m = memory[static_cast<size_t>(b)];
                    expect(static_cast<int>(m.size()) == p1 - p0 && std::equal(m.begin(), m.end(), e.ids.begin() + p0),
                           "block %d does not hold its positions", b);
                }
            }
            if (nh::HostTier::Conv* f = t.find(salt, ids, &common)) {
                ++finds;
                expect(f->salt == salt && nh::common_prefix(f->ids, ids) == common && common > 0, "find");
                for (const auto& e : t.all())
                    if (e.salt == salt) expect(nh::common_prefix(e.ids, ids) <= common, "find missed a longer one");
            }
            if (c && rng() % 20 == 0) {   // a failed copy
                t.drop(c);
            }
        }
        nh::HostTier::Conv* none = nullptr;
        int first = 0;
        expect(!t.store("", std::vector<int32_t>(static_cast<size_t>(blocks) * nh::HostTier::kBlock + 1, 1), 1, &none, &first),
               "more than the tier holds is not stored");
    }
    std::printf("host tier: %lld saves, %lld finds, %lld conversations dropped for room\n", saves, finds, evicted);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string model = argc > 1 ? argv[1] : model::dev_model_dir();
    Env env;
    std::string err;
    if (!env.tok.load(model, &err)) {
        std::printf("FAIL load the tokenizer from %s: %s\n", model.c_str(), err.c_str());
        return 1;
    }
    env.index = std::make_unique<chat::TokenIndex>(env.tok);
    test_thinking();
    test_grammars(env);
    test_resample();
    test_host_tier();
    std::printf("%lld checks, %lld failed\n%s\n", g_checks, g_fails, g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
