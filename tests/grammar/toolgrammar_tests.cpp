// toolgrammar_tests.cpp - the tool-call grammar (src/grammar/tool_calls.h) against the reply parser (src/chat): calls
// drawn from the grammar by the reference recognizer, tokenized and read back by chat::Parser, must name an offered
// tool and give exactly the arguments the text meant, valid by the strict tools' schemas; hand-made values full of
// '<' and almost-tags, free and constrained (pattern, lengths), taken exactly when they hold no tag; whole answers of
// min..max calls; strict-mode errors.
// Usage: toolgrammar_tests [model folder with tiktoken.model] (default: NIBBLER_MODEL_DIR / NIBBLER_MODELS).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "src/chat/parser.h"
#include "src/chat/schema.h"
#include "src/grammar/tool_calls.h"
#include "src/json/json.h"
#include "src/model/devdirs.h"
#include "src/text/tokenizer.h"
#include "tests/grammar/gbnf_oracle.h"
#include "tests/grammar/schema_check.h"
#include "tests/grammar/tool_set.h"

namespace {

using namespace fp4;
using grammar::oracle::Grammar;
using grammar::oracle::kToken;

constexpr int32_t kOpen = 248058, kClose = 248059, kEnd = 248046;
constexpr int kCalls = 5000, kHostile = 8000, kAnswers = 600;   // samples per part

int g_checks = 0, g_failed = 0;

void expect(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    if (g_failed <= 60) std::printf("  FAIL %s\n", what.c_str());
}

std::string shorten(std::string s, size_t n = 300) {
    std::string t;
    for (char c : s) t += c == '\n' ? std::string("\\n") : std::string(1, c);
    return t.size() > n ? t.substr(0, n) + "..." : t;
}

struct Tools {
    std::string text{grammar::test::kTools};
    json::Document doc;
    std::vector<grammar::ToolSpec> grammar_specs;
    std::vector<chat::ToolSpec> chat_specs;
    Tools() {
        doc.parse(text);
        for (const json::Value& t : doc.root().items()) {
            const json::Value& f = t["function"];
            grammar_specs.push_back({f["name"].as_string(), f.find("parameters"), f["strict"].as_bool()});
            chat_specs.push_back({f["name"].as_string(), f});
        }
    }
    const json::Value* function(std::string_view name) const {
        for (const chat::ToolSpec& s : chat_specs)
            if (s.name == name) return &s.function;
        return nullptr;
    }
    bool strict(std::string_view name) const {
        for (const grammar::ToolSpec& s : grammar_specs)
            if (s.name == name) return s.strict;
        return false;
    }
};

// Symbols to token ids: text runs tokenized plainly, token markers as they are.
std::vector<int32_t> to_tokens(const text::Tokenizer& tok, std::span<const int32_t> syms) {
    std::vector<int32_t> out;
    std::string run;
    for (int32_t s : syms) {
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

struct Call {
    std::string name, args;
    bool complete = false;
};

// The calls chat::Parser reads from a reply of token ids.
std::vector<Call> parse_reply(const text::Tokenizer& tok, const Tools& tools, std::span<const int32_t> ids,
                              std::string& content) {
    chat::Parser p(tok);
    p.reset(false, tools.chat_specs);
    std::vector<chat::Event> ev;
    std::vector<Call> calls;
    for (int32_t id : ids) {
        const bool ended = p.push(id, ev);
        for (const chat::Event& e : ev) {
            if (e.kind == chat::EventKind::content) content += e.text;
            if (e.kind == chat::EventKind::tool_end) calls.push_back({std::string(e.name), std::string(e.text), e.complete});
        }
        if (ended) break;
    }
    if (!p.ended()) {
        p.finish(chat::EndReason::length, ev);
        for (const chat::Event& e : ev)
            if (e.kind == chat::EventKind::tool_end) calls.push_back({std::string(e.name), std::string(e.text), e.complete});
    }
    return calls;
}

std::string_view strip(std::string_view s) {
    const size_t a = s.find_first_not_of(" \t\n\r\f\v");
    if (a == std::string_view::npos) return {};
    return s.substr(a, s.find_last_not_of(" \t\n\r\f\v") - a + 1);
}

// What a call body (after <tool_call>, through "</function>\n") means, read by hand on the grammar's own terms: the
// name, then blocks whose values end at the first "\n</parameter>\n" (the grammar keeps the tags out of values),
// each value text or JSON by src/chat schema.h. False when the body is not of that form or (`repeated`) a key comes
// twice, which free calls may do (the parser then merges or overwrites: not read here).
bool expected_call(const Tools& tools, std::string_view body, std::string& name, std::string& args_json,
                   bool& repeated) {
    repeated = false;
    if (!body.starts_with("\n<function=")) return false;
    size_t at = std::string_view("\n<function=").size();
    const size_t gt = body.find(">\n", at);
    if (gt == std::string_view::npos) return false;
    name.assign(body.substr(at, gt - at));
    at = gt + 2;
    chat::schema::Properties props;
    if (const json::Value* f = tools.function(name)) props.build(*f);
    std::vector<std::string> keys;
    args_json = "{";
    while (body.substr(at).starts_with("<parameter=")) {
        at += std::string_view("<parameter=").size();
        const size_t kg = body.find(">\n", at);
        if (kg == std::string_view::npos) return false;
        const std::string key(body.substr(at, kg - at));
        if (std::find(keys.begin(), keys.end(), key) != keys.end()) {
            repeated = true;
            return false;
        }
        keys.push_back(key);
        at = kg + 2;
        const size_t end = body.find("\n</parameter>\n", at);
        if (end == std::string_view::npos) return false;
        const std::string_view v = body.substr(at, end - at);
        at = end + std::string_view("\n</parameter>\n").size();
        const json::Value* s = props.find(key);
        const chat::schema::Kinds kinds = s ? chat::schema::text_kinds(*s) : chat::schema::Kinds{};
        std::string value;
        json::Document d;
        if (kinds.text) {
            if (kinds.null && strip(v) == "null") value = "null";
            else json::dump(json::Value::string(v), value, {.ensure_ascii = false});
        } else if (d.parse(v)) {
            json::dump(d.root(), value, {.ensure_ascii = false});
        } else {
            json::dump(json::Value::string(v), value, {.ensure_ascii = false});
        }
        if (keys.size() > 1) args_json += ", ";
        json::dump(json::Value::string(key), args_json, {.ensure_ascii = false});
        args_json += ": " + value;
    }
    args_json += "}";
    return body.substr(at) == "</function>\n";
}

// One call checked: the parser's reading equals the hand reading; a strict tool's arguments hold to its schema.
void check_call(const text::Tokenizer& tok, const Tools& tools, std::string_view body, const std::string& what) {
    std::string name, want;
    bool repeated;
    const bool formed = expected_call(tools, body, name, want, repeated);
    if (!formed && !(repeated && !tools.strict(name))) {
        expect(false, what + ": body not of the call form: " + shorten(std::string(body)));
        return;
    }
    std::vector<int32_t> ids{kOpen};
    tok.encode(body, ids);
    ids.push_back(kClose);
    ids.push_back(kEnd);
    std::string content;
    const std::vector<Call> calls = parse_reply(tok, tools, ids, content);
    if (calls.size() != 1 || !calls[0].complete || calls[0].name != name) {
        expect(false, what + ": parser read " + std::to_string(calls.size()) + " calls from " + shorten(std::string(body)));
        return;
    }
    if (!formed) {   // a free call with a repeated key: its name and JSON arguments only
        grammar::check::Node got;
        expect(grammar::check::read_json(calls[0].args, got), what + ": arguments not JSON: " + shorten(calls[0].args));
        return;
    }
    grammar::check::Node got, exp;
    const bool parsed = grammar::check::read_json(calls[0].args, got) && grammar::check::read_json(want, exp);
    expect(parsed && grammar::check::same(got, exp),
           what + ": arguments " + shorten(calls[0].args) + " vs " + shorten(want) + " from " + shorten(std::string(body)));
    if (parsed && tools.strict(name)) {
        const json::Value* f = tools.function(name);
        const json::Value& params = (*f)["parameters"];
        std::string why;
        expect(grammar::check::validate(params, params, got, why),
               what + ": arguments not valid: " + why + " " + shorten(calls[0].args));
    }
}

Grammar::GenOptions gen_options() {
    Grammar::GenOptions o;
    o.max_len = 1500;
    o.bmp_only = sizeof(wchar_t) == 2;
    return o;
}

void test_random_calls(const text::Tokenizer& tok, const Tools& tools, size_t& rules, size_t& bytes, double& us) {
    std::string gbnf, err;
    const bool ok = grammar::tool_call_rules(tools.grammar_specs, "call", {}, gbnf, err);
    expect(ok, "tool_call_rules: " + err);
    if (!ok) return;
    rules = static_cast<size_t>(std::count(gbnf.begin(), gbnf.end(), '\n'));
    bytes = gbnf.size();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i) {
        std::string again;
        grammar::tool_call_rules(tools.grammar_specs, "call", {}, again, err);
    }
    us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10;
    Grammar g;
    if (!g.load(gbnf, err, "call")) {
        expect(false, "oracle load: " + err);
        return;
    }
    std::mt19937_64 rng(31);
    std::vector<int> per_tool(tools.grammar_specs.size(), 0);
    const auto options = gen_options();
    for (int i = 0; i < kCalls; ++i) {
        const std::vector<int32_t> s = g.generate(rng, options);
        if (s.empty() || s.back() != kToken + kClose) {
            expect(false, "a generated call does not end in </tool_call>");
            continue;
        }
        const std::string body = grammar::oracle::text(std::span(s).first(s.size() - 1));
        for (size_t t = 0; t < tools.grammar_specs.size(); ++t)
            if (body.starts_with("\n<function=" + std::string(tools.grammar_specs[t].name) + ">")) ++per_tool[t];
        check_call(tok, tools, body, "random call " + std::to_string(i));
    }
    std::string spread;
    for (size_t t = 0; t < per_tool.size(); ++t)
        spread += std::string(t ? ", " : "") + std::string(tools.grammar_specs[t].name) + " " + std::to_string(per_tool[t]);
    std::printf("  %d calls: %s\n", kCalls, spread.c_str());
    for (int n : per_tool) expect(n > 0, "every tool is drawn");

    // the grammar refuses what the strict schemas refuse
    const char* refused[] = {
        "\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n",
        "\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n<parameter=unit>\nkelvin\n</parameter>\n</function>\n",
        "\n<function=get_weather>\n<parameter=unit>\ncelsius\n</parameter>\n<parameter=location>\nParis\n</parameter>\n</function>\n",
        "\n<function=read_file>\n<parameter=path>\n\n</parameter>\n</function>\n",
        "\n<function=read_file>\n<parameter=path>\na\n</parameter>\n<parameter=limit>\n0\n</parameter>\n</function>\n",
        "\n<function=read_file>\n<parameter=path>\na\n</parameter>\n<parameter=extra>\n1\n</parameter>\n</function>\n",
        "\n<function=read_file>\n<parameter=path>\na</parameter>b\n</parameter>\n</function>\n",
        "\n<function=unknown>\n</function>\n",
        "\n<function=no_args>\n<parameter=x>\n1\n</parameter>\n</function>\n",
        "\n<function=create_event>\n<parameter=title>\nt\n</parameter>\n<parameter=when>\n2026-12-22 10:00\n</parameter>\n"
        "<parameter=attendees>\n[]\n</parameter>\n<parameter=duration_minutes>\n30\n</parameter>\n<parameter=location>\nnull\n"
        "</parameter>\n<parameter=priority>\nlow\n</parameter>\n</function>\n",
        "\n<function=create_event>\n<parameter=title>\nt\n</parameter>\n<parameter=when>\n2026-12-22T10:00:00Z\n</parameter>\n"
        "<parameter=attendees>\n[]\n</parameter>\n<parameter=duration_minutes>\n20\n</parameter>\n<parameter=location>\nnull\n"
        "</parameter>\n<parameter=priority>\nlow\n</parameter>\n</function>\n",
        "\n<function=set_config>\n<parameter=settings>\n{\"theme\": \"blue\"}\n</parameter>\n</function>\n",
        "\n<function=run_shell>\n<parameter=command>\nls</function>\n</parameter>\n</function>\n",
        "\n<function=write_markup>\n<parameter=tag>\n</function>\n</parameter>\n<parameter=snippet>\nx\n</parameter>\n"
        "<parameter=notes>\nn\n</parameter>\n<parameter=lines>\n[]\n</parameter>\n</function>\n",
        "\n<function=write_markup>\n<parameter=tag>\n<b>\n</parameter>\n<parameter=snippet>\nx\n</parameter>\n"
        "<parameter=notes>\nn\n</parameter>\n<parameter=lines>\n[\"</parameter>\"]\n</parameter>\n</function>\n",
        "\n<function=write_markup>\n<parameter=tag>\n<b>\n</parameter>\n<parameter=snippet>\nx</function>\n</parameter>\n"
        "<parameter=notes>\nn\n</parameter>\n<parameter=lines>\n[]\n</parameter>\n</function>\n",
    };
    for (const char* r : refused) {
        std::vector<int32_t> in = grammar::oracle::symbols(r);
        in.push_back(kToken + kClose);
        expect(!g.match(in), std::string("refused: ") + shorten(r));
    }
    const char* accepted[] = {
        "\n<function=get_weather>\n<parameter=location>\nBogotá, Colombia\n</parameter>\n<parameter=unit>\ncelsius\n"
        "</parameter>\n</function>\n",
        "\n<function=read_file>\n<parameter=path>\nconfig/server.toml\n</parameter>\n</function>\n",
        "\n<function=no_args>\n</function>\n",
        "\n<function=run_shell>\n<parameter=command>\necho \"<b>\" </param\n</parameter>\n<parameter=whatever>\n1\n"
        "</parameter>\n</function>\n",
        "\n<function=create_event>\n<parameter=title>\nStand-up\n</parameter>\n<parameter=when>\n2026-12-22T10:00:00+01:00\n"
        "</parameter>\n<parameter=attendees>\n[\"a@b.de\", \"c.d@e.org\"]\n</parameter>\n<parameter=duration_minutes>\n45\n"
        "</parameter>\n<parameter=location>\nnull\n</parameter>\n<parameter=priority>\nhigh\n</parameter>\n</function>\n",
        "\n<function=set_config>\n<parameter=settings>\n{\"theme\": \"dark\", \"extras\": {\"a\": \"b\"}}\n</parameter>\n"
        "<parameter=profile>\n{\"name\": \"x\", \"tags\": []}\n</parameter>\n<parameter=html>\n{\"body\": \"<p>\\u003c/parameter>\"}\n"
        "</parameter>\n</function>\n",
        "\n<function=write_markup>\n<parameter=tag>\n</div>\n</parameter>\n<parameter=snippet>\nif (a < b && v<int>()) </b>\n"
        "</parameter>\n<parameter=notes>\na > b, div\n</parameter>\n<parameter=lines>\n[\"<b>x</b>\", \"a < b\"]\n"
        "</parameter>\n</function>\n",
        "\n<function=write_markup>\n<parameter=tag>\n</para>\n</parameter>\n<parameter=snippet>\n<p>a</p></para></functio\n"
        "</parameter>\n<parameter=notes>\n</div>\n</paramete</parameterx>\n</parameter>\n<parameter=lines>\n"
        "[\"</p>\", \"</function\\u003e\"]\n</parameter>\n</function>\n",
    };
    for (const char* a : accepted) {
        std::vector<int32_t> in = grammar::oracle::symbols(a);
        in.push_back(kToken + kClose);
        expect(g.match(in), std::string("accepted: ") + shorten(a));
        check_call(tok, tools, a, "hand call");
    }
}

size_t code_points(std::string_view s) {
    size_t n = 0;
    for (char c : s) n += (static_cast<unsigned char>(c) & 0xC0) != 0x80;
    return n;
}

bool holds_tag(std::string_view s) {
    return s.find("</parameter>") != std::string_view::npos || s.find("</function>") != std::string_view::npos;
}

// write_markup's strings keep out the whole call tags and nothing else (src/grammar/schema_guard.h: counted strings
// are state loops, so no length makes the guard cut the tags shorter): the tag pattern, the snippet (maxLength 60),
// the notes (maxLength 700) and the lines (maxLength 40, JSON).
constexpr int kSnippetCut = 12, kNotesCut = 12, kLinesCut = 12;

// The call tags cut to `cut` characters.
std::vector<std::string> cut_tags(int cut) {
    std::vector<std::string> t;
    for (std::string_view tag : {std::string_view("</parameter>"), std::string_view("</function>")})
        t.emplace_back(tag.substr(0, std::min(tag.size(), static_cast<size_t>(cut))));
    return t;
}

bool holds_cut(std::string_view s, int cut) {
    for (const std::string& t : cut_tags(cut))
        if (s.find(t) != std::string_view::npos) return true;
    return false;
}

// JSON text with each character that would complete a tag (as cut) written as its \u escape: the spelling a
// constrained JSON string inside a call takes for such a value.
std::string guarded(std::string_view text, int cut) {
    const std::vector<std::string> tags = cut_tags(cut);
    std::string out, tail;
    for (char c : text) {
        const std::string cand = tail + c;
        bool done = false;
        for (const std::string& t : tags) done = done || cand.ends_with(t);
        if (done) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned char>(c));
            out += buf;
            tail.clear();
        } else {
            out += c;
            tail = cand.size() > 16 ? cand.substr(cand.size() - 16) : cand;
        }
    }
    return out;
}

// The same almost-tags in write_markup's constrained parameters: a pattern with '<' in it, a short and a long
// maxLength, and short JSON strings in an array.
void test_constrained_values(const text::Tokenizer& tok, const Tools& tools, const Grammar& g,
                             std::span<const char* const> pieces) {
    std::mt19937_64 rng(91);
    std::uniform_int_distribution<size_t> pick(0, pieces.size() - 1), len(0, 8);
    const char* tag_pieces[] = {"/", "p", "a", "r", "m", "e", "t", "f", "u", "n", "c", "i", "o", "x", "parameter",
                                "function", "/parameter", "/function", "/paramete", "/functio", "<", ">", " "};
    std::uniform_int_distribution<size_t> pick_tag(0, std::size(tag_pieces) - 1), tag_len(0, 4);
    int accepted[4] = {}, tried[4] = {};
    for (int i = 0; i < kHostile; ++i) {
        const int which = i % 4;
        std::string v;
        if (which == 0) {
            v = "<";
            for (size_t k = tag_len(rng); k-- > 0;) v += tag_pieces[pick_tag(rng)];
            v += ">";
        } else {
            for (size_t k = len(rng); k-- > 0;) v += pieces[pick(rng)];
        }
        std::string tag = "<b>", snippet = "x", notes = "n", lines = "[]";
        bool want = false;
        std::string spelled;   // lines: the guarded spelling, also taken
        switch (which) {
            case 0: {
                tag = v;
                const std::string inner = v.substr(1, v.size() - 2);
                const bool shape = !inner.empty() && inner.size() <= 12 &&
                                   inner.find_first_not_of("abcdefghijklmnopqrstuvwxyz/") == std::string::npos;
                want = shape && !holds_tag(v);
                break;
            }
            case 1:
                snippet = v;
                want = !holds_cut(v, kSnippetCut) && code_points(v) <= 60;
                break;
            case 2:
                notes = v;
                want = !holds_cut(v, kNotesCut) && code_points(v) <= 700;
                break;
            default: {
                std::string j;
                json::dump(json::Value::string(v), j, {.ensure_ascii = false});
                lines = "[" + j + "]";
                const bool valid = code_points(v) <= 40 && v.find('\n') == std::string::npos;
                want = valid && !holds_cut(j, kLinesCut);
                if (valid && holds_cut(j, kLinesCut)) spelled = "[" + guarded(j, kLinesCut) + "]";
            }
        }
        const auto body_of = [&](const std::string& l) {
            return "\n<function=write_markup>\n<parameter=tag>\n" + tag + "\n</parameter>\n<parameter=snippet>\n" + snippet +
                   "\n</parameter>\n<parameter=notes>\n" + notes + "\n</parameter>\n<parameter=lines>\n" + l +
                   "\n</parameter>\n</function>\n";
        };
        const std::string body = body_of(lines);
        std::vector<int32_t> in = grammar::oracle::symbols(body);
        in.push_back(kToken + kClose);
        const bool m = g.match(in);
        ++tried[which];
        expect(m == want, "constrained value " + std::to_string(which) + " " + shorten(v) + (m ? " accepted" : " refused"));
        if (m) {
            ++accepted[which];
            check_call(tok, tools, body, "constrained value");
        }
        if (!spelled.empty()) {
            const std::string b2 = body_of(spelled);
            std::vector<int32_t> in2 = grammar::oracle::symbols(b2);
            in2.push_back(kToken + kClose);
            const bool m2 = g.match(in2);
            expect(m2, "constrained JSON string with a \\u escape " + shorten(spelled) + " refused");
            if (m2) check_call(tok, tools, b2, "constrained JSON string with a \\u escape");
        }
    }
    std::printf("  constrained values (accepted / tried): tag pattern %d / %d, maxLength 60 %d / %d, maxLength 700 %d / %d, "
                "JSON strings %d / %d; all accepted read back\n", accepted[0], tried[0], accepted[1], tried[1], accepted[2],
                tried[2], accepted[3], tried[3]);
}

// Values built from almost-tags: the grammar takes those without a tag, and the parser reads them back exactly.
void test_hostile_values(const text::Tokenizer& tok, const Tools& tools) {
    std::string gbnf, err;
    if (!grammar::tool_call_rules(tools.grammar_specs, "call", {}, gbnf, err)) return;
    Grammar g;
    if (!g.load(gbnf, err, "call")) return;
    const char* pieces[] = {"<", "</", "<function=read_file>", "<function=x>", "<parameter=path>", "<parameter=new_string>",
                            "</parameter", "</function", "</parameter>", "</function>", "\n", " ", "a", "null", "</tool_call>",
                            "<tool_call>", "\\", "\"", "é", ">", "/", "</par", "<</", "\n</parameter>", "<parameter=",
                            "</param", "</paramete", "</functio", "<<", "<</parameter", "</parameter >", "</ parameter>",
                            "</PARAMETER>", "</parameterx", "<b>", "a < b", "vector<int>", "</div>"};
    std::mt19937_64 rng(77);
    std::uniform_int_distribution<size_t> pick(0, std::size(pieces) - 1), len(0, 6);
    int accepted = 0, refused = 0;
    for (int i = 0; i < kHostile; ++i) {
        std::string v;
        const size_t n = len(rng);
        for (size_t k = 0; k < n; ++k) v += pieces[pick(rng)];
        const bool tag = v.find("</parameter>") != std::string::npos || v.find("</function>") != std::string::npos;
        const std::string body = "\n<function=edit_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=old_string>\n" +
                                 v + "\n</parameter>\n<parameter=new_string>\n" + v +
                                 "x\n</parameter>\n</function>\n";
        std::vector<int32_t> in = grammar::oracle::symbols(body);
        in.push_back(kToken + kClose);
        const bool m = g.match(in);
        expect(m == !tag, "hostile value " + shorten(v) + (m ? " accepted" : " refused"));
        if (m) {
            ++accepted;
            check_call(tok, tools, body, "hostile value");
        } else {
            ++refused;
        }
    }
    std::printf("  %d hostile values: %d accepted and read back, %d refused (they hold a tag)\n", kHostile, accepted,
                refused);
    // the same inside a JSON string (set_config's html.body): '<' as it is unless it starts a tag, \u003c always
    int json_accepted = 0;
    for (int i = 0; i < kHostile / 4; ++i) {
        std::string v;
        const size_t n = len(rng);
        for (size_t k = 0; k < n; ++k) v += pieces[pick(rng)];
        std::string plain;
        json::dump(json::Value::string(v), plain, {.ensure_ascii = false});
        std::string escaped;
        for (char c : plain) escaped += c == '<' ? std::string("\\u003c") : std::string(1, c);
        for (int form = 0; form < 2; ++form) {
            const std::string& j = form ? escaped : plain;
            const bool tag = j.find("</parameter>") != std::string::npos || j.find("</function>") != std::string::npos;
            const std::string body = "\n<function=set_config>\n<parameter=settings>\n{\"theme\": \"light\"}\n</parameter>\n"
                                     "<parameter=profile>\n{\"name\": \"n\", \"tags\": []}\n</parameter>\n"
                                     "<parameter=html>\n{\"body\": " + j + "}\n</parameter>\n</function>\n";
            std::vector<int32_t> in = grammar::oracle::symbols(body);
            in.push_back(kToken + kClose);
            const bool m = g.match(in);
            expect(m == !tag, "hostile JSON string " + shorten(j) + (m ? " accepted" : " refused"));
            if (m) {
                json_accepted += form == 0;
                check_call(tok, tools, body, "hostile JSON string");
            }
        }
    }
    std::printf("  %d hostile JSON strings: %d accepted as written, all accepted with \\u003c, read back\n", kHostile / 4,
                json_accepted);
    test_constrained_values(tok, tools, g, pieces);
}

// Whole answers: min..max calls, then <|im_end|>.
void test_choice(const text::Tokenizer& tok, const Tools& tools) {
    struct Case {
        int min, max;
        bool named;
    };
    const Case cases[] = {{1, 1, false}, {1, 3, false}, {0, 2, false}, {2, -1, false}, {1, 1, true}, {0, 0, false}};
    std::mt19937_64 rng(3);
    for (const Case& c : cases) {
        std::vector<grammar::ToolSpec> specs = tools.grammar_specs;
        if (c.named) specs = {tools.grammar_specs[1]};   // read_file
        std::string gbnf, err;
        const bool ok = grammar::tool_choice_gbnf(specs, c.min, c.max, {}, gbnf, err);
        const std::string label = "choice " + std::to_string(c.min) + ".." + std::to_string(c.max) + (c.named ? " named" : "");
        expect(ok, label + ": " + err);
        if (!ok) continue;
        Grammar g;
        if (!g.load(gbnf, err)) {
            expect(false, label + ": oracle load: " + err);
            continue;
        }
        int seen_min = 1 << 30, seen_max = 0;
        for (int i = 0; i < kAnswers; ++i) {
            const std::vector<int32_t> s = g.generate(rng, gen_options());
            const std::vector<int32_t> ids = to_tokens(tok, s);
            std::string content;
            const std::vector<Call> calls = parse_reply(tok, tools, ids, content);
            const int n = static_cast<int>(calls.size());
            const int opens = static_cast<int>(std::count(s.begin(), s.end(), kToken + kOpen));
            seen_min = std::min(seen_min, n);
            seen_max = std::max(seen_max, n);
            bool good = n == opens && n >= c.min && (c.max < 0 || n <= c.max) && !s.empty() && s.back() == kToken + kEnd &&
                        strip(content).empty();
            for (const Call& call : calls) {
                good = good && call.complete;
                if (c.named) good = good && call.name == "read_file";
            }
            expect(good, label + ": answer " + shorten(grammar::oracle::text(s)) + " read as " + std::to_string(n) + " calls");
            // each call body read exactly
            size_t at = 0;
            for (int k = 0; k < opens; ++k) {
                const auto open = std::find(s.begin() + static_cast<std::ptrdiff_t>(at), s.end(), kToken + kOpen);
                const auto close = std::find(open, s.end(), kToken + kClose);
                check_call(tok, tools, grammar::oracle::text(std::vector<int32_t>(open + 1, close)), label);
                at = static_cast<size_t>(close - s.begin());
            }
        }
        std::printf("  %s: %d answers, %d to %d calls\n", label.c_str(), kAnswers, seen_min, seen_max);
        // one call too many (or too few) is refused
        if (c.max > 0) {
            std::vector<int32_t> one;
            while (true) {
                one = g.generate(rng, gen_options());
                if (std::count(one.begin(), one.end(), kToken + kOpen) == 1) break;
            }
            const auto first = std::find(one.begin(), one.end(), kToken + kOpen);
            const auto last = std::find(first, one.end(), kToken + kClose);
            const std::vector<int32_t> call(first, last + 1);
            std::vector<int32_t> many;
            for (int k = 0; k <= c.max; ++k) many.insert(many.end(), call.begin(), call.end());
            many.push_back(kToken + kEnd);
            expect(!g.match(many), label + ": " + std::to_string(c.max + 1) + " calls refused");
        }
        if (c.min > 0) {
            std::vector<int32_t> none = grammar::oracle::symbols("\n");
            none.push_back(kToken + kEnd);
            expect(!g.match(none), label + ": no call refused");
        }
        // the server's forced opening for a named tool is a prefix the grammar allows
        if (c.named) {
            std::vector<int32_t> in{kToken + kOpen};
            for (int32_t b : grammar::oracle::symbols("\n<function=read_file>\n")) in.push_back(b);
            expect(g.prefix(in), label + ": the forced opening <tool_call>\\n<function=read_file>\\n is allowed");
        }
    }
}

void test_errors(const Tools& tools) {
    struct Case {
        const char* tools;
        const char* error;
    };
    const Case cases[] = {
        {R"([{"name":"a>b","strict":true,"parameters":{"type":"object","properties":{}}}])", "a>b"},
        {R"([{"name":"t","strict":true,"parameters":{"type":"object","properties":{"a":{"type":"string"}},"required":["a","b"]}}])",
         "tool t: #/required/1"},
        {R"([{"name":"t","strict":true,"parameters":{"anyOf":[{"type":"object"}]}}])", "tool t: #/anyOf"},
        {R"([{"name":"t","strict":true,"parameters":{"type":"object","properties":{"a":{"type":"string"}," a":{"type":"string"}}}}])",
         "tool t: #/properties/ a"},
        {R"([{"name":"t","strict":true,"parameters":{"type":"object","properties":{"x":{"type":"string","pattern":"^a</parameter>$"}}}}])",
         "tool t: #/properties/x/pattern"},
        {R"([{"name":"t","strict":true,"parameters":{"type":"object","properties":{"when":{"type":"string","format":"idn-hostname"}}}}])",
         "tool t: #/properties/when/format"},
        {R"([{"name":"t","strict":true,"parameters":{"type":"array"}}])", "tool t: #/type"},
        {R"([{"name":"t","strict":true,"parameters":{"type":"object","properties":{"k>":{"type":"string"}}}}])",
         "tool t: #/properties/k>"},
        {R"([{"name":"t","strict":true,"parameters":{"type":"object","properties":{"a":{"type":"string","enum":["x</parameter>y"]}}}}])",
         "tool t: #/properties/a/enum"},
        {R"([])", "no tool"},
    };
    for (const Case& c : cases) {
        std::string text = c.tools;
        json::Document d;
        if (!d.parse(text)) {
            expect(false, std::string("error case text: ") + c.tools);
            continue;
        }
        std::vector<grammar::ToolSpec> specs;
        for (const json::Value& t : d.root().items())
            specs.push_back({t["name"].as_string(), t.find("parameters"), t["strict"].as_bool()});
        std::string gbnf, err;
        const bool ok = grammar::tool_call_rules(specs, "call", {}, gbnf, err);
        expect(!ok && err.find(c.error) != std::string::npos && gbnf.empty(),
               std::string("error: ") + c.tools + " -> \"" + err + "\", want \"" + c.error + "\"");
    }
    // the same tools without strict compile (free arguments)
    std::vector<grammar::ToolSpec> loose = tools.grammar_specs;
    for (auto& s : loose) s.strict = false;
    std::string gbnf, err;
    expect(grammar::tool_call_rules(loose, "call", {}, gbnf, err), "all tools free: " + err);
    // min/max checks
    expect(!grammar::tool_choice_gbnf(tools.grammar_specs, 2, 1, {}, gbnf, err), "max below min refused");
    expect(!grammar::tool_choice_gbnf(tools.grammar_specs, -1, 1, {}, gbnf, err), "negative min refused");
}

}  // namespace

int main(int argc, char** argv) {
    std::string model = argc > 1 ? argv[1] : model::dev_model_dir();
    text::Tokenizer tok;
    std::string error;
    if (!tok.load(model, &error)) {
        std::printf("FAIL load the tokenizer from %s: %s\n(give the model folder as the argument or set NIBBLER_MODEL_DIR)\n",
                    model.c_str(), error.c_str());
        return 1;
    }
    expect(tok.special_id("<tool_call>") == kOpen && tok.special_id("</tool_call>") == kClose &&
               tok.special_id("<|im_end|>") == kEnd,
           "the token ids of ToolIds are the tokenizer's");
    const Tools tools;
    const auto t0 = std::chrono::steady_clock::now();
    size_t rules = 0, bytes = 0;
    double us = 0;
    const auto section = [&](const char* name, auto&& fn) {
        const int before = g_failed, checks = g_checks;
        const auto s = std::chrono::steady_clock::now();
        std::printf("%s\n", name);
        fn();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - s).count();
        std::printf("  %d checks, %d failed, %.1f s\n", g_checks - checks, g_failed - before, sec);
    };
    section("random calls", [&] { test_random_calls(tok, tools, rules, bytes, us); });
    section("hostile values", [&] { test_hostile_values(tok, tools); });
    section("tool choice", [&] { test_choice(tok, tools); });
    section("errors", [&] { test_errors(tools); });
    std::printf("grammar of the %zu test tools: %zu rules, %zu bytes, written in %.0f us (mean of 10)\n",
                tools.grammar_specs.size(), rules, bytes, us);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("model folder %s\n%d checks, %d failed, %.1f s\n%s\n", model.c_str(), g_checks, g_failed, sec,
                g_failed ? "FAIL" : "PASS");
    return g_failed ? 1 : 0;
}
