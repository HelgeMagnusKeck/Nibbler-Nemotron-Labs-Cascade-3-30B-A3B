// structured_tests.cpp - structured output on the server (docs/LEVERS.md 45, src/server/structured.h): the answer
// format of the three chat families and strict tools, their refusals and params, which grammar each case plans (shape,
// start, trigger), the grammar text and Program caches, the FakeEngine walking a grammar (toy Programs of this file),
// and requests end to end with src/grammar's real writers and compiler.
#include <algorithm>
#include <condition_variable>
#include <latch>
#include <mutex>
#include <thread>

#include "src/chat/chat.h"
#include "src/grammar/gbnf.h"
#include "src/grammar/json_schema.h"
#include "src/grammar/tool_calls.h"
#include "src/server/dialects.h"
#include "src/server/structured.h"
#include "tests/server/replies.h"

namespace fp4::server::test {

namespace {

constexpr int32_t kImEnd = 11;
constexpr int32_t kEndOfText = 2;
constexpr int32_t kThinkEnd = 13;
constexpr int32_t kToolCall = 14;
constexpr int32_t kToolCallEnd = 15;
using Start = RequestSpec::GrammarSpec::Start;

// ---- toy grammars (the real ones come from src/grammar) -----------------------------------------------------------

// Exactly the ids of `seq`, done after the last; fill lists the next id, or with `mask` sets it in the bitmask.
class SeqProgram final : public grammar::Program {
public:
    SeqProgram(std::vector<int32_t> seq, bool mask) : seq_(std::move(seq)), mask_(mask) {}
    std::unique_ptr<grammar::State> start() const override { return std::make_unique<St>(*this); }

private:
    struct St final : grammar::State {
        const SeqProgram& p;
        size_t pos = 0;
        explicit St(const SeqProgram& pr) : p(pr) {}
        bool accept(int32_t id) override {
            if (pos >= p.seq_.size() || p.seq_[pos] != id) return false;
            ++pos;
            return true;
        }
        void rollback(int n) override { pos -= std::min(pos, static_cast<size_t>(n)); }
        int fill(std::span<uint32_t> bits, std::vector<int32_t>& list, int cap) override {
            if (done()) return 0;
            const int32_t id = p.seq_[pos];
            if (p.mask_ || cap < 1) {
                std::fill(bits.begin(), bits.end(), 0u);
                bits[static_cast<size_t>(id >> 5)] |= 1u << (id & 31);
                return -1;
            }
            list.assign(1, id);
            return 1;
        }
        bool done() const override { return pos == p.seq_.size(); }
    };
    std::vector<int32_t> seq_;
    bool mask_;
};

// Every id but `deny`, done after <|im_end|>; fill always the bitmask.
class DenyProgram final : public grammar::Program {
public:
    explicit DenyProgram(std::vector<int32_t> deny) : deny_(std::move(deny)) {}
    std::unique_ptr<grammar::State> start() const override { return std::make_unique<St>(*this); }

private:
    struct St final : grammar::State {
        const DenyProgram& p;
        bool ended = false;
        explicit St(const DenyProgram& pr) : p(pr) {}
        bool accept(int32_t id) override {
            if (ended || std::find(p.deny_.begin(), p.deny_.end(), id) != p.deny_.end()) return false;
            ended = id == kImEnd;
            return true;
        }
        void rollback(int) override { ended = false; }
        int fill(std::span<uint32_t> bits, std::vector<int32_t>&, int) override {
            if (ended) return 0;
            std::fill(bits.begin(), bits.end(), ~0u);
            for (int32_t id : p.deny_) bits[static_cast<size_t>(id >> 5)] &= ~(1u << (id & 31));
            return -1;
        }
        bool done() const override { return ended; }
    };
    std::vector<int32_t> deny_;
};

// A broken grammar that allows nothing and never ends.
class NoneProgram final : public grammar::Program {
public:
    std::unique_ptr<grammar::State> start() const override { return std::make_unique<St>(); }

private:
    struct St final : grammar::State {
        bool accept(int32_t) override { return false; }
        void rollback(int) override {}
        int fill(std::span<uint32_t>, std::vector<int32_t>&, int) override { return 0; }
        bool done() const override { return false; }
    };
};

// A Sink that keeps what a request wrote.
class Collect final : public Sink {
public:
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo>) override {
        std::lock_guard lock(mu_);
        ids_.insert(ids_.end(), ids.begin(), ids.end());
    }
    void done(Finish f) override {
        std::lock_guard lock(mu_);
        fin_ = f;
        done_ = true;
        cv_.notify_all();
    }
    bool wait(int ms = 10'000) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, std::chrono::milliseconds(ms), [&] { return done_; });
    }
    std::vector<int32_t> ids() {
        std::lock_guard lock(mu_);
        return ids_;
    }
    Finish fin() {
        std::lock_guard lock(mu_);
        return fin_;
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<int32_t> ids_;
    Finish fin_;
    bool done_ = false;
};

// src/grammar's three parts answer: the engine compiles, the writers write.
void test_built(const chat::TokenIndex& vocab) {
    std::string err, text;
    expect(grammar::compile_gbnf("root ::= \"a\" <[11]>\n", vocab, err) != nullptr, "grammar engine: %s", err.c_str());
    err.clear();
    expect(grammar::response_format_gbnf(nullptr, {}, kImEnd, text, err), "schema compiler: %s", err.c_str());
    const grammar::ToolSpec one[1] = {{"f", nullptr, true}};
    err.clear();
    text.clear();
    expect(grammar::tool_choice_gbnf(one, 1, 1, {}, text, err), "tool grammar: %s", err.c_str());
}

std::string ids_text(const text::Tokenizer& tok, std::span<const int32_t> ids) {
    std::string s;
    for (int32_t id : ids) {
        if (id >= tok.vocab_size()) {
            s += "<" + std::to_string(id) + ">";
            continue;
        }
        std::vector<int32_t> one{id};
        tok.decode(one, s);
    }
    return s;
}

// ---- A. the format fields --------------------------------------------------------------------------------------

void test_format_fields() {
    struct Case {
        const char* what;
        std::string body;          // a chat root
        AnswerFormat::Kind kind;
        bool schema, strict;
        std::string error;         // the start of the refusal; empty: accepted
    };
    using K = AnswerFormat::Kind;
    const std::string sch = R"({"type": "object", "properties": {"a": {"type": "string"}}})";
    const std::vector<Case> cases = {
        {"none", "{}", K::text, false, false, ""},
        {"null", R"({"response_format": null})", K::text, false, false, ""},
        {"text", R"({"response_format": {"type": "text"}})", K::text, false, false, ""},
        {"json_object", R"({"response_format": {"type": "json_object"}})", K::json_object, false, false, ""},
        {"json_object with llama.cpp's schema", R"({"response_format": {"type": "json_object", "schema": )" + sch + "}}",
         K::json_object, true, false, ""},
        {"json_schema strict", R"({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": )" + sch +
                                   R"(, "strict": true, "description": "d"}}})",
         K::json_schema, true, true, ""},
        {"json_schema not strict", R"({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": )" + sch + "}}}",
         K::json_schema, true, false, ""},
        {"json_schema flat (Responses' shape)", R"({"response_format": {"type": "json_schema", "name": "x", "strict": true, "schema": )" + sch + "}}",
         K::json_schema, true, true, ""},
        {"not an object", R"({"response_format": "json"})", K::text, false, false, "response_format: expected an object"},
        {"unknown type", R"({"response_format": {"type": "xml"}})", K::text, false, false, "response_format.type: expected"},
        {"json_schema without schema", R"({"response_format": {"type": "json_schema"}})", K::text, false, false,
         "response_format.schema: send"},
        {"json_schema box without schema", R"({"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}})", K::text,
         false, false, "response_format.json_schema.schema: send"},
        {"schema not an object", R"({"response_format": {"type": "json_schema", "json_schema": {"schema": 5}}})", K::text, false,
         false, "response_format.json_schema.schema: expected"},
        {"strict not a boolean", R"({"response_format": {"type": "json_schema", "json_schema": {"schema": {}, "strict": "yes"}}})",
         K::text, false, false, "response_format.json_schema.strict: expected a boolean"},
        {"name not a string", R"({"response_format": {"type": "json_schema", "json_schema": {"schema": {}, "name": 5}}})", K::text,
         false, false, "response_format.json_schema.name: expected a string"},
        {"json_schema not an object", R"({"response_format": {"type": "json_schema", "json_schema": "x"}})", K::text, false, false,
         "response_format.json_schema: expected"},
        {"json_object schema not an object", R"({"response_format": {"type": "json_object", "schema": []}})", K::text, false, false,
         "response_format.schema: expected"},
    };
    for (const Case& c : cases) {
        J j(c.body);
        AnswerFormat f;
        std::string err;
        const bool ok = read_answer_format(j.root(), "response_format", false, f, err);
        if (c.error.empty())
            expect(ok && f.kind == c.kind && (f.schema != nullptr) == c.schema && f.strict == c.strict && f.param == "response_format",
                   "format %s: ok %d kind %d schema %d strict %d (%s)", c.what, ok, static_cast<int>(f.kind), f.schema != nullptr,
                   f.strict, err.c_str());
        else
            expect(!ok && err.starts_with(c.error), "format %s refused: %d \"%s\"", c.what, ok, err.c_str());
    }

    // Responses: text.format (flat) becomes response_format; strict from its field, the param text.format
    {
        J sent(R"({"input": "hi", "text": {"format": {"type": "json_schema", "name": "city", "strict": true, "schema": )" + sch + "}}}");
        std::string out;
        ResponsesInfo info;
        DialectError de;
        const bool tr = responses_to_chat(sent.root(), out, info, de);
        J chat(out);
        AnswerFormat f;
        std::string err;
        const bool ok = tr && read_answer_format(chat.root(), "text.format", false, f, err);
        expect(ok && f.kind == K::json_schema && f.strict && f.schema && (*f.schema)["properties"].find("a"),
               "responses text.format json_schema: %d %s %s", ok, de.message.c_str(), err.c_str());
        J bad(R"({"input": "hi", "text": {"format": {"type": "json_schema", "name": "x"}}})");
        out.clear();
        const bool tr2 = responses_to_chat(bad.root(), out, info, de);
        J chat2(out);
        const bool ok2 = tr2 && read_answer_format(chat2.root(), "text.format", false, f, err);
        expect(tr2 && !ok2 && err.starts_with("text.format.schema"), "responses text.format without schema: %s", err.c_str());
        J obj(R"({"input": "hi", "text": {"format": {"type": "json_object"}}})");
        out.clear();
        const bool tr3 = responses_to_chat(obj.root(), out, info, de);
        J chat3(out);
        expect(tr3 && read_answer_format(chat3.root(), "text.format", false, f, err) && f.kind == K::json_object,
               "responses text.format json_object");
    }
    // Messages: output_config.format and the beta's output_format; strict by default (read_params passes true)
    const std::string head = R"({"max_tokens": 50, "messages": [{"role": "user", "content": "hi"}], )";
    const std::string fmt = R"({"type": "json_schema", "schema": )" + sch + "}";
    for (const std::string& body : {head + R"("output_config": {"effort": "low", "format": )" + fmt + "}}",
                                    head + R"("output_format": )" + fmt + "}"}) {
        J sent(body);
        std::string out;
        DialectError de;
        const bool tr = anthropic_to_chat(sent.root(), out, de);
        J chat(out);
        AnswerFormat f;
        std::string err;
        const bool ok = tr && read_answer_format(chat.root(), "output_config.format", true, f, err);
        expect(sent.ok && ok && f.kind == K::json_schema && f.strict && f.schema, "messages %s: %d %s %s",
               body.substr(head.size(), 14).c_str(), ok, de.message.c_str(), out.substr(0, 200).c_str());
    }
    // strict tools in the two dialects land in the chat form's function.strict; Responses keeps each tool's path
    {
        J sent(R"({"max_tokens": 50, "messages": [{"role": "user", "content": "hi"}], "tool_choice": {"type": "any", )"
               R"("disable_parallel_tool_use": true}, "tools": [{"name": "a", "input_schema": {"type": "object"}, "strict": true}, )"
               R"({"name": "b", "input_schema": {"type": "object"}}]})");
        std::string out;
        DialectError de;
        J chat(anthropic_to_chat(sent.root(), out, de) ? out : std::string("{}"));
        expect(chat["tools"][0]["function"]["strict"].as_bool() && !chat["tools"][1]["function"].find("strict") &&
                   chat["parallel_tool_calls"].is_bool() && !chat["parallel_tool_calls"].as_bool(),
               "messages strict tool, disable_parallel_tool_use: %s", out.substr(0, 300).c_str());
        J badm(R"({"max_tokens": 5, "messages": [{"role": "user", "content": "hi"}], "tools": [{"name": "a", "strict": 1}]})");
        out.clear();
        expect(!anthropic_to_chat(badm.root(), out, de) && de.param == "tools[0].strict", "messages strict not a boolean: %s %s",
               de.message.c_str(), de.param.c_str());
    }
    {
        J sent(R"({"input": "hi", "parallel_tool_calls": false, "tools": [{"type": "web_search"}, {"type": "function", "name": "a", )"
               R"("parameters": {"type": "object"}, "strict": true}, {"type": "namespace", "name": "ns", "tools": [{"type": "function", )"
               R"("name": "b", "parameters": {"type": "object"}}]}]})");
        std::string out;
        ResponsesInfo info;
        DialectError de;
        J chat(responses_to_chat(sent.root(), out, info, de) ? out : std::string("{}"));
        expect(chat["tools"][0]["function"]["strict"].as_bool() && !chat["tools"][1]["function"].find("strict") &&
                   info.tools.size() == 2 && info.tools[0].param == "tools[1]" && info.tools[1].param == "tools[2].tools[0]" &&
                   chat["parallel_tool_calls"].is_bool() && !chat["parallel_tool_calls"].as_bool(),
               "responses strict tool, paths, parallel_tool_calls: %s", out.substr(0, 300).c_str());
        J badr(R"({"input": "hi", "tools": [{"type": "function", "name": "a", "strict": "yes"}]})");
        out.clear();
        expect(!responses_to_chat(badr.root(), out, info, de) && de.param == "tools[0].strict", "responses strict not a boolean: %s",
               de.param.c_str());
    }
}

// ---- B. which grammar each case plans ----------------------------------------------------------------------------

void test_plans() {
    J sj(R"({"type": "object"})");
    AnswerFormat text, json, schema;
    json.kind = AnswerFormat::Kind::json_object;
    schema.kind = AnswerFormat::Kind::json_schema;
    schema.schema = &sj.root();
    const std::vector<GrammarTool> plain = {{"read_file", nullptr, false, "tools[0].function.parameters"},
                                            {"run", nullptr, false, "tools[1].function.parameters"}};
    const std::vector<GrammarTool> mixed = {{"read_file", nullptr, false, "tools[0].function.parameters"},
                                            {"run", nullptr, true, "tools[1].function.parameters"}};
    using C = chat::ToolChoice;
    struct Case {
        const char* what;
        GrammarPlan p;
        GrammarShape shape;
        Start start;
        int32_t trigger;
        size_t tools;
        int min_calls, max_calls;
    };
    const std::vector<Case> cases = {
        {"json_object, thinking", plan_grammar(json, {}, C::automatic, {}, true, true), GrammarShape::answer, Start::after_think, -1, 0, 0, -1},
        {"json_object, thinking off", plan_grammar(json, {}, C::automatic, {}, true, false), GrammarShape::answer, Start::now, -1, 0, 0, -1},
        {"json_schema, tool_choice none (tools taken out)", plan_grammar(schema, {}, C::none, {}, true, false), GrammarShape::answer,
         Start::now, -1, 0, 0, -1},
        {"json_schema with tools, auto", plan_grammar(schema, plain, C::automatic, {}, true, true), GrammarShape::answer_or_calls,
         Start::after_think, -1, 2, 0, -1},
        {"strict tool, auto", plan_grammar(text, mixed, C::automatic, {}, true, true), GrammarShape::one_call, Start::on_trigger,
         kToolCall, 2, 0, -1},
        {"plain tools, auto", plan_grammar(text, plain, C::automatic, {}, true, false), GrammarShape::none, Start::now, -1, 0, 0, -1},
        {"required, a strict tool among two", plan_grammar(text, mixed, C::required, {}, true, false), GrammarShape::calls, Start::now,
         -1, 2, 1, -1},
        {"required, not parallel, thinking", plan_grammar(text, mixed, C::required, {}, false, true), GrammarShape::calls,
         Start::after_think, -1, 2, 1, 1},
        {"named strict tool (one call)", plan_grammar(text, mixed, C::named, "run", true, false), GrammarShape::calls, Start::now, -1, 1, 1, 1},
        {"named plain tool (another strict)", plan_grammar(text, mixed, C::named, "read_file", true, false), GrammarShape::none,
         Start::now, -1, 0, 0, -1},
        {"required, plain tools: today's opening", plan_grammar(json, plain, C::required, {}, true, false), GrammarShape::none,
         Start::now, -1, 0, 0, -1},
        {"required with a format and a strict tool", plan_grammar(schema, mixed, C::required, {}, true, false), GrammarShape::calls,
         Start::now, -1, 2, 1, -1},
        {"text, no tools", plan_grammar(text, {}, C::automatic, {}, true, true), GrammarShape::none, Start::now, -1, 0, 0, -1},
        {"json_schema with tools, not parallel", plan_grammar(schema, plain, C::automatic, {}, false, false),
         GrammarShape::answer_or_calls, Start::now, -1, 2, 0, 1},
        {"strict tool, auto, not parallel", plan_grammar(text, mixed, C::automatic, {}, false, true), GrammarShape::one_call,
         Start::on_trigger, kToolCall, 2, 0, 1},
    };
    for (const Case& c : cases) {
        const GrammarPlan& p = c.p;
        const bool shape_ok = p.shape == c.shape;
        const bool rest_ok = p.shape == GrammarShape::none ||
                             (p.start == c.start && p.trigger == c.trigger && p.tools.size() == c.tools &&
                              (p.shape != GrammarShape::calls || p.min_calls == c.min_calls) && p.max_calls == c.max_calls);
        expect(shape_ok && rest_ok, "plan %s: shape %s start %d trigger %d tools %zu calls %d..%d", c.what,
               std::string(shape_name(p.shape)).c_str(), static_cast<int>(p.start), p.trigger, p.tools.size(), p.min_calls,
               p.max_calls);
    }
    // the named plan covers exactly the named tool
    const GrammarPlan named = plan_grammar(text, mixed, C::named, "run", true, false);
    expect(named.tools.size() == 1 && named.tools[0] == 1, "named plan's tool: %zu", named.tools.empty() ? 99 : named.tools[0]);

    // The server's own rules head the text, the writers' rules follow
    schema.param = "response_format";
    struct Text {
        const char* what;
        GrammarPlan p;
        const char* head;   // null: the text must not start with a rule of ours
    };
    const std::vector<Text> texts = {
        {"format with tools", plan_grammar(schema, mixed, C::automatic, {}, true, false),
         "root ::= root-ws ( answer root-ws | root-call ( root-ws root-call )* ) <[11]>\nroot-call ::= <[14]> call\n"
         "root-ws ::= [ \\t\\n]{0,16}\n"},
        {"format with tools, not parallel", plan_grammar(schema, mixed, C::automatic, {}, false, false),
         "root ::= root-ws ( answer | root-call ) root-ws <[11]>\nroot-call ::= <[14]> call\n"},
        {"strict tool, auto, not parallel", plan_grammar(text, mixed, C::automatic, {}, false, false),
         "root ::= call root-ws <[11]>\nroot-ws ::= [ \\t\\n]{0,16}\n"},
        {"strict tool, auto", plan_grammar(text, mixed, C::automatic, {}, true, false), nullptr},
    };
    for (const Text& t : texts) {
        std::string gbnf, err, param;
        const bool ok = grammar_text(t.p, t.p.shape == GrammarShape::answer_or_calls ? schema : text, mixed, gbnf, err, param);
        const bool head = t.head ? gbnf.starts_with(t.head) : !gbnf.starts_with("root ::= root-ws") && !gbnf.starts_with("root ::= call ");
        expect(ok && head, "grammar text %s: ok %d param \"%s\" (%s): %s", t.what, ok, param.c_str(), err.c_str(),
               gbnf.substr(0, 120).c_str());
    }
}

// ---- C. the Program cache ------------------------------------------------------------------------------------------

void test_cache(const chat::TokenIndex& vocab) {
    ProgramCache c(3, 1000);
    auto toy = [] { return std::make_shared<SeqProgram>(std::vector<int32_t>{1}, false); };
    const auto a = toy(), b = toy(), cc = toy(), d = toy();
    expect(c.find("a") == nullptr && c.stats().misses == 1, "cache: a miss");
    c.insert("a", a, 100);
    expect(c.find("a") == a && c.stats().hits == 1 && c.stats().programs == 1 && c.stats().bytes == 101, "cache: a hit, bytes %zu",
           c.stats().bytes);
    c.insert("b", b, 100);
    c.insert("c", cc, 100);
    expect(c.find("a") == a, "cache: a again (now the newest)");
    c.insert("d", d, 100);   // four past a bound of three: the least recently used (b) goes
    ProgramCache::Stats s = c.stats();
    expect(c.find("b") == nullptr && c.find("a") == a && c.find("c") == cc && c.find("d") == d && s.evictions == 1 && s.programs == 3,
           "cache: count bound evicts the least recently used: evictions %llu programs %zu",
           static_cast<unsigned long long>(s.evictions), s.programs);
    expect(b.use_count() == 1 && a.use_count() == 2, "cache: an evicted Program is let go, lives on where it is held (%ld, %ld)",
           b.use_count(), a.use_count());
    c.insert("e", toy(), 800);   // 1000 bytes at most: the oldest go until it fits
    s = c.stats();
    expect(s.bytes <= 1000 && c.find("e") != nullptr && s.evictions >= 2, "cache: byte bound: %zu bytes, %llu evictions", s.bytes,
           static_cast<unsigned long long>(s.evictions));
    c.insert("f", toy(), 2000);
    expect(c.find("f") == nullptr, "cache: a Program larger than the bound is not kept");
    c.insert("e", toy(), 10);   // the same text again (two compiles at once): the first stays
    J sj(c.stats_json());
    expect(sj.ok && sj["programs"].as_int64() == static_cast<int64_t>(c.stats().programs) && sj.root().find("compile_ms"),
           "cache: stats_json %s", c.stats_json().c_str());
    // get(): compiles on a miss (or fails with the compiler's message), a hit after
    ProgramCache g;
    std::string err;
    ProgramCache::Got got;
    const std::string text = "root ::= \"a\" <[11]>\n";
    auto p1 = g.get(text, vocab, err, &got);
    auto p2 = g.get(text, vocab, err, &got);
    expect(p1 && p2 == p1 && got.hit && g.stats().hits == 1 && g.stats().misses == 1, "cache get: compiled once, then a hit");
    const auto bad = g.get("root ::= nothing\n", vocab, err, &got);
    expect(!bad && !err.empty() && g.stats().failures == 1, "cache get: a text that does not compile: %s", err.c_str());
    std::string err2;
    const auto bad2 = g.get("root ::= nothing\n", vocab, err2, &got);
    expect(!bad2 && err2 == err && g.stats().failures == 1 && g.stats().refusals_again == 1 && !got.hit,
           "cache get: the same text again gets the refusal without a compile: %s", err2.c_str());
}

// One compile per text at a time: threads that ask for the same text at once wait for the one compile in flight and
// share its Program (or its refusal). Whatever the interleaving the compiler runs once; the others either waited or
// came after it and hit.
void test_cache_single_flight(const chat::TokenIndex& vocab) {
    constexpr int kThreads = 8;
    std::string text = "root ::= (";   // a few thousand nodes: a compile of some milliseconds, which the others meet
    for (int i = 0; i < 1500; ++i) text += (i ? " | \"w" : " \"w") + std::to_string(i * 7919 % 100003) + "\"";
    text += " ) [a-z ]{0,300} <[11]>\n";
    const auto run = [&](ProgramCache& c, const std::string& t, std::vector<std::shared_ptr<const grammar::Program>>& progs,
                         std::vector<std::string>& errs, std::vector<ProgramCache::Got>& gots) {
        progs.assign(kThreads, nullptr);
        errs.assign(kThreads, {});
        gots.assign(kThreads, {});
        std::latch go(kThreads);
        std::vector<std::thread> threads;
        for (int i = 0; i < kThreads; ++i)
            threads.emplace_back([&, i] {
                go.arrive_and_wait();
                progs[static_cast<size_t>(i)] = c.get(t, vocab, errs[static_cast<size_t>(i)], &gots[static_cast<size_t>(i)]);
            });
        for (std::thread& th : threads) th.join();
    };
    std::vector<std::shared_ptr<const grammar::Program>> progs;
    std::vector<std::string> errs;
    std::vector<ProgramCache::Got> gots;
    ProgramCache c;
    const double t0 = now_ms();
    run(c, text, progs, errs, gots);
    const double ms = now_ms() - t0;
    ProgramCache::Stats s = c.stats();
    bool same = progs[0] != nullptr;
    int compiled = 0;
    for (int i = 0; i < kThreads; ++i) {
        same = same && progs[static_cast<size_t>(i)] == progs[0];
        compiled += !gots[static_cast<size_t>(i)].hit;
    }
    expect(same && s.compiles == 1 && compiled == 1 && s.waits + s.hits == kThreads - 1 && s.programs == 1,
           "cache single flight: %d threads, one Program: compiles %llu, waited %llu, hits %llu (%.0f ms, err \"%s\")", kThreads,
           static_cast<unsigned long long>(s.compiles), static_cast<unsigned long long>(s.waits),
           static_cast<unsigned long long>(s.hits), ms, errs[0].c_str());
    std::printf("  cache single flight: %d threads asked at once, 1 compile, %llu waited for it, %llu hit after it, %.0f ms\n",
                kThreads, static_cast<unsigned long long>(s.waits), static_cast<unsigned long long>(s.hits), ms);
    // a refusal likewise: one compile, the same message for all
    ProgramCache r;
    run(r, text + "extra ::= nothing\n", progs, errs, gots);
    s = r.stats();
    bool refused = true;
    for (int i = 0; i < kThreads; ++i)
        refused = refused && !progs[static_cast<size_t>(i)] && !errs[static_cast<size_t>(i)].empty() && errs[static_cast<size_t>(i)] == errs[0];
    expect(refused && s.compiles == 1 && s.failures == 1 && s.waits + s.refusals_again == kThreads - 1,
           "cache single flight: a refusal shared: compiles %llu, failures %llu, waited %llu, refused again %llu: %s",
           static_cast<unsigned long long>(s.compiles), static_cast<unsigned long long>(s.failures),
           static_cast<unsigned long long>(s.waits), static_cast<unsigned long long>(s.refusals_again), errs[0].c_str());
}

// ---- C2. grammar texts by their inputs ------------------------------------------------------------------------------

// Tools in the request's form: the function objects of a chat body's "tools".
std::vector<GrammarTool> grammar_tools_of(const J& j) {
    std::vector<GrammarTool> out;
    for (const json::Value& t : j["tools"].items()) {
        const json::Value& f = t["function"];
        out.push_back({f["name"].as_string(), f.find("parameters"), f["strict"].as_bool(), "tools"});
    }
    return out;
}

void test_text_cache() {
    using C = chat::ToolChoice;
    const std::string tools_json =
        R"({"tools": [{"type": "function", "function": {"name": "note", "strict": true, "parameters": {"type": "object", )"
        R"("properties": {"title": {"type": "string", "maxLength": 80}, "body": {"type": "string", "maxLength": 60}, )"
        R"("tags": {"type": "array", "items": {"type": "string", "maxLength": 20}}}, "required": ["title", "body", "tags"], )"
        R"("additionalProperties": false}}}, {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", )"
        R"("properties": {"path": {"type": "string"}}, "required": ["path"]}}}]})";
    const J a(tools_json), b(tools_json);   // the same request twice: separate documents
    std::string other_json = tools_json;
    other_json.replace(other_json.find("\"maxLength\": 80"), 15, "\"maxLength\": 81");
    const J other(other_json);
    const std::vector<GrammarTool> ta = grammar_tools_of(a), tb = grammar_tools_of(b), to = grammar_tools_of(other);
    std::vector<GrammarTool> swapped = {ta[1], ta[0]}, loose = ta;
    loose[0].strict = false;
    const J sa(R"({"type": "object", "properties": {"x": {"type": "integer"}}})"), sb(R"({"type": "object", "properties": {"x": {"type": "number"}}})");
    AnswerFormat fa, fb, fa_loose;
    fa.kind = fb.kind = fa_loose.kind = AnswerFormat::Kind::json_schema;
    fa.schema = fa_loose.schema = &sa.root();
    fb.schema = &sb.root();
    fa.strict = fb.strict = true;
    const AnswerFormat text;
    const auto key = [](const GrammarPlan& p, const AnswerFormat& f, const std::vector<GrammarTool>& t) { return grammar_key(p, f, t); };
    const GrammarPlan calls = plan_grammar(text, ta, C::required, {}, true, false);
    const GrammarPlan calls1 = plan_grammar(text, ta, C::required, {}, false, false);
    const GrammarPlan answer = plan_grammar(fa, {}, C::automatic, {}, true, false);
    const GrammarPlan both = plan_grammar(fa, ta, C::automatic, {}, true, false);
    const std::string k = key(calls, text, ta);
    expect(!k.empty() && k == key(calls, text, tb), "grammar key: the same tools in another request give the same key");
    expect(k != key(calls, text, to) && k != key(calls, text, swapped) && k != key(calls, text, loose) && k != key(calls1, text, ta),
           "grammar key: a schema, the order, strict and the number of calls each change it");
    expect(key(calls, fa, ta) == k, "grammar key: calls only: the answer format does not enter it");
    expect(key(answer, fa, {}) != key(answer, fb, {}) && key(answer, fa, {}) != key(answer, fa_loose, {}) &&
               key(answer, fa, ta) == key(answer, fa, {}),
           "grammar key: an answer: its schema and strict enter it, the tools do not");
    expect(key(both, fa, ta) != key(both, fb, ta) && key(both, fa, ta) != key(both, fa, to), "grammar key: an answer or calls: both enter it");

    // the bounds: count, bytes, least recently used out first; too large or an empty key: handed back, not kept
    ProgramCache c(64, 1 << 20, 2, 100);
    const auto t1 = c.insert_text("k1", "aaaa");
    expect(t1 && *t1 == "aaaa" && c.find_text("k1") == t1 && c.find_text("k2") == nullptr, "text cache: a miss, then a hit");
    c.insert_text("k2", "bbbb");
    c.find_text("k1");                 // k1 the newest: k2 goes
    c.insert_text("k3", "cccc");
    ProgramCache::Stats s = c.stats();
    expect(c.find_text("k2") == nullptr && c.find_text("k1") == t1 && s.texts == 2 && s.text_evictions == 1 && s.text_bytes == 12,
           "text cache: the count bound evicts the least recently used: %zu texts, %zu bytes, %llu evictions", s.texts, s.text_bytes,
           static_cast<unsigned long long>(s.text_evictions));
    const auto big = c.insert_text("k4", std::string(200, 'x'));
    expect(big && big->size() == 200 && c.find_text("k4") == nullptr, "text cache: a text over the byte bound is handed back, not kept");
    c.insert_text("k5", std::string(96, 'y'));   // 98 bytes with its key: the others go
    s = c.stats();
    expect(s.text_bytes <= 100 && c.find_text("k5") != nullptr && c.find_text("k1") == nullptr, "text cache: the byte bound: %zu bytes",
           s.text_bytes);
    const auto again = c.insert_text("k5", "z");
    expect(again && again->size() == 96, "text cache: a key kept twice keeps its first text");
    expect(c.insert_text("", "w") && c.find_text("") == nullptr, "text cache: an empty key is not kept");
    s = c.stats();
    J sj(c.stats_json());
    expect(sj.ok && sj["text_hits"].as_int64() == static_cast<int64_t>(s.text_hits) && sj["texts"].as_int64() == static_cast<int64_t>(s.texts),
           "text cache: stats_json %s", c.stats_json().c_str());

    // what it saves: writing a tool set with length-limited strings against its key and a lookup
    ProgramCache g;
    std::string gbnf, err, param;
    double write_ms = 1e30, find_ms = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
        double t0 = now_ms();
        gbnf.clear();
        const bool ok = grammar_text(calls, text, ta, gbnf, err, param);
        write_ms = std::min(write_ms, now_ms() - t0);
        if (rep == 0) {
            expect(ok, "text cache: the tool set is written: %s", err.c_str());
            g.insert_text(key(calls, text, ta), gbnf);
        }
        t0 = now_ms();
        const auto found = g.find_text(key(calls, text, tb));
        find_ms = std::min(find_ms, now_ms() - t0);
        if (rep == 0) expect(found && *found == gbnf, "text cache: found by the other request's key");
    }
    std::printf("structured: a tool set with length-limited strings: %zu bytes of GBNF written in %.2f ms, key and lookup %.3f ms "
                "(best of 5)\n", gbnf.size(), write_ms, find_ms);
    expect(find_ms * 5 < write_ms, "text cache: key and lookup %.3f ms against writing %.2f ms", find_ms, write_ms);
}

// ---- D. the FakeEngine walking a grammar (toy Programs) -------------------------------------------------------------

struct Ran {
    std::vector<int32_t> ids;
    Finish fin;
    FakeEngine::Seen seen;
    bool ok = false;
};

Ran run(FakeEngine& fe, std::span<const int32_t> prompt, int32_t max_tokens, std::shared_ptr<const grammar::Program> program,
        Start start, int32_t trigger = -1, const ThinkControl* think = nullptr) {
    RequestSpec spec;
    spec.ids = prompt;
    spec.max_tokens = max_tokens;
    spec.grammar.program = std::move(program);
    spec.grammar.start = start;
    spec.grammar.trigger = trigger;
    if (think) spec.think = *think;
    Collect sink;
    Ran r;
    if (!fe.submit(spec, &sink)) return r;
    r.ok = sink.wait();
    r.ids = sink.ids();
    r.fin = sink.fin();
    r.seen = fe.seen().back();
    return r;
}

std::vector<int32_t> prompt_of(const text::Tokenizer& tok, const std::string& body) {
    chat::Encoder enc(tok);
    chat::Prompt p;
    std::string err;
    J j(body);
    if (!enc.encode(j.root(), p, &err)) std::printf("  cannot encode the test prompt: %s\n", err.c_str());
    return p.ids;
}

void test_fake_grammar(const text::Tokenizer& tok) {
    FakeOptions fo;
    fo.decode_tok_s = 100000;
    fo.prompt_tok_s = 1e7;
    fo.tokens_per_round = 8;
    FakeEngine fe(tok, fo);
    FakeOptions fc = fo;
    fc.think_control = true;
    FakeEngine fe_ctl(tok, fc);

    const std::vector<int32_t> off = prompt_of(tok, chat_body("hello fake:tokens=30", R"("reasoning_effort": "off")"));
    const std::vector<int32_t> on = prompt_of(tok, chat_body("hello fake:tokens=30 fake:think=5", R"("reasoning_effort": "high")"));
    std::vector<int32_t> answer;
    tok.encode(R"({"a": 1})", answer);
    std::vector<int32_t> seq = answer;
    seq.push_back(kImEnd);

    // without a grammar: the plan, and no grammar seen
    const Ran base = run(fe, off, 40, nullptr, Start::now);
    expect(base.ok && !base.seen.grammar && base.ids.size() == 31 && base.ids.back() == kImEnd, "fake without a grammar: %zu ids",
           base.ids.size());
    // now: the planned reply is refused and the grammar's ids written, through the list and through the bitmask
    int64_t differ = 0;   // the planned ids the grammar refuses: where the plan and the grammar's text differ
    for (size_t i = 0; i < seq.size() && i < base.ids.size(); ++i) differ += base.ids[i] != seq[i];
    for (bool mask : {false, true}) {
        const Ran r = run(fe, off, 40, std::make_shared<SeqProgram>(seq, mask), Start::now);
        expect(r.ok && r.ids == seq && r.fin.reason == FinishReason::stop && r.seen.grammar && r.seen.grammar_start == 0 &&
                   r.seen.grammar_refused == differ && r.seen.grammar_done,
               "fake grammar now (%s): \"%s\" refused %lld done %d", mask ? "mask" : "list", ids_text(tok, r.ids).c_str(),
               static_cast<long long>(r.seen.grammar_refused), r.seen.grammar_done);
    }
    // after_think: the thinking is free, the grammar starts after </think>
    {
        const Ran r = run(fe, on, 60, std::make_shared<SeqProgram>(seq, false), Start::after_think);
        const auto te = std::find(r.ids.begin(), r.ids.end(), kThinkEnd);
        const bool tail = te != r.ids.end() && std::vector<int32_t>(te + 1, r.ids.end()) == seq;
        expect(r.ok && te - r.ids.begin() == 5 && tail && r.seen.grammar_start == 1 && r.seen.grammar_done,
               "fake grammar after_think: \"%s\"", ids_text(tok, r.ids).c_str());
        // after_think on a prompt that does not think: at once
        const Ran r2 = run(fe, off, 40, std::make_shared<SeqProgram>(seq, false), Start::after_think);
        expect(r2.ok && r2.ids == seq, "fake grammar after_think, thinking off: \"%s\"", ids_text(tok, r2.ids).c_str());
    }
    // after_think with ThinkControl: the engine's wrap-up after 3 thinking tokens, its `after`, then the grammar
    {
        std::vector<int32_t> wrap{kThinkEnd}, close{kThinkEnd}, after;
        tok.encode("X", after);
        ThinkControl t;
        t.thinking = true;
        t.budget = 3;
        t.wrap = wrap;
        t.close = close;
        t.after = after;
        const Ran r = run(fe_ctl, on, 60, std::make_shared<SeqProgram>(seq, false), Start::after_think, -1, &t);
        std::vector<int32_t> want(r.ids.begin(), r.ids.begin() + std::min<size_t>(3, r.ids.size()));
        want.push_back(kThinkEnd);
        want.insert(want.end(), after.begin(), after.end());
        want.insert(want.end(), seq.begin(), seq.end());
        expect(r.ok && r.ids == want && r.seen.grammar_done, "fake grammar after the engine's wrap-up and after: \"%s\"",
               ids_text(tok, r.ids).c_str());
    }
    // on_trigger: the fake's own call to read_file; from <tool_call> on the grammar writes its body, then free again
    {
        const std::vector<int32_t> tools = prompt_of(
            tok, chat_body("read it", R"("reasoning_effort": "off", "tools": [{"type": "function", "function": {"name": "read_file", )"
                                      R"("parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}])"));
        std::vector<int32_t> body;
        tok.encode_with_special("\n<function=read_file>\n<parameter=path>\nother.txt\n</parameter>\n</function>\n</tool_call>", body);
        const Ran r = run(fe, tools, 80, std::make_shared<SeqProgram>(body, false), Start::on_trigger, kToolCall);
        const auto open = std::find(r.ids.begin(), r.ids.end(), kToolCall);   // after "\n", as this model writes a call
        const bool held = open != r.ids.end() && static_cast<size_t>(r.ids.end() - open - 1) >= body.size() &&
                          std::equal(body.begin(), body.end(), open + 1);
        expect(r.ok && open == r.ids.begin() + 1 && held && r.seen.grammar_start == 2 && r.seen.grammar_trigger == kToolCall &&
                   r.seen.grammar_done,
               "fake grammar on_trigger: \"%s\"", ids_text(tok, r.ids).c_str());
        // no trigger written: the grammar never starts
        const Ran r2 = run(fe, off, 40, std::make_shared<SeqProgram>(body, false), Start::on_trigger, kToolCall);
        expect(r2.ok && r2.ids == base.ids && r2.seen.grammar_refused == 0 && !r2.seen.grammar_done,
               "fake grammar on_trigger without a trigger: the plan");
    }
    // the fallbacks: the end token when allowed, else the first allowed id (here "!", id 0)
    {
        const Ran r = run(fe, off, 40, std::make_shared<DenyProgram>(std::vector<int32_t>{base.ids[0]}), Start::now);
        expect(r.ok && r.ids == std::vector<int32_t>{kImEnd} && r.fin.reason == FinishReason::stop,
               "fake grammar: a refused id becomes the end token when that is allowed: \"%s\"", ids_text(tok, r.ids).c_str());
        const Ran r2 = run(fe, off, 12, std::make_shared<DenyProgram>(std::vector<int32_t>{base.ids[0], kImEnd, kEndOfText}), Start::now);
        expect(r2.ok && r2.ids.size() == 12 && r2.ids[0] == 0 && r2.ids[1] == base.ids[1] && r2.fin.reason == FinishReason::length,
               "fake grammar: else the first allowed id; the cap cuts it (length): \"%s\"", ids_text(tok, r2.ids).c_str());
        const Ran r3 = run(fe, off, 12, std::make_shared<NoneProgram>(), Start::now);
        expect(r3.ok && r3.ids.empty() && r3.fin.reason == FinishReason::error, "fake grammar that allows nothing: an engine error");
    }
}

// ---- E. through the server ---------------------------------------------------------------------------------------

Reply post_reply(Rig& rig, std::string_view path, const std::string& body, int api, bool stream, int* status = nullptr,
                 std::string* raw = nullptr) {
    const HttpResult r = rig.post(path, body);
    if (status) *status = r.status;
    if (raw) *raw = r.body;
    Reply x;
    if (r.status != 200) {
        x.bad("HTTP " + std::to_string(r.status) + " " + r.body.substr(0, 300));
        return x;
    }
    if (stream) return api == 0 ? from_chat_stream(r.body) : api == 1 ? from_anthropic_stream(r.body) : from_responses_stream(r.body);
    J b(r.body);
    return api == 0 ? from_chat(b.root()) : api == 1 ? from_anthropic(b.root()) : from_responses(b.root());
}

// the refusals, and requests without a format or strict tools left alone
void test_refusals(const text::Tokenizer& tok) {
    FakeOptions fo;
    fo.decode_tok_s = 100000;
    fo.prompt_tok_s = 1e7;
    fo.tokens_per_round = 8;
    Rig rig(tok, fo);
    struct Case {
        const char* what;
        std::string path, body, param, text;
    };
    const std::string tools2 =
        R"("tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}, )"
        R"({"type": "function", "function": {"name": "run", "parameters": {"type": "object"}, "strict": "yes"}}])";
    const std::vector<Case> cases = {
        {"chat format not an object", "/v1/chat/completions", chat_body("hi", R"("response_format": 5)"), "response_format",
         "response_format: expected an object"},
        {"chat unknown format", "/v1/chat/completions", chat_body("hi", R"("response_format": {"type": "regex"})"), "response_format",
         "response_format.type"},
        {"chat schema not an object", "/v1/chat/completions",
         chat_body("hi", R"("response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": true}})"), "response_format",
         "response_format.json_schema.schema"},
        {"chat strict not a boolean", "/v1/chat/completions", chat_body("hi", tools2), "tools[1].function.strict", "tools[1].function.strict"},
        {"chat parallel_tool_calls", "/v1/chat/completions", chat_body("hi", R"("parallel_tool_calls": "no")"), "parallel_tool_calls",
         "parallel_tool_calls"},
        {"completions format", "/v1/completions", R"({"prompt": "hi", "response_format": {"type": "json_schema"}})", "response_format",
         "response_format.schema"},
        {"responses format without schema", "/v1/responses", R"({"input": "hi", "text": {"format": {"type": "json_schema", "name": "x"}}})",
         "text.format", "text.format.schema"},
        {"responses strict not a boolean", "/v1/responses",
         R"({"input": "hi", "tools": [{"type": "function", "name": "a", "strict": 1}]})", "tools[0].strict", "strict"},
        {"messages unknown format", "/v1/messages",
         R"({"max_tokens": 9, "messages": [{"role": "user", "content": "hi"}], "output_config": {"format": {"type": "xml"}}})",
         "output_config.format", "output_config.format.type"},
        {"messages beta format", "/v1/messages",
         R"({"max_tokens": 9, "messages": [{"role": "user", "content": "hi"}], "output_format": {"type": "json_schema"}})", "output_format",
         "output_format.schema"},
        {"messages strict not a boolean", "/v1/messages",
         R"({"max_tokens": 9, "messages": [{"role": "user", "content": "hi"}], "tools": [{"name": "a", "strict": "x"}]})",
         "tools[0].strict", "strict"},
    };
    for (const Case& c : cases) {
        const HttpResult r = rig.post(c.path, c.body);
        J b(r.body);
        const std::string msg(b["error"]["message"].as_string());
        expect(r.status == 400 && b["error"]["type"].as_string() == "invalid_request_error" && b["error"]["param"].as_string() == c.param &&
                   msg.find(c.text) != std::string::npos,
               "refusal %s: %d %s", c.what, r.status, r.body.substr(0, 300).c_str());
    }
    expect(rig.engine->counters().submitted == 0, "refusals reached the engine: %llu",
           static_cast<unsigned long long>(rig.engine->counters().submitted));

    // Without a format or a strict tool nothing changes: no grammar reaches the engine (auto with tools, required with
    // plain tools: the opening and the name mask as before, a format with required plain tools: the same)
    const std::string plain =
        R"("tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": )"
        R"({"path": {"type": "string"}}, "required": ["path"]}}}, {"type": "function", "function": {"name": "run", )"
        R"("parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}])";
    const std::pair<const char*, std::string> free_cases[] = {
        {"plain tools, auto", plain + R"(, "reasoning_effort": "off")"},
        {"plain tools, required", plain + R"(, "tool_choice": "required", "reasoning_effort": "off")"},
        {"plain tools, required, json_object", plain + R"(, "tool_choice": "required", "reasoning_effort": "off", "response_format": {"type": "json_object"})"},
        {"format text", R"("reasoning_effort": "off", "response_format": {"type": "text"})"},
    };
    for (const auto& [what, extra] : free_cases) {
        const Reply x = post_reply(rig, "/v1/chat/completions", chat_body("weather", extra), 0, false);
        const FakeEngine::Seen s = rig.engine->seen().back();
        expect(x.ok && !s.grammar, "no grammar for %s: %s grammar %d", what, x.why.c_str(), s.grammar);
    }

    // A request that needs a grammar is served (section F checks how)
    struct Need {
        const char* what;
        std::string path, body;
    };
    const std::string strict1 =
        R"("tools": [{"type": "function", "function": {"name": "read_file", "strict": true, "parameters": {"type": "object", )"
        R"("properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": false}}}])";
    const std::vector<Need> needs = {
        {"chat json_object", "/v1/chat/completions",
         chat_body("hi fake:say={\"a\": 1}", R"("reasoning_effort": "off", "response_format": {"type": "json_object"})")},
        {"chat strict tool", "/v1/chat/completions", chat_body("read it", strict1 + R"(, "reasoning_effort": "off")")},
        {"responses json_object", "/v1/responses", R"({"input": "hi fake:say={}", "text": {"format": {"type": "json_object"}}})"},
    };
    for (const Need& n : needs) {
        const HttpResult r = rig.post(n.path, n.body);
        expect(r.status == 200 && rig.engine->seen().back().grammar, "%s: %d %s", n.what, r.status, r.body.substr(0, 300).c_str());
    }
}

// ---- F. end to end with the real writers and compiler -----------------------------------------------------------

// a small JSON check: an object with "city" a string and "temp" an integer, nothing else
bool city(const std::string& content, std::string* why = nullptr) {
    J j(content);
    const bool ok = j.ok && j.root().is_object() && j["city"].is_string() && j["temp"].is_int64() && j.root().size() == 2;
    if (!ok && why) *why = content.substr(0, 200);
    return ok;
}

void test_end_to_end(const text::Tokenizer& tok) {
    const std::string schema =
        R"({"type": "object", "properties": {"city": {"type": "string"}, "temp": {"type": "integer"}}, "required": ["city", "temp"], )"
        R"("additionalProperties": false})";
    const std::string rf = R"("response_format": {"type": "json_schema", "json_schema": {"name": "weather", "strict": true, "schema": )" +
                           schema + "}}";
    // fake:say runs to the end of the message: other directives go before it
    const std::string json_say = " fake:say={\"city\": \"Oslo\", \"temp\": 3}";
    const std::string say = "weather fake:nocall" + json_say;
    const std::string strict_tools =
        R"("tools": [{"type": "function", "function": {"name": "read_file", "strict": true, "parameters": {"type": "object", )"
        R"("properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": false}}}, )"
        R"({"type": "function", "function": {"name": "run", "strict": true, "parameters": {"type": "object", "properties": )"
        R"({"command": {"type": "string"}}, "required": ["command"], "additionalProperties": false}}}])";
    for (int mode = 0; mode < 2; ++mode) {
        const bool ctl = mode == 1;
        const char* m = ctl ? "engine" : "server";
        FakeOptions fo;
        fo.decode_tok_s = 100000;
        fo.prompt_tok_s = 1e7;
        fo.tokens_per_round = 8;
        fo.think_control = ctl;
        Rig rig(tok, fo);
        auto last = [&] { return rig.engine->seen().back(); };
        std::string why;
        {   // json_object and json_schema answers
            Reply x = post_reply(rig, "/v1/chat/completions", chat_body(say, R"("reasoning_effort": "off", "response_format": {"type": "json_object"})"), 0, false);
            FakeEngine::Seen s = last();
            expect(x.ok && city(x.content, &why) && x.stop == "stop" && s.grammar && s.grammar_start == 0 && s.grammar_refused == 0 && s.grammar_done,
                   "%s: chat json_object: %s %s start %d refused %lld", m, x.why.c_str(), why.c_str(), s.grammar_start,
                   static_cast<long long>(s.grammar_refused));
            for (int stream = 0; stream < 2; ++stream) {
                x = post_reply(rig, "/v1/chat/completions", chat_body(say, R"("reasoning_effort": "off", )" + rf + (stream ? R"(, "stream": true, "stream_options": {"include_usage": true})" : "")), 0, stream != 0);
                s = last();
                expect(x.ok && city(x.content, &why) && x.stop == "stop" && x.output > 0 && s.grammar_start == 0 && s.grammar_done,
                       "%s: chat json_schema%s: %s %s", m, stream ? ", streamed" : "", x.why.c_str(), why.c_str());
            }
            // thinking: one pass, the grammar after </think>
            x = post_reply(rig, "/v1/chat/completions", chat_body("weather fake:nocall fake:think=6" + json_say, R"("reasoning_effort": "high", )" + rf), 0, false);
            s = last();
            expect(x.ok && city(x.content, &why) && !x.reasoning.empty() && s.grammar_start == 1 && s.grammar_done,
                   "%s: chat json_schema, thinking: %s %s start %d", m, x.why.c_str(), why.c_str(), s.grammar_start);
            // the budget ends the thinking: by the engine in the same pass, or by the server in a second pass that starts
            // the grammar at once
            const size_t before = rig.engine->seen().size();
            x = post_reply(rig, "/v1/chat/completions",
                           chat_body("weather fake:nocall fake:think=400" + json_say, R"("reasoning_effort": "high", "reasoning_budget_tokens": 8, )" + rf), 0, false);
            const std::vector<FakeEngine::Seen> seen = rig.engine->seen();
            const size_t passes = seen.size() - before;
            expect(x.ok && city(x.content, &why) && passes == (ctl ? 1u : 2u) && seen.back().grammar_start == (ctl ? 1 : 0) &&
                       seen.back().grammar_done,
                   "%s: json_schema after the budget's wrap-up: %s %s, %zu passes, last start %d", m, x.why.c_str(), why.c_str(), passes,
                   seen.back().grammar_start);
            // an answer the grammar refuses, cut by the cap: cut JSON, finish_reason length. The fake then writes the
            // smallest id allowed, which in this vocabulary is a tab as long as the grammar takes blanks before "{"
            x = post_reply(rig, "/v1/chat/completions", chat_body("weather fake:nocall fake:say=hello there", R"("reasoning_effort": "off", "max_tokens": 30, )" + rf), 0, false);
            s = last();
            expect(x.ok && x.stop == "length" && x.content.find('{') == x.content.find_first_not_of('\t') && x.content.find('{') != std::string::npos && s.grammar_refused >= 1,
                   "%s: a refused answer cut by the cap: %s stop %s \"%s\"", m, x.why.c_str(), x.stop.c_str(), x.content.substr(0, 60).c_str());
            // Responses and Messages, plain and streamed
            for (int stream = 0; stream < 2; ++stream) {
                const std::string st = stream ? R"(, "stream": true)" : "";
                x = post_reply(rig, "/v1/responses",
                               R"({"input": ")" + std::string("weather fake:nocall fake:say={\\\"city\\\": \\\"Oslo\\\", \\\"temp\\\": 3}") +
                                   R"(", "reasoning": {"effort": "none"}, "text": {"format": {"type": "json_schema", "name": "w", "strict": true, "schema": )" +
                                   schema + "}}" + st + "}",
                               2, stream != 0);
                expect(x.ok && city(x.content, &why) && x.stop == "completed", "%s: responses text.format%s: %s %s", m,
                       stream ? ", streamed" : "", x.why.c_str(), why.c_str());
                x = post_reply(rig, "/v1/messages",
                               R"({"max_tokens": 200, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": ")" +
                                   std::string("weather fake:nocall fake:say={\\\"city\\\": \\\"Oslo\\\", \\\"temp\\\": 3}") +
                                   R"("}], "output_config": {"format": {"type": "json_schema", "schema": )" + schema + "}}" + st + "}",
                               1, stream != 0);
                expect(x.ok && city(x.content, &why) && x.stop == "end_turn", "%s: messages output_config.format%s: %s %s", m,
                       stream ? ", streamed" : "", x.why.c_str(), why.c_str());
            }
            // the caches: the same format again finds its text and its Program
            const J m0(rig.get("/metrics").body);
            const int64_t hits = m0["engine"]["grammar"]["hits"].as_int64(), text_hits = m0["engine"]["grammar"]["text_hits"].as_int64();
            post_reply(rig, "/v1/chat/completions", chat_body(say, R"("reasoning_effort": "off", )" + rf), 0, false);
            const J mj(rig.get("/metrics").body);
            expect(mj["engine"]["grammar"]["hits"].as_int64() == hits + 1 && mj["engine"]["grammar"]["programs"].as_int64() >= 1 &&
                       mj["engine"]["grammar"]["text_hits"].as_int64() == text_hits + 1,
                   "%s: the same grammar again is a cache hit: %s", m, dump(mj["engine"]["grammar"]).c_str());
            // an invalid schema: 400 naming the field and the schema's path
            for (int api = 0; api < 3; ++api) {
                const std::string bad = R"({"type": "object", "properties": {"a": {"type": "banana"}}})";
                const std::string body =
                    api == 0 ? chat_body("hi", R"("response_format": {"type": "json_schema", "json_schema": {"name": "x", "strict": true, "schema": )" + bad + "}}")
                    : api == 1 ? R"({"max_tokens": 9, "messages": [{"role": "user", "content": "hi"}], "output_config": {"format": {"type": "json_schema", "schema": )" + bad + "}}}"
                               : R"({"input": "hi", "text": {"format": {"type": "json_schema", "name": "x", "strict": true, "schema": )" + bad + "}}}";
                const HttpResult r = rig.post(api == 0 ? "/v1/chat/completions" : api == 1 ? "/v1/messages" : "/v1/responses", body);
                J b(r.body);
                const char* want = api == 0 ? "response_format" : api == 1 ? "output_config.format" : "text.format";
                expect(r.status == 400 && b["error"]["param"].as_string() == want &&
                           b["error"]["message"].as_string().find("#/properties/a") != std::string_view::npos,
                       "%s: an invalid schema (%s): %d %s", m, want, r.status, r.body.substr(0, 300).c_str());
            }
        }
        {   // strict tools and response_format with tools
            // auto: the fake's own call to read_file, held from <tool_call> on
            for (int think = 0; think < 2; ++think) {
                Reply x = post_reply(rig, "/v1/chat/completions",
                                     chat_body("read it fake:think=4", strict_tools + (think ? R"(, "reasoning_effort": "high")" : R"(, "reasoning_effort": "off")")),
                                     0, false);
                FakeEngine::Seen s = last();
                expect(x.ok && x.calls.size() == 1 && x.calls[0].name == "read_file" && x.calls[0].args == R"({"path":"fake"})" &&
                           x.stop == "tool_calls" && s.grammar_start == 2 && s.grammar_trigger == kToolCall && s.grammar_done,
                       "%s: strict tool, auto, thinking %d: %s calls %zu stop %s start %d", m, think, x.why.c_str(), x.calls.size(),
                       x.stop.c_str(), s.grammar_start);
            }
            {   // not parallel: the engine ends the reply at the call's </tool_call> (RequestSpec::one_call), before the
                // call's grammar, which goes on to <|im_end|>, is done
                const Reply x = post_reply(rig, "/v1/chat/completions",
                                           chat_body("read it", strict_tools + R"(, "reasoning_effort": "off", "parallel_tool_calls": false)"), 0, false);
                const FakeEngine::Seen s = last();
                expect(x.ok && x.calls.size() == 1 && x.stop == "tool_calls" && s.one_call && s.grammar_refused == 0,
                       "%s: strict tool, auto, not parallel: %s calls %zu stop %s one_call %d", m, x.why.c_str(), x.calls.size(),
                       x.stop.c_str(), s.one_call);
            }
            // required and named: the grammar starts with <tool_call> itself, no forced opening, no name mask
            for (int stream = 0; stream < 2; ++stream) {
                for (const char* choice : {R"("required")", R"({"type": "function", "function": {"name": "read_file"}})"}) {
                    for (int par = 0; par < 2; ++par) {
                        const Reply x = post_reply(
                            rig, "/v1/chat/completions",
                            chat_body("read it", strict_tools + R"(, "reasoning_effort": "off", "tool_choice": )" + choice +
                                                     (par ? R"(, "parallel_tool_calls": false)" : "") + (stream ? R"(, "stream": true)" : "")),
                            0, stream != 0);
                        const FakeEngine::Seen s = last();
                        // one call wanted (named, or not parallel): the engine's stop at </tool_call> ends it before the
                        // grammar's <|im_end|>
                        const bool one = par || choice[0] == '{';
                        expect(x.ok && x.calls.size() == 1 && x.calls[0].name == "read_file" && x.stop == "tool_calls" && s.grammar &&
                                   s.grammar_start == 0 && s.call_names == 0 && s.one_call == one && (one || s.grammar_done),
                               "%s: strict tool_choice %s%s%s: %s calls %zu stop %s start %d names %zu", m, choice,
                               par ? ", not parallel" : "", stream ? ", streamed" : "", x.why.c_str(), x.calls.size(), x.stop.c_str(),
                               s.grammar_start, s.call_names);
                    }
                }
            }
            // thinking with a forced strict call: after </think>
            Reply x = post_reply(rig, "/v1/chat/completions",
                                 chat_body("read it fake:think=4", strict_tools + R"(, "reasoning_effort": "high", "tool_choice": "required")"), 0, false);
            expect(x.ok && x.calls.size() == 1 && last().grammar_start == 1, "%s: strict required, thinking: %s calls %zu start %d", m,
                   x.why.c_str(), x.calls.size(), last().grammar_start);
            // Messages any and Responses required with strict tools
            x = post_reply(rig, "/v1/messages",
                           R"({"max_tokens": 300, "thinking": {"type": "disabled"}, "tool_choice": {"type": "any"}, "messages": [{"role": "user", "content": "read it"}], )"
                           R"("tools": [{"name": "read_file", "strict": true, "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, )"
                           R"("required": ["path"], "additionalProperties": false}}]})",
                           1, false);
            expect(x.ok && x.calls.size() == 1 && x.stop == "tool_use" && last().grammar, "%s: messages strict any: %s", m, x.why.c_str());
            x = post_reply(rig, "/v1/responses",
                           R"({"input": "read it", "reasoning": {"effort": "none"}, "tool_choice": "required", "tools": [{"type": "function", )"
                           R"("name": "read_file", "strict": true, "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, )"
                           R"("required": ["path"], "additionalProperties": false}}]})",
                           2, false);
            expect(x.ok && x.calls.size() == 1 && last().grammar, "%s: responses strict required: %s", m, x.why.c_str());
            // response_format with tools: the JSON answer (fake:nocall) or a call (the fake's default)
            x = post_reply(rig, "/v1/chat/completions", chat_body(say, strict_tools + R"(, "reasoning_effort": "off", )" + rf), 0, false);
            expect(x.ok && city(x.content, &why) && x.calls.empty() && last().grammar_start == 0, "%s: format with tools, the answer: %s %s",
                   m, x.why.c_str(), why.c_str());
            x = post_reply(rig, "/v1/chat/completions", chat_body("read it", strict_tools + R"(, "reasoning_effort": "off", )" + rf), 0, false);
            expect(x.ok && x.calls.size() == 1 && x.stop == "tool_calls", "%s: format with tools, a call: %s calls %zu", m, x.why.c_str(),
                   x.calls.size());
            // a strict tool's invalid schema: 400 naming the tool's parameters
            const HttpResult r = rig.post("/v1/chat/completions",
                                          chat_body("hi", R"("tools": [{"type": "function", "function": {"name": "a", "parameters": {"type": "object"}}}, )"
                                                          R"({"type": "function", "function": {"name": "b", "strict": true, "parameters": {"type": "object", )"
                                                          R"("properties": {"x": {"type": "banana"}}}}}])"));
            J b(r.body);
            expect(r.status == 400 && b["error"]["param"].as_string() == "tools[1].function.parameters",
                   "%s: a strict tool's invalid schema: %d %s", m, r.status, r.body.substr(0, 300).c_str());
        }
    }
}

}  // namespace

void test_structured(const text::Tokenizer& tok) {
    SectionClock clock("structured");
    const double t0 = now_ms();
    const chat::TokenIndex vocab(tok);
    const double index_ms = now_ms() - t0;
    std::printf("structured: token index %.0f ms\n", index_ms);
    test_built(vocab);
    test_format_fields();
    test_plans();
    test_cache(vocab);
    test_cache_single_flight(vocab);
    test_text_cache();
    test_fake_grammar(tok);
    test_refusals(tok);
    test_end_to_end(tok);
    clock.report("format fields of chat, Responses and Messages, strict tools, refusals and params, plans, the grammar text and "
                 "Program caches, the FakeEngine walking toy grammars, end to end");
}

}  // namespace fp4::server::test
