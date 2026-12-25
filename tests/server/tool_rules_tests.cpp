// tool_rules_tests.cpp - how many calls a reply may have and what a call to an unknown tool becomes (the findings 2-4
// of the Mistral fork's GitHub issue #8, brought to this server as the fork's pull request #10 has them), with the
// FakeEngine writing several calls (fake:calls=N) or a call to a name it is told (fake:callname=NAME): auto and
// tool_choice required let all the calls through (required with one tool too, after the server's opening),
// parallel_tool_calls false (chat, Responses) and Anthropic's disable_parallel_tool_use keep the first, a named choice
// keeps one; the same with strict tools (the grammar holds the count), and the grammar's limit and the server's cut
// each alone; a call inside the thinking of a named choice stays thinking; after a one-call reply the engine's stop
// at </tool_call> leaves the conversation cache as the next turn repeats it, and a cut stops the engine at once; a
// call to a tool the request does not offer is a call by default, the model's text with --unknown-calls-as-text,
// without tools, with tool_choice none, or when the name is no function name; a one-call reply whose first call went
// out as text goes on in a second pass to the real call after it (all three APIs), and ends at the cap without one; a
// Messages answer without streaming writes a call whose arguments are no JSON object as text.
#include <algorithm>
#include <memory>

#include "src/chat/chat.h"
#include "src/server/writers.h"
#include "tests/server/replies.h"

namespace fp4::server::test {

namespace {

std::string tool(std::string_view name, bool strict = false) {
    return R"({"type": "function", "function": {"name": ")" + std::string(name) + R"(", "description": "x", )" +
           (strict ? R"("strict": true, )" : "") +
           R"("parameters": {"type": "object", "properties": {"product": {"type": "string"}}, "required": ["product"]}}})";
}

std::string three(bool strict = false) {
    return "\"tools\": [" + tool("get_stock", strict) + ", " + tool("get_price", strict) + ", " + tool("get_delivery", strict) + "]";
}

const std::string kAll = "get_stock,get_price,get_delivery";

std::string names(const Reply& x) {
    std::string s;
    for (const Reply::Call& c : x.calls) s += (s.empty() ? "" : ",") + c.name;
    return s;
}

// One reply of any family (api 0 chat, 1 Messages, 2 Responses), plain or streamed; `status` gets the HTTP status.
Reply ask(Rig& rig, int api, const std::string& body, bool stream, int& status, std::string* raw = nullptr) {
    const char* path = api == 0 ? "/v1/chat/completions" : api == 1 ? "/v1/messages" : "/v1/responses";
    const HttpResult r = rig.post(path, body);
    status = r.status;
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

// The finish of a reply with calls, and of one without, in each family's words.
const char* calls_stop(int api) { return api == 0 ? "tool_calls" : api == 1 ? "tool_use" : "completed"; }
const char* text_stop(int api) { return api == 0 ? "stop" : api == 1 ? "end_turn" : "completed"; }

}  // namespace

void test_tool_rules(const text::Tokenizer& tok) {
    SectionClock clock("toolrules");
    FakeOptions fo;
    fo.decode_tok_s = 50000;
    fo.prompt_tok_s = 1e7;
    fo.tokens_per_round = 8;
    int requests = 0;

    // How many calls: chat, both thinking paths (the server's passes and the engine's ThinkControl), thinking off and
    // on, plain and streamed.
    for (int ctl = 0; ctl < 2; ++ctl) {
        fo.think_control = ctl != 0;
        Rig rig(tok, fo);
        struct Case {
            const char* what;
            std::string extra;
            std::string want;   // the calls' names
        };
        const std::string one = "\"tools\": [" + tool("get_stock") + "]";
        const Case cases[] = {
            {"auto", three(), kAll},
            {"auto, parallel_tool_calls true", three() + R"(, "parallel_tool_calls": true)", kAll},
            {"auto, parallel_tool_calls false", three() + R"(, "parallel_tool_calls": false)", "get_stock"},
            {"required", three() + R"(, "tool_choice": "required")", kAll},
            {"required, parallel_tool_calls true", three() + R"(, "tool_choice": "required", "parallel_tool_calls": true)", kAll},
            {"required, parallel_tool_calls false", three() + R"(, "tool_choice": "required", "parallel_tool_calls": false)", "get_stock"},
            {"required with one tool (the server's opening names it)", one + R"(, "tool_choice": "required")",
             "get_stock,get_stock,get_stock"},
            {"required with one tool, parallel_tool_calls false", one + R"(, "tool_choice": "required", "parallel_tool_calls": false)",
             "get_stock"},
            {"named", three() + R"(, "tool_choice": {"type": "function", "function": {"name": "get_price"}})", "get_price"},
            {"named, parallel_tool_calls false",
             three() + R"(, "tool_choice": {"type": "function", "function": {"name": "get_price"}}, "parallel_tool_calls": false)",
             "get_price"},
        };
        for (const Case& c : cases) {
            for (const char* effort : {"none", "high"}) {
                for (int stream = 0; stream < 2; ++stream) {
                    const std::string body = chat_body("Stock, price and delivery of the blue kettle. fake:calls=3 fake:think=4",
                                                       c.extra + R"(, "max_tokens": 600, "reasoning_effort": ")" + effort + "\"" +
                                                           (stream ? R"(, "stream": true)" : ""));
                    int status = 0;
                    const Reply x = ask(rig, 0, body, stream != 0, status);
                    ++requests;
                    expect(x.ok && names(x) == c.want && x.stop == "tool_calls" && x.content.empty(),
                           "toolrules: %s (effort %s%s%s): calls '%s', want '%s', finish %s, content '%s' %s", c.what, effort,
                           stream ? ", streamed" : "", ctl ? ", ThinkControl" : "", names(x).c_str(), c.want.c_str(),
                           x.stop.c_str(), x.content.c_str(), x.why.c_str());
                }
            }
        }
        // Anthropic Messages: tool_choice auto / any / tool, with and without disable_parallel_tool_use
        const std::string mt = R"({"name": "%s", "input_schema": {"type": "object", "properties": {"product": {"type": "string"}}}})";
        auto mtool = [&](std::string_view n) {
            std::string s = mt;
            s.replace(s.find("%s"), 2, n);
            return s;
        };
        const std::string mtools = "\"tools\": [" + mtool("get_stock") + ", " + mtool("get_price") + ", " + mtool("get_delivery") + "]";
        struct MCase {
            const char* choice;
            std::string want;
        };
        const MCase mcases[] = {
            {R"({"type": "auto"})", kAll},
            {R"({"type": "auto", "disable_parallel_tool_use": false})", kAll},
            {R"({"type": "auto", "disable_parallel_tool_use": true})", "get_stock"},
            {R"({"type": "any"})", kAll},
            {R"({"type": "any", "disable_parallel_tool_use": true})", "get_stock"},
            {R"({"type": "tool", "name": "get_delivery"})", "get_delivery"},
        };
        for (const MCase& c : mcases) {
            for (int think = 0; think < 2; ++think) {
                for (int stream = 0; stream < 2; ++stream) {
                    const std::string body =
                        R"({"model": "x", "max_tokens": 600, "messages": [{"role": "user", "content": "Stock, price and delivery. fake:calls=3"}], )" +
                        mtools + R"(, "tool_choice": )" + c.choice +
                        (think ? R"(, "thinking": {"type": "enabled", "budget_tokens": 200})" : R"(, "thinking": {"type": "disabled"})") +
                        (stream ? R"(, "stream": true)" : "") + "}";
                    int status = 0;
                    const Reply x = ask(rig, 1, body, stream != 0, status);
                    ++requests;
                    expect(x.ok && names(x) == c.want && x.stop == "tool_use",
                           "toolrules: messages tool_choice %s (thinking %d%s%s): tool_use '%s', want '%s', stop %s %s", c.choice,
                           think, stream ? ", streamed" : "", ctl ? ", ThinkControl" : "", names(x).c_str(), c.want.c_str(),
                           x.stop.c_str(), x.why.c_str());
                }
            }
        }
        // Responses: parallel_tool_calls (echoed in the response) and tool_choice required
        const std::string rt = R"({"type": "function", "name": "%s", "parameters": {"type": "object", "properties": {"product": {"type": "string"}}}})";
        auto rtool = [&](std::string_view n) {
            std::string s = rt;
            s.replace(s.find("%s"), 2, n);
            return s;
        };
        const std::string rtools = "\"tools\": [" + rtool("get_stock") + ", " + rtool("get_price") + ", " + rtool("get_delivery") + "]";
        for (const char* choice : {"auto", "required"}) {
            for (const char* parallel : {"true", "false"}) {
                for (int stream = 0; stream < 2; ++stream) {
                    const std::string body = R"({"model": "x", "max_output_tokens": 600, "input": "Stock, price and delivery. fake:calls=3", )" +
                                             rtools + R"(, "reasoning": {"effort": "none"}, "tool_choice": ")" + choice +
                                             R"(", "parallel_tool_calls": )" + parallel + (stream ? R"(, "stream": true)" : "") + "}";
                    int status = 0;
                    std::string raw;
                    const Reply x = ask(rig, 2, body, stream != 0, status, &raw);
                    const bool single = std::string_view(parallel) == "false";
                    const bool echo = stream || J(raw)["parallel_tool_calls"].as_bool() == !single;
                    ++requests;
                    expect(x.ok && names(x) == (single ? "get_stock" : kAll) && x.stop == "completed" && echo,
                           "toolrules: responses tool_choice %s, parallel_tool_calls %s%s%s: function_call '%s' %s", choice,
                           parallel, stream ? ", streamed" : "", ctl ? ", ThinkControl" : "", names(x).c_str(), x.why.c_str());
                }
            }
        }
    }

    // Strict tools: the grammar holds the count (auto: each call the model opens; required and named: calls only).
    {
        fo.think_control = false;
        Rig rig(tok, fo);
        struct Case {
            const char* what;
            std::string extra;
            std::string want;
        };
        const Case cases[] = {
            {"strict, auto", three(true), kAll},
            {"strict, auto, parallel_tool_calls false", three(true) + R"(, "parallel_tool_calls": false)", "get_stock"},
            {"strict, required", three(true) + R"(, "tool_choice": "required")", kAll},
            {"strict, required, parallel_tool_calls false", three(true) + R"(, "tool_choice": "required", "parallel_tool_calls": false)",
             "get_stock"},
            {"strict, named (the grammar allows one call)", three(true) + R"(, "tool_choice": {"type": "function", "function": {"name": "get_stock"}})",
             "get_stock"},
        };
        for (const Case& c : cases) {
            for (const char* effort : {"none", "high"}) {
                for (int stream = 0; stream < 2; ++stream) {
                    const std::string body = chat_body("Stock, price and delivery. fake:calls=3 fake:think=4",
                                                       c.extra + R"(, "max_tokens": 600, "reasoning_effort": ")" + effort + "\"" +
                                                           (stream ? R"(, "stream": true)" : ""));
                    int status = 0;
                    const Reply x = ask(rig, 0, body, stream != 0, status);
                    const FakeEngine::Seen s = rig.engine->seen().back();
                    ++requests;
                    expect(x.ok && names(x) == c.want && x.stop == "tool_calls" && s.grammar,
                           "toolrules: %s (effort %s%s): calls '%s', want '%s', finish %s, grammar %d %s", c.what, effort,
                           stream ? ", streamed" : "", names(x).c_str(), c.want.c_str(), x.stop.c_str(), s.grammar, x.why.c_str());
                }
            }
        }
    }

    // Strict and named, each of the two limits alone, with one strict tool, so that fake:calls=3 writes three calls to
    // the named tool: (a) the grammar's max_calls (the fake ignores RequestSpec::one_call; the server's cut comes
    // later than the grammar, which refuses the second <tool_call> in the round that wrote the first call's end);
    // (b) the server's cut (the fake ignores the grammar and one_call and writes all three calls).
    {
        FakeOptions lone = fo;
        lone.think_control = false;
        lone.tokens_per_round = 64;
        lone.ignore_one_call = true;
        const std::string body_extra = "\"tools\": [" + tool("get_stock", true) +
                                       R"(], "tool_choice": {"type": "function", "function": {"name": "get_stock"}}, "max_tokens": 600)";
        for (int alone = 0; alone < 2; ++alone) {
            lone.ignore_grammar = alone == 1;
            Rig rig(tok, lone);
            for (const char* effort : {"none", "high"}) {
                int status = 0;
                const Reply x = ask(rig, 0, chat_body("Stock of the kettle. fake:calls=3 fake:think=4",
                                                      body_extra + R"(, "reasoning_effort": ")" + effort + "\""),
                                    false, status);
                const FakeEngine::Seen s = rig.engine->seen().back();
                ++requests;
                const bool by_grammar = s.grammar && s.grammar_refused >= 1 && s.grammar_done;
                const bool by_cut = s.grammar && s.grammar_refused == 0 && !s.grammar_done;
                expect(x.ok && names(x) == "get_stock" && x.stop == "tool_calls" && (alone ? by_cut : by_grammar),
                       "toolrules: strict, named, %s alone (effort %s): calls '%s', finish %s, grammar refused %lld done %d %s",
                       alone ? "the server's cut" : "the grammar's max_calls", effort, names(x).c_str(), x.stop.c_str(),
                       static_cast<long long>(s.grammar_refused), s.grammar_done, x.why.c_str());
            }
        }
    }

    // A call inside the thinking of a request that forces its call (named) is reasoning: the reply's one call is the
    // named one after </think>, not the one the model thought about (both thinking paths).
    for (int ctl = 0; ctl < 2; ++ctl) {
        FakeOptions t = fo;
        t.think_control = ctl != 0;
        Rig rig(tok, t);
        for (int stream = 0; stream < 2; ++stream) {
            int status = 0;
            const Reply x = ask(rig, 0,
                                chat_body("Price of the kettle. fake:thinkcall=get_delivery fake:think=4",
                                          three() + R"(, "tool_choice": {"type": "function", "function": {"name": "get_price"}}, )"
                                                    R"("max_tokens": 600, "reasoning_effort": "high")" +
                                              std::string(stream ? R"(, "stream": true)" : "")),
                                stream != 0, status);
            ++requests;
            expect(x.ok && names(x) == "get_price" && x.stop == "tool_calls" &&
                       x.reasoning.find("<tool_call>\n<function=get_delivery>") != std::string::npos,
                   "toolrules: a call inside the thinking of a named choice (%s%s): calls '%s', finish %s, reasoning '%s' %s",
                   ctl ? "ThinkControl" : "the server's passes", stream ? ", streamed" : "", names(x).c_str(), x.stop.c_str(),
                   x.reasoning.substr(0, 120).c_str(), x.why.c_str());
        }
    }

    // One call wanted (parallel_tool_calls false, named, required and not parallel): the engine ends the reply at the
    // first </tool_call> (RequestSpec::one_call), so the conversation cache holds the reply as the next turn's prompt
    // repeats it: that turn finds no divergence (/metrics engine.cache.divergences) and the whole first exchange
    // cached. The fake writes 64 ids a round, so without the stop the round that ends the first call writes the
    // second as well. Thinking off: the fake's thinking is not laid out as the template writes it.
    for (int ctl = 0; ctl < 2; ++ctl) {
        FakeOptions t = fo;
        t.think_control = ctl != 0;
        t.tokens_per_round = 64;
        Rig rig(tok, t);
        struct Case {
            const char* what;
            std::string extra;
            const char* want;
        };
        const Case cases[] = {
            {"auto, parallel_tool_calls false", R"("parallel_tool_calls": false)", "get_stock"},
            {"named", R"("tool_choice": {"type": "function", "function": {"name": "get_price"}})", "get_price"},
            {"required, parallel_tool_calls false", R"("tool_choice": "required", "parallel_tool_calls": false)", "get_stock"},
        };
        int salt = 0;
        for (const Case& c : cases) {
            const std::string user = "Stock, price and delivery of the kettle. fake:calls=3";
            const std::string common = three() + ", " + c.extra + R"(, "max_tokens": 600, "reasoning_effort": "none", "cache_salt": "next-)" +
                                       std::to_string(ctl) + "-" + std::to_string(++salt) + "\"";
            int status = 0;
            const Reply x = ask(rig, 0, chat_body(user, common), false, status);
            const bool one_call = rig.engine->seen().back().one_call;
            const J m0(rig.get("/metrics").body);
            const int64_t d0 = m0["engine"]["cache"]["divergences"].as_int64(), l0 = m0["engine"]["cache"]["lookups"].as_int64();
            std::string args;
            json::dump(json::Value::string(x.calls.empty() ? std::string("{}") : x.calls[0].args), args);
            std::string user_q;
            json::dump(json::Value::string(user), user_q);
            const std::string next =
                R"({"messages": [{"role": "user", "content": )" + user_q +
                R"(}, {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": ")" +
                (x.calls.empty() ? std::string("none") : x.calls[0].name) + R"(", "arguments": )" + args +
                R"(}}]}, {"role": "tool", "tool_call_id": "call_1", "content": "5 in stock"}], )" + common + "}";
            const Reply y = ask(rig, 0, next, false, status);
            int64_t d1 = -1;
            for (const double t0 = now_ms(); now_ms() - t0 < 2000;) {   // the fake publishes its counts after a round
                const J m1(rig.get("/metrics").body);
                d1 = m1["engine"]["cache"]["divergences"].as_int64();
                if (m1["engine"]["cache"]["lookups"].as_int64() > l0) break;   // the next turn's lookup is in
            }
            requests += 2;
            expect(x.ok && names(x) == c.want && one_call && y.ok && d1 == d0 && y.cached == x.input + x.output,
                   "toolrules: the next turn after a one-call reply (%s%s): calls '%s', one_call %d; divergences %lld -> %lld, "
                   "cached %lld of the first exchange's %lld + %lld %s %s",
                   c.what, ctl ? ", ThinkControl" : "", names(x).c_str(), one_call, static_cast<long long>(d0),
                   static_cast<long long>(d1), static_cast<long long>(y.cached), static_cast<long long>(x.input),
                   static_cast<long long>(x.output), x.why.c_str(), y.why.c_str());
        }
    }

    // A cut stops the engine at once: the server cancels right after the batch that holds it, not after its next wait.
    // The fake writes 4 ids every 6 ms and ignores one_call, so it writes on after the first call: what it wrote past
    // the server's count (the reply up to the cut) is the rest of that batch, at most 3 ids, when the cancel comes at
    // once; a cancel after the next wait (which the next batch ends, 6 ms later) lets it write a round more. The best
    // of three runs, so a busy machine that is late once does not fail it.
    {
        FakeOptions t = fo;
        t.think_control = false;
        t.tokens_per_round = 4;
        t.decode_tok_s = 4000.0 / 6.0;
        t.ignore_one_call = true;
        Rig rig(tok, t);
        int64_t best = 1 << 30;
        bool all_ok = true;
        for (int k = 0; k < 3; ++k) {
            int status = 0;
            const Reply x = ask(rig, 0, chat_body("Stock, price and delivery. fake:calls=3",
                                                  three() + R"(, "parallel_tool_calls": false, "max_tokens": 600, "reasoning_effort": "none")"),
                                false, status);
            const FakeEngine::Seen s = rig.engine->seen().back();
            ++requests;
            best = std::min(best, s.written - x.output);
            all_ok = all_ok && x.ok && names(x) == "get_stock" && x.output > 0;
        }
        expect(all_ok && best >= 0 && best <= 3,
               "toolrules: a cut stops the engine at once: %lld ids written past the cut at best (limit 3)", static_cast<long long>(best));
    }

    // A value that is no boolean is refused (as OpenAI and Anthropic do), in each family.
    {
        Rig rig(tok, fo);
        const HttpResult a = rig.post("/v1/chat/completions", chat_body("hi", three() + R"(, "parallel_tool_calls": "no")"));
        const HttpResult b = rig.post("/v1/messages", R"({"model": "x", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}], )"
                                                      R"("tools": [{"name": "a", "input_schema": {"type": "object"}}], )"
                                                      R"("tool_choice": {"type": "auto", "disable_parallel_tool_use": 1}})");
        const HttpResult c = rig.post("/v1/responses", R"({"input": "hi", "parallel_tool_calls": 0, "tools": [{"type": "function", "name": "a"}]})");
        requests += 3;
        expect(a.status == 400 && J(a.body)["error"]["param"].as_string() == "parallel_tool_calls" && b.status == 400 &&
                   J(b.body)["error"]["message"].as_string().find("disable_parallel_tool_use") != std::string_view::npos &&
                   c.status == 400 && J(c.body)["error"]["param"].as_string() == "parallel_tool_calls",
               "toolrules: no boolean: chat %d %s; messages %d %s; responses %d %s", a.status, a.body.substr(0, 160).c_str(),
               b.status, b.body.substr(0, 160).c_str(), c.status, c.body.substr(0, 160).c_str());
    }

    // A call to a tool the request does not offer ("terminal" with read_file and search_files offered).
    const std::string offered = "\"tools\": [" + tool("read_file") + ", " + tool("search_files") + "]";
    // "\n" before it: the model writes one before a call, and where no call follows it is text (src/chat/README.md)
    const std::string as_text = "\n<tool_call>\n<function=terminal>\n</function>\n</tool_call>";
    for (int option = 0; option < 2; ++option) {
        ServerConfig cfg;
        cfg.unknown_calls_as_text = option != 0;
        Rig rig(tok, fo, cfg);
        for (int api = 0; api < 3; ++api) {
            for (int think = 0; think < 2; ++think) {
                for (int stream = 0; stream < 2; ++stream) {
                    const std::string st = stream ? R"(, "stream": true)" : "";
                    const std::string user = "List the folder. fake:callname=terminal fake:think=4";
                    const std::string body =
                        api == 0 ? chat_body(user, offered + R"(, "max_tokens": 400, "reasoning_effort": ")" + (think ? "high" : "none") + "\"" + st)
                        : api == 1
                            ? R"({"model": "x", "max_tokens": 400, "messages": [{"role": "user", "content": ")" + user + R"("}], "tools": [)"
                                  R"({"name": "read_file", "input_schema": {"type": "object"}}, {"name": "search_files", "input_schema": {"type": "object"}}])" +
                                  (think ? R"(, "thinking": {"type": "enabled", "budget_tokens": 200})" : R"(, "thinking": {"type": "disabled"})") + st + "}"
                            : R"({"max_output_tokens": 400, "input": ")" + user + R"(", "tools": [{"type": "function", "name": "read_file"}, )"
                                  R"({"type": "function", "name": "search_files"}], "reasoning": {"effort": ")" + (think ? "high" : "none") + "\"}" + st + "}";
                    int status = 0;
                    const Reply x = ask(rig, api, body, stream != 0, status);
                    ++requests;
                    if (option)
                        expect(x.ok && x.calls.empty() && x.content == as_text && x.stop == text_stop(api),
                               "toolrules: unknown tool with --unknown-calls-as-text (api %d, thinking %d%s): text '%s', calls '%s', stop %s %s",
                               api, think, stream ? ", streamed" : "", x.content.c_str(), names(x).c_str(), x.stop.c_str(), x.why.c_str());
                    else
                        expect(x.ok && names(x) == "terminal" && x.content.empty() && x.stop == calls_stop(api),
                               "toolrules: unknown tool by default (api %d, thinking %d%s): a call: calls '%s', stop %s, text '%s' %s",
                               api, think, stream ? ", streamed" : "", names(x).c_str(), x.stop.c_str(), x.content.c_str(), x.why.c_str());
                }
            }
        }
        // Without tools, or with tool_choice none (the tools taken out), the client asked for no calls: the text.
        for (const char* extra : {R"("reasoning_effort": "none")", R"("reasoning_effort": "none", "tool_choice": "none", )"}) {
            const bool none = std::string_view(extra).find("tool_choice") != std::string_view::npos;
            for (int stream = 0; stream < 2; ++stream) {
                const std::string body = chat_body("List the folder. fake:callname=terminal",
                                                   std::string(extra) + (none ? offered : "") + (stream ? R"(, "stream": true)" : ""));
                int status = 0;
                const Reply x = ask(rig, 0, body, stream != 0, status);
                ++requests;
                expect(x.ok && x.calls.empty() && x.content == as_text && x.stop == "stop",
                       "toolrules: a call %s%s%s: text '%s', calls '%s', stop %s %s", none ? "with tool_choice none" : "without tools",
                       stream ? ", streamed" : "", option ? " (--unknown-calls-as-text)" : "", x.content.c_str(), names(x).c_str(),
                       x.stop.c_str(), x.why.c_str());
            }
        }
        // A name that is no function name (the model's thinking after <function=): the text, also with tools offered.
        {
            const std::string body = chat_body("List the folder.", offered + R"(, "reasoning_effort": "none")");
            J req(body);
            chat::Encoder enc(tok);
            chat::Prompt pr;
            std::string err;
            enc.encode(req.root(), pr, &err);
            const std::string written = "<tool_call>\n<function=I should list the folder first>\n</function>\n</tool_call>";
            std::vector<int32_t> reply;
            tok.encode_with_special(written + "<|im_end|>", reply);
            rig.engine->script(pr.ids, reply);
            for (int stream = 0; stream < 2; ++stream) {
                int status = 0;
                const Reply x = ask(rig, 0, stream ? body.substr(0, body.size() - 1) + R"(, "stream": true})" : body, stream != 0, status);
                ++requests;
                expect(x.ok && x.calls.empty() && x.content == written && x.stop == "stop",
                       "toolrules: a name that is no function name%s%s: text '%s', calls '%s', stop %s %s", stream ? ", streamed" : "",
                       option ? " (--unknown-calls-as-text)" : "", x.content.c_str(), names(x).c_str(), x.stop.c_str(), x.why.c_str());
            }
        }
    }
    // One call wanted, and the model's first call goes out as text (--unknown-calls-as-text with "terminal", or the
    // name "look first", no function name), then a real call to search_files: the engine stops at the text call's
    // </tool_call> (RequestSpec::one_call); the server goes on from there in one more pass, which keeps the stop, so
    // the real call is the reply's one call. The content is the text call; the "\n" the model wrote between it and the
    // real call is this template's separator before a call and no content (src/chat/README.md "Newlines before a call").
    // Thinking off on all three APIs (both thinking paths for chat: the first pass has one_call in both); chat with
    // the engine's ThinkControl and thinking on too. With max_tokens ending at the text call's </tool_call> there
    // is no room for another pass: finish length, the text call alone.
    {
        std::vector<int32_t> text_ids;
        tok.encode_with_special(as_text, text_ids);
        for (int variant = 0; variant < 2; ++variant) {
            ServerConfig cfg;
            cfg.unknown_calls_as_text = variant == 0;
            const std::string user = variant == 0 ? "List the folder. fake:callname=terminal fake:calls=2"
                                                  : "List the folder. fake:callname=look+first fake:calls=2";
            const std::string text_call = variant == 0 ? as_text : "\n<tool_call>\n<function=look first>\n</function>\n</tool_call>";
            const char* what = variant == 0 ? "--unknown-calls-as-text" : "a name that is no function name";
            for (int ctl = 0; ctl < 2; ++ctl) {
                FakeOptions t = fo;
                t.think_control = ctl != 0;
                Rig rig(tok, t, cfg);
                for (int api = 0; api < 3; ++api) {
                    for (int think = 0; think < 2; ++think) {
                        if (think && (api != 0 || !ctl)) continue;   // thinking: chat with ThinkControl only
                        if (ctl && !think && api != 0) continue;
                        for (int stream = 0; stream < 2; ++stream) {
                            const std::string st = stream ? R"(, "stream": true)" : "";
                            const std::string effort = think ? "high" : "none";
                            const std::string body =
                                api == 0 ? chat_body(user + (think ? " fake:think=4" : ""),
                                                     offered + R"(, "parallel_tool_calls": false, "max_tokens": 400, "reasoning_effort": ")" +
                                                         effort + "\"" + st)
                                : api == 1
                                    ? R"({"model": "x", "max_tokens": 400, "messages": [{"role": "user", "content": ")" + user +
                                          R"("}], "tools": [{"name": "read_file", "input_schema": {"type": "object"}}, )"
                                          R"({"name": "search_files", "input_schema": {"type": "object"}}], )"
                                          R"("tool_choice": {"type": "auto", "disable_parallel_tool_use": true}, "thinking": {"type": "disabled"})" +
                                          st + "}"
                                    : R"({"max_output_tokens": 400, "input": ")" + user +
                                          R"(", "tools": [{"type": "function", "name": "read_file"}, {"type": "function", "name": "search_files"}], )"
                                          R"("parallel_tool_calls": false, "reasoning": {"effort": "none"})" + st + "}";
                            const size_t n0 = rig.engine->seen().size();
                            int status = 0;
                            const Reply x = ask(rig, api, body, stream != 0, status);
                            const std::vector<FakeEngine::Seen> seen = rig.engine->seen();
                            const size_t passes = seen.size() - n0;
                            bool all_one_call = passes > 0;
                            for (size_t k = n0; k < seen.size(); ++k) all_one_call = all_one_call && seen[k].one_call;
                            ++requests;
                            expect(x.ok && x.content == text_call && names(x) == "search_files" && x.stop == calls_stop(api) &&
                                       passes == 2 && all_one_call,
                                   "toolrules: a text call, then a real call, one call wanted (%s, api %d%s%s%s): text '%s', calls '%s', "
                                   "stop %s, passes %zu, one_call in each %d %s",
                                   what, api, think ? ", thinking" : "", ctl ? ", ThinkControl" : "", stream ? ", streamed" : "",
                                   x.content.c_str(), names(x).c_str(), x.stop.c_str(), passes, all_one_call, x.why.c_str());
                        }
                    }
                }
                if (ctl || variant) continue;
                // the cap at the text call's </tool_call>: no room for another pass
                for (int stream = 0; stream < 2; ++stream) {
                    const size_t n0 = rig.engine->seen().size();
                    int status = 0;
                    const Reply x = ask(rig, 0,
                                        chat_body(user, offered + R"(, "parallel_tool_calls": false, "reasoning_effort": "none", "max_tokens": )" +
                                                            std::to_string(text_ids.size()) + (stream ? R"(, "stream": true)" : "")),
                                        stream != 0, status);
                    const size_t passes = rig.engine->seen().size() - n0;
                    ++requests;
                    expect(x.ok && x.content == as_text && x.calls.empty() && x.stop == "length" && passes == 1,
                           "toolrules: a text call at max_tokens %zu, one call wanted%s: text '%s', calls '%s', finish %s, passes %zu %s",
                           text_ids.size(), stream ? ", streamed" : "", x.content.c_str(), names(x).c_str(), x.stop.c_str(), passes,
                           x.why.c_str());
                }
            }
        }
    }

    // Messages without streaming, a call whose arguments are no JSON object (the parser always builds an object, so
    // the writer is fed directly): it goes out as the model wrote it, in a text block, and stop_reason is tool_use only
    // while a tool_use block remains; a call the cap cut off is left out as before.
    {
        struct Piece {
            std::string args, raw;
            bool complete;
        };
        struct WCase {
            const char* what;
            std::vector<Piece> calls;
            const char* reason;
            std::string want;   // the content blocks: t(text) u(name:input), then the stop_reason
        };
        const std::string raw42 = "<tool_call>\n<function=get_stock>\n42\n</function>\n</tool_call>";
        const std::string raw_broken = "<tool_call>\n<function=get_stock>\n<parameter=product>\nkettle\n</function>\n</tool_call>";
        const std::string raw_ok = "<tool_call>\n<function=get_stock>\n<parameter=product>\nkettle\n</parameter>\n</function>\n</tool_call>";
        const WCase wcases[] = {
            {"a bare value", {{"42", raw42, true}}, "tool_calls", "t(Let me look.) t(" + raw42 + ") end_turn"},
            {"broken JSON", {{R"({"product": "kettle")", raw_broken, true}}, "tool_calls", "t(Let me look.) t(" + raw_broken + ") end_turn"},
            {"an object, then a bare value", {{R"({"product":"kettle"})", raw_ok, true}, {"42", raw42, true}}, "tool_calls",
             "t(Let me look.) u(get_stock:{\"product\": \"kettle\"}) t(" + raw42 + ") tool_use"},
            {"an object", {{R"({"product":"kettle"})", raw_ok, true}}, "tool_calls", "t(Let me look.) u(get_stock:{\"product\": \"kettle\"}) tool_use"},
            {"a call the cap cut off", {{R"({"product":"ke)", "<tool_call>\n<function=get_stock>\n<parameter=product>\nke", false}},
             "length", "t(Let me look.) max_tokens"},
        };
        for (const WCase& c : wcases) {
            std::unique_ptr<Writer> w = make_anthropic_writer("x", 10);
            std::string out;
            w->begin(out);
            w->text(out, false, "Let me look.");
            uint32_t k = 0;
            for (const Piece& p : c.calls) {
                w->call_start(out, k, "toolu_" + std::to_string(k), "get_stock");
                w->call_args(out, k, p.args);
                w->call_end(out, k, p.complete, p.raw);
                ++k;
            }
            EndInfo e;
            e.reason = c.reason;
            const J b(w->body(e));
            std::string got;
            for (const json::Value& blk : b["content"].items()) {
                std::string input;
                if (blk["type"].as_string() == "tool_use") json::dump(blk["input"], input);
                got += blk["type"].as_string() == "text" ? "t(" + std::string(blk["text"].as_string()) + ") "
                       : blk["type"].as_string() == "tool_use"
                           ? "u(" + std::string(blk["name"].as_string()) + ":" + input + ") "
                           : "?(" + std::string(blk["type"].as_string()) + ") ";
            }
            got += b["stop_reason"].as_string();
            ++requests;
            expect(b.ok && got == c.want, "toolrules: messages without streaming, %s: '%s', want '%s'", c.what, got.c_str(),
                   c.want.c_str());
        }
    }

    clock.report(std::to_string(requests) +
                 " requests: auto and required let 3 calls through (required with one tool too), parallel_tool_calls false "
                 "and disable_parallel_tool_use keep 1, named keeps 1, strict tools alike (grammar and cut each alone); a "
                 "call in a named choice's thinking stays thinking; the next turn after a one-call reply finds no "
                 "divergence; a cut stops the engine at once; no booleans 400; an unknown tool a call by default, text "
                 "with --unknown-calls-as-text, without tools, with tool_choice none, or for a name that is no function name; "
                 "a one-call reply goes on past a text call to the real call in a second pass, and ends at the cap without one; "
                 "Messages without streaming: arguments that are no object go out as text, tool_use only with a tool_use block");
}

}  // namespace fp4::server::test
