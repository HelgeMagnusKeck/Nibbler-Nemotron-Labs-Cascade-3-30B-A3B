// Speed: encoding a 2 MB conversation (cold, from the cache, resent with a new message) against tokenizing its text
// alone, and the parser's tokens per second on long replies, including hostile ones that must stay linear.
#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "src/json/writer.h"
#include "tests/chat/check.h"

namespace fp4::chat::test {

namespace {

std::string jstr(std::string_view s) {
    std::string o = "\"";
    o.resize(1 + json::escape_bound(s.size()));
    o.resize(static_cast<size_t>(json::escape(o.data() + 1, s) - o.data()));
    return o + "\"";
}

// A coding agent's conversation of about `bytes`: a system prompt, tools, user turns, replies with thinking and
// calls, tool results with source code. The text comes from the repository's own sources and goldens.
std::string conversation(const std::string& repo, size_t bytes, int extra_messages = 0) {
    std::string src, all;
    for (const char* f : {"/src/chat/encoder.cpp", "/src/chat/parser.cpp", "/tests/golden/basalt/README.md",
                          "/src/json/README.md", "/src/text/README.md"})
        if (read_all(repo + f, src)) all += src;
    std::string req = "{\"model\": \"m\", \"tools\": [";
    for (int t = 0; t < 12; ++t)
        req += std::string(t ? "," : "") + "{\"type\": \"function\", \"function\": {\"name\": \"tool" + std::to_string(t) +
               "\", \"description\": \"Runs tool number " + std::to_string(t) + "\", \"parameters\": {\"type\": \"object\", "
               "\"properties\": {\"path\": {\"type\": \"string\"}, \"n\": {\"type\": \"integer\"}}}}}";
    req += "], \"messages\": [{\"role\": \"system\", \"content\": " + jstr(all.substr(0, 8000)) + "}";
    size_t at = 0, n = 0;
    const auto take = [&](size_t len) {
        if (at + len > all.size()) at = 0;
        std::string s = "[" + std::to_string(n) + "] ";   // every message unique, as in a real conversation
        s += all.substr(at, len);
        at += len;
        return s;
    };
    size_t size = req.size();
    while (size < bytes || extra_messages > 0) {
        if (size >= bytes) --extra_messages;
        std::string m;
        switch (n++ % 4) {
            case 0: m = "{\"role\": \"user\", \"content\": " + jstr(take(600)) + "}"; break;
            case 1:
                m = "{\"role\": \"assistant\", \"reasoning_content\": " + jstr(take(900)) + ", \"content\": " + jstr(take(200)) +
                    ", \"tool_calls\": [{\"id\": \"c" + std::to_string(n) + "\", \"type\": \"function\", \"function\": "
                    "{\"name\": \"tool1\", \"arguments\": " + jstr("{\"path\": \"src/a.cpp\", \"n\": 5}") + "}}]}";
                break;
            case 2:
                m = "{\"role\": \"tool\", \"tool_call_id\": \"c" + std::to_string(n - 1) + "\", \"content\": " +
                    jstr(take(12000)) + "}";
                break;
            default: m = "{\"role\": \"assistant\", \"content\": " + jstr(take(1500)) + "}"; break;
        }
        req += ", " + m;
        size += m.size() + 2;
    }
    return req + "]}";
}

template <class F>
double best_of(int runs, F&& f) {
    double best = 1e9;
    for (int i = 0; i < runs; ++i) {
        const double a = now_s();
        f();
        best = std::min(best, now_s() - a);
    }
    return best;
}

}  // namespace

void test_speed(const text::Tokenizer& tok, const std::string& repo) {
    const double t0 = now_s();
    Pin pin;
    // ---- the encoder ----
    const std::string body = conversation(repo, size_t{2} << 20);
    const std::string body2 = conversation(repo, size_t{2} << 20, 1);   // the same with one more message
    json::Document d, d2;
    if (!expect(d.parse(body) && d2.parse(body2), "speed: the conversation does not parse")) return;
    Prompt p;
    std::string error;
    EncoderOptions no_cache;
    no_cache.cache_bytes = 0;
    Encoder plain(tok, no_cache);
    if (!expect(plain.encode(d.root(), p, &error), "speed: %s", error.c_str())) return;
    const size_t tokens = p.ids.size();
    // tokenizing the prompt's segments alone (added tokens looked up, the texts between them encoded), the floor of
    // any encoder
    EncodeOptions with_text;
    with_text.want_text = true;
    plain.encode(d.root(), p, &error, with_text);
    std::vector<TokenId> ids;
    ids.reserve(tokens);
    const double t_tok = best_of(5, [&] {
        ids.clear();
        for (const Segment& s : p.segments) {
            const std::string_view t = std::string_view(p.text).substr(s.text_begin, s.text_end - s.text_begin);
            if (s.special) ids.push_back(tok.special_id(t));
            else tok.encode(t, ids);
        }
    });
    expect(ids == p.ids, "speed: segments tokenized alone give the prompt");
    const double t_parse = best_of(5, [&] { json::Document x; x.parse(body); });
    // A busy machine (a build beside the test) can slow every one of five tries; up to two more rounds before the
    // check fails, so only a real cost fails it.
    double t_cold = best_of(5, [&] { plain.encode(d.root(), p, &error); });
    for (int round = 0; round < 2 && t_cold - t_tok >= 0.010; ++round)
        t_cold = std::min(t_cold, best_of(5, [&] { plain.encode(d.root(), p, &error); }));
    Encoder cached(tok);
    cached.encode(d.root(), p, &error);
    const double t_warm = best_of(5, [&] { cached.encode(d.root(), p, &error); });
    const std::vector<TokenId> first = p.ids;
    const ptrdiff_t head = p.turns.back().token_begin;   // all but the generation prompt
    double t_resend = 1e9;
    for (int i = 0; i < 5; ++i) {
        Encoder e(tok);
        e.encode(d.root(), p, &error);
        t_resend = std::min(t_resend, best_of(1, [&] { e.encode(d2.root(), p, &error); }));
    }
    expect(p.ids.size() > first.size() && std::equal(first.begin(), first.begin() + head, p.ids.begin()),
           "speed: the resent conversation starts with the first one's prompt");
    const CacheStats cs = cached.cache_stats();
    std::printf("speed: %.2f MB request, %zu tokens, %zu segments: JSON parse %.2f ms; tokenizing the segments alone "
                "%.2f ms; encode without cache %.2f ms (+%.2f ms), with every segment cached %.2f ms, resent with one "
                "more message %.2f ms; cache %llu entries, %.1f MB\n",
                body.size() / 1048576.0, tokens, p.segments.size(), t_parse * 1e3, t_tok * 1e3, t_cold * 1e3,
                (t_cold - t_tok) * 1e3, t_warm * 1e3, t_resend * 1e3, static_cast<unsigned long long>(cs.entries),
                cs.bytes / 1048576.0);
    expect(t_cold - t_tok < 0.010, "speed: encoding costs %.2f ms beyond tokenizing (limit 10)", (t_cold - t_tok) * 1e3);

    // ---- the parser ----
    Parser parser(tok);
    std::vector<Event> ev;
    const auto rate = [&](const std::vector<TokenId>& reply, bool thinking) {
        const double t = best_of(3, [&] {
            parser.reset(thinking, {});
            for (TokenId id : reply) parser.push(id, ev);
            parser.finish(EndReason::length, ev);
        });
        return static_cast<double>(reply.size()) / t;
    };
    std::string src;
    read_all(repo + "/src/chat/parser.cpp", src);
    std::string text;
    while (text.size() < (size_t{1} << 20)) text += src;
    std::vector<TokenId> answer;
    tok.encode(text, answer);
    std::vector<TokenId> call;
    call.push_back(tok.special_id("<tool_call>"));
    tok.encode("\n<function=write_file>\n<parameter=content>\n", call);
    call.insert(call.end(), answer.begin(), answer.end());
    tok.encode("\n</parameter>\n</function>\n", call);
    call.push_back(tok.special_id("</tool_call>"));
    const double r_answer = rate(answer, false), r_think = rate(answer, true), r_call = rate(call, false);
    std::printf("speed: parser %.1f M tokens/s on answer text, %.1f M on thinking (code tracked), %.1f M inside a "
                "call's string value (%zu tokens each)\n",
                r_answer / 1e6, r_think / 1e6, r_call / 1e6, answer.size());

    // hostile replies stay linear: the time per token at 4x the size must not grow
    const auto hostile = [&](std::string_view unit, size_t count) {
        std::vector<TokenId> r;
        r.push_back(tok.special_id("<tool_call>"));
        tok.encode("\n<function=write_file>\n<parameter=content>\n", r);
        std::vector<TokenId> u;
        tok.encode(unit, u);
        for (size_t i = 0; i < count; ++i) r.insert(r.end(), u.begin(), u.end());
        return r;
    };
    const struct {
        const char* name;
        std::string_view unit;
    } kinds[] = {{"\"</parameter>\" followed by text", "x\n</parameter>\ny"},
                 {"quoted calls never closed", "<function=a>\n<parameter=b>\n</parameter>\nz"},
                 {"tags cut short", "</parameter\n<parameter=\n</functio"},
                 {"one long line", "aaaaaaaaaaaaaaaa"}};
    for (const auto& k : kinds) {
        const std::vector<TokenId> small = hostile(k.unit, 20000), big = hostile(k.unit, 80000);
        // Best of up to three rounds: a quadratic parser costs 4x per token at 4x the size in every round, while a
        // busy machine only spoils some of them.
        double a = 1e9, b = 1e9;
        const double n_small = static_cast<double>(small.size()), n_big = static_cast<double>(big.size());
        for (int round = 0; round < 3 && (round == 0 || b / n_big >= a / n_small * 2.5); ++round) {
            a = std::min(a, static_cast<double>(small.size()) / rate(small, false));
            b = std::min(b, static_cast<double>(big.size()) / rate(big, false));
        }
        const double per_small = a / static_cast<double>(small.size()), per_big = b / static_cast<double>(big.size());
        std::printf("speed: hostile call value, %s: %zu tokens %.1f ms, %zu tokens %.1f ms\n", k.name, small.size(),
                    a * 1e3, big.size(), b * 1e3);
        expect(per_big < per_small * 2.5 + 1e-8, "speed: %s grows faster than linear (%.1f vs %.1f ns per token)", k.name,
               per_big * 1e9, per_small * 1e9);
    }

    // hostile tool schemas: 200,000 declared parameters, and 256 object variants of 400 parameters each whose
    // schemas all differ (enums of 50 strings, and objects), merged as Basalt merges them; 2,000 calls name them
    {
        std::string tools = "[{\"type\": \"function\", \"function\": {\"name\": \"wide\", \"parameters\": {\"type\": "
                            "\"object\", \"properties\": {";
        for (int i = 0; i < 200000; ++i)
            tools += (i ? ", \"p" : "\"p") + std::to_string(i) + "\": {\"type\": \"" + (i % 2 ? "string" : "integer") + "\"}";
        tools += "}}}}, {\"type\": \"function\", \"function\": {\"name\": \"union\", \"parameters\": {\"oneOf\": [";
        for (int v = 0; v < 256; ++v) {
            tools += std::string(v ? ", " : "") + "{\"type\": \"object\", \"properties\": {";
            for (int i = 0; i < 400; ++i) {
                tools += (i ? ", \"q" : "\"q") + std::to_string(i) + "\": ";
                if (i % 2) {
                    tools += "{\"enum\": [";
                    for (int e = 0; e < 50; ++e) tools += (e ? ", \"" : "\"") + std::to_string(v * 50 + e) + "\"";
                    tools += "]}";
                } else {
                    tools += "{\"type\": \"object\", \"title\": \"v" + std::to_string(v) + "\"}";
                }
            }
            tools += "}}";
        }
        tools += "]}}}]";
        json::Document td;
        json::ParseOptions po;
        po.max_nodes = 1u << 26;
        if (expect(td.parse(tools, po), "speed: hostile tools do not parse")) {
            std::vector<ToolSpec> specs;
            for (const json::Value& t : td.root().items()) specs.push_back({t["function"]["name"].as_string(), t["function"]});
            std::vector<TokenId> r;
            for (int c = 0; c < 2000; ++c) {
                r.push_back(tok.special_id("<tool_call>"));
                tok.encode(c % 2 ? "\n<function=wide>\n<parameter=p77>\nx\n</parameter>\n</function>\n"
                                 : "\n<function=union>\n<parameter=q77>\nx\n</parameter>\n<parameter=q76>\n{}\n</parameter>\n"
                                   "</function>\n", r);
                r.push_back(tok.special_id("</tool_call>"));
            }
            const auto once = [&] {
                return best_of(1, [&] {
                    parser.reset(false, specs);
                    for (TokenId id : r) parser.push(id, ev);
                    parser.finish(EndReason::stop, ev);
                });
            };
            double t = once();   // about 1 s: tried again (twice at most) only when a busy machine pushed it over
            for (int round = 0; round < 2 && t >= 2.0; ++round) t = std::min(t, once());
            expect(parser.calls_complete() == 2000, "speed: hostile schemas: %u calls", parser.calls_complete());
            std::printf("speed: %.1f MB of hostile tool schemas, 2000 calls naming them: %.1f ms\n",
                        tools.size() / 1048576.0, t * 1e3);
            expect(t < 2.0, "speed: hostile schemas take %.1f s", t);
        }
    }
    std::printf("speed: %.1f s\n", now_s() - t0);
}

}  // namespace fp4::chat::test
