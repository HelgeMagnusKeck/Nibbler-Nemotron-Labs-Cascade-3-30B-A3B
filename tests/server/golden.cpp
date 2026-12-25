// golden.cpp - the captured Basalt requests (tests/golden/basalt/agent and chat) sent to our server, whose FakeEngine
// replays the text the captured model wrote, in this model's ids (check.h Golden). So the parsing of the reply, the
// log-probability lists, and the shape of the answer and of the stream are compared with Basalt's own answers, and the
// token counts with the ids sent and scripted.
#include <algorithm>
#include <cmath>
#include <filesystem>

#include "tests/server/check.h"

namespace fp4::server::test {

StreamReply read_chat_stream(std::string_view body) {
    StreamReply r;
    const Sse sse = parse_sse(body);
    r.done = sse.done;
    r.well_formed = sse.well_formed;
    r.comments = sse.comments;
    bool first = true;
    for (const std::string& d : sse.data) {
        r.chunks.push_back(d);
        J j(d);
        if (!j.ok) {
            r.parsed = false;
            continue;
        }
        if (j.root().find("error")) {
            r.kinds.push_back("error");
            r.error = dump(j["error"]);
            continue;
        }
        if (first) {
            r.id = j["id"].as_string();
            r.object = j["object"].as_string();
            r.model = j["model"].as_string();
            r.created = j["created"].as_int64();
        } else if (r.id != j["id"].as_string() || r.object != j["object"].as_string() ||
                   r.model != j["model"].as_string() || r.created != j["created"].as_int64()) {
            r.same_head = false;
        }
        const json::Value& choices = j["choices"];
        if (choices.is_array() && choices.size() == 0) {
            r.kinds.push_back("usage");
            r.usage = dump(j["usage"]);
            first = false;
            continue;
        }
        const json::Value& c = choices[0];
        const json::Value& delta = c["delta"];
        std::string kind;
        if (j.root().find("prompt_progress")) {
            kind = "progress";
        } else if (!c["finish_reason"].is_null()) {
            kind = "finish";
            r.finish = c["finish_reason"].as_string();
            if (j["usage"].is_null())
                r.finish_usage_null = true;
            else
                r.usage = dump(j["usage"]);
            if (j.root().find("timings")) r.timings = dump(j["timings"]);
        } else if (delta.find("role")) {
            kind = "role";
            if (first && delta["role"].as_string() == "assistant" && delta["content"].as_string().empty() &&
                delta["content"].is_string())
                r.role_first = true;
        } else if (delta.find("reasoning_content")) {
            kind = "reasoning";
            r.reasoning += delta["reasoning_content"].as_string();
        } else if (delta.find("content")) {
            kind = "content";
            r.content += delta["content"].as_string();
        } else if (delta.find("tool_calls")) {
            for (const json::Value& tc : delta["tool_calls"].items()) {
                const auto idx = static_cast<size_t>(tc["index"].as_int64());
                if (r.calls.size() <= idx) r.calls.resize(idx + 1);
                if (tc.find("id")) {
                    kind = "call_start";
                    r.calls[idx].id = tc["id"].as_string();
                    r.calls[idx].name = tc["function"]["name"].as_string();
                } else {
                    kind = "call_args";
                }
                r.calls[idx].args += tc["function"]["arguments"].as_string();
            }
        } else {
            kind = "other";
        }
        r.kinds.push_back(kind);
        const json::Value& lp = c["logprobs"];
        for (const json::Value& e : lp["content"].items()) r.lp_content.push_back(dump(e));
        for (const json::Value& e : lp["reasoning_content"].items()) r.lp_reasoning.push_back(dump(e));
        for (const json::Value& tc : lp["tool_calls"].items())
            for (const json::Value& e : tc["content"].items()) r.lp_calls.push_back(dump(e));
        first = false;
    }
    return r;
}

namespace {

std::vector<std::string> merged(const std::vector<std::string>& kinds) {
    std::vector<std::string> out;
    for (const std::string& k : kinds) {
        if (k == "progress") continue;
        if (out.empty() || out.back() != k) out.push_back(k);
    }
    return out;
}

bool close_lp(double a, double b) { return std::fabs(a - b) <= 2e-6 * std::max(1.0, std::fabs(b)); }

// The bytes of a list of logprob entries, in order.
std::string entry_bytes(const std::vector<std::string>& list) {
    std::string s;
    for (const std::string& e : list) {
        J j(e);
        for (const json::Value& b : j["bytes"].items()) s += static_cast<char>(b.as_int64());
    }
    return s;
}

// One list against Basalt's: together the entries spell the same bytes (the tokens differ, the vocabularies do). Each
// is a token of the scripted reply, from `at` on, with the log-probabilities the script gave it.
void compare_lp_lists(const Golden& g, const text::Tokenizer& tok, const char* what, const std::vector<std::string>& ours,
                      const std::vector<std::string>& theirs, size_t& at) {
    const std::string a = entry_bytes(ours), b = entry_bytes(theirs);
    if (!expect(a == b, "%s: %s logprob entries spell '%s', Basalt's '%s'", g.name.c_str(), what, a.substr(0, 80).c_str(),
                b.substr(0, 80).c_str()))
        return;
    for (size_t i = 0; i < ours.size(); ++i) {
        J e(ours[i]);
        const std::string bytes = entry_bytes({ours[i]});
        while (at < g.reply.size() && tok.token_bytes(g.reply[at]) != bytes) ++at;
        if (!expect(at < g.reply.size(), "%s: %s logprob entry %zu is no token of the reply: %s", g.name.c_str(), what, i,
                    ours[i].substr(0, 120).c_str()))
            return;
        const TokenInfo& t = g.info[at++];
        bool same = close_lp(e["logprob"].as_double(), t.logprob) && e["top_logprobs"].size() <= static_cast<size_t>(t.n_top);
        for (size_t k = 0; same && k < e["top_logprobs"].size(); ++k)
            same = close_lp(e["top_logprobs"][k]["logprob"].as_double(), t.top_logprobs[k]) &&
                   entry_bytes({dump(e["top_logprobs"][k])}) == tok.token_bytes(t.top_ids[k]);
        if (!expect(same, "%s: %s logprob entry %zu: %s", g.name.c_str(), what, i, ours[i].substr(0, 160).c_str())) return;
    }
}

std::vector<std::string> entries_of(const json::Value& list) {
    std::vector<std::string> v;
    for (const json::Value& e : list.items()) v.push_back(dump(e));
    return v;
}

// llmtop's reading of a monitor record's input (TOP L544-551): the messages between "\n  \"messages\": [" and
// "\n  ]", each from a line "    {" to a line "    }".
std::vector<std::string> llmtop_messages(std::string_view input) {
    std::vector<std::string> out;
    const size_t i = input.find("\n  \"messages\": [");
    if (i == std::string_view::npos) return out;
    const size_t j = input.find("\n  ]", i);
    const std::string_view span = input.substr(i, j == std::string_view::npos ? std::string_view::npos : j - i + 1);
    size_t at = 0;
    for (;;) {
        const size_t a = span.find("\n    {\n", at);
        if (a == std::string_view::npos) break;
        size_t b = span.find("\n    }", a + 6);
        while (b != std::string_view::npos) {
            const size_t after = b + 6;
            if (after >= span.size() || span[after] == '\n' || (span[after] == ',' && after + 1 < span.size() && span[after + 1] == '\n'))
                break;
            b = span.find("\n    }", b + 1);
        }
        if (b == std::string_view::npos) break;
        out.push_back("{" + std::string(span.substr(a + 7, b - (a + 7))) + "}");
        at = b + 6;
    }
    return out;
}

// The newest monitor record against what the client got.
void check_monitor(Rig& rig, const std::string& name, const json::Value& request, std::string_view content,
                   std::string_view reasoning, const std::vector<StreamReply::Call>& calls, int64_t prompt_tokens,
                   int64_t completion_tokens) {
    const HttpResult list = rig.get("/api/monitor");
    J l(list.body);
    if (!expect(list.status == 200 && l.ok && l["requests"].size() > 0, "%s: monitor list", name.c_str())) return;
    const std::string id(l["requests"][0]["id"].as_string());
    expect(is_hex_id(id, "", 12), "%s: monitor id '%s'", name.c_str(), id.c_str());
    expect(!l["requests"][0].find("input") && !l["requests"][0].find("output"), "%s: monitor list rows carry no texts",
           name.c_str());
    const HttpResult det = rig.get("/api/monitor?id=" + id);
    J d(det.body);
    if (!expect(det.status == 200 && d.ok, "%s: monitor record", name.c_str())) return;
    expect(d["state"].as_string() == "completed" && !d["finished_at"].is_null() && !d["first_token_s"].is_null() &&
               d["error"].is_null() && d["http_status"].as_int64() == 200,
           "%s: monitor state %s", name.c_str(), dump(d["state"]).c_str());
    expect(d["usage"]["prompt_tokens"].as_int64() == prompt_tokens &&
               d["usage"]["completion_tokens"].as_int64() == completion_tokens,
           "%s: monitor usage %s", name.c_str(), dump(d["usage"]).c_str());
    expect(d["output"].as_string() == content, "%s: monitor output '%s'", name.c_str(),
           std::string(d["output"].as_string().substr(0, 80)).c_str());
    expect(d["reasoning"].as_string() == reasoning, "%s: monitor reasoning", name.c_str());
    expect(d["tool_calls"].size() == calls.size(), "%s: monitor calls %zu", name.c_str(), d["tool_calls"].size());
    for (size_t c = 0; c < calls.size() && c < d["tool_calls"].size(); ++c)
        expect(d["tool_calls"][c]["name"].as_string() == calls[c].name &&
                   d["tool_calls"][c]["arguments"].as_string() == calls[c].args,
               "%s: monitor call %zu: %s", name.c_str(), c, dump(d["tool_calls"][c]).c_str());
    expect(d["tools"].size() == request["tools"].size(), "%s: monitor tools %zu", name.c_str(), d["tools"].size());
    const std::vector<std::string> msgs = llmtop_messages(d["input"].as_string());
    bool ok = msgs.size() == request["messages"].size();
    for (size_t m = 0; ok && m < msgs.size(); ++m) {
        J one(msgs[m]);
        ok = one.ok && one["role"].as_string() == request["messages"][m]["role"].as_string();
    }
    expect(ok, "%s: llmtop finds %zu of %zu messages in the monitor's input", name.c_str(), msgs.size(),
           request["messages"].size());
}

}  // namespace

std::vector<std::unique_ptr<Golden>> load_goldens(const text::Tokenizer& tok, const std::string& repo, FakeEngine& engine) {
    std::vector<std::unique_ptr<Golden>> all;
    const chat::Encoder encoder(tok);
    for (const char* dir : {"agent", "chat"}) {
        std::vector<std::filesystem::path> files;
        for (const auto& e : std::filesystem::directory_iterator(std::filesystem::path(repo) / "tests/golden/basalt" / dir))
            if (e.path().extension() == ".json") files.push_back(e.path());
        std::sort(files.begin(), files.end());
        for (const auto& f : files) {
            auto g = std::make_unique<Golden>();
            g->name = std::string(dir) + "/" + f.stem().string();
            chat::Prompt prompt;
            std::string err;
            if (!expect(g->doc.load(f.string()), "golden: cannot read %s", f.string().c_str()) ||
                !expect(encoder.encode(g->doc["request"]["body"], prompt, &err), "%s: %s", g->name.c_str(), err.c_str()))
                return {};
            g->prompt.assign(prompt.ids.begin(), prompt.ids.end());
            json::dump(g->doc["request"]["body"], g->body);   // Python's json.dumps(body), as the capture sent it
            const json::Value& out = g->doc["output"];
            if (g->scripted = out["token_ids"].size() > 0; g->scripted) {
                tok.encode_with_special(out["text"].as_string(), g->reply);
                const size_t n = out["logprobs"].size();
                for (size_t i = 0; i < g->reply.size(); ++i) {
                    TokenInfo ti;
                    ti.logprob = static_cast<float>(out["logprobs"][i % n].as_double());
                    const json::Value& lps = out["top_logprobs"][i % n];
                    ti.n_top = static_cast<int32_t>(std::min<size_t>(lps.size(), kMaxTopLogprobs));
                    for (int t = 0; t < ti.n_top; ++t) {
                        const auto k = static_cast<size_t>(t);
                        ti.top_ids[k] = t == 0 ? g->reply[i] : 1000 + (g->reply[i] + 7919 * t) % (tok.vocab_size() - 1000);
                        ti.top_logprobs[k] = static_cast<float>(lps[k].as_double());
                    }
                    g->info.push_back(ti);
                }
                if (out["finish_reason"].as_string() == "length") {
                    const std::string cap = "\"max_tokens\": ";
                    const size_t at = g->body.find(cap);
                    if (!expect(at != std::string::npos, "%s: no max_tokens", g->name.c_str())) return {};
                    const size_t end = g->body.find_first_not_of("0123456789", at + cap.size());
                    g->body.replace(at + cap.size(), end - at - cap.size(), std::to_string(g->reply.size()));
                }
                engine.script(g->prompt, g->reply, g->info);
            }
            all.push_back(std::move(g));
        }
    }
    for (auto& g : all) {   // a capture without its ids repeats another's request: that one's reply
        if (g->scripted) continue;
        for (const auto& o : all)
            if (o->scripted && o->prompt == g->prompt) g->reply = o->reply, g->info = o->info;
        expect(!g->reply.empty(), "%s: no capture recorded what the model wrote", g->name.c_str());
    }
    if (!expect(all.size() == 27, "golden: %zu request files, 27 expected", all.size())) return {};
    return all;
}

void test_golden(const text::Tokenizer& tok, const std::string& repo) {
    const double t0 = now_ms();
    const long long fails0 = g_tally.fails, checks0 = g_tally.checks;
    FakeOptions fo;
    fo.decode_tok_s = 100000;
    fo.prompt_tok_s = 1e7;
    fo.tokens_per_round = 8;
    ServerConfig cfg;
    cfg.model_id = "qwen4-basalt-nvfp4";
    Rig rig(tok, fo, cfg);
    const std::vector<std::unique_ptr<Golden>> files = load_goldens(tok, repo, *rig.engine);
    int scripted = 0;
    for (const auto& g : files) scripted += g->scripted;
    std::vector<std::vector<int32_t>> talks;   // every conversation so far: its prompt and reply but the last id

    int plain = 0, streams = 0, lp_files = 0;
    for (size_t k = 0; k < files.size(); ++k) {
        const Golden& gold = *files[k];
        const J& g = gold.doc;
        const std::string& name = gold.name;
        const json::Value& reqb = g["request"]["body"];
        const HttpResult res = rig.post(g["request"]["path"].as_string(), gold.body);
        const bool stream = reqb["stream"].as_bool();
        if (!expect(res.status == 200, "%s: HTTP %d %s", name.c_str(), res.status, res.body.substr(0, 200).c_str())) continue;
        // counts: the prompt as sent, the reply with its end token, and what an earlier turn left in the cache
        const int64_t prompt_n = static_cast<int64_t>(gold.prompt.size()), reply_n = static_cast<int64_t>(gold.reply.size());
        const auto same_counts = [&](const json::Value& u) {
            expect(u["prompt_tokens"].as_int64() == prompt_n && u["completion_tokens"].as_int64() == reply_n &&
                       u["total_tokens"].as_int64() == prompt_n + reply_n,
                   "%s: usage %s, sent %lld ids, scripted %lld", name.c_str(), dump(u).c_str(), static_cast<long long>(prompt_n),
                   static_cast<long long>(reply_n));
        };
        int64_t want_cached = -1;
        if (name.ends_with("04_off_answer") || name.ends_with("10_high_answer")) {
            for (const auto& t : talks) {
                const auto n = std::mismatch(t.begin(), t.end(), gold.prompt.begin(), gold.prompt.end()).first - t.begin();
                want_cached = std::max(want_cached, static_cast<int64_t>(n));
            }
        }
        talks.push_back(gold.prompt);
        talks.back().insert(talks.back().end(), gold.reply.begin(), gold.reply.end() - 1);
        size_t at = 0;   // the reply's id the next logprob entry belongs to

        if (!stream) {
            ++plain;
            expect(res.header("content-type") == "application/json", "%s: content type %s", name.c_str(),
                   res.header("content-type").c_str());
            J b(res.body);
            if (!expect(b.ok, "%s: answer is not JSON", name.c_str())) continue;
            const json::Value& gb = g["response"]["body"];
            expect(res.header("x-request-id") == b["id"].as_string() && is_hex_id(b["id"].as_string(), "chatcmpl-", 24),
                   "%s: id %s, X-Request-Id %s", name.c_str(), dump(b["id"]).c_str(), res.header("x-request-id").c_str());
            expect(keys(b.root()) == keys(gb), "%s: keys %s, Basalt %s", name.c_str(), join(keys(b.root())).c_str(),
                   join(keys(gb)).c_str());
            const json::Value& c = b["choices"][0];
            const json::Value& gc = gb["choices"][0];
            expect(keys(c) == keys(gc), "%s: choice keys %s, Basalt %s", name.c_str(), join(keys(c)).c_str(), join(keys(gc)).c_str());
            expect(keys(c["message"]) == keys(gc["message"]), "%s: message keys %s, Basalt %s", name.c_str(),
                   join(keys(c["message"])).c_str(), join(keys(gc["message"])).c_str());
            expect(keys(b["usage"]) == keys(gb["usage"]) && keys(b["timings"]) == keys(gb["timings"]),
                   "%s: usage/timings keys", name.c_str());
            expect(b["object"].as_string() == "chat.completion" && b["model"].as_string() == gb["model"].as_string(),
                   "%s: object/model", name.c_str());
            expect(dump(c["message"]["content"]) == dump(gc["message"]["content"]), "%s: content %s, Basalt %s",
                   name.c_str(), dump(c["message"]["content"]).substr(0, 100).c_str(),
                   dump(gc["message"]["content"]).substr(0, 100).c_str());
            expect(dump(c["message"]["reasoning_content"]) == dump(gc["message"]["reasoning_content"]),
                   "%s: reasoning %s", name.c_str(), dump(c["message"]["reasoning_content"]).substr(0, 100).c_str());
            const json::Value& tc = c["message"]["tool_calls"];
            const json::Value& gtc = gc["message"]["tool_calls"];
            expect(tc.size() == gtc.size(), "%s: %zu calls, Basalt %zu", name.c_str(), tc.size(), gtc.size());
            std::vector<StreamReply::Call> calls;
            for (size_t i = 0; i < tc.size() && i < gtc.size(); ++i) {
                expect(is_hex_id(tc[i]["id"].as_string(), "call_", 24) && tc[i]["type"].as_string() == "function" &&
                           tc[i]["function"]["name"].as_string() == gtc[i]["function"]["name"].as_string() &&
                           tc[i]["function"]["arguments"].as_string() == gtc[i]["function"]["arguments"].as_string(),
                       "%s: call %zu %s, Basalt %s", name.c_str(), i, dump(tc[i]).c_str(), dump(gtc[i]).c_str());
                // the monitor keeps the streamed (compact) pieces
                J a(tc[i]["function"]["arguments"].as_string());
                std::string compact;
                json::dump(a.root(), compact, {.ensure_ascii = false, .item_separator = ",", .key_separator = ":"});
                calls.push_back({std::string(tc[i]["id"].as_string()), std::string(tc[i]["function"]["name"].as_string()), compact});
            }
            expect(c["finish_reason"].as_string() == gc["finish_reason"].as_string(), "%s: finish %s, Basalt %s",
                   name.c_str(), dump(c["finish_reason"]).c_str(), dump(gc["finish_reason"]).c_str());
            same_counts(b["usage"]);
            if (want_cached >= 0)
                expect(b["usage"]["prompt_tokens_details"]["cached_tokens"].as_int64() == want_cached,
                       "%s: cached %lld, an earlier turn has %lld", name.c_str(),
                       static_cast<long long>(b["usage"]["prompt_tokens_details"]["cached_tokens"].as_int64()),
                       static_cast<long long>(want_cached));
            if (gc.find("logprobs")) {
                ++lp_files;
                expect(keys(c["logprobs"]) == keys(gc["logprobs"]), "%s: logprobs keys %s, Basalt %s", name.c_str(),
                       join(keys(c["logprobs"])).c_str(), join(keys(gc["logprobs"])).c_str());
                compare_lp_lists(gold, tok, "reasoning", entries_of(c["logprobs"]["reasoning_content"]),
                                 entries_of(gc["logprobs"]["reasoning_content"]), at);
                compare_lp_lists(gold, tok, "content", entries_of(c["logprobs"]["content"]),
                                 entries_of(gc["logprobs"]["content"]), at);
                std::vector<std::string> ours, theirs;
                for (const json::Value& x : c["logprobs"]["tool_calls"].items())
                    for (const auto& e : entries_of(x["content"])) ours.push_back(e);
                for (const json::Value& x : gc["logprobs"]["tool_calls"].items())
                    for (const auto& e : entries_of(x["content"])) theirs.push_back(e);
                compare_lp_lists(gold, tok, "tool call", ours, theirs, at);
            }
            check_monitor(rig, name, reqb, c["message"]["content"].as_string(),
                          c["message"]["reasoning_content"].as_string(), calls, b["usage"]["prompt_tokens"].as_int64(),
                          b["usage"]["completion_tokens"].as_int64());
        } else {
            ++streams;
            expect(res.header("content-type") == "text/event-stream" && res.header("cache-control") == "no-cache" &&
                       res.header("x-accel-buffering") == "no",
                   "%s: stream headers", name.c_str());
            std::string glines;
            for (const json::Value& l : g["response"]["lines"].items()) glines += l.as_string();
            const StreamReply ours = read_chat_stream(res.body);
            const StreamReply theirs = read_chat_stream(glines);
            expect(theirs.parsed && theirs.done && theirs.role_first, "%s: Basalt's stream reads back", name.c_str());
            expect(ours.parsed && ours.done && ours.well_formed && ours.same_head && ours.role_first,
                   "%s: stream form (parsed %d done %d well formed %d same head %d role first %d)", name.c_str(),
                   ours.parsed, ours.done, ours.well_formed, ours.same_head, ours.role_first);
            expect(res.header("x-request-id") == ours.id && is_hex_id(ours.id, "chatcmpl-", 24) &&
                       ours.object == "chat.completion.chunk" && ours.model == theirs.model,
                   "%s: stream id/object/model", name.c_str());
            expect(ours.reasoning == theirs.reasoning, "%s: reasoning '%s', Basalt '%s'", name.c_str(),
                   ours.reasoning.substr(0, 80).c_str(), theirs.reasoning.substr(0, 80).c_str());
            expect(ours.content == theirs.content, "%s: content '%s', Basalt '%s'", name.c_str(),
                   ours.content.substr(0, 80).c_str(), theirs.content.substr(0, 80).c_str());
            expect(ours.calls.size() == theirs.calls.size(), "%s: %zu calls, Basalt %zu", name.c_str(), ours.calls.size(),
                   theirs.calls.size());
            for (size_t i = 0; i < ours.calls.size() && i < theirs.calls.size(); ++i)
                expect(is_hex_id(ours.calls[i].id, "call_", 24) && ours.calls[i].name == theirs.calls[i].name &&
                           ours.calls[i].args == theirs.calls[i].args,
                       "%s: call %zu %s(%s), Basalt %s(%s)", name.c_str(), i, ours.calls[i].name.c_str(),
                       ours.calls[i].args.c_str(), theirs.calls[i].name.c_str(), theirs.calls[i].args.c_str());
            expect(ours.finish == theirs.finish, "%s: finish %s, Basalt %s", name.c_str(), ours.finish.c_str(),
                   theirs.finish.c_str());
            expect(ours.finish_usage_null == theirs.finish_usage_null && !ours.timings.empty(),
                   "%s: finish chunk usage null %d (Basalt %d), timings %s", name.c_str(), ours.finish_usage_null,
                   theirs.finish_usage_null, ours.timings.c_str());
            J ou(ours.usage), tu(theirs.usage), ot(ours.timings), tt(theirs.timings);
            same_counts(ou.root());
            expect(keys(ou.root()) == keys(tu.root()) && keys(ot.root()) == keys(tt.root()), "%s: usage/timings keys",
                   name.c_str());
            if (want_cached >= 0)
                expect(ou["prompt_tokens_details"]["cached_tokens"].as_int64() == want_cached, "%s: cached %lld",
                       name.c_str(), static_cast<long long>(ou["prompt_tokens_details"]["cached_tokens"].as_int64()));
            // Every one of Basalt's chunks is one or more whole chunks of ours, of the same kind, in the same order.
            expect(merged(ours.kinds) == merged(theirs.kinds), "%s: chunk kinds %s, Basalt %s", name.c_str(),
                   join(merged(ours.kinds)).c_str(), join(merged(theirs.kinds)).c_str());
            if (!theirs.lp_content.empty() || !theirs.lp_reasoning.empty() || !theirs.lp_calls.empty()) {
                ++lp_files;
                compare_lp_lists(gold, tok, "streamed reasoning", ours.lp_reasoning, theirs.lp_reasoning, at);
                compare_lp_lists(gold, tok, "streamed content", ours.lp_content, theirs.lp_content, at);
                compare_lp_lists(gold, tok, "streamed tool call", ours.lp_calls, theirs.lp_calls, at);
            }
            check_monitor(rig, name, reqb, ours.content, ours.reasoning, ours.calls, ou["prompt_tokens"].as_int64(),
                          ou["completion_tokens"].as_int64());
        }
    }
    const FakeEngine::Counters c = rig.engine->counters();
    expect(c.submitted == files.size() && c.finished == files.size(), "golden: engine saw %llu requests, finished %llu",
           static_cast<unsigned long long>(c.submitted), static_cast<unsigned long long>(c.finished));
    std::printf("golden: %zu Basalt requests replayed (%d plain, %d streamed, %d with logprobs, %d scripted replies): "
                "%lld checks, %lld failed (%.1f s)\n",
                files.size(), plain, streams, lp_files, scripted, g_tally.checks - checks0, g_tally.fails - fails0,
                (now_ms() - t0) / 1000);
}

}  // namespace fp4::server::test
