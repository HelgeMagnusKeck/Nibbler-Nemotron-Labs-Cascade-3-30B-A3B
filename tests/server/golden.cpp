// golden.cpp - the captured Basalt requests (tests/golden/basalt/agent and chat) sent to our server, whose FakeEngine
// replays the token ids (and log-probabilities) Basalt's model wrote for the same prompt. So the prompt ids, the
// parsing of the reply, and the shape of the answer and of the stream are all compared with Basalt's own answers.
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

// One logprob entry against Basalt's: token text and bytes exact, numbers to the float precision of the replay.
bool same_entry(const json::Value& a, const json::Value& b, bool with_top) {
    if (a["token"].as_string() != b["token"].as_string()) return false;
    if (dump(a["bytes"]) != dump(b["bytes"])) return false;
    if (!close_lp(a["logprob"].as_double(), b["logprob"].as_double())) return false;
    if (!with_top) return true;
    const auto& ta = a["top_logprobs"];
    const auto& tb = b["top_logprobs"];
    if (ta.size() != tb.size()) return false;
    for (size_t i = 0; i < ta.size(); ++i)
        if (!same_entry(ta[i], tb[i], false)) return false;
    return true;
}

void compare_lp_lists(const std::string& name, const char* what, const std::vector<std::string>& ours,
                      const std::vector<std::string>& theirs) {
    if (!expect(ours.size() == theirs.size(), "%s: %s logprob entries %zu, Basalt %zu", name.c_str(), what,
                ours.size(), theirs.size()))
        return;
    for (size_t i = 0; i < ours.size(); ++i) {
        J a(ours[i]), b(theirs[i]);
        if (!expect(a.ok && b.ok && same_entry(a.root(), b.root(), true), "%s: %s logprob entry %zu: %s vs Basalt %s",
                    name.c_str(), what, i, ours[i].substr(0, 120).c_str(), theirs[i].substr(0, 120).c_str()))
            return;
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

void test_golden(const text::Tokenizer& tok, const std::string& repo) {
    const double t0 = now_ms();
    const long long fails0 = g_tally.fails, checks0 = g_tally.checks;
    std::vector<std::string> files;
    for (const char* dir : {"agent", "chat"}) {
        const std::filesystem::path p = std::filesystem::path(repo) / "tests/golden/basalt" / dir;
        std::vector<std::string> v;
        for (const auto& e : std::filesystem::directory_iterator(p))
            if (e.path().extension() == ".json") v.push_back(e.path().string());
        std::sort(v.begin(), v.end());
        files.insert(files.end(), v.begin(), v.end());
    }
    if (!expect(files.size() == 27, "golden: %zu request files, 27 expected", files.size())) return;

    FakeOptions fo;
    fo.decode_tok_s = 100000;
    fo.prompt_tok_s = 1e7;
    fo.tokens_per_round = 8;
    ServerConfig cfg;
    cfg.model_id = "qwen4-basalt-nvfp4";
    Rig rig(tok, fo, cfg);

    std::vector<std::unique_ptr<J>> golden;
    int scripted = 0;
    for (const std::string& f : files) {
        auto g = std::make_unique<J>();
        if (!expect(g->load(f), "golden: cannot read %s", f.c_str())) return;
        const json::Value& out = (*g)["output"];
        if (out["token_ids"].size() > 0) {
            std::vector<int32_t> prompt, reply;
            std::vector<TokenInfo> info;
            for (const json::Value& v : (*g)["prompt"]["token_ids"].items()) prompt.push_back(static_cast<int32_t>(v.as_int64()));
            for (size_t i = 0; i < out["token_ids"].size(); ++i) {
                reply.push_back(static_cast<int32_t>(out["token_ids"][i].as_int64()));
                TokenInfo ti;
                ti.logprob = static_cast<float>(out["logprobs"][i].as_double());
                const json::Value& ids = out["top_ids"][i];
                ti.n_top = static_cast<int32_t>(std::min<size_t>(ids.size(), kMaxTopLogprobs));
                for (int t = 0; t < ti.n_top; ++t) {
                    ti.top_ids[static_cast<size_t>(t)] = static_cast<int32_t>(ids[static_cast<size_t>(t)].as_int64());
                    ti.top_logprobs[static_cast<size_t>(t)] =
                        static_cast<float>(out["top_logprobs"][i][static_cast<size_t>(t)].as_double());
                }
                info.push_back(ti);
            }
            rig.engine->script(std::move(prompt), std::move(reply), std::move(info));
            ++scripted;
        }
        golden.push_back(std::move(g));
    }

    int plain = 0, streams = 0, lp_files = 0;
    for (size_t k = 0; k < files.size(); ++k) {
        const J& g = *golden[k];
        const std::string name = std::filesystem::path(files[k]).parent_path().filename().string() + "/" +
                                 std::filesystem::path(files[k]).stem().string();
        const json::Value& reqb = g["request"]["body"];
        std::string body;
        json::dump(reqb, body);   // Python's json.dumps(body), as the capture sent it
        const HttpResult res = rig.post(g["request"]["path"].as_string(), body);
        const bool stream = reqb["stream"].as_bool();
        if (!expect(res.status == 200, "%s: HTTP %d %s", name.c_str(), res.status, res.body.substr(0, 200).c_str())) continue;
        const json::Value& gu = stream || !g["response"]["body"].is_object() ? g["reply"]["usage"] : g["response"]["body"]["usage"];
        const int64_t want_cached = name.ends_with("04_off_answer") ? 374 : name.ends_with("10_high_answer") ? 395 : -1;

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
            for (const char* f : {"prompt_tokens", "completion_tokens", "total_tokens"})
                expect(b["usage"][f].as_int64() == gu[f].as_int64(), "%s: usage %s %lld, Basalt %lld", name.c_str(), f,
                       static_cast<long long>(b["usage"][f].as_int64()), static_cast<long long>(gu[f].as_int64()));
            if (want_cached >= 0)
                expect(b["usage"]["prompt_tokens_details"]["cached_tokens"].as_int64() == want_cached,
                       "%s: cached %lld, Basalt %lld", name.c_str(),
                       static_cast<long long>(b["usage"]["prompt_tokens_details"]["cached_tokens"].as_int64()),
                       static_cast<long long>(want_cached));
            if (gc.find("logprobs")) {
                ++lp_files;
                expect(keys(c["logprobs"]) == keys(gc["logprobs"]), "%s: logprobs keys %s, Basalt %s", name.c_str(),
                       join(keys(c["logprobs"])).c_str(), join(keys(gc["logprobs"])).c_str());
                compare_lp_lists(name, "content", entries_of(c["logprobs"]["content"]), entries_of(gc["logprobs"]["content"]));
                compare_lp_lists(name, "reasoning", entries_of(c["logprobs"]["reasoning_content"]),
                                 entries_of(gc["logprobs"]["reasoning_content"]));
                std::vector<std::string> ours, theirs;
                for (const json::Value& x : c["logprobs"]["tool_calls"].items())
                    for (const auto& e : entries_of(x["content"])) ours.push_back(e);
                for (const json::Value& x : gc["logprobs"]["tool_calls"].items())
                    for (const auto& e : entries_of(x["content"])) theirs.push_back(e);
                compare_lp_lists(name, "tool call", ours, theirs);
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
            for (const char* f : {"prompt_tokens", "completion_tokens", "total_tokens"})
                expect(ou[f].as_int64() == tu[f].as_int64(), "%s: usage %s %lld, Basalt %lld", name.c_str(), f,
                       static_cast<long long>(ou[f].as_int64()), static_cast<long long>(tu[f].as_int64()));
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
                compare_lp_lists(name, "streamed content", ours.lp_content, theirs.lp_content);
                compare_lp_lists(name, "streamed reasoning", ours.lp_reasoning, theirs.lp_reasoning);
                compare_lp_lists(name, "streamed tool call", ours.lp_calls, theirs.lp_calls);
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
