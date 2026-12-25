// generate.cpp - the generating routes (S14 2.4-2.10): POST /v1/chat/completions, /v1/completions, /v1/messages and
// /v1/responses, and /v1/messages/count_tokens. Every check before the engine is asked (so every refusal is a plain
// HTTP error), the prompt from fp4_chat (the other two families are first rewritten as chat requests, dialects.h),
// the request handed to the engine, the ends of the thinking (answer room, forced call, S14 2.8) either by the engine
// (ThinkControl) or by further passes, and the reply turned into each family's answer: one JSON body, or an event
// stream. Images and video go through vision.h first (bytes, widened prompt, the tower's rows). The connection
// thread does all of this; the launch thread only fills the Job.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/chat/parser.h"
#include "src/json/json.h"
#include "src/server/api.h"
#include "src/server/job.h"
#include "src/server/util.h"
#include "src/server/writers.h"
#include "src/text/copy_views.h"
#include "src/text/line_numbers.h"
#include "src/text/utf8.h"

namespace fp4::server {

namespace {

// Nemotron-Labs-Cascade-3's ids (tokenizer.json): <|im_end|> 11, </s> 2, </think> 13, <tool_call> 14, "\n" 1010.
// The model has no vision: no id is an image or video pad.
constexpr int32_t kImEnd = 11;
constexpr int32_t kEndOfText = 2;
constexpr int32_t kThinkEnd = 13;
constexpr int32_t kToolCall = 14;       // <tool_call>
constexpr int32_t kToolCallEnd = 15;    // </tool_call>
constexpr int32_t kNewline = 1010;      // "\n": what follows <tool_call> in the call format
constexpr int32_t kImagePad = -1;
constexpr int32_t kVideoPad = -1;
constexpr int kMaxStops = 4;
constexpr int64_t kAnswerRoomMinCap = 32;
constexpr int64_t kAnswerReserveMin = 512;
// Basalt's Qwen4 wrap-up (S14 2.8): written when the thinking reaches its budget; 16 tokens with the </think> in
// Cascade-3's tokenizer too (how well Cascade answers after it is not measured yet).
constexpr std::string_view kWrapUp = "\n\nI have thought about this long enough; time to give my answer.</think>";

struct Fail {
    int status = 400;
    std::string type = "invalid_request_error";
    std::string message;
    std::string code;
    std::string param;
};

// Lever 47 (src/server/README.md "Cache divergence"): NIBBLER_CACHE_TRACE=1 logs a line for every engine pass whose
// prompt left the cached conversation it continues before the point the model's own text reached. Off by default:
// the snippets are conversation text, for the local log only.
bool cache_trace_on() {
    static const bool on = [] {
        const char* e = std::getenv("NIBBLER_CACHE_TRACE");
        return e && *e && e[0] != '0';
    }();
    return on;
}

// Levers 85 and 86 (src/engine/README.md "Diff and JSON views"): drafts only, so on; NIBBLER_DIFF_VIEW=0 and
// NIBBLER_JSON_VIEW=0 turn them off (tests, replays).
bool view_on(const char* name) {
    const char* e = std::getenv(name);
    return !(e && e[0] == '0');
}
bool diff_view_on() {
    static const bool on = view_on("NIBBLER_DIFF_VIEW");
    return on;
}
bool json_view_on() {
    static const bool on = view_on("NIBBLER_JSON_VIEW");
    return on;
}

// ids as text for one line of the log: newlines, tabs, quotes and other controls escaped, media cells as <media>;
// `tail`: keep the end (at most `max` bytes, cut at a character's start) instead of the start
std::string log_snippet(const text::Tokenizer& tok, std::span<const int32_t> ids, size_t max, bool tail) {
    std::string raw;
    for (size_t i = 0; i < ids.size();) {   // runs of text ids decoded at once: a character split over ids stays whole
        size_t j = i;
        while (j < ids.size() && ids[j] >= 0 && ids[j] < tok.vocab_size()) ++j;
        if (j > i) tok.decode(ids.subspan(i, j - i), raw);
        if (j < ids.size()) raw += "<media>", ++j;
        i = j;
    }
    if (raw.size() > max) {
        size_t cut = tail ? raw.size() - max : max;
        while (cut > 0 && cut < raw.size() && (static_cast<unsigned char>(raw[cut]) & 0xC0) == 0x80) tail ? ++cut : --cut;
        raw = tail ? raw.substr(cut) : raw.substr(0, cut);
    }
    std::string out;
    for (char ch : raw) {
        switch (ch) {
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        default:
            if (static_cast<unsigned char>(ch) < 0x20) {
                char b[8];
                std::snprintf(b, sizeof b, "\\x%02x", static_cast<unsigned char>(ch));
                out += b;
            } else {
                out += ch;
            }
        }
    }
    return out;
}

void log_divergence(const text::Tokenizer& tok, std::string_view request, SlotId sid, int pass, const Finish& f) {
    const CacheDivergence& d = f.divergence;
    if (d.ideal < 0 || !cache_trace_on()) return;
    const std::span<const int32_t> cached(d.cached.data(), static_cast<size_t>(d.cached_n));
    const std::span<const int32_t> fresh(d.fresh.data(), static_cast<size_t>(d.fresh_n));
    const auto b = static_cast<size_t>(d.before_n);
    const std::string before = log_snippet(tok, cached.first(std::min(b, cached.size())), 24, true);
    const std::string was = log_snippet(tok, cached.subspan(std::min(b, cached.size())), 40, false);
    const std::string now = log_snippet(tok, fresh.subspan(std::min(b, fresh.size())), 40, false);
    std::fprintf(stderr,
                 "nibbler: cache divergence: request %.*s pass %d (engine id %llu, slot %d): ideal %d, differs at %d "
                 "(%s, conversation prompt %d), resumes at %d, cached text ends at %d in the new prompt: %d tokens read "
                 "again; at \"%s|\": cached \"%s\" new \"%s\" (ids %d / %d)\n",
                 static_cast<int>(request.size()), request.data(), pass, static_cast<unsigned long long>(sid), f.slot,
                 d.ideal, d.at, d.at >= d.prompt ? "in its last reply" : "in the history", d.prompt, d.resume, d.end,
                 d.lost, before.c_str(), was.c_str(), now.c_str(), b < cached.size() ? cached[b] : -1,
                 b < fresh.size() ? fresh[b] : -1);
}

std::string show(const json::Value& v) {
    std::string s;
    json::dump(v, s, {.ensure_ascii = false});
    if (s.size() > 80) s = s.substr(0, 77) + "...";
    return s;
}

struct Params {
    bool stream = false, include_usage = false, return_progress = false, timings_per_token = false;
    int64_t max_tokens = -1;   // -1: all the room the context leaves
    Sampling sampling;
    bool seeded = false;
    bool logprobs = false;
    int32_t top_logprobs = 0;
    std::vector<std::string> stops;
    int64_t budget = 0;            // the request's own thinking budget (> 0), 0 none
    bool budget_explicit = false;  // a budget field was sent (a value <= 0 opts out of the answer room)
    std::string cache_salt;        // the conversation cache shares cells only between requests with the same salt
    bool cache_prompt = true;      // llama.cpp's cache_prompt: false reads the whole prompt cold and keeps nothing
    std::string prediction;        // OpenAI's prediction content (empty: none or unreadable)
    AnswerFormat format;           // response_format and its kin (structured.h); text: none
    // parallel_tool_calls (chat, Responses), false also for Anthropic's tool_choice.disable_parallel_tool_use: at most
    // one call in the reply (a grammar's calls held to one; without a grammar the reply ends with the first complete
    // call)
    bool parallel = true;
    int tier = -1;                 // service_tier: 1 "priority" (watched), 0 "flex" (not), -1 the rule (README "Watched requests")
};

bool fail(Fail& f, std::string message, std::string param = {}) {
    f.message = std::move(message);
    f.param = std::move(param);
    return false;
}

// OpenAI's predicted outputs: {"type": "content", "content": "<text>" | [{"type": "text", "text": "..."}, ...]}. Only
// a speed hint (lookup drafts), so a shape this does not know is ignored rather than refused; text parts are joined.
std::string read_prediction(const json::Value& r) {
    const json::Value* pr = r.find("prediction");
    if (!pr || !pr->is_object()) return {};
    if (const json::Value* t = pr->find("type"); t && !t->is_null() && !(t->is_string() && t->as_string() == "content"))
        return {};
    const json::Value& c = (*pr)["content"];
    if (c.is_string()) return std::string(c.as_string());
    std::string s;
    if (c.is_array())
        for (const json::Value& part : c.items())
            if (part.is_object() && part["text"].is_string() &&
                (!part.find("type") || (part["type"].is_string() && part["type"].as_string() == "text")))
                s += part["text"].as_string();
    return s;
}

// The fields every generating route shares, checked in Basalt's spirit: a bad value is a 400 before anything runs.
// `format_param`: the answer format's field as the client named it (response_format, text.format, ...).
bool read_params(const json::Value& r, Params& p, Fail& f, Api api, std::string_view format_param) {
    if (const json::Value* n = r.find("n"); n && !n->is_null()) {
        if (!n->is_int64() || n->as_int64() != 1) return fail(f, "n: only 1 choice per request, not " + show(*n));
    }
    p.stream = truthy_json(r["stream"]);
    if (const json::Value* so = r.find("stream_options"); so && !so->is_null()) {
        if (!so->is_object()) return fail(f, "stream_options: expected an object, not " + show(*so));
        const json::Value& iu = (*so)["include_usage"];
        if (!iu.is_null() && !iu.is_bool()) return fail(f, "stream_options.include_usage: expected a boolean");
        p.include_usage = iu.as_bool();
    }
    if (const json::Value* rp = r.find("return_progress"); rp && !rp->is_null()) {
        if (!rp->is_bool()) return fail(f, "return_progress: expected a boolean, not " + show(*rp));
        p.return_progress = rp->as_bool();
    }
    p.timings_per_token = truthy_json(r["timings_per_token"]);
    for (std::string_view key : {std::string_view("max_completion_tokens"), std::string_view("max_tokens")}) {
        const json::Value* v = r.find(key);
        if (!v || v->is_null()) continue;
        const std::string_view shown = api == Api::responses ? std::string_view("max_output_tokens") : key;
        if (!v->is_integer()) return fail(f, std::string(shown) + ": expected a whole number, not " + show(*v), std::string(shown));
        const int64_t n = v->is_int64() ? v->as_int64() : (v->integer_text().starts_with('-') ? INT64_MIN : INT64_MAX);
        if (n < -1) return fail(f, std::string(shown) + ": expected a whole number >= -1, not " + show(*v), std::string(shown));
        if (n != 0) {
            p.max_tokens = n;
            break;
        }
    }
    struct Rule {
        std::string_view key, expected;
        int kind;   // 0 number >= 0, 1 (0,1], 2 [0,1], 3 whole >= -1, 4 any number, 5 number > 0
    };
    static constexpr Rule kRules[] = {
        {"temperature", "a number >= 0 (0 = greedy)", 0},
        {"top_p", "0 < top_p <= 1", 1},
        {"min_p", "0 <= min_p <= 1", 2},
        {"top_k", "an integer >= 0 (0 or -1 = off: every token)", 3},
        {"presence_penalty", "a number", 4},
        {"frequency_penalty", "a number", 4},
        {"repetition_penalty", "a number > 0 (1 = off)", 5},
    };
    for (const Rule& rule : kRules) {
        const json::Value* v = r.find(rule.key);
        if (!v || v->is_null()) continue;
        const double x = v->as_double();
        bool ok = v->is_number();
        if (ok) {
            switch (rule.kind) {
                case 0: ok = x >= 0; break;
                case 1: ok = x > 0 && x <= 1; break;
                case 2: ok = x >= 0 && x <= 1; break;
                case 3: ok = v->is_int64() && v->as_int64() >= -1; break;
                case 5: ok = x > 0; break;
                default: break;
            }
        }
        if (!ok)
            return fail(f, std::string(rule.key) + ": expected " + std::string(rule.expected) + ", not " + show(*v),
                        std::string(rule.key));
        if (rule.key == "temperature") p.sampling.temperature = static_cast<float>(x);
        if (rule.key == "top_p") p.sampling.top_p = static_cast<float>(x);
        if (rule.key == "min_p") p.sampling.min_p = static_cast<float>(x);
        if (rule.key == "top_k") p.sampling.top_k = static_cast<int32_t>(std::max<int64_t>(0, v->as_int64()));
        if (rule.key == "presence_penalty") p.sampling.pen.presence = static_cast<float>(x);
        if (rule.key == "frequency_penalty") p.sampling.pen.frequency = static_cast<float>(x);
        if (rule.key == "repetition_penalty") p.sampling.pen.repetition = static_cast<float>(x);
    }
    if (const json::Value* s = r.find("seed"); s && !s->is_null()) {
        if (s->is_int64()) {
            p.sampling.seed = static_cast<uint64_t>(s->as_int64());
        } else if (s->is_integer() && !s->integer_text().starts_with('-') && s->integer_text().size() <= 20) {
            const std::string digits(s->integer_text());
            p.sampling.seed = std::strtoull(digits.c_str(), nullptr, 10);
            if (digits.size() == 20 && digits > "18446744073709551615") return fail(f, "seed: expected an integer, not " + show(*s), "seed");
        } else {
            return fail(f, "seed: expected an integer, not " + show(*s), "seed");
        }
        p.seeded = true;
    }
    if (const json::Value* lp = r.find("logprobs"); lp && !lp->is_null()) {
        if (!lp->is_bool()) return fail(f, "logprobs: expected a boolean, not " + show(*lp));
        p.logprobs = lp->as_bool();
    }
    if (const json::Value* t = r.find("top_logprobs"); t && !t->is_null()) {
        if (!t->is_int64() || t->as_int64() < 0 || t->as_int64() > kMaxTopLogprobs)
            return fail(f, "top_logprobs: expected an integer 0..20, not " + show(*t));
        p.top_logprobs = static_cast<int32_t>(t->as_int64());
    }
    if (const json::Value* st = r.find("stop"); st && !st->is_null()) {
        if (st->is_string()) {
            if (!st->as_string().empty()) p.stops.emplace_back(st->as_string());
        } else if (st->is_array()) {
            if (st->size() > kMaxStops) return fail(f, "stop takes at most 4 strings", "stop");
            for (const json::Value& x : st->items()) {
                if (!x.is_string()) return fail(f, "stop must be a string or a list of strings", "stop");
                if (!x.as_string().empty()) p.stops.emplace_back(x.as_string());
            }
        } else {
            return fail(f, "stop must be a string or a list of strings", "stop");
        }
    } else if (const json::Value* ss = r.find("stop_sequences"); ss && !ss->is_null()) {   // Anthropic, no limit
        for (const json::Value& x : ss->items())
            if (!x.as_string().empty()) p.stops.emplace_back(x.as_string());
    }
    if (const json::Value* lb = r.find("logit_bias"); lb && !lb->is_null() && truthy_json(*lb))
        return fail(f, "logit_bias: not supported by this server");
    // Structured output (structured.h): the format here, its grammar once the prompt's tools are known. Anthropic's
    // output_config.format promises the schema, so a format without "strict" is strict there.
    if (std::string err; !read_answer_format(r, format_param, api == Api::messages, p.format, err))
        return fail(f, std::move(err), std::string(format_param));
    if (const json::Value* pc = r.find("parallel_tool_calls"); pc && !pc->is_null()) {
        if (!pc->is_bool()) return fail(f, "parallel_tool_calls: expected a boolean, not " + show(*pc), "parallel_tool_calls");
        p.parallel = pc->as_bool();
    }
    if (const json::Value& tc = r["tool_choice"]; tc.is_object()) {   // Anthropic's form of the same (Messages)
        const json::Value& d = tc["disable_parallel_tool_use"];
        if (!d.is_null() && !d.is_bool())
            return fail(f, "tool_choice.disable_parallel_tool_use: expected a boolean, not " + show(d), "tool_choice");
        if (d.is_bool() && d.as_bool()) p.parallel = false;
    }
    // The thinking budget (S14 2.8): the first of these fields that is set; a whole number, <= 0 means none.
    const json::Value* b = nullptr;
    for (std::string_view key : {"reasoning_budget_tokens", "thinking_budget_tokens", "reasoning_budget"})
        if (const json::Value* v = r.find(key); v && !v->is_null()) {
            b = v;
            break;
        }
    if (!b)
        if (const json::Value* v = r["thinking"].find("budget_tokens"); v && !v->is_null()) b = v;
    if (b) {
        p.budget_explicit = true;
        const double x = b->as_double();
        if (!b->is_number() || (b->is_real() && x != std::floor(x)) || (!b->is_int64() && !b->is_real()))
            return fail(f, "reasoning_budget_tokens: expected a whole number (0 = none), not " + show(*b),
                        "reasoning_budget_tokens");
        p.budget = x > 0 ? static_cast<int64_t>(x) : 0;
    }
    // vLLM's cache_salt: requests with different salts never share cached prompt cells (cold reads for benchmarks,
    // users kept apart). An empty string is no salt.
    if (const json::Value* cs = r.find("cache_salt"); cs && !cs->is_null()) {
        if (!cs->is_string()) return fail(f, "cache_salt: expected a string, not " + show(*cs), "cache_salt");
        p.cache_salt = cs->as_string();
    }
    // llama.cpp's cache_prompt: false reads the prompt cold (no match, the vision tower runs) and leaves nothing in
    // the caches, so a benchmark's reads cannot push real conversations out. Missing or null: true.
    if (const json::Value* cp = r.find("cache_prompt"); cp && !cp->is_null()) {
        if (!cp->is_bool()) return fail(f, "cache_prompt: expected a boolean, not " + show(*cp), "cache_prompt");
        p.cache_prompt = cp->as_bool();
    }
    // OpenAI defines it for chat completions only (not for Messages or Responses, whose bodies reach here rewritten);
    // /v1/completions takes it as well
    if (api == Api::chat || api == Api::completions) p.prediction = read_prediction(r);
    // OpenAI's service_tier as the request's own say in the automatic slice (lever 22, README "Watched requests"):
    // "priority" is watched, "flex" may wait for other requests' reads; other values (auto, default, Anthropic's
    // standard_only) leave it to the rule. A scheduling hint only, so nothing is refused.
    if (const json::Value* st = r.find("service_tier"); st && st->is_string()) {
        if (st->as_string() == "priority") p.tier = 1;
        else if (st->as_string() == "flex") p.tier = 0;
    }
    return true;
}

// Cuts the answer text at the first stop string, holding back only a tail that could still start one.
class StopMatcher {
public:
    explicit StopMatcher(const std::vector<std::string>& stops) : stops_(stops) {}
    bool active() const { return !stops_.empty(); }
    bool hit() const { return hit_ != nullptr; }
    std::string_view which() const { return hit_ ? std::string_view(*hit_) : std::string_view(); }

    std::string push(std::string_view text) {
        if (stops_.empty()) return std::string(text);
        if (hit_) return {};
        held_ += text;
        size_t first = std::string::npos;
        for (const std::string& s : stops_) {
            const size_t at = held_.find(s);
            if (at < first) {
                first = at;
                hit_ = &s;
            }
        }
        if (first != std::string::npos) {
            std::string out = held_.substr(0, first);
            held_.clear();
            return out;
        }
        size_t keep = 0;
        for (const std::string& s : stops_) {
            for (size_t k = std::min(s.size() - 1, held_.size()); k > keep; --k) {
                if (held_.compare(held_.size() - k, k, s, 0, k) == 0) {
                    keep = k;
                    break;
                }
            }
        }
        std::string out = held_.substr(0, held_.size() - keep);
        held_.erase(0, held_.size() - keep);
        return out;
    }

    std::string flush() {
        std::string out;
        out.swap(held_);
        return out;
    }

private:
    const std::vector<std::string>& stops_;
    std::string held_;
    const std::string* hit_ = nullptr;
};

// The tools as the monitor shows them: name, description and parameters, shortened (Basalt's form).
std::string monitor_tools(std::span<const chat::ToolSpec> tools) {
    std::string s;
    JsonOut j(s);
    j.arr();
    size_t n = 0;
    for (const chat::ToolSpec& t : tools) {
        if (++n > kMonitorTools) break;
        std::string desc(t.function["description"].as_string());
        cut_chars(desc, 500);
        j.obj().kv("name", t.name).kv("description", desc).key("params").arr();
        const json::Value& params = t.function["parameters"];
        const json::Value& req = params["required"];
        for (const json::Member& m : params["properties"].members()) {
            bool required = false;
            for (const json::Value& x : req.items()) required = required || x.as_string() == m.key;
            std::string pd(m.value["description"].as_string());
            cut_chars(pd, 200);
            j.obj().kv("name", m.key);
            if (m.value["type"].is_string())
                j.kv("type", m.value["type"].as_string());
            else
                j.kv_null("type");
            j.kv_bool("required", required).kv("description", pd).end_obj();
        }
        j.end_arr().end_obj();
    }
    j.end_arr();
    return s;
}

// Where the tool `name` sits in the body as the client sent it, for errors: "tools[2].function" (chat), "tools[2]"
// (Messages, whose tools the dialect rewrites one for one), the Responses tool's own path (namespaces flattened).
std::string tool_path(Api api, const json::Value& root, const ResponsesInfo& rinfo, std::string_view name) {
    if (api == Api::responses) {
        for (const ResponsesTool& t : rinfo.tools)
            if (t.flat == name) return t.param;
        return "tools";
    }
    const json::Value& tools = root["tools"];
    for (size_t i = 0; i < tools.size(); ++i) {
        const json::Value& t = tools[i];
        const bool wrapped = t["type"].as_string() == "function" && t["function"].is_object();
        if ((wrapped ? t["function"]["name"] : t["name"]).as_string() != name) continue;
        return "tools[" + std::to_string(i) + "]" + (wrapped && api == Api::chat ? ".function" : "");
    }
    return "tools";
}

// The request's tools as the grammar sees them (structured.h): each one's schema and strict flag (chat:
// function.strict; Messages and Responses tools arrive with it there, rewritten) and the path of its schema for errors.
bool grammar_tools(Api api, const json::Value& root, const ResponsesInfo& rinfo, std::span<const chat::ToolSpec> tools,
                   std::vector<GrammarTool>& out, Fail& f) {
    out.clear();
    for (const chat::ToolSpec& t : tools) {
        GrammarTool g;
        g.name = t.name;
        if (const json::Value* pv = t.function.find("parameters"); pv && pv->is_object()) g.parameters = pv;
        const std::string at = tool_path(api, root, rinfo, t.name);
        if (const json::Value* s = t.function.find("strict"); s && !s->is_null()) {
            if (!s->is_bool()) return fail(f, at + ".strict: expected a boolean, not " + show(*s), at + ".strict");
            g.strict = s->as_bool();
        }
        g.param = at + (api == Api::messages ? ".input_schema" : ".parameters");
        out.push_back(std::move(g));
    }
    return true;
}

// Where an answer format's errors point: the field as each family names it.
std::string format_param(Api api, const json::Value& sent) {
    if (api == Api::responses) return "text.format";
    if (api == Api::messages) return sent["output_config"].find("format") ? "output_config.format" : "output_format";
    return "response_format";
}

enum class Cat : uint8_t { content, reasoning, call };

// How the thinking of a request ends besides the model's own </think> (S14 2.8), worked out before the first pass.
struct ThinkPlan {
    bool thinking = false;           // the prompt ends inside an open <think>
    int64_t budget = 0;              // > 0: thinking tokens before the wrap-up
    std::vector<int32_t> wrap;       // the wrap-up, or a bare </think> when the cap has no room for it
    std::vector<int32_t> close;      // a bare </think>
    int32_t loop_tokens = 0;
    std::vector<int32_t> after;      // the forced call's opening, after </think>
};

// What the first submit needs and the later passes reuse.
struct PassBase {
    std::vector<int32_t> ids;                  // the prompt (forced opening included when thinking is off)
    std::vector<chat::Segment> segments;
    Sampling sampling;
    int32_t top_logprobs = -1;
    std::string cache_salt;                    // Params::cache_salt, for every pass
    bool cache_prompt = true;                  // Params::cache_prompt, for every pass
    bool watched = true;                       // RequestSpec::watched, for every pass (README "Watched requests")
    std::vector<int32_t> prediction;           // Params::prediction tokenized, for every pass (empty: none)
    std::vector<int32_t> unnumbered;           // RequestSpec::unnumbered, for every pass (empty: none)
    std::vector<int32_t> views;                // RequestSpec::views, for every pass (empty: none)
    std::shared_ptr<const chat::CallNames> call_names;   // RequestSpec::call_names, for every pass (null: none)
    RequestSpec::GrammarSpec grammar;          // structured output: the first pass's; later passes start it at once
    std::vector<int32_t> opening;              // the forced call's opening: a pass whose ids end with it starts the name
    std::vector<MediaRows> media;              // the tower's rows of the images and video groups; their owners keep
                                               // the rows alive while the request runs (every pass reads them)
};

// Impl::preparing (/v1/status) while a request is checked and encoded, its pictures fetched and run through the image
// encoder, its grammar compiled, before the engine has it: raised on arrival, lowered once, by done() at the hand-off
// to the engine or before a refusal goes out, or by the destructor on any other way out (an exception). So a request
// being prepared never shows the server idle, and a client holding its refusal never finds it still counted.
// The monitor record of a request that left the handler by an exception (net/http.h answers 500): closed as an error,
// so /api/monitor and the agents view do not show it running for ever. Every normal way out closes it itself.
class RecordGuard {
public:
    explicit RecordGuard(MonitorRecord& rec) : rec_(rec) {}
    ~RecordGuard() {
        try {
            std::lock_guard lock(rec_.mu);
            if (rec_.finished_at >= 0) return;
            rec_.finished_at = unix_now();
            rec_.state = "error";
            rec_.http_status = 500;
            rec_.error = "internal error (the server log has it)";
        } catch (...) {
        }
    }
    RecordGuard(const RecordGuard&) = delete;
    RecordGuard& operator=(const RecordGuard&) = delete;

private:
    MonitorRecord& rec_;
};

class PrepareCount {
public:
    explicit PrepareCount(std::atomic<int64_t>& n) : n_(&n) { ++*n_; }
    ~PrepareCount() { done(); }
    PrepareCount(const PrepareCount&) = delete;
    PrepareCount& operator=(const PrepareCount&) = delete;
    void done() {
        if (n_) --*n_;
        n_ = nullptr;
    }

private:
    std::atomic<int64_t>* n_;
};

// One request from its submission to its last byte.
class Generation {
public:
    Generation(ApiServer::Impl& s, net::Response& res, MonitorRecord& rec, const Params& p, Api api, std::string id,
               std::string_view model, std::string_view asked, std::string_view path, PassBase base, int64_t cap,
               ThinkPlan think, bool one_call, std::unique_ptr<Writer> writer)
        : s_(s), res_(res), rec_(rec), p_(p), api_(api), chat_(api != Api::completions), id_(std::move(id)),
          asked_(asked), path_(path), base_(std::move(base)), prompt_tokens_(base_.ids.size()), cap_(cap),
          think_(std::move(think)), one_call_(one_call), engine_ctl_(s.engine.think_control()), writer_(std::move(writer)),
          stops_(p.stops), parser_(s.tok), utf_(s.tok) {
        created_ = static_cast<int64_t>(unix_now());
        JsonOut j(head_);
        head_ = "data: ";
        j.obj().kv("id", id_).kv("object", api == Api::chat ? "chat.completion.chunk" : "text_completion.chunk");
        j.kv_int("created", created_).kv("model", model).key("choices");
        head_ += '[';
        model_ = model;
        think_live_ = think_.thinking;
    }

    void start_parser(bool thinking, std::span<const chat::ToolSpec> tools, std::span<const int32_t> opening,
                      bool forced) {
        // A call to a tool the request does not offer is a call like the others (an agent answers "unknown tool" and
        // the model corrects itself); the text the model wrote when the request offers no tools (none sent, or
        // tool_choice none: the client asked for no calls), when the name is no function name, or with
        // --unknown-calls-as-text (README "Tool calls", GitHub issue #8 of the Mistral fork).
        const chat::Unknown unknown = tools.empty() || s_.cfg.unknown_calls_as_text ? chat::Unknown::text
                                                                                    : chat::Unknown::name_like;
        // A request that forces its call (tool_choice required or named: the server's opening, or a grammar of calls)
        // gets it in the answer: a call written inside the thinking stays reasoning text there, so a named choice's
        // reply is not ended by a call the model only thought about, nor given two calls.
        parser_.reset(thinking, tools, unknown, !forced);
        // One call (named, parallel_tool_calls false): the engine ends the reply at the answer's first </tool_call>
        // too (RequestSpec::one_call), so the conversation cache holds what the next turn's prompt repeats.
        engine_one_call_ = one_call_ && !tools.empty();
        // The call guard (docs/LEVERS.md lever 46, src/server README "Call guard"): a <tool_call> the model writes in
        // the answer must go on with "\n<function=NAME>"; when the model's next id is not "\n", the server writes
        // "\n<function" itself (one more pass, like a forced call) instead of a call the parser cannot read. Not the
        // "=": the model writes it fused with the name ("=read"), and a lone "=" pushes it to other names.
        // NIBBLER_CALL_GUARD=0 switches it off. Not with a grammar: one that covers calls writes them right itself, and
        // the guard's pass would start a trigger's grammar in the prompt, where the engine never sees it written.
        const char* g = std::getenv("NIBBLER_CALL_GUARD");
        call_guard_ = !tools.empty() && !(g && g[0] == '0') && !base_.grammar.program;
        if (call_guard_) {
            s_.tok.encode("\n<function", call_rest_);
            call_guard_ = !call_rest_.empty() && call_rest_[0] == kNewline;
        }
        // The forced opening is part of the prompt, but the parser must read it: with the first batch of the engine's
        // ids (run_pass, feed_opening), since a named choice's opening already starts the call (its tool_start belongs
        // in the stream after the prompt's progress, at the first token's time).
        opening_.assign(opening.begin(), opening.end());
    }

    // The first pass: what the engine is asked first (the caller refuses the request if the engine does not take it).
    RequestSpec first_spec() {
        RequestSpec spec;
        spec.ids = base_.ids;
        spec.segments = base_.segments;
        spec.sampling = base_.sampling;
        spec.max_tokens = static_cast<int32_t>(cap_);
        spec.top_logprobs = base_.top_logprobs;
        spec.media = base_.media;
        spec.cache_salt = base_.cache_salt;
        spec.cache_prompt = base_.cache_prompt;
        spec.watched = base_.watched;
        spec.prediction = base_.prediction;
        spec.unnumbered = base_.unnumbered;
        spec.views = base_.views;
        names(spec);
        grammar(spec, false);
        if (engine_ctl_ && think_.thinking) {
            spec.think.thinking = true;
            spec.think.budget = static_cast<int32_t>(think_.budget);
            spec.think.wrap = think_.wrap;
            spec.think.close = think_.close;
            spec.think.loop_tokens = think_.loop_tokens;
            spec.think.after = think_.after;
        } else if (think_.thinking && !think_.after.empty()) {
            spec.stop_ids = stop_think_;   // the server writes the forced opening after the model's </think>
        }
        one_call(spec);
        return spec;
    }

    // The first pass's submission. The Generation owns the Job from here until the engine says done: a way out of
    // run() before that (an exception) cancels the request and waits in the destructor, so the engine never writes
    // into a freed Job.
    Result<SlotId> submit_first() {
        job_ = std::make_unique<Job>();
        Result<SlotId> sid = s_.engine.submit(first_spec(), job_.get());
        if (sid) sid_ = *sid, job_live_ = true;
        return sid;
    }

    // /v1/status (Impl::taken, ended): the engine took the request. Each taken request ends exactly once: finish()
    // counts it before the end goes out, the destructor one that finish() never reached (an exception, which
    // net/http.h answers with a 500 while the server goes on), so none stays counted as running for ever; the
    // destructor also writes its /metrics line (finish "error"), and RecordGuard closes its monitor record.
    void count_taken() {
        ++s_.taken;
        taken_ = true;
    }
    // An exception that left run() while the engine still had the pass: the engine is told to stop, and the Job (the
    // engine's Sink) lives until it says done; only then the request counts as ended.
    ~Generation() {
        if (job_live_) {
            s_.engine.cancel(sid_);
            Job::Batch b;
            do job_->wait_take(b, 10);
            while (!b.done);
        }
        if (listed_) delist(sid_);
        count_end();
        if (taken_ && !metrics_added_) {
            try {
                FinishedRequest fr;
                fr.id = rec_.id;
                fr.path = rec_.path;
                fr.finish = "error";
                fr.time = rec_.started_at;
                fr.duration_s = unix_now() - rec_.started_at;
                fr.prompt_tokens = static_cast<int32_t>(prompt_tokens_);
                fr.output_tokens = static_cast<int32_t>(generated_);
                fr.ttft_s = first_token_s_;
                s_.metrics.add(fr);
            } catch (...) {
            }
        }
    }
    Generation(const Generation&) = delete;
    Generation& operator=(const Generation&) = delete;

    // Runs until the engine is done with the request (all passes). Returns after the answer has been sent.
    void run() {
        started_ = unix_now();
        enlist(sid_);
        {
            std::lock_guard lock(rec_.mu);
            rec_.prompt_tokens = static_cast<int32_t>(prompt_tokens_);
        }
        if (p_.stream) {
            res_.header("Cache-Control", "no-cache");
            res_.header("X-Accel-Buffering", "no");
            res_.header("X-Request-Id", writer_ ? writer_->id() : std::string_view(id_));
            if (!res_.begin(200, "text/event-stream")) gone_ = true;
            out_.clear();
            if (writer_) {
                writer_->begin(out_);
            } else if (chat_) {
                chunk_begin();
                out_ += "{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}";
                out_ += "]}\n\n";
            }
            flush_out();
        }
        last_write_ = mono_ms();
        for (;;) {
            const bool more = run_pass(*job_, sid_);
            delist(sid_);
            if (!more) return;
            // The next pass: the prompt, everything kept so far, and what the server wrote itself.
            std::vector<int32_t> ids = base_.ids;
            ids.insert(ids.end(), kept_.begin(), kept_.end());
            std::vector<chat::Segment> segments = base_.segments;
            if (!segments.empty()) {   // the kept ids as one segment, so the segments still cover the prompt
                chat::Segment tail;
                tail.token_begin = static_cast<uint32_t>(base_.ids.size());
                tail.token_end = static_cast<uint32_t>(ids.size());
                tail.text_begin = tail.text_end = segments.back().text_end;
                segments.push_back(tail);
            }
            RequestSpec spec;
            spec.ids = ids;
            spec.segments = segments;
            spec.sampling = base_.sampling;
            spec.max_tokens = static_cast<int32_t>(cap_ - generated_);
            spec.top_logprobs = base_.top_logprobs;
            spec.media = base_.media;   // the spans lie in the old prompt: their cells stay
            spec.cache_salt = base_.cache_salt;
            spec.cache_prompt = base_.cache_prompt;
            spec.watched = base_.watched;
            spec.prediction = base_.prediction;
            spec.unnumbered = base_.unnumbered;
            spec.views = base_.views;
            names(spec);
            grammar(spec, true);
            if (think_live_ && !think_.after.empty()) spec.stop_ids = stop_think_;
            one_call(spec);
            ++passes_;
            job_ = std::make_unique<Job>();   // the last pass's Job is done (run_pass returned after b.done)
            Result<SlotId> next = s_.engine.submit(spec, job_.get());
            if (!next) {
                Finish f = total_;
                f.reason = FinishReason::error;
                f.error = "the engine did not take the request's next pass";
                out_.clear();
                finish(f);
                return;
            }
            sid_ = *next;
            job_live_ = true;
            enlist(sid_);
        }
    }

private:
    struct Pending {
        int32_t id;
        TokenInfo info;
    };
    struct Call {
        std::string id, name, args;
        bool complete = false, ended = false;
    };

    // A forced call's name (README "Call names"): every pass carries the constraint; it starts at once in a pass whose
    // prompt ends with the opening (thinking off, or the opening the server wrote after </think>), else after the
    // engine wrote ThinkControl::after.
    void names(RequestSpec& spec) const {
        if (!base_.call_names) return;
        spec.call_names = base_.call_names;
        const size_t n = base_.opening.size();
        spec.call_names_now = n > 0 && spec.ids.size() >= n &&
                              std::equal(base_.opening.begin(), base_.opening.end(), spec.ids.end() - static_cast<ptrdiff_t>(n));
    }

    // Structured output: every pass carries the grammar. A later pass after the server ended the thinking (the call
    // guard is off with a grammar) has a prompt that ends where the answer begins: the grammar that waited for the
    // thinking's end starts at once there. A one-call pass after a call that went out as text (RequestSpec::one_call)
    // goes on where the last one stopped: past the thinking the grammar starts at once, inside it it still waits.
    void grammar(RequestSpec& spec, bool later) const {
        if (!base_.grammar.program) return;
        spec.grammar = base_.grammar;
        if (later && !think_live_ && spec.grammar.start == RequestSpec::GrammarSpec::Start::after_think)
            spec.grammar.start = RequestSpec::GrammarSpec::Start::now;
    }

    // One call wanted: the engine's stop at the answer's first </tool_call>. Only where the engine knows where the
    // thinking ends: with its ThinkControl, or in a pass whose prompt is past the thinking (the server's own control
    // ends the thinking itself, the engine sees an answer from the first token).
    void one_call(RequestSpec& spec) {
        spec.one_call = engine_one_call_ && (engine_ctl_ || !think_live_);
        pass_one_call_ = spec.one_call;
    }

    // The forced opening (start_parser) through the parser, once: with the pass's first ids, or at its end if none came.
    void feed_opening() {
        if (opening_.empty()) return;
        std::vector<chat::Event> events;
        for (int32_t id : opening_) {
            parser_.push(id, events);
            for (const chat::Event& e : events) on_event(e);
        }
        opening_.clear();
    }

    void count_end() {
        if (taken_ && !end_counted_) ++s_.ended;
        end_counted_ = true;
    }

    void enlist(SlotId sid) {
        listed_ = true;
        std::lock_guard lock(s_.active_mu);
        s_.active[sid] = ActiveRequest{started_, std::string(path_), std::string(asked_), static_cast<int32_t>(cap_),
                                       api_ == Api::messages ? "anthropic" : api_ == Api::responses ? "responses" : "openai"};
    }
    void delist(SlotId sid) {
        listed_ = false;
        std::lock_guard lock(s_.active_mu);
        s_.active.erase(sid);
    }

    // One engine pass. True when another pass follows (the server ended the thinking or wrote ids itself, or the
    // engine's one-call stop came at a </tool_call> that closed no call).
    bool run_pass(Job& job, SlotId sid) {
        Job::Batch b;
        bool cancel_sent = false;
        int32_t last_id = -1;   // the pass's last id the parser read
        std::vector<chat::Event> events;
        for (;;) {
            job.wait_take(b, 10);
            if (slot_of_ != sid && (b.has_progress || !b.ids.empty())) note_slot(sid);
            if (!gone_ && res_.cancelled()) gone_ = true;
            if ((gone_ || stops_.hit() || cut_) && !cancel_sent) {
                s_.engine.cancel(sid);
                cancel_sent = true;
            }
            out_.clear();
            if (b.has_progress) on_progress(b.progress);
            if (!b.ids.empty()) {
                const bool first_batch = first_token_s_ < 0;
                if (first_batch) {
                    first_token_s_ = unix_now() - rec_.started_at;
                    first_token_ms_ = mono_ms();
                    std::lock_guard lock(rec_.mu);
                    rec_.first_token_s = first_token_s_;
                    rec_.state = "generating";
                }
                if (p_.return_progress && progress_sent_ && last_progress_.processed < last_progress_.total) {
                    last_progress_.processed = last_progress_.total;   // the read is over: the last one says so
                    progress_chunk(last_progress_);
                }
                feed_opening();
                for (size_t i = 0; i < b.ids.size(); ++i) {
                    if (ended_ || cut_) break;
                    const int32_t id = b.ids[i];
                    if (!chat_) {
                        ++generated_;
                        // /v1/completions with logprobs (the chat form: tools/toolgate.py reads a call's second token)
                        if (p_.logprobs && !stops_.hit() && i < b.info.size() && id != kImEnd && id != kEndOfText)
                            pending_.push_back({id, b.info[i]});
                        if (!stops_.hit()) raw_token(id);
                        continue;
                    }
                    const bool in_think = parser_.in_thinking();
                    if (call_open_) {   // the id after a <tool_call> of the answer (call guard)
                        call_open_ = false;
                        if (id != kNewline && !stops_.hit()) {
                            inject_ = call_rest_;
                            cut_ = true;
                            break;
                        }
                    }
                    if (!engine_ctl_ && think_live_ && in_think && (id == kImEnd || id == kEndOfText)) {
                        // The turn ended inside the thinking: close it and let the model answer (not counted).
                        decide(think_.close);
                        break;
                    }
                    ++generated_;
                    kept_.push_back(id);
                    if (stops_.hit()) continue;
                    if (p_.logprobs && i < b.info.size() && id != kThinkEnd && id != kImEnd && id != kEndOfText)
                        pending_.push_back({id, b.info[i]});
                    if (in_think) ++reasoning_tokens_;
                    ended_ = parser_.push(id, events);
                    last_id = id;
                    for (const chat::Event& e : events) on_event(e);
                    call_open_ = call_guard_ && id == kToolCall && !in_think && !ended_;
                    if (calls_done_) {
                        cut_ = true;   // no second call: a named choice (Basalt's rule) or parallel_tool_calls false
                        break;
                    }
                    if (!engine_ctl_ && think_live_ && in_think) watch_thinking(id);
                }
                if (first_batch) first_batch_n_ = generated_;
                if (s_.cfg.ids_taken) s_.cfg.ids_taken();
            }
            // A cut or a stop string in this batch: the engine stops now, not after the next wait (its rounds would
            // only be dropped, and the conversation cache would hold them).
            if ((stops_.hit() || cut_) && !cancel_sent && !b.done) {
                s_.engine.cancel(sid);
                cancel_sent = true;
            }
            if (b.done) {
                job_live_ = false;   // the engine is done with the Job
                feed_opening();      // no ids came (an error, a cancel during the read)
                log_divergence(s_.tok, writer_ ? writer_->id() : std::string_view(id_), sid, passes_, b.finish);
                accumulate(b.finish);
                if (!inject_.empty() && !gone_ && !stops_.hit() && b.finish.reason != FinishReason::error) {
                    write_own();
                    if (generated_ < cap_ && !ended_) {
                        flush_out();
                        return true;
                    }
                    Finish f = total_;
                    f.reason = FinishReason::length;
                    finish(f);
                    return false;
                }
                // The engine's one-call stop (RequestSpec::one_call) at a </tool_call> that closed no call the client
                // gets: a call that went out as text (--unknown-calls-as-text, a name that is no function name), or
                // the tag alone in the answer. The model goes on from there in one more pass, which keeps the stop, so
                // a real call after it is kept; its prompt is everything delivered, a cache hit up to that id. Without
                // room for an id after it the reply ends there with finish length.
                if (pass_one_call_ && chat_ && b.finish.reason == FinishReason::stop && last_id == kToolCallEnd &&
                    !calls_done_ && !ended_ && !cut_ && !gone_ && !stops_.hit()) {
                    if (generated_ < cap_) {
                        think_live_ = parser_.in_thinking();
                        flush_out();
                        return true;
                    }
                    Finish f = total_;
                    f.reason = FinishReason::length;
                    finish(f);
                    return false;
                }
                finish(total_);
                return false;
            }
            if (!b.ids.empty()) live_timings();
            if (p_.stream && !gone_ && out_.empty() && mono_ms() - last_write_ >= s_.cfg.keepalive_ms) {
                if (writer_) writer_->keepalive(out_);
                else out_ = ": keep-alive\n\n";
            }
            flush_out();
        }
    }

    // The slot this pass runs in, for the agents view: looked up in the engine's snapshot once per pass, at its first
    // progress or tokens (a snapshot that does not show the row yet is asked again at the next batch).
    void note_slot(SlotId sid) {
        const StatusSnapshot st = s_.engine.status();
        for (int32_t r = 0; r < st.total_slots && r < kMaxSlots; ++r) {
            if (st.slots[r].request != sid) continue;
            slot_of_ = sid;
            std::lock_guard lock(rec_.mu);
            rec_.slot = r;
            return;
        }
    }

    // The server ends the thinking with `ids` (and the forced opening): the rest of this pass is dropped.
    void decide(const std::vector<int32_t>& ids) {
        inject_ = ids;
        inject_.insert(inject_.end(), think_.after.begin(), think_.after.end());
        cut_ = true;
    }

    // After a token inside the thinking, without the engine's ThinkControl: the model's </think> (then the forced
    // opening), the budget, a loop of one token.
    void watch_thinking(int32_t id) {
        if (id == kThinkEnd || !parser_.in_thinking()) {
            think_live_ = false;
            if (!think_.after.empty()) decide({});
            return;
        }
        ++thought_;
        run_n_ = id == run_id_ ? run_n_ + 1 : 1;
        run_id_ = id;
        if (think_.budget > 0 && thought_ >= think_.budget) decide(think_.wrap);
        else if (think_.loop_tokens > 0 && run_n_ >= think_.loop_tokens) decide(think_.close);
    }

    // The ids the server decided on go to the client and into the next pass's prompt as if the model wrote them.
    void write_own() {
        std::vector<chat::Event> events;
        for (int32_t id : inject_) {
            if (generated_ >= cap_ || ended_) break;
            ++generated_;
            kept_.push_back(id);
            if (parser_.in_thinking()) ++reasoning_tokens_;
            ended_ = parser_.push(id, events);
            for (const chat::Event& e : events) on_event(e);
        }
        inject_.clear();
        cut_ = false;
        think_live_ = parser_.in_thinking();
    }

    // The clocks of all passes: the first pass's prompt read; decoding and the later passes' reads as decode time.
    void accumulate(const Finish& f) {
        if (passes_ == 1) {
            total_ = f;
            return;
        }
        total_.reason = f.reason;
        total_.slot = f.slot;
        total_.error = f.error;
        total_.predicted_ms += f.prompt_ms + f.predicted_ms;
        total_.decoded_n += f.decoded_n;
        total_.predicted_n += f.predicted_n;
        total_.draft_n += f.draft_n;
        total_.draft_accepted += f.draft_accepted;
        total_.prediction_accepted += f.prediction_accepted;
        total_.clocks = total_.clocks && f.clocks;
    }

    void chunk_begin() { out_ += head_; }
    void chunk_end() {
        out_ += ']';
        if (p_.timings_per_token && generated_ > 0) out_ += ", \"timings\": " + running_timings();
        out_ += "}\n\n";
    }

    void flush_out() {
        if (out_.empty() || !p_.stream || gone_) {
            out_.clear();
            return;
        }
        if (!res_.write(out_)) gone_ = true;
        last_write_ = mono_ms();
        out_.clear();
    }

    void on_progress(const Progress& pr) {
        {
            std::lock_guard lock(rec_.mu);
            if (rec_.state == "queued") rec_.state = "generating";
        }
        if (passes_ > 1) return;   // a later pass re-reads the kept conversation: not the client's prompt
        read_ = pr;
        if (!p_.return_progress || !p_.stream || writer_) return;
        last_progress_ = pr;
        progress_chunk(pr);
    }

    void progress_chunk(const Progress& pr) {
        progress_sent_ = true;
        chunk_begin();
        out_ += "{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": null}, \"finish_reason\": null}], ";
        JsonOut j(out_);
        out_ += "\"prompt_progress\": ";
        j.obj().kv_int("total", pr.total).kv_int("cache", pr.cached).kv_int("processed", pr.processed);
        j.kv_int("time_ms", static_cast<int64_t>(pr.ms)).end_obj();
        out_ += "}\n\n";
    }

    // timings while the request runs (timings_per_token, and the monitor record): the engine's read of the prompt,
    // and the writing on the server's clock from the first token on. That clock starts when the first batch of ids
    // arrives (a round's worth, up to the drafts it kept), so the rate counts the ids after that batch, and is 0 until
    // a later batch came (n / ms showed 500,000 tok/s and more for one token, the Mistral fork's issue #8).
    std::string running_timings() const {
        std::string s;
        JsonOut j(s);
        const int64_t prompt_n = std::max<int64_t>(0, static_cast<int64_t>(prompt_tokens_) - read_.cached);
        const double pms = read_.ms;
        const double dms = first_token_ms_ > 0 ? mono_ms() - first_token_ms_ : 0.0;
        auto per_token = [](double ms, int64_t n) { return n > 0 ? round_to(ms / static_cast<double>(n), 3) : 0.0; };
        auto per_second = [](double ms, int64_t n) { return ms > 0 && n > 0 ? round_to(static_cast<double>(n) * 1000.0 / ms, 1) : 0.0; };
        j.obj().kv_int("cache_n", read_.cached).kv_int("prompt_n", prompt_n).kv_num("prompt_ms", round_to(pms, 1));
        j.kv_num("prompt_per_token_ms", per_token(pms, prompt_n)).kv_num("prompt_per_second", per_second(pms, prompt_n));
        j.kv_int("predicted_n", generated_).kv_num("predicted_ms", round_to(dms, 1));
        const int64_t later = first_batch_n_ >= 0 ? generated_ - first_batch_n_ : 0;
        j.kv_num("predicted_per_token_ms", per_token(dms, later)).kv_num("predicted_per_second", per_second(dms, later));
        j.end_obj();
        return s;
    }

    void live_timings() {
        const std::string t = running_timings();
        std::lock_guard lock(rec_.mu);
        if (rec_.finished_at < 0) rec_.timings = t;
        rec_.output_tokens = static_cast<int32_t>(generated_);
    }

    // ---- logprobs ----------------------------------------------------------------------------------------------

    void lp_entry(std::string& s, int32_t id, float lp) const {
        const std::string_view bytes = s_.tok.token_bytes(id);
        std::string text;
        text::utf8_sanitize(bytes, text);
        JsonOut j(s);
        j.obj().kv("token", text).kv_num("logprob", round_to(lp, 6)).key("bytes").arr();
        for (unsigned char c : bytes) j.integer(c);
        j.end_arr();
    }

    std::string entries(const std::vector<Pending>& list) const {
        std::string s = "[";
        for (size_t k = 0; k < list.size(); ++k) {
            if (k) s += ", ";
            const Pending& e = list[k];
            lp_entry(s, e.id, e.info.logprob);
            s += ", \"top_logprobs\": [";
            for (int t = 0; t < e.info.n_top; ++t) {
                if (t) s += ", ";
                lp_entry(s, e.info.top_ids[static_cast<size_t>(t)], e.info.top_logprobs[static_cast<size_t>(t)]);
                s += '}';
            }
            s += "]}";
        }
        s += ']';
        return s;
    }

    // Gives the entries that wait to the piece of text that now goes out (Basalt attaches them the same way).
    std::string take_logprobs(Cat cat, uint32_t call) {
        if (!p_.logprobs) return {};
        last_cat_ = cat;
        last_call_ = call;
        if (pending_.empty()) return {};
        const std::string list = entries(pending_);
        pending_.clear();
        if (!p_.stream) {
            std::string& into = cat == Cat::content ? lp_content_ : cat == Cat::reasoning ? lp_reasoning_ : lp_call(call);
            if (into.empty())
                into = list;
            else
                into.insert(into.size() - 1, ", " + list.substr(1, list.size() - 2));
            return {};
        }
        std::string s = ", \"logprobs\": {\"content\": ";
        if (cat == Cat::content) {
            s += list;
        } else if (cat == Cat::reasoning) {
            s += "[], \"reasoning_content\": " + list;
        } else {
            s += "[], \"tool_calls\": [{\"index\": " + std::to_string(call) + ", \"content\": " + list + "}]";
        }
        s += '}';
        return s;
    }

    std::string& lp_call(uint32_t call) {
        if (lp_calls_.size() <= call) lp_calls_.resize(call + 1);
        return lp_calls_[call];
    }

    // ---- events ----------------------------------------------------------------------------------------------

    void emit_text(Cat cat, std::string_view text) {
        if (text.empty()) return;
        {
            std::lock_guard lock(rec_.mu);
            (cat == Cat::reasoning ? rec_.reasoning : rec_.output).add(text, kMonitorChars);
        }
        if (writer_) {
            writer_->text(out_, cat == Cat::reasoning, text);
            return;
        }
        const std::string lp = take_logprobs(cat, 0);
        if (!p_.stream) {
            (cat == Cat::reasoning ? reasoning_ : content_) += text;
            return;
        }
        chunk_begin();
        if (chat_) {
            out_ += cat == Cat::reasoning ? "{\"index\": 0, \"delta\": {\"reasoning_content\": \""
                                          : "{\"index\": 0, \"delta\": {\"content\": \"";
            append_escaped(out_, text);
            out_ += "\"}, \"finish_reason\": null";
            out_ += lp;
            out_ += '}';
        } else {
            out_ += "{\"index\": 0, \"text\": \"";
            append_escaped(out_, text);
            out_ += "\", \"finish_reason\": null";
            out_ += lp;
            out_ += '}';
        }
        chunk_end();
    }

    void flush_stops() {
        if (stops_.active()) emit_text(Cat::content, stops_.flush());
    }

    void on_event(const chat::Event& e) {
        if (stops_.hit()) return;
        switch (e.kind) {
            case chat::EventKind::reasoning:
                flush_stops();
                emit_text(Cat::reasoning, e.text);
                break;
            case chat::EventKind::content: {
                const std::string text = stops_.push(e.text);
                emit_text(Cat::content, text);
                break;
            }
            case chat::EventKind::tool_start: {
                flush_stops();
                if (calls_.size() <= e.call) calls_.resize(e.call + 1);
                Call& c = calls_[e.call];
                c.id = "call_" + random_hex(24);
                c.name = e.text;
                {
                    std::lock_guard lock(rec_.mu);
                    if (rec_.calls.size() < kMonitorCalls)
                        rec_.calls.push_back({c.id, c.name, {}});
                    else
                        rec_.calls_cut = true;
                }
                if (writer_) {
                    writer_->call_start(out_, e.call, c.id, c.name);
                    break;
                }
                const std::string lp = take_logprobs(Cat::call, e.call);
                if (!p_.stream) break;
                chunk_begin();
                JsonOut j(out_);
                out_ += "{\"index\": 0, \"delta\": {\"tool_calls\": [";
                j.obj().kv_int("index", e.call).kv("id", c.id).kv("type", "function").key("function").obj();
                j.kv("name", c.name).kv("arguments", "").end_obj().end_obj();
                out_ += "]}, \"finish_reason\": null" + lp + "}";
                chunk_end();
                break;
            }
            case chat::EventKind::tool_args: {
                if (calls_.size() <= e.call) break;
                calls_[e.call].args += e.text;
                {
                    std::lock_guard lock(rec_.mu);
                    if (e.call < rec_.calls.size()) rec_.calls[e.call].arguments.add(e.text, kMonitorChars);
                }
                if (writer_) {
                    writer_->call_args(out_, e.call, e.text);
                    break;
                }
                const std::string lp = take_logprobs(Cat::call, e.call);
                if (!p_.stream) break;
                chunk_begin();
                out_ += "{\"index\": 0, \"delta\": {\"tool_calls\": [{\"index\": " + std::to_string(e.call) +
                        ", \"function\": {\"arguments\": \"";
                append_escaped(out_, e.text);
                out_ += "\"}}]}, \"finish_reason\": null" + lp + "}";
                chunk_end();
                break;
            }
            case chat::EventKind::tool_end:
                if (calls_.size() <= e.call) break;
                calls_[e.call].ended = true;
                calls_[e.call].complete = e.complete;
                calls_[e.call].args = e.text;   // the spaced json.dumps form, for the answer without streaming
                if (writer_) writer_->call_end(out_, e.call, e.complete, e.raw);
                if (one_call_ && e.complete) calls_done_ = true;
                break;
            case chat::EventKind::end:
                flush_stops();
                break;
        }
    }

    void raw_token(int32_t id) {
        if (id == kImEnd || id == kEndOfText) {
            raw_end_token_ = true;
            ended_ = true;
            return;
        }
        piece_.clear();
        utf_.push(id, piece_);
        const std::string text = stops_.push(piece_);
        emit_text(Cat::content, text);
    }

    // ---- the end ---------------------------------------------------------------------------------------------

    std::string usage_json(const Finish& f, int64_t completion) const {
        std::string s;
        JsonOut j(s);
        const auto pt = static_cast<int64_t>(prompt_tokens_);
        j.obj().kv_int("prompt_tokens", pt).kv_int("completion_tokens", completion).kv_int("total_tokens", pt + completion);
        if (chat_) j.key("prompt_tokens_details").obj().kv_int("cached_tokens", f.cached_tokens).end_obj();
        if (!base_.prediction.empty()) {   // OpenAI's counts for predicted outputs: drafts copied from it and kept
            const auto n = static_cast<int64_t>(base_.prediction.size());
            const int64_t kept = std::clamp<int64_t>(f.prediction_accepted, 0, n);
            j.key("completion_tokens_details").obj().kv_int("accepted_prediction_tokens", kept);
            j.kv_int("rejected_prediction_tokens", n - kept).end_obj();
        }
        j.end_obj();
        return s;
    }

    std::string timings_json(const Finish& f) const {
        std::string s;
        JsonOut j(s);
        const int64_t prompt_n = std::max<int64_t>(0, static_cast<int64_t>(prompt_tokens_) - f.cached_tokens);
        auto per_token = [](double ms, int64_t n) { return n > 0 ? round_to(ms / static_cast<double>(n), 3) : 0.0; };
        auto per_second = [](double ms, int64_t n) { return ms > 0 ? round_to(static_cast<double>(n) * 1000.0 / ms, 1) : 0.0; };
        j.obj().kv_int("cache_n", f.cached_tokens).kv_int("prompt_n", prompt_n);
        j.kv_num("prompt_ms", round_to(f.prompt_ms, 1)).kv_num("prompt_per_token_ms", per_token(f.prompt_ms, prompt_n));
        j.kv_num("prompt_per_second", per_second(f.prompt_ms, prompt_n));
        j.kv_int("predicted_n", generated_).kv_num("predicted_ms", round_to(f.predicted_ms, 1));
        // one token: no rate (0) and no time per token, as /metrics' decode_tok_s (null there)
        const int64_t rated = f.decoded_n > 1 ? f.decoded_n : 0;
        j.kv_num("predicted_per_token_ms", per_token(f.predicted_ms, rated));
        j.kv_num("predicted_per_second", per_second(f.predicted_ms, rated));
        j.kv_int("draft_n", f.draft_n).kv_int("draft_n_accepted", f.draft_accepted).end_obj();
        return s;
    }

    void send_error_body(int status, std::string_view message) {
        if (api_ == Api::responses)
            send_json(res_, status, responses_error_body(message, "server_error", {}, "server_error"));
        else
            send_json(res_, status, error_body("server_error", message));
    }

    void finish(const Finish& f) {   // out_ may hold the chunks of the last batch: they go out with the end
        count_end();   // before the end goes out: a client holding its answer never finds it running
        std::vector<chat::Event> events;
        std::string reason;
        if (f.reason == FinishReason::error) {
            reason = "error";
        } else if (chat_) {
            if (!parser_.ended()) {
                const chat::EndReason er = f.reason == FinishReason::length ? chat::EndReason::length
                                           : f.reason == FinishReason::cancelled ? chat::EndReason::cancelled
                                                                                  : chat::EndReason::stop;
                parser_.finish(er, events);
                for (const chat::Event& e : events) on_event(e);
            }
            reason = stops_.hit() ? "stop" : calls_done_ ? "tool_calls" : std::string(parser_.finish_reason());
        } else {
            piece_.clear();
            utf_.finish(piece_);
            emit_text(Cat::content, stops_.push(piece_));
            flush_stops();
            reason = f.reason == FinishReason::length && !stops_.hit() ? "length" : "stop";
        }
        // Entries that never met text of their own (</tool_call>, a held "\n") go with the last kind of text.
        std::string tail_lp;
        if (p_.logprobs && (api_ == Api::chat || api_ == Api::completions)) {
            if (!pending_.empty()) {
                tail_lp = take_logprobs(last_cat_, last_call_);
            }
            if (p_.stream && tail_lp.empty()) tail_lp = ", \"logprobs\": {\"content\": []}";
        }
        const int64_t completion = generated_ - (!chat_ && raw_end_token_ ? 1 : 0);
        const std::string usage = usage_json(f, completion);
        const std::string timings = f.clocks ? timings_json(f) : std::string();
        int http_status = 200;
        std::string error;
        std::string body;
        EndInfo end;
        end.reason = reason;
        end.stop_sequence = stops_.hit();
        end.stop_text = stops_.which();
        end.prompt_tokens = static_cast<int64_t>(prompt_tokens_);
        end.cached_tokens = f.cached_tokens;
        end.completion_tokens = completion;
        end.reasoning_tokens = reasoning_tokens_;
        end.timings = timings;

        if (f.reason == FinishReason::error) {
            error = f.error ? f.error : "the engine failed";
            if (p_.stream) {
                if (writer_) {
                    writer_->failed(out_, error);
                } else {
                    body = error_body("server_error", error);
                    out_ += "data: " + body + "\n\ndata: [DONE]\n\n";
                }
                flush_out();
            } else if (!gone_) {
                http_status = 500;
                send_error_body(500, error);
            }
        } else if (writer_) {
            if (p_.stream) {
                writer_->finish(out_, end);
                flush_out();
            } else {
                out_.clear();
                body = writer_->body(end);
                if (!gone_) send_json(res_, 200, body, writer_->id());
            }
        } else if (p_.stream) {
            chunk_begin();
            if (chat_)
                out_ += "{\"index\": 0, \"delta\": {}, \"finish_reason\": \"" + reason + "\"" + tail_lp + "}], ";
            else
                out_ += "{\"index\": 0, \"text\": \"\", \"finish_reason\": \"" + reason + "\", \"stop_reason\": null}], ";
            out_ += "\"usage\": ";
            out_ += chat_ && p_.include_usage ? "null" : usage;
            if (chat_ && !timings.empty()) out_ += ", \"timings\": " + timings;
            out_ += "}\n\n";
            if (chat_ && p_.include_usage) {
                chunk_begin();
                out_ += "], \"usage\": " + usage + "}\n\n";
            }
            out_ += "data: [DONE]\n\n";
            flush_out();
        } else {
            JsonOut j(body);
            j.obj().kv("id", id_).kv("object", chat_ ? "chat.completion" : "text_completion").kv_int("created", created_);
            j.kv("model", model_).key("choices").arr().obj().kv_int("index", 0);
            if (chat_) {
                j.key("message").obj().kv("role", "assistant");
                if (content_.empty())
                    j.kv_null("content");
                else
                    j.kv("content", content_);
                if (!reasoning_.empty()) j.kv("reasoning_content", reasoning_);
                bool any = false;
                for (const Call& c : calls_) any = any || (c.ended && c.complete);
                if (any) {
                    j.key("tool_calls").arr();
                    for (const Call& c : calls_) {
                        if (!c.ended || !c.complete) continue;   // a call the cap cut off is left out
                        j.obj().kv("id", c.id).kv("type", "function").key("function").obj().kv("name", c.name);
                        j.kv("arguments", c.args).end_obj().end_obj();
                    }
                    j.end_arr();
                }
                j.end_obj().kv("finish_reason", reason);
                if (p_.logprobs) {
                    j.key("logprobs").obj().key("content").raw(lp_content_.empty() ? "[]" : lp_content_);
                    if (!lp_reasoning_.empty()) j.key("reasoning_content").raw(lp_reasoning_);
                    if (!lp_calls_.empty()) {
                        j.key("tool_calls").arr();
                        for (size_t c = 0; c < lp_calls_.size(); ++c) {
                            j.obj().kv_int("index", static_cast<int64_t>(c));
                            j.key("content").raw(lp_calls_[c].empty() ? "[]" : lp_calls_[c]).end_obj();
                        }
                        j.end_arr();
                    }
                    j.end_obj();
                }
            } else {
                j.kv("text", content_).kv("finish_reason", reason).kv_null("stop_reason");
                if (p_.logprobs) j.key("logprobs").obj().key("content").raw(lp_content_.empty() ? "[]" : lp_content_).end_obj();
            }
            j.end_obj().end_arr().key("usage").raw(usage);
            if (chat_ && !timings.empty()) j.key("timings").raw(timings);
            j.end_obj();
            if (!gone_) send_json(res_, 200, body, id_);
        }
        if (s_.cfg.answer_sent) s_.cfg.answer_sent();

        // The monitor record, the /metrics line and the totals.
        const double now = unix_now();
        {
            std::lock_guard lock(rec_.mu);
            rec_.finished_at = now;
            rec_.state = f.reason == FinishReason::error ? "error" : "completed";
            rec_.http_status = http_status;
            rec_.error = error;
            rec_.usage = usage;
            rec_.timings = timings.empty() ? "null" : timings;
            rec_.output_tokens = static_cast<int32_t>(generated_);
            if (f.slot >= 0) rec_.slot = f.slot;
            if (!p_.stream) rec_.response.add(body, kMonitorChars);
        }
        FinishedRequest fr;
        fr.id = rec_.id;
        fr.path = rec_.path;
        fr.finish = f.reason == FinishReason::cancelled && !stops_.hit() && !calls_done_ && gone_ ? "cancelled" : reason;
        fr.slot = f.slot;
        fr.time = rec_.started_at;
        fr.duration_s = now - rec_.started_at;
        fr.prompt_tokens = static_cast<int32_t>(prompt_tokens_);
        fr.reused = f.cached_tokens;
        fr.output_tokens = static_cast<int32_t>(generated_);
        fr.prompt_ms = f.prompt_ms;
        fr.decode_ms = f.predicted_ms;
        // The tokens written over predicted_ms. The engine starts that clock when it has read all of the prompt but
        // its last token (src/engine/batch.cpp read_piece), before the round that writes the first token, so all n
        // tokens fall inside it: n / ms (the Mistral fork's engine starts at the first token and takes n - 1). A
        // one-token answer gets none (null): its one round is a latency, not a writing speed (the fork's issue #8
        // showed 500,000 tok/s and more there).
        fr.decode_tok_s = f.decoded_n > 1 && f.predicted_ms > 0 ? f.decoded_n * 1000.0 / f.predicted_ms : -1.0;
        fr.ttft_s = first_token_s_;
        fr.drafts_offered = f.draft_n;
        fr.drafts_accepted = f.draft_accepted;
        fr.draft_len = f.draft_n > 0 ? static_cast<double>(f.draft_accepted) / std::max(1.0, f.draft_n / 7.0) : 0.0;
        s_.metrics.add(fr);
        metrics_added_ = true;
    }

    ApiServer::Impl& s_;
    net::Response& res_;
    MonitorRecord& rec_;
    const Params& p_;
    Api api_;
    bool chat_;
    std::string id_, model_, head_, out_, piece_;
    std::string_view asked_, path_;
    PassBase base_;
    size_t prompt_tokens_;
    int64_t cap_;
    ThinkPlan think_;
    bool one_call_;   // the reply ends after its first complete call: tool_choice named, or parallel_tool_calls false
    bool engine_ctl_;
    std::unique_ptr<Writer> writer_;
    int64_t created_ = 0;
    StopMatcher stops_;
    chat::Parser parser_;
    text::Utf8Stream utf_;
    bool gone_ = false, ended_ = false, raw_end_token_ = false, progress_sent_ = false;
    Progress last_progress_, read_;
    int64_t generated_ = 0, reasoning_tokens_ = 0;
    SlotId slot_of_ = 0;   // the pass whose slot the monitor record shows
    double first_token_s_ = -1, first_token_ms_ = -1, last_write_ = 0, started_ = 0;
    int64_t first_batch_n_ = -1;                // generated_ after the first batch of ids (the live rate's start)
    bool taken_ = false, end_counted_ = false;  // /v1/status: count_taken(), count_end()
    bool metrics_added_ = false;                // finish() wrote the /metrics line (else the destructor)
    std::string content_, reasoning_;
    std::vector<Call> calls_;
    std::vector<Pending> pending_;
    Cat last_cat_ = Cat::content;
    uint32_t last_call_ = 0;
    std::string lp_content_, lp_reasoning_;
    std::vector<std::string> lp_calls_;
    // passes and the thinking's end (without the engine's ThinkControl)
    int passes_ = 1;
    Finish total_;
    std::vector<int32_t> kept_, inject_;
    const std::vector<int32_t> stop_think_ = {kThinkEnd};
    bool think_live_ = false, cut_ = false, calls_done_ = false;
    bool call_guard_ = false, call_open_ = false;   // the call guard (start_parser)
    std::vector<int32_t> call_rest_;                // "\n<function" as ids
    std::vector<int32_t> opening_;                  // the forced opening at the end of the prompt (start_parser)
    bool engine_one_call_ = false;                  // RequestSpec::one_call for the passes (start_parser)
    bool pass_one_call_ = false;                    // the running pass has RequestSpec::one_call
    std::unique_ptr<Job> job_;                      // the pass's Sink; the engine writes into it until done
    SlotId sid_ = 0;
    bool job_live_ = false, listed_ = false;        // the engine may still write into job_; sid_ is in s_.active
    int64_t thought_ = 0, run_n_ = 0;
    int32_t run_id_ = -1;
};

std::string_view api_path(Api api) {
    switch (api) {
        case Api::completions: return "/v1/completions";
        case Api::messages: return "/v1/messages";
        case Api::responses: return "/v1/responses";
        default: return "/v1/chat/completions";
    }
}

}  // namespace

json::Value ApiServer::Impl::arrange_tools(const json::Value& root, std::vector<json::Member>& members,
                                           std::vector<json::Value>& items) {
    const json::Value& tools = root["tools"];
    if (tools.size() < 2) return root;
    std::vector<std::string_view> names;
    names.reserve(tools.size());
    for (const json::Value& t : tools.items()) {
        const json::Value& fn = t["type"].as_string() == "function" && t["function"].is_object() ? t["function"] : t;
        if (!fn["name"].is_string() || fn["name"].as_string().empty()) return root;   // the encoder refuses it
        names.push_back(fn["name"].as_string());
    }
    const std::vector<size_t> order = tool_order.arrange(names);
    bool same = true;
    for (size_t i = 0; i < order.size(); ++i) same = same && order[i] == i;
    if (same) return root;
    items.clear();
    for (size_t i : order) items.push_back(tools[i]);
    members.assign(root.members().begin(), root.members().end());
    for (json::Member& m : members)
        if (m.key == "tools") m.value = json::Value::array(items);
    return json::Value::object(members);
}

void ApiServer::Impl::generate(net::Request& req, net::Response& res, Api api) {
    const double arrived = unix_now();
    const bool chat = api != Api::completions;
    const std::string_view path = api_path(api);
    std::shared_ptr<MonitorRecord> rec = monitor.open(path, arrived);
    const RecordGuard record_guard(*rec);   // after Generation's destructor: an exception's end is closed in both
    PrepareCount preparing_count(preparing);
    if (cfg.preparing) cfg.preparing();
    thread_local json::Document doc, translated;
    thread_local chat::Prompt prompt;
    thread_local std::string translated_text;

    auto refuse = [&](int status, std::string_view type, std::string_view message, std::string_view code = {},
                      std::string_view param = {}) {
        const std::string body = api == Api::responses ? responses_error_body(message, type, param, code)
                                                       : error_body(type, message, code, param, !code.empty() || !param.empty());
        preparing_count.done();   // before the answer: a client holding it never finds it still counted
        send_json(res, status, body);
        std::lock_guard lock(rec->mu);
        rec->finished_at = unix_now();
        rec->state = "error";
        rec->http_status = status;
        rec->error = message;
        rec->response.add(body, kMonitorChars);
        if (rec->model.empty()) rec->model = cfg.model_id;
    };

    std::string_view body(req.body.data(), req.body.size());
    const bool empty = body.find_first_not_of(" \t\r\n") == std::string_view::npos;
    static const json::Value kEmptyObject = json::Value::object({});
    if (!empty && !doc.parse(body)) {
        {
            std::lock_guard lock(rec->mu);
            std::string text;
            text::utf8_sanitize(body.substr(0, std::min<size_t>(body.size(), kMonitorChars * 4)), text);
            rec->input.add(text, kMonitorChars);
        }
        const json::Position at = json::locate(body, doc.error().offset);
        refuse(400, "invalid_request_error",
               std::string(json::message(doc.error().code)) + ": line " + std::to_string(at.line) + " column " +
                   std::to_string(at.column) + " (char " + std::to_string(doc.error().offset) + ")");
        return;
    }
    const json::Value& sent = empty ? kEmptyObject : doc.root();
    {
        std::string input;
        ElideStore elided;   // pictures as a short note: the monitor keeps the conversation, not base64
        json::dump(elide_media(sent, elided), input, {.ensure_ascii = false, .indent = std::string_view("  ")});
        std::lock_guard lock(rec->mu);
        rec->input.add(input, kMonitorChars);
        rec->stream = truthy_json(sent["stream"]);
        if (const json::Value* rf = sent.find("response_format")) {
            rec->response_format.clear();
            json::dump(*rf, rec->response_format, {.ensure_ascii = false});
        }
    }
    if (!sent.is_object()) {
        refuse(400, "invalid_request_error", "send a JSON object");
        return;
    }

    // The model: any non-blank name is served; the answer names the served model, the monitor the asked one.
    std::string_view asked = cfg.model_id;
    if (const json::Value* m = sent.find("model"); m && !m->is_null()) {
        const std::string_view name = m->as_string();
        if (!m->is_string() || name.find_first_not_of(" \t\r\n") == std::string_view::npos) {
            if (api == Api::messages) {
                const std::string b = R"({"type": "error", "error": {"type": "not_found_error", "message": "model: )" +
                                      std::string(m->is_string() ? "blank" : "not a string") + "\"}}";
                preparing_count.done();
                send_json(res, 404, b);
                std::lock_guard lock(rec->mu);
                rec->finished_at = unix_now();
                rec->state = "error";
                rec->http_status = 404;
                rec->error = "model";
                return;
            }
            refuse(404, "invalid_request_error", "model: send the name of a served model (" + cfg.model_id + ")",
                   "model_not_found", "model");
            return;
        }
        asked = name;
    }
    {
        std::lock_guard lock(rec->mu);
        rec->model = asked;
    }

    // Messages and Responses become chat requests.
    const json::Value* root = &sent;
    ResponsesInfo rinfo;
    if (api == Api::messages || api == Api::responses) {
        DialectError de;
        translated_text.clear();
        const bool ok = api == Api::messages ? anthropic_to_chat(sent, translated_text, de)
                                             : responses_to_chat(sent, translated_text, rinfo, de);
        if (!ok) {
            refuse(400, "invalid_request_error", de.message, de.code, de.param);
            return;
        }
        json::ParseOptions po;
        po.max_nodes = 1u << 24;
        if (!translated.parse(translated_text, po)) {
            refuse(500, "server_error", "the request could not be rewritten for the chat path");
            return;
        }
        root = &translated.root();
    }

    Params p;
    Fail f;
    if (!read_params(*root, p, f, api, format_param(api, sent))) {
        refuse(f.status, f.type, f.message, f.code, f.param);
        return;
    }

    std::vector<int32_t> ids;
    std::span<const chat::Segment> segments;
    std::vector<int32_t> opening;
    bool thinking = false, forced = false;
    std::vector<json::Member> members;
    std::vector<json::Value> items;
    JsonStore pictures;   // the request with tool results' pictures attached; the prompt's views point into it
    MediaBatch media;
    std::vector<GrammarTool> gtools;
    // a raw completion takes a format too: its grammar starts right after the prompt
    GrammarPlan gplan = plan_grammar(p.format, {}, chat::ToolChoice::automatic, {}, p.parallel, false);
    if (chat) {
        if (api == Api::chat || api == Api::messages) {
            const json::Value& msgs = (*root)["messages"];
            if (!msgs.is_array() || msgs.size() == 0) {
                refuse(400, "invalid_request_error", "messages: send a non-empty list of messages");
                return;
            }
        } else if ((*root)["messages"].size() == 0) {
            refuse(400, "invalid_request_error", "input: send at least one input item", {}, "input");
            return;
        }
        const json::Value arranged = vision.attach_tool_images(arrange_tools(*root, members, items), pictures);
        std::string err;
        if (!encoder.encode(arranged, prompt, &err)) {
            refuse(400, "invalid_request_error", err, {}, api == Api::responses && err.starts_with("tool_choice") ? "tool_choice" : "");
            return;
        }
        if (!prompt.media.empty()) {   // fetch, plan and widen the pads (design 5 steps 2-4)
            VisionError ve;
            if (!vision.prepare(prompt, tok, media, ve)) {
                refuse(ve.status, ve.status >= 500 ? "server_error" : "invalid_request_error", ve.message, ve.code);
                return;
            }
        }
        ids = prompt.ids;
        segments = prompt.segments;
        thinking = prompt.thinking();
        // Structured output: which grammar, if any (structured.h); built and compiled once the request fits.
        if (!grammar_tools(api, *root, rinfo, prompt.tools, gtools, f)) {
            refuse(f.status, f.type, f.message, f.code, f.param);
            return;
        }
        gplan = plan_grammar(p.format, gtools, prompt.tool_choice, prompt.forced_tool, p.parallel, thinking);
        // tool_choice required or named: the server writes the call's opening (required: up to "<function", the model
        // writes "=name>"; named: through "=name>\n"). With thinking off it ends the prompt;
        // with thinking on it follows the model's </think> (ThinkControl::after, or a second pass). Not when a grammar
        // holds the calls (a strict tool among them): its grammar begins with <tool_call> itself.
        forced = (prompt.tool_choice == chat::ToolChoice::required || prompt.tool_choice == chat::ToolChoice::named) &&
                 gplan.shape != GrammarShape::calls;
        if (forced) {
            tok.encode_with_special(chat::Encoder::forced_opening(prompt.forced_tool), opening);
            if (!thinking) ids.insert(ids.end(), opening.begin(), opening.end());
        }
        std::lock_guard lock(rec->mu);
        rec->tools = monitor_tools(prompt.tools);
    } else {
        const json::Value& pr = (*root)["prompt"];
        std::string_view text;
        // Token ids (OpenAI's list of integers, or a list of one such list): taken as they are, as vLLM does, so a client
        // can read an exact number of tokens (RigMark's prefill lane builds its prompts from /tokenize this way).
        const json::Value* id_list = pr.is_array() && pr.size() > 0 && pr[0].is_int64()                       ? &pr
                                     : pr.is_array() && pr.size() == 1 && pr[0].is_array() && pr[0].size() > 0 ? &pr[0]
                                                                                                               : nullptr;
        if (id_list) {
            for (const json::Value& v : id_list->items()) {
                if (!v.is_int64() || v.as_int64() < 0 || v.as_int64() >= tok.vocab_size()) {
                    refuse(400, "invalid_request_error", "prompt: token ids from 0 to " + std::to_string(tok.vocab_size() - 1));
                    return;
                }
                ids.push_back(static_cast<int32_t>(v.as_int64()));
            }
        } else if (pr.is_string()) {
            text = pr.as_string();
        } else if (pr.is_array() && pr.size() == 1 && pr[0].is_string()) {
            text = pr[0].as_string();
        } else {
            refuse(400, "invalid_request_error",
                   "prompt: a string, a list of strings or a list of token ids (one completion; a list of one is taken)");
            return;
        }
        if (!id_list && text.empty()) {
            refuse(400, "invalid_request_error", "prompt: send a text that is not empty");
            return;
        }
        if (!id_list) tok.encode_with_special(text, ids);
        // A pad stands for one row of the tower (spec 16 4.1); a raw prompt brings no picture for it.
        if (std::find_if(ids.begin(), ids.end(), [](int32_t id) { return id == kImagePad || id == kVideoPad; }) != ids.end()) {
            refuse(400, "invalid_request_error",
                   "prompt: <|image_pad|> and <|video_pad|> stand for the rows of a picture, and a raw prompt has none: "
                   "send images as image_url parts to /v1/chat/completions");
            return;
        }
    }

    // The context fit: prompt + cap + 8 must fit, and a request is never truncated (S14 2.10).
    const auto P = static_cast<int64_t>(ids.size());
    int64_t cap = p.max_tokens;
    if (P + 8 >= n_ctx) {
        refuse(400, "invalid_request_error",
               "request exceeds the context window: prompt (" + std::to_string(P) +
                   " tokens) leaves no room to answer in the context (" + std::to_string(n_ctx) +
                   "); requests are never truncated. Send a shorter conversation.",
               "context_length_exceeded");
        return;
    }
    if (cap < 0) {
        cap = n_ctx - P - 8;
    } else if (cap > n_ctx || P + cap + 8 > n_ctx) {
        refuse(400, "invalid_request_error",
               "request exceeds the context window: prompt (" + std::to_string(P) + " tokens) + max tokens (" +
                   std::to_string(cap) + ") exceeds the context (" + std::to_string(n_ctx) +
                   "); requests are never truncated. Send a smaller max_tokens (at most " +
                   std::to_string(n_ctx - P - 8) + " here), or a shorter conversation.",
               "context_length_exceeded");
        return;
    }

    // Structured output (structured.h, src/grammar/README.md): the plan's grammar text from the cache by its inputs or
    // from src/grammar's writers, its Program from the cache by text or compiled here, on this connection's thread
    // (never the engine's). Before the tower.
    RequestSpec::GrammarSpec grammar_spec;
    if (gplan.shape != GrammarShape::none) {
        std::string gerr;
        const double t0 = mono_ms();
        const std::string key = grammar_key(gplan, p.format, gtools);
        std::shared_ptr<const std::string> text = grammars.find_text(key);
        if (!text) {
            std::string gbnf, gparam;
            if (!grammar_text(gplan, p.format, gtools, gbnf, gerr, gparam)) {
                refuse(400, "invalid_request_error", gparam + ": " + gerr, {}, gparam);
                return;
            }
            text = grammars.insert_text(key, std::move(gbnf));
        }
        const std::string& gbnf = *text;
        const double written = mono_ms() - t0;
        const chat::TokenIndex& vocab = token_index();
        ProgramCache::Got got;
        grammar_spec.program = grammars.get(gbnf, vocab, gerr, &got);
        const bool calls = gplan.shape == GrammarShape::calls || gplan.shape == GrammarShape::one_call;
        const std::string what = calls ? std::string("tools") : p.format.param;
        if (!grammar_spec.program) {
            refuse(400, "invalid_request_error", what + ": its grammar did not compile: " + gerr, {}, what);
            return;
        }
        grammar_spec.start = gplan.start;
        grammar_spec.trigger = gplan.trigger;
        if (!got.hit) {
            const ProgramCache::Stats cs = grammars.stats();
            std::fprintf(stderr,
                         "nibbler: grammar (%.*s, %s): %zu bytes of GBNF written or found in %.2f ms, compiled in %.1f ms (%d rules, "
                         "%d states, %.1f KiB); %zu grammars cached, %.1f MiB\n",
                         static_cast<int>(shape_name(gplan.shape).size()), shape_name(gplan.shape).data(), what.c_str(),
                         gbnf.size(), written, got.ms, got.stats.rules, got.stats.states,
                         static_cast<double>(got.stats.bytes) / 1024.0, cs.programs,
                         static_cast<double>(cs.bytes) / (1024.0 * 1024.0));
        }
    }

    // The tower's rows (design 5 steps 6-7): the embedding cache, the tower for what it misses. After the context
    // check, so a request that cannot fit never runs the tower.
    std::vector<MediaRows> media_rows;
    if (!media.spans.empty()) {
        const chat::MediaSpan& last = media.spans.back();
        if (static_cast<int64_t>(last.cell) + int64_t{last.gh} * last.gw + 4 > P) {   // engine_api.h RequestSpec::media
            refuse(400, "invalid_request_error",
                   "the prompt ends right after an image: an image or video needs at least 4 tokens of text after it");
            return;
        }
        VisionError ve;
        if (!vision.rows(media, media_rows, ve, p.cache_prompt)) {
            refuse(ve.status, ve.status >= 500 ? "server_error" : "invalid_request_error", ve.message, ve.code);
            return;
        }
    }

    // The ends of the thinking (S14 2.8): the answer room keeps a part of the cap for the answer; at the limit the
    // wrap-up closes the thinking. A budget field <= 0 opts out; a positive one below the limit replaces it.
    ThinkPlan think;
    if (chat && thinking) {
        think.thinking = true;
        think.close = {kThinkEnd};
        think.loop_tokens = std::max(0, cfg.thinking_loop_tokens);
        std::vector<int32_t> wrap;
        tok.encode_with_special(kWrapUp, wrap);
        const auto wrap_n = static_cast<int64_t>(wrap.size());
        int64_t reserve = 0;
        if (cfg.answer_room < 0)
            reserve = cap < kAnswerRoomMinCap ? 0 : std::min(std::max(kAnswerReserveMin, cap / 4), cap / 2);
        else if (cfg.answer_room > 0)
            reserve = std::min<int64_t>(cfg.answer_room, cap - 1);
        const bool fits = cap - reserve - wrap_n >= 1;
        think.wrap = fits ? wrap : think.close;
        int64_t budget = p.budget;
        if (reserve > 0 && !(p.budget_explicit && p.budget <= 0)) {
            const int64_t room = cap - reserve - (fits ? wrap_n : 0);
            if (budget <= 0 || budget > room) budget = room;
        }
        think.budget = std::max<int64_t>(0, budget);
        if (forced) think.after = opening;
    }

    if (!p.seeded) p.sampling.seed = random_u64();
    {
        std::lock_guard lock(rec->mu);
        rec->seed = p.sampling.seed;
        rec->has_seed = true;
    }

    PassBase base;
    base.ids = std::move(ids);
    base.segments.assign(segments.begin(), segments.end());
    base.sampling = p.sampling;
    base.top_logprobs = (api == Api::chat || api == Api::completions) && p.logprobs ? p.top_logprobs : -1;
    base.media = std::move(media_rows);
    base.cache_salt = std::move(p.cache_salt);
    base.cache_prompt = p.cache_prompt;
    // lever 22 (README "Watched requests"): a stream without tools is a chat someone reads as it comes; an agent
    // (tools offered, whatever tool_choice says) or a client that waits for the whole answer is not
    const json::Value& offered = (*root)["tools"];
    base.watched = p.tier >= 0 ? p.tier == 1 : p.stream && !(offered.is_array() && offered.size() > 0);
    base.grammar = std::move(grammar_spec);
    if (!p.prediction.empty()) tok.encode(p.prediction, base.prediction);   // plain text: special-token names stay text
    // tool_choice required among several tools: the opening stops at "<function" and the model writes the name, held
    // to the offered ones (README "Call names"). A named choice (or a single tool) has its name in the opening.
    if (forced && prompt.forced_tool.empty()) {
        std::vector<std::string_view> names;
        names.reserve(prompt.tools.size());
        for (const chat::ToolSpec& t : prompt.tools) names.push_back(t.name);
        auto cn = std::make_shared<chat::CallNames>();
        if (cn->build(token_index(), names)) base.call_names = std::move(cn), base.opening = opening;
    }
    {   // lever 10: the prompt's line-numbered file views without their numbers, for the lookup drafts
        std::string shown;
        tok.decode(base.ids, shown);
        for (const std::string& run : fp4::text::strip_line_numbers(shown)) {
            if (!base.unnumbered.empty()) base.unnumbered.push_back(-1);
            tok.encode(run, base.unnumbered);
        }
        // levers 85 and 86 (src/engine/README.md "Diff and JSON views"): the prompt's lines as a diff writes them
        // when the prompt may lead to a diff, and its text JSON-escaped when the answer is JSON
        auto add = [&](const std::vector<std::string>& views) {
            for (const std::string& v : views) {
                if (!base.views.empty()) base.views.push_back(-1);
                tok.encode(v, base.views);
            }
        };
        if (diff_view_on() && fp4::text::shows_diffs(shown)) add(fp4::text::diff_views(shown));
        if (json_view_on() && p.format.json()) add(fp4::text::json_views(shown));
    }
    const int64_t prompt_n = static_cast<int64_t>(base.ids.size());
    std::unique_ptr<Writer> writer;
    if (api == Api::messages) writer = make_anthropic_writer(cfg.model_id, prompt_n);
    else if (api == Api::responses) writer = make_responses_writer(sent, rinfo, cfg.model_id, prompt_n);

    // How many calls (README "Tool calls"): a named choice gets one (Basalt's rule), and so does parallel_tool_calls
    // false; tool_choice required means at least one, the model may write more (as vLLM's grammar for it allows).
    const bool one_call = chat && (prompt.tool_choice == chat::ToolChoice::named || !p.parallel);
    Generation gen(*this, res, *rec, p, api, (chat ? "chatcmpl-" : "cmpl-") + random_hex(24), cfg.model_id, asked,
                   path, std::move(base), cap, std::move(think), one_call, std::move(writer));
    if (chat)
        gen.start_parser(thinking, prompt.tools, thinking ? std::span<const int32_t>() : std::span<const int32_t>(opening),
                         prompt.tool_choice == chat::ToolChoice::required || prompt.tool_choice == chat::ToolChoice::named);
    Result<SlotId> sid = gen.submit_first();
    if (!sid) {
        refuse(503, "server_error", "the engine did not take the request: " + sid.error().message);
        return;
    }
    gen.count_taken();        // before it leaves preparing: never out of both counts
    preparing_count.done();
    gen.run();
}

const chat::TokenIndex& ApiServer::Impl::token_index() {
    std::call_once(names_once, [this] { names_index = std::make_unique<chat::TokenIndex>(tok); });
    return *names_index;
}

void ApiServer::Impl::count_tokens(net::Request& req, net::Response& res) {
    json::Document doc, translated;
    const std::string_view body(req.body.data(), req.body.size());
    static const json::Value kEmpty = json::Value::object({});
    const bool empty = body.find_first_not_of(" \t\r\n") == std::string_view::npos;
    if (!empty && !doc.parse(body)) return send_error(res, 400, "invalid_request_error", json::message(doc.error().code));
    const json::Value& sent = empty ? kEmpty : doc.root();
    if (!sent.is_object()) return send_error(res, 400, "invalid_request_error", "send a JSON object");
    std::string text;
    DialectError de;
    if (!anthropic_to_chat(sent, text, de)) return send_error(res, 400, "invalid_request_error", de.message);
    json::ParseOptions po;
    po.max_nodes = 1u << 24;
    if (!translated.parse(text, po)) return send_error(res, 500, "server_error", "the request could not be rewritten");
    std::vector<json::Member> members;
    std::vector<json::Value> items;
    JsonStore pictures;   // the count is of the prompt the generating route renders, tool results' pictures too
    const json::Value arranged = vision.attach_tool_images(arrange_tools(translated.root(), members, items), pictures);
    chat::Prompt prompt;
    std::string err;
    if (!encoder.encode(arranged, prompt, &err)) return send_error(res, 400, "invalid_request_error", err);
    if (!prompt.media.empty() && vision.images()) {   // the pads as the model reads them (no tower run)
        MediaBatch media;
        VisionError ve;
        if (!vision.prepare(prompt, tok, media, ve))
            return send_error(res, ve.status, ve.status >= 500 ? "server_error" : "invalid_request_error", ve.message);
    }
    std::string s;
    JsonOut(s).obj().kv_int("input_tokens", static_cast<int64_t>(prompt.ids.size())).end_obj();
    send_json(res, 200, s);
}

}  // namespace fp4::server
