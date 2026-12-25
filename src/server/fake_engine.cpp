// fake_engine.cpp - the FakeEngine of fake_engine.h. One launch thread, as the real engine will have: it admits
// queued requests into free rows, reads prompts at prompt_tok_s, delivers tokens_per_round ids per round, latches
// cancel flags at the start of a round and publishes a snapshot after each round. Replies are planned in submit()
// on the caller's thread, so the launch thread only copies ids.
#include "src/server/fake_engine.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <poll.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include "src/sys/linux.h"
#endif

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <deque>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>

#include "src/json/json.h"
#include "src/server/routes.h"
#include "src/server/util.h"

namespace fp4::server {

namespace {

constexpr int32_t kImEnd = 11;        // Cascade-3: <|im_end|>
constexpr int32_t kEndOfText = 2;     // </s>
constexpr int32_t kThink = 12;
constexpr int32_t kThinkEnd = 13;
constexpr int32_t kToolCallEnd = 15;

struct Job {
    SlotId id = 0;
    Sink* sink = nullptr;
    std::vector<int32_t> prompt;
    int32_t max_tokens = 0;
    std::vector<int32_t> stop_ids;
    int32_t top_logprobs = -1;
    std::string salt;   // RequestSpec::cache_salt: the cache matches only conversations with the same one
    bool cache = true;  // RequestSpec::cache_prompt: false matches nothing and is not kept, as the real engine
    std::vector<int32_t> prediction;   // RequestSpec::prediction: its "kept drafts" are the reply's prefix it matches
    // RequestSpec::call_names: the state of the name being written (kNameOff: none), its text so far, armed while the
    // opening waits in `inject` (ThinkControl::after)
    std::shared_ptr<const chat::CallNames> names;
    int32_t name_state = -3;
    std::string name_text;
    bool name_armed = false;
    int64_t overridden = 0;
    size_t seen_at = 0;   // its entry in Impl::seen (by submit count), for names_overridden
    bool one_call = false;   // RequestSpec::one_call, where it applies: the first </tool_call> outside the thinking ends it

    // RequestSpec::grammar (structured output): the State the rows are held to while `gactive`; armed at once (now),
    // after the thinking's </think> and the engine's own `after` (after_think), or by each trigger (on_trigger)
    std::shared_ptr<const grammar::Program> gprogram;
    std::unique_ptr<grammar::State> gstate;
    RequestSpec::GrammarSpec::Start gstart = RequestSpec::GrammarSpec::Start::now;
    int32_t gtrigger = -1;
    bool gactive = false, gwait = false, garm_after_inject = false, gdone = false;
    int64_t grefused = 0;          // planned ids the grammar did not allow
    std::vector<uint32_t> gbits;
    std::vector<int32_t> glist;

    // RequestSpec::think, copied when the engine honours it.
    bool in_think = false;
    int32_t budget = 0, loop_tokens = 0;
    std::vector<int32_t> wrap, close, after;
    int64_t thought = 0, run_n = 0;
    int32_t run_id = -1;
    std::deque<int32_t> inject;   // ids the engine writes on its own, delivered before the next planned one

    // The reply: head, then cycle_tokens ids taken round-robin from cycle, then the end token if end_after.
    std::vector<int32_t> head;
    std::vector<TokenInfo> head_info;
    std::vector<int32_t> cycle;
    int64_t cycle_tokens = 0;
    bool end_after = true;
    int64_t fail_after = -1;

    int32_t slot = -1;
    int32_t cached = 0;
    CacheDivergence divergence;   // lever 47, as the real engine's ConvCache::find
    double processed = 0;
    bool decoding = false;
    int64_t emitted = 0;   // ids delivered: planned ones and those the engine wrote on its own
    int64_t pos = 0;       // position in the planned reply
    int64_t rounds = 0;
    int64_t routed = 0;    // route records made (the model view): the k of the next one
    int32_t anchor = -1;   // the newest token not yet "run through the model": the prompt's last, then each round's last
    std::vector<int32_t> written;
    double t_submit = 0, t_prefill = 0, t_decode = 0, prompt_ms = -1, ttft_ms = -1;
    std::atomic<bool> cancel{false};
    double cancel_at = 0;
    std::vector<std::shared_ptr<const void>> media_owners;   // RequestSpec::media: held until done, as the engine does

    // The id at reply position k, or -1 when the planned reply is over.
    int32_t at(int64_t k) const {
        const auto h = static_cast<int64_t>(head.size());
        if (k < h) return head[static_cast<size_t>(k)];
        k -= h;
        if (k < cycle_tokens && !cycle.empty()) return cycle[static_cast<size_t>(k % static_cast<int64_t>(cycle.size()))];
        if (k == cycle_tokens && end_after) return kImEnd;
        return -1;
    }
};

// Made-up routes for the model view that look like a model's: per layer 5 hot experts that drift slowly with the
// token count k (a step every 48 tokens, one rank at a time) and 3 that change with every token; 8 distinct ids < 256.
void synthetic_route(SlotId request, int64_t k, uint8_t (&out)[kRouteLayers][kRouteTopK]) {
    for (int l = 0; l < kRouteLayers; ++l) {
        uint64_t used[4] = {};
        for (int r = 0; r < kRouteTopK; ++r) {
            uint64_t h = (request * 0x9E3779B97F4A7C15ull) ^ (static_cast<uint64_t>(l) << 40) ^ (static_cast<uint64_t>(r) << 32);
            if (r >= 5) h ^= static_cast<uint64_t>(k) * 0xD6E8FEB86659FD93ull;
            else h ^= static_cast<uint64_t>((k + 9 * r) / 48) * 0xA0761D6478BD642Full;
            h ^= h >> 29, h *= 0xBF58476D1CE4E5B9ull, h ^= h >> 32;
            unsigned e = static_cast<unsigned>(h % kRouteExperts);
            while (used[e >> 6] >> (e & 63) & 1) e = (e + 1) % kRouteExperts;
            used[e >> 6] |= 1ull << (e & 63);
            out[l][r] = static_cast<uint8_t>(e);
        }
    }
}

// A made-up but deterministic distribution: the written token first.
TokenInfo made_up_info(int32_t id, int32_t n_top) {
    TokenInfo info;
    const uint32_t h = static_cast<uint32_t>(id) * 2654435761u;
    info.logprob = -static_cast<float>(h % 1000u) / 4000.0f;
    info.n_top = std::clamp(n_top, 0, kMaxTopLogprobs);
    for (int j = 0; j < info.n_top; ++j) {
        info.top_ids[static_cast<size_t>(j)] = j == 0 ? id : static_cast<int32_t>(1000u + (static_cast<uint32_t>(id) + 7919u * static_cast<uint32_t>(j)) % 130072u);
        info.top_logprobs[static_cast<size_t>(j)] = info.logprob - static_cast<float>(j);
    }
    return info;
}

constexpr int32_t kNameOff = -3;

// key + NAME (fake:callname=, fake:thinkcall=): the name, or empty
std::string_view name_after(std::string_view text, std::string_view key) {
    const size_t at = text.rfind(key);
    if (at == std::string_view::npos) return {};
    const size_t b = at + key.size();
    size_t e = b;
    while (e < text.size() && (std::isalnum(static_cast<unsigned char>(text[e])) || text[e] == '_' || text[e] == '-' ||
                               text[e] == '.' || text[e] == '+'))
        ++e;
    return text.substr(b, e - b);
}

// fake:callname=NAME, a "+" in it written as a space (a name that is no function name: "look+first")
std::string callname(std::string_view text) {
    std::string n(name_after(text, "fake:callname="));
    std::replace(n.begin(), n.end(), '+', ' ');
    return n;
}

// The answer the turn being written already holds (a later pass's prompt): the text after the turn's </think>, or
// after its header line without one, newlines at its start left out.
std::string_view answer_so_far(std::string_view turn) {
    size_t at = turn.rfind("</think>");
    at = at != std::string_view::npos ? at + 8 : turn.find('\n');
    if (at == std::string_view::npos) return {};
    while (at < turn.size() && turn[at] == '\n') ++at;
    return turn.substr(at);
}

// fake:say=TEXT: the answer's text, to the end of its message (empty: none)
std::string_view said(std::string_view text) {
    const size_t at = text.rfind("fake:say=");
    if (at == std::string_view::npos) return {};
    const size_t b = at + 9;
    const size_t e = std::min(text.find("<|im_end|>", b), text.size());
    return text.substr(b, e - b);
}

int64_t directive(std::string_view text, std::string_view name, int64_t fallback) {
    const size_t at = text.rfind(name);
    if (at == std::string_view::npos) return fallback;
    int64_t v = 0;
    size_t i = at + name.size();
    bool any = false;
    while (i < text.size() && text[i] >= '0' && text[i] <= '9' && v < 100'000'000) {
        v = v * 10 + (text[i++] - '0');
        any = true;
    }
    return any ? v : fallback;
}

}  // namespace

struct FakeEngine::Impl {
    const text::Tokenizer& tok;
    FakeOptions opt;
    std::atomic<double> decode_tok_s, prompt_tok_s;

    std::mutex mu;                                   // incoming, by_id, scripts, counters
    std::deque<std::unique_ptr<Job>> incoming;
    std::unordered_map<SlotId, Job*> by_id;
    struct Script {
        std::vector<int32_t> prompt, reply;
        std::vector<TokenInfo> info;
    };
    std::vector<Script> scripts;
    Counters counters;
    RouteLog routes;   // the model view: every round's records, watched or not (deterministic for the tests)
    SlotId next_id = 1;
    struct Seen {
        size_t at = 0;   // the submit's number
        FakeEngine::Seen s;
    };
    std::deque<Seen> seen;   // the latest submits' media
    size_t submits = 0;

    // Launch thread only.
    std::deque<std::unique_ptr<Job>> queue;
    std::vector<std::unique_ptr<Job>> rows;
    // prompt + reply of finished requests with their cache_salt and prompt length, newest first
    struct Conversation {
        std::string salt;
        std::vector<int32_t> tokens;
        int32_t prompt = 0;
    };
    std::deque<Conversation> conversations;
    CacheStatus cache_counts;   // the real engine's ConvCache counters, as far as this cache has them (launch thread)

    mutable std::shared_mutex snap_mu;
    StatusSnapshot snap;

#ifdef _WIN32
    HANDLE wake = nullptr;
    HANDLE timer = nullptr;
#else
    // The wake as an eventfd: a submit or a cancel adds to its counter, the launch thread waits on it with ppoll
    // (whose time limit has the kernel's timer resolution, as the Windows side's high-resolution timer has) and
    // reads the counter back to zero when it wakes, which is what an auto-reset event does.
    int wake = -1;
    void wake_up() const {
        const uint64_t one = 1;
        (void)!write(wake, &one, sizeof one);   // cannot block: the counter would have to reach 2^64 - 1
    }
    // Waits until a wake-up or until `ms` pass; a wake-up that came before the call ends it at once.
    void wait_wake(double ms) const {
        pollfd p{wake, POLLIN, 0};
        const auto ns = static_cast<int64_t>(ms * 1e6);
        const timespec limit{static_cast<time_t>(ns / 1'000'000'000), static_cast<long>(ns % 1'000'000'000)};
        if (ppoll(&p, 1, &limit, nullptr) > 0) {
            uint64_t n;
            (void)!read(wake, &n, sizeof n);
        }
    }
#endif
    std::atomic<bool> stop{false};
    std::thread thread;

    std::vector<int32_t> cycle_ids;   // the paragraph the default answer repeats

    Impl(const text::Tokenizer& t, const FakeOptions& o)
        : tok(t), opt(o), decode_tok_s(o.decode_tok_s), prompt_tok_s(o.prompt_tok_s) {
        opt.slots = std::clamp(opt.slots, 1, kMaxSlots);
        opt.tokens_per_round = std::max(1, opt.tokens_per_round);
        rows.resize(static_cast<size_t>(opt.slots));
        snap.n_ctx = opt.n_ctx;
        snap.total_slots = opt.slots;
        tok.encode("This is a deterministic reply from the fake engine. It repeats this paragraph until it has "
                   "written as many tokens as it was asked for.\n",
                   cycle_ids);
#ifdef _WIN32
        wake = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
#else
        wake = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
#endif
        thread = std::thread([this] { run(); });
    }

    ~Impl() {
        stop.store(true);
#ifdef _WIN32
        SetEvent(wake);
        if (thread.joinable()) thread.join();
        if (wake) CloseHandle(wake);
        if (timer) CloseHandle(timer);
#else
        wake_up();
        if (thread.joinable()) thread.join();
        if (wake >= 0) close(wake);
#endif
    }

    // The text between `open` and `close` in `block`, from `at` on; empty without them.
    static std::string_view between(std::string_view block, std::string_view open, std::string_view close, size_t at = 0) {
        const size_t b = block.find(open, at);
        if (b == std::string_view::npos) return {};
        const size_t e = block.find(close, b + open.size());
        return e == std::string_view::npos ? std::string_view() : block.substr(b + open.size(), e - b - open.size());
    }

    // The offered tools as the prompt's tool block has them, one <function> element each (src/chat/encoder.cpp).
    static std::vector<std::string_view> offered(std::string_view text) {
        std::vector<std::string_view> tools;
        const size_t at = text.find("\n<tools>\n<function>\n");
        if (at == std::string_view::npos) return tools;
        const size_t end = text.find("\n</function>\n</tools>", at);
        if (end == std::string_view::npos) return tools;
        std::string_view block = text.substr(at + 8, end + 13 - at - 8);   // from "\n<function>" to the last "\n</function>"
        for (;;) {
            const size_t e = block.find("\n</function>");
            if (e == std::string_view::npos) return tools;
            tools.push_back(block.substr(0, e));
            block.remove_prefix(e + 12);
        }
    }

    // The text of a call to the tool `want` (empty: the offered tools' `index`-th, counted round) of the prompt's tool
    // block, with its first required (else first) parameter set to a value of its type; empty without such a tool.
    static std::string call_body(std::string_view text, std::string_view want, int64_t index = 0) {
        const std::vector<std::string_view> tools = offered(text);
        if (tools.empty()) return {};
        std::string_view tool = tools[static_cast<size_t>(index) % tools.size()];
        if (!want.empty()) {
            tool = {};
            for (const std::string_view t : tools)
                if (between(t, "<function>\n<name>", "</name>") == want) tool = t;
            if (tool.empty()) return {};
        }
        std::string body = "<tool_call>\n<function=" + std::string(between(tool, "<function>\n<name>", "</name>")) + ">\n";
        std::string key;
        json::Document required;
        if (required.parse(between(tool, "\n<required>", "</required>")) && required.root().size() > 0)
            key = required.root()[0].as_string();
        if (key.empty()) key = between(tool, "\n<parameter>\n<name>", "</name>");
        if (!key.empty()) {
            const std::string head = "\n<parameter>\n<name>" + key + "</name>\n<type>";
            const std::string_view type = between(tool, head, "</type>");
            const char* value = type == "integer" ? "1"
                                : type == "number"  ? "1.5"
                                : type == "boolean" ? "true"
                                : type == "array"   ? "[]"
                                : type == "object"  ? "{}"
                                                    : "fake";
            body += "<parameter=" + key + ">\n" + value + "\n</parameter>\n";
        }
        return body + "</function>\n</tool_call>";
    }

    // The rest of a forced call after `opening` (ending in "<function" or "<function=NAME>\n"): to the opening's tool,
    // or to fake:callname's when the opening leaves the name to the model. Empty: no such tool.
    static std::string forced_rest(std::string_view text, std::string_view opening) {
        opening.remove_prefix(std::min(opening.find_first_not_of('\n'), opening.size()));
        std::string_view want;
        if (const size_t f = opening.find("<function="); f != std::string_view::npos) {
            const size_t e = opening.find('>', f);
            if (e != std::string_view::npos) want = opening.substr(f + 10, e - f - 10);
        } else if (const std::string wish = callname(text); !wish.empty() && opening.ends_with("<function")) {
            return "=" + wish + ">\n</function>\n</tool_call>";
        }
        const std::string body = call_body(text, want);
        return body.starts_with(opening) ? body.substr(opening.size()) + more_calls(text) : std::string();
    }

    // fake:calls=N: the calls after the first, "\n" + a call each, to the offered tools in turn (the 2nd, the 3rd, ...).
    static std::string more_calls(std::string_view text) {
        const int64_t calls = directive(text, "fake:calls=", 1);
        std::string s;
        for (int64_t k = 1; k < calls; ++k) {
            const std::string body = call_body(text, {}, k);
            if (body.empty()) break;
            s += "\n" + body;
        }
        return s;
    }

    // A planned id the name constraint refuses: the model's wish is overridden by the first offered name that goes on
    // from the text written since the opening; the plan becomes the rest of a call to it.
    void replan_name(Job& j) {
        ++j.overridden;
        std::string text;
        tok.decode(j.prompt, text);
        for (const std::string& n : j.names->names()) {
            const std::string spelled = "=" + n + ">";
            if (!spelled.starts_with(j.name_text)) continue;
            std::string body = call_body(text, n);
            const std::string open = "<tool_call>\n<function" + j.name_text;
            if (!body.starts_with(open)) body = "<tool_call>\n<function=" + n + ">\n</function>\n</tool_call>";
            j.head.clear();
            j.head_info.clear();
            tok.encode_with_special(std::string_view(body).substr(open.size()), j.head);
            j.cycle.clear();
            j.cycle_tokens = 0;
            j.end_after = true;
            j.pos = 0;
            return;
        }
    }

    void plan(Job& j) {
        {
            std::lock_guard lock(mu);
            for (const Script& s : scripts) {
                if (s.prompt == j.prompt) {
                    j.head = s.reply;
                    j.head_info = s.info;
                    j.end_after = false;
                    return;
                }
            }
        }
        std::string text;
        tok.decode(j.prompt, text);
        const bool thinking = !j.prompt.empty() && j.prompt.back() == kThink;
        const int64_t answer = directive(text, "fake:tokens=", opt.reply_tokens);
        const int64_t think = directive(text, "fake:think=", 0);
        j.fail_after = directive(text, "fake:fail=", -1);
        const bool nocall = text.find("fake:nocall") != std::string::npos;

        // Role of the last message: the turn before the generation header.
        std::string_view role;
        const size_t gen = text.rfind("<|im_start|>");
        if (gen != std::string::npos && gen > 0) {
            const size_t last = text.rfind("<|im_start|>", gen - 1);
            if (last != std::string::npos) {
                const size_t b = last + 12, e = text.find('\n', b);
                if (e != std::string::npos) role = std::string_view(text).substr(b, e - b);
            }
        }
        // A call opened in the turn being written (a forced opening): the model writes the rest of it.
        const std::string_view turn = gen == std::string::npos ? std::string_view() : std::string_view(text).substr(gen);
        const size_t open = turn.rfind("<tool_call>");
        if (open != std::string::npos && turn.find("</tool_call>", open) == std::string::npos) {
            const std::string rest = forced_rest(text, turn.substr(open));
            if (!rest.empty()) {
                tok.encode_with_special(rest, j.head);
                return;
            }
        }

        if (thinking) {
            if (think > 0) {
                for (int64_t k = 0; k < think; ++k) j.head.push_back(cycle_ids[static_cast<size_t>(k) % cycle_ids.size()]);
            } else {
                tok.encode("The fake engine thinks about a prompt of " + std::to_string(j.prompt.size()) + " tokens.",
                           j.head);
            }
            if (text.find("fake:loop") != std::string::npos) {   // one token over and over, never closing
                j.cycle = {cycle_ids[1]};
                j.cycle_tokens = 1'000'000;
                return;
            }
            if (text.find("fake:thinkend") != std::string::npos) {   // the turn ends inside the thinking
                j.head.push_back(kImEnd);
                return;
            }
            if (const std::string_view tc = name_after(text, "fake:thinkcall="); !tc.empty()) {
                std::string body = call_body(text, tc);
                if (body.empty()) body = "<tool_call>\n<function=" + std::string(tc) + ">\n</function>\n</tool_call>";
                tok.encode_with_special("\n" + body + "\n", j.head);
            }
            j.head.push_back(kThinkEnd);
        }

        // A call to the first tool when the conversation ends with a user turn (fake:callname: to that name), and
        // fake:calls' further calls; "\n" before it, as this model writes it.
        // A later pass whose prompt already holds the start of that answer (the server went on after the engine's
        // one-call stop) gets the rest of it.
        if (role == "user" && !nocall) {
            const std::string wish = callname(text);
            const std::string body = wish.empty() ? call_body(text, {})
                                                  : "<tool_call>\n<function=" + wish + ">\n</function>\n</tool_call>";
            if (!body.empty()) {
                std::string rest = body + more_calls(text);
                if (const std::string_view so_far = answer_so_far(turn); !so_far.empty() && rest.starts_with(so_far))
                    rest.erase(0, so_far.size());
                else
                    rest.insert(0, 1, '\n');
                tok.encode_with_special(rest, j.head);
                return;
            }
        }

        if (const std::string_view say = said(text); !say.empty()) {   // fake:say: this answer, then the end token
            tok.encode(say, j.head);
            return;
        }
        std::vector<int32_t> prefix;
        tok.encode("Fake reply to a prompt of " + std::to_string(j.prompt.size()) + " tokens. ", prefix);
        const int64_t n = std::max<int64_t>(0, answer);
        const auto np = std::min<int64_t>(n, static_cast<int64_t>(prefix.size()));
        j.head.insert(j.head.end(), prefix.begin(), prefix.begin() + np);
        j.cycle = cycle_ids;
        j.cycle_tokens = n - np;
    }

    // The longest common prefix with a cached conversation of the same salt; with `div`, the divergence from the one
    // with the longest (the newest of equals: the deque's first), as the real cache reports it (resume: the match)
    int32_t cached_prefix(const std::vector<int32_t>& prompt, const std::string& salt, CacheDivergence* div = nullptr) {
        size_t best = 0;
        const Conversation* parent = nullptr;
        for (size_t c = 0; c < conversations.size(); ++c) {
            if (conversations[c].salt != salt) continue;   // different salts never share cells
            const auto& conv = conversations[c].tokens;
            const size_t n = std::min(conv.size(), prompt.size());
            size_t i = 0;
            while (i < n && conv[i] == prompt[i]) ++i;
            if (i > best) best = i, parent = &conversations[c];
        }
        if (!prompt.empty() && best >= prompt.size()) best = prompt.size() - 1;   // at least one token is read
        if (div && parent) {
            size_t lcp = 0;
            while (lcp < parent->tokens.size() && lcp < prompt.size() && parent->tokens[lcp] == prompt[lcp]) ++lcp;
            CacheDivergence d = cache_divergence(parent->tokens, parent->prompt, prompt, static_cast<int32_t>(lcp));
            if (d.ideal >= 0) {
                d.resume = static_cast<int32_t>(best);
                d.lost = std::max(0, d.end - d.resume);
                ++cache_counts.divergences, cache_counts.divergence_tokens_lost += d.lost;
                cache_counts.divergence_last_at = d.at, cache_counts.divergence_last_ideal = d.ideal;
                *div = d;
            }
        }
        return static_cast<int32_t>(best);
    }

    void finish(std::unique_ptr<Job>& slot_job, FinishReason why, const char* error = nullptr) {
        Job& j = *slot_job;
        const double now = mono_ms();
        Finish f;
        f.reason = why;
        f.slot = j.slot;
        f.prompt_tokens = static_cast<int32_t>(j.prompt.size());
        f.cached_tokens = j.cached;
        f.divergence = j.divergence;
        f.predicted_n = static_cast<int32_t>(j.emitted);
        f.decoded_n = static_cast<int32_t>(j.emitted);
        f.prompt_ms = j.prompt_ms >= 0 ? j.prompt_ms : (j.t_prefill > 0 ? now - j.t_prefill : 0.0);
        f.predicted_ms = j.decoding ? now - j.t_decode : 0.0;
        f.draft_n = static_cast<int32_t>(j.rounds * 7);
        f.draft_accepted = static_cast<int32_t>(std::max<int64_t>(0, j.emitted - j.rounds));
        {
            size_t m = 0;
            while (m < j.prediction.size() && m < j.written.size() && j.prediction[m] == j.written[m]) ++m;
            f.prediction_accepted = static_cast<int32_t>(m);
        }
        f.error = error;
        // the conversation stays cached, as the real engine keeps it (not with cache_prompt false)
        if (j.decoding && why != FinishReason::error && j.cache) {
            std::vector<int32_t> conv = j.prompt;
            for (int32_t id : j.written)
                if (id != kImEnd && id != kEndOfText) conv.push_back(id);
            conversations.push_front(Conversation{j.salt, std::move(conv), static_cast<int32_t>(j.prompt.size())});
            while (conversations.size() > static_cast<size_t>(std::max(1, opt.cache_conversations))) {
                conversations.pop_back();
                ++cache_counts.evictions;
            }
        }
        {
            std::lock_guard lock(mu);
            by_id.erase(j.id);
            ++counters.finished;
            if (why == FinishReason::cancelled) {
                ++counters.cancelled;
                if (j.cancel_at > 0) counters.last_cancel_ms = now - j.cancel_at;
            }
        }
        {
            std::lock_guard lock(mu);
            for (Seen& s : seen)   // the names the constraint overrode and the grammar's work, for the tests
                if (s.at == j.seen_at) {
                    s.s.names_overridden = j.overridden;
                    s.s.grammar_refused = j.grefused;
                    s.s.grammar_done = j.gdone;
                    s.s.written = j.emitted;
                }
        }
        Sink* sink = j.sink;
        slot_job.reset();
        sink->done(f);
    }

    // After the engine ended the thinking itself: the plan goes on behind its own </think>, or, without one, with a
    // short answer. `from` is the first planned position still to come; pos is left one before the next id.
    void skip_thinking(Job& j, int64_t from) {
        for (int64_t k = from; k < static_cast<int64_t>(j.head.size()); ++k) {
            if (j.head[static_cast<size_t>(k)] == kThinkEnd) {
                j.pos = k;   // one before k + 1
                return;
            }
        }
        j.head.clear();
        j.head_info.clear();
        tok.encode("The engine closed the thinking; this is the answer.", j.head);
        j.head.push_back(kImEnd);
        j.cycle.clear();
        j.cycle_tokens = 0;
        j.end_after = false;
        j.pos = -1;
    }

    // A forced call written after the thinking (ThinkControl::after): the plan becomes the rest of that call, as for a
    // prompt that ends with the opening. pos is left one before the first id.
    void plan_after(Job& j) {
        if (j.after.empty()) return;
        std::string text, opening;
        tok.decode(j.prompt, text);
        tok.decode(j.after, opening);
        const std::string rest = forced_rest(text, opening);
        j.head.clear();
        j.head_info.clear();
        j.cycle.clear();
        j.cycle_tokens = 0;
        j.end_after = true;
        j.pos = -1;
        if (!rest.empty()) tok.encode_with_special(rest, j.head);
    }

    // ThinkControl for a planned id inside the thinking. True: the id is not written (an end token).
    bool think_step(Job& j, int32_t id) {
        auto put = [&](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
            j.inject.insert(j.inject.end(), a.begin(), a.end());
            j.inject.insert(j.inject.end(), b.begin(), b.end());
            j.in_think = false;
            if (j.names && !b.empty()) j.name_armed = true;   // b is `after`, the forced opening: the name follows it
        };
        if (id == kImEnd || id == kEndOfText) {
            put(j.close, j.after);
            skip_thinking(j, j.pos + 1);
            plan_after(j);
            ++j.pos;
            return true;
        }
        if (id == kThinkEnd) {
            put({}, j.after);
            plan_after(j);
            return false;
        }
        ++j.thought;
        j.run_n = id == j.run_id ? j.run_n + 1 : 1;
        j.run_id = id;
        if (j.budget > 0 && j.thought >= j.budget) {
            put(j.wrap, j.after);
            skip_thinking(j, j.pos + 1);
            plan_after(j);
        } else if (j.loop_tokens > 0 && j.run_n >= j.loop_tokens) {
            put(j.close, j.after);
            skip_thinking(j, j.pos + 1);
            plan_after(j);
        }
        return false;
    }

    // RequestSpec::grammar: the id the grammar lets through where the plan has `planned` (-1: the plan is over): the
    // planned one when it is allowed, else the end token when that is, else the first allowed id (the device would
    // have chosen among the allowed ones). -1: the grammar allows nothing.
    int32_t held(Job& j, int32_t planned) {
        if (planned >= 0 && j.gstate->accept(planned)) return planned;
        ++j.grefused;
        j.gbits.assign(grammar::kMaskWords, 0u);
        const int n = j.gstate->fill(j.gbits, j.glist, 64);
        int32_t id = -1;
        if (n > 0 && !j.glist.empty()) {
            const auto end = j.glist.begin() + std::min<ptrdiff_t>(n, static_cast<ptrdiff_t>(j.glist.size()));
            id = std::binary_search(j.glist.begin(), end, kImEnd) ? kImEnd : j.glist[0];
        } else if (n < 0) {
            if (j.gbits[kImEnd >> 5] >> (kImEnd & 31) & 1u) id = kImEnd;
            for (int w = 0; w < grammar::kMaskWords && id < 0; ++w)
                if (j.gbits[static_cast<size_t>(w)] != 0) id = w * 32 + std::countr_zero(j.gbits[static_cast<size_t>(w)]);
        }
        return id >= 0 && j.gstate->accept(id) ? id : -1;
    }

    // After an id is written: the grammar's end, the trigger that starts it, the thinking's end that arms it (at once,
    // or once the engine's own `after` has been written).
    static void grammar_note(Job& j, int32_t id) {
        if (!j.gprogram) return;
        if (j.gactive) {
            if (j.gstate->done()) j.gactive = false, j.gdone = true;
            return;
        }
        if (j.gstart == RequestSpec::GrammarSpec::Start::on_trigger && id == j.gtrigger) {
            j.gstate = j.gprogram->start();
            j.gactive = true;
        } else if (j.gwait && id == kThinkEnd) {
            j.gwait = false;
            if (j.inject.empty()) j.gactive = true;
            else j.garm_after_inject = true;
        }
    }

    void step_decode(std::unique_ptr<Job>& slot_job) {
        Job& j = *slot_job;
        int32_t ids[64];
        TokenInfo infos[64];
        int n = 0;
        FinishReason end = FinishReason::stop;
        bool over = false, gfail = false;
        const int per_round = std::min(opt.tokens_per_round, 64);
        while (n < per_round) {
            if (j.fail_after >= 0 && j.emitted >= j.fail_after) break;
            if (j.emitted >= j.max_tokens) {
                over = true;
                end = FinishReason::length;
                break;
            }
            if (!j.inject.empty()) {   // written by the engine itself (ThinkControl): no logprobs of their own
                ids[n] = j.inject.front();
                j.inject.pop_front();
                if (j.top_logprobs >= 0) infos[n] = TokenInfo{};
                j.written.push_back(ids[n]);
                if (!j.gactive) grammar_note(j, ids[n]);
                ++n;
                ++j.emitted;
                if (j.inject.empty() && j.name_armed) j.name_armed = false, j.name_state = 0, j.name_text.clear();
                if (j.inject.empty() && j.garm_after_inject) j.garm_after_inject = false, j.gactive = true;
                continue;
            }
            int32_t id = j.at(j.pos);
            if (j.name_state >= 0 && id >= 0 && j.names->next(j.name_state, id) == chat::CallNames::kDead) {
                replan_name(j);   // the constraint refuses the planned id: the device would have chosen another
                id = j.at(j.pos);
                if (id < 0 || j.names->next(j.name_state, id) == chat::CallNames::kDead) id = j.names->allowed(j.name_state)[0];
            }
            if (j.name_state >= 0 && id >= 0) {
                const int32_t nx = j.names->next(j.name_state, id);
                j.name_text += tok.token_bytes(id);
                j.name_state = nx >= 0 ? nx : kNameOff;
            }
            if (id < 0 && !j.gactive) {   // a scripted reply without an end token: it was cut by the cap when it was captured
                over = true;
                end = FinishReason::length;
                break;
            }
            const auto k = static_cast<size_t>(j.pos);
            if (id >= 0 && j.in_think && think_step(j, id)) continue;   // the engine took over: the planned id is not written
            bool planned = true;
            if (j.gactive) {   // the grammar holds this row
                const int32_t g = held(j, id);
                if (g < 0) {
                    gfail = true;
                    break;
                }
                planned = g == id;
                id = g;
            }
            ids[n] = id;
            if (j.top_logprobs >= 0) {
                if (planned && k < j.head_info.size()) {
                    infos[n] = j.head_info[k];
                    infos[n].n_top = std::min(infos[n].n_top, j.top_logprobs);
                } else {
                    infos[n] = made_up_info(id, j.top_logprobs);
                }
            }
            ++n;
            ++j.emitted;
            ++j.pos;
            j.written.push_back(id);
            grammar_note(j, id);
            if (id == kImEnd || id == kEndOfText || (j.one_call && !j.in_think && id == kToolCallEnd) ||
                std::find(j.stop_ids.begin(), j.stop_ids.end(), id) != j.stop_ids.end()) {
                over = true;
                end = FinishReason::stop;
                break;
            }
        }
        ++j.rounds;
        if (n > 0) {   // the model view, as the engine shows it: the anchor and every id of the round but the last
            uint8_t ex[kRouteLayers][kRouteTopK];
            for (int i = 0; i < n; ++i) {
                const int32_t t = i == 0 ? j.anchor : ids[i - 1];
                synthetic_route(j.id, j.routed++, ex);
                routes.push(j.id, j.slot, t, &ex[0][0]);
            }
            j.anchor = ids[n - 1];
        }
        if (n > 0) {
            if (j.ttft_ms < 0) j.ttft_ms = mono_ms() - j.t_submit;
            j.sink->tokens({ids, static_cast<size_t>(n)},
                           j.top_logprobs >= 0 ? std::span<const TokenInfo>(infos, static_cast<size_t>(n))
                                               : std::span<const TokenInfo>());
        }
        if (j.fail_after >= 0 && j.emitted >= j.fail_after && !over) {
            finish(slot_job, FinishReason::error, "the fake engine failed on purpose (fake:fail)");
            return;
        }
        if (gfail && !over) {
            finish(slot_job, FinishReason::error, "the grammar allowed no token (FakeEngine)");
            return;
        }
        if (over) finish(slot_job, end);
    }

    void publish() {
        StatusSnapshot s;
        s.round = counters_rounds;
        s.n_ctx = opt.n_ctx;
        s.total_slots = opt.slots;
        s.queued = static_cast<int32_t>(queue.size());
        s.cache = cache_counts;
        s.cache.conversations = s.cache.idle = static_cast<int32_t>(conversations.size());
        const double now = mono_ms();
        for (size_t r = 0; r < rows.size(); ++r) {
            SlotStatus& st = s.slots[r];
            const Job* j = rows[r].get();
            if (!j) continue;
            st.request = j->id;
            st.state = j->decoding ? SlotState::decoding : SlotState::prefill;
            st.prompt_tokens = static_cast<int32_t>(j->prompt.size());
            st.prefill_done = j->decoding ? st.prompt_tokens : static_cast<int32_t>(j->processed);
            st.reused = j->cached;
            st.generated = static_cast<int32_t>(j->emitted);
            st.max_tokens = j->max_tokens;
            st.ctx_used = st.prefill_done + st.generated;
            const double dt = j->decoding ? now - j->t_decode : 0.0;
            st.tok_s = dt > 0 ? static_cast<float>(static_cast<double>(j->emitted) * 1000.0 / dt) : 0.0f;
            st.draft_len = j->rounds > 0 ? static_cast<float>(static_cast<double>(j->emitted) / static_cast<double>(j->rounds)) : 0.0f;
            st.drafts_offered = j->rounds * 7;
            st.drafts_accepted = std::max<int64_t>(0, j->emitted - j->rounds);
            st.ttft_s = j->ttft_ms >= 0 ? j->ttft_ms / 1000.0 : -1.0;
            st.prompt_ms = j->prompt_ms;
            st.read_ms = j->prompt_ms >= 0 ? j->prompt_ms : j->t_prefill > 0 ? now - j->t_prefill : 0.0;
        }
        std::unique_lock lock(snap_mu);
        snap = s;
    }
    uint64_t counters_rounds = 0;

    void sleep_ms(double ms) {
        if (ms <= 0.05) return;
#ifdef _WIN32
        if (ms < 0.3) {
            SwitchToThread();
            return;
        }
        LARGE_INTEGER due;
        due.QuadPart = -static_cast<LONGLONG>(ms * 10000.0);   // 100 ns units, relative
        if (timer && SetWaitableTimerEx(timer, &due, 0, nullptr, nullptr, nullptr, 0)) {
            HANDLE hs[2] = {timer, wake};
            WaitForMultipleObjects(2, hs, FALSE, INFINITE);   // a submit wakes the loop early: fine for a fake
        } else {
            Sleep(static_cast<DWORD>(ms));
        }
#else
        if (ms < 0.3) {
            sys::yield_thread();
            return;
        }
        wait_wake(ms);   // a submit wakes the loop early here too
#endif
    }

    void run() {
        double prev = mono_ms();
        while (!stop.load()) {
            {
                std::lock_guard lock(mu);
                while (!incoming.empty()) {
                    queue.push_back(std::move(incoming.front()));
                    incoming.pop_front();
                }
            }
            // Cancelled while queued: no slot, nothing written.
            for (auto it = queue.begin(); it != queue.end();) {
                if ((*it)->cancel.load()) {
                    std::unique_ptr<Job> j = std::move(*it);
                    it = queue.erase(it);
                    finish(j, FinishReason::cancelled);
                } else {
                    ++it;
                }
            }
            for (size_t r = 0; r < rows.size() && !queue.empty(); ++r) {
                if (rows[r]) continue;
                rows[r] = std::move(queue.front());
                queue.pop_front();
                Job& j = *rows[r];
                j.slot = static_cast<int32_t>(r);
                j.cached = j.cache ? cached_prefix(j.prompt, j.salt, &j.divergence) : 0;
                j.processed = j.cached;
                ++cache_counts.lookups;
                if (j.cached > 0) ++cache_counts.hits, cache_counts.tokens_reused += j.cached;
                j.t_prefill = mono_ms();
            }

            const double now = mono_ms();
            const double dt = std::min(now - prev, 1000.0);
            prev = now;
            bool any = false;
            for (auto& slot_job : rows) {
                if (!slot_job) continue;
                any = true;
                Job& j = *slot_job;
                if (j.cancel.load()) {   // latched at the start of the round (A12)
                    finish(slot_job, FinishReason::cancelled);
                    continue;
                }
                if (!j.decoding) {
                    const double total = static_cast<double>(j.prompt.size());
                    // No minimum per round: rounds can be far shorter than one prompt token's time.
                    const double before = j.processed;
                    j.processed = std::min(total, j.processed + prompt_tok_s.load() * dt / 1000.0);
                    // Progress per 256-token chunk, as an engine reports per prefill chunk, and at the end.
                    if (static_cast<int64_t>(before) / 256 == static_cast<int64_t>(j.processed) / 256 && j.processed < total)
                        continue;
                    Progress p;
                    p.total = static_cast<int32_t>(j.prompt.size());
                    p.cached = j.cached;
                    p.processed = static_cast<int32_t>(j.processed);
                    p.ms = mono_ms() - j.t_prefill;
                    j.sink->progress(p);
                    if (j.processed >= total) {
                        j.decoding = true;
                        j.anchor = j.prompt.back();
                        j.t_decode = mono_ms();
                        j.prompt_ms = j.t_decode - j.t_prefill;
                    }
                    continue;
                }
                step_decode(slot_job);
            }
            ++counters_rounds;
            {
                std::lock_guard lock(mu);
                counters.rounds = counters_rounds;
            }
            publish();

            bool waiting;
            {
                std::lock_guard lock(mu);
                waiting = !incoming.empty();
            }
            bool active = !queue.empty() || waiting;
            for (auto& r : rows) active = active || r != nullptr;
            if (!any && !active) {
#ifdef _WIN32
                WaitForSingleObject(wake, 100);
#else
                wait_wake(100);
#endif
                prev = mono_ms();
                continue;
            }
            const double period = opt.tokens_per_round * 1000.0 / std::max(1.0, decode_tok_s.load());
            sleep_ms(period - (mono_ms() - now));
        }
        // Shutting down: every request still known ends as cancelled.
        for (auto& r : rows)
            if (r) finish(r, FinishReason::cancelled);
        {
            std::lock_guard lock(mu);
            while (!incoming.empty()) {
                queue.push_back(std::move(incoming.front()));
                incoming.pop_front();
            }
        }
        while (!queue.empty()) {
            std::unique_ptr<Job> j = std::move(queue.front());
            queue.pop_front();
            finish(j, FinishReason::cancelled);
        }
    }
};

FakeEngine::FakeEngine(const text::Tokenizer& tok, const FakeOptions& options)
    : impl_(std::make_unique<Impl>(tok, options)) {}

FakeEngine::~FakeEngine() = default;

void FakeEngine::script(std::vector<int32_t> prompt, std::vector<int32_t> reply, std::vector<TokenInfo> info) {
    std::lock_guard lock(impl_->mu);
    impl_->scripts.push_back({std::move(prompt), std::move(reply), std::move(info)});
}

void FakeEngine::set_speed(double decode_tok_s, double prompt_tok_s) {
    impl_->decode_tok_s.store(std::max(1.0, decode_tok_s));
    impl_->prompt_tok_s.store(std::max(1.0, prompt_tok_s));
}

Result<SlotId> FakeEngine::submit(const RequestSpec& spec, Sink* sink) {
    if (!sink) return std::unexpected(Error{"no sink"});
    if (spec.ids.empty()) return std::unexpected(Error{"empty prompt"});
    if (spec.max_tokens <= 0) return std::unexpected(Error{"max_tokens must be positive"});
    if (static_cast<int64_t>(spec.ids.size()) + spec.max_tokens > impl_->opt.n_ctx)
        return std::unexpected(Error{"the request does not fit into the context"});
    // RequestSpec::media's rules (engine_api.h), checked as the real engine checks them.
    constexpr int32_t kImagePad = -1, kVideoPad = -1;   // Cascade-3 has no vision
    Seen seen;
    seen.prompt_tokens = spec.ids.size();
    for (int32_t id : spec.ids) {
        seen.image_pads += id == kImagePad;
        seen.video_pads += id == kVideoPad;
    }
    int64_t covered = 0, end = 0;
    for (const MediaRows& m : spec.media) {
        const int64_t n = int64_t{m.gh} * m.gw;
        if (m.gh < 1 || m.gw < 1 || m.cell < end || m.cell + n > static_cast<int64_t>(spec.ids.size()) || !m.rows || !m.owner)
            return std::unexpected(Error{"media: a span outside the prompt, overlapping, or without rows"});
        const int32_t pad = spec.ids[static_cast<size_t>(m.cell)];
        for (int64_t c = m.cell; c < m.cell + n; ++c)
            if (spec.ids[static_cast<size_t>(c)] != pad || (pad != kImagePad && pad != kVideoPad))
                return std::unexpected(Error{"media: a span's cells are not all pads of one kind"});
        covered += n;
        end = m.cell + n;
        SeenSpan sp{m.cell, m.gh, m.gw, m.key, m.rows, 0};
        uint64_t h = 1469598103934665603ull;   // FNV-1a over the rows' bytes
        const auto* b = reinterpret_cast<const unsigned char*>(m.rows);
        for (int64_t i = 0; i < n * 2048 * 2; ++i) h = (h ^ b[i]) * 1099511628211ull;
        sp.rows_hash = h;
        seen.media.push_back(sp);
    }
    if (covered != static_cast<int64_t>(seen.image_pads + seen.video_pads))
        return std::unexpected(Error{"media: pads outside the spans"});
    if (!spec.media.empty() && end + 4 > static_cast<int64_t>(spec.ids.size()))
        return std::unexpected(Error{"media: the prompt ends within 4 tokens after a span"});
    if (!spec.media.empty()) seen.owners = spec.media[0].owner.use_count();
    auto j = std::make_unique<Job>();
    j->sink = sink;
    for (const MediaRows& m : spec.media) j->media_owners.push_back(m.owner);
    j->prompt.assign(spec.ids.begin(), spec.ids.end());
    j->max_tokens = spec.max_tokens;
    j->stop_ids.assign(spec.stop_ids.begin(), spec.stop_ids.end());
    j->top_logprobs = std::min(spec.top_logprobs, kMaxTopLogprobs);
    j->salt.assign(spec.cache_salt);
    seen.cache_salt.assign(spec.cache_salt);
    j->cache = spec.cache_prompt;
    seen.cache_prompt = spec.cache_prompt;
    seen.watched = spec.watched;
    j->prediction.assign(spec.prediction.begin(), spec.prediction.end());
    seen.prediction = j->prediction;
    seen.views.assign(spec.views.begin(), spec.views.end());
    if (spec.call_names && !spec.call_names->empty()) {
        j->names = spec.call_names;
        j->name_state = spec.call_names_now ? 0 : kNameOff;
        seen.call_names = spec.call_names->names().size();
        seen.call_names_now = spec.call_names_now;
    }
    if (spec.grammar.program && impl_->opt.ignore_grammar) {
        seen.grammar = true;
        seen.grammar_start = static_cast<int>(spec.grammar.start);
        seen.grammar_trigger = spec.grammar.trigger;
    } else if (spec.grammar.program) {   // structured output: the rows are held as the real engine holds them
        using Start = RequestSpec::GrammarSpec::Start;
        j->gprogram = spec.grammar.program;
        j->gstart = spec.grammar.start;
        j->gtrigger = spec.grammar.trigger;
        const bool thinking = spec.ids.back() == kThink;
        if (j->gstart != Start::on_trigger) j->gstate = j->gprogram->start();
        if (j->gstart == Start::now || (j->gstart == Start::after_think && !thinking)) j->gactive = true;
        else if (j->gstart == Start::after_think) j->gwait = true;
        seen.grammar = true;
        seen.grammar_start = static_cast<int>(j->gstart);
        seen.grammar_trigger = j->gtrigger;
    }
    if (impl_->opt.think_control) {
        const ThinkControl& t = spec.think;
        j->in_think = t.thinking;
        j->budget = t.budget;
        j->loop_tokens = t.loop_tokens;
        j->wrap.assign(t.wrap.begin(), t.wrap.end());
        j->close.assign(t.close.begin(), t.close.end());
        j->after.assign(t.after.begin(), t.after.end());
    }
    seen.one_call = spec.one_call;
    j->one_call = spec.one_call && !impl_->opt.ignore_one_call && (!spec.think.thinking || impl_->opt.think_control);
    j->t_submit = mono_ms();
    impl_->plan(*j);
    SlotId id;
    {
        std::lock_guard lock(impl_->mu);
        id = impl_->next_id++;
        j->id = id;
        impl_->by_id[id] = j.get();
        ++impl_->counters.submitted;
        j->seen_at = ++impl_->submits;
        impl_->incoming.push_back(std::move(j));
        impl_->seen.push_back(Impl::Seen{impl_->submits, std::move(seen)});
        if (impl_->seen.size() > 64) impl_->seen.pop_front();
    }
#ifdef _WIN32
    SetEvent(impl_->wake);
#else
    impl_->wake_up();
#endif
    return id;
}

void FakeEngine::cancel(SlotId id) {
    std::lock_guard lock(impl_->mu);
    const auto it = impl_->by_id.find(id);
    if (it == impl_->by_id.end()) return;
    if (!it->second->cancel.exchange(true)) it->second->cancel_at = mono_ms();
#ifdef _WIN32
    SetEvent(impl_->wake);
#else
    impl_->wake_up();
#endif
}

bool FakeEngine::think_control() const { return impl_->opt.think_control; }

size_t FakeEngine::routes(uint64_t since, std::span<RouteRecord> out, RouteRead* read) const {
    return impl_->routes.read(since, out, read);
}

StatusSnapshot FakeEngine::status() const {
    std::shared_lock lock(impl_->snap_mu);
    return impl_->snap;
}

FakeEngine::Counters FakeEngine::counters() const {
    std::lock_guard lock(impl_->mu);
    return impl_->counters;
}

std::vector<FakeEngine::Seen> FakeEngine::seen() const {
    std::lock_guard lock(impl_->mu);
    std::vector<Seen> v;
    for (const Impl::Seen& s : impl_->seen) v.push_back(s.s);
    return v;
}

}  // namespace fp4::server
