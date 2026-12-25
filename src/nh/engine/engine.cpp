// engine.cpp - fp4::Engine (src/server/engine_api.h) on nh::Model: one launch thread that serves requests one at a
// time in submit order, with a conversation cache made of the live sequence and a pool of state snapshots taken at
// each prompt's end (a Mamba state cannot be rewound; the KV cache is prefix-valid and stays on the GPU, so a
// snapshot is usable while the cache still holds the same ids before its position).
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <format>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "src/nh/draft.h"
#include "src/nh/model.h"
#include "src/nh/nh.h"
#include "src/nh/warm.h"
#include "src/server/engine_api.h"

namespace fp4 {

namespace {

constexpr int32_t kEosA = 2, kEosB = 11;   // </s>, <|im_end|> (generation_config.json)
constexpr int kSnapshots = 6;              // 50 MB of pinned memory each

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

class NhEngine final : public Engine {
public:
    static Result<std::unique_ptr<Engine>> create(const Settings& st) {
        std::unique_ptr<NhEngine> e(new NhEngine);
        nh::ModelOptions opt;
        opt.dir = st.model_dir;
        opt.max_ctx = st.max_context > 0 ? st.max_context : 65536;
        if (opt.max_ctx > 262144) opt.max_ctx = 262144;
        if (const char* s = std::getenv("NIBBLER_ROUTING_STATS")) opt.routing_stats = s;
        else opt.routing_stats = std::filesystem::path(st.model_dir) / "routing_stats.json";
        if (!std::filesystem::exists(opt.routing_stats)) opt.routing_stats.clear();
        if (st.prompt_chunk > 0) opt.prefill_rows = st.prompt_chunk;
        opt.route_trace = std::getenv("NIBBLER_ROUTE_TRACE") != nullptr;
        opt.adapt_spares = std::getenv("NIBBLER_NO_ADAPT") ? 0 : st.adapt_spares;
        opt.lend = std::getenv("NIBBLER_NO_LEND") == nullptr;   // A B runs: no lent tier
        opt.prompt_f8 = std::getenv("NIBBLER_NO_PROMPT_F8") == nullptr;   // A B runs: the f16 form of the prompt products
        opt.prompt_pv16 = std::getenv("NIBBLER_NO_PROMPT_PV16") == nullptr;   // and FP32 P V sums in attention
        opt.kv8 = std::getenv("NIBBLER_NO_KV8") == nullptr;                   // and an FP16 KV cache
        opt.prompt_k8 = std::getenv("NIBBLER_NO_PROMPT_K8") == nullptr;       // and attention on decoded K
        if (const char* v = std::getenv("NIBBLER_STREAM_FRAC")) opt.prefill_stream_frac = static_cast<float>(std::atof(v));
        if (std::getenv("NIBBLER_NO_CPU_PROMPT")) {   // A B runs: every cold expert streamed, as before 2026-12-22
            opt.prefill_cpu_rows = 0;
            opt.prefill_min = 192;
        }
        auto m = nh::Model::load(opt);
        if (!m) return fail_with("loading Cascade-3", m.error());
        e->model_ = std::move(*m);
        e->max_ctx_ = opt.max_ctx;
        e->status_.n_ctx = opt.max_ctx;
        e->status_.total_slots = 1;
        e->status_.dense_w4 = true;
        e->snaps_.resize(kSnapshots);
        e->spec_ = std::getenv("NIBBLER_NO_SPEC") == nullptr;
        e->hold_ms_ = st.warm_hold_s > 0 && e->warm_.init() ? st.warm_hold_s * 1000 : 0;
        e->hold_until_ = now_ms() + e->hold_ms_;   // the first request after loading also finds the GPU awake
        e->th_ = std::thread([p = e.get()] {
            // The step loop waits on the GPU and launches the next graph at once: a time slice lost to other programs
            // here costs a whole step (the cores' pool runs at this priority too).
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
            p->loop();
        });
        return std::unique_ptr<Engine>(std::move(e));
    }

    ~NhEngine() override {
        {
            std::lock_guard lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }

    Result<SlotId> submit(const RequestSpec& spec, Sink* sink) override {
        if (spec.ids.empty()) return fail("empty prompt");
        if (!spec.media.empty()) return fail("this model reads no images");
        if (static_cast<int64_t>(spec.ids.size()) + 2 > max_ctx_) return fail("the prompt does not fit the context");
        auto r = std::make_shared<Req>();
        r->id = next_id_.fetch_add(1);
        r->ids.assign(spec.ids.begin(), spec.ids.end());
        r->sampling = spec.sampling;
        r->max_tokens = spec.max_tokens;
        r->stop.assign(spec.stop_ids.begin(), spec.stop_ids.end());
        r->top_logprobs = spec.top_logprobs;
        r->cache_prompt = spec.cache_prompt;
        r->prediction.assign(spec.prediction.begin(), spec.prediction.end());
        r->sink = sink;
        r->t_submit = now_ms();
        {
            std::lock_guard lk(mu_);
            queue_.push_back(r);
            live_[r->id] = r;
        }
        cv_.notify_one();
        return r->id;
    }

    void cancel(SlotId id) override {
        std::lock_guard lk(mu_);
        if (auto it = live_.find(id); it != live_.end())
            if (auto r = it->second.lock()) r->cancel.store(true);
    }

    // No structured output: RequestSpec::grammar and call_names are not applied (engine_api.h Engine::grammar).
    bool grammar() const override { return false; }

    StatusSnapshot status() const override {
        std::lock_guard lk(status_mu_);
        StatusSnapshot s = status_;
        {
            std::lock_guard lq(mu_);
            s.queued = static_cast<int32_t>(queue_.size());
        }
        return s;
    }

private:
    struct Req {
        SlotId id = 0;
        std::vector<int32_t> ids;
        Sampling sampling;
        int32_t max_tokens = 0;
        std::vector<int32_t> stop;
        int32_t top_logprobs = -1;
        bool cache_prompt = true;
        std::vector<int32_t> prediction;
        Sink* sink = nullptr;
        std::atomic<bool> cancel{false};
        double t_submit = 0;
    };
    struct Snap {
        std::vector<int32_t> ids;   // the prompt the state was taken after
        nh::StateSnapshot st;
        uint64_t used = 0;
    };

    NhEngine() = default;

    void loop() {
        for (;;) {
            std::shared_ptr<Req> r;
            {
                std::unique_lock lk(mu_);
                auto ready = [&] { return quit_ || !queue_.empty(); };
                // After a request the GPU is kept at full clocks (warm.h) until work arrives or the hold ends: an
                // agent's next turn comes after a tool ran, and its prompt would otherwise start on a sleeping GPU.
                while (!ready() && now_ms() < hold_until_) {
                    lk.unlock();
                    warm_.keep();
                    lk.lock();
                    cv_.wait_for(lk, std::chrono::milliseconds(50), ready);
                }
                warm_.stop();
                cv_.wait(lk, ready);
                if (quit_) return;
                r = queue_.front();
                queue_.pop_front();
            }
            run(*r);
            if (hold_ms_ > 0) hold_until_ = now_ms() + hold_ms_;
            if (const char* f = std::getenv("NIBBLER_SAVE_ROUTING")) save_routing(f);
            // NIBBLER_CORES_REPORT=1: the cores' prompt share so far (layer jobs, rows, time per row and expert)
            if (std::getenv("NIBBLER_CORES_REPORT"))
                std::fprintf(stderr, "%s%s", model_->cpu_rows_report().c_str(), model_->prompt_report().c_str());
            // NIBBLER_ROUTE_TRACE=<file>: appends the request's decode choices: int32 count n, then n x 23 x 6 bytes
            if (const char* f = std::getenv("NIBBLER_ROUTE_TRACE")) {
                const std::vector<uint8_t> t = model_->decode_trace(static_cast<int>(r->ids.size()), model_->position());
                if (FILE* fp = std::fopen(f, "ab")) {
                    const int32_t n = static_cast<int32_t>(t.size() / (23 * 6));
                    std::fwrite(&n, 4, 1, fp);
                    if (n > 0) std::fwrite(t.data(), 1, t.size(), fp);
                    std::fclose(fp);
                }
            }
            std::lock_guard lk(mu_);
            live_.erase(r->id);
        }
    }

    // NIBBLER_SAVE_ROUTING=<file>: decode's expert choices since loading as a routing_stats.json (calibration counts
    // for the GPU's hot experts, read back with NIBBLER_ROUTING_STATS), rewritten after every request.
    void save_routing(const char* path) {
        const std::vector<uint32_t> c = model_->decode_routing();
        if (c.size() != 23u * 128u) return;
        uint64_t tokens = 0;
        for (int e = 0; e < 128; ++e) tokens += c[e];
        std::string s = std::format("{{\"written\": \"decode, nibbler engine\", \"tokens\": {}, \"counts\": [", tokens / 6);
        for (int l = 0; l < 23; ++l) {
            s += l ? ",\n[" : "\n[";
            for (int e = 0; e < 128; ++e) s += std::format("{}{}", e ? "," : "", c[static_cast<size_t>(l) * 128 + e]);
            s += "]";
        }
        s += "]}\n";
        if (FILE* f = std::fopen(path, "wb")) {
            std::fwrite(s.data(), 1, s.size(), f);
            std::fclose(f);
        }
    }

    // ids[0..n) equal to the cache's ids?
    static bool prefix_of(const std::vector<int32_t>& have, const std::vector<int32_t>& ids, size_t n) {
        return have.size() >= n && ids.size() >= n && std::equal(ids.begin(), ids.begin() + static_cast<ptrdiff_t>(n), have.begin());
    }

    void publish(const Req& r, SlotState state, int prefill_done, int reused, int generated, double tok_s, double ttft,
                 double prompt_ms) {
        std::lock_guard lk(status_mu_);
        ++status_.round;
        SlotStatus& s = status_.slots[0];
        s.request = state == SlotState::idle ? 0 : r.id;
        s.state = state;
        s.prompt_tokens = static_cast<int32_t>(r.ids.size());
        s.prefill_done = prefill_done;
        s.reused = reused;
        s.generated = generated;
        s.max_tokens = r.max_tokens;
        s.ctx_used = model_->position();
        s.tok_s = static_cast<float>(tok_s);
        s.draft_len = rounds_ > 0 ? static_cast<float>(generated) / static_cast<float>(rounds_) : 1.0f;
        s.ttft_s = ttft;
        s.prompt_ms = prompt_ms;
        status_.cache.conversations = 1;
    }

    void run(Req& r) {
        Finish fin;
        fin.slot = 0;
        fin.prompt_tokens = static_cast<int32_t>(r.ids.size());
        const size_t need = r.ids.size() - 1;   // the last prompt id is always run: its logits choose the first token
        // resume point: the live sequence, or the longest usable snapshot
        size_t from = 0;
        int snap = -1;
        if (r.cache_prompt) {
            ++status_cache_.lookups;
            const size_t live = static_cast<size_t>(model_->position());
            if (live > 0 && live <= need && prefix_of(kv_ids_, r.ids, live)) from = live;
            for (int i = 0; i < kSnapshots; ++i) {
                const Snap& s = snaps_[i];
                const size_t l = s.ids.size();
                if (s.st.position < 0 || l <= from || l > need) continue;
                if (prefix_of(s.ids, r.ids, l) && prefix_of(kv_ids_, r.ids, l)) { from = l; snap = i; }
            }
        }
        const double t0 = now_ms();
        Result<void> ok;
        if (snap >= 0) {
            ok = model_->restore(snaps_[snap].st);
            snaps_[snap].used = ++use_clock_;
        } else if (from == 0) {
            ok = model_->reset();
        }
        if (from > 0) {
            ++status_cache_.hits;
            status_cache_.tokens_reused += static_cast<int64_t>(from);
        }
        fin.cached_tokens = static_cast<int32_t>(from);
        publish(r, SlotState::prefill, static_cast<int>(from), static_cast<int>(from), 0, 0, -1, -1);
        if (Progress p{static_cast<int32_t>(r.ids.size()), static_cast<int32_t>(from), static_cast<int32_t>(from), 0.0}; true)
            r.sink->progress(p);
        if (ok) ok = model_->set_sampling(sample_params(r.sampling, r.top_logprobs));
        Result<int> tok = ok ? model_->prefill(std::span<const int32_t>(r.ids).subspan(from)) : std::unexpected(ok.error());
        if (!tok) return finish_error(r, fin, tok.error());
        kv_ids_.assign(r.ids.begin(), r.ids.end());
        const double t1 = now_ms();
        fin.prompt_ms = t1 - t0;
        r.sink->progress(Progress{static_cast<int32_t>(r.ids.size()), static_cast<int32_t>(from),
                                  static_cast<int32_t>(r.ids.size()), fin.prompt_ms});
        if (r.cache_prompt) save_snapshot(r.ids);

        const int max_tokens = r.max_tokens > 0 ? r.max_tokens : max_ctx_;
        int generated = 0;
        const double ttft = (t1 - r.t_submit) / 1000.0;
        // Each round yields one or more tokens: a plain step, or a verify step of prompt-lookup drafts (from the text
        // so far, else from the request's prediction) when DraftPolicy expects it to pay. kv_ids_ always holds the
        // ids the model has run; the last token of a round is still to run.
        auto info_of = [](const nh::SampleOut& so) {
            TokenInfo info;
            info.logprob = so.logprob;
            info.n_top = std::min(so.n_top, static_cast<int32_t>(kMaxTopLogprobs));
            for (int i = 0; i < info.n_top; ++i) {
                info.top_ids[static_cast<size_t>(i)] = so.top_ids[i];
                info.top_logprobs[static_cast<size_t>(i)] = so.top_logprobs[i];
            }
            return info;
        };
        std::vector<int32_t> round(1, *tok);
        std::vector<TokenInfo> infos;
        if (r.top_logprobs >= 0) infos.push_back(info_of(model_->last_sample()));
        nh::DraftPolicy policy;
        rounds_ = 0;
        bool done = false;
        while (!done) {
            for (size_t i = 0; i < round.size(); ++i) {
                if (r.cancel.load()) { fin.reason = FinishReason::cancelled; done = true; break; }
                const int32_t id = round[i];
                if (r.top_logprobs >= 0) r.sink->tokens(std::span<const int32_t>(&id, 1), std::span<const TokenInfo>(&infos[i], 1));
                else r.sink->tokens(std::span<const int32_t>(&id, 1), {});
                ++generated;
                if (id == kEosA || id == kEosB || std::find(r.stop.begin(), r.stop.end(), id) != r.stop.end()) {
                    fin.reason = FinishReason::stop;
                    done = true;
                    break;
                }
                if (generated >= max_tokens || model_->position() + 2 >= max_ctx_) {
                    fin.reason = FinishReason::length;
                    done = true;
                    break;
                }
            }
            if (done) break;
            const int32_t last = round.back();
            kv_ids_.push_back(last);   // runs in this round
            int32_t d[nh::kMaxRows];
            int k = std::min({nh::kMaxRows - 1, max_tokens - generated - 1, max_ctx_ - model_->position() - 3});
            nh::Draft dr;
            bool from_pred = false;
            if (spec_ && k > 0) {
                dr = nh::ngram_draft(kv_ids_, k, 3, 2, d);
                if (dr.n == 0 && !r.prediction.empty()) {
                    dr = nh::ngram_draft_from(kv_ids_, r.prediction, k, 3, 2, d);
                    from_pred = dr.n > 0;
                }
            }
            k = dr.n > 0 ? policy.choose(dr, std::min(k, dr.n)) : 0;
            round.clear();
            infos.clear();
            if (k > 0) {
                if (auto v = model_->verify(std::span<const int32_t>(d, static_cast<size_t>(k)), round); !v)
                    return finish_error(r, fin, v.error());
                const int kept = static_cast<int>(round.size()) - 1;
                policy.update(k, kept);
                fin.draft_n += k;
                fin.draft_accepted += kept;
                if (from_pred) fin.prediction_accepted += kept;
                kv_ids_.insert(kv_ids_.end(), round.begin(), round.end() - 1);
                if (r.top_logprobs >= 0)
                    for (int i = 0; i <= kept; ++i) infos.push_back(info_of(model_->verify_sample(i)));
            } else {
                auto nt = model_->step();
                if (!nt) return finish_error(r, fin, nt.error());
                round.push_back(*nt);
                if (r.top_logprobs >= 0) infos.push_back(info_of(model_->last_sample()));
            }
            ++rounds_;
            const double el = now_ms() - t1;
            if ((rounds_ & 15) == 0)
                publish(r, SlotState::decoding, static_cast<int>(r.ids.size()), static_cast<int>(from), generated,
                        generated / (el / 1000.0), ttft, fin.prompt_ms);
        }
        {
            std::lock_guard lk(status_mu_);
            status_.slots[0].drafts_offered += fin.draft_n;
            status_.slots[0].drafts_accepted += fin.draft_accepted;
        }
        const double t2 = now_ms();
        fin.predicted_n = generated;
        fin.decoded_n = generated;
        fin.predicted_ms = t2 - t1;
        publish(r, SlotState::idle, 0, 0, 0, 0, -1, -1);
        r.sink->done(fin);
    }

    // The request's sampling as the GPU sampler takes it (src/nh/sample/sample.h). The penalties' window is off when
    // no penalty acts (it costs time); step 0, so a seed gives the same tokens every time.
    static nh::SampleParams sample_params(const Sampling& s, int32_t top_logprobs) {
        nh::SampleParams p{};
        p.temperature = s.temperature;
        p.top_p = s.top_p;
        p.min_p = s.min_p;
        p.top_k = s.top_k;
        p.seed = s.seed;
        p.presence = s.pen.presence;
        p.frequency = s.pen.frequency;
        p.repetition = s.pen.repetition > 0.0f ? s.pen.repetition : 1.0f;
        const bool pen = p.presence != 0.0f || p.frequency != 0.0f || p.repetition != 1.0f;
        p.last_n = pen ? s.pen.last_n : 0;
        p.top_logprobs = std::max(top_logprobs, 0);
        p.step = 0;
        return p;
    }

    void finish_error(Req& r, Finish& fin, const Error& e) {
        std::fprintf(stderr, "engine: %s\n", e.message.c_str());
        last_error_ = e.message;
        fin.reason = FinishReason::error;
        fin.error = "the engine failed (see the server log)";
        kv_ids_.clear();
        (void)model_->reset();
        publish(r, SlotState::idle, 0, 0, 0, 0, -1, -1);
        r.sink->done(fin);
    }

    void save_snapshot(const std::vector<int32_t>& ids) {
        // replace an equal one, else the least recently used
        int victim = 0;
        for (int i = 0; i < kSnapshots; ++i) {
            if (snaps_[i].ids == ids) { victim = i; break; }
            if (snaps_[i].st.position < 0) { victim = i; break; }
            if (snaps_[i].used < snaps_[victim].used) victim = i;
        }
        if (auto e = model_->save(snaps_[victim].st); !e) {
            std::fprintf(stderr, "engine: snapshot: %s\n", e.error().message.c_str());
            snaps_[victim].st.position = -1;
            return;
        }
        snaps_[victim].ids = ids;
        snaps_[victim].used = ++use_clock_;
        ++status_cache_.snapshots_taken;
        std::lock_guard lk(status_mu_);
        int used = 0;
        for (const auto& s : snaps_) used += s.st.position >= 0;
        status_.cache = status_cache_;
        status_.cache.snapshots_used = used;
        status_.cache.snapshots = kSnapshots;
    }

    std::unique_ptr<nh::Model> model_;
    nh::WarmHold warm_;             // the loop thread's alone
    double hold_ms_ = 0;            // --warm-hold in ms; 0: off
    double hold_until_ = 0;
    int max_ctx_ = 0;
    std::thread th_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Req>> queue_;
    std::unordered_map<SlotId, std::weak_ptr<Req>> live_;
    bool quit_ = false;
    std::atomic<uint64_t> next_id_{1};
    mutable std::mutex status_mu_;
    StatusSnapshot status_{};
    CacheStatus status_cache_{};
    std::vector<int32_t> kv_ids_;   // the ids whose K/V the cache holds, positions 0..
    bool spec_ = true;              // prompt-lookup speculation (NIBBLER_NO_SPEC turns it off)
    int rounds_ = 0;                // of the current request: plain or verify steps
    std::vector<Snap> snaps_;
    uint64_t use_clock_ = 0;
    std::string last_error_;
};

}  // namespace

Result<std::unique_ptr<Engine>> Engine::open(const Settings& st) { return NhEngine::create(st); }

std::string Engine::plan(const Settings& st, double device_before, int port) {
    (void)device_before;
    (void)port;
    std::string dir;   // JSON string escape of the path (backslashes, quotes; paths hold no control characters)
    for (const char c : st.model_dir) {
        if (c == '\\' || c == '"') dir += '\\';
        dir += c;
    }
    return std::format(R"({{"ok":true,"engine":"nemotron-h","model_dir":"{}","max_context":{}}})", dir, st.max_context);
}

}  // namespace fp4
