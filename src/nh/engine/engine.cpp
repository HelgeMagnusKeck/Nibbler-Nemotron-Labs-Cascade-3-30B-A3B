// engine.cpp - fp4::Engine (src/server/engine_api.h) on nh::Model: one launch thread that serves up to --slots requests
// at a time, further ones in submit order. Between two rounds of those that write it reads one part of a waiting
// prompt. The conversation cache is each slot's live sequence, a pool of state snapshots taken at each prompt's end (a
// Mamba state cannot be rewound; the KV cache is prefix-valid and stays on the GPU, so a snapshot is usable while a slot
// still holds the same ids before its position) and, with --host-cache-gib, the K and V of earlier conversations in
// pinned system RAM (host_tier.h). README.md in this folder has the whole picture.
#ifdef _WIN32
#include <windows.h>
#else
#include "src/sys/linux.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

#include "src/gpu/gpu.h"
#include "src/nh/dflash/share.h"
#include "src/nh/engine/constraint.h"
#include "src/nh/engine/host_tier.h"
#include "src/nh/engine/setup.h"
#include "src/nh/model.h"
#include "src/nh/nh.h"
#include "src/nh/share_rows.h"
#include "src/nh/warm.h"
#include "src/server/engine_api.h"

namespace fp4 {

namespace {

constexpr int32_t kEosA = 2, kEosB = 11;   // </s>, <|im_end|> (generation_config.json)
// A resume point or a copy to system RAM that saves fewer tokens than this from being read again is not made.
constexpr size_t kWorth = 1024;
// While others write, a prompt is read in parts of this many tokens (about 0.22 s each, what a writer waits), and the
// writers get this much time of a part's before the next one.
constexpr size_t kPartRows = 1536;
constexpr double kWriteShare = 0.25;
// Of several prompts the one with the least left is read first; one that stood still for so long goes before it.
constexpr double kReadWaitMs = 2000.0;

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

class NhEngine final : public Engine {
public:
    static Result<std::unique_ptr<Engine>> create(const Settings& st) {
#if defined(_WIN32) && !defined(NIBBLER_N1X)
        FP4_TRY(gpu::start_laptop());
#elif !defined(_WIN32)
        FP4_TRY(gpu::check_machine());
#endif
        std::unique_ptr<NhEngine> e(new NhEngine);
        const nh::Setup s = nh::resolve(st);
        if (!s.no_drafter.empty()) std::fprintf(stderr, "engine: no draft model: %s\n", s.no_drafter.c_str());
        auto m = nh::Model::load(s.model);
        if (!m) return fail_with("loading Cascade-3", m.error());
        e->model_ = std::move(*m);
        e->setup_ = s;
        if (st.copy_wide > s.copy_rows)
            std::fprintf(stderr, "engine: --copy-wide %d: a step checks up to %d rows here\n", st.copy_wide, s.copy_rows);
        if (nh::kRowSteps && st.slots > s.model.slots)
            std::fprintf(stderr, "engine: --slots %d: up to %d requests are written at the same time here\n", st.slots, s.model.slots);
        e->max_ctx_ = s.model.max_ctx;
        e->status_.n_ctx = s.model.max_ctx;
        e->slots_ = std::vector<Slot>(static_cast<size_t>(s.model.slots));
        for (size_t i = 0; i < e->slots_.size(); ++i) e->slots_[i].i = static_cast<int>(i);
        e->status_.total_slots = s.model.slots;
        e->status_.dense_w4 = true;
        e->snaps_.resize(static_cast<size_t>(s.snapshots));
        const nh::MemoryUse& mem = e->model_->memory();
        gpu::note_held(static_cast<int64_t>(mem.device), static_cast<int64_t>(mem.pinned));
        if (const int blocks = nh::host_blocks(s, mem.kv_position); blocks > 0) {
            e->host_block_ = static_cast<size_t>(nh::HostTier::kBlock) * static_cast<size_t>(mem.kv_position);
            const size_t bytes = e->host_block_ * static_cast<size_t>(blocks);
            if (cudaHostAlloc(reinterpret_cast<void**>(&e->host_), bytes, cudaHostAllocDefault) != cudaSuccess)
                return fail("--host-cache-gib: cannot pin {:.1f} GiB of system RAM", static_cast<double>(bytes) / (1u << 30));
            e->host_tier_.init(blocks);
            gpu::note_held(0, static_cast<int64_t>(bytes));
        }
        {   // GET /props nibbler.memory: the plan's "need" as this start took it
            std::string& out = e->memory_json_;
            out.assign(2048, '\0');
            json::Writer w(out.data(), out.size());
            w.begin_object();
            nh::write_need(w, nh::need_of(s, mem));
            w.end_object();
            out.resize(w.size());
        }
        e->hold_ms_ = s.warm_hold_s > 0 && e->warm_.init() ? s.warm_hold_s * 1000 : 0;
        e->hold_until_ = now_ms() + e->hold_ms_;   // the first request after loading also finds the GPU awake
        e->publish_cache();
        e->th_ = std::thread([p = e.get()] {
            // The step loop waits on the GPU and launches the next graph at once: a time slice lost to other programs
            // here costs a whole step (the cores' pool runs at this priority too).
#ifdef _WIN32
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#else
            sys::raise_thread();
#endif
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
        if (host_) cudaFreeHost(host_);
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
        r->cache = spec.cache_prompt;
        r->salt.assign(spec.cache_salt);
        r->prediction.assign(spec.prediction.begin(), spec.prediction.end());
        r->grammar = spec.grammar;
        if (spec.call_names_now) r->names = spec.call_names;
        r->one_call = spec.one_call;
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

    std::string memory() const override { return memory_json_; }
    std::string options() const override { return nh::options_json(setup_); }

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
        bool cache = true;
        std::string salt;
        std::vector<int32_t> prediction;
        RequestSpec::GrammarSpec grammar;
        std::shared_ptr<const chat::CallNames> names;   // the ids end with the opening of a call whose name is open
        bool one_call = false;
        Sink* sink = nullptr;
        std::atomic<bool> cancel{false};
        double t_submit = 0;
    };
    // A state to go on from: the Mamba states after `ids`. Of use while the K and V of those ids are on the GPU
    // (a slot's kv_ids) or in the host tier.
    struct Snap {
        std::string salt;
        std::vector<int32_t> ids;
        nh::StateSnapshot st;
        uint64_t used = 0;
    };

    // A place for one request, and what the last one left there.
    struct Slot {
        int i = 0;                      // the model's
        std::vector<int32_t> kv_ids;    // the ids whose K and V the GPU holds here, positions 0..; empty: none to go on from
        std::string kv_salt;            // and their request's cache_salt
        uint64_t used = 0;

        std::shared_ptr<Req> r;         // null: idle
        bool writing = false;           // its prompt is read
        Finish fin;
        SlotStatus row;
        nh::SampleParams sp{};
        double t0 = 0, t1 = 0;          // the read's begin, the first token
        double last_part = 0, last_publish = 0;
        size_t from = 0, at = 0;        // the read: where it began, how far it is
        std::vector<size_t> leaves;     // where others may go on from: the read makes resume points there (ascending)
        int32_t cached = 0;

        nh::Constraint rule;
        std::optional<nh::RoundDrafter> drafter;   // of the request that writes
        uint32_t redraws = 0;
        bool thinking = false;
        int max_tokens = 0, generated = 0, rounds = 0;
        std::vector<int32_t> round;     // the tokens of the last round, not yet sent
        std::vector<TokenInfo> infos;
        int logits_row = -1;            // of the last batched step, where its last token was chosen; -1: a step alone
        int32_t draft[nh::kVerifyRows] = {};
        float right[nh::kVerifyRows] = {};
    };

    NhEngine() = default;

    void loop() {
        for (;;) {
            {
                std::unique_lock lk(mu_);
                auto ready = [&] { return quit_ || !queue_.empty(); };
                if (!busy()) {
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
                }
                if (quit_) return;
            }
            deferred_ = 0;
            while (idle_slot()) {
                std::shared_ptr<Req> r;
                {
                    std::lock_guard lk(mu_);
                    if (deferred_ < queue_.size()) r = queue_[deferred_];
                }
                if (!r) break;
                if (waits_for_read(*r)) {
                    ++deferred_;
                    continue;
                }
                {
                    std::lock_guard lk(mu_);   // only this thread takes from the queue
                    queue_.erase(queue_.begin() + static_cast<ptrdiff_t>(deferred_));
                }
                begin(std::move(r));
            }
            double write_for = 0;
            if (Slot* s = next_read()) {
                const double t = now_ms();
                read_part(*s, std::any_of(slots_.begin(), slots_.end(), [](const Slot& o) { return o.writing; }));
                write_for = kWriteShare * (now_ms() - t);
            }
            const double t = now_ms();
            do {
                write_round();
            } while (now_ms() - t < write_for && next_read() && !queued() &&
                     std::any_of(slots_.begin(), slots_.end(), [](const Slot& o) { return o.writing; }));
        }
    }

    bool busy() const { return std::any_of(slots_.begin(), slots_.end(), [](const Slot& s) { return s.r != nullptr; }); }
    bool idle_slot() const { return std::any_of(slots_.begin(), slots_.end(), [](const Slot& s) { return s.r == nullptr; }); }
    // A request waits that could start now.
    bool queued() const {
        std::lock_guard lk(mu_);
        return queue_.size() > deferred_ && idle_slot();
    }
    // A slot is reading what this request begins with (agents started together share a long beginning): it gets a
    // resume point where the two part, and the request stays in the queue until it is there.
    bool waits_for_read(const Req& r) {
        if (!r.cache || snaps_.empty() || r.cancel.load()) return false;
        Slot* best = nullptr;
        size_t most = 0;
        for (Slot& s : slots_) {
            if (!s.r || s.writing || !s.r->cache || s.r->salt != r.salt) continue;
            const size_t c = nh::common_prefix(s.r->ids, r.ids);
            if (c > s.at && c > most) most = c, best = &s;
        }
        if (!best || most < find(r).from + kWorth) return false;
        auto& l = best->leaves;
        if (const auto at = std::lower_bound(l.begin(), l.end(), most); at == l.end() || *at != most) l.insert(at, most);
        return true;
    }

    // The prompt to read a part of now; null: none.
    Slot* next_read() {
        Slot* best = nullptr;
        const double now = now_ms();
        const auto left = [&](const Slot& s) { return s.r->cancel.load() || now - s.last_part > kReadWaitMs ? 0 : s.r->ids.size() - s.at; };
        for (Slot& s : slots_)
            if (s.r && !s.writing && (!best || left(s) < left(*best))) best = &s;
        return best;
    }

    // What some variables ask to be written down after a request.
    void after_request(const Slot& s, const Req& r) {
        if (hold_ms_ > 0) hold_until_ = now_ms() + hold_ms_;
        if (const char* f = std::getenv("NIBBLER_SAVE_ROUTING")) save_routing(f);
        // NIBBLER_CORES_REPORT=1: the cores' prompt share so far (layer jobs, rows, time per row and expert)
        if (std::getenv("NIBBLER_CORES_REPORT"))
            std::fprintf(stderr, "%s%s", model_->cpu_rows_report().c_str(), model_->prompt_report().c_str());
        // NIBBLER_ROUTE_TRACE=<file>: appends the request's decode choices: int32 count n, then n x 23 x 6 bytes
        if (const char* f = std::getenv("NIBBLER_ROUTE_TRACE")) {
            const std::vector<uint8_t> t = model_->decode_trace(static_cast<int>(r.ids.size()), model_->position(s.i));
            if (FILE* fp = std::fopen(f, "ab")) {
                const int32_t n = static_cast<int32_t>(t.size() / (23 * 6));
                std::fwrite(&n, 4, 1, fp);
                if (n > 0) std::fwrite(t.data(), 1, t.size(), fp);
                std::fclose(fp);
            }
        }
        // NIBBLER_STEP_REPORT=1: the steps of several requests since the last pause, by requests and rows (share_rows.h's
        // cost table is made from these)
        if (step_report_ && !busy()) {
            for (const auto& [k, q] : steps_)
                std::fprintf(stderr, "steps of %d requests, %2d rows: %5d, %.2f ms and %.2f tokens each\n", k.first, k.second, q.n, q.ms / q.n,
                             static_cast<double>(q.tokens) / q.n);
            steps_.clear();
        }
        std::lock_guard lk(mu_);
        live_.erase(r.id);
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

    // ---- status

    // The row of a running request.
    void publish(Slot& s) {
        s.row.ctx_used = model_->position(s.i);
        s.last_publish = now_ms();
        int64_t tokens = 0;
        for (const Slot& o : slots_) tokens += o.r ? model_->position(o.i) : static_cast<int64_t>(o.kv_ids.size());
        std::lock_guard lk(status_mu_);
        ++status_.round;
        status_.slots[static_cast<size_t>(s.i)] = s.row;
        status_.cache.tokens = tokens;
    }

    // The cache's counters, and the rows of the slots that are idle.
    void publish_cache() {
        CacheStatus c = counts_;
        c.host_conversations = host_tier_.conversations();
        c.host_tokens = host_tier_.tokens();
        c.host_tokens_max = static_cast<int64_t>(host_tier_.blocks()) * nh::HostTier::kBlock;
        c.conversations = c.idle = c.host_conversations;
        for (const Slot& s : slots_) {
            c.tokens += static_cast<int64_t>(s.kv_ids.size());
            c.conversations += !s.kv_ids.empty();
            c.idle += !s.kv_ids.empty() && !s.r;
        }
        c.evictions += host_tier_.evictions();
        c.snapshots = static_cast<int32_t>(snaps_.size());
        for (const Snap& s : snaps_) c.snapshots_used += s.st.position >= 0;
        std::lock_guard lk(status_mu_);
        ++status_.round;
        for (const Slot& s : slots_)
            if (!s.r) status_.slots[static_cast<size_t>(s.i)] = SlotStatus{};
        status_.cache = c;
    }

    // ---- the conversation cache

    static bool begins(const std::vector<int32_t>& ids, const std::vector<int32_t>& prefix) {
        return ids.size() >= prefix.size() && std::equal(prefix.begin(), prefix.end(), ids.begin());
    }

    uint8_t* host_block(int b) const { return host_ + static_cast<size_t>(b) * host_block_; }

    // Where a slot's conversation can still be resumed from.
    size_t resumable(const Slot& s) const {
        size_t end = 0;
        for (const Snap& n : snaps_)
            if (n.st.position >= 0 && n.salt == s.kv_salt && n.ids.size() > end && begins(s.kv_ids, n.ids)) end = n.ids.size();
        return end;
    }

    // Another conversation takes the slot (the model's in use) from position `keep` on: what the one there can still be
    // resumed from goes to the host tier (its K and V up to its last resume point), or is lost. `back`: a stored
    // conversation about to be read back, which stays.
    Result<void> park(const Slot& s, size_t keep, nh::HostTier::Conv** back) {
        const size_t end = resumable(s);
        if (end < keep + kWorth) return {};
        if (host_tier_.blocks() == 0) {
            ++counts_.evictions;
            return {};
        }
        int first = 0;
        nh::HostTier::Conv* c =
            host_tier_.store(s.kv_salt, std::span<const int32_t>(s.kv_ids).first(end), ++use_clock_, back, &first);
        if (!c) return {};
        Result<void> e{};
        for (int i = first; e && i < static_cast<int>(c->blocks.size()); ++i) {
            const auto [p0, p1] = c->range(i);
            e = model_->kv_save(p0, p1, host_block(c->blocks[static_cast<size_t>(i)]), false);
        }
        if (e) e = model_->wait_copies();
        if (!e) {   // its blocks may hold anything
            host_tier_.drop(c);
            return e;
        }
        ++counts_.host_saves;
        return {};
    }

    // The K and V of positions [p0, p1) of a stored conversation back onto the GPU, in whole blocks.
    Result<void> bring_back(nh::HostTier::Conv& c, size_t p0, size_t p1) {
        constexpr size_t kB = nh::HostTier::kBlock;
        for (size_t i = p0 / kB; i * kB < p1; ++i) {
            const auto [a, b] = c.range(static_cast<int>(i));
            if (auto e = model_->kv_load(a, b, host_block(c.blocks[i]), false); !e) return e;
        }
        c.used = ++use_clock_;
        ++counts_.host_restores;
        if (auto e = model_->wait_copies(); !e) return e;
        return model_->put_ids(static_cast<int>(p0), std::span<const int32_t>(c.ids).subspan(p0, p1 - p0));
    }

    void save_snapshot(const Req& r, size_t n) {
        if (snaps_.empty()) return;
        const std::span<const int32_t> ids = std::span<const int32_t>(r.ids).first(n);
        // One of the same ids, an empty one, else the one used longest ago of those nothing can be resumed from any
        // more (their K and V are gone), else the one used longest ago.
        const auto gone = [&](const Snap& s) {
            for (const Slot& o : slots_)
                if (s.salt == o.kv_salt && begins(o.kv_ids, s.ids)) return false;
            for (const auto& c : host_tier_.all())
                if (c.salt == s.salt && begins(c.ids, s.ids)) return false;
            return true;
        };
        Snap* best = nullptr;
        int best_rank = 0;
        for (Snap& s : snaps_) {
            const bool empty = s.st.position < 0;
            const int rank = !empty && s.salt == r.salt && std::equal(s.ids.begin(), s.ids.end(), ids.begin(), ids.end()) ? 3
                             : empty                                                                                    ? 2
                             : gone(s)                                                                                  ? 1
                                                                                                                        : 0;
            if (!best || rank > best_rank || (rank == best_rank && s.used < best->used)) best = &s, best_rank = rank;
        }
        const bool fresh = !best->st.allocated();
        if (auto e = model_->save(best->st); !e) {
            std::fprintf(stderr, "engine: snapshot: %s\n", e.error().message.c_str());
            best->st.position = -1;
            return;
        }
        if (fresh) gpu::note_held(0, static_cast<int64_t>(nh::StateSnapshot::bytes()));
        best->ids.assign(ids.begin(), ids.end());
        best->salt = r.salt;
        best->used = ++use_clock_;
        ++counts_.snapshots_taken;
    }

    // The idle slot for a conversation that starts anew there: an empty one, else the one used longest ago.
    Slot* free_slot() {
        Slot* best = nullptr;
        const auto age = [](const Slot& s) { return s.kv_ids.empty() ? 0 : s.used; };
        for (Slot& s : slots_)
            if (!s.r && (!best || age(s) < age(*best))) best = &s;
        return best;
    }

    // The longest resume point of a request among all that is stored.
    struct Found {
        size_t from = 0;                       // its position; 0: a cold read
        size_t known = 0;                      // how many ids of the prompt are stored anywhere
        Slot* src = nullptr;                   // the slot whose K and V reach `from`; null: `back`'s do
        nh::HostTier::Conv* back = nullptr;
        Snap* snap = nullptr;                  // null: the slot's live end
    };
    Found find(const Req& r) {
        Found f;
        if (!r.cache) return f;
        const size_t need = r.ids.size();
        for (Slot& s : slots_) {
            if (s.kv_salt != r.salt) continue;
            const size_t c = nh::common_prefix(s.kv_ids, r.ids);
            f.known = std::max(f.known, c);
            // the live sequence goes on (not a running request's: its states move)
            if (!s.r && c == s.kv_ids.size() && c < need && c > f.from) f.from = c, f.src = &s, f.snap = nullptr;
            for (Snap& n : snaps_) {
                const size_t l = n.ids.size();
                if (n.st.position < 0 || l < f.from || l == 0 || l > c || n.salt != r.salt || !begins(r.ids, n.ids)) continue;
                // as far from an idle slot as from a busy one: the idle one, where nothing has to be copied
                if (l > f.from || (f.src && f.src->r && !s.r)) f.from = l, f.src = &s, f.snap = &n;
            }
        }
        size_t stored = 0;
        f.back = host_tier_.find(r.salt, r.ids, &stored);
        f.known = std::max(f.known, stored);
        for (Snap& n : snaps_) {
            const size_t l = n.ids.size();
            if (n.st.position < 0 || l <= f.from || l > stored || n.salt != r.salt || !begins(r.ids, n.ids)) continue;
            f.from = l, f.src = nullptr, f.snap = &n;
        }
        if (f.src || f.from == 0) f.back = nullptr;   // nothing to bring back
        return f;
    }

    // Takes an idle slot for the request, moves the caches so the model can go on there from the longest resume point,
    // and returns the slot; its `at` is that point's position (0: a cold read). `whole` is set when that is the
    // prompt's end (the same prompt again, an answer to be written anew): the snapshot's logits then choose the first
    // token. `known`: how many ids of the prompt were stored anywhere.
    Slot& resume(const Req& r, const nh::StateSnapshot** whole, size_t* known, Result<void>* err) {
        const size_t need = r.ids.size();
        counts_.lookups += r.cache;
        auto [from, all_known, src, back, snap] = find(r);
        *known = all_known;
        // In place where the conversation there loses nothing worth a slot of its own; else both stay.
        Slot* to = free_slot();
        if (src && !src->r && (resumable(*src) < from + kWorth || slots_.size() == 1)) to = src;
        Slot& s = *to;
        const size_t keep = s.kv_salt == r.salt && r.cache ? nh::common_prefix(s.kv_ids, r.ids) : 0;
        const auto move = [&]() -> Result<void> {
            if (auto e = model_->use(s.i); !e) return e;
            if (auto e = park(s, keep, &back); !e) return e;
            if (back) {
                if (auto e = bring_back(*back, keep, from); !e) return e;
            } else if (src && src != &s) {
                if (auto e = model_->copy_from(src->i, static_cast<int>(from)); !e) return e;
                ++counts_.forks;
            }
            if (snap) {
                snap->used = ++use_clock_;
                if (auto e = model_->restore(snap->st); !e) return e;
                if (from == need) *whole = &snap->st;
            } else if (from == 0) {
                if (auto e = model_->reset(); !e) return e;
            }
            return {};
        };
        *err = move();
        if (*err && from > 0) {
            ++counts_.hits;
            counts_.tokens_reused += static_cast<int64_t>(from);
        }
        s.kv_ids.assign(r.ids.begin(), r.ids.begin() + static_cast<ptrdiff_t>(*err ? from : 0));
        s.kv_salt = r.salt;
        s.used = ++use_clock_;
        s.at = from;
        return s;
    }

    // ---- a request

    static TokenInfo info_of(const nh::SampleOut& so) {
        TokenInfo info;
        info.logprob = so.logprob;
        info.n_top = std::min(so.n_top, static_cast<int32_t>(kMaxTopLogprobs));
        for (int i = 0; i < info.n_top; ++i) {
            info.top_ids[static_cast<size_t>(i)] = so.top_ids[i];
            info.top_logprobs[static_cast<size_t>(i)] = so.top_logprobs[i];
        }
        return info;
    }

    // Puts a round's tokens under the request's rules (constraint.h): its drafts were admitted before the step, so
    // only the model's own last choice can be refused, and is then drawn again among what the rules allow. Before the
    // next step of any request: that one overwrites the logits.
    Result<void> settle(Slot& s) {
        for (size_t i = 0; i < s.round.size(); ++i) {
            if (!s.rule.take(s.round[i])) {
                if (i + 1 != s.round.size()) return fail("a draft left the request's grammar");
                if (auto e = s.logits_row < 0 ? model_->logits(logits_) : model_->batch_logits(s.logits_row, logits_); !e) return e;
                window_.assign(s.kv_ids.begin(), s.kv_ids.end());   // the ids run so far: the round's own are in it
                const int32_t id = nh::resample(logits_, s.rule.allowed(), s.sp, window_, s.redraws++);
                if (id < 0 || !s.rule.take(id)) return fail("the request's grammar allows no token");
                if (auto e = model_->set_next(s.i, id); !e) return e;
                s.round[i] = id;
                if (s.r->top_logprobs >= 0) s.infos[i].logprob = nh::logprob_of(logits_, id);
            }
            if (s.rule.finished()) {   // what a verify step ran past the grammar's end is not the reply's
                s.round.resize(i + 1);
                if (!s.infos.empty()) s.infos.resize(i + 1);
                break;
            }
        }
        return {};
    }

    void progress(Slot& s, size_t at) {
        s.row.prefill_done = static_cast<int32_t>(at);
        s.row.read_ms = now_ms() - s.t0;
        publish(s);
        s.r->sink->progress(Progress{s.fin.prompt_tokens, s.cached, static_cast<int32_t>(at), at > s.from ? s.row.read_ms : 0.0});
    }

    // Takes a request from the queue into an idle slot, up to its first token where nothing is left to read.
    void begin(std::shared_ptr<Req> req) {
        if (req->cancel.load()) {   // while it waited
            Finish fin;
            fin.prompt_tokens = static_cast<int32_t>(req->ids.size());
            fin.reason = FinishReason::cancelled;
            {
                std::lock_guard lk(mu_);
                live_.erase(req->id);
            }
            return req->sink->done(fin);
        }
        const double t0 = now_ms();
        const nh::StateSnapshot* whole = nullptr;
        size_t known = 0;
        Result<void> resumed{};
        Slot& s = resume(*req, &whole, &known, &resumed);
        const Req& r = *req;
        const size_t total = r.ids.size();
        s.r = std::move(req);
        s.writing = false;
        s.t0 = s.last_part = t0;
        s.from = s.at;
        s.fin = Finish{};
        s.fin.slot = s.i;
        s.fin.prompt_tokens = static_cast<int32_t>(total);
        s.row = SlotStatus{};
        s.row.request = r.id;
        s.row.state = SlotState::prefill;
        s.row.prompt_tokens = static_cast<int32_t>(total);
        s.row.max_tokens = r.max_tokens;
        s.row.draft_len = 1.0f;
        s.sp = sample_params(r.sampling, r.top_logprobs);
        if (!resumed) return finish_error(s, resumed.error());
        // At most all but one count as cached: clients divide by the tokens read.
        s.cached = static_cast<int32_t>(std::min(s.from, total - 1));
        s.fin.cached_tokens = s.row.reused = s.cached;
        s.leaves.clear();
        if (r.cache && known >= s.from + kWorth && known + kWorth / 4 <= total) s.leaves.push_back(known);
        progress(s, static_cast<size_t>(s.cached));
        if (!whole) return;
        auto tok = model_->choose_again(*whole, s.sp);
        if (!tok) return finish_error(s, tok.error());
        first_token(s, *tok, false);
    }

    // One chunk of a prompt. Alone the chunks are those the prompt path would make itself (prefill_run.cpp run), so a
    // long read can be cancelled and shows how far it is; while others write they are short. The read stops besides
    // where a resume point is worth having: where this prompt leaves everything known (conversations that share a long
    // beginning), every snap_stride tokens. The one at its end is saved once the first token is out (50 MB to pinned
    // RAM, the first time also pinning it: 7 to 15 ms that the client need not wait for).
    void read_part(Slot& s, bool others_write) {
        const Req& r = *s.r;
        const size_t total = r.ids.size(), at = s.at;
        const auto cancelled = [&] {
            if (r.cache && s.at >= s.from + kWorth)   // what was read stays of use: a client that gave up often asks again
                if (model_->use(s.i)) save_snapshot(r, s.at);
            s.fin.reason = FinishReason::cancelled;
            s.fin.prompt_ms = now_ms() - s.t0;
            finish(s);
        };
        if (r.cancel.load()) return cancelled();   // while others had their turn
        const size_t stride = r.cache ? static_cast<size_t>(setup_.snap_stride) : 0;
        size_t chunk = static_cast<size_t>(setup_.model.prefill_rows > 0 ? setup_.model.prefill_rows : max_ctx_);
        if (others_write) chunk = std::min(chunk, kPartRows);
        size_t stop = total;
        for (const size_t l : s.leaves)
            if (l > at) stop = std::min(stop, l);
        if (stride) stop = std::min(stop, (at / stride + 1) * stride);
        const size_t n = stop - at, parts = (n + chunk - 1) / chunk;
        const size_t end = std::min(stop, at + std::min(chunk, ((n + parts - 1) / parts + 63) / 64 * 64));
        if (auto e = model_->use(s.i); !e) return finish_error(s, e.error());
        if (end == total)   // the parameters last: every prefill draws once, and a seed must not see the parts
            if (auto e = model_->set_sampling(s.sp); !e) return finish_error(s, e.error());
        auto tok = model_->prefill(std::span<const int32_t>(r.ids).subspan(at, end - at), static_cast<int>(total - end));
        if (!tok) return finish_error(s, tok.error());
        s.kv_ids.insert(s.kv_ids.end(), r.ids.begin() + static_cast<ptrdiff_t>(at), r.ids.begin() + static_cast<ptrdiff_t>(end));
        s.at = end;
        s.last_part = now_ms();
        if (end == total) return first_token(s, *tok, r.cache);
        progress(s, end);
        if (r.cancel.load()) return cancelled();
        if (r.cache && end == stop) save_snapshot(r, end);
    }

    // The prompt is read, `first` chosen: from here on the slot writes.
    void first_token(Slot& s, int32_t first, bool save) {
        const Req& r = *s.r;
        s.t1 = now_ms();
        s.fin.prompt_ms = s.t1 - s.t0;
        s.row.state = SlotState::decoding;
        s.row.prompt_ms = s.fin.prompt_ms;
        s.row.ttft_s = (s.t1 - r.t_submit) / 1000.0;
        progress(s, r.ids.size());
        s.writing = true;
        s.max_tokens = r.max_tokens > 0 ? r.max_tokens : max_ctx_;
        s.generated = s.rounds = 0;
        s.thinking = nh::ends_in_thinking(r.ids);
        s.rule = nh::Constraint{};
        s.rule.start(r.grammar, r.names, s.thinking);
        s.drafter.emplace(*model_, setup_.copy);
        s.redraws = 0;
        s.logits_row = -1;
        s.round.assign(1, first);
        s.infos.clear();
        if (r.top_logprobs >= 0) s.infos.push_back(info_of(model_->last_sample()));
        if (s.rule.on())
            if (auto e = settle(s); !e) return finish_error(s, e.error());
        const bool done = send(s);
        if (save) save_snapshot(r, r.ids.size());   // no step has run yet: the state is the prompt's end
        if (done) finish(s);
    }

    // The round's tokens to the client. True: the reply ends with them.
    bool send(Slot& s) {
        const Req& r = *s.r;
        for (size_t i = 0; i < s.round.size(); ++i) {
            if (r.cancel.load()) {
                s.fin.reason = FinishReason::cancelled;
                return true;
            }
            const int32_t id = s.round[i];
            if (r.top_logprobs >= 0) r.sink->tokens(std::span<const int32_t>(&id, 1), std::span<const TokenInfo>(&s.infos[i], 1));
            else r.sink->tokens(std::span<const int32_t>(&id, 1), {});
            ++s.generated;
            if (id == nh::kThinkEndId) s.thinking = false;
            if (id == kEosA || id == kEosB || std::find(r.stop.begin(), r.stop.end(), id) != r.stop.end() ||
                (r.one_call && !s.thinking && id == nh::kToolCallEndId) || (s.rule.finished() && i + 1 == s.round.size())) {
                s.fin.reason = FinishReason::stop;
                return true;
            }
            if (s.generated >= s.max_tokens || model_->position(s.i) + 2 >= max_ctx_) {
                s.fin.reason = FinishReason::length;
                return true;
            }
        }
        return false;
    }

    // Every writing request goes on by a step: one on the path for one sequence, several in a batched step.
    void write_round() {
        std::vector<Slot*>& w = writers_;
        w.clear();
        for (Slot& s : slots_)
            if (s.writing) w.push_back(&s);
        if (w.empty()) return;
        if (w.size() == 1) {
            if (auto e = step_alone(*w[0]); !e) return finish_error(*w[0], e.error());
        } else if (auto e = step_together(w); !e) {
            for (Slot* s : w) finish_error(*s, e.error());
            return;
        }
        // first the rules, which need the step's logits, then the clients
        for (Slot*& s : w)
            if (s->rule.on())
                if (auto e = settle(*s); !e) finish_error(*s, e.error()), s = nullptr;
        const double now = now_ms();
        for (Slot* s : w) {
            if (!s) continue;
            ++s->rounds;
            if (now - s->last_publish >= 100) {
                s->row.generated = s->generated;
                s->row.tok_s = static_cast<float>(s->generated / ((now - s->t1) / 1000.0));
                s->row.draft_len = static_cast<float>(s->generated) / static_cast<float>(s->rounds);
                s->row.drafts_offered = s->fin.draft_n, s->row.drafts_accepted = s->fin.draft_accepted;
                publish(*s);
            }
            if (send(*s)) finish(*s);
        }
    }

    // How many drafts the request could still use.
    int room(const Slot& s, int rows) const {
        return std::min({setup_.copy_rows - 1, rows - 1, s.max_tokens - s.generated - 1, max_ctx_ - model_->position(s.i) - 3});
    }
    // Books a step of `drafted` drafts of which `kept` were right; s.round has the tokens. kv_ids always holds the ids
    // the model has run; the last token of a round is still to run.
    void count(Slot& s, int drafted, int kept) {
        s.kv_ids.insert(s.kv_ids.end(), s.round.begin(), s.round.end() - 1);
        if (drafted == 0) return;
        s.fin.draft_n += drafted;
        s.fin.draft_accepted += kept;
        if (s.drafter->from_expected()) s.fin.prediction_accepted += kept;
    }

    // A plain step, or a verify step of drafts (copies from the text so far or from the request's prediction, or the
    // draft model's) when nh::RoundDrafter expects it to pay.
    Result<void> step_alone(Slot& s) {
        const Req& r = *s.r;
        if (auto e = model_->use(s.i); !e) return e;
        s.logits_row = -1;
        s.kv_ids.push_back(s.round.back());   // runs in this round
        const int most = room(s, nh::Model::max_draft_rows());
        auto drafted = s.drafter->draft(s.kv_ids, r.prediction, std::max(most, 0), s.draft);
        if (!drafted) return std::unexpected(drafted.error());
        int k = *drafted;
        if (k > 0 && s.rule.on()) {   // the drafts up to the first the grammar refuses, in a step of a size there is a graph for
            k = s.rule.admit(std::span<const int32_t>(s.draft, static_cast<size_t>(k)));
            while (k > 0 && nh::kStepCost.c[k + 1] <= 0.0f) --k;
        }
        s.round.clear();
        s.infos.clear();
        if (k > 0) {
            if (auto v = model_->verify(std::span<const int32_t>(s.draft, static_cast<size_t>(k)), s.round); !v) return v;
            const int kept = static_cast<int>(s.round.size()) - 1;
            s.drafter->update(k, kept);
            count(s, k, kept);
            if (r.top_logprobs >= 0)
                for (int i = 0; i <= kept; ++i) s.infos.push_back(info_of(model_->verify_sample(i)));
        } else {
            auto nt = model_->step();
            if (!nt) return std::unexpected(nt.error());
            s.round.push_back(*nt);
            s.drafter->update(0, 0);
            count(s, 0, 0);
            if (r.top_logprobs >= 0) s.infos.push_back(info_of(model_->last_sample()));
        }
        return {};
    }

    // One step for all of them; the drafts they have, copies or the draft model's, share its rows (share_rows.h).
    Result<void> step_together(const std::vector<Slot*>& w) {
        nh::Offer offers[nh::kMaxSlots];
        nh::BatchPart parts[nh::kMaxSlots];
        int have[nh::kMaxSlots], ask[nh::kMaxSlots];
        size_t asked = 0, asker[nh::kMaxSlots];
        // In 8 rows more than 4 requests leave too few for drafts to earn a pass of the draft model.
        const bool narrow = setup_.copy_rows <= nh::kMaxRows, model = !narrow || w.size() <= 4;
        for (size_t i = 0; i < w.size(); ++i) {
            Slot& s = *w[i];
            s.kv_ids.push_back(s.round.back());
            have[i] = s.drafter->propose(s.kv_ids, s.r->prediction, room(s, nh::kBatchRows), model, s.draft, s.right);
            if (s.drafter->from_model()) ask[asked] = s.i, asker[asked++] = i;
        }
        if (asked > 0) {
            nh::df::Out out[nh::kMaxSlots];
            if (auto e = model_->draft(std::span<const int>(ask, asked), out); !e) return e;
            for (size_t j = 0; j < asked; ++j) {
                Slot& s = *w[asker[j]];
                have[asker[j]] = s.drafter->take(out[j], room(s, nh::kBatchRows), s.draft, s.right);
            }
        }
        bool copies = false;
        for (size_t i = 0; i < w.size(); ++i) {
            Slot& s = *w[i];
            copies |= have[i] > 0 && !s.drafter->from_model();
            if (have[i] > 0 && s.rule.on()) have[i] = s.rule.admit(std::span<const int32_t>(s.draft, static_cast<size_t>(have[i])));
            offers[i].right = std::span<const float>(s.right, static_cast<size_t>(have[i]));
        }
        const bool all = std::none_of(offers, offers + w.size(), [](const nh::Offer& o) { return o.right.empty(); });
        // The draft model's tokens for 2 and 3 requests are written as fast in up to 8 rows as in more (new code and
        // thinking, A B B A), and there no reply depends on the others.
        const bool exact = narrow || (w.size() <= 3 && !copies);
        nh::share_rows(std::span(offers, w.size()), exact ? nh::kMaxRows : all ? nh::kBatchRows : nh::kMixedRows);
        for (size_t i = 0; i < w.size(); ++i)
            parts[i].slot = w[i]->i, parts[i].drafts = std::span<const int32_t>(w[i]->draft, static_cast<size_t>(offers[i].take));
        const double t = now_ms();
        if (auto e = model_->batch(std::span(parts, w.size())); !e) return e;
        if (step_report_) {
            int rows = 0, got = 0;
            for (const nh::BatchPart& p : std::span(parts, w.size())) rows += 1 + static_cast<int>(p.drafts.size()), got += 1 + p.kept;
            StepSum& q = steps_[{static_cast<int>(w.size()), rows}];
            ++q.n, q.ms += now_ms() - t, q.tokens += got;
        }
        // What the drafts and the pass took of the step's time, in the tokens it would have written in it without them.
        int drafts = 0;
        for (const nh::Offer& o : std::span(offers, w.size())) drafts += o.take;
        const int n = static_cast<int>(w.size());
        const float rate = static_cast<float>(n) / nh::batch_cost(n, 0);
        const float draft_cost = drafts > 0 ? rate * (nh::batch_cost(n, drafts) - nh::batch_cost(n, 0)) / static_cast<float>(drafts) : 0.0f;
        // A request that stops asking saves little of the pass while others go on. So each pays its part of the whole pass
        // only where the drafts of all are not worth it; else all would stop one by one where together they gain.
        float hope = 0.0f, spent = 0.0f;
        for (size_t j = 0; j < asked; ++j) {
            const nh::Offer& o = offers[asker[j]];
            for (int k = 0; k < o.take; ++k) hope += o.right[static_cast<size_t>(k)];
            spent += draft_cost * static_cast<float>(o.take);
        }
        const float pass = asked > 0 ? rate * nh::batch_pass_cost(static_cast<int>(asked)) : 0.0f;
        const float pass_cost = asked < 2 ? pass : hope > spent + pass ? rate * nh::kPassMore : pass / static_cast<float>(asked);
        for (size_t i = 0; i < w.size(); ++i) {
            Slot& s = *w[i];
            const nh::BatchPart& p = parts[i];
            s.logits_row = p.row0 + p.kept;
            s.round.assign(p.drafts.begin(), p.drafts.begin() + p.kept);
            s.round.push_back(model_->batch_sample(s.logits_row).token);
            s.infos.clear();
            if (s.r->top_logprobs >= 0)
                for (int j = 0; j <= p.kept; ++j) s.infos.push_back(info_of(model_->batch_sample(p.row0 + j)));
            s.drafter->update_shared(offers[i].take, p.kept, draft_cost * static_cast<float>(offers[i].take) + pass_cost);
            count(s, offers[i].take, p.kept);
        }
        return {};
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

    void finish(Slot& s) {
        if (s.writing) {
            s.fin.predicted_n = s.fin.decoded_n = s.generated;
            s.fin.predicted_ms = now_ms() - s.t1;
        }
        leave(s, s.r->cache);   // cache_prompt false: nothing goes on from this request
    }

    void finish_error(Slot& s, const Error& e) {
        std::fprintf(stderr, "engine: %s\n", e.message.c_str());
        s.fin.reason = FinishReason::error;
        s.fin.error = "the engine failed (see the server log)";
        if (model_->use(s.i)) (void)model_->reset();
        leave(s, false);
    }

    // The slot is idle again.
    void leave(Slot& s, bool keep) {
        if (!keep) s.kv_ids.clear();
        const std::shared_ptr<Req> r = std::move(s.r);
        s.r = nullptr;
        s.writing = false;
        s.used = ++use_clock_;
        publish_cache();
        r->sink->done(s.fin);
        after_request(s, *r);
    }

    std::unique_ptr<nh::Model> model_;
    nh::Setup setup_;
    std::string memory_json_;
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

    // the launch thread's alone: the slots, and the conversation cache beside what lies in them
    std::vector<Slot> slots_;
    std::vector<Slot*> writers_;    // write_round()'s
    size_t deferred_ = 0;           // the first requests of the queue that wait for another's read (waits_for_read)
    std::vector<Snap> snaps_;
    nh::HostTier host_tier_;
    uint8_t* host_ = nullptr;       // its pinned blocks
    size_t host_block_ = 0;         // bytes of one
    uint64_t use_clock_ = 0;
    CacheStatus counts_{};          // the running totals; publish_cache() adds what is there now

    struct StepSum { int n = 0, tokens = 0; double ms = 0; };
    std::map<std::pair<int, int>, StepSum> steps_;
    const bool step_report_ = std::getenv("NIBBLER_STEP_REPORT") != nullptr;

    std::vector<float> logits_;     // settle()'s
    std::vector<int32_t> window_;
};

}  // namespace

Result<std::unique_ptr<Engine>> Engine::open(const Settings& st) { return NhEngine::create(st); }

}  // namespace fp4
