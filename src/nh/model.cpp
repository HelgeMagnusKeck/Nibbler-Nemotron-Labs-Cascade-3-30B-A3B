// model.cpp - loading and running Nemotron-H (model.h). Load: the shards are mapped, the dense BF16 matrices are
// quantised to R8 by 20 threads (ModelOpt's NVFP4 recipe), the NVFP4 experts repacked to R8; the hottest experts by
// the calibration statistics go to the GPU, the rest to pinned system RAM, one copy each. Run: one CUDA graph per
// token; the cores serve each MoE layer's cold experts while the GPU runs the shared and the hot ones.
#include "src/nh/model.h"

#include <cuda_runtime.h>
#ifdef _WIN32
#include <windows.h>
#else
#include "src/sys/linux.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <functional>
#include <numeric>
#include <sstream>
#include <thread>

#include "src/json/json.h"
#include "src/model/model.h"
#include "src/nh/cpu_moe.h"
#include "src/nh/dflash/dflash.h"
#include "src/nh/kernels.h"
#include "src/nh/machine.h"
#include "src/nh/prefill.h"
#include "src/nh/prefill_run.h"
#include "src/nh/quant.h"
#include "src/nh/routing_counts.h"
#include "src/nh/draft.h"
#include "src/nh/verify.h"
#include "src/nh/rows.h"
#include "src/nh/step.h"

namespace fp4::nh {

constexpr size_t kConvStateBytes = static_cast<size_t>(kMambaLayers) * kMConv * 3 * 4;
constexpr size_t kSsmStateBytes = static_cast<size_t>(kMambaLayers) * kMHeads * kMHeadDim * kMState * 4;

namespace {

Result<void> ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) return fail("{}: {}", what, cudaGetErrorString(e));
    return {};
}
#define CK(x) FP4_TRY(ck((x), #x))

// Runs fn(i) for i in [0, n) on all cores.
void parallel_for(int n, const std::function<void(int)>& fn, int threads = 20) {
    std::atomic<int> next{0};
    std::vector<std::thread> th;
    for (int t = 0; t < threads; ++t)
        th.emplace_back([&] {
            int i;
            while ((i = next.fetch_add(1)) < n) fn(i);
        });
    for (auto& t : th) t.join();
}

#ifdef _WIN32
struct Mapped {
    HANDLE file = INVALID_HANDLE_VALUE, map = nullptr;
    const uint8_t* base = nullptr;
    ~Mapped() {
        if (base) UnmapViewOfFile(base);
        if (map) CloseHandle(map);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    }
};
#else
using Mapped = sys::MappedFile;
#endif

}  // namespace

struct Model::Impl {
    ModelOptions opt;
    LoadReport rep;
    model::TensorIndex index;
    std::vector<std::unique_ptr<Mapped>> maps;

    cudaStream_t stream = nullptr;
    cudaStream_t hstream = nullptr;              // the hint's branch of the decode step
    cudaEvent_t hfork = nullptr, hjoin = nullptr, sfork = nullptr, sjoin = nullptr;
    float *xn_h = nullptr, *rlog_h = nullptr;     // the hint's own xn and router outputs
    cudaGraphExec_t graph = nullptr;
    bool chain = !kHasCorePool;             // steps of 1 to 8 rows as the chains of step.cu, rows.cu (Model::use_chain)
    cudaGraphExec_t vgraph[kVerifyRows + 1] = {};   // verify steps of r rows, captured at first use
    // Several sequences (ModelOptions::slots): conv .. vs, ids and position are those of the slot in use; the graphs
    // above know the slot they were made for and are changed when they run for another (slot_graph).
    int slot_used = 0;                              // -1: none, batch() ran last
    int graph_slot = 0, vgraph_slot[kVerifyRows + 1] = {}, vpgraph_slot[kVerifyRows + 1] = {}, cgraph_slot = 0;
    SlotBatch* slot_batch = nullptr;                // null with one slot
    BatchTab* batch_tab = nullptr;
    float *batch_log = nullptr, *batch_raw = nullptr;   // the slots' waiting tokens (SlotMamba)
    uint32_t* batch_sync = nullptr;
    PrefillCtx slot0;                               // slot 0's ids, states, K and V
    // Model::profile_verify: verify steps from graphs of their own with a clock stamp after every stage
    bool vprof = false;
    cudaGraphExec_t vpgraph[kVerifyRows + 1] = {};
    std::vector<const char*> vstage[kVerifyRows + 1];               // what ends at stamp i of that graph
    uint64_t* vstamps = nullptr;                                    // device [kMaxStamps + kMoeLayers]
    std::vector<std::pair<std::string, double>> vsum[kVerifyRows + 1];   // stage -> ms over all steps
    double vgpu_ms[kVerifyRows + 1] = {}, vhost_ms[kVerifyRows + 1] = {};
    int vsteps[kVerifyRows + 1] = {};
    uint64_t vreads[kVerifyRows + 1] = {};                          // experts read, summed over the MoE layers
    static constexpr int kMaxStamps = 1024;
    // kRowSteps (verify.h): the host's word to a step, the rows kept for the Mamba states, the choices by expert
    VerifyIn* vin = nullptr;                // mapped
    VerifyCtl* vctl = nullptr;
    float *zk = nullptr, *bk = nullptr;     // [Mamba layer][2][kVerifyRows][kMInProj] and [..][kMConv]
    float* v_part = nullptr;                // attn_rows' scratch
    RowItem* v_items = nullptr;
    SplitX xs_a{}, xs_b{}, xs_h{};          // the step's own path, the shared expert's branch, the experts
    cudaGraphExec_t cgraph = nullptr;       // commit()
    bool pending = false;                   // the last step's kept rows are not in the states yet

    // GPU memory: one block for weights, one for work buffers and states
    uint8_t* wblock = nullptr;
    uint64_t wsize = 0, wused = 0;

    using Layer = LayerW;
    Layer layers[kLayers];
    const float* norm_f = nullptr;
    R8 lm_head;

    // routed experts
    CpuExperts* cpu_experts = nullptr;
    uint8_t* expert_host = nullptr;    // pinned
    uint64_t expert_host_bytes = 0;
    R8Dev* hot_up = nullptr;           // device tables
    R8Dev* hot_down = nullptr;
    int16_t* gpu_slot = nullptr;       // device [23][128]
    int n_hot = 0;
    // host copies for the prompt path
    std::vector<R8Dev> hot_up_host, hot_down_host;
    std::vector<int16_t> slot_host;
    std::vector<int16_t> cold_rank_host;
    std::vector<const uint8_t*> cold_host;
    std::vector<float> cold_gs_up, cold_gs_down;
#ifdef FP4_NH_PREFILL
    std::unique_ptr<PrefillRunner> runner;
#endif
    uint8_t* prefill_mem = nullptr;
    uint64_t prefill_bytes = 0;
    float* last_x = nullptr;

    // host mapped
    uint16_t* emb = nullptr;           // pinned BF16 table
    MoeJob* job = nullptr;
    MoeDone* done = nullptr;
    MoeHint* hint = nullptr;
    SampleOut* sout = nullptr;         // the sampler's answer per step: [kMaxRows], one per row of a verify step
    SampleParams* sparams = nullptr;   // device
    std::unique_ptr<CpuMoe> cpu;       // null without `cores`
    std::unique_ptr<DFlash> drafter;   // null without ModelOptions::draft_model
    bool cores = true;                 // some experts are not on the GPU: jobs for the cores, streamed prompts. False
                                       // when all fit (the N1X): no jobs, no waits, no read-ahead, no trades
    void wake_cores() { if (cpu) cpu->wake(); }

    // work and state (device)
    float *x = nullptr, *xn = nullptr, *zx = nullptr, *xbc = nullptr, *ym = nullptr, *ymn = nullptr;
    float *qkvb = nullptr, *attn = nullptr, *part = nullptr, *rlog = nullptr, *shh = nullptr, *sho = nullptr;
    float *hh = nullptr, *yexp = nullptr, *logits = nullptr;
    int logits_row = 0;                // the row of `logits` the last token was chosen from
    uint32_t prompt_draw = 0;          // the sampler's calls before the last one of the last prefill()
    MemoryUse mem;                     // MemoryUse, filled by load()
    int *ids = nullptr, *pos = nullptr, *prompt_end = nullptr;
    uint32_t* counter = nullptr;
    uint32_t* hint_counter = nullptr;
    uint32_t* gpu_n_hist = nullptr;     // [7] MoeSel::gpu_n_hist
    uint32_t* route_counts = nullptr;   // decode's expert choices (MoeSel::route_counts), zeroed at load
    uint8_t* route_trace = nullptr;     // ModelOptions::route_trace: [max_ctx][23][6] experts chosen per position
    int *gpu_list = nullptr, *gpu_n = nullptr;
    uint32_t* sync_mem = nullptr;       // [kStepSyncWords] step.h's StepSync
    float* slog = nullptr;              // [kMambaLayers][kStepLog][kStepLogRow] step.h's log
    float* craw = nullptr;              // [kMambaLayers][kMaxRows][kMConv] the last rows.h step's conv inputs
    uint32_t* rsync_mem = nullptr;      // [kRowSyncWords] rows.h's RowSync
    RowUnit* v_units = nullptr;
    float* gpu_w = nullptr;
    // the adaptive hot set (ModelOptions::adapt_spares, swap_tick)
    int n_spare = 0;
    std::vector<uint8_t*> block;            // VRAM expert blocks by slot: n_hot in use, the rest free
    std::vector<int> spare;                 // free slots
    std::vector<cudaEvent_t> slot_free;     // per slot: recorded on `stream` once the GPU stopped reading it
    std::vector<float> score;               // decayed decode choices per (MoE layer, expert)
    std::vector<float> gs_up_all, gs_down_all;
    std::vector<double> calib;              // calibration counts: cold_rank_host after trades
    std::vector<uint8_t> in_swap;
    uint8_t* route_last = nullptr;          // mapped [kMaxRows][23][6]: the last step's choices
    int route_rows = 0;                     // rows of it the last step wrote (0: none to count)
    cudaStream_t swap_stream = nullptr;
    struct Swap { int a, b, x; int phase; cudaEvent_t ev; const uint8_t* ra; };
    std::vector<Swap> swaps;
    std::vector<cudaEvent_t> ev_pool;
    bool placement_changed = false;
    // The lent tier (ModelOptions::lend): slots [lend0, lend0 + n_lend) are blocks in the prompt path's idle memory,
    // holding copies of experts whose home stays in system RAM (cold_host and the cores' tables keep them), so a
    // prompt drops them without a copy back. Open between prompts.
    int lend0 = 0, n_lend = 0;
    bool lend_open = false;
    std::vector<int> lend_free;             // free lent slots
    std::vector<uint8_t> lent;              // per (MoE layer, expert): in a lent slot
    struct Lend { int a, x; cudaEvent_t ev; };
    std::vector<Lend> lends;                // copies in flight
    std::vector<float> calib_key;           // calibration counts scaled to [0, 1e-3]: ties among equal scores
    int lend_inflight = 16;                 // copies into lent blocks in flight at most
    // verify steps: the rows' choices, the unique GPU experts with their weight per row, their products
    int *v_ids = nullptr, *v_counts = nullptr, *v_list = nullptr, *v_n = nullptr;
    float *v_wts = nullptr, *v_w = nullptr, *v_hh = nullptr, *v_yexp = nullptr;
    float *conv = nullptr, *ssm = nullptr;
    uint16_t *kc = nullptr, *vc = nullptr;
    uint8_t *k8 = nullptr, *v8 = nullptr;   // kv8 (opt.kv8): codes and scales instead of kc, vc
    uint16_t *ks = nullptr, *vs = nullptr;
    // The arrays of the cache with their bytes per position and layer ([layer][max_ctx] each): kv8's codes and scales,
    // or the FP16 rows.
    struct KvPart {
        uint8_t* gpu;
        size_t row;
    };
    std::vector<KvPart> kv_parts() const {
        auto b = [](uint16_t* p) { return reinterpret_cast<uint8_t*>(p); };
        if (opt.kv8) return {{k8, kKVDim}, {v8, kKVDim}, {b(ks), kKVDim / 64 * 2}, {b(vs), kKVDim / 64 * 2}};
        return {{b(kc), kKVDim * 2}, {b(vc), kKVDim * 2}};
    }
    int position = 0;

    // attention layer s's cache
    KvLayer kv_layer(int s) const {
        const size_t o = static_cast<size_t>(s) * opt.max_ctx;
        KvLayer kv;
        if (k8) {
            kv.k8 = k8 + o * kKVDim;
            kv.v8 = v8 + o * kKVDim;
            kv.ks = ks + o * 4;
            kv.vs = vs + o * 4;
        } else {
            kv.k = kc + o * kKVDim;
            kv.v = vc + o * kKVDim;
        }
        return kv;
    }

    ~Impl() {
        if (cpu) cpu->stop();
        if (swap_stream) {
            cudaStreamSynchronize(swap_stream);
            cudaStreamDestroy(swap_stream);
        }
        for (auto e : slot_free) cudaEventDestroy(e);
        for (auto e : ev_pool) cudaEventDestroy(e);
        for (auto& w : swaps) cudaEventDestroy(w.ev);
        if (graph) cudaGraphExecDestroy(graph);
        for (auto g : vgraph)
            if (g) cudaGraphExecDestroy(g);
        if (cgraph) cudaGraphExecDestroy(cgraph);
        if constexpr (kRowSteps) delete slot_batch;
        for (auto g : vpgraph)
            if (g) cudaGraphExecDestroy(g);
        if (vstamps) cudaFree(vstamps);
        if (stream) cudaStreamDestroy(stream);
        if (hstream) cudaStreamDestroy(hstream);
        if (hfork) cudaEventDestroy(hfork);
        if (hjoin) cudaEventDestroy(hjoin);
        if (sfork) cudaEventDestroy(sfork);
        if (sjoin) cudaEventDestroy(sjoin);
        delete cpu_experts;
    }

    const uint8_t* tensor(const char* name, model::DType dt, std::initializer_list<int64_t> shape) {
        const auto* t = index.find(name);
        if (!t || t->dtype != dt || t->ndim != shape.size()) return nullptr;
        int i = 0;
        for (const int64_t s : shape)
            if (t->shape[i++] != s) return nullptr;
        return maps[t->file]->base + t->offset;
    }

    // The adaptive hot set, between steps (the last one finished: no job for the cores in flight). Counts the last
    // step's choices, moves trades along and starts new ones. Cold expert a for hot expert b through free slot x:
    // phase 1 copies a's RAM block into x; once it is there, a is the GPU's (host tables now, the device tables by a
    // kernel ahead of the next step) and b's block is copied into the RAM a left; once that is there, b is the
    // cores' and its slot is free as soon as `stream` passed the table change. Each expert has one place throughout
    // but for the copy in flight.
    void swap_tick() {
        if (n_spare == 0) return;
        const float d = std::exp2(-1.0f / opt.adapt_half_life);
        for (int r = 0; r < route_rows; ++r) {
            for (float& v : score) v *= d;
            const uint8_t* c = route_last + static_cast<size_t>(r) * kMoeLayers * kTopK;
            for (int l = 0; l < kMoeLayers; ++l)
                for (int k = 0; k < kTopK; ++k) score[l * kExperts + c[l * kTopK + k]] += 1.0f;
        }
        route_rows = 0;
        for (size_t i = 0; i < swaps.size();) {
            Swap& w = swaps[i];
            if (cudaEventQuery(w.ev) != cudaSuccess) {
                ++i;
                continue;
            }
            if (w.phase == 1) {   // a is in slot x: the GPU's from the next step on
                const int a = w.a, sx = w.x;
                const int was = slot_host[a];
                uint8_t* bx = block[sx];
                const R8Dev u{bx, bx + r8_nib_bytes(kInter, kHidden), gs_up_all[a]};
                const R8Dev dn{bx + kExpertUpBytes, bx + kExpertUpBytes + r8_nib_bytes(kHidden, kInter), gs_down_all[a]};
                hot_up_host[sx] = u;
                hot_down_host[sx] = dn;
                slot_host[a] = static_cast<int16_t>(sx);
                cold_host[a] = nullptr;
                cpu_experts->e[a / kExperts][a % kExperts] = {};
                set_expert_place(gpu_slot, hot_up, hot_down, a, sx, u, dn, stream);
                if (lent[a]) {   // it came from the lent tier: that block is free once the GPU stopped reading it
                    lent[a] = 0;
                    cudaEventRecord(slot_free[was], stream);
                    lend_free.push_back(was);
                }
                cudaEventRecord(w.ev, stream);
                cudaStreamWaitEvent(swap_stream, w.ev, 0);
                cudaMemcpyAsync(const_cast<uint8_t*>(w.ra), block[slot_host[w.b]], kExpertBytes, cudaMemcpyDeviceToHost,
                                swap_stream);
                cudaEventRecord(w.ev, swap_stream);
                w.phase = 3;
                placement_changed = true;
                ++i;
            } else {              // b's block is in the RAM a left: the cores' from the next step on
                const int b = w.b, sb = slot_host[b];
                uint8_t* ra = const_cast<uint8_t*>(w.ra);
                slot_host[b] = -1;
                cold_host[b] = ra;
                cold_gs_up[b] = gs_up_all[b];
                cold_gs_down[b] = gs_down_all[b];
                cpu_experts->e[b / kExperts][b % kExperts] = {
                    R8{ra, ra + r8_nib_bytes(kInter, kHidden), gs_up_all[b], kInter, kHidden},
                    R8{ra + kExpertUpBytes, ra + kExpertUpBytes + r8_nib_bytes(kHidden, kInter), gs_down_all[b], kHidden, kInter}};
                set_expert_place(gpu_slot, hot_up, hot_down, b, -1, R8Dev{}, R8Dev{}, stream);
                cudaEventRecord(slot_free[sb], stream);
                spare.push_back(sb);
                in_swap[w.a] = in_swap[b] = 0;
                ev_pool.push_back(w.ev);
                swaps[i] = swaps.back();
                swaps.pop_back();
                ++rep.swaps;
                placement_changed = true;
            }
        }
        while (!spare.empty()) {   // the best cold expert for the weakest hot one
            int a = -1, b = -1;
            float sa = -1.0f, sbv = 3.4e38f;
            for (int li = 0; li < kMoeLayers * kExperts; ++li) {
                if (in_swap[li]) continue;
                if (slot_host[li] < 0 || lent[li]) {   // a lent expert's home is still its RAM block
                    if (score[li] > sa) sa = score[li], a = li;
                } else if (score[li] < sbv) {
                    sbv = score[li], b = li;
                }
            }
            if (a < 0 || b < 0 || sa <= sbv + opt.adapt_margin) break;
            const int sx = spare.back();
            spare.pop_back();
            cudaEvent_t ev;
            if (ev_pool.empty()) cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
            else ev = ev_pool.back(), ev_pool.pop_back();
            cudaStreamWaitEvent(swap_stream, slot_free[sx], 0);
            cudaMemcpyAsync(block[sx], cold_host[a], kExpertBytes, cudaMemcpyHostToDevice, swap_stream);
            cudaEventRecord(ev, swap_stream);
            in_swap[a] = in_swap[b] = 1;
            swaps.push_back({a, b, sx, 1, ev, cold_host[a]});
        }
        lend_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);   // the cores read the tables after the next job word
    }

    // The lent tier, between steps: copies that arrived become the GPU's, and free lent blocks take the best experts
    // the GPU does not hold (by score, calibration breaking ties: after a start every score is 0). A lent expert leaves
    // when a trade makes it one of the GPU's own (swap_tick; its block is then refilled) or a prompt drops the tier.
    // Also trading the weakest lent expert for a better cold one as the scores move (up to 2 a step, one copy each, no
    // copy back) made decode no faster: ~4 copies a token over PCIe slow the cores (AGENTS.md, 2026-12-23).
    void lend_tick() {
        if (n_lend == 0) return;
        for (size_t i = 0; i < lends.size();) {
            Lend& w = lends[i];
            if (cudaEventQuery(w.ev) != cudaSuccess) {
                ++i;
                continue;
            }
            uint8_t* bx = block[w.x];
            const R8Dev u{bx, bx + r8_nib_bytes(kInter, kHidden), gs_up_all[w.a]};
            const R8Dev dn{bx + kExpertUpBytes, bx + kExpertUpBytes + r8_nib_bytes(kHidden, kInter), gs_down_all[w.a]};
            hot_up_host[w.x] = u;
            hot_down_host[w.x] = dn;
            slot_host[w.a] = static_cast<int16_t>(w.x);
            lent[w.a] = 1;
            in_swap[w.a] = 0;
            set_expert_place(gpu_slot, hot_up, hot_down, w.a, w.x, u, dn, stream);
            ++rep.lends;
            ev_pool.push_back(w.ev);
            lends[i] = lends.back();
            lends.pop_back();
        }
        if (!lend_open || lend_free.empty() || static_cast<int>(lends.size()) >= lend_inflight) return;
        cold_order.clear();
        for (int li = 0; li < kMoeLayers * kExperts; ++li)
            if (!in_swap[li] && slot_host[li] < 0) cold_order.push_back({score[li] + calib_key[li], li});
        const size_t want = std::min(lend_free.size(), static_cast<size_t>(lend_inflight) - lends.size());
        const size_t nc = std::min(cold_order.size(), want);
        std::partial_sort(cold_order.begin(), cold_order.begin() + nc, cold_order.end(),
                          [](const auto& p, const auto& q) { return p.first > q.first; });
        for (size_t ci = 0; ci < nc; ++ci) {
            const int a = cold_order[ci].second;
            const int sl = lend_free.back();
            lend_free.pop_back();
            cudaEvent_t ev;
            if (ev_pool.empty()) cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
            else ev = ev_pool.back(), ev_pool.pop_back();
            cudaStreamWaitEvent(swap_stream, slot_free[sl], 0);
            cudaMemcpyAsync(block[sl], cold_host[a], kExpertBytes, cudaMemcpyHostToDevice, swap_stream);
            cudaEventRecord(ev, swap_stream);
            in_swap[a] = 1;
            lends.push_back({a, sl, ev});
        }
    }
    std::vector<std::pair<float, int>> cold_order;

    // Before a prompt runs through the prompt path's memory: every lent expert is the cores' again, and the prompt
    // path's stream waits for the copies in flight into that memory (cancelled).
    void drop_lent() {
        if (n_lend == 0) return;
        lend_open = false;
        if (!lends.empty()) {   // (trades in flight copy between RAM and the spares: not into this memory)
            cudaEvent_t e;
            if (ev_pool.empty()) cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
            else e = ev_pool.back(), ev_pool.pop_back();
            cudaEventRecord(e, swap_stream);
            cudaStreamWaitEvent(stream, e, 0);
            ev_pool.push_back(e);   // the wait took the event's state as it is now
            for (const Lend& w : lends) {
                in_swap[w.a] = 0;
                lend_free.push_back(w.x);
                ev_pool.push_back(w.ev);
            }
            lends.clear();
        }
        for (int li = 0; li < kMoeLayers * kExperts; ++li) {
            if (!lent[li]) continue;
            const int sl = slot_host[li];
            slot_host[li] = -1;
            lent[li] = 0;
            set_expert_place(gpu_slot, hot_up, hot_down, li, -1, R8Dev{}, R8Dev{}, stream);
            cudaEventRecord(slot_free[sl], stream);
            lend_free.push_back(sl);
            placement_changed = true;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    // After trades: each layer's cold experts ranked again by calibration count (the prompt path's cores' share).
    void refresh_cold_rank() {
        if (!placement_changed) return;
        placement_changed = false;
        for (int l = 0; l < kMoeLayers; ++l) {
            std::vector<std::pair<double, int>> cl;
            for (int e = 0; e < kExperts; ++e) {
                cold_rank_host[l * kExperts + e] = -1;
                if (slot_host[l * kExperts + e] < 0) cl.push_back({calib[l * kExperts + e], e});
            }
            std::stable_sort(cl.begin(), cl.end(), [](const auto& p, const auto& q) { return p.first > q.first; });
            for (size_t r = 0; r < cl.size(); ++r) cold_rank_host[l * kExperts + cl[r].second] = static_cast<int16_t>(r);
        }
    }

    uint8_t* walloc(uint64_t bytes) {
        bytes = (bytes + 255) & ~uint64_t(255);
        if (wused + bytes > wsize) return nullptr;
        uint8_t* p = wblock + wused;
        wused += bytes;
        return p;
    }

    Result<void> map_files() {
        for (const auto& f : index.files()) {
            auto m = std::make_unique<Mapped>();
#ifdef _WIN32
            m->file = CreateFileW(f.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                  FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
            if (m->file == INVALID_HANDLE_VALUE) return fail("cannot open {}", f.string());
            m->map = CreateFileMappingW(m->file, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (!m->map) return fail("cannot map {}", f.string());
            m->base = static_cast<const uint8_t*>(MapViewOfFile(m->map, FILE_MAP_READ, 0, 0, 0));
            if (!m->base) return fail("cannot view {}", f.string());
#else
            if (!m->open(f)) return fail("cannot open or map {}: {}", f.string(), std::strerror(errno));
#endif
            maps.push_back(std::move(m));
        }
        return {};
    }

    // BF16 [n][k] (one or several tensors stacked by rows) -> R8 on the GPU.
    Result<R8> dense(std::initializer_list<std::pair<const char*, int>> parts, int k, uint8_t* staging) {
        int n = 0;
        std::vector<const uint16_t*> src;
        std::vector<int> rows;
        for (const auto& [name, r] : parts) {
            const auto* p = reinterpret_cast<const uint16_t*>(tensor(name, model::DType::bf16, {r, k}));
            if (!p) return fail("tensor {} missing or not BF16 [{}, {}]", name, r, k);
            src.push_back(p);
            rows.push_back(r);
            n += r;
        }
        float amax = 0;
        {
            std::vector<float> m(64, 0.0f);
            const int64_t total = static_cast<int64_t>(n) * k;
            parallel_for(64, [&](int i) {
                // the stacked parts as one row range
                const int64_t lo = total * i / 64, hi = total * (i + 1) / 64;
                int64_t off = 0;
                float mm = 0;
                for (size_t pi = 0; pi < src.size(); ++pi) {
                    const int64_t cnt = static_cast<int64_t>(rows[pi]) * k;
                    const int64_t a = std::max(lo, off), b = std::min(hi, off + cnt);
#ifndef _WIN32
                    if (a < b) sys::read_in(src[pi] + (a - off), static_cast<size_t>(b - a) * 2);
#endif
                    if (a < b) mm = std::max(mm, bf16_absmax(src[pi] + (a - off), b - a));
                    off += cnt;
                }
                m[i] = mm;
            });
            for (float v : m) amax = std::max(amax, v);
        }
        const float gs = nvfp4_gscale(amax);
        // quantise into the pinned staging buffer: stacked parts written at their row offset
        uint8_t* snib = staging;
        uint8_t* sscl = staging + r8_nib_bytes(n, k);
        const int groups = n / 8;
        const int chunk = 16;   // row groups per work item
        parallel_for((groups + chunk - 1) / chunk, [&](int i) {
            const int g0 = i * chunk, g1 = std::min(groups, g0 + chunk);
            int base = 0;
            for (size_t pi = 0; pi < src.size(); ++pi) {
                const int r0 = std::max(g0 * 8, base), r1 = std::min(g1 * 8, base + rows[pi]);
                if (r0 < r1) {
                    // rows [r0, r1) of the stack = rows [r0 - base, r1 - base) of part pi; R8 output is by stack row
                    const int64_t gofs = static_cast<int64_t>(base / 8);
                    quant_bf16_r8(src[pi], rows[pi], k, gs, r0 - base, r1 - base,
                                  snib + gofs * (k / 16) * kR8Block, sscl + gofs * (k / 16) * kR8Scales);
                }
                base += rows[pi];
            }
        });
        R8 m;
        m.n = n;
        m.k = k;
        m.gscale = gs;
        uint8_t* d = walloc(r8_bytes(n, k));
        if (!d) return fail("out of GPU memory for a {}x{} matrix", n, k);
        CK(cudaMemcpy(d, staging, r8_bytes(n, k), cudaMemcpyHostToDevice));
        m.nib = d;
        m.scl = d + r8_nib_bytes(n, k);
        rep.gpu_bytes += r8_bytes(n, k);
        return m;
    }

    // BF16 or F32 vector -> fp32 on the GPU.
    Result<const float*> vec(const char* name, int64_t count, bool neg_exp = false) {
        const auto* t = index.find(name);
        if (!t) return fail("tensor {} missing", name);
        if (t->elements() != count) return fail("tensor {} has {} values, expected {}", name, t->elements(), count);
        std::vector<float> h(static_cast<size_t>(count));
        const uint8_t* p = maps[t->file]->base + t->offset;
        if (t->dtype == model::DType::bf16) {
            for (int64_t i = 0; i < count; ++i) h[i] = bf16_to_f32(reinterpret_cast<const uint16_t*>(p)[i]);
        } else if (t->dtype == model::DType::f32) {
            std::memcpy(h.data(), p, count * 4);
        } else {
            return fail("tensor {} is neither BF16 nor F32", name);
        }
        if (neg_exp)
            for (auto& v : h) v = -std::exp(v);
        float* d = reinterpret_cast<float*>(walloc(count * 4));
        if (!d) return fail("out of GPU memory for {}", name);
        CK(cudaMemcpy(d, h.data(), count * 4, cudaMemcpyHostToDevice));
        rep.gpu_bytes += count * 4;
        return d;
    }

    // A BF16 tensor as it is (the router: fp32 would read twice the bytes for the same values).
    Result<const uint16_t*> vec16(const char* name, int64_t count) {
        const auto* t = index.find(name);
        if (!t) return fail("tensor {} missing", name);
        if (t->elements() != count || t->dtype != model::DType::bf16) return fail("tensor {} is not BF16 x {}", name, count);
        auto* d = reinterpret_cast<uint16_t*>(walloc(count * 2));
        if (!d) return fail("out of GPU memory for {}", name);
        CK(cudaMemcpy(d, maps[t->file]->base + t->offset, count * 2, cudaMemcpyHostToDevice));
        rep.gpu_bytes += count * 2;
        return d;
    }

    // routing_stats.json (tools/ref): {"counts": [23 lists of 128 numbers]}, MoE layers in model order.
    Result<std::vector<std::vector<double>>> read_stats() {
        std::vector<std::vector<double>> counts(kMoeLayers, std::vector<double>(kExperts, 0.0));
        if (opt.routing_stats.empty()) {   // the counts compiled in (routing_counts.h)
            for (int l = 0; l < kMoeLayers; ++l)
                for (int e = 0; e < kExperts; ++e) counts[l][e] = kRoutingCounts[l][e];
            return counts;
        }
        std::ifstream f(opt.routing_stats, std::ios::binary);
        if (!f) return fail("cannot read {}", opt.routing_stats.string());
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string text = ss.str();
        json::Document doc;
        if (!doc.parse(text, {.max_depth = 64, .max_nodes = 1u << 22})) return fail("{} is not JSON", opt.routing_stats.string());
        const json::Value& c = doc.root()["counts"];
        if (c.size() != kMoeLayers) return fail("{}: \"counts\" is not a list of {} layers", opt.routing_stats.string(), kMoeLayers);
        for (int l = 0; l < kMoeLayers; ++l) {
            const json::Value& row = c[static_cast<size_t>(l)];
            if (row.size() != kExperts) return fail("{}: layer {} has not {} counts", opt.routing_stats.string(), l, kExperts);
            for (int e = 0; e < kExperts; ++e) counts[l][e] = row[static_cast<size_t>(e)].as_double();
        }
        return counts;
    }

    // plan_free: only work out `mem` for a GPU with that many bytes free (Model::plan), up to the point where the first
    // memory would be taken; what would refuse the load is then in mem.error.
    Result<void> load(const uint64_t* plan_free = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        opt.slots = kRowSteps ? std::clamp(opt.slots, 1, kMaxSlots) : 1;
        auto idx = model::TensorIndex::open(opt.dir);
        if (!idx) return fail_with("reading the checkpoint", idx.error());
        index = std::move(*idx);
        size_t free_b = plan_free ? static_cast<size_t>(*plan_free) : 0, total_b = 0;
        if (!plan_free) {
            FP4_TRY(map_files());
            CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost));
            CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            CK(cudaStreamCreateWithFlags(&hstream, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&hfork, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&hjoin, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&sfork, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&sjoin, cudaEventDisableTiming));
        }
        if (!opt.draft_model.empty()) {   // before the experts share out what is free
            mem.drafter = DFlash::gpu_bytes(opt.slots), mem.drafter_pinned = DFlash::host_bytes();
            free_b -= std::min<size_t>(free_b, mem.drafter);
            if (!plan_free) {
                auto d = DFlash::load(opt.draft_model, stream, opt.slots);
                if (!d) return fail_with("the draft model", d.error());
                drafter = std::move(*d);
            }
        }
        if (!plan_free) CK(cudaMemGetInfo(&free_b, &total_b));
#if !defined(_WIN32) && defined(NIBBLER_N1X)
        // The DGX Spark's one memory: CUDA's figure is said to leave out what lies idle in the page cache (the checkpoint
        // itself, a download), which the kernel gives back to whoever asks; its own figure counts it as free.
        if (!plan_free && !sys::under_wsl()) free_b = std::max<size_t>(free_b, sys::ram_available());
#endif
        const uint64_t reserve = static_cast<uint64_t>(opt.reserve_mib) << 20;
        if (free_b < reserve + (uint64_t(2) << 30)) {
            mem.error = std::format("only {} MiB free on the GPU", free_b >> 20);
            if (!plan_free) return fail("{}", mem.error);
        }

        // work buffers and states first (their sizes are known)
        const int ms = attn_max_splits(opt.max_ctx);
        struct Buf { void** p; uint64_t bytes; };
        const uint64_t slots = static_cast<uint64_t>(opt.slots), kv_pos = slots * kAttnLayers * opt.max_ctx;
        std::vector<Buf> bufs = {
            {reinterpret_cast<void**>(&x), kVerifyRows * kHidden * 4ull},
            {reinterpret_cast<void**>(&xn), kVerifyRows * kHidden * 4ull},
            {reinterpret_cast<void**>(&zx), kMaxRows * kMInProj * 4ull},
            {reinterpret_cast<void**>(&xbc), kMaxRows * kMConv * 4ull},
            {reinterpret_cast<void**>(&ym), kVerifyRows * kMInner * 4ull},
            {reinterpret_cast<void**>(&ymn), kVerifyRows * kMInner * 4ull},
            {reinterpret_cast<void**>(&qkvb), kVerifyRows * kQKV * 4ull},
            {reinterpret_cast<void**>(&attn), kVerifyRows * kQDim * 4ull},
            {reinterpret_cast<void**>(&part), kMaxRows * 2ull * ms * 16 * 130 * 4},
            {reinterpret_cast<void**>(&rlog), kVerifyRows * kExperts * 4ull},
            {reinterpret_cast<void**>(&xn_h), kHidden * 4ull},
            {reinterpret_cast<void**>(&rlog_h), kExperts * 4ull},
            {reinterpret_cast<void**>(&shh), kVerifyRows * kSharedInter * 4ull},
            {reinterpret_cast<void**>(&sho), kVerifyRows * kHidden * 4ull},
            {reinterpret_cast<void**>(&hh), kTopK * kInter * 4ull},
            {reinterpret_cast<void**>(&yexp), kTopK * kHidden * 4ull},
            {reinterpret_cast<void**>(&logits), kVerifyRows * static_cast<uint64_t>(kVocab) * 4},
            {reinterpret_cast<void**>(&ids), slots * id_stride() * 4},
            {reinterpret_cast<void**>(&pos), 256},
            {reinterpret_cast<void**>(&prompt_end), 256},
            {reinterpret_cast<void**>(&counter), 256},
            {reinterpret_cast<void**>(&hint_counter), 256},
            {reinterpret_cast<void**>(&gpu_n_hist), 256},
            {reinterpret_cast<void**>(&route_counts), kMoeLayers * kExperts * 4ull},
            {reinterpret_cast<void**>(&route_trace), static_cast<uint64_t>(opt.route_trace) * opt.max_ctx * kMoeLayers * kTopK},
            {reinterpret_cast<void**>(&sparams), 256},
            {reinterpret_cast<void**>(&gpu_list), 256},
            {reinterpret_cast<void**>(&sync_mem), kStepSyncWords * 4ull},
            {reinterpret_cast<void**>(&slog), kHasCorePool ? 0 : kMambaLayers * kStepLog * kStepLogRow * 4ull},
            {reinterpret_cast<void**>(&craw), kHasCorePool ? 0 : kMambaLayers * kMaxRows * kMConv * 4ull},
            {reinterpret_cast<void**>(&rsync_mem), kHasCorePool ? 0 : kRowSyncWords * 4ull},
            {reinterpret_cast<void**>(&v_units), kHasCorePool ? 0 : kMaxRows * kTopK * sizeof(RowUnit)},
            {reinterpret_cast<void**>(&gpu_n), 256},
            {reinterpret_cast<void**>(&gpu_w), 256},
            {reinterpret_cast<void**>(&v_ids), kVerifyRows * kTopK * 4ull},
            {reinterpret_cast<void**>(&v_wts), kVerifyRows * kTopK * 4ull},
            {reinterpret_cast<void**>(&v_counts), kExperts * 4ull},
            {reinterpret_cast<void**>(&v_n), 256},
            {reinterpret_cast<void**>(&conv), slots * kConvStateBytes},
            {reinterpret_cast<void**>(&ssm), slots * kSsmStateBytes},
        };
        if (slots > 1) {
            bufs.push_back({reinterpret_cast<void**>(&batch_tab), sizeof(BatchTab)});
            bufs.push_back({reinterpret_cast<void**>(&batch_sync), kRowSyncWords * 4ull});
            bufs.push_back({reinterpret_cast<void**>(&batch_log), kMambaLayers * slots * kStepLog * kStepLogRow * 4});
            bufs.push_back({reinterpret_cast<void**>(&batch_raw), kMambaLayers * slots * kMaxRows * kMConv * 4});
        }
        if constexpr (kRowSteps) {
            const uint64_t vr = kVerifyRows;
            bufs.push_back({reinterpret_cast<void**>(&vctl), 256});
            bufs.push_back({reinterpret_cast<void**>(&v_part), attn_rows_part(kVerifyRows)});
            bufs.push_back({reinterpret_cast<void**>(&zk), kMambaLayers * 2 * vr * kMInProj * 4});
            bufs.push_back({reinterpret_cast<void**>(&bk), kMambaLayers * 2 * vr * kMConv * 4});
            bufs.push_back({reinterpret_cast<void**>(&xs_h.x), vr * kTopK * kInter * 4});
            bufs.push_back({reinterpret_cast<void**>(&xs_h.inv), vr * kTopK * 4});
            for (SplitX* b : {&xs_a, &xs_b}) {
                bufs.push_back({reinterpret_cast<void**>(&b->x), vr * kMInner * 4});
                bufs.push_back({reinterpret_cast<void**>(&b->inv), vr * 4});
            }
            bufs.push_back({reinterpret_cast<void**>(&v_items), moe_items_max(kVerifyRows) * sizeof(RowItem)});
            bufs.push_back({reinterpret_cast<void**>(&v_hh), vr * kTopK * kInter * 4});
            bufs.push_back({reinterpret_cast<void**>(&v_yexp), vr * kTopK * kHidden * 4});
        } else {
            bufs.push_back({reinterpret_cast<void**>(&v_list), kMaxRows * kTopK * 4ull});
            bufs.push_back({reinterpret_cast<void**>(&v_w), kMaxRows * kTopK * 2 * 4ull});
            bufs.push_back({reinterpret_cast<void**>(&v_hh), static_cast<uint64_t>(kMaxRows) * kTopK * kMaxRows * kInter * 4});
            bufs.push_back({reinterpret_cast<void**>(&v_yexp), static_cast<uint64_t>(kMaxRows) * kTopK * kMaxRows * kHidden * 4});
        }
        const size_t kv_from = bufs.size();
        if (opt.kv8) {
            bufs.push_back({reinterpret_cast<void**>(&k8), kv_pos * kKVDim});
            bufs.push_back({reinterpret_cast<void**>(&v8), kv_pos * kKVDim});
            bufs.push_back({reinterpret_cast<void**>(&ks), kv_pos * 4 * 2});
            bufs.push_back({reinterpret_cast<void**>(&vs), kv_pos * 4 * 2});
        } else {
            bufs.push_back({reinterpret_cast<void**>(&kc), kv_pos * kKVDim * 2});
            bufs.push_back({reinterpret_cast<void**>(&vc), kv_pos * kKVDim * 2});
        }
        uint64_t work = 0;
        for (size_t i = 0; i < bufs.size(); ++i) {
            work += (bufs[i].bytes + 255) & ~uint64_t(255);
            if (i >= kv_from) mem.kv += (bufs[i].bytes + 255) & ~uint64_t(255);
        }

        // the dense weights' size
        uint64_t dense_bytes = 0;
        dense_bytes += kMambaLayers * (r8_bytes(kMInProj, kHidden) + r8_bytes(kHidden, kMInner));
        dense_bytes += kAttnLayers * (r8_bytes(kQKV, kHidden) + r8_bytes(kHidden, kQDim));
        dense_bytes += kMoeLayers * (r8_bytes(kSharedInter, kHidden) + r8_bytes(kHidden, kSharedInter));
        dense_bytes += r8_bytes(kVocab, kHidden);
        uint64_t small = static_cast<uint64_t>(kLayers) * kHidden * 4 + kHidden * 4;
        small += kMambaLayers * (kMConv * 5ull + kMHeads * 3ull + kMInner) * 4;
        small += kMoeLayers * (kExperts * kHidden * 2ull + kExperts * 4ull);   // router BF16, bias fp32
        small += 64 * 256 * 8;   // alignment slack

        std::vector<std::pair<uint64_t, uint64_t>> lend_ranges;   // the prompt path's idle memory (offset, bytes)
#ifdef FP4_NH_PREFILL
        if (opt.prefill_rows > 0) {
            PrefillRunner::Sizes psz;
            psz.max_rows = std::min(opt.prefill_rows, opt.max_ctx);   // no chunk is longer than the context
            psz.slots = opt.prefill_slots;
            if (const char* v = std::getenv("NIBBLER_PREFILL_SLOTS")) psz.slots = std::atoi(v);   // A B runs
            psz.f16_sums = opt.prompt_f16_sums;
            psz.f8 = opt.prompt_f8;
            psz.moe4 = opt.prompt_moe4;
            psz.attn4 = opt.prompt_attn4;
            psz.pv16 = opt.prompt_pv16;
            psz.kv8 = opt.kv8;
            psz.k8 = opt.prompt_k8;
            psz.max_batch_rows = opt.prefill_batch_rows;
            if (opt.prefill_sub_rows > 0) psz.sub_rows = opt.prefill_sub_rows;
            psz.cpu_max_rows = opt.prefill_cpu_rows;
            prefill_bytes = PrefillRunner::bytes_needed(psz, opt.max_ctx) + 4096;
            mem.buffers = PrefillRunner::pinned_bytes(psz, kHasCorePool);
            // the lent tier needs the verify graphs: the prompt path's own verify step uses all of its memory
            const bool state_copy = static_cast<uint64_t>(psz.slots) * kExpertBytes >= kConvStateBytes + kSsmStateBytes;
            if (opt.lend && opt.verify_graph && state_copy && opt.adapt_spares > 0)
                lend_ranges = PrefillRunner::idle_ranges(psz, opt.max_ctx);
        }
#endif
        const uint64_t fixed = work + dense_bytes + small + kMoeLayers * kExperts * 2 + 2 * kMoeLayers * kExperts * sizeof(R8Dev) +
                               ((prefill_bytes + 255) & ~uint64_t(255));
        int64_t budget = opt.expert_budget_mib >= 0 ? (opt.expert_budget_mib << 20)
                                                    : static_cast<int64_t>(free_b) - static_cast<int64_t>(reserve + fixed);
        budget = std::max<int64_t>(0, std::min<int64_t>(budget, static_cast<int64_t>(free_b) - static_cast<int64_t>(reserve + fixed)));

        // which experts the GPU holds: by calibration count, all layers together
        auto stats = read_stats();
        if (!stats) return std::unexpected(stats.error());
        calib.resize(kMoeLayers * kExperts);
        for (int l = 0; l < kMoeLayers; ++l)
            for (int e = 0; e < kExperts; ++e) calib[l * kExperts + e] = (*stats)[l][e];
        std::vector<std::pair<double, int>> order;   // (count, moe * 128 + e)
        double total_choices = 0;
        for (int l = 0; l < kMoeLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                order.push_back({(*stats)[l][e], l * kExperts + e});
                total_choices += (*stats)[l][e];
            }
        std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        int can_hold0 = static_cast<int>(budget / static_cast<int64_t>(kExpertBytes + 512));
        cores = kHasCorePool || can_hold0 < kMoeLayers * kExperts;   // the pool's kernels take a job for granted (kernels.cu)
        if constexpr (!kHasCorePool) {
            if (cores) {
#ifdef _WIN32
                mem.error = std::format("the GPU has room for {} of the {} routed experts ({} MiB free): this build needs "
                                        "all of them there. Raise the GPU's share of the memory (NVIDIA app), close "
                                        "programs that use the GPU, or take a smaller --ctx",
                                        can_hold0, kMoeLayers * kExperts, free_b >> 20);
#else
                mem.error = std::format("the GPU has room for {} of the {} routed experts ({} MiB free): this build needs "
                                        "all of them there. Close programs that hold much memory (on the DGX Spark the GPU "
                                        "and the programs share it), or take a smaller --ctx",
                                        can_hold0, kMoeLayers * kExperts, free_b >> 20);
#endif
                if (!plan_free) return fail("{}", mem.error);
                can_hold0 = kMoeLayers * kExperts;   // the plan goes on with what it would take
                cores = false;
            }
        }
        n_spare = cores && can_hold0 > 2 * opt.adapt_spares ? std::max(0, opt.adapt_spares) : 0;
        const int can_hold = can_hold0 - n_spare;
        std::vector<int16_t> slot(kMoeLayers * kExperts, -1);
        double hot_choices = 0;
        // without statistics the GPU still holds what fits, in index order
        for (int i = 0; i < std::min<int>(can_hold, static_cast<int>(order.size())); ++i) {
                if (cores && total_choices > 0 && order[i].first <= 0) break;
                slot[order[i].second] = static_cast<int16_t>(n_hot++);
                hot_choices += order[i].first;
            }
        // the lent tier's blocks: as many as the prompt path's idle ranges hold, slots after the spares
        std::vector<uint64_t> lend_at;
        if (n_spare > 0) {
            constexpr uint64_t kBlk = (kExpertBytes + 512 + 255) & ~uint64_t(255);
            for (const auto& [o, b] : lend_ranges)
                for (uint64_t at = 0; at + kBlk <= b; at += kBlk) lend_at.push_back(o + at);
            lend0 = n_hot + n_spare;
            n_lend = std::min(static_cast<int>(lend_at.size()), kMoeLayers * kExperts - lend0);
            if (const char* v = std::getenv("NIBBLER_LEND"))   // A B runs: at most this many lent blocks
                n_lend = std::clamp(std::atoi(v), 0, n_lend);
        }
        rep.lent_slots = n_lend;
        // each layer's cold experts ranked by calibration count (0: chosen most): a prompt chunk streams the first
        // ones and hands the rest to the cores (prefill_run.h)
        cold_rank_host.assign(kMoeLayers * kExperts, -1);
        for (int l = 0; l < kMoeLayers; ++l) {
            std::vector<std::pair<double, int>> cl;
            for (int e = 0; e < kExperts; ++e)
                if (slot[l * kExperts + e] < 0) cl.push_back({(*stats)[l][e], e});
            std::stable_sort(cl.begin(), cl.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (size_t r = 0; r < cl.size(); ++r) cold_rank_host[l * kExperts + cl[r].second] = static_cast<int16_t>(r);
        }
        rep.hot_experts = n_hot;
        rep.cold_experts = kMoeLayers * kExperts - n_hot;
        rep.hot_share = total_choices > 0 ? hot_choices / total_choices : 0.0;

        constexpr uint64_t kBlock = (kExpertBytes + 512 + 255) & ~uint64_t(255);
        wsize = fixed + static_cast<uint64_t>(n_hot + n_spare) * kBlock;
        mem.experts = static_cast<uint64_t>(n_hot + n_spare) * kBlock;
        mem.states = slots * (kConvStateBytes + kSsmStateBytes);
        mem.prompt = (prefill_bytes + 255) & ~uint64_t(255);
        mem.work = work - mem.kv - mem.states;
        mem.dense = fixed - work - mem.prompt;
        mem.device = wsize + mem.drafter;
        mem.reserve = reserve;
        mem.least = mem.drafter + fixed + (kHasCorePool ? 0 : static_cast<uint64_t>(kMoeLayers) * kExperts * kBlock);
        mem.gpu_experts = n_hot;
        mem.ram_experts = kMoeLayers * kExperts - n_hot;
        mem.embedding = static_cast<uint64_t>(kVocab) * kHidden * 2;
        mem.cold_experts = static_cast<uint64_t>(mem.ram_experts) * kExpertBytes;
        mem.buffers += sizeof(MoeJob) + sizeof(MoeDone) + sizeof(MoeHint) + kCopyRows * sizeof(SampleOut);
        if constexpr (kRowSteps)
            mem.buffers += sizeof(VerifyIn) + sizeof(StepIn) + (slots > 1 ? SlotBatch::pinned_bytes() : 0);
        mem.staging = r8_bytes(kVocab, kHidden);
        mem.pinned = mem.embedding + mem.cold_experts + mem.buffers + mem.drafter_pinned;
        mem.kv_position = static_cast<int>(kAttnLayers * (opt.kv8 ? kKVDim * 2 + 4 * 2 * 2 : kKVDim * 2 * 2));
        if (plan_free) return {};
#ifndef _WIN32
        // Pinned memory is the kernel's to give, without a limit (ulimit -l does not count it), and when it runs out the
        // kernel ends programs, this one or others: so the start asks first. One memory for GPU and programs: both parts.
        {
            const uint64_t want = mem.pinned + mem.staging + (kHasCorePool || sys::under_wsl() ? 0 : mem.device);
            const uint64_t have = sys::ram_available();
            if (have > 0 && want > have)
                return fail("this start takes {:.1f} GB of system memory that stays reserved while the server runs, and "
                            "{:.1f} GB are available: close programs{}",
                            want / 1e9, have / 1e9,
                            sys::under_wsl() ? ", or give WSL more (memory= under [wsl2] in .wslconfig, then wsl --shutdown)" : "");
        }
#endif
        CK(cudaMalloc(&wblock, wsize));
        for (const auto& b : bufs) {
            *b.p = walloc(b.bytes);
            if (!*b.p) return fail("work buffer allocation");
        }
        CK(cudaMemset(wblock, 0, wused));
        if (prefill_bytes) {
            prefill_mem = walloc(prefill_bytes);
            if (!prefill_mem) return fail("prompt path allocation");
            rep.prefill_bytes = prefill_bytes;
        }

        // pinned staging for the dense matrices (the largest: the head, 198 MB)
        uint8_t* staging = nullptr;
        CK(cudaHostAlloc(&staging, r8_bytes(kVocab, kHidden), cudaHostAllocDefault));
        char name[160], name2[160], name3[160];
        for (int l = 0; l < kLayers; ++l) {
            Layer& L = layers[l];
            std::snprintf(name, sizeof name, "backbone.layers.%d.norm.weight", l);
            auto nw = vec(name, kHidden);
            if (!nw) return std::unexpected(nw.error());
            L.norm = *nw;
            const auto kind = layer_kind(l);
            auto pfx = [&](char* out, const char* rest) { std::snprintf(out, 160, "backbone.layers.%d.mixer.%s", l, rest); };
            if (kind == Kind::mamba) {
                pfx(name, "in_proj.weight");
                auto a = dense({{name, kMInProj}}, kHidden, staging);
                if (!a) return std::unexpected(a.error());
                L.in_proj = *a;
                pfx(name, "out_proj.weight");
                auto b = dense({{name, kHidden}}, kMInner, staging);
                if (!b) return std::unexpected(b.error());
                L.out_proj = *b;
                pfx(name, "conv1d.weight");
                auto cw = vec(name, kMConv * 4);
                pfx(name, "conv1d.bias");
                auto cb = vec(name, kMConv);
                pfx(name, "A_log");
                auto al = vec(name, kMHeads, true);
                pfx(name, "D");
                auto dd = vec(name, kMHeads);
                pfx(name, "dt_bias");
                auto db = vec(name, kMHeads);
                pfx(name, "norm.weight");
                auto nm = vec(name, kMInner);
                if (!cw || !cb || !al || !dd || !db || !nm) return fail("a Mamba vector of layer {} is missing", l);
                L.mw = {*cw, *cb, *al, *dd, *db, *nm};
            } else if (kind == Kind::attn) {
                pfx(name, "q_proj.weight");
                pfx(name2, "k_proj.weight");
                pfx(name3, "v_proj.weight");
                auto a = dense({{name, kQDim}, {name2, kKVDim}, {name3, kKVDim}}, kHidden, staging);
                if (!a) return std::unexpected(a.error());
                L.qkv = *a;
                pfx(name, "o_proj.weight");
                auto b = dense({{name, kHidden}}, kQDim, staging);
                if (!b) return std::unexpected(b.error());
                L.o_proj = *b;
            } else {
                pfx(name, "gate.weight");
                auto r = vec16(name, kExperts * kHidden);
                pfx(name, "gate.e_score_correction_bias");
                auto bi = vec(name, kExperts);
                if (!r || !bi) return fail("the router of layer {} is missing", l);
                L.router = *r;
                L.bias = *bi;
                pfx(name, "shared_experts.up_proj.weight");
                auto a = dense({{name, kSharedInter}}, kHidden, staging);
                if (!a) return std::unexpected(a.error());
                L.sh_up = *a;
                pfx(name, "shared_experts.down_proj.weight");
                auto b = dense({{name, kHidden}}, kSharedInter, staging);
                if (!b) return std::unexpected(b.error());
                L.sh_down = *b;
            }
        }
        auto nf = vec("backbone.norm_f.weight", kHidden);
        if (!nf) return std::unexpected(nf.error());
        norm_f = *nf;
        {
            auto h = dense({{"lm_head.weight", kVocab}}, kHidden, staging);
            if (!h) return std::unexpected(h.error());
            lm_head = *h;
        }
        if (opt.verbose) std::printf("dense weights quantised: %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

        // embeddings: BF16 in mapped host memory (one row per token over PCIe)
        {
            const auto* e = tensor("backbone.embeddings.weight", model::DType::bf16, {kVocab, kHidden});
            if (!e) return fail("the embedding table is missing");
            CK(cudaHostAlloc(reinterpret_cast<void**>(&emb), static_cast<size_t>(kVocab) * kHidden * 2, cudaHostAllocMapped | cudaHostAllocPortable));
            parallel_for(64, [&](int i) {
                const size_t total = static_cast<size_t>(kVocab) * kHidden * 2, lo = total * i / 64, hi = total * (i + 1) / 64;
#ifndef _WIN32
                sys::read_in(e + lo, hi - lo);
#endif
                std::memcpy(reinterpret_cast<uint8_t*>(emb) + lo, e + lo, hi - lo);
            });
            rep.pinned_bytes += static_cast<uint64_t>(kVocab) * kHidden * 2;
        }

        // routed experts
        cpu_experts = new CpuExperts{};
        const int n_cold = kMoeLayers * kExperts - n_hot;
        expert_host_bytes = static_cast<uint64_t>(n_cold) * kExpertBytes;
        if (n_cold > 0) {
            if (cudaHostAlloc(reinterpret_cast<void**>(&expert_host), expert_host_bytes, cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
#ifdef _WIN32
                return fail("cannot pin {:.1f} GB of system RAM for the routed experts", expert_host_bytes / 1e9);
#else
                return fail("cannot pin {:.1f} GB of system RAM for the routed experts ({:.1f} GB are available){}",
                            expert_host_bytes / 1e9, sys::ram_available() / 1e9,
                            sys::under_wsl() ? ": under WSL the GPU can use at most half of Windows' RAM for it, and no more "
                                               "than WSL has (memory= under [wsl2] in .wslconfig)" : "");
#endif
            }
            rep.pinned_bytes += expert_host_bytes;
        }
        const int n_slots = n_hot + n_spare + n_lend;
        std::vector<R8Dev> hu(std::max(1, n_slots)), hd(std::max(1, n_slots));
        std::vector<uint8_t*> hot_dst(std::max(1, n_slots));
        for (int i = 0; i < n_hot + n_spare; ++i) {
            hot_dst[i] = walloc(kExpertBytes + 512);
            if (!hot_dst[i]) return fail("hot expert allocation");
        }
        for (int i = 0; i < n_lend; ++i) hot_dst[lend0 + i] = prefill_mem + 4096 + lend_at[i];   // PrefillRunner::create's base
        // cold experts: their place in the host block, in (layer, expert) order
        std::vector<int64_t> cold_index(kMoeLayers * kExperts, -1);
        {
            int64_t c = 0;
            for (int i = 0; i < kMoeLayers * kExperts; ++i)
                if (slot[i] < 0) cold_index[i] = c++;
        }
        std::atomic<bool> bad{false};
        int moe_layer[kMoeLayers];
        for (int l = 0; l < kLayers; ++l)
            if (layer_kind(l) == Kind::moe) moe_layer[layer_slot(l)] = l;
        // hot experts are repacked into pinned staging slices, then copied; cold ones straight into their place
        const int hot_batch = std::max(1, static_cast<int>(r8_bytes(kVocab, kHidden) / kExpertBytes));
        auto repack_expert = [&](int li, uint8_t* dst, R8& up, R8& down) {
            const int l = moe_layer[li / kExperts];
            const int e = li % kExperts;
            char nm[200];
            const uint8_t* p[6];
            const char* what[6] = {"up_proj.weight", "up_proj.weight_scale", "down_proj.weight", "down_proj.weight_scale",
                                   "up_proj.weight_scale_2", "down_proj.weight_scale_2"};
            for (int k = 0; k < 6; ++k) {
                std::snprintf(nm, sizeof nm, "backbone.layers.%d.mixer.experts.%d.%s", l, e, what[k]);
                const auto* t = index.find(nm);
                if (!t) { bad = true; return; }
                p[k] = maps[t->file]->base + t->offset;
            }
            float gsu, gsd;
#ifndef _WIN32
            sys::read_in(p[0], static_cast<size_t>(kInter) * kHidden / 2);
            sys::read_in(p[2], static_cast<size_t>(kInter) * kHidden / 2);
#endif
            std::memcpy(&gsu, p[4], 4);
            std::memcpy(&gsd, p[5], 4);
            uint8_t* un = dst;
            uint8_t* us = un + r8_nib_bytes(kInter, kHidden);
            uint8_t* dn = dst + kExpertUpBytes;
            uint8_t* ds = dn + r8_nib_bytes(kHidden, kInter);
            repack_nvfp4_r8(p[0], p[1], kInter, kHidden, un, us);
            repack_nvfp4_r8(p[2], p[3], kHidden, kInter, dn, ds);
            up = {un, us, gsu, kInter, kHidden};
            down = {dn, ds, gsd, kHidden, kInter};
        };
        // cold
        parallel_for(kMoeLayers * kExperts, [&](int li) {
            if (slot[li] >= 0) return;
            auto& ce = cpu_experts->e[li / kExperts][li % kExperts];
            repack_expert(li, expert_host + cold_index[li] * kExpertBytes, ce.up, ce.down);
        });
        // hot, in batches through the staging buffer
        std::vector<int> hot_list;
        for (int li = 0; li < kMoeLayers * kExperts; ++li)
            if (slot[li] >= 0) hot_list.push_back(li);
        for (size_t b0 = 0; b0 < hot_list.size(); b0 += hot_batch) {
            const size_t b1 = std::min(hot_list.size(), b0 + hot_batch);
            std::vector<R8> ups(b1 - b0), downs(b1 - b0);
            parallel_for(static_cast<int>(b1 - b0), [&](int i) {
                repack_expert(hot_list[b0 + i], staging + static_cast<size_t>(i) * kExpertBytes, ups[i], downs[i]);
            });
            for (size_t i = b0; i < b1; ++i) {
                const int s = slot[hot_list[i]];
                uint8_t* d = hot_dst[s];
                CK(cudaMemcpy(d, staging + (i - b0) * kExpertBytes, kExpertBytes, cudaMemcpyHostToDevice));
                const R8& u = ups[i - b0];
                const R8& dw = downs[i - b0];
                hu[s] = {d + (u.nib - (staging + (i - b0) * kExpertBytes)), d + (u.scl - (staging + (i - b0) * kExpertBytes)), u.gscale};
                hd[s] = {d + (dw.nib - (staging + (i - b0) * kExpertBytes)), d + (dw.scl - (staging + (i - b0) * kExpertBytes)), dw.gscale};
                if (gs_up_all.empty()) gs_up_all.assign(kMoeLayers * kExperts, 0.0f), gs_down_all.assign(kMoeLayers * kExperts, 0.0f);
                gs_up_all[hot_list[i]] = u.gscale;
                gs_down_all[hot_list[i]] = dw.gscale;
                rep.gpu_bytes += kExpertBytes;
            }
        }
        if (bad) return fail("an expert tensor is missing");
        cudaFreeHost(staging);
        hot_up = reinterpret_cast<R8Dev*>(walloc(sizeof(R8Dev) * hu.size()));
        hot_down = reinterpret_cast<R8Dev*>(walloc(sizeof(R8Dev) * hd.size()));
        gpu_slot = reinterpret_cast<int16_t*>(walloc(slot.size() * 2));
        if (!hot_up || !hot_down || !gpu_slot) return fail("table allocation");
        CK(cudaMemcpy(hot_up, hu.data(), sizeof(R8Dev) * hu.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(hot_down, hd.data(), sizeof(R8Dev) * hd.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(gpu_slot, slot.data(), slot.size() * 2, cudaMemcpyHostToDevice));
        hot_up_host = hu;
        hot_down_host = hd;
#ifdef NIBBLER_N1X
        CK(cudaHostAlloc(reinterpret_cast<void**>(&step_in), sizeof(StepIn), cudaHostAllocMapped | cudaHostAllocPortable));
        *step_in = {0, 1, 0, 0};
        CK(cudaMemset(sync_mem, 0, kStepSyncWords * 4));
        CK(cudaMemset(rsync_mem, 0, kRowSyncWords * 4));
        sync = {sync_mem, sync_mem + 1, sync_mem + 1 + kMambaLayers, sync_mem + 1 + kMambaLayers + kMoeLayers};
        // step.cu computes a block's address instead of loading it from the tables
        pool = {hu[0].nib, hu.size() > 1 ? static_cast<size_t>(hu[1].nib - hu[0].nib) : 0, hot_up, hot_down};
        for (size_t i = 0; i < hu.size(); ++i)
            if (hu[i].nib != pool.base + i * pool.stride || hu[i].scl != hu[i].nib + r8_nib_bytes(kInter, kHidden) ||
                hd[i].nib != hu[i].nib + kExpertUpBytes || hd[i].scl != hd[i].nib + r8_nib_bytes(kHidden, kInter))
                return fail("expert block {} is not where step.cu looks for it", i);
#endif
        slot_host = slot;
        cold_host.assign(slot.size(), nullptr);
        cold_gs_up.assign(slot.size(), 0.0f);
        cold_gs_down.assign(slot.size(), 0.0f);
        if (gs_up_all.empty()) gs_up_all.assign(kMoeLayers * kExperts, 0.0f), gs_down_all.assign(kMoeLayers * kExperts, 0.0f);
        for (size_t li = 0; li < slot.size(); ++li)
            if (slot[li] < 0) {
                cold_host[li] = expert_host + cold_index[li] * kExpertBytes;
                cold_gs_up[li] = gs_up_all[li] = cpu_experts->e[li / kExperts][li % kExperts].up.gscale;
                cold_gs_down[li] = gs_down_all[li] = cpu_experts->e[li / kExperts][li % kExperts].down.gscale;
            }
        // the adaptive hot set's free blocks, scores and mapped choice buffer
        block = hot_dst;
        if (n_spare > 0) {
            for (int sl = n_hot; sl < n_hot + n_spare; ++sl) spare.push_back(sl);
            slot_free.resize(n_slots);
            for (auto& e : slot_free) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            CK(cudaStreamCreateWithFlags(&swap_stream, cudaStreamNonBlocking));
            CK(cudaHostAlloc(reinterpret_cast<void**>(&route_last), kMaxRows * kMoeLayers * kTopK,
                             cudaHostAllocMapped | cudaHostAllocPortable));
            std::memset(route_last, 0, kMaxRows * kMoeLayers * kTopK);
            score.assign(kMoeLayers * kExperts, 0.0f);
            in_swap.assign(kMoeLayers * kExperts, 0);
            lent.assign(kMoeLayers * kExperts, 0);
            for (int sl = lend0 + n_lend - 1; sl >= lend0 && n_lend > 0; --sl) lend_free.push_back(sl);
            double cmax = 0;
            for (const double c : calib) cmax = std::max(cmax, c);
            calib_key.assign(kMoeLayers * kExperts, 0.0f);
            if (cmax > 0)
                for (int li = 0; li < kMoeLayers * kExperts; ++li) calib_key[li] = static_cast<float>(1e-3 * calib[li] / cmax);
            lend_open = n_lend > 0;
        }

        // mapped words for the handoff and the token
        CK(cudaHostAlloc(reinterpret_cast<void**>(&job), sizeof(MoeJob), cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostAlloc(reinterpret_cast<void**>(&done), sizeof(MoeDone), cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostAlloc(reinterpret_cast<void**>(&sout), kCopyRows * sizeof(SampleOut), cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(sout, 0, kCopyRows * sizeof(SampleOut));
        if constexpr (kRowSteps) {
            CK(cudaHostAlloc(reinterpret_cast<void**>(&vin), sizeof(VerifyIn), cudaHostAllocMapped | cudaHostAllocPortable));
            std::memset(vin, 0, sizeof(VerifyIn));
        }
        FP4_TRY(set_sampling(greedy()));
        CK(cudaHostAlloc(reinterpret_cast<void**>(&hint), sizeof(MoeHint), cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(job, 0, sizeof(MoeJob));
        std::memset(done, 0, sizeof(MoeDone));
        std::memset(hint, 0, sizeof(MoeHint));
        if (cores) cpu = std::make_unique<CpuMoe>(cpu_experts, job, done, CpuMoeOptions{}, opt.hint ? hint : nullptr);
#ifdef FP4_NH_PREFILL
        if (prefill_mem) {
            PrefillCtx pc;
            pc.stream = stream;
            pc.layers = layers;
            pc.emb = dev(emb);
            pc.ids = ids;
            pc.conv = conv;
            pc.ssm = ssm;
            pc.kc = kc;
            pc.vc = vc;
            pc.k8 = k8;
            pc.v8 = v8;
            pc.ks = ks;
            pc.vs = vs;
            pc.max_ctx = opt.max_ctx;
            pc.hot_up = hot_up_host.data();
            pc.hot_down = hot_down_host.data();
            pc.slot = slot_host.data();
            pc.cold = cold_host.data();
            pc.cold_gs_up = cold_gs_up.data();
            pc.cold_gs_down = cold_gs_down.data();
            pc.job = dev(job);
            pc.done = dev(done);
            pc.counter = counter;
            pc.slot_dev = gpu_slot;
            pc.cpu = cpu.get();
            pc.cold_rank = cold_rank_host.data();
            pc.calib = calib.data();
            pc.drafter = drafter.get();
            PrefillRunner::Sizes psz;
            psz.max_rows = std::min(opt.prefill_rows, opt.max_ctx);   // no chunk is longer than the context
            psz.slots = opt.prefill_slots;
            if (const char* v = std::getenv("NIBBLER_PREFILL_SLOTS")) psz.slots = std::atoi(v);   // A B runs
            psz.f16_sums = opt.prompt_f16_sums;
            psz.f8 = opt.prompt_f8;
            psz.moe4 = opt.prompt_moe4;
            psz.attn4 = opt.prompt_attn4;
            psz.pv16 = opt.prompt_pv16;
            psz.kv8 = opt.kv8;
            psz.k8 = opt.prompt_k8;
            psz.max_batch_rows = opt.prefill_batch_rows;
            if (opt.prefill_sub_rows > 0) psz.sub_rows = opt.prefill_sub_rows;
            psz.cpu_max_rows = opt.prefill_cpu_rows;
            psz.stream_frac = opt.prefill_stream_frac;
            last_x = reinterpret_cast<float*>(prefill_mem);
            auto r = PrefillRunner::create(pc, psz, prefill_mem + 4096, prefill_bytes - 4096);
            if (!r) return fail_with("the prompt path", r.error());
            runner = std::move(*r);
        }
#endif

        if (drafter) FP4_TRY(drafter->bind({dev(emb), lm_head, ids, pos, id_stride()}));
        FP4_TRY(build_graph());
#ifdef FP4_NH_PREFILL
        if (runner && opt.verify_graph && (kRowSteps || runner->state_copy()))   // captured now, not in a request's first token
            for (int r = 1; r <= kVerifyRows; ++r)
                if (r <= kMaxRows || kStepCost.c[r] > 0.0f)
                    if (auto g = verify_graph(r); !g) return std::unexpected(g.error());
        if constexpr (kRowSteps) {
            pending = true;   // captures commit()'s graph; nothing waits, so running it changes nothing
            FP4_TRY(commit());
        }
#endif
        if constexpr (kRowSteps)
            if (opt.slots > 1) FP4_TRY(build_batch());
        rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (opt.verbose)
            std::printf("loaded in %.1f s: GPU %.2f GB (hot experts %d, %.0f %% of calibration choices; %d lent blocks), pinned RAM %.2f GB, %d core threads\n",
                        rep.seconds, rep.gpu_bytes / 1e9, n_hot, rep.hot_share * 100, n_lend, rep.pinned_bytes / 1e9, cpu ? cpu->threads() : 0);
        if (opt.verbose && drafter)
            std::printf("draft model: %.0f MB on the GPU, %.0f MB of pinned RAM\n", mem.drafter / 1e6, mem.drafter_pinned / 1e6);
        maps.clear();   // the mapping is no longer needed
        return {};
    }

#ifdef FP4_NH_PREFILL
    // Model::verify of more than kVerifyRows rows, the laptop's: through the prompt path (PrefillRunner::run_wide), whose
    // memory the lent experts give back first. The drafts are in ids already, prompt_end behind them.
    Result<void> verify_wide(std::span<const int32_t> drafts, std::vector<int32_t>& out) {
        const int k = static_cast<int>(drafts.size()), p = position;
        drop_lent();
        refresh_cold_rank();
        if (drafter) FP4_TRY(drafter->prompt_begin(p, p + k + 1, 0));
        FP4_TRY(runner->run_wide(p, k + 1));
        if (drafter) drafter->prompt_end();
        // The head a block of rows at a time: nothing behind the first wrong draft is needed.
        const int per = std::min(64, runner->head_rows());
        int a = 0;   // the drafts kept
        for (int r0 = 0; r0 <= k; r0 += per) {
            const int r = std::min(per, k + 1 - r0);
            const float* lg = runner->head(norm_f, lm_head, r0, r);
            for (int i = 0; i < r; ++i)
                sample_next(lg + static_cast<size_t>(i) * kVocab, kVocab, sparams, ids, pos, prompt_end, dev(sout + r0 + i), stream);
            CK(cudaStreamSynchronize(stream));
            while (a < std::min(k, r0 + r) && sout[a].token == drafts[a]) ++a;
            if (a >= r0 + r) continue;   // all of the block kept, and there is another
            CK(cudaMemcpyAsync(logits, lg + static_cast<size_t>(a - r0) * kVocab, kVocab * 4ull, cudaMemcpyDeviceToDevice, stream));
            break;
        }
        out.insert(out.end(), drafts.begin(), drafts.begin() + a);
        const int next = sout[a].token, np = p + a + 1;
        out.push_back(next);
        if (a < k) {
            CK(cudaMemcpyAsync(ids + np, &next, 4, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(prompt_end, &np, 4, cudaMemcpyHostToDevice, stream));
            set_pos(pos, np, stream);
            runner->rollback_wide(a + 1);
            if (drafter) drafter->restore(np);
        }
        CK(cudaStreamSynchronize(stream));
        lend_open = n_lend > 0;
        route_rows = 0;
        position = np;
        logits_row = 0;
        return {};
    }
#endif

    static SampleParams greedy() {
        SampleParams p{};
        p.temperature = 0.0f;
        p.top_p = 1.0f;
        p.repetition = 1.0f;
        return p;
    }
    Result<void> set_sampling(const SampleParams& p) {
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(sparams, &p, sizeof p, cudaMemcpyHostToDevice));
        return {};
    }

    template <class T> T* dev(T* p) {
        T* d = nullptr;
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&d), p, 0);
        return d;
    }

    // Profiling: an event after every stage of one token, outside the graph (profile()).
    struct Prof {
        cudaStream_t s;
        std::vector<cudaEvent_t> ev;
        std::vector<const char*> label;
        size_t used = 0;
        bool captured = false;             // the marks go into a graph
        cudaError_t err = cudaSuccess;     // the first mark that failed
        void mark(const char* what) {
            if (used == ev.size()) {
                cudaEvent_t e;
                cudaEventCreate(&e);
                ev.push_back(e);
                label.push_back(what);
            }
            label[used] = what;
            // a timing node when captured; outside a capture the N1X's driver refuses the external flag (error 401)
            const cudaError_t e = cudaEventRecordWithFlags(ev[used++], s, captured ? cudaEventRecordExternal : cudaEventRecordDefault);
            if (err == cudaSuccess) err = e;
        }
    };

#ifdef NIBBLER_N1X
    ExpertPool pool{};   // the experts' blocks for step.cu (set by load)
    StepSync sync{};     // in sync_mem
    StepIn* step_in = nullptr;   // mapped
    // the tokens in slog that the stored Mamba states lack, as StepIn has them
    int pend = 0, first = 0, raw = 0;
    int alone = 0;       // steps of the chains since something else needed the states

    // Before a launch of the plain chain (none running). The first two steps store the states at once: settle() costs
    // about what two unstored steps save.
    void plan_step() {
        const bool store = alone < 2 || pend >= kStepWait - 1;
        *step_in = {pend, store, first, raw};
        if (store) first = (first + pend + 1) % kStepLog, pend = 0;
        else ++pend;
        raw = 0;
        ++alone;
    }
    // Before a launch of the chain of r rows, and behind it, when the first `kept` of them are known to stay.
    void plan_rows(int r) {
        const bool store = pend > 0 && pend + r > kStepWait;
        *step_in = {pend, store, first, raw};
        if (store) first = (first + pend) % kStepLog, pend = 0;
        ++alone;
    }
    void keep_rows(int kept) {
        pend += kept;
        raw = kept;
    }

    // The matrix layer l starts with (behind the last layer the head).
    Ahead first_product(int l) const {
        if (l == kLayers) return step_ahead(lm_head);
        const Layer& L = layers[l];
        return step_ahead(layer_kind(l) == Kind::mamba ? L.in_proj : layer_kind(l) == Kind::attn ? L.qkv : L.sh_up);
    }

    // enqueue() for the N1X: step.cu's chain, every expert on the GPU. The same bits as enqueue().
    void enqueue_chain(Prof* prof, float* trace) {
        constexpr size_t kLayerLog = static_cast<size_t>(kStepLog) * kStepLogRow;
        auto mark = [&](const char* what) { if (prof) prof->mark(what); };
        const MoeSel sel{gpu_list, gpu_w, gpu_n, counter, route_counts, opt.route_trace ? route_trace : nullptr,
                         route_last ? dev(route_last) : nullptr, pos, opt.max_ctx, gpu_n_hist};
        mark("start");
        step_embed(dev(emb), ids, pos, x, stream);
        mark("embed");
        for (int l = 0; l < kLayers; ++l) {
            const Layer& L = layers[l];
            const int s = layer_slot(l);
            const Ahead next = first_product(l + 1);
            switch (layer_kind(l)) {
            case Kind::mamba:
                step_in_proj(L.in_proj, L.norm, L.mw, x, conv + static_cast<size_t>(s) * kMConv * 3,
                             craw + static_cast<size_t>(s) * kMaxRows * kMConv, zx, slog + s * kLayerLog, dev(step_in), sync, s,
                             step_ahead(L.out_proj), stream);
                mark("mamba in_proj");
                step_ssm(L.mw, slog + s * kLayerLog, dev(step_in), ssm + static_cast<size_t>(s) * kMHeads * kMHeadDim * kMState,
                         ym, sync, s, stream);
                mark("mamba step");
                step_out_proj(L.out_proj, L.mw, ym, zx, x, next, stream);
                mark("mamba out_proj");
                break;
            case Kind::attn:
                step_qkv(L.qkv, L.norm, x, qkvb, stream);
                mark("attn qkv");
                attn_step(qkvb, kv_layer(s), pos, opt.max_ctx, part, attn, stream, 1, true);
                mark("attn step");
                step_o_proj(L.o_proj, attn, x, next, stream);
                mark("attn o_proj");
                break;
            case Kind::moe:
                step_moe_start(L.router, L.sh_up, L.norm, x, xn, rlog, shh, sync, s, step_ahead(L.sh_down), stream);
                mark("moe start");
                step_moe_up(rlog, L.bias, gpu_slot + s * kExperts, pool, xn, L.sh_down, shh, hh, sho, sel, sync, s, stream);
                mark("moe up");
                step_moe_down(pool, hh, sho, sel, x, sync, s, next, stream);
                mark("moe down");
                break;
            }
            if (drafter) drafter->tap(l, x, 1, stream, true);
            if (trace) cudaMemcpyAsync(trace + static_cast<size_t>(l) * kHidden, x, kHidden * 4, cudaMemcpyDeviceToDevice, stream);
        }
        step_head(lm_head, norm_f, x, logits, sync, stream);
        mark("head");
        sample_next(logits, kVocab, sparams, ids, pos, prompt_end, dev(sout), stream);
        mark("sample");
    }

    // The same for r rows, the last token and its drafts (rows.cu), 2 to 8 of them. With stages (profiling) a clock stamp
    // behind every kernel: they then run one after another.
    void enqueue_rows_chain(int r, std::vector<const char*>* stages) {
        constexpr size_t kLayerLog = static_cast<size_t>(kStepLog) * kStepLogRow;
        auto mark = [&](const char* what) {
            if (!stages || stages->size() >= kMaxStamps) return;
            stamp(vstamps + stages->size(), stream);
            stages->push_back(what);
        };
        const RowSync rs{rsync_mem};
        const RowSel sel{v_ids, v_wts, v_units, v_n};
        mark("start");
        rows_embed(dev(emb), dev(vin), ids, pos, prompt_end, r, x, stream);
        mark("embed");
        for (int l = 0; l < kLayers; ++l) {
            const Layer& L = layers[l];
            const int s = layer_slot(l);
            switch (layer_kind(l)) {
            case Kind::mamba:
                rows_in_proj(L.in_proj, L.norm, L.mw, r, x, xn, conv + static_cast<size_t>(s) * kMConv * 3,
                             craw + static_cast<size_t>(s) * kMaxRows * kMConv, zx, slog + s * kLayerLog, dev(step_in), rs, l, stream);
                mark("mamba in_proj");
                rows_ssm(L.mw, r, slog + s * kLayerLog, dev(step_in), ssm + static_cast<size_t>(s) * kMHeads * kMHeadDim * kMState,
                         ym, rs, l, stream);
                mark("mamba scan");
                rows_out_proj(L.out_proj, L.mw, r, ym, zx, ymn, x, rs, l, stream);
                mark("mamba out_proj");
                break;
            case Kind::attn:
                rows_qkv(L.qkv, L.norm, r, x, xn, qkvb, rs, l, stream);
                mark("attn qkv");
                attn_step(qkvb, kv_layer(s), pos, opt.max_ctx, part, attn, stream, r, true);
                mark("attn step");
                rows_o_proj(L.o_proj, r, attn, ymn, x, rs, l, stream);
                mark("attn o_proj");
                break;
            case Kind::moe:
                rows_moe_start(L.router, L.sh_up, L.norm, r, x, xn, rlog, shh, rs, l, stream);
                mark("moe start");
                rows_moe_up(rlog, L.bias, gpu_slot + s * kExperts, pool, r, xn, L.sh_down, shh, v_hh, sho, sel, rs, l, stream);
                if (stages) cudaMemcpyAsync(vstamps + kMaxStamps + s, v_n, 4, cudaMemcpyDeviceToDevice, stream);
                mark("moe up");
                rows_moe_down(pool, r, v_hh, sho, sel, x, rs, l, stream);
                mark("moe down");
                break;
            }
            if (drafter) {
                drafter->tap(l, x, r, stream, true);
                mark("drafter's taps");
            }
        }
        rows_head(lm_head, norm_f, r, x, xn, logits, rs, stream);
        mark("head");
        sample_rows(logits, kVocab, r, sparams, ids, pos, prompt_end, dev(sout), stream);
        verify_accept(dev(vin), dev(sout), r, ids, pos, prompt_end, sparams, nullptr, stream, rs.tick());
        mark("sample");
    }
#endif

    // One decode step's launches, for the graph capture or (prof set) for profiling.
    void enqueue(Prof* prof, float* trace = nullptr) {
#ifdef NIBBLER_N1X
        if (chain) return enqueue_chain(prof, trace);
#endif
        auto mark = [&](const char* what) { if (prof) prof->mark(what); };
        MoeJob* djob = cores ? dev(job) : nullptr;
        MoeDone* ddone = cores ? dev(done) : nullptr;
        SampleOut* dout = dev(sout);
        uint16_t* demb = dev(emb);
        const MoeSel sel{gpu_list, gpu_w, gpu_n, counter, route_counts, opt.route_trace ? route_trace : nullptr,
                         route_last ? dev(route_last) : nullptr, pos, opt.max_ctx, gpu_n_hist};
        // the hint on a branch of its own beside the layer after a MoE layer (that layer's norm also writes xn_h); the
        // branch joins before the next MoE layer's router (NIBBLER_HINT_SERIAL: on the step's own path, as before)
        const bool hside = std::getenv("NIBBLER_HINT_SERIAL") == nullptr;
        // the shared expert on that branch beside the router, the choice and the GPU's experts (NIBBLER_SHARED_SERIAL:
        // in one launch with the GPU's experts, as before)
        const bool sside = std::getenv("NIBBLER_SHARED_SERIAL") == nullptr;
        int hint_at = -1, hint_moe = -1;   // the layer whose norm forks the hint, the MoE layer it guesses for
        bool hpending = false;
        mark("start");
        embed(demb, ids, pos, x, 1, stream);
        mark("embed");
        for (int l = 0; l < kLayers; ++l) {
            const Layer& L = layers[l];
            if (l == hint_at) {
                const Layer& N = layers[hint_moe];
                const int sn = layer_slot(hint_moe);
                rmsnorm2(x, L.norm, xn, N.norm, xn_h, stream);
                cudaEventRecord(hfork, stream);
                cudaStreamWaitEvent(hstream, hfork, 0);
                router(N.router, xn_h, rlog_h, hstream);
                moe_hint(rlog_h, N.bias, gpu_slot + sn * kExperts, sn, dev(hint), hint_counter, hstream);
                cudaEventRecord(hjoin, hstream);
                hpending = true;
            } else {
                rmsnorm(x, L.norm, xn, 1, stream);
            }
            mark("norm");
            const int s = layer_slot(l);
            switch (layer_kind(l)) {
            case Kind::mamba:
                gemv_r8(L.in_proj, xn, kHidden, zx, kMInProj, 1, Epi::store, stream);
                mark("mamba in_proj");
                mamba_step(L.mw, zx, conv + static_cast<size_t>(s) * kMConv * 3,
                           ssm + static_cast<size_t>(s) * kMHeads * kMHeadDim * kMState, xbc, ym, ymn, stream);
                mark("mamba step");
                gemv_r8(L.out_proj, ymn, kMInner, x, kHidden, 1, Epi::add, stream);
                mark("mamba out_proj");
                break;
            case Kind::attn:
                gemv_r8(L.qkv, xn, kHidden, qkvb, kQKV, 1, Epi::store, stream);
                mark("attn qkv");
                attn_step(qkvb, kv_layer(s), pos, opt.max_ctx, part, attn, stream);
                mark("attn step");
                gemv_r8(L.o_proj, attn, kQDim, x, kHidden, 1, Epi::add, stream);
                mark("attn o_proj");
                break;
            case Kind::moe:
                if (hpending) {
                    cudaStreamWaitEvent(stream, hjoin, 0);
                    hpending = false;
                }
                if (sside) {
                    cudaEventRecord(sfork, stream);
                    cudaStreamWaitEvent(hstream, sfork, 0);
                    gemv_r8(L.sh_up, xn, kHidden, shh, kSharedInter, 1, Epi::relu2, hstream);
                    gemv_r8(L.sh_down, shh, kSharedInter, sho, kHidden, 1, Epi::store, hstream);
                    cudaEventRecord(sjoin, hstream);
                }
                router(L.router, xn, rlog, stream);
                mark("moe router");
                moe_select(rlog, L.bias, gpu_slot + s * kExperts, xn, s, sel, djob, stream);
                mark("moe select");
                // the GPU's experts (with the shared expert in the same launch when it is not on the branch;
                // lab/hw/gemvlist.cu); each output is computed alike either way
                if (sside)
                    gemv_r8_list_rows(hot_up, gpu_list, gpu_n, kTopK, kInter, kHidden, xn, 0, 0, hh, kInter, 0, 1, Epi::relu2,
                                      stream);
                else
                    gemv_r8_moe(hot_up, gpu_list, gpu_n, kInter, kHidden, xn, 0, hh, kInter,
                                R8Dev{L.sh_up.nib, L.sh_up.scl, L.sh_up.gscale}, kSharedInter, kHidden, xn, shh, Epi::relu2,
                                stream);
                mark("moe up");
                if (sside)
                    gemv_r8_list_rows(hot_down, gpu_list, gpu_n, kTopK, kHidden, kInter, hh, kInter, 0, yexp, kHidden, 0, 1,
                                      Epi::store, stream);
                else
                    gemv_r8_moe(hot_down, gpu_list, gpu_n, kHidden, kInter, hh, kInter, yexp, kHidden,
                                R8Dev{L.sh_down.nib, L.sh_down.scl, L.sh_down.gscale}, kHidden, kSharedInter, shh, sho,
                                Epi::store, stream);
                mark("moe down");
                if (cores) {
                    moe_wait(ddone, counter, stream);
                    mark("moe wait (cores)");
                }
                if (sside) cudaStreamWaitEvent(stream, sjoin, 0);
                moe_combine(x, sho, yexp, gpu_w, gpu_n, ddone, stream);
                mark("moe combine");
                if (cores && opt.hint && s + 1 < kMoeLayers) {
                    // the next MoE layer's choice on this hidden state: its cold experts are read ahead by the cores
                    // while the GPU runs the layer between (xn and rlog are free until that layer's norm)
                    int nl = l + 1;
                    while (layer_kind(nl) != Kind::moe) ++nl;
                    if (hside && nl > l + 1) {
                        hint_at = l + 1;
                        hint_moe = nl;
                    } else {
                        const Layer& N = layers[nl];
                        rmsnorm(x, N.norm, xn, 1, stream);
                        router(N.router, xn, rlog, stream);
                        moe_hint(rlog, N.bias, gpu_slot + (s + 1) * kExperts, s + 1, dev(hint), hint_counter, stream);
                        mark("moe hint");
                    }
                }
                break;
            }
            if (drafter) drafter->tap(l, x, 1, stream);
            if (trace) cudaMemcpyAsync(trace + static_cast<size_t>(l) * kHidden, x, kHidden * 4, cudaMemcpyDeviceToDevice, stream);
        }
        if (hpending) cudaStreamWaitEvent(stream, hjoin, 0);   // a capture ends with every branch joined
        rmsnorm(x, norm_f, xn, 1, stream);
        mark("norm");
        gemv_r8(lm_head, xn, kHidden, logits, kVocab, 1, Epi::store, stream);
        mark("head");
        sample_next(logits, kVocab, sparams, ids, pos, prompt_end, dout, stream);
        mark("sample");
    }

    // NIBBLER_MOE_BENCH=1 (profile): the decode step's MoE products alone on the real tables, layer by layer, the
    // first n GPU experts of each layer for n = 1..6, in a graph of 4 passes over the layers.
    Result<std::string> moe_bench() {
        std::string out = "MoE products alone on the real experts (us per layer, up + down with the shared expert):";
        int *dl = nullptr, *dn = nullptr;
        CK(cudaMalloc(&dl, kMoeLayers * kTopK * 4));
        CK(cudaMalloc(&dn, kMoeLayers * 7 * 4));
        std::vector<int> hl(kMoeLayers * kTopK, 0), hn(kMoeLayers * 7, 0);
        int minhot = kTopK;
        for (int s = 0; s < kMoeLayers; ++s) {
            int c = 0;
            for (int e = 0; e < kExperts && c < kTopK; ++e)
                if (slot_host[s * kExperts + e] >= 0) hl[s * kTopK + c++] = slot_host[s * kExperts + e];
            minhot = std::min(minhot, c);
            for (int n = 0; n <= 6; ++n) hn[s * 7 + n] = std::min(n, c);
        }
        CK(cudaMemcpy(dl, hl.data(), hl.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dn, hn.data(), hn.size() * 4, cudaMemcpyHostToDevice));
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        // NIBBLER_MOE_BENCH=2: 14 threads stream RAM meanwhile (the cores' share of decode reads ~70 GB/s)
        std::atomic<bool> stop_load{false};
        std::vector<std::thread> load;
        std::vector<std::vector<uint64_t>> bufs(std::atoi(std::getenv("NIBBLER_MOE_BENCH")) == 2 ? 14 : 0);
        for (auto& b : bufs) {
            b.assign(64ull << 20 >> 3, 1);
            load.emplace_back([&b, &stop_load] {
                uint64_t sum = 0;
                while (!stop_load.load(std::memory_order_relaxed))
                    for (size_t i = 0; i < b.size(); i += 8) sum += b[i];
                b[0] = sum;
            });
        }
        if (!load.empty()) out += " [RAM streamed by 14 threads]";
        for (int n = 1; n <= kTopK; ++n) {
            cudaGraph_t g;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int pass = 0; pass < 4; ++pass)
                for (int l = 0; l < kLayers; ++l) {
                    if (layer_kind(l) != Kind::moe) continue;
                    const Layer& L = layers[l];
                    const int s = layer_slot(l);
                    gemv_r8_moe(hot_up, dl + s * kTopK, dn + s * 7 + n, kInter, kHidden, xn, 0, hh, kInter,
                                R8Dev{L.sh_up.nib, L.sh_up.scl, L.sh_up.gscale}, kSharedInter, kHidden, xn, shh, Epi::relu2, stream);
                    gemv_r8_moe(hot_down, dl + s * kTopK, dn + s * 7 + n, kHidden, kInter, hh, kInter, yexp, kHidden,
                                R8Dev{L.sh_down.nib, L.sh_down.scl, L.sh_down.gscale}, kHidden, kSharedInter, shh, sho,
                                Epi::store, stream);
                }
            CK(cudaStreamEndCapture(stream, &g));
            CK(cudaGraphInstantiate(&ge, g, 0));
            CK(cudaGraphLaunch(ge, stream));
            float best = 1e9f;
            for (int i = 0; i < 5; ++i) {
                cudaEventRecord(e0, stream);
                cudaGraphLaunch(ge, stream);
                cudaEventRecord(e1, stream);
                CK(cudaEventSynchronize(e1));
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                best = std::min(best, ms);
            }
            out += std::format(" n={} {:.1f}", n, best * 1e3 / (4 * kMoeLayers));
            cudaGraphExecDestroy(ge);
            cudaGraphDestroy(g);
        }
        stop_load = true;
        for (auto& t : load) t.join();
        // NIBBLER_MOE_BENCH=3: 4 GPU experts a layer alone, the dense decode products alone (Mamba in_proj and
        // out_proj, attention qkv and o_proj, the head), and both in the decode step's order: does one slow the other?
        if (std::atoi(std::getenv("NIBBLER_MOE_BENCH")) == 3) {
            auto timed = [&](bool moe, bool dense) -> Result<float> {
                cudaGraph_t g;
                cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                for (int pass = 0; pass < 4; ++pass) {
                    for (int l = 0; l < kLayers; ++l) {
                        const Layer& L = layers[l];
                        const int s = layer_slot(l);
                        if (layer_kind(l) == Kind::moe && moe) {
                            gemv_r8_moe(hot_up, dl + s * kTopK, dn + s * 7 + 4, kInter, kHidden, xn, 0, hh, kInter,
                                        R8Dev{L.sh_up.nib, L.sh_up.scl, L.sh_up.gscale}, kSharedInter, kHidden, xn, shh,
                                        Epi::relu2, stream);
                            gemv_r8_moe(hot_down, dl + s * kTopK, dn + s * 7 + 4, kHidden, kInter, hh, kInter, yexp, kHidden,
                                        R8Dev{L.sh_down.nib, L.sh_down.scl, L.sh_down.gscale}, kHidden, kSharedInter, shh, sho,
                                        Epi::store, stream);
                        } else if (layer_kind(l) == Kind::mamba && dense) {
                            gemv_r8(L.in_proj, xn, kHidden, zx, kMInProj, 1, Epi::store, stream);
                            gemv_r8(L.out_proj, ym, kMInner, sho, kHidden, 1, Epi::store, stream);
                        } else if (layer_kind(l) == Kind::attn && dense) {
                            gemv_r8(L.qkv, xn, kHidden, qkvb, kQKV, 1, Epi::store, stream);
                            gemv_r8(L.o_proj, attn, kQDim, sho, kHidden, 1, Epi::store, stream);
                        }
                    }
                    if (dense) gemv_r8(lm_head, xn, kHidden, logits, kVocab, 1, Epi::store, stream);
                }
                CK(cudaStreamEndCapture(stream, &g));
                CK(cudaGraphInstantiate(&ge, g, 0));
                CK(cudaGraphLaunch(ge, stream));
                float best = 1e9f;
                for (int i = 0; i < 5; ++i) {
                    cudaEventRecord(e0, stream);
                    cudaGraphLaunch(ge, stream);
                    cudaEventRecord(e1, stream);
                    CK(cudaEventSynchronize(e1));
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    best = std::min(best, ms);
                }
                cudaGraphExecDestroy(ge);
                cudaGraphDestroy(g);
                return best / 4;
            };
            auto rm = timed(true, false), rd = timed(false, true), rb = timed(true, true);
            if (!rm || !rd || !rb) return fail("moe bench 3");
            const float tm = *rm, td = *rd, tb = *rb;
            out += std::format("\n  4 GPU experts a layer alone {:.3f} ms a token, dense products alone {:.3f}, both in step order "
                               "{:.3f} (sum {:.3f})", tm, td, tb, tm + td);
        }
        // NIBBLER_MOE_BENCH=4: 4 GPU experts a layer over 8 passes, the same 4 in every pass or a different 4 in each
        // (32 of each layer's hot experts over the graph): do far-apart experts cost more to reach (page tables)?
        if (std::atoi(std::getenv("NIBBLER_MOE_BENCH")) == 4) {
            constexpr int kPasses = 8;
            int* rl = nullptr;
            int* r4 = nullptr;
            CK(cudaMalloc(&rl, kPasses * kMoeLayers * kTopK * 4));
            CK(cudaMalloc(&r4, 4));
            const int four = 4;
            CK(cudaMemcpy(r4, &four, 4, cudaMemcpyHostToDevice));
            std::vector<int> hr(kPasses * kMoeLayers * kTopK, 0);
            for (int s = 0; s < kMoeLayers; ++s) {
                std::vector<int> hot;
                for (int e = 0; e < kExperts; ++e)
                    if (slot_host[s * kExperts + e] >= 0) hot.push_back(slot_host[s * kExperts + e]);
                for (int p = 0; p < kPasses; ++p)
                    for (int j = 0; j < 4; ++j) hr[(p * kMoeLayers + s) * kTopK + j] = hot[(p * 4 + j) % hot.size()];
            }
            CK(cudaMemcpy(rl, hr.data(), hr.size() * 4, cudaMemcpyHostToDevice));
            auto timed = [&](bool rotate) -> Result<float> {
                cudaGraph_t g;
                cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                for (int pass = 0; pass < kPasses; ++pass)
                    for (int l = 0; l < kLayers; ++l) {
                        if (layer_kind(l) != Kind::moe) continue;
                        const Layer& L = layers[l];
                        const int s = layer_slot(l);
                        const int* list = rl + ((rotate ? pass : 0) * kMoeLayers + s) * kTopK;
                        gemv_r8_moe(hot_up, list, r4, kInter, kHidden, xn, 0, hh, kInter,
                                    R8Dev{L.sh_up.nib, L.sh_up.scl, L.sh_up.gscale}, kSharedInter, kHidden, xn, shh, Epi::relu2, stream);
                        gemv_r8_moe(hot_down, list, r4, kHidden, kInter, hh, kInter, yexp, kHidden,
                                    R8Dev{L.sh_down.nib, L.sh_down.scl, L.sh_down.gscale}, kHidden, kSharedInter, shh, sho,
                                    Epi::store, stream);
                    }
                CK(cudaStreamEndCapture(stream, &g));
                CK(cudaGraphInstantiate(&ge, g, 0));
                CK(cudaGraphLaunch(ge, stream));
                float best = 1e9f;
                for (int i = 0; i < 5; ++i) {
                    cudaEventRecord(e0, stream);
                    cudaGraphLaunch(ge, stream);
                    cudaEventRecord(e1, stream);
                    CK(cudaEventSynchronize(e1));
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    best = std::min(best, ms);
                }
                cudaGraphExecDestroy(ge);
                cudaGraphDestroy(g);
                return best * 1e3f / (kPasses * kMoeLayers);
            };
            auto same = timed(false), rot = timed(true), same2 = timed(false), rot2 = timed(true);
            if (!same || !rot || !same2 || !rot2) return fail("moe bench 4");
            out += std::format("\n  4 GPU experts a layer, us per layer: the same 4 in all 8 passes {:.1f} / {:.1f}, a different 4 "
                               "in each pass {:.1f} / {:.1f}", *same, *same2, *rot, *rot2);
            cudaFree(rl);
            cudaFree(r4);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(dl);
        cudaFree(dn);
        return out + std::format(" (fewest GPU experts in a layer: {})\n", minhot);
    }

    // The bytes a stage of profile() moves per token (weights and states; 0: not a stage of large reads, or the share
    // of the experts the GPU held is not known). The bound a stage is compared with is the N1X's 272 GB/s.
    double stage_bytes(std::string_view what) const {
        const double exp_up = kMoeLayers * 6.0 * kExpertUpBytes, exp_down = kMoeLayers * 6.0 * kExpertDownBytes;
        const double shared = kMoeLayers * static_cast<double>(r8_bytes(kSharedInter, kHidden));   // up or down
        const double router_b = kMoeLayers * 2.0 * kExperts * kHidden;
        if (what == "mamba in_proj") return kMambaLayers * static_cast<double>(r8_bytes(kMInProj, kHidden));
        // the states read, and written: every token, or by the chain every kStepLog-th
        if (what == "mamba step") return kMambaLayers * (chain ? 4.0 + 4.0 / kStepLog : 8.0) * kMInner * kMState;
        if (what == "mamba out_proj") return kMambaLayers * static_cast<double>(r8_bytes(kHidden, kMInner));
        if (what == "attn qkv") return kAttnLayers * static_cast<double>(r8_bytes(kQKV, kHidden));
        if (what == "attn o_proj") return kAttnLayers * static_cast<double>(r8_bytes(kHidden, kQDim));
        if (what == "head") return static_cast<double>(r8_bytes(kVocab, kHidden));
        if (what == "moe router") return router_b;
        if (what == "moe start") return router_b + shared;
        if (kHasCorePool) return 0;
        // the shared expert: its up beside the router and its down beside the experts' up, or (the old step) both beside
        // the experts, on a branch
        if (what == "moe up") return exp_up + shared;
        if (what == "moe down") return exp_down + (chain ? 0 : shared);
        return 0;
    }

    Result<std::string> profile(int tokens) {
        if (std::getenv("NIBBLER_MOE_BENCH")) return moe_bench();
        Prof prof{stream};
        std::vector<std::pair<std::string, double>> sum;   // label -> ms over all tokens
        double total = 0;
        // The step with its events captured as one graph, so the stages are timed as the decode graph runs them (no
        // launch gaps between them); NIBBLER_PROF_GRAPH=0: launched one by one. An event between two kernels ends the
        // overlap of a PDL chain (step.cu): the stages add up to more than the step takes (lab/ktrace shows the overlap).
        cudaGraphExec_t pg = nullptr;
        // NIBBLER_PROF_REPLAY=1 (with NIBBLER_PROF_NOSWAP): the GPU experts each token chose, replayed afterwards as the
        // MoE products alone: do the chosen lists cost in isolation what they cost inside the step?
        const bool replay = std::getenv("NIBBLER_PROF_REPLAY") != nullptr;
        std::vector<uint8_t> rec;
        const char* pgraph = std::getenv("NIBBLER_PROF_GRAPH");
        if (!pgraph || std::strcmp(pgraph, "0")) {
            cudaGraph_t g;
            prof.captured = true;
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            enqueue(&prof);
            CK(cudaStreamEndCapture(stream, &g));
            CK(cudaGraphInstantiate(&pg, g, 0));
            cudaGraphDestroy(g);
        }
        for (int t = 0; t < tokens; ++t) {
            if (!pg) prof.used = 0;
            wake_cores();
#ifdef NIBBLER_N1X
            if (chain) plan_step();
#endif
            if (pg) {
                if (!std::getenv("NIBBLER_PROF_NOSWAP")) swap_tick();   // NOSWAP: the placement decode left, no trades
                CK(cudaGraphLaunch(pg, stream));
            } else {
                enqueue(&prof);
            }
            CK(cudaStreamSynchronize(stream));
            CK(prof.err);
            if (replay && route_last) rec.insert(rec.end(), route_last, route_last + kMoeLayers * kTopK);
            if (pg) route_rows = route_last ? 1 : 0;
            ++position;
            for (size_t i = 1; i < prof.used; ++i) {
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, prof.ev[i - 1], prof.ev[i]));
                total += ms;
                auto it = std::find_if(sum.begin(), sum.end(), [&](const auto& p) { return p.first == prof.label[i]; });
                if (it == sum.end()) sum.push_back({prof.label[i], ms});
                else it->second += ms;
            }
        }
        std::string rout;
        if (replay && !rec.empty()) {
            const int T = static_cast<int>(rec.size() / (kMoeLayers * kTopK));
            std::vector<int> hl(static_cast<size_t>(T) * kMoeLayers * kTopK, 0), hn(static_cast<size_t>(T) * kMoeLayers, 0);
            long nsum = 0;
            for (int t = 0; t < T; ++t)
                for (int s = 0; s < kMoeLayers; ++s) {
                    int c = 0;
                    for (int k = 0; k < kTopK; ++k) {
                        const int sl = slot_host[s * kExperts + rec[(static_cast<size_t>(t) * kMoeLayers + s) * kTopK + k]];
                        if (sl >= 0) hl[(static_cast<size_t>(t) * kMoeLayers + s) * kTopK + c++] = sl;
                    }
                    hn[static_cast<size_t>(t) * kMoeLayers + s] = c;
                    nsum += c;
                }
            int *rl = nullptr, *rn = nullptr;
            CK(cudaMalloc(&rl, hl.size() * 4));
            CK(cudaMalloc(&rn, hn.size() * 4));
            CK(cudaMemcpy(rl, hl.data(), hl.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(rn, hn.data(), hn.size() * 4, cudaMemcpyHostToDevice));
            cudaGraph_t g;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int t = 0; t < T; ++t)
                for (int l = 0; l < kLayers; ++l) {
                    if (layer_kind(l) != Kind::moe) continue;
                    const Layer& L = layers[l];
                    const int s = layer_slot(l);
                    const size_t i = static_cast<size_t>(t) * kMoeLayers + s;
                    gemv_r8_moe(hot_up, rl + i * kTopK, rn + i, kInter, kHidden, xn, 0, hh, kInter,
                                R8Dev{L.sh_up.nib, L.sh_up.scl, L.sh_up.gscale}, kSharedInter, kHidden, xn, shh, Epi::relu2, stream);
                    gemv_r8_moe(hot_down, rl + i * kTopK, rn + i, kHidden, kInter, hh, kInter, yexp, kHidden,
                                R8Dev{L.sh_down.nib, L.sh_down.scl, L.sh_down.gscale}, kHidden, kSharedInter, shh, sho, Epi::store,
                                stream);
                }
            CK(cudaStreamEndCapture(stream, &g));
            CK(cudaGraphInstantiate(&ge, g, 0));
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            float best = 1e9f;
            for (int i = 0; i < 4; ++i) {
                cudaEventRecord(e0, stream);
                cudaGraphLaunch(ge, stream);
                cudaEventRecord(e1, stream);
                CK(cudaEventSynchronize(e1));
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                best = std::min(best, ms);
            }
            rout = std::format("replayed GPU expert lists of {} tokens (mean {:.2f} a layer): up + down alone {:.1f} us a layer, "
                               "{:.3f} ms a token\n", T, static_cast<double>(nsum) / (T * kMoeLayers),
                               best * 1e3 / (T * kMoeLayers), best / T);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            cudaGraphExecDestroy(ge);
            cudaGraphDestroy(g);
            cudaFree(rl);
            cudaFree(rn);
        }
        std::stable_sort(sum.begin(), sum.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        std::string out = rout + std::format("profile over {} tokens: {:.2f} ms per token (GPU time between stages)\n", tokens, total / tokens);
        out += "  stage                 a token    share     bytes   rate      at 272 GB/s\n";
        for (const auto& [what, ms] : sum) {
            out += std::format("  {:<18} {:7.3f} ms  {:5.1f} %", what, ms / tokens, ms / total * 100);
            if (const double b = stage_bytes(what); b > 0)
                out += std::format("  {:6.1f} MB  {:3.0f} GB/s  {:6.3f} ms", b * 1e-6, b * tokens / ms * 1e-6, b / 272e6);
            out += "\n";
        }
        for (auto e : prof.ev) cudaEventDestroy(e);
        if (pg) cudaGraphExecDestroy(pg);
        return out;
    }

#ifdef FP4_NH_PREFILL
    // A verify step of r rows (positions *pos .. *pos + r - 1, ids there) as the decode step computes one row: the
    // dense products read their weights once for all rows; each GPU expert chosen by any row once, for all rows;
    // the cores take the rows' cold experts in one job. First the Mamba states are copied and each Mamba layer's
    // in_proj output kept, for the runner's rollback(). Ends with r sampler calls (sout[0 .. r)), *pos += r.
    void enqueue_rows(int r) {
        const bool sside = std::getenv("NIBBLER_SHARED_SERIAL") == nullptr;
        MoeJob* djob = cores ? dev(job) : nullptr;
        MoeDone* ddone = cores ? dev(done) : nullptr;
        uint16_t* demb = dev(emb);
        uint8_t* copy = runner->state_copy();
        float* keep = runner->zx_keep();
        cudaMemcpyAsync(copy, conv, kConvStateBytes, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(copy + kConvStateBytes, ssm, kSsmStateBytes, cudaMemcpyDeviceToDevice, stream);
        embed(demb, ids, pos, x, r, stream);
        for (int l = 0; l < kLayers; ++l) {
            const Layer& L = layers[l];
            rmsnorm(x, L.norm, xn, r, stream);
            const int s = layer_slot(l);
            switch (layer_kind(l)) {
            case Kind::mamba: {
                float* z = keep + static_cast<size_t>(s) * kMaxRows * kMInProj;
                gemv_r8(L.in_proj, xn, kHidden, z, kMInProj, r, Epi::store, stream);
                mamba_conv_rows(L.mw, z, r, conv + static_cast<size_t>(s) * kMConv * 3, xbc, stream);
                mamba_scan_rows_exact(L.mw, z, xbc, r, ssm + static_cast<size_t>(s) * kMHeads * kMHeadDim * kMState, stream);
                gated_norm_rows_f32(L.mw, z, xbc, r, ymn, stream);
                gemv_r8(L.out_proj, ymn, kMInner, x, kHidden, r, Epi::add, stream);
                break;
            }
            case Kind::attn:
                gemv_r8(L.qkv, xn, kHidden, qkvb, kQKV, r, Epi::store, stream);
                attn_step(qkvb, kv_layer(s), pos, opt.max_ctx, part, attn, stream, r);
                gemv_r8(L.o_proj, attn, kQDim, x, kHidden, r, Epi::add, stream);
                break;
            case Kind::moe: {
                // the shared expert on a branch beside the choice and the GPU's experts, as in enqueue()
                cudaStream_t ss = sside ? hstream : stream;
                if (sside) {
                    cudaEventRecord(sfork, stream);
                    cudaStreamWaitEvent(hstream, sfork, 0);
                }
                gemv_r8(L.sh_up, xn, kHidden, shh, kSharedInter, r, Epi::relu2, ss);
                gemv_r8(L.sh_down, shh, kSharedInter, sho, kHidden, r, Epi::store, ss);
                if (sside) cudaEventRecord(sjoin, hstream);
                router_n(L.router, xn, r, rlog, stream);
                topk_rows(rlog, L.bias, r, v_ids, v_wts, v_counts, stream);
                if (route_last) copy_route(v_ids, r, s, dev(route_last), stream);
                if (cores) moe_job_rows(v_ids, v_wts, r, gpu_slot + s * kExperts, xn, s, counter, djob, stream);
                moe_hot_rows(v_ids, v_wts, r, gpu_slot + s * kExperts, v_list, v_n, v_w, stream);
                gemv_r8_list_rows(hot_up, v_list, v_n, r * kTopK, kInter, kHidden, xn, 0, kHidden, v_hh, r * kInter,
                                  kInter, r, Epi::relu2, stream);
                gemv_r8_list_rows(hot_down, v_list, v_n, r * kTopK, kHidden, kInter, v_hh, r * kInter, kInter, v_yexp,
                                  r * kHidden, kHidden, r, Epi::store, stream);
                if (cores) moe_wait(ddone, counter, stream);
                if (sside) cudaStreamWaitEvent(stream, sjoin, 0);
                moe_combine_rows(x, sho, v_yexp, v_w, ddone, r, stream);
                break;
            }
            }
            if (drafter) drafter->tap(l, x, r, stream);
        }
        rmsnorm(x, norm_f, xn, r, stream);
        gemv_r8(lm_head, xn, kHidden, logits, kVocab, r, Epi::store, stream);
        for (int t = 0; t < r; ++t)
            sample_next(logits + static_cast<size_t>(t) * kVocab, kVocab, sparams, ids, pos, prompt_end, dev(sout + t), stream);
    }

    // The same on a machine with every expert on the GPU, from verify.h's kernels: up to 8 rows the plain step's numbers
    // bit for bit, up to kVerifyRows rows, no copy of the Mamba states (they stay before this step; its rows wait in zk
    // and bk), and the kept rows counted on the GPU.
    void enqueue_verify(int r, std::vector<const char*>* stages) {
#ifdef NIBBLER_N1X
        if (chain && r >= 2 && r <= kMaxRows) return enqueue_rows_chain(r, stages);
#endif
        // profiling: the stage that ends here (the shared expert's branch then runs on the step's own path)
        auto mark = [&](const char* what) {
            if (!stages || stages->size() >= kMaxStamps) return;
            stamp(vstamps + stages->size(), stream);
            stages->push_back(what);
        };
        cudaStream_t ss = stages ? stream : hstream;   // the shared expert's branch
        const bool wide = r > kMaxRows;   // on the tensor cores, x split for them first
        auto split = [&](const float* from, int k, const SplitX& to, cudaStream_t st) {
            if (wide) split_rows(from, k, k, r, to, st);
        };
        auto product = [&](const R8& w, const float* from, const SplitX& sx, float* y, int ldy, Epi epi, cudaStream_t st,
                           const VerifyCtl* ctl = nullptr) {
            if (wide) split_gemm(w, sx, r, y, ldy, epi, st, ctl, kVerifyRows);
            else gemv_rows(w, from, y, ldy, r, epi, st, ctl, kVerifyRows);
        };
        mark("start");
        verify_begin(dev(vin), ids, pos, prompt_end, stream);
        embed(dev(emb), ids, pos, x, r, stream);
        mark("embed");
        for (int l = 0; l < kLayers; ++l) {
            const Layer& L = layers[l];
            const int s = layer_slot(l);
            rmsnorm(x, L.norm, xn, r, stream);
            split(xn, kHidden, xs_a, stream);
            mark("norm");
            switch (layer_kind(l)) {
            case Kind::mamba: {
                float* z = zk + static_cast<size_t>(s) * 2 * kVerifyRows * kMInProj;
                float* b = bk + static_cast<size_t>(s) * 2 * kVerifyRows * kMConv;
                product(L.in_proj, xn, xs_a, z, kMInProj, Epi::store, stream, vctl);
                mark("mamba in_proj");
                verify_conv(L.mw, z, r, conv + static_cast<size_t>(s) * kMConv * 3, b, vctl, stream);
                mark("mamba conv");
                verify_scan(L.mw, z, b, r, ssm + static_cast<size_t>(s) * kMHeads * kMHeadDim * kMState, ym, vctl, stream);
                mark("mamba scan");
                verify_gated_norm(L.mw, z, ym, r, ymn, vctl, stream);
                mark("mamba gated norm");
                split(ymn, kMInner, xs_a, stream);
                product(L.out_proj, ymn, xs_a, x, kHidden, Epi::add, stream);
                mark("mamba out_proj");
                break;
            }
            case Kind::attn:
                product(L.qkv, xn, xs_a, qkvb, kQKV, Epi::store, stream);
                mark("attn qkv");
                if (wide) attn_rows(qkvb, kv_layer(s), pos, r, v_part, attn, stream);
                else attn_step(qkvb, kv_layer(s), pos, opt.max_ctx, part, attn, stream, r);
                mark("attn step");
                split(attn, kQDim, xs_a, stream);
                product(L.o_proj, attn, xs_a, x, kHidden, Epi::add, stream);
                mark("attn o_proj");
                break;
            case Kind::moe:
                if (!stages) {
                    cudaEventRecord(sfork, stream);
                    cudaStreamWaitEvent(hstream, sfork, 0);
                }
                product(L.sh_up, xn, xs_a, shh, kSharedInter, Epi::relu2, ss);
                split(shh, kSharedInter, xs_b, ss);
                product(L.sh_down, shh, xs_b, sho, kHidden, Epi::store, ss);
                if (!stages) cudaEventRecord(sjoin, hstream);
                mark("moe shared");
                router_many(L.router, xn, r, rlog, stream);
                mark("moe router");
                topk_rows(rlog, L.bias, r, v_ids, v_wts, v_counts, stream);
                moe_items(v_ids, r, wide ? kSplitItemRows : kItemRows, gpu_slot + s * kExperts, v_items, v_n, stream);
                if (stages) cudaMemcpyAsync(vstamps + kMaxStamps + s, v_n, 4, cudaMemcpyDeviceToDevice, stream);
                mark("moe choice");
                if (wide) split_up_items(hot_up, v_items, v_n, xs_a, v_hh, stream);
                else moe_up_items(hot_up, v_items, v_n, xn, v_hh, stream);
                mark("moe up");
                if (wide) {
                    split_rows(v_hh, kInter, kInter, r * kTopK, xs_h, stream);
                    split_down_items(hot_down, v_items, v_n, xs_h, v_yexp, stream);
                } else {
                    moe_down_items(hot_down, v_items, v_n, v_hh, v_yexp, stream);
                }
                mark("moe down");
                if (!stages) cudaStreamWaitEvent(stream, sjoin, 0);
                moe_combine_items(x, sho, v_yexp, v_wts, r, stream);
                mark("moe combine");
                break;
            }
            if (drafter) {
                drafter->tap(l, x, r, stream);
                mark("drafter's taps");
            }
        }
        rmsnorm(x, norm_f, xn, r, stream);
        mark("norm");
        split(xn, kHidden, xs_a, stream);
        product(lm_head, xn, xs_a, logits, kVocab, Epi::store, stream);
        mark("head");
        for (int t = 0; t < r; t += kSampleRows)   // a call goes on at the place and draw where the one before ended
            sample_rows(logits + static_cast<size_t>(t) * kVocab, kVocab, std::min(kSampleRows, r - t), sparams, ids, pos,
                        prompt_end, dev(sout + t), stream);
        verify_accept(dev(vin), dev(sout), r, ids, pos, prompt_end, sparams, vctl, stream);
        mark("sample");
    }

    void enqueue_commit() {
        for (int l = 0; l < kLayers; ++l) {
            if (layer_kind(l) != Kind::mamba) continue;
            const int s = layer_slot(l);
            const float* z = zk + static_cast<size_t>(s) * 2 * kVerifyRows * kMInProj;
            float* b = bk + static_cast<size_t>(s) * 2 * kVerifyRows * kMConv;
            verify_conv(layers[l].mw, z, 0, conv + static_cast<size_t>(s) * kMConv * 3, b, vctl, stream);
            verify_scan(layers[l].mw, z, b, 0, ssm + static_cast<size_t>(s) * kMHeads * kMHeadDim * kMState, ym, vctl, stream);
        }
        verify_committed(vctl, stream);
    }

    // The rows the last verify step kept into the Mamba states, for everything that reads the states but a verify step.
    Result<void> commit() {
        if constexpr (kRowSteps) {
            if (!pending) return {};
            FP4_TRY(slot_graph(cgraph, cgraph_slot, [&] { enqueue_commit(); }));
            if (!cgraph) {
                CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                enqueue_commit();
                cudaGraph_t g = nullptr;
                CK(cudaStreamEndCapture(stream, &g));
                CK(cudaGraphInstantiate(&cgraph, g, 0));
                cudaGraphDestroy(g);
            }
            CK(cudaGraphLaunch(cgraph, stream));
            pending = false;
        }
        return {};
    }

    Result<cudaGraphExec_t> verify_graph(int r) {
        cudaGraphExec_t& ge = vprof ? vpgraph[r] : vgraph[r];
        if (ge) {
            if (vprof && vpgraph_slot[r] != slot_used) vstage[r].clear();
            FP4_TRY(slot_graph(ge, (vprof ? vpgraph_slot : vgraph_slot)[r], [&] { enqueue_verify(r, vprof ? &vstage[r] : nullptr); }));
            return ge;
        }
        (vprof ? vpgraph_slot : vgraph_slot)[r] = slot_used;
        if (vprof && !vstamps) CK(cudaMalloc(&vstamps, (kMaxStamps + kMoeLayers) * 8));   // and the expert reads of each layer
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        if constexpr (kRowSteps) enqueue_verify(r, vprof ? &vstage[r] : nullptr);
        else enqueue_rows(r);
        cudaGraph_t g = nullptr;
        CK(cudaStreamEndCapture(stream, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        cudaGraphDestroy(g);
        return ge;
    }

    // Adds the stamps of the verify step of r rows that just finished to its table.
    Result<void> read_stamps(int r, double host_ms) {
        const auto& st = vstage[r];
        std::vector<uint64_t> t(st.size());
        CK(cudaMemcpy(t.data(), vstamps, t.size() * 8, cudaMemcpyDeviceToHost));
        for (size_t i = 1; i < t.size(); ++i) {
            const double ms = static_cast<double>(t[i] - t[i - 1]) * 1e-6;
            auto& v = vsum[r];
            auto it = std::find_if(v.begin(), v.end(), [&](const auto& p) { return p.first == st[i]; });
            if (it == v.end()) v.push_back({st[i], ms});
            else it->second += ms;
            vgpu_ms[r] += ms;
        }
        if constexpr (kRowSteps) {
            uint64_t reads[kMoeLayers];
            CK(cudaMemcpy(reads, vstamps + kMaxStamps, sizeof reads, cudaMemcpyDeviceToHost));
            for (const uint64_t n : reads) vreads[r] += static_cast<uint32_t>(n);
        }
        vhost_ms[r] += host_ms;
        ++vsteps[r];
        return {};
    }
#endif

    // The chain's waiting tokens into the Mamba states (forget: the states are about to be replaced), before anything but
    // the chain reads them. A step launched without plan_step() afterwards stores its states.
    Result<void> settle(bool forget = false) {
#ifdef NIBBLER_N1X
        if ((pend > 0 || raw > 0) && !forget) {
            MambaW w[kMambaLayers];
            for (int l = 0; l < kLayers; ++l)
                if (layer_kind(l) == Kind::mamba) w[layer_slot(l)] = layers[l].mw;
            step_settle(w, slog, craw, StepIn{pend, 1, first, raw}, conv, ssm, stream);
            CK(cudaGetLastError());
        }
        pend = raw = first = alone = 0;
        *step_in = {0, 1, 0, 0};
#endif
        (void)forget;
        return {};
    }

    Result<void> build_graph() {
        if (graph) cudaGraphExecDestroy(graph);
        graph = nullptr;
        graph_slot = slot_used;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        enqueue(nullptr);
        cudaGraph_t g = nullptr;
        CK(cudaStreamEndCapture(stream, &g));
        CK(cudaGraphInstantiate(&graph, g, 0));
        cudaGraphDestroy(g);
        return {};
    }

    // ---- several sequences
    uint64_t id_stride() const { return static_cast<uint64_t>(opt.max_ctx) + 16; }

    // A graph of the path for one sequence before it runs: made for another slot, its nodes get this one's addresses.
    template <class F>
    Result<void> slot_graph(cudaGraphExec_t& ge, int& bound, F&& launches) {
        if constexpr (kRowSteps) {
            if (!ge || bound == slot_used) return {};
            FP4_TRY(SlotBatch::capture(stream, ge, launches));
            bound = slot_used;
        }
        return {};
    }

    Result<void> build_batch() {
        slot0.ids = ids, slot0.conv = conv, slot0.ssm = ssm;
        slot0.kc = kc, slot0.vc = vc, slot0.k8 = k8, slot0.v8 = v8, slot0.ks = ks, slot0.vs = vs;
        BatchCtx c;
        c.stream = stream, c.side = hstream, c.fork = sfork, c.join = sjoin;
        c.layers = layers, c.norm_f = norm_f, c.lm_head = lm_head, c.emb = dev(emb);
        c.hot_up = hot_up, c.hot_down = hot_down, c.gpu_slot = gpu_slot;
        c.x = x, c.xn = xn, c.ym = ym, c.ymn = ymn, c.qkv = qkvb, c.attn = attn, c.part = part, c.v_part = v_part;
        c.rlog = rlog, c.shh = shh, c.sho = sho, c.logits = logits;
        c.v_ids = v_ids, c.v_counts = v_counts, c.v_n = v_n, c.v_wts = v_wts, c.v_hh = v_hh, c.v_yexp = v_yexp;
#ifdef NIBBLER_N1X
        c.pool = pool;
#endif
        c.units = v_units, c.sync = batch_sync, c.log = batch_log, c.raw = batch_raw, c.zs = zx;
        CK(cudaMemset(batch_sync, 0, kRowSyncWords * 4));
        CK(cudaMemset(batch_sync, 0xff, 4));
        c.v_items = v_items, c.xs_a = xs_a, c.xs_b = xs_b, c.xs_h = xs_h, c.zk = zk, c.bk = bk;
        c.tab = batch_tab, c.sout = sout, c.conv = conv, c.ssm = ssm, c.kv = kv_layer(0), c.ids = ids;
        c.max_ctx = opt.max_ctx, c.id_stride = static_cast<int>(id_stride()), c.slots = opt.slots;
        if (drafter) c.taps = drafter->cells();
        auto b = SlotBatch::create(c);
        if (!b) return fail_with("the batched step", b.error());
        slot_batch = b->release();
        for (auto& q : slot_batch->seq) q.sample = greedy();
        return {};
    }

    // The sequence in use as the host's record of it: what the graphs keep on the GPU is read back.
    Result<void> put_away() {
        if constexpr (kRowSteps) {
            if (slot_used < 0) return {};
            FP4_TRY(settle());   // the plain steps' log is one for all slots: empty before another one steps
            FP4_TRY(commit());
            SlotBatch::Seq& q = slot_batch->seq[slot_used];
            q.position = position;
            q.settled();
            CK(cudaMemcpyAsync(&q.next, ids + position, 4, cudaMemcpyDeviceToHost, stream));
            CK(cudaMemcpyAsync(&q.sample, sparams, sizeof q.sample, cudaMemcpyDeviceToHost, stream));
            CK(cudaStreamSynchronize(stream));
            slot_used = -1;
        }
        return {};
    }

    Result<void> use(int slot) {
        if (slot < 0 || slot >= opt.slots) return fail("slot {} of {}", slot, opt.slots);
        if (slot == slot_used) return {};
        if constexpr (kRowSteps) {
            FP4_TRY(put_away());
            FP4_TRY(slot_batch->commit());
            const size_t s = static_cast<size_t>(slot), at = s * kAttnLayers * opt.max_ctx;
            ids = const_cast<int*>(slot0.ids) + s * id_stride();
            conv = slot0.conv + s * (kConvStateBytes / 4);
            ssm = slot0.ssm + s * (kSsmStateBytes / 4);
            if (opt.kv8) k8 = slot0.k8 + at * kKVDim, v8 = slot0.v8 + at * kKVDim, ks = slot0.ks + at * 4, vs = slot0.vs + at * 4;
            else kc = slot0.kc + at * kKVDim, vc = slot0.vc + at * kKVDim;
            if (drafter) drafter->use(slot);
#ifdef FP4_NH_PREFILL
            if (runner) {
                PrefillCtx p;
                p.ids = ids, p.conv = conv, p.ssm = ssm;
                p.kc = kc, p.vc = vc, p.k8 = k8, p.v8 = v8, p.ks = ks, p.vs = vs;
                runner->point(p);
            }
#endif
            const SlotBatch::Seq& q = slot_batch->seq[slot];
            position = q.position;
            CK(cudaMemcpyAsync(ids + position, &q.next, 4, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(prompt_end, &position, 4, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(sparams, &q.sample, sizeof q.sample, cudaMemcpyHostToDevice, stream));
            set_pos(pos, position, stream);
            CK(cudaStreamSynchronize(stream));
            slot_used = slot;
        }
        return {};
    }

    Result<void> reset() {
        FP4_TRY(settle(true));
        CK(cudaMemsetAsync(conv, 0, static_cast<size_t>(kMambaLayers) * kMConv * 3 * 4, stream));
        CK(cudaMemsetAsync(ssm, 0, static_cast<size_t>(kMambaLayers) * kMHeads * kMHeadDim * kMState * 4, stream));
        set_pos(pos, 0, stream);
        CK(cudaStreamSynchronize(stream));
        position = 0;
        if (drafter) drafter->reset();
        if constexpr (kRowSteps) {
            CK(cudaMemsetAsync(vctl, 0, sizeof(VerifyCtl), stream));
            pending = false;
        }
        return {};
    }
};

StateSnapshot::~StateSnapshot() {
    if (host_) cudaFreeHost(host_);
}
StateSnapshot& StateSnapshot::operator=(StateSnapshot&& o) noexcept {
    if (this != &o) {
        if (host_) cudaFreeHost(host_);
        host_ = o.host_;
        position = o.position;
        draw = o.draw;
        o.host_ = nullptr;
        o.position = -1;
    }
    return *this;
}

namespace {
constexpr uint64_t kLogitsBytes = kVocab * 4ull;
}  // namespace

uint64_t StateSnapshot::bytes() {
    constexpr uint64_t kPiece = 2ull << 20;   // the driver pins whole pieces of 2 MiB: the plan counts what is taken
    return (kConvStateBytes + kSsmStateBytes + kLogitsBytes + kPiece - 1) / kPiece * kPiece;
}

Result<void> Model::save(StateSnapshot& snap) {
    Impl& m = *impl_;
    FP4_TRY(m.settle());
    FP4_TRY(m.commit());
    if (!snap.host_) CK(cudaHostAlloc(reinterpret_cast<void**>(&snap.host_), StateSnapshot::bytes(), cudaHostAllocDefault));
    CK(cudaMemcpyAsync(snap.host_, m.conv, kConvStateBytes, cudaMemcpyDeviceToHost, m.stream));
    CK(cudaMemcpyAsync(snap.host_ + kConvStateBytes, m.ssm, kSsmStateBytes, cudaMemcpyDeviceToHost, m.stream));
    CK(cudaMemcpyAsync(snap.host_ + kConvStateBytes + kSsmStateBytes, m.logits + static_cast<size_t>(m.logits_row) * kVocab,
                       kLogitsBytes, cudaMemcpyDeviceToHost, m.stream));
    CK(cudaStreamSynchronize(m.stream));
    snap.position = m.position;
    snap.draw = m.prompt_draw;
    return {};
}

Result<void> Model::restore(const StateSnapshot& snap) {
    Impl& m = *impl_;
    if (!snap.host_ || snap.position < 0) return fail("restore from an empty snapshot");
    FP4_TRY(m.settle(true));
    FP4_TRY(m.commit());   // so that nothing waits any more
    CK(cudaMemcpyAsync(m.conv, snap.host_, kConvStateBytes, cudaMemcpyHostToDevice, m.stream));
    CK(cudaMemcpyAsync(m.ssm, snap.host_ + kConvStateBytes, kSsmStateBytes, cudaMemcpyHostToDevice, m.stream));
    set_pos(m.pos, snap.position, m.stream);
    CK(cudaStreamSynchronize(m.stream));
    m.position = snap.position;
    if (m.drafter) m.drafter->restore(snap.position);
    return {};
}

Result<int> Model::choose_again(const StateSnapshot& snap, SampleParams p) {
    Impl& m = *impl_;
    if (!snap.host_ || snap.position < 1 || snap.position != m.position) return fail("choose_again without its snapshot");
    p.step = snap.draw;
    FP4_TRY(m.set_sampling(p));
    CK(cudaMemcpyAsync(m.logits, snap.host_ + kConvStateBytes + kSsmStateBytes, kLogitsBytes, cudaMemcpyHostToDevice, m.stream));
    CK(cudaMemcpyAsync(m.prompt_end, &m.position, 4, cudaMemcpyHostToDevice, m.stream));
    set_pos(m.pos, m.position - 1, m.stream);   // the sampler moves it on, as after a prompt's last row
    sample_next(m.logits, kVocab, m.sparams, m.ids, m.pos, m.prompt_end, m.dev(m.sout), m.stream);
    CK(cudaStreamSynchronize(m.stream));
    m.logits_row = 0;
    m.route_rows = 0;
    return m.sout->token;
}

Result<void> Model::put_ids(int p0, std::span<const int32_t> ids) {
    Impl& m = *impl_;
    if (p0 < 0 || p0 + static_cast<int64_t>(ids.size()) > m.opt.max_ctx) return fail("put_ids: {} from {}", ids.size(), p0);
    CK(cudaMemcpy(m.ids + p0, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    if (m.drafter) m.drafter->forget(p0 + static_cast<int>(ids.size()));
    return {};
}

Result<void> Model::kv_save(int p0, int p1, uint8_t* host, bool wait) {
    Impl& m = *impl_;
    if (p0 < 0 || p1 < p0 || p1 > m.opt.max_ctx) return fail("kv_save: positions {} to {}", p0, p1);
    const size_t n = static_cast<size_t>(p1 - p0);
    for (const Impl::KvPart& a : m.kv_parts())
        for (int l = 0; l < kAttnLayers; ++l, host += n * a.row)
            CK(cudaMemcpyAsync(host, a.gpu + (static_cast<size_t>(l) * m.opt.max_ctx + p0) * a.row, n * a.row,
                               cudaMemcpyDeviceToHost, m.stream));
    if (wait) CK(cudaStreamSynchronize(m.stream));
    return {};
}

Result<void> Model::kv_load(int p0, int p1, const uint8_t* host, bool wait) {
    Impl& m = *impl_;
    if (p0 < 0 || p1 < p0 || p1 > m.opt.max_ctx) return fail("kv_load: positions {} to {}", p0, p1);
    const size_t n = static_cast<size_t>(p1 - p0);
    for (const Impl::KvPart& a : m.kv_parts())
        for (int l = 0; l < kAttnLayers; ++l, host += n * a.row)
            CK(cudaMemcpyAsync(a.gpu + (static_cast<size_t>(l) * m.opt.max_ctx + p0) * a.row, host, n * a.row,
                               cudaMemcpyHostToDevice, m.stream));
    if (wait) CK(cudaStreamSynchronize(m.stream));
    return {};
}

Result<void> Model::wait_copies() {
    CK(cudaStreamSynchronize(impl_->stream));
    return {};
}

Result<MemoryUse> Model::plan(const ModelOptions& opt, uint64_t free_bytes) {
    Model m;
    m.impl_->opt = opt;
    FP4_TRY(m.impl_->load(&free_bytes));
    return m.impl_->mem;
}
const MemoryUse& Model::memory() const { return impl_->mem; }

Model::Model() : impl_(new Impl) {}
Model::~Model() = default;

Result<std::unique_ptr<Model>> Model::load(const ModelOptions& opt) {
    std::unique_ptr<Model> m(new Model);
    m->impl_->opt = opt;
    FP4_TRY(m->impl_->load());
    FP4_TRY(m->impl_->reset());
    return m;
}

int Model::slots() const { return impl_->opt.slots; }
Result<void> Model::use(int slot) { return impl_->use(slot); }

Result<void> Model::batch(std::span<BatchPart> parts) {
    if constexpr (kRowSteps) {
        Impl& m = *impl_;
        if (!m.slot_batch) return fail("a batched step of a model with one slot");
        FP4_TRY(m.put_away());
        for (size_t i = 0; i < parts.size(); ++i) {
            const BatchPart& p = parts[i];
            if (p.slot < 0 || p.slot >= m.opt.slots) return fail("slot {} of {}", p.slot, m.opt.slots);
            for (size_t j = 0; j < i; ++j)
                if (parts[j].slot == p.slot) return fail("slot {} twice in a step", p.slot);
            const int at = m.slot_batch->seq[p.slot].position;
            if (at < 1) return fail("slot {} has no sequence", p.slot);
            if (at + static_cast<int>(p.drafts.size()) + 2 >= m.opt.max_ctx) return fail("the context is full");
        }
        FP4_TRY(m.slot_batch->step(parts));
        for (const BatchPart& p : parts) {
            if (!m.drafter) break;
            m.drafter->use(p.slot);
            FP4_TRY(m.drafter->keep_up(m.slot_batch->seq[p.slot].position));
        }
        return {};
    } else {
        (void)parts;
        return fail("this build writes one sequence at a time");
    }
}
const SampleOut& Model::batch_sample(int row) const { return impl_->sout[row]; }
Result<void> Model::batch_logits(int row, std::vector<float>& out) {
    out.resize(kVocab);
    CK(cudaMemcpy(out.data(), impl_->logits + static_cast<size_t>(row) * kVocab, kVocab * 4ull, cudaMemcpyDeviceToHost));
    return {};
}
Result<void> Model::set_next(int slot, int token) {
    if (slot == impl_->slot_used) return set_next(token);
    if constexpr (kRowSteps) impl_->slot_batch->seq[slot].next = token;
    return {};
}

Result<void> Model::copy_from(int slot, int n) {
    Impl& m = *impl_;
    if (m.slot_used < 0 || slot < 0 || slot >= m.opt.slots || slot == m.slot_used || n < 0 || n > m.opt.max_ctx)
        return fail("copy_from slot {}, {} positions", slot, n);
    const auto by = static_cast<ptrdiff_t>(slot - m.slot_used);
    for (const Impl::KvPart& a : m.kv_parts())
        for (int l = 0; l < kAttnLayers; ++l) {
            uint8_t* to = a.gpu + static_cast<size_t>(l) * m.opt.max_ctx * a.row;
            const uint8_t* from = to + by * static_cast<ptrdiff_t>(static_cast<size_t>(kAttnLayers) * m.opt.max_ctx * a.row);
            CK(cudaMemcpyAsync(to, from, static_cast<size_t>(n) * a.row, cudaMemcpyDeviceToDevice, m.stream));
        }
    CK(cudaMemcpyAsync(m.ids, m.ids + by * static_cast<ptrdiff_t>(m.id_stride()), static_cast<size_t>(n) * 4, cudaMemcpyDeviceToDevice, m.stream));
    if (m.drafter) FP4_TRY(m.drafter->copy_from(slot, n));
    CK(cudaStreamSynchronize(m.stream));
    return {};
}

const LoadReport& Model::report() const { return impl_->rep; }
Result<void> Model::reset() { return impl_->reset(); }
Result<void> Model::use_chain(bool on) {
#ifdef NIBBLER_N1X
    Impl& m = *impl_;
    FP4_TRY(m.settle());
    FP4_TRY(m.commit());
    CK(cudaStreamSynchronize(m.stream));
    if (m.chain != on)   // captured anew at their next use
        for (auto* graphs : {m.vgraph, m.vpgraph})
            for (int r = 2; r <= kMaxRows; ++r)
                if (cudaGraphExec_t& g = graphs[r]; g) cudaGraphExecDestroy(g), g = nullptr;
    m.chain = on;
    return m.build_graph();
#else
    if (on) return fail("the chain step is the N1X's");
    return {};
#endif
}

int Model::position() const { return impl_->position; }
int Model::position(int slot) const {
    if constexpr (kRowSteps)
        if (slot != impl_->slot_used) return impl_->slot_batch->seq[slot].position;
    return impl_->position;
}
double Model::cpu_busy_seconds() const { return impl_->cpu ? impl_->cpu->busy_seconds() : 0.0; }
uint64_t Model::cpu_jobs() const { return impl_->cpu ? impl_->cpu->jobs_served() : 0; }
std::string Model::cpu_report() const { return impl_->cpu ? impl_->cpu->report() : std::string(); }
std::string Model::cpu_rows_report() const { return impl_->cpu ? impl_->cpu->rows_report() : std::string(); }
std::vector<uint8_t> Model::decode_trace(int p0, int p1) const {
    std::vector<uint8_t> v;
    if (!impl_->opt.route_trace || p0 < 0 || p1 <= p0 || p1 > impl_->opt.max_ctx) return v;
    v.resize(static_cast<size_t>(p1 - p0) * kMoeLayers * kTopK);
    cudaStreamSynchronize(impl_->stream);
    if (cudaMemcpy(v.data(), impl_->route_trace + static_cast<size_t>(p0) * kMoeLayers * kTopK, v.size(),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
        v.clear();
    return v;
}
std::vector<uint32_t> Model::gpu_experts_hist() const {
    std::vector<uint32_t> h(7);
    cudaMemcpy(h.data(), impl_->gpu_n_hist, 7 * 4, cudaMemcpyDeviceToHost);
    return h;
}

std::vector<uint32_t> Model::decode_routing() const {
    std::vector<uint32_t> v(static_cast<size_t>(kMoeLayers) * kExperts);
    cudaStreamSynchronize(impl_->stream);
    if (cudaMemcpy(v.data(), impl_->route_counts, v.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) v.clear();
    return v;
}
std::string Model::prompt_report() const {
#ifdef FP4_NH_PREFILL
    if (impl_->runner) return impl_->runner->report();
#endif
    return {};
}
void Model::hint_stats(uint64_t& jobs, uint64_t& guessed, uint64_t& needed, uint64_t& hit) const {
    const CpuMoe::HintStats h = impl_->cpu ? impl_->cpu->hint_stats() : CpuMoe::HintStats{};
    jobs = h.jobs, guessed = h.guessed, needed = h.needed, hit = h.hit;
}

Result<int> Model::prefill(std::span<const int32_t> ids, [[maybe_unused]] int more) {
    Impl& m = *impl_;
    if (ids.empty()) return fail("empty prompt");
    if (m.position + static_cast<int>(ids.size()) + 1 >= m.opt.max_ctx) return fail("the prompt does not fit the context");
    FP4_TRY(m.settle());
    FP4_TRY(m.commit());
    m.route_rows = 0;   // a prompt's choices are not decode's
    m.logits_row = 0;
    m.prompt_draw = static_cast<uint32_t>(ids.size() - 1);   // the short ways below draw once a row
#ifdef FP4_NH_PREFILL
    const bool path = m.runner && static_cast<int>(ids.size()) >= m.opt.prefill_min;
    if (path) m.drop_lent();   // the prompt path's memory is its own again
#endif
    m.refresh_cold_rank();
    CK(cudaMemcpyAsync(m.ids + m.position, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice, m.stream));
    const int end = m.position + static_cast<int>(ids.size());
    CK(cudaMemcpyAsync(m.prompt_end, &end, 4, cudaMemcpyHostToDevice, m.stream));
#ifdef FP4_NH_PREFILL
    if (path) {
        m.prompt_draw = 0;
        if (m.drafter) FP4_TRY(m.drafter->prompt_begin(m.position, end, more));
        FP4_TRY(m.runner->run(m.position, static_cast<int>(ids.size()), m.last_x));   // synchronises its stream
        if (m.drafter) m.drafter->prompt_end();
        m.lend_open = m.n_lend > 0;
        // the head on the last row, then the next id as the decode step leaves it (ids[end], *pos = end)
        set_pos(m.pos, end - 1, m.stream);
        rmsnorm(m.last_x, m.norm_f, m.xn, 1, m.stream);
        gemv_r8(m.lm_head, m.xn, kHidden, m.logits, kVocab, 1, Epi::store, m.stream);
        sample_next(m.logits, kVocab, m.sparams, m.ids, m.pos, m.prompt_end, m.dev(m.sout), m.stream);
        CK(cudaStreamSynchronize(m.stream));
        m.position = end;
        return m.sout->token;
    }
#endif
#ifdef FP4_NH_PREFILL
    // Short prompts: the verify graphs, up to 8 rows a launch with the cold experts on the cores (the prompt path
    // streams every cold expert over PCIe once per chunk, about a second whatever the length). Inside the prompt the
    // sampler keeps the prompt's ids; the last row's choice is the next token.
    if (m.runner && m.opt.verify_graph && (kRowSteps || m.runner->state_copy())) {
        m.wake_cores();
        if constexpr (kRowSteps) m.vin->k = 0, m.vin->sure = kVerifyRows, m.pending = true;
        int last_rows = 0;
#ifdef NIBBLER_N1X
        if (m.chain) m.pending = false;
#endif
        for (int at = m.position; at < end; at += kMaxRows) {
            last_rows = std::min(kMaxRows, end - at);
#ifdef NIBBLER_N1X
            if (m.chain) {   // the host's word to a step is written while none runs
                CK(cudaStreamSynchronize(m.stream));
                cudaGraphExec_t g = nullptr;
                if (last_rows == 1) {
                    FP4_TRY(m.slot_graph(m.graph, m.graph_slot, [&] { m.enqueue(nullptr); }));
                    g = m.graph;
                    m.plan_step();
                } else {
                    auto v = m.verify_graph(last_rows);
                    if (!v) return std::unexpected(v.error());
                    g = *v;
                    m.plan_rows(last_rows);
                    m.keep_rows(last_rows);
                }
                CK(cudaGraphLaunch(g, m.stream));
                if (m.drafter) FP4_TRY(m.drafter->keep_up(at + last_rows));
                continue;
            }
#endif
            auto g = m.verify_graph(last_rows);
            if (!g) return std::unexpected(g.error());
            CK(cudaGraphLaunch(*g, m.stream));
            if (m.drafter) FP4_TRY(m.drafter->keep_up(at + last_rows));   // its cells hold fewer rows than such a prompt may have
        }
        CK(cudaStreamSynchronize(m.stream));
        m.position = end;
        if (last_rows > 1) m.sout[0] = m.sout[last_rows - 1];   // last_sample() reads element 0
        m.logits_row = last_rows - 1;
        return m.sout->token;
    }
#endif
    m.wake_cores();
    FP4_TRY(m.slot_graph(m.graph, m.graph_slot, [&] { m.enqueue(nullptr); }));
    for (size_t i = 0; i < ids.size(); ++i) {
        CK(cudaGraphLaunch(m.graph, m.stream));
        if (m.drafter) FP4_TRY(m.drafter->keep_up(m.position + static_cast<int>(i) + 1));
    }
    CK(cudaStreamSynchronize(m.stream));
    m.position = end;
    return m.sout->token;
}

Result<int> Model::step() {
    Impl& m = *impl_;
    if (m.position + 2 >= m.opt.max_ctx) return fail("the context is full");
    FP4_TRY(m.commit());
    m.swap_tick();
    m.wake_cores();
    FP4_TRY(m.slot_graph(m.graph, m.graph_slot, [&] { m.enqueue(nullptr); }));
#ifdef NIBBLER_N1X
    if (m.chain) m.plan_step();
#endif
    CK(cudaGraphLaunch(m.graph, m.stream));
    CK(cudaStreamSynchronize(m.stream));
    m.route_rows = m.route_last ? 1 : 0;
    m.logits_row = 0;
    ++m.position;
    if (m.drafter) FP4_TRY(m.drafter->keep_up(m.position));
    return m.sout->token;
}

Result<void> Model::verify(std::span<const int32_t> drafts, std::vector<int32_t>& out) {
    Impl& m = *impl_;
    const int k = static_cast<int>(drafts.size());
#ifdef FP4_NH_PREFILL
    if (!m.runner) return fail("verify needs the prompt path");
    if (k < 1 || k >= most_rows()) return fail("verify {} drafts (1 .. {})", k, most_rows() - 1);
    if (m.position + k + 2 >= m.opt.max_ctx) return fail("the context is full");
#ifdef NIBBLER_N1X
    const bool rows = m.chain && k + 1 <= kMaxRows;   // rows.cu's chain takes the waiting tokens itself, but not verify.cu's
#else
    const bool rows = false;
#endif
    if (rows) FP4_TRY(m.commit());
    else FP4_TRY(m.settle());
    const int p = m.position;   // ids[p] is the token returned last, not yet through the layers; *pos == p
    if constexpr (kRowSteps) {
        const auto t0 = std::chrono::steady_clock::now();
        auto g = m.verify_graph(k + 1);
        if (!g) return std::unexpected(g.error());
        m.vin->k = k;
        std::copy(drafts.begin(), drafts.end(), m.vin->drafts);
#ifdef NIBBLER_N1X
        if (rows) m.plan_rows(k + 1);
#endif
        CK(cudaGraphLaunch(*g, m.stream));
        CK(cudaStreamSynchronize(m.stream));
        m.pending = !rows;
        if (m.vprof)
            FP4_TRY(m.read_stamps(k + 1, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()));
        int a = 0;   // as verify_accept counted them
        while (a < k && m.sout[a].token == drafts[a]) out.push_back(drafts[a++]);
        out.push_back(m.sout[a].token);
#ifdef NIBBLER_N1X
        if (rows) m.keep_rows(a + 1);
#endif
        m.position = p + a + 1;
        m.logits_row = a;
        if (m.drafter) FP4_TRY(m.drafter->keep_up(m.position));
        return {};
    }
    CK(cudaMemcpyAsync(m.ids + p + 1, drafts.data(), static_cast<size_t>(k) * 4, cudaMemcpyHostToDevice, m.stream));
    const int end = p + k + 1;   // rows 0 .. k-1 predict positions whose ids are the drafts: the sampler keeps them
    CK(cudaMemcpyAsync(m.prompt_end, &end, 4, cudaMemcpyHostToDevice, m.stream));
    if (k + 1 > kVerifyRows) return m.verify_wide(drafts, out);
    m.swap_tick();
    if (m.opt.verify_graph && m.runner->state_copy()) {
        auto g = m.verify_graph(k + 1);
        if (!g) return std::unexpected(g.error());
        m.wake_cores();
        CK(cudaGraphLaunch(*g, m.stream));
        m.route_rows = m.route_last ? k + 1 : 0;   // read at the next tick, after this step's sync
    } else {
        m.wake_cores();
        FP4_TRY(m.runner->run_small(p, k + 1));
        rmsnorm(m.runner->hidden(), m.norm_f, m.xn, k + 1, m.stream);
        gemv_r8(m.lm_head, m.xn, kHidden, m.logits, kVocab, k + 1, Epi::store, m.stream);
        for (int r = 0; r <= k; ++r)
            sample_next(m.logits + static_cast<size_t>(r) * kVocab, kVocab, m.sparams, m.ids, m.pos, m.prompt_end,
                        m.dev(m.sout + r), m.stream);
    }
    CK(cudaStreamSynchronize(m.stream));
    // Row r's choice is the token after drafts[0 .. r): drafts are kept while the model chose them itself.
    int a = 0;
    while (a < k && m.sout[a].token == drafts[a]) ++a;
    for (int i = 0; i < a; ++i) out.push_back(drafts[i]);
    const int c = m.sout[a].token;
    out.push_back(c);
    if (a < k) {
        const int np = p + a + 1;
        CK(cudaMemcpyAsync(m.ids + np, &c, 4, cudaMemcpyHostToDevice, m.stream));
        CK(cudaMemcpyAsync(m.prompt_end, &np, 4, cudaMemcpyHostToDevice, m.stream));
        set_pos(m.pos, np, m.stream);
        m.runner->rollback(a + 1);
        CK(cudaStreamSynchronize(m.stream));
    }
    m.position = p + a + 1;
    m.logits_row = a;
    if (m.drafter) FP4_TRY(m.drafter->keep_up(m.position));
    return {};
#else
    (void)out;
    return fail("verify {} drafts: built without the prompt path", k);
#endif
}

void Model::prompt_exact_parts([[maybe_unused]] int parts) {
#ifdef FP4_NH_PREFILL
    if (impl_->runner) impl_->runner->exact_parts(parts);
#endif
}

int Model::most_rows() const {
#ifdef FP4_NH_PREFILL
    if (impl_->runner) return std::max(kVerifyRows, impl_->runner->wide_rows());
#endif
    return kVerifyRows;
}

bool Model::has_drafter() const { return impl_->drafter != nullptr; }
Result<void> Model::draft([[maybe_unused]] std::span<const int> slots, [[maybe_unused]] std::span<df::Out> out) {
    if constexpr (kRowSteps) {
        Impl& m = *impl_;
        if (!m.drafter || !m.slot_batch) return fail("no draft model for several slots");
        FP4_TRY(m.put_away());
        DFlash::Ask asks[kMaxSlots];
        if (slots.size() > std::size(asks)) return fail("drafts for {} slots", slots.size());
        for (size_t i = 0; i < slots.size(); ++i) asks[i] = {slots[i], m.slot_batch->seq[slots[i]].position, m.slot_batch->seq[slots[i]].next};
        return m.drafter->draft_many(std::span<const DFlash::Ask>(asks, slots.size()), out);
    } else {
        return fail("this build writes one sequence at a time");
    }
}
Result<const df::Out*> Model::draft() {
    if (!impl_->drafter) return fail("no draft model is loaded");
    return impl_->drafter->draft(impl_->position);
}

Result<void> Model::set_sampling(const SampleParams& p) { return impl_->set_sampling(p); }
const SampleOut& Model::last_sample() const { return *impl_->sout; }
const SampleOut& Model::verify_sample(int i) const { return impl_->sout[i]; }
void Model::verify_stats(int& calls, double& run_s, double& wait_s) const {
    calls = 0, run_s = wait_s = 0;
#ifdef FP4_NH_PREFILL
    if (impl_->runner) {
        const PrefillRunner::Stats& st = impl_->runner->stats();
        calls = st.small, run_s = st.small_s, wait_s = st.small_wait_s;
    }
#endif
}

void Model::profile_verify(bool on) { impl_->vprof = on; }

std::string Model::verify_profile() const {
    const Impl& m = *impl_;
    std::string out;
    for (int r = 1; r <= kVerifyRows; ++r) {
        const int n = m.vsteps[r];
        if (n == 0) continue;
        out += std::format("verify steps of {} rows, {} of them: {:.2f} ms on the GPU between the stamps, {:.2f} ms on the host "
                           "from the call to the answer\n", r, n, m.vgpu_ms[r] / n, m.vhost_ms[r] / n);
        for (const auto& [what, ms] : m.vsum[r])
            out += std::format("  {:<18} {:7.3f} ms  {:5.1f} %\n", what, ms / n, 100.0 * ms / m.vgpu_ms[r]);
        if (m.vreads[r])
            out += std::format("  {:.1f} experts read a layer, {:.2f} GB in all\n",
                               static_cast<double>(m.vreads[r]) / n / kMoeLayers,
                               static_cast<double>(m.vreads[r]) / n * (kExpertUpBytes + kExpertDownBytes) * 1e-9);
    }
    return out;
}

Result<std::string> Model::profile(int tokens) {
    if (impl_->position + tokens + 2 >= impl_->opt.max_ctx) return fail("the context is full");
    FP4_TRY(impl_->commit());
    return impl_->profile(tokens);
}

Result<void> Model::trace(std::span<const int32_t> ids, int at, std::vector<float>& resid) {
    Impl& m = *impl_;
    if (at < 0 || at >= static_cast<int>(ids.size())) return fail("trace position outside the prompt");
    FP4_TRY(m.reset());
    if (at > 0) {
        const int saved = m.opt.prefill_min;
        const bool saved_vg = m.opt.verify_graph;
        m.opt.prefill_min = 1 << 30;   // token by token: the decode step's arithmetic up to the traced position
        m.opt.verify_graph = false;
        auto r = prefill(ids.subspan(0, at));
        m.opt.prefill_min = saved;
        m.opt.verify_graph = saved_vg;
        if (!r) return std::unexpected(r.error());
    }
    CK(cudaMemcpyAsync(m.ids + at, ids.data() + at, 4, cudaMemcpyHostToDevice, m.stream));
    const int end = at + 1;
    CK(cudaMemcpyAsync(m.prompt_end, &end, 4, cudaMemcpyHostToDevice, m.stream));
    float* buf = nullptr;
    CK(cudaMalloc(&buf, static_cast<size_t>(kLayers) * kHidden * 4));
    m.wake_cores();
    m.enqueue(nullptr, buf);
    CK(cudaStreamSynchronize(m.stream));
    m.position = end;
    resid.resize(static_cast<size_t>(kLayers) * kHidden);
    const auto e = cudaMemcpy(resid.data(), buf, resid.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(buf);
    CK(e);
    return {};
}

Result<void> Model::taps(std::span<const int32_t> ids, std::span<const int> layers, std::vector<float>& out,
                         std::vector<int32_t>& choice) {
    Impl& m = *impl_;
    const int n = static_cast<int>(ids.size());
    if (n + 2 >= m.opt.max_ctx) return fail("taps: the ids do not fit the context");
    for (int l : layers)
        if (l < 0 || l >= kLayers) return fail("taps: layer {} outside 0..{}", l, kLayers - 1);
    FP4_TRY(m.reset());
    // every id is a prompt id: the sampler keeps them and reports its own choice
    CK(cudaMemcpyAsync(m.ids, ids.data(), static_cast<size_t>(n) * 4, cudaMemcpyHostToDevice, m.stream));
    CK(cudaMemcpyAsync(m.prompt_end, &n, 4, cudaMemcpyHostToDevice, m.stream));
    float* buf = nullptr;
    CK(cudaMalloc(&buf, static_cast<size_t>(kLayers) * kHidden * 4));
    std::vector<float> all(static_cast<size_t>(kLayers) * kHidden);
    out.resize(static_cast<size_t>(n) * layers.size() * kHidden);
    choice.resize(n);
    cudaError_t e = cudaSuccess;
    for (int t = 0; t < n && e == cudaSuccess; ++t) {
        m.wake_cores();
        m.position = t;
        m.enqueue(nullptr, buf);
        e = cudaMemcpyAsync(all.data(), buf, all.size() * 4, cudaMemcpyDeviceToHost, m.stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(m.stream);
        for (size_t k = 0; k < layers.size(); ++k)
            std::memcpy(out.data() + (static_cast<size_t>(t) * layers.size() + k) * kHidden,
                        all.data() + static_cast<size_t>(layers[k]) * kHidden, kHidden * 4);
        choice[t] = m.sout->token;
    }
    m.position = n;
    cudaFree(buf);
    CK(e);
    return {};
}

Result<void> Model::logits(std::vector<float>& out, int row) {
    out.resize(kVocab);
    CK(cudaMemcpy(out.data(), impl_->logits + static_cast<size_t>(row >= 0 ? row : impl_->logits_row) * kVocab, kVocab * 4ull,
                  cudaMemcpyDeviceToHost));
    return {};
}

Result<void> Model::set_next(int token) {
    Impl& m = *impl_;
    CK(cudaMemcpyAsync(m.ids + m.position, &token, 4, cudaMemcpyHostToDevice, m.stream));
    CK(cudaStreamSynchronize(m.stream));
    return {};
}

}  // namespace fp4::nh
