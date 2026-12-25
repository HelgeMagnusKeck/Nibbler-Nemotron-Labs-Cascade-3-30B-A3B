// batch.cpp - the batched step's table, graphs and books (batch.h).
#include "src/nh/batch.h"

#include <algorithm>
#include <climits>
#include <cstring>

#include "src/nh/dflash/dflash_k.h"
#include "src/nh/prefill.h"

namespace fp4::nh {

namespace {

Result<void> ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) return fail("{}: {}", what, cudaGetErrorString(e));
    return {};
}
#define CK(x) FP4_TRY(ck((x), #x))

constexpr size_t kConvFloats = static_cast<size_t>(kMConv) * 3;
constexpr size_t kSsmFloats = static_cast<size_t>(kMHeads) * kMHeadDim * kMState;

}  // namespace


SlotBatch::~SlotBatch() {
    for (auto g : graph_)
        if (g) cudaGraphExecDestroy(g);
    if (commit_) cudaGraphExecDestroy(commit_);
    if (in_) cudaFreeHost(in_);
}

Result<void> SlotBatch::capture(cudaStream_t s, cudaGraphExec_t& ge, const std::function<void()>& launches) {
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    launches();
    cudaGraph_t g = nullptr;
    CK(cudaStreamEndCapture(s, &g));
    cudaError_t e = cudaSuccess;
    if (ge) {
        cudaGraphExecUpdateResultInfo info{};
        e = cudaGraphExecUpdate(ge, g, &info);
        if (e != cudaSuccess) cudaGraphExecDestroy(ge), ge = nullptr;
    }
    if (!ge) e = cudaGraphInstantiate(&ge, g, 0);
    cudaGraphDestroy(g);
    return ck(e, "a step's graph");
}

Result<std::unique_ptr<SlotBatch>> SlotBatch::create(const BatchCtx& ctx) {
    std::unique_ptr<SlotBatch> b(new SlotBatch(ctx));
    CK(cudaHostAlloc(reinterpret_cast<void**>(&b->in_), sizeof(BatchTab), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(b->in_, 0, sizeof(BatchTab));
    CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&b->in_dev_), b->in_, 0));
    b->in_->id_stride = ctx.id_stride;
    b->in_->kv_stride = kAttnLayers * ctx.max_ctx;
    b->in_->keep = INT_MAX;
    // captured now, not in a request's tokens
    for (int r = 2; r <= kBatchRows; ++r)
        if (batch_graph(r)) FP4_TRY(capture(ctx.stream, b->graph_[r], [&] { b->enqueue(r); }));
    FP4_TRY(capture(ctx.stream, b->commit_, [&] { b->enqueue_commit(); }));
    return b;
}

SlotMamba SlotBatch::mamba(int layer) const {
    const size_t l = static_cast<size_t>(layer);
    return {c_.conv + l * kConvFloats, c_.ssm + l * kSsmFloats, kMambaLayers * kConvFloats, kMambaLayers * kSsmFloats,
            c_.zk + l * 2 * kVerifyRows * kMInProj, c_.bk + l * 2 * kVerifyRows * kMConv,
            c_.log + l * c_.slots * kStepLog * kStepLogRow, c_.raw + l * c_.slots * kMaxRows * kMConv};
}

// model.cpp enqueue_rows_chain for the rows of several slots; no begin and accept, the host has done and will do that.
void SlotBatch::enqueue_chain(int r) {
    cudaStream_t s = c_.stream;
    const BatchTab* tab = c_.tab;
    const RowSync rs{c_.sync};
    const RowSel sel{c_.v_ids, c_.v_wts, c_.units, c_.v_n};
    float *x = c_.x, *xn = c_.xn;
    SampleOut* sout = nullptr;
    cudaHostGetDevicePointer(reinterpret_cast<void**>(&sout), c_.sout, 0);
    batch_begin(in_dev_, c_.tab, c_.ids, c_.sync, s);
    batch_embed(c_.emb, tab, x, r, s);   // these two one after another: the chain finds the table and its tick
    for (int l = 0; l < kLayers; ++l) {
        const LayerW& L = c_.layers[l];
        const int ls = layer_slot(l);
        switch (layer_kind(l)) {
        case Kind::mamba:
            rows_in_proj(L.in_proj, L.norm, L.mw, r, x, xn, c_.zs, mamba(ls), tab, rs, l, s);
            rows_ssm(L.mw, r, mamba(ls), tab, c_.ym, rs, l, s);
            rows_out_proj(L.out_proj, L.mw, r, c_.ym, c_.zs, c_.ymn, x, rs, l, s);
            break;
        case Kind::attn:
            rows_qkv(L.qkv, L.norm, r, x, xn, c_.qkv, rs, l, s);
            batch_attn(c_.qkv, kv(ls), tab, r, c_.max_ctx, c_.part, c_.v_part, c_.attn, s);
            rows_o_proj(L.o_proj, r, c_.attn, c_.ymn, x, rs, l, s);
            break;
        case Kind::moe:
            rows_moe_start(L.router, L.sh_up, L.norm, r, x, xn, c_.rlog, c_.shh, rs, l, s);
            rows_moe_up(c_.rlog, L.bias, c_.gpu_slot + ls * kExperts, c_.pool, r, xn, L.sh_down, c_.shh, c_.v_hh, c_.sho, sel, rs, l, s);
            rows_moe_down(c_.pool, r, c_.v_hh, c_.sho, sel, x, rs, l, s);
            break;
        }
        if (const int k = df::tap_index(l); k >= 0 && c_.taps) batch_tap(x, tab, r, k, c_.taps, s);
    }
    rows_head(c_.lm_head, c_.norm_f, r, x, xn, c_.logits, rs, s);
    sample_rows(c_.logits, kVocab, r, c_.tab->sample, c_.ids, c_.tab->at, &tab->keep, sout, s, true);
}

KvLayer SlotBatch::kv(int layer) const {
    const size_t o = static_cast<size_t>(layer) * c_.max_ctx;
    KvLayer kv;
    if (c_.kv.k8) kv.k8 = c_.kv.k8 + o * kKVDim, kv.v8 = c_.kv.v8 + o * kKVDim, kv.ks = c_.kv.ks + o * 4, kv.vs = c_.kv.vs + o * 4;
    else kv.k = c_.kv.k + o * kKVDim, kv.v = c_.kv.v + o * kKVDim;
    return kv;
}

void SlotBatch::enqueue(int r) { r <= kMaxRows ? enqueue_chain(r) : enqueue_wide(r); }

// model.cpp enqueue_verify for the rows of several slots.
void SlotBatch::enqueue_wide(int r) {
    cudaStream_t s = c_.stream;
    const BatchTab* tab = c_.tab;
    auto split = [&](const float* from, int k, const SplitX& to, cudaStream_t st) { split_rows(from, k, k, r, to, st); };
    auto product = [&](const R8& w, const SplitX& sx, float* y, int ldy, Epi epi, cudaStream_t st, const VerifyCtl* ctl = nullptr) {
        split_gemm(w, sx, r, y, ldy, epi, st, ctl, kVerifyRows);
    };
    float *x = c_.x, *xn = c_.xn;
    SampleOut* sout = nullptr;
    cudaHostGetDevicePointer(reinterpret_cast<void**>(&sout), c_.sout, 0);
    batch_begin(in_dev_, c_.tab, c_.ids, nullptr, s);
    batch_embed(c_.emb, tab, x, r, s);
    for (int l = 0; l < kLayers; ++l) {
        const LayerW& L = c_.layers[l];
        const int ls = layer_slot(l);
        rmsnorm(x, L.norm, xn, r, s);
        split(xn, kHidden, c_.xs_a, s);
        switch (layer_kind(l)) {
        case Kind::mamba: {
            const SlotMamba m = mamba(ls);
            product(L.in_proj, c_.xs_a, m.zk, kMInProj, Epi::store, s, &tab->ctl);
            batch_conv(L.mw, m, tab, s);
            batch_scan(L.mw, m, c_.ym, tab, s);
            verify_gated_norm(L.mw, m.zk, c_.ym, r, c_.ymn, &tab->ctl, s);
            split(c_.ymn, kMInner, c_.xs_a, s);
            product(L.out_proj, c_.xs_a, x, kHidden, Epi::add, s);
            break;
        }
        case Kind::attn: {
            product(L.qkv, c_.xs_a, c_.qkv, kQKV, Epi::store, s);
            batch_attn(c_.qkv, kv(ls), tab, r, c_.max_ctx, c_.part, c_.v_part, c_.attn, s);
            split(c_.attn, kQDim, c_.xs_a, s);
            product(L.o_proj, c_.xs_a, x, kHidden, Epi::add, s);
            break;
        }
        case Kind::moe:
            cudaEventRecord(c_.fork, s);
            cudaStreamWaitEvent(c_.side, c_.fork, 0);
            product(L.sh_up, c_.xs_a, c_.shh, kSharedInter, Epi::relu2, c_.side);
            split(c_.shh, kSharedInter, c_.xs_b, c_.side);
            product(L.sh_down, c_.xs_b, c_.sho, kHidden, Epi::store, c_.side);
            cudaEventRecord(c_.join, c_.side);
            router_many(L.router, xn, r, c_.rlog, s);
            topk_rows(c_.rlog, L.bias, r, c_.v_ids, c_.v_wts, c_.v_counts, s);
            moe_items(c_.v_ids, r, kSplitItemRows, c_.gpu_slot + ls * kExperts, c_.v_items, c_.v_n, s);
            split_up_items(c_.hot_up, c_.v_items, c_.v_n, c_.xs_a, c_.v_hh, s);
            split_rows(c_.v_hh, kInter, kInter, r * kTopK, c_.xs_h, s);
            split_down_items(c_.hot_down, c_.v_items, c_.v_n, c_.xs_h, c_.v_yexp, s);
            cudaStreamWaitEvent(s, c_.join, 0);
            moe_combine_items(x, c_.sho, c_.v_yexp, c_.v_wts, r, s);
            break;
        }
        if (const int k = df::tap_index(l); k >= 0 && c_.taps) batch_tap(x, tab, r, k, c_.taps, s);
    }
    rmsnorm(x, c_.norm_f, xn, r, s);
    split(xn, kHidden, c_.xs_a, s);
    product(c_.lm_head, c_.xs_a, c_.logits, kVocab, Epi::store, s);
    sample_rows(c_.logits, kVocab, r, c_.tab->sample, c_.ids, c_.tab->at, &tab->keep, sout, s, true);
}

void SlotBatch::enqueue_commit() {
    batch_begin(in_dev_, c_.tab, c_.ids, nullptr, c_.stream);
    for (int l = 0; l < kLayers; ++l) {
        if (layer_kind(l) != Kind::mamba) continue;
        batch_conv(c_.layers[l].mw, mamba(layer_slot(l)), c_.tab, c_.stream);
        batch_scan(c_.layers[l].mw, mamba(layer_slot(l)), c_.ym, c_.tab, c_.stream);
    }
}

int SlotBatch::fill(std::span<BatchPart> parts) {
    BatchTab& t = *in_;
    int total = 0;
    for (const BatchPart& p : parts) total += 1 + static_cast<int>(p.drafts.size());
    const bool chain = total <= kMaxRows;
    t.ctl = {cur_, 0};
    t.runs = 0;
    t.blocks = 0;
    int rows = 0, tiles = 0;
    int need[kRowBlocks];
    for (BatchPart& p : parts) {
        const Seq& q = seq[p.slot];
        const int n = 1 + static_cast<int>(p.drafts.size());
        p.row0 = rows;
        // The chain stores the states when the log would get too long, and always takes a wide step's rows in.
        const bool store = q.pend > 0 && (!q.in_log || q.pend + n > kStepWait);
        t.run[t.runs] = {p.slot, rows, n, q.pend0, q.pend, q.raw, q.in_log, store, q.in_log ? (q.pend0 + q.pend) % kStepLog : 0};
        for (int i = 0; i < n; ++i, ++rows) {
            const int pos = q.position + i;
            t.row[rows] = {p.slot, i == 0 ? q.next : p.drafts[i - 1], pos, t.blocks + i / 8, t.runs};
            t.at[rows] = p.slot * c_.id_stride + pos;
            SampleParams& sp = t.sample[rows] = q.sample;
            sp.step += static_cast<uint32_t>(i);
            // the window ends where the slot's ids begin
            if (sp.last_n != 0) sp.last_n = sp.last_n < 0 ? pos + 1 : std::min(sp.last_n, pos + 1);
        }
        ++t.runs;
        for (int i = 0; i < n; i += 8, ++t.blocks) {
            const int m = std::min(8, n - i), keys = q.position + i + m;
            t.block[t.blocks] = {p.slot, p.row0 + i, m, keys, 0, 0};
            need[t.blocks] = (keys + 63) / 64;
            tiles += need[t.blocks];
        }
    }
    // Slots that are not in this step: before a wide one those whose rows lie in the half the step after it overwrites, and
    // without any parts all that have rows waiting.
    for (int s = 0; s < c_.slots; ++s)
        if (const Seq& q = seq[s]; q.pend > 0 && (total == 0 || (!chain && !q.in_log)) &&
                                   std::none_of(parts.begin(), parts.end(), [&](const BatchPart& p) { return p.slot == s; }))
            t.run[t.runs++] = {s, 0, 0, q.pend0, q.pend, q.raw, q.in_log, 1, 0};
    t.rows = rows;
    t.units[0] = 0;
    for (int i = 0; i < t.runs; ++i) {
        const SlotRun& r = t.run[i];
        t.units[i + 1] = t.units[i] + (r.n > 0 ? 2 * r.n * ((t.row[r.row0 + r.n - 1].pos + 256) / 256) : 0);
    }
    if (rows > kMaxRows) {   // the ranges of keys shared out: every block's as long, so that they end together
        auto units = [&](int per) {
            int n = 0;
            for (int b = 0; b < t.blocks; ++b) n += (need[b] + per - 1) / per;
            return n;
        };
        int per = std::max(2, (tiles + kRangeUnits - 1) / kRangeUnits);
        while (units(per) > kRangeUnits) ++per;
        t.range_tiles = per;
        int u = 0;
        for (int b = 0; b < t.blocks; ++b) {
            t.block[b].unit0 = u;
            t.block[b].units = (need[b] + per - 1) / per;
            for (int i = 0; i < t.block[b].units; ++i) t.unit_block[u++] = static_cast<int16_t>(b);
        }
        while (u < kRangeUnits) t.unit_block[u++] = -1;
    }
    return rows;
}

Result<void> SlotBatch::step(std::span<BatchPart> parts) {
    const int rows = fill(parts);
    if (!batch_graph(rows)) return fail("a batched step of {} rows", rows);
    CK(cudaGraphLaunch(graph_[rows], c_.stream));
    CK(cudaStreamSynchronize(c_.stream));
    const bool chain = rows <= kMaxRows;
    if (!chain) {
        cur_ ^= 1;
        for (Seq& q : seq)
            if (!q.in_log) q.settled();
    }
    for (int i = 0; i < static_cast<int>(parts.size()); ++i) {
        BatchPart& p = parts[i];
        const SlotRun& run = in_->run[i];
        Seq& q = seq[p.slot];
        const SampleOut* out = c_.sout + p.row0;
        const int k = static_cast<int>(p.drafts.size());
        p.kept = 0;
        while (p.kept < k && out[p.kept].token == p.drafts[p.kept]) ++p.kept;
        const int got = p.kept + 1;
        if (!chain) {
            q.pend0 = p.row0, q.pend = got;
        } else if (run.store || q.pend == 0) {
            q.pend0 = run.place, q.pend = got;
        } else {
            q.pend += got;
        }
        q.raw = got;
        q.in_log = chain;
        q.position += got;
        q.sample.step += static_cast<uint32_t>(got);
        q.next = out[p.kept].token;
    }
    return {};
}

Result<void> SlotBatch::commit() {
    if (std::none_of(std::begin(seq), std::end(seq), [](const Seq& q) { return q.pend > 0; })) return {};
    fill({});
    CK(cudaGraphLaunch(commit_, c_.stream));
    CK(cudaStreamSynchronize(c_.stream));   // the table is the host's again
    for (Seq& q : seq) q.settled();
    return {};
}

}  // namespace fp4::nh
