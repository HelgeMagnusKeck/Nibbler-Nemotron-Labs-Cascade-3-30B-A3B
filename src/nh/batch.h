// batch.h - the batched step: one decode step for several requests, each in a slot of its own (states, K and V, ids),
// with drafts for any of them (slots.h has the kernels). The host keeps the books: it writes a table that says which row
// belongs to which slot, launches the graph of that many rows and counts afterwards what each request kept. Model owns
// the memory and moves a request between this step and its own path for one request (Model::use, Model::batch).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <span>

#include "src/gpu/result.h"
#include "src/nh/prefill_run.h"
#include "src/nh/rows.h"
#include "src/nh/slots.h"
#include "src/nh/verify.h"

namespace fp4::nh {

// The model's weights and buffers as the step uses them. The work buffers are the verify step's: only one runs at a time.
struct BatchCtx {
    cudaStream_t stream = nullptr, side = nullptr;        // side: the shared expert's branch
    cudaEvent_t fork = nullptr, join = nullptr;
    const LayerW* layers = nullptr;
    const float* norm_f = nullptr;
    R8 lm_head;
    const uint16_t* emb = nullptr;
    const R8Dev *hot_up = nullptr, *hot_down = nullptr;
    const int16_t* gpu_slot = nullptr;
    float *x = nullptr, *xn = nullptr, *ym = nullptr, *ymn = nullptr, *qkv = nullptr, *attn = nullptr, *part = nullptr;
    float *v_part = nullptr, *rlog = nullptr, *shh = nullptr, *sho = nullptr, *logits = nullptr;
    int *v_ids = nullptr, *v_counts = nullptr, *v_n = nullptr;
    float *v_wts = nullptr, *v_hh = nullptr, *v_yexp = nullptr;
    RowItem* v_items = nullptr;
    RowUnit* units = nullptr;                             // rows.h: up to kMaxRows rows
    ExpertPool pool{};
    uint32_t* sync = nullptr;                             // [kRowSyncWords] for these steps alone, tick at -1
    SplitX xs_a{}, xs_b{}, xs_h{};
    float *zk = nullptr, *bk = nullptr;                   // the rows kept for the Mamba states (verify.h)
    float *log = nullptr, *raw = nullptr;                 // the same after steps of up to kMaxRows: [Mamba layer][slot][..] (SlotMamba)
    float* zs = nullptr;                                  // [kMaxRows][kMInner]
    BatchTab* tab = nullptr;                              // device
    SampleOut* sout = nullptr;                            // mapped [kVerifyRows]
    // by slot: conv and ssm [slot][Mamba layer][..], K and V [slot][attention layer][max_ctx], ids [slot][id_stride]
    float *conv = nullptr, *ssm = nullptr;
    KvLayer kv;
    int* ids = nullptr;
    uint16_t* taps = nullptr;                             // the draft model's cells (dflash.h); null: none
    int max_ctx = 0, id_stride = 0, slots = 1;
};

// One request's part of a step.
struct BatchPart {
    int slot = 0;
    std::span<const int32_t> drafts;   // checked as the tokens after the one it got last
    int row0 = 0;                      // out: its first row; row0 + i chose its token i
    int kept = 0;                      // out: leading drafts that were right: it got them and one token more
};

class SlotBatch {
public:
    static Result<std::unique_ptr<SlotBatch>> create(const BatchCtx& ctx);
    static constexpr uint64_t pinned_bytes() { return sizeof(BatchTab); }
    ~SlotBatch();
    SlotBatch(const SlotBatch&) = delete;
    SlotBatch& operator=(const SlotBatch&) = delete;

    // What the host knows of a slot while no other path has it.
    struct Seq {
        int position = 0;
        int32_t next = 0;              // the token returned last, not through the layers yet: ids[position]
        SampleParams sample{};         // step: draws so far
        int pend0 = 0, pend = 0;       // rows of its last steps that are not in its states yet, as SlotRun has them
        int raw = 0;
        bool in_log = false;
        void settled() { pend = raw = 0; }
    };
    Seq seq[kMaxSlots];

    // One step for parts of different slots, 1 + drafts rows each, together a row count of batch_graph()'s.
    Result<void> step(std::span<BatchPart> parts);
    // Every slot's kept rows into its states: before anything but step() reads those.
    Result<void> commit();
    // A graph from what `launches` puts on the stream (also for the model's own graphs): into ge, whose nodes are
    // changed in place when there is one.
    static Result<void> capture(cudaStream_t s, cudaGraphExec_t& ge, const std::function<void()>& launches);

private:
    explicit SlotBatch(const BatchCtx& ctx) : c_(ctx) {}
    void enqueue(int rows);            // up to kMaxRows: enqueue_chain, else enqueue_wide
    void enqueue_chain(int rows);
    void enqueue_wide(int rows);
    void enqueue_commit();
    int fill(std::span<BatchPart> parts);   // the table; how many rows
    SlotMamba mamba(int layer) const;
    KvLayer kv(int layer) const;

    BatchCtx c_;
    BatchTab* in_ = nullptr;           // mapped
    BatchTab* in_dev_ = nullptr;
    int cur_ = 0;                      // the half the next step writes
    cudaGraphExec_t graph_[kBatchRows + 1] = {};
    cudaGraphExec_t commit_ = nullptr;
};

}  // namespace fp4::nh
