// slots.h - the kernels of a batched step (batch.h): one decode step over the token rows of several requests, each with
// the Mamba states, the K and V and the ids of its own slot. The matrix products, norms, the router and the experts do
// not care whose row they compute (verify.h, kernels.h); what does is here: the embedding, the Mamba states, attention.
// Which row belongs to which slot stands in a table the kernels read, so a captured graph serves every sharing of its
// rows. Up to kMaxRows rows in total a row's numbers are the plain step's bit for bit; more go through the tensor cores
// as a wide verify step's do. Built for the N1X only, as verify.cu: calls stand behind machine.h's kRowSteps.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "src/nh/kernels.h"
#include "src/nh/machine.h"
#include "src/nh/nh.h"
#include "src/nh/sample/sample.h"
#include "src/nh/share_rows.h"
#include "src/nh/step.h"
#include "src/nh/verify.h"

namespace fp4::nh {

inline constexpr int kMaxSlots = 8;        // requests written at the same time

// One token row.
struct BatchRow {
    int32_t slot;
    int32_t token;     // the id it reads
    int32_t pos;       // its position in the slot's sequence
    int32_t block;     // wide attention: the RowBlock it is in
    int32_t run;       // its slot's SlotRun
};
// One slot's rows for the Mamba layers: first the waiting ones, kept of its last steps, go into the states, then the new
// ones run from there. n 0: only the states are brought up to date.
// Waiting rows lie in one of two places. After a step of more than kMaxRows rows: in the other half of zk and bk, from
// row pend0 on. After steps of up to kMaxRows: in the slot's log, step.h's ring, from place pend0 on; the states are then
// stored by some steps only, but the conv state lacks just the rows of the last one (raw).
struct SlotRun {
    int32_t slot;
    int32_t row0, n;
    int32_t pend0, pend;
    int32_t raw;       // the last `raw` waiting rows are not in the conv state (zk: all); in the log's form SlotMamba::raw
                       // has their inputs from the slot's first row on
    int32_t in_log;
    int32_t store;     // up to kMaxRows rows: the states are stored with the waiting rows in them
    int32_t place;     // up to kMaxRows rows: where in the slot's log the new rows go
};
// Wide attention: up to 8 rows of one slot read a tile of keys together.
struct RowBlock {
    int32_t slot;
    int32_t row0, n;
    int32_t keys;      // what its last row sees
    int32_t unit0;     // its first range of keys, of kRangeUnits for all blocks together
    int32_t units;
};
inline constexpr int kRowBlocks = kMaxSlots + kBatchRows / 8, kRangeUnits = 96;

// One Mamba layer's states and waiting rows, slot 0's; the next slot's lie *_stride floats, kStepLog rows of the log and
// kMaxRows raw rows behind them.
struct SlotMamba {
    float *conv, *ssm;
    size_t conv_stride, ssm_stride;
    float *zk, *bk;    // verify.h's two halves of kVerifyRows rows
    float* log;        // [slot][kStepLog][kStepLogRow]
    float* raw;        // [slot][kMaxRows][kMConv]
};

// The word from the host to a batched step, in mapped memory; the step's first kernel copies it to the GPU.
struct BatchTab {
    VerifyCtl ctl;                      // cur: the half of zk and bk this step writes (pend unused: SlotRun has it)
    int32_t rows, runs, blocks;
    int32_t range_tiles;                // tiles of 64 keys in a range of keys
    int32_t id_stride;                  // ids by slot: [slot][id_stride]
    int32_t kv_stride;                  // K and V by slot: positions from one slot's to the next one's
    int32_t keep;                       // INT_MAX: the sampler's prompt_end, so it writes no ids
    int32_t units[kMaxSlots + 1];       // narrow attention: units before run i's
    BatchRow row[kBatchRows];
    int32_t at[kBatchRows];             // the sampler's pos: the row's place in ids
    SampleParams sample[kBatchRows];
    SlotRun run[kMaxSlots];
    RowBlock block[kRowBlocks];
    int16_t unit_block[kRangeUnits];    // -1: no work
};

// *tab = *in, and every row's token into the ids. tick: a step of rows.h's kernels follows, which count from it (RowSync;
// it starts at -1, as here it moves in front of the step).
void batch_begin(const BatchTab* in, BatchTab* tab, int* ids, uint32_t* tick, cudaStream_t s);
void batch_embed(const uint16_t* table, const BatchTab* tab, float* x, int rows, cudaStream_t s);
// Mamba for more than kMaxRows rows (up to that rows.h has them), and the waiting rows into the states.
void batch_conv(const MambaW& w, const SlotMamba& m, const BatchTab* tab, cudaStream_t s);
void batch_scan(const MambaW& w, const SlotMamba& m, float* y, const BatchTab* tab, cudaStream_t s);
// What the draft model reads (dflash/dflash_k.h tap_rows): row t of x into its slot's cell for its position, tap k of it.
// cells: slot 0's, the next slot's df::kDTapHalves behind them.
void batch_tap(const float* x, const BatchTab* tab, int rows, int k, uint16_t* cells, cudaStream_t s);
// Attention over each row's own cache; kv: slot 0's of the layer. rows <= kMaxRows: attn_step's numbers and its
// scratch (part, max_ctx), launched to overlap (pdl.cuh), as is batch_tap; more: attn_rows', with v_part of
// attn_rows_part(kVerifyRows) bytes.
void batch_attn(const float* qkv, const KvLayer& kv, const BatchTab* tab, int rows, int max_ctx, float* part,
                float* v_part, float* out, cudaStream_t s);

}  // namespace fp4::nh
