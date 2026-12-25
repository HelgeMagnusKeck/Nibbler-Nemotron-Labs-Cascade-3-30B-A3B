// verify.h - the kernels of a verify step (Model::verify) on the machine that holds every expert on the GPU: up to
// kVerifyRows token rows, the last token and its drafts, through one decode step. What is saved is the reading: a weight
// is read once for all the rows that need it. Up to 8 rows (kMaxRows) every kernel computes what the plain step's does,
// in the same order of operations: the numbers are the plain step's bit for bit, so drafts cannot change greedy output.
// More rows (long copies) take their matrix products on the tensor cores, close to FP32 but not equal (split_gemm).
// verify.cu is built for that machine only: calls stand behind machine.h's kRowSteps.
//
// The Mamba states: a verify step does not know yet which of its rows will be kept, so it leaves conv and ssm at the
// state before it and keeps the rows' inputs instead. The next step (or commit) first takes the kept rows into the
// states, in the same pass that reads them. Nothing is copied and nothing rolled back.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "src/nh/kernels.h"
#include "src/nh/machine.h"
#include "src/nh/nh.h"
#include "src/nh/sample/sample.h"

namespace fp4::nh {

// *at = the GPU's nanosecond clock once everything before it on the stream is done. Events do not time the inside of a
// captured graph on the N1X; two of these around a stage do.
void stamp(uint64_t* at, cudaStream_t s);

// What the host says about the next verify step, in mapped memory.
struct VerifyIn {
    int32_t k;                          // drafts to check, ids for the positions after *pos (0: the ids are there)
    int32_t sure;                       // rows kept whatever the sampler says (a prompt's rows)
    int32_t drafts[kVerifyRows];
};

// Device: the rows a verify step left for the states. Each Mamba layer keeps its rows in two halves in turn.
struct VerifyCtl {
    int cur;                            // the half the next step writes; the rows to take in are in the other
    int pend;                           // how many of those rows were kept
};

// Drafts into ids after *pos, and *prompt_end behind them, so the sampler leaves them alone.
void verify_begin(const VerifyIn* in, int* ids, const int* pos, int* prompt_end, cudaStream_t s);
// After the sampler answered for `rows` rows (sout): how many rows are kept (row t's choice was the id behind it, or
// t < sure), the next id, *pos, *prompt_end and the sampler's draw counter as the plain step would have left them, and
// ctl for the next step (null: the host counts the kept rows). tick: launched as the last kernel of rows.h's chain, whose
// steps it counts.
void verify_accept(const VerifyIn* in, const SampleOut* sout, int rows, int* ids, int* pos, int* prompt_end,
                   SampleParams* sp, VerifyCtl* ctl, cudaStream_t s, uint32_t* tick = nullptr);
// ctl->pend = 0, once the kept rows are in the states (verify_conv and verify_scan with 0 rows).
void verify_committed(VerifyCtl* ctl, cudaStream_t s);

// gemv_r8 for rows <= 8 and x [rows][w.k], w.k one of kHidden, kMInner (= kQDim) and kSharedInter. With ctl, y is a pair
// of halves of half_rows rows, ctl->cur the one written.
void gemv_rows(const R8& w, const float* x, float* y, int ldy, int rows, Epi epi, cudaStream_t s,
               const VerifyCtl* ctl = nullptr, int half_rows = 0);

// The same product on the tensor cores, for more than 8 rows, where FP32 sums take longer than reading the weights
// (lab/vgemv: 64 rows of a Mamba input matrix 0.17 ms against 0.54): FP16 operands, x in two halves of 11 bits each,
// FP32 sums; error 3e-7 of the result (FP32 1.1e-7, the prompt path's FP16 x 4e-4).
struct SplitX {
    uint4* x;     // [rows][k / 4]
    float* inv;   // [rows]
};
void split_rows(const float* x, int ldx, int k, int rows, const SplitX& out, cudaStream_t s);
// w.n % 64 == 0.
void split_gemm(const R8& w, const SplitX& x, int rows, float* y, int ldy, Epi epi, cudaStream_t s,
                const VerifyCtl* ctl = nullptr, int half_rows = 0);

// Mamba-2 over the rows. zx [2][kVerifyRows][kMInProj] and xbc [2][kVerifyRows][kMConv] are one layer's halves.
// Takes the kept rows of the last step into the state, then runs `rows` new ones from there without storing it.
void verify_conv(const MambaW& w, const float* zx, int rows, float* conv_state, float* xbc, const VerifyCtl* ctl,
                 cudaStream_t s);
void verify_scan(const MambaW& w, const float* zx, const float* xbc, int rows, float* ssm_state, float* y,
                 const VerifyCtl* ctl, cudaStream_t s);
// y_norm [rows][4096] from y [rows][4096] and the z part of zx.
void verify_gated_norm(const MambaW& w, const float* zx, const float* y, int rows, float* y_norm, const VerifyCtl* ctl,
                       cudaStream_t s);

// attn_step for many rows (wide steps): the rows' k and v appended to the cache at *pos, then each row over all keys up to
// its own. part: attn_rows_part(rows) bytes of scratch for steps of up to `rows` rows, whatever the context.
size_t attn_rows_part(int rows);
void attn_rows(const float* qkv, const KvLayer& kv, const int* pos, int rows, float* part, float* out, cudaStream_t s);

// router_n for any number of rows.
void router_many(const uint16_t* w, const float* x, int rows, float* y, cudaStream_t s);
// One expert and up to 8 of the rows that chose it (32 for the split products): choice c = row * kTopK + k.
inline constexpr int kItemRows = 8, kSplitItemRows = 32;
struct RowItem {
    int slot;
    int n;
    int at[kSplitItemRows];
};
// The rows' choices (topk_rows) by expert, `most` rows an item.
void moe_items(const int* ids, int rows, int most, const int16_t* gpu_slot, RowItem* items, int* n_items, cudaStream_t s);
constexpr int moe_items_max(int rows) { return rows * kTopK < kExperts ? rows * kTopK : kExperts + rows * kTopK / 8; }
// The experts' products, each expert only for the rows that chose it. Up: y[c] = relu^2(W x[row of c]); down:
// y[c] = W x[c].
void moe_up_items(const R8Dev* table, const RowItem* items, const int* n_items, const float* xn, float* hh, cudaStream_t s);
void moe_down_items(const R8Dev* table, const RowItem* items, const int* n_items, const float* hh, float* yexp,
                    cudaStream_t s);
// The same on the tensor cores (split_rows of xn and of hh).
void split_up_items(const R8Dev* table, const RowItem* items, const int* n_items, const SplitX& xn, float* hh, cudaStream_t s);
void split_down_items(const R8Dev* table, const RowItem* items, const int* n_items, const SplitX& hh, float* yexp, cudaStream_t s);
// x[r] += shared[r] + sum over k of wts[r][k] * yexp[r * kTopK + k], in moe_combine's order.
void moe_combine_items(float* x, const float* shared, const float* yexp, const float* wts, int rows, cudaStream_t s);

}  // namespace fp4::nh
