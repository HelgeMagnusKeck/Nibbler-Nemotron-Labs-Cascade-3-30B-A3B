// prefill.h - the kernels of the prompt path that are not matrix products (src/nh/gemm) or attention (src/nh/fattn):
// a chunk of n token rows through the embedding, the norms, the Mamba-2 convolution and scan (sequential in fp32 as
// the decode step computes them, so prompt and decode states agree), the router with its per-expert row lists and
// the deterministic sum of the routed experts' outputs.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "src/nh/kernels.h"
#include "src/nh/nh.h"

namespace fp4::nh {

// x[t] = embedding row ids[p0 + t] for t < n (BF16 table in mapped host memory).
void embed_rows(const uint16_t* table, const int* ids, int p0, int n, float* x, cudaStream_t s);
// y32[t] (if not null) and y16[t] = x[t] / rms(x[t]) * w.
void rmsnorm_rows(const float* x, const float* w, int n, float* y32, __half* y16, cudaStream_t s);
// rmsnorm_rows (y32, y16 each optional) and gemm_quant_x8 of y16 in one pass: q [n][2688] e4m3 and sx [n][21], the
// bytes rmsnorm_rows + gemm_quant_x8 write, without the fp16 rows' round trip through memory.
void rmsnorm_rows_q8(const float* x, const float* w, int n, float* y32, __half* y16, uint8_t* q, float* sx,
                     cudaStream_t s);
// rmsnorm_rows_q8's q and sx with a warp per row (its sum in another order: inv may differ in the last bit), and
// 1 / rms per row into inv if not null (router_rows_x). For prompt chunks; verify steps keep rmsnorm_rows_q8.
void rmsnorm_rows_q8w(const float* x, const float* w, int n, uint8_t* q, float* sx, float* inv, cudaStream_t s);
#ifdef NIBBLER_N1X
// The same rows, and gated_norm_rows' below, in the N1X's 4-bit form (gemm_n4.h: q [n][k], sc [n][n4_scales(k)]).
void rmsnorm_rows_n4(const float* x, const float* w, int n, uint8_t* q, uint8_t* sc, cudaStream_t s, int terms = 2);
// rmsnorm_rows_n4 and the router on the rows it holds: logits as router_rows_x writes them.
void rmsnorm_router_rows_n4(const float* x, const float* w, const uint16_t* router, int n, uint8_t* q, uint8_t* sc, float* logits,
                            cudaStream_t s, int terms = 2);
// mamba_conv_rows and mamba_ssd_rows in one: the same y, states, B and C; the x part of xbc holds only y.
void mamba_conv_ssd_rows(const MambaW& w, const __half* zx, const float* dt, int ldt, int n, float* conv_state, __half* xbc,
                         float* ssm_state, cudaStream_t s);
void gated_norm_rows_n4(const MambaW& w, const __half* zx, const __half* xbc, int n, uint8_t* q, uint8_t* sc, cudaStream_t s);
#endif

// Mamba-2 over n rows. zx: the in_proj output [n][10304] fp32 (z | xBC | dt).
// xbc[t] = silu(causal conv of xBC with the 3 inputs before the chunk from conv_state); conv_state then holds the
// chunk's last 3 inputs.
void mamba_conv_rows(const MambaW& w, const float* zx, int n, float* conv_state, float* xbc, cudaStream_t s);
// The same from an fp16 zx (the FP8 form's in_proj output; the conv state keeps the fp16 values as fp32).
void mamba_conv_rows(const MambaW& w, const __half* zx, int n, float* conv_state, float* xbc, cudaStream_t s);
// ... with xbc written in fp16 (for the chunked scan's fp16 form)
void mamba_conv_rows(const MambaW& w, const __half* zx, int n, float* conv_state, __half* xbc, cudaStream_t s);
// The SSM recurrence row by row from ssm_state (left as the state after the last row). Writes y over the x part of
// xbc (columns 0..4095).
void mamba_scan_rows(const MambaW& w, const float* zx, float* xbc, int n, float* ssm_state, cudaStream_t s);
// The same with dt from its own fp32 rows (dt + t * ldt), as the FP8 form keeps it beside an fp16 z and xBC.
void mamba_scan_rows_dt(const MambaW& w, const float* dt, int ldt, float* xbc, int n, float* ssm_state, cudaStream_t s);
// The same for a verify step's few rows with the decode kernel's arithmetic: y bit-equal to plain decode's.
void mamba_scan_rows_exact(const MambaW& w, const float* zx, float* xbc, int n, float* ssm_state, cudaStream_t s);
// The same as a chunked scan on the tensor cores (32 rows a chunk, FP16 operands, FP32 sums; not bit-equal).
void mamba_ssd_rows(const MambaW& w, const float* dt, int ldt, float* xbc, int n, float* ssm_state, cudaStream_t s);
// ... on fp16 xbc (B, C, x as the scan's products take them; y written back in fp16)
void mamba_ssd_rows(const MambaW& w, const float* dt, int ldt, __half* xbc, int n, float* ssm_state, cudaStream_t s);
// y16[t] = rmsnorm over groups of 512 of y * silu(z), times the norm weight.
void gated_norm_rows(const MambaW& w, const float* zx, const float* xbc, int n, __half* y16, cudaStream_t s);
// gated_norm_rows and gemm_quant_x8 of its y16 in one pass: q [n][4096] e4m3, sx [n][32] (the same bytes).
void gated_norm_rows_q8(const MambaW& w, const float* zx, const float* xbc, int n, uint8_t* q, float* sx, cudaStream_t s);
void gated_norm_rows_q8(const MambaW& w, const __half* zx, const float* xbc, int n, uint8_t* q, float* sx, cudaStream_t s);
void gated_norm_rows_q8(const MambaW& w, const __half* zx, const __half* xbc, int n, uint8_t* q, float* sx, cudaStream_t s);
// The same in fp32, y32 [n][4096] (a verify step: the decode kernels' fp32 inputs).
void gated_norm_rows_f32(const MambaW& w, const float* zx, const float* xbc, int n, float* y32, cudaStream_t s);

// logits[t][e] = router(xn[t]) in fp32 (router weights BF16 [128][2688], as the checkpoint stores them).
void router_rows(const uint16_t* w, const float* xn, int n, float* logits, cudaStream_t s);
// router_rows of xn[t] = x[t] * inv[t] * wn (rmsnorm_rows' y32 for that inv) computed as it reads x.
void router_rows_x(const uint16_t* w, const float* x, const float* inv, const float* wn, int n, float* logits,
                   cudaStream_t s);
// Per row: sigmoid, top 6 by sigmoid + bias (ties to the lower index, as moe_select), weights normalised times 2.5.
// ids/wts: [n][6]. counts[e] += rows that chose e (counts zeroed by the caller).
void topk_rows(const float* logits, const float* bias, int n, int* ids, float* wts, int* counts, cudaStream_t s);
// Compact rows sorted by expert, each expert's in token order: row c = offsets[e] + rank within e. gather[c] = token
// row; inv[t * 6 + k] = c. Deterministic.
void assign_rows(const int* ids, int n, const int* offsets, int* gather, int* inv, cudaStream_t s);
// x[t] += sum over k with c = inv[t*6+k] in [c0, c1) of wts[t][k] * out[c - c0], in k order (out fp32 [..][2688]).
void combine_rows(float* x, const int* inv, const float* wts, int n, const float* out, int c0, int c1, cudaStream_t s);
// The same from fp16 outputs (the FP8 form's down product: half the bytes written and read again).
void combine_rows(float* x, const int* inv, const float* wts, int n, const __half* out, int c0, int c1, cudaStream_t s);
#ifdef NIBBLER_N1X
// The last combine of a MoE layer together with the next layer's norm: x[t] += the shared expert's output y[t] and the
// experts' as in combine_rows_n4 (all in the N4 form, scales as e5 bytes), then rmsnorm_rows_n4 of that row into q, sc
// (two terms). x is read once for the three.
struct CombineNorm {
    float* x;
    const int* inv;
    const float* wts;
    const uint8_t *out, *outs;
    int c0, c1;
    const uint8_t *y, *ys;
    const float* w;   // the next layer's norm weight
    uint8_t *q, *sc;
};
void combine_norm_rows_n4(const CombineNorm& p, int n, cudaStream_t s);
// combine_rows from outputs in the N4 form (gemm_n4.h gemm_r8_grouped_n4_out).
void combine_rows_n4(float* x, const int* inv, const float* wts, int n, const uint8_t* out, const uint8_t* outs, int c0, int c1,
                     cudaStream_t s);
#endif

// The cores' job for n <= kMaxRows rows (a verify step): per row the experts of its top 6 the GPU does not hold
// (gpu_slot < 0, the layer's table) with their weights, and xn as int8 per 16 as moe_select writes row 0; then
// job->seq = ++*counter (mapped job; the decode step's counter, so moe_wait works unchanged).
void moe_job_rows(const int* ids, const float* wts, int n, const int16_t* gpu_slot, const float* xn, int layer,
                  uint32_t* counter, MoeJob* job, cudaStream_t s);
// x[t] += done->y[t] for t < n (the cores' answer, mapped memory).
void add_done_rows(float* x, const MoeDone* done, int n, cudaStream_t s);

// A prompt chunk's cores' share (prefill_run, cpu_moe.h RowsJob). xh rows as int8 per 16 into mapped memory:
// q [n][2688], c = -12 x the sum of each 16 q [n][168], sc [n][168].
void quant_rows_mapped(const __half* xh, int n, int8_t* q, int32_t* c, float* sc, cudaStream_t s);
// inv[t * 6 + k] = -1 where cmap[t * 6 + k] != 0 (the cores' rows: combine_rows skips them).
void mask_inv(int* inv, const int* cmap, int n, cudaStream_t s);
// Waits until the mapped word reads want.
void wait_word(const uint32_t* word, uint32_t want, cudaStream_t s);
// x[t] += y[t] (mapped) for the tokens with a cores' row (cmap[t * 6 + k] != 0 for some k).
void add_cpu_rows(float* x, const float* y, const int* cmap, int n, cudaStream_t s);

}  // namespace fp4::nh
