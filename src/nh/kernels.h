// kernels.h - the CUDA kernels of one decode step of Nemotron-H (kernels.cu): 4-bit products in the R8 layout, the
// norms, the Mamba-2 step, attention over the KV cache, the router and the handoff of routed experts to the cores,
// the head's argmax. All take a stream; none allocates. Host-callable launchers only (no CUDA types but the stream).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "src/nh/nh.h"

namespace fp4::nh {

enum class Epi : int { store = 0, add = 1, relu2 = 2 };

// y[t][n] (=, +=, relu^2) W x[t] for rows t < rows (1..kMaxRows). x: [rows][ldx] fp32, y: [rows][ldy] fp32.
void gemv_r8(const R8& w, const float* x, int ldx, float* y, int ldy, int rows, Epi epi, cudaStream_t s);
// The same product for a list of matrices chosen on the GPU: matrix slot i = table[list[i]] for i < *count (device
// values written by moe_select), y + i * ys. Grid sized for kTopK entries.
struct R8Dev { const uint8_t* nib; const uint8_t* scl; float gscale; };
void gemv_r8_list(const R8Dev* table, const int* list, const int* count, int n, int k, const float* x, int xs,
                  float* y, int ys, Epi epi, cudaStream_t s);
// The same with `rows` rows per matrix (1..kMaxRows): entry i reads x + i * xs (rows at ldx) and writes y + i * ys
// (rows at ldy); grid sized for max_count entries (a verify step's unique experts).
// One decode row: the shared expert (sh: sh_n x sh_k, input sh_x, output sh_y) and the layer's GPU experts as
// gemv_r8_list does them, in one launch (the shared expert's blocks first). Results as the two calls separately.
void gemv_r8_moe(const R8Dev* table, const int* list, const int* count, int n, int k, const float* x, int xs, float* y,
                 int ys, R8Dev sh, int sh_n, int sh_k, const float* sh_x, float* sh_y, Epi epi, cudaStream_t s);
void gemv_r8_list_rows(const R8Dev* table, const int* list, const int* count, int max_count, int n, int k,
                       const float* x, int xs, int ldx, float* y, int ys, int ldy, int rows, Epi epi, cudaStream_t s);

// The router: y[e] = W[e] . x for W BF16 [128][2688] as the checkpoint stores it, sums in fp32.
void router(const uint16_t* w, const float* x, float* y, cudaStream_t s);
// The same for rows <= kMaxRows rows: y [rows][128], x [rows][2688].
void router_n(const uint16_t* w, const float* x, int rows, float* y, cudaStream_t s);

// y[t] = x[t] / rms(x[t]) * w for rows t (hidden size).
void rmsnorm(const float* x, const float* w, float* y, int rows, cudaStream_t s);
void rmsnorm2(const float* x, const float* w1, float* y1, const float* w2, float* y2, cudaStream_t s);   // one row

// x[t] = embedding row ids[*pos + t] (BF16 table in mapped host memory).
void embed(const uint16_t* table, const int* ids, const int* pos, float* x, int rows, cudaStream_t s);

// Mamba-2, one token: conv over xBC (state: last 3 inputs per channel), SSM step (state fp32 [64][64][128]),
// gated RMSNorm. zxbcdt: in_proj output [10304]. Writes y_norm [4096].
struct MambaW {
    const float* conv_w;   // [6144][4], tap 3 = newest
    const float* conv_b;   // [6144]
    const float* a;        // [64] = -exp(A_log)
    const float* d;        // [64]
    const float* dt_bias;  // [64]
    const float* norm_w;   // [4096]
};
void mamba_step(const MambaW& w, const float* zxbcdt, float* conv_state, float* ssm_state, float* xbc, float* y,
                float* y_norm, cudaStream_t s);

// One attention layer's KV cache, [position][2 KV heads][128]: FP16 bits (k, v), or with kv8 (k8 set) int8 codes
// c + 128 (k8, v8) times an FP16 power of two per 64 values (ks, vs: [position][2 KV heads][2]; src/nh/kv8.cuh).
struct KvLayer {
    uint16_t* k = nullptr;
    uint16_t* v = nullptr;
    uint8_t* k8 = nullptr;
    uint8_t* v8 = nullptr;
    uint16_t* ks = nullptr;
    uint16_t* vs = nullptr;
};

// Attention, one token: append k, v (from qkv [4608] = q | k | v) at *pos to the cache, then attend over positions
// 0..*pos. part: scratch [kMaxRows][2][max_splits][16][130]. out [4096].
// rows > 1 (a verify step): rows at positions *pos .. *pos + rows - 1, qkv [rows][kQKV], out [rows][kQDim]; each row
// sees the cache up to its own position. pdl: the launches as programmatic dependent ones (pdl.cuh; kv8 only).
void attn_step(const float* qkv, const KvLayer& kv, const int* pos, int max_ctx, float* part, float* out,
               cudaStream_t s, int rows = 1, bool pdl = false);
int attn_max_splits(int max_ctx);

// MoE routing of one token row: logits [128] (router product, fp32), sigmoid, top 6 by sigmoid + bias, weights
// normalised times 2.5. Experts with gpu_slot[e] >= 0 go to the GPU list (gpu_list, gpu_w, gpu_n); the others to the
// cores: the MoeJob in mapped memory is filled (with xn quantised to int8 per 16) and its seq stored last. job null:
// the GPU holds every expert, no job is written (then no moe_wait, and moe_combine / moe_combine_rows get done null).
struct MoeSel {
    int* gpu_list;      // [kTopK] slots into the hot-expert table
    float* gpu_w;       // [kTopK]
    int* gpu_n;
    uint32_t* counter;  // device: handoffs so far
    uint32_t* route_counts = nullptr;   // device [23][128]: how often decode chose each expert (Model::decode_routing)
    uint8_t* route_trace = nullptr;     // device [trace_cap][23][6]: the experts chosen at position *pos (or null)
    uint8_t* route_last = nullptr;      // mapped [23][6]: this step's choices, for the adaptive hot set (or null)
    const int* pos = nullptr;
    int trace_cap = 0;
    uint32_t* gpu_n_hist = nullptr;     // device [7]: decode steps' MoE layers by their count of GPU experts (or null)
};
void moe_select(const float* logits, const float* bias, const int16_t* gpu_slot, const float* xn, int layer,
                const MoeSel& sel, MoeJob* job, cudaStream_t s);
// The adaptive hot set (model.cpp swap_tick): expert li's place, gpu_slot[li] = slot, and for slot >= 0 the slot's
// tables; one thread, in stream order before the next step reads them.
void set_expert_place(int16_t* gpu_slot, R8Dev* hot_up, R8Dev* hot_down, int li, int slot, R8Dev up, R8Dev down,
                      cudaStream_t s);
// A verify step's choices of MoE layer `layer` (ids [rows][6]) into out[row][23][6] (mapped), for the same.
void copy_route(const int* ids, int rows, int layer, uint8_t* out, cudaStream_t s);
// The cores' read-ahead (cpu_moe.cpp prefetch): the top-6 of MoE layer `layer` by its router logits taken on an
// earlier hidden state, the cold ones (gpu_slot < 0) written to the mapped hint with seq = ++*counter.
void moe_hint(const float* logits, const float* bias, const int16_t* gpu_slot, int layer, MoeHint* hint,
              uint32_t* counter, cudaStream_t s);
// Spins until the cores answered the last handoff (MoeDone.seq == *counter).
void moe_wait(const MoeDone* done, const uint32_t* counter, cudaStream_t s);
// x += shared + sum_i gpu_w[i] * yexp[i] + done.y[0]
void moe_combine(float* x, const float* shared, const float* yexp, const float* gpu_w, const int* gpu_n,
                 const MoeDone* done, cudaStream_t s);
// A verify step's GPU experts: the unique ones of the rows' top 6 (ids/wts [rows][6], gpu_slot the layer's table) as
// slots in list[*count], and w[r][kTopK] for each row's choices, in their order, the weight and the place in the list
// as a float (weight 0: an expert of the cores).
void moe_hot_rows(const int* ids, const float* wts, int rows, const int16_t* gpu_slot, int* list, int* count, float* w,
                  cudaStream_t s);
// x[r] += shared[r] + done->y[r] + the sum of weight * yexp[place][r] over w[r], added as moe_combine adds one row's;
// yexp [count][rows][2688].
void moe_combine_rows(float* x, const float* shared, const float* yexp, const float* w, const MoeDone* done, int rows,
                      cudaStream_t s);

// Greedy: ids[*pos + 1] = argmax logits unless that position is still in the prompt (< *prompt_end); always to
// *host_out (mapped); then *pos += 1.
void argmax_next(const float* logits, int* ids, int* pos, const int* prompt_end, int* host_out, cudaStream_t s);
// *pos = v (prompt start)
void set_pos(int* pos, int v, cudaStream_t s);

}  // namespace fp4::nh
