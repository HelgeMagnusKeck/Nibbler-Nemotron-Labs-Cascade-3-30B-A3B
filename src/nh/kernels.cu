// kernels.cu - the decode-step kernels of kernels.h for the RTX 4070 Laptop GPU (sm_89). The 4-bit product is the
// heart: one warp per group of 8 rows, each lane one 16-byte chunk (8 rows x 4 inputs) per step, 512 contiguous bytes
// per warp per step; nibbles and E4M3 scales through shared-memory tables, FP32 arithmetic (W4A16 as the
// checkpoint defines it). The rest is small and written for clarity first.
#include "src/nh/kernels.h"

#include "src/nh/kv8.cuh"
#include "src/nh/machine.h"
#include "src/nh/pdl.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace fp4::nh {

namespace {

__constant__ float c_e2m1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                 -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

__device__ __forceinline__ float e4m3f(uint32_t b) {
    const uint32_t e = (b >> 3) & 15, m = b & 7;
    return e ? __uint_as_float(((e + 120) << 23) | (m << 20)) : static_cast<float>(m) * 0.001953125f;  // m/8 * 2^-6
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int T>
__device__ __forceinline__ void r8_core(const uint8_t* __restrict__ nib, const uint8_t* __restrict__ scl, int k,
                                        const float* __restrict__ x, int ldx, const float* lut, const float* slut,
                                        int group, int lane, float (&acc)[T][8]) {
    const int kb = k / 16, nchunk = k / 4;
    const uint4* pn = reinterpret_cast<const uint4*>(nib + static_cast<size_t>(group) * kb * kR8Block);
    const uint2* ps = reinterpret_cast<const uint2*>(scl + static_cast<size_t>(group) * kb * kR8Scales);
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[t][r] = 0.0f;
#pragma unroll 2
    for (int c = lane; c < nchunk; c += 32) {
        const uint4 w = __ldg(pn + c);
        const uint2 sb = __ldg(ps + (c >> 2));
        const uint32_t words[4] = {w.x, w.y, w.z, w.w};
        float wv[8][4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t v = words[q];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wv[q][i] = lut[(v >> (8 * i)) & 15];
                wv[q + 4][i] = lut[(v >> (8 * i + 4)) & 15];
            }
        }
        float sc[8];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            sc[r] = slut[(sb.x >> (8 * r)) & 127];
            sc[r + 4] = slut[(sb.y >> (8 * r)) & 127];
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * ldx) + c);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float p = fmaf(wv[r][3], xv.w, fmaf(wv[r][2], xv.z, fmaf(wv[r][1], xv.y, wv[r][0] * xv.x)));
                acc[t][r] = fmaf(p, sc[r], acc[t][r]);
            }
        }
    }
}

template <int T>
__device__ __forceinline__ void r8_store(float (&acc)[T][8], float gscale, int group, int lane, float* __restrict__ y,
                                         int ldy, Epi epi) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float mine = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float v = warp_sum(acc[t][r]);
            if (lane == r) mine = v;
        }
        if (lane < 8) {
            float v = mine * gscale;
            float* dst = y + static_cast<size_t>(t) * ldy + 8 * group + lane;
            if (epi == Epi::add) v += *dst;
            else if (epi == Epi::relu2) { v = fmaxf(v, 0.0f); v *= v; }
            *dst = v;
        }
    }
}

__device__ __forceinline__ void load_luts(float* lut, float* slut) {
    if (threadIdx.x < 16) lut[threadIdx.x] = c_e2m1[threadIdx.x];
    if (threadIdx.x < 128) slut[threadIdx.x] = e4m3f(threadIdx.x);
    __syncthreads();
}

template <int T>
__global__ void __launch_bounds__(256) gemv_r8_kernel(const uint8_t* __restrict__ nib, const uint8_t* __restrict__ scl,
                                                      float gscale, int n, int k, const float* __restrict__ x, int ldx,
                                                      float* __restrict__ y, int ldy, Epi epi) {
    __shared__ float lut[16], slut[128];
    load_luts(lut, slut);
    const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (group >= n / 8) return;
    float acc[T][8];
    r8_core<T>(nib, scl, k, x, ldx, lut, slut, group, lane, acc);
    r8_store<T>(acc, gscale, group, lane, y, ldy, epi);
}

template <int T>
__global__ void __launch_bounds__(256) gemv_r8_list_kernel(const R8Dev* __restrict__ table, const int* __restrict__ list,
                                                           const int* __restrict__ count, int n, int k,
                                                           const float* __restrict__ x, int xs, int ldx,
                                                           float* __restrict__ y, int ys, int ldy, Epi epi) {
    if (static_cast<int>(blockIdx.y) >= *count) return;
    __shared__ float lut[16], slut[128];
    load_luts(lut, slut);
    const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (group >= n / 8) return;
    const R8Dev m = table[list[blockIdx.y]];
    float acc[T][8];
    r8_core<T>(m.nib, m.scl, k, x + static_cast<size_t>(blockIdx.y) * xs, ldx, lut, slut, group, lane, acc);
    r8_store<T>(acc, m.gscale, group, lane, y + static_cast<size_t>(blockIdx.y) * ys, ldy, epi);
}

__global__ void __launch_bounds__(256) gemv_r8_moe_kernel(const R8Dev* __restrict__ table, const int* __restrict__ list,
                                                          const int* __restrict__ count, int n, int k,
                                                          const float* __restrict__ x, int xs, float* __restrict__ y,
                                                          int ys, R8Dev sh, int sh_n, int sh_k,
                                                          const float* __restrict__ sh_x, float* __restrict__ sh_y,
                                                          Epi epi) {
    const int ey = static_cast<int>(blockIdx.y) - 1;   // -1: the shared expert
    if (ey >= *count) return;
    __shared__ float lut[16], slut[128];
    load_luts(lut, slut);
    const int group = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (group >= (ey < 0 ? sh_n : n) / 8) return;
    const R8Dev m = ey < 0 ? sh : table[list[ey]];
    float acc[1][8];
    r8_core<1>(m.nib, m.scl, ey < 0 ? sh_k : k, ey < 0 ? sh_x : x + static_cast<size_t>(ey) * xs, 0, lut, slut, group,
               lane, acc);
    r8_store<1>(acc, m.gscale, group, lane, ey < 0 ? sh_y : y + static_cast<size_t>(ey) * ys, 0, epi);
}

// y[n] = W[n] . x, W fp32 row-major [n][k]: one warp per row (the router: 128 x 2688, exact as the checkpoint asks).
// The router, BF16 weights (half the bytes of fp32, the same values): one warp per expert, a lane takes 4 values in
// every 128 as before (the same sums in the same order), all 21 loads issued before the first sum.
constexpr int kRouterIt = kHidden / 4 / 32;
static_assert(kRouterIt * 128 == kHidden);
__device__ __forceinline__ float4 bf16x4(uint2 v) {
    return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16),
                       __uint_as_float(v.y & 0xffff0000u));
}

__global__ void __launch_bounds__(256) router_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                                                     float* __restrict__ y) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= kExperts) return;
    const uint2* wr = reinterpret_cast<const uint2*>(w + static_cast<size_t>(row) * kHidden);
    const float4* xv = reinterpret_cast<const float4*>(x);
    uint2 wv[kRouterIt];
#pragma unroll
    for (int j = 0; j < kRouterIt; ++j) wv[j] = __ldg(wr + lane + 32 * j);
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < kRouterIt; ++j) {
        const float4 a = bf16x4(wv[j]), b = __ldg(xv + lane + 32 * j);
        acc = fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, acc))));
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// y[r][e] = W[e] . x[r] for r < rows (<= kMaxRows): the router over a verify step's rows.
__global__ void __launch_bounds__(256) router_n_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                                                       int rows, float* __restrict__ y) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= kExperts) return;
    const int n = kExperts, k = kHidden;
    const uint2* wr = reinterpret_cast<const uint2*>(w + static_cast<size_t>(row) * k);
    uint2 wv[kRouterIt];
#pragma unroll
    for (int j = 0; j < kRouterIt; ++j) wv[j] = __ldg(wr + lane + 32 * j);
    float acc[kMaxRows] = {};
#pragma unroll
    for (int j = 0; j < kRouterIt; ++j) {
        const int i = lane + 32 * j;
        const float4 a = bf16x4(wv[j]);
#pragma unroll
        for (int t = 0; t < kMaxRows; ++t) {
            if (t < rows) {
                const float4 b = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * k) + i);
                acc[t] = fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, acc[t]))));
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kMaxRows; ++t) {
        if (t < rows) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) y[static_cast<size_t>(t) * n + row] = v;
        }
    }
}

__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y) {
    const float* xr = x + static_cast<size_t>(blockIdx.x) * kHidden;
    float* yr = y + static_cast<size_t>(blockIdx.x) * kHidden;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) ss += xr[i] * xr[i];
    __shared__ float red[32];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) red[0] = rsqrtf(v / kHidden + kEps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) yr[i] = xr[i] * inv * w[i];
}

// One row normalised once and scaled by two weight vectors: the layer after a MoE layer and the next MoE layer's
// hint read the same x (each output as rmsnorm_kernel computes it).
__global__ void rmsnorm2_kernel(const float* __restrict__ x, const float* __restrict__ w1, float* __restrict__ y1,
                                const float* __restrict__ w2, float* __restrict__ y2) {
    float ss = 0.0f;
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) ss += x[i] * x[i];
    __shared__ float red[32];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) red[0] = rsqrtf(v / kHidden + kEps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
        y1[i] = x[i] * inv * w1[i];
        y2[i] = x[i] * inv * w2[i];
    }
}

__global__ void embed_kernel(const uint16_t* __restrict__ table, const int* __restrict__ ids, const int* __restrict__ pos,
                             float* __restrict__ x) {
    const int id = ids[*pos + blockIdx.x];
    const uint16_t* row = table + static_cast<size_t>(id) * kHidden;
    float* xr = x + static_cast<size_t>(blockIdx.x) * kHidden;
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) xr[i] = __uint_as_float(static_cast<uint32_t>(row[i]) << 16);
}

__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float softplus(float v) { return v > 20.0f ? v : log1pf(expf(v)); }

__global__ void mamba_conv_kernel(const float* __restrict__ conv_w, const float* __restrict__ conv_b,
                                  const float* __restrict__ zxbcdt, float* __restrict__ state, float* __restrict__ xbc) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= kMConv) return;
    const float in = zxbcdt[kMInner + ch];
    float* st = state + static_cast<size_t>(ch) * 3;
    const float s0 = st[0], s1 = st[1], s2 = st[2];
    const float* w = conv_w + static_cast<size_t>(ch) * 4;
    const float v = conv_b[ch] + w[0] * s0 + w[1] * s1 + w[2] * s2 + w[3] * in;
    st[0] = s1; st[1] = s2; st[2] = in;
    xbc[ch] = silu(v);
}

// One block per head: 8 warps, warp w the head dims p = w*8 .. w*8+7, lane the states n = 4*lane .. 4*lane+3.
__global__ void __launch_bounds__(256) mamba_ssm_kernel(const float* __restrict__ a, const float* __restrict__ d,
                                                        const float* __restrict__ dt_bias,
                                                        const float* __restrict__ zxbcdt, const float* __restrict__ xbc,
                                                        float* __restrict__ ssm, float* __restrict__ y) {
    const int h = blockIdx.x, g = h / (kMHeads / kMGroups);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float dt = softplus(zxbcdt[kMInner + kMConv + h] + dt_bias[h]);
    const float da = expf(dt * a[h]);
    const float4 b4 = reinterpret_cast<const float4*>(xbc + kMInner + g * kMState)[lane];
    const float4 c4 = reinterpret_cast<const float4*>(xbc + kMInner + kMGroups * kMState + g * kMState)[lane];
    float4* st = reinterpret_cast<float4*>(ssm + static_cast<size_t>(h) * kMHeadDim * kMState);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int p = warp * 8 + i;
        const float xp = xbc[h * kMHeadDim + p];
        const float dx = dt * xp;
        float4 s = st[p * (kMState / 4) + lane];
        s.x = fmaf(s.x, da, dx * b4.x);
        s.y = fmaf(s.y, da, dx * b4.y);
        s.z = fmaf(s.z, da, dx * b4.z);
        s.w = fmaf(s.w, da, dx * b4.w);
        st[p * (kMState / 4) + lane] = s;
        const float yp = warp_sum(fmaf(s.w, c4.w, fmaf(s.z, c4.z, fmaf(s.y, c4.y, s.x * c4.x))));
        if (lane == 0) y[h * kMHeadDim + p] = yp + d[h] * xp;
    }
}

// One block per norm group of 512: t = y * silu(z), RMS over the group, times weight.
__global__ void __launch_bounds__(512) gated_norm_kernel(const float* __restrict__ y, const float* __restrict__ zxbcdt,
                                                         const float* __restrict__ w, float* __restrict__ out) {
    const int i = blockIdx.x * kMNormGroup + threadIdx.x;
    const float t = y[i] * silu(zxbcdt[i]);
    __shared__ float red[16];
    float ss = warp_sum(t * t);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < 16 ? red[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) red[0] = rsqrtf(v / kMNormGroup + kEps);
    }
    __syncthreads();
    out[i] = t * red[0] * w[i];
}

constexpr int kGqa = kQHeads / kKVHeads;   // 16 query heads per KV head
constexpr int kPart = kHeadDim + 2;

__global__ void kv_append_kernel(const float* __restrict__ qkv, uint16_t* __restrict__ kc, uint16_t* __restrict__ vc,
                                 const int* __restrict__ pos) {
    pdl_trigger();
    pdl_wait();
    const int p = *pos + blockIdx.x, i = threadIdx.x;   // block per row, 256 threads: 2 heads x 128
    const size_t at = static_cast<size_t>(p) * kKVDim + i;
    qkv += static_cast<size_t>(blockIdx.x) * kQKV;
    kc[at] = __half_as_ushort(__float2half_rn(qkv[kQDim + i]));
    vc[at] = __half_as_ushort(__float2half_rn(qkv[kQDim + kKVDim + i]));
}

// kv8: a block per row, a warp per group of 64 values (warps 0..3: K of head 0 dims 0..63, 64..127, head 1 ...; 4..7 V)
__global__ void kv8_append_kernel(const float* __restrict__ qkv, uint8_t* __restrict__ k8, uint8_t* __restrict__ v8,
                                  uint16_t* __restrict__ ks, uint16_t* __restrict__ vs, const int* __restrict__ pos) {
    pdl_trigger();
    pdl_wait();
    const int p = *pos + blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31, isv = w >> 2, g = w & 3;
    const float2 x = *reinterpret_cast<const float2*>(qkv + static_cast<size_t>(blockIdx.x) * kQKV + kQDim + isv * kKVDim +
                                                      g * 64 + 2 * lane);
    uint16_t scale;
    const uint32_t codes = kv8_quant_pair(x.x, x.y, scale);
    *reinterpret_cast<uint16_t*>((isv ? v8 : k8) + static_cast<size_t>(p) * kKVDim + g * 64 + 2 * lane) =
        static_cast<uint16_t>(codes);
    if (lane == 0) (isv ? vs : ks)[static_cast<size_t>(p) * 4 + g] = scale;
}

// Decode attention on the tensor pipe: a CTA of 4 warps per (row, KV head, range of 256 keys), each warp 64 keys in
// steps of 16 with the row's 16 query heads as the mma's 16 rows. K and V go from global memory straight into mma
// fragments (no shared memory, no barrier in the loop): the head dims are permuted alike in Q and K so that a
// thread's K bytes of a key are 16 contiguous ones, and V's two keys per register are paired with a byte permute,
// which leaves each thread's O dims contiguous. Q goes in as two FP16 products (fp16(Q) and the rest): FP16 Q alone
// missed attn_dec_tests' bound by 2.8x on peaked softmax (the FP32 Q of the scalar kernel before); scores, softmax
// and O are FP32. Against that scalar kernel (2026-12-22, in-graph, 6 layers a token): 2K 0.352 -> 0.153 ms, 32K
// 1.180 -> 0.982, 60K 2.020 -> 1.765 (203 GB/s); a 43.5K rewrite with drafts 123.5 -> 143.9 tok/s, mostly the verify
// steps, whose 2..8 rows each cost a full pass of their own before.
constexpr int kMmaWarps = 4;
constexpr int kMmaSplit = 256;                         // keys per CTA
constexpr int kMmaWarpKeys = kMmaSplit / kMmaWarps;    // 64 keys per warp
constexpr float kAttnScaleLog2 = 1.4426950408889634f * 0.08838834764831845f;   // log2(e) / sqrt(128)

__device__ __forceinline__ void mma_f16f32(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t u4_word(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// 168 registers, 29 KB of shared memory: three CTAs per SM. kKv8: the cache in kv8 codes (kv8.cuh), decoded in
// registers to the same FP16 fragments (kc, vc unused; else k8, v8, ks, vs).
template <bool kKv8>
__global__ void __launch_bounds__(kMmaWarps * 32, 2) attn_mma_kernel(const float* __restrict__ qkv,
                                                                    const uint16_t* __restrict__ kc,
                                                                    const uint16_t* __restrict__ vc,
                                                                    const uint8_t* __restrict__ k8,
                                                                    const uint8_t* __restrict__ v8,
                                                                    const uint32_t* __restrict__ ks,
                                                                    const uint32_t* __restrict__ vs,
                                                                    const int* __restrict__ pos, int max_splits,
                                                                    float* __restrict__ part) {
    pdl_trigger();
    const int kvh = blockIdx.x % kKVHeads, row = blockIdx.x / kKVHeads, split = blockIdx.y;
    const int len = *pos + row + 1, p0 = split * kMmaSplit;
    if (p0 >= len) return;
    pdl_wait();   // split 0 always gets here
    __shared__ float so[kMmaWarps - 1][kGqa][kHeadDim];
    __shared__ float sm[kMmaWarps][kGqa], sl[kMmaWarps][kGqa];
    __shared__ uint4 sqlo[8][32];   // Q - fp16(Q) as A fragments per k-step and lane (the same for the 4 warps)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gr = lane >> 2, c = lane & 3;
    const int w0 = p0 + warp * kMmaWarpKeys, w1 = min(w0 + kMmaWarpKeys, len);
    const float neg_inf = __int_as_float(0xff800000);

    // Q as A fragments. k-step 2j + s: logical k 2c, 2c+1 = dims 32j + 8c + 4s + {0, 1}; k 2c+8, 2c+9 = + {2, 3}.
    uint32_t qa[8][4];
    {
        const float* q = qkv + static_cast<size_t>(row) * kQKV + static_cast<size_t>(kvh) * kGqa * kHeadDim;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int d = 32 * (kk >> 1) + 8 * c + 4 * (kk & 1);
            const float4 x0 = *reinterpret_cast<const float4*>(q + gr * kHeadDim + d);
            const float4 x1 = *reinterpret_cast<const float4*>(q + (gr + 8) * kHeadDim + d);
            qa[kk][0] = pack_half2(x0.x, x0.y);
            qa[kk][1] = pack_half2(x1.x, x1.y);
            qa[kk][2] = pack_half2(x0.z, x0.w);
            qa[kk][3] = pack_half2(x1.z, x1.w);
            if (warp == 0) {   // the rest of Q in a second fp16 product: Q to ~22 bits, as the FP32 Q of before
                auto lo = [](float x) { return x - __half2float(__float2half_rn(x)); };
                sqlo[kk][lane] = make_uint4(pack_half2(lo(x0.x), lo(x0.y)), pack_half2(lo(x1.x), lo(x1.y)),
                                            pack_half2(lo(x0.z), lo(x0.w)), pack_half2(lo(x1.z), lo(x1.w)));
            }
        }
    }
    __syncthreads();

    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float m0 = neg_inf, m1 = neg_inf, l0 = 0.0f, l1 = 0.0f;   // heads gr and gr + 8
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    const uint2 zero8 = make_uint2(0x80808080u, 0x80808080u);   // kv8 codes of 0
    // kv8: a step's codes and scales are loaded one step ahead (half the bytes of FP16 per thread left the loads
    // short of the bandwidth: 181 against 209 GB/s in-graph at 43.5K)
    struct Raw8 {
        uint2 k[2][4], v[4][2];
        uint32_t ks[2], vs[4];
    };
    auto load8 = [&](int kb) {
        Raw8 r;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int key = kb + 8 * t + gr;
            const size_t kh = static_cast<size_t>(key) * kKVHeads + kvh;
            const bool ok = key < len;
            const uint2* src = reinterpret_cast<const uint2*>(k8 + kh * kHeadDim + 8 * c);
            r.ks[t] = ok ? ks[kh] : 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) r.k[t][j] = ok ? src[4 * j] : zero8;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int key = kb + 8 * (i >> 1) + 2 * c + (i & 1);
            const size_t kh = static_cast<size_t>(key) * kKVHeads + kvh;
            const bool ok = key < len;
            const uint2* src = reinterpret_cast<const uint2*>(v8 + kh * kHeadDim + 8 * gr);
            r.vs[i] = ok ? vs[kh] : 0u;
            r.v[i][0] = ok ? src[0] : zero8;
            r.v[i][1] = ok ? src[8] : zero8;
        }
        return r;
    };
    Raw8 nx{};
    if constexpr (kKv8)
        if (w0 < w1) nx = load8(w0);

    for (int kb = w0; kb < w1; kb += 16) {
        Raw8 cu{};
        if constexpr (kKv8) {
            cu = nx;
            if (kb + 16 < w1) nx = load8(kb + 16);
        }
        // K of keys kb + 8t + gr (n-tile t), the 16 bytes at dims 32j + 8c: B of k-steps 2j, 2j + 1
        uint4 kr[2][4];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int key = kb + 8 * t + gr;
            const size_t kh = static_cast<size_t>(key) * kKVHeads + kvh;
            if constexpr (kKv8) {   // 8 codes per 16 bytes of FP16; dims 0..63 and 64..127 have a scale each
#pragma unroll
                for (int j = 0; j < 4; ++j) kr[t][j] = kv8_decode8(cu.k[t][j], kv8_dup(cu.ks[t], j >> 1));
            } else {
                const uint4* src = reinterpret_cast<const uint4*>(kc + kh * kHeadDim + 8 * c);
#pragma unroll
                for (int j = 0; j < 4; ++j) kr[t][j] = key < len ? src[4 * j] : zero;
            }
        }
        // V of keys kb + 2c, + 1, kb + 8 + 2c, + 1 at dims 8gr .. 8gr + 7 and 64 + 8gr .. (unwritten rows read as 0:
        // a NaN there would survive p = 0; kv8's zero codes with a zero scale decode to 0)
        uint4 vr[4][2];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int key = kb + 8 * (i >> 1) + 2 * c + (i & 1);
            const size_t kh = static_cast<size_t>(key) * kKVHeads + kvh;
            if constexpr (kKv8) {
                vr[i][0] = kv8_decode8(cu.v[i][0], kv8_dup(cu.vs[i], 0));
                vr[i][1] = kv8_decode8(cu.v[i][1], kv8_dup(cu.vs[i], 1));
            } else {
                const uint4* src = reinterpret_cast<const uint4*>(vc + kh * kHeadDim + 8 * gr);
                vr[i][0] = key < len ? src[0] : zero;
                vr[i][1] = key < len ? src[8] : zero;
            }
        }

        float s[2][4];
#pragma unroll
        for (int t = 0; t < 2; ++t) s[t][0] = s[t][1] = s[t][2] = s[t][3] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const uint4 l4 = sqlo[kk][lane];
            const uint32_t ql[4] = {l4.x, l4.y, l4.z, l4.w};
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint32_t bk0 = (kk & 1) ? kr[t][kk >> 1].z : kr[t][kk >> 1].x;
                const uint32_t bk1 = (kk & 1) ? kr[t][kk >> 1].w : kr[t][kk >> 1].y;
                mma_f16f32(s[t], qa[kk], bk0, bk1);
                mma_f16f32(s[t], ql, bk0, bk1);
            }
        }
        if (kb + 16 > len) {
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int e = 0; e < 2; ++e)
                    if (kb + 8 * t + 2 * c + e >= len) s[t][e] = s[t][2 + e] = neg_inf;
        }

        // online softmax in exp2 units (fattn's form); a head with no key yet exponentiates against 0
        float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
        float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mn0 = fmaxf(m0, mx0 * kAttnScaleLog2), mn1 = fmaxf(m1, mx1 * kAttnScaleLog2);
        const float b0 = mn0 == neg_inf ? 0.0f : mn0, b1 = mn1 == neg_inf ? 0.0f : mn1;
        const float al0 = ex2_approx(m0 - b0), al1 = ex2_approx(m1 - b1);
        m0 = mn0;
        m1 = mn1;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            s[t][0] = ex2_approx(__fmaf_rn(s[t][0], kAttnScaleLog2, -b0));
            s[t][1] = ex2_approx(__fmaf_rn(s[t][1], kAttnScaleLog2, -b0));
            s[t][2] = ex2_approx(__fmaf_rn(s[t][2], kAttnScaleLog2, -b1));
            s[t][3] = ex2_approx(__fmaf_rn(s[t][3], kAttnScaleLog2, -b1));
        }
        l0 = __fmaf_rn(l0, al0, (s[0][0] + s[0][1]) + (s[1][0] + s[1][1]));
        l1 = __fmaf_rn(l1, al1, (s[0][2] + s[0][3]) + (s[1][2] + s[1][3]));
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            o[j][0] *= al0;
            o[j][1] *= al0;
            o[j][2] *= al1;
            o[j][3] *= al1;
        }
        const uint32_t pa[4] = {pack_half2(s[0][0], s[0][1]), pack_half2(s[0][2], s[0][3]),
                                pack_half2(s[1][0], s[1][1]), pack_half2(s[1][2], s[1][3])};
        // O n-tile 8h + e: B column gr = dim 64h + 8gr + e, so this thread's O holds dims 64h + 16c + e, + 8
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t sel = (e & 1) ? 0x7632u : 0x5410u;
                const uint32_t bb0 = __byte_perm(u4_word(vr[0][h], e >> 1), u4_word(vr[1][h], e >> 1), sel);
                const uint32_t bb1 = __byte_perm(u4_word(vr[2][h], e >> 1), u4_word(vr[3][h], e >> 1), sel);
                mma_f16f32(o[8 * h + e], pa, bb0, bb1);
            }
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    // warps 1..3 park their sums; warp 0 merges them into its own in its fragment layout (24 KB of shared memory
    // instead of 32: three CTAs fit an SM)
    if (warp > 0) {
        if (c == 0) {
            sm[warp][gr] = m0;
            sm[warp][gr + 8] = m1;
            sl[warp][gr] = l0;
            sl[warp][gr + 8] = l1;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int d = 64 * h + 16 * c + e;
                so[warp - 1][gr][d] = o[8 * h + e][0];
                so[warp - 1][gr][d + 8] = o[8 * h + e][1];
                so[warp - 1][gr + 8][d] = o[8 * h + e][2];
                so[warp - 1][gr + 8][d + 8] = o[8 * h + e][3];
            }
    }
    __syncthreads();
    if (warp > 0) return;
    float mm0 = m0, mm1 = m1;   // warp 0 always has a key: finite
#pragma unroll
    for (int w = 1; w < kMmaWarps; ++w) {
        mm0 = fmaxf(mm0, sm[w][gr]);
        mm1 = fmaxf(mm1, sm[w][gr + 8]);
    }
    float f0[kMmaWarps], f1[kMmaWarps];
    f0[0] = ex2_approx(m0 - mm0);
    f1[0] = ex2_approx(m1 - mm1);
    float ll0 = l0 * f0[0], ll1 = l1 * f1[0];
#pragma unroll
    for (int w = 1; w < kMmaWarps; ++w) {
        f0[w] = ex2_approx(sm[w][gr] - mm0);
        f1[w] = ex2_approx(sm[w][gr + 8] - mm1);
        ll0 = __fmaf_rn(sl[w][gr], f0[w], ll0);
        ll1 = __fmaf_rn(sl[w][gr + 8], f1[w], ll1);
    }
    float* pb = part + ((static_cast<size_t>(row) * kKVHeads + kvh) * max_splits + split) * kGqa * kPart;
    float* p0r = pb + gr * kPart;
    float* p1r = pb + (gr + 8) * kPart;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = 64 * h + 16 * c + e;
            float v[4] = {o[8 * h + e][0] * f0[0], o[8 * h + e][1] * f0[0], o[8 * h + e][2] * f1[0],
                          o[8 * h + e][3] * f1[0]};
#pragma unroll
            for (int w = 1; w < kMmaWarps; ++w) {
                v[0] = __fmaf_rn(so[w - 1][gr][d], f0[w], v[0]);
                v[1] = __fmaf_rn(so[w - 1][gr][d + 8], f0[w], v[1]);
                v[2] = __fmaf_rn(so[w - 1][gr + 8][d], f1[w], v[2]);
                v[3] = __fmaf_rn(so[w - 1][gr + 8][d + 8], f1[w], v[3]);
            }
            p0r[d] = v[0];
            p0r[d + 8] = v[1];
            p1r[d] = v[2];
            p1r[d + 8] = v[3];
        }
    if (c == 0) {
        p0r[kHeadDim] = mm0;
        p0r[kHeadDim + 1] = ll0;
        p1r[kHeadDim] = mm1;
        p1r[kHeadDim + 1] = ll1;
    }
}

// Merges attn_mma_kernel's key ranges (max in exp2 units): block (head, row), thread = dim.
__global__ void __launch_bounds__(kHeadDim) attn_mma_combine_kernel(const float* __restrict__ part,
                                                                   const int* __restrict__ pos, int max_splits,
                                                                   float* __restrict__ out) {
    extern __shared__ float sf[];   // [ns] the ranges' weights
    pdl_trigger();
    pdl_wait();
    __shared__ float red[2][kHeadDim / 32];
    const int h = blockIdx.x, row = blockIdx.y, kvh = h / kGqa, hl = h % kGqa, dd = threadIdx.x;
    const int lane = dd & 31, wid = dd >> 5;
    const int ns = (*pos + row + 1 + kMmaSplit - 1) / kMmaSplit;
    constexpr size_t kStride = static_cast<size_t>(kGqa) * kPart;
    const float* p = part + (static_cast<size_t>(row) * kKVHeads + kvh) * max_splits * kStride + hl * kPart;
    float mx = __int_as_float(0xff800000);
    for (int s = dd; s < ns; s += kHeadDim) mx = fmaxf(mx, p[s * kStride + kHeadDim]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[0][wid] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(red[0][0], red[0][1]), fmaxf(red[0][2], red[0][3]));
    float l = 0.0f;
    for (int s = dd; s < ns; s += kHeadDim) {
        const float f = ex2_approx(p[s * kStride + kHeadDim] - mx);
        sf[s] = f;
        l = __fmaf_rn(p[s * kStride + kHeadDim + 1], f, l);
    }
    l = warp_sum(l);
    if (lane == 0) red[1][wid] = l;
    __syncthreads();
    l = (red[1][0] + red[1][1]) + (red[1][2] + red[1][3]);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int s = 0;
    for (; s + 4 <= ns; s += 4) {
        a0 = __fmaf_rn(p[s * kStride + dd], sf[s], a0);
        a1 = __fmaf_rn(p[(s + 1) * kStride + dd], sf[s + 1], a1);
        a2 = __fmaf_rn(p[(s + 2) * kStride + dd], sf[s + 2], a2);
        a3 = __fmaf_rn(p[(s + 3) * kStride + dd], sf[s + 3], a3);
    }
    for (; s < ns; ++s) a0 = __fmaf_rn(p[s * kStride + dd], sf[s], a0);
    out[static_cast<size_t>(row) * kQDim + h * kHeadDim + dd] = ((a0 + a1) + (a2 + a3)) / l;
}

// The top kTopK of c over a block of 128 threads (thread e holds expert e's value), ties to the lower index.
__device__ void block_topk(float c, int e, int* chosen, float* red_v, int* red_i) {
    for (int k = 0; k < kTopK; ++k) {
        float bv = c;
        int bi = e;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((e & 31) == 0) { red_v[e >> 5] = bv; red_i[e >> 5] = bi; }
        __syncthreads();
        if (e == 0) {
            float v = red_v[0];
            int i = red_i[0];
            for (int w = 1; w < 4; ++w)
                if (red_v[w] > v || (red_v[w] == v && red_i[w] < i)) { v = red_v[w]; i = red_i[w]; }
            chosen[k] = i;
        }
        __syncthreads();
        if (e == chosen[k]) c = -FLT_MAX;
        __syncthreads();
    }
}

// The hint after block_topk chose (thread e == 0 writes).
__device__ void hint_rest(int e, const int* chosen, const int16_t* __restrict__ gpu_slot, int layer, MoeHint* hint,
                          uint32_t* counter) {
    if (e == 0) {
        int n = 0;
        for (int k = 0; k < kTopK; ++k)
            if (gpu_slot[chosen[k]] < 0) hint->ids[n++] = chosen[k];
        hint->n = n;
        hint->layer = static_cast<uint32_t>(layer);
        __threadfence_system();
        const uint32_t seq = *counter + 1;
        *counter = seq;
        hint->seq = seq;
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(128) moe_hint_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                                       const int16_t* __restrict__ gpu_slot, int layer, MoeHint* hint,
                                                       uint32_t* counter) {
    const int e = threadIdx.x;
    __shared__ int chosen[kTopK];
    __shared__ float red_v[4];
    __shared__ int red_i[4];
    block_topk(1.0f / (1.0f + expf(-logits[e])) + bias[e], e, chosen, red_v, red_i);
    hint_rest(e, chosen, gpu_slot, layer, hint, counter);
}

// The handoff after block_topk chose: xn as int8 for the cores, the GPU's list, the job posted (every thread of the
// block calls it; sig[] holds the experts' sigmoids).
__device__ void select_rest(int e, const float* sig, const int* chosen, const int16_t* __restrict__ gpu_slot,
                            const float* xn, int layer, const MoeSel& sel, MoeJob* job) {
    // the int8 form of xn for the cores: 168 blocks of 16, each written as one 16-byte store per array. Byte-wise
    // stores into mapped memory were one PCIe write each: 97 us per layer (profile, 2026-12-22).
    // No job (null, only where there is no core pool): the GPU holds every expert, nothing is handed over.
    const bool hand = kHasCorePool || job;
    for (int b = e; hand && b < kHidden / 16; b += blockDim.x) {
        float v[16];
        const float4* src = reinterpret_cast<const float4*>(xn + 16 * b);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f = src[i];
            v[4 * i] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
        }
        float mx = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) mx = fmaxf(mx, fabsf(v[i]));
        const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
        job->xs[0][b] = mx / 127.0f;
        uint32_t q[4] = {};
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int x = __float2int_rn(v[i] * inv);
            q[i / 4] |= (static_cast<uint32_t>(x) & 0xFFu) << (8 * (i % 4));
            sum += x;
        }
        *reinterpret_cast<uint4*>(&job->xq[0][16 * b]) = make_uint4(q[0], q[1], q[2], q[3]);
        job->xc[0][b] = -12 * sum;
    }
    if (e == 0) {
        float sum = 0.0f;
        for (int k = 0; k < kTopK; ++k) sum += sig[chosen[k]];
        const float norm = kRoutedScale / (sum + 1e-20f);
        int ng = 0, nc = 0;
        for (int k = 0; k < kTopK; ++k) {
            const int ex = chosen[k];
            const float w = sig[ex] * norm;
            const int slot = gpu_slot[ex];
            if (slot >= 0) { sel.gpu_list[ng] = slot; sel.gpu_w[ng] = w; ++ng; }
            else if (hand) { job->ids[0][nc] = ex; job->w[0][nc] = w; ++nc; }
        }
        *sel.gpu_n = ng;
        if (sel.gpu_n_hist) ++sel.gpu_n_hist[ng];
        if (sel.route_counts)
            for (int k = 0; k < kTopK; ++k) ++sel.route_counts[layer * kExperts + chosen[k]];
        if (sel.route_last)
            for (int k = 0; k < kTopK; ++k) sel.route_last[layer * kTopK + k] = static_cast<uint8_t>(chosen[k]);
        if (sel.route_trace) {
            uint8_t* t = sel.route_trace + (static_cast<size_t>(*sel.pos % sel.trace_cap) * kMoeLayers + layer) * kTopK;
            for (int k = 0; k < kTopK; ++k) t[k] = static_cast<uint8_t>(chosen[k]);
        }
        if (hand) {
            job->n[0] = nc;
            job->layer = static_cast<uint32_t>(layer);
            job->rows = 1;
        }
    }
    if (!hand) return;
    __threadfence_system();
    __syncthreads();
    if (e == 0) {
        const uint32_t seq = *sel.counter + 1;
        *sel.counter = seq;
        __threadfence_system();
        job->seq = seq;
        __threadfence_system();
    }
}

// One block of 128 threads (one per expert) for one token row.
__global__ void __launch_bounds__(128) moe_select_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                                         const int16_t* __restrict__ gpu_slot,
                                                         const float* __restrict__ xn, int layer, MoeSel sel,
                                                         MoeJob* job) {
    const int e = threadIdx.x;
    __shared__ float sig[kExperts];
    __shared__ int chosen[kTopK];
    __shared__ float red_v[4];
    __shared__ int red_i[4];
    const float sg = 1.0f / (1.0f + expf(-logits[e]));
    sig[e] = sg;
    block_topk(sg + bias[e], e, chosen, red_v, red_i);
    select_rest(e, sig, chosen, gpu_slot, xn, layer, sel, job);
}

__global__ void moe_wait_kernel(const MoeDone* done, const uint32_t* counter) {
    const uint32_t want = *counter;
    const volatile uint32_t* s = &done->seq;
    while (*s != want) {}
    __threadfence_system();
}

__global__ void moe_combine_kernel(float* __restrict__ x, const float* __restrict__ shared, const float* __restrict__ yexp,
                                   const float* __restrict__ gpu_w, const int* __restrict__ gpu_n, const MoeDone* done) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kHidden) return;
    float v = shared[i] + (kHasCorePool || done ? __ldcv(&done->y[0][i]) : 0.0f);
    const int n = *gpu_n;
    for (int s = 0; s < n; ++s) v += gpu_w[s] * yexp[static_cast<size_t>(s) * kHidden + i];
    x[i] += v;
}

// Unique GPU experts over the rows of a verify step (first-chosen order) and, for each row's kTopK choices in their
// order, the weight and the place of that expert in the list (weight 0: the cores' expert). One block of 64 threads.
__global__ void moe_hot_rows_kernel(const int* __restrict__ ids, const float* __restrict__ wts, int rows,
                                    const int16_t* __restrict__ gpu_slot, int* __restrict__ list, int* __restrict__ count,
                                    float* __restrict__ w) {
    __shared__ int ex[kMaxRows * kTopK];
    __shared__ int nu;
    if (threadIdx.x == 0) {
        int n = 0;
        for (int i = 0; i < rows * kTopK; ++i) {
            const int e = ids[i];
            if (gpu_slot[e] < 0) continue;
            int u = 0;
            while (u < n && ex[u] != e) ++u;
            if (u == n) ex[n++] = e;
        }
        nu = n;
        *count = n;
    }
    __syncthreads();
    for (int u = threadIdx.x; u < nu; u += blockDim.x) list[u] = gpu_slot[ex[u]];
    for (int i = threadIdx.x; i < rows * kTopK; i += blockDim.x) {
        int u = 0;
        while (u < nu && ex[u] != ids[i]) ++u;
        w[2 * i] = u < nu ? wts[i] : 0.0f;
        w[2 * i + 1] = static_cast<float>(u < nu ? u : 0);
    }
}

// x[r] += shared[r] + cores' y[r] + sum over row r's GPU experts of weight * yexp[u][r] (yexp [u][rows][2688]), added in
// the order the row chose them, as moe_combine_kernel does: another order rounds differently and a reply could part from
// plain decode's.
__global__ void moe_combine_rows_kernel(float* __restrict__ x, const float* __restrict__ shared,
                                        const float* __restrict__ yexp, const float* __restrict__ w,
                                        const MoeDone* done, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= kHidden) return;
    float v = shared[static_cast<size_t>(r) * kHidden + i] + (kHasCorePool || done ? __ldcv(&done->y[r][i]) : 0.0f);
    const float* c = w + 2 * kTopK * r;
    for (int k = 0; k < kTopK; ++k)
        if (c[2 * k] != 0.0f) v += c[2 * k] * yexp[(static_cast<size_t>(c[2 * k + 1]) * rows + r) * kHidden + i];
    x[static_cast<size_t>(r) * kHidden + i] += v;
}

constexpr int kArgBlocks = 128;
__device__ float g_arg_v[kArgBlocks];
__device__ int g_arg_i[kArgBlocks];

__global__ void __launch_bounds__(1024) argmax_part_kernel(const float* __restrict__ logits) {
    const int per = kVocab / kArgBlocks;
    float bv = -FLT_MAX;
    int bi = 0;
    for (int i = blockIdx.x * per + threadIdx.x; i < (blockIdx.x + 1) * per; i += blockDim.x) {
        const float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        bv = sv[0]; bi = si[0];
        for (int w = 1; w < 32; ++w)
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        g_arg_v[blockIdx.x] = bv;
        g_arg_i[blockIdx.x] = bi;
    }
}

__global__ void argmax_final_kernel(int* ids, int* pos, const int* prompt_end, int* host_out) {
    float bv = g_arg_v[0];
    int bi = g_arg_i[0];
    for (int b = 1; b < kArgBlocks; ++b)
        if (g_arg_v[b] > bv || (g_arg_v[b] == bv && g_arg_i[b] < bi)) { bv = g_arg_v[b]; bi = g_arg_i[b]; }
    const int p = *pos;
    if (p + 1 >= *prompt_end) ids[p + 1] = bi;   // inside the prompt the next id is the prompt's own
    *host_out = bi;
    __threadfence_system();
    *pos = p + 1;
}

__global__ void set_pos_kernel(int* pos, int v) { *pos = v; }

}  // namespace

void gemv_r8(const R8& w, const float* x, int ldx, float* y, int ldy, int rows, Epi epi, cudaStream_t s) {
    const int groups = w.n / 8;
    const dim3 grid((groups + 7) / 8);
    switch (rows) {
    case 1: gemv_r8_kernel<1><<<grid, 256, 0, s>>>(w.nib, w.scl, w.gscale, w.n, w.k, x, ldx, y, ldy, epi); break;
    case 2: gemv_r8_kernel<2><<<grid, 256, 0, s>>>(w.nib, w.scl, w.gscale, w.n, w.k, x, ldx, y, ldy, epi); break;
    case 3: gemv_r8_kernel<3><<<grid, 256, 0, s>>>(w.nib, w.scl, w.gscale, w.n, w.k, x, ldx, y, ldy, epi); break;
    case 4: gemv_r8_kernel<4><<<grid, 256, 0, s>>>(w.nib, w.scl, w.gscale, w.n, w.k, x, ldx, y, ldy, epi); break;
    case 5: gemv_r8_kernel<5><<<grid, 256, 0, s>>>(w.nib, w.scl, w.gscale, w.n, w.k, x, ldx, y, ldy, epi); break;
    case 6: gemv_r8_kernel<6><<<grid, 256, 0, s>>>(w.nib, w.scl, w.gscale, w.n, w.k, x, ldx, y, ldy, epi); break;
    case 7: gemv_r8_kernel<7><<<grid, 256, 0, s>>>(w.nib, w.scl, w.gscale, w.n, w.k, x, ldx, y, ldy, epi); break;
    default: gemv_r8_kernel<8><<<grid, 256, 0, s>>>(w.nib, w.scl, w.gscale, w.n, w.k, x, ldx, y, ldy, epi); break;
    }
}

void gemv_r8_list(const R8Dev* table, const int* list, const int* count, int n, int k, const float* x, int xs, float* y,
                  int ys, Epi epi, cudaStream_t s) {
    const dim3 grid((n / 8 + 7) / 8, kTopK);
    gemv_r8_list_kernel<1><<<grid, 256, 0, s>>>(table, list, count, n, k, x, xs, 0, y, ys, 0, epi);
}

void gemv_r8_moe(const R8Dev* table, const int* list, const int* count, int n, int k, const float* x, int xs, float* y,
                 int ys, R8Dev sh, int sh_n, int sh_k, const float* sh_x, float* sh_y, Epi epi, cudaStream_t s) {
    const dim3 grid((std::max(n, sh_n) / 8 + 7) / 8, kTopK + 1);
    gemv_r8_moe_kernel<<<grid, 256, 0, s>>>(table, list, count, n, k, x, xs, y, ys, sh, sh_n, sh_k, sh_x, sh_y, epi);
}

void gemv_r8_list_rows(const R8Dev* table, const int* list, const int* count, int max_count, int n, int k,
                       const float* x, int xs, int ldx, float* y, int ys, int ldy, int rows, Epi epi, cudaStream_t s) {
    const dim3 grid((n / 8 + 7) / 8, max_count);
    switch (rows) {
    case 1: gemv_r8_list_kernel<1><<<grid, 256, 0, s>>>(table, list, count, n, k, x, xs, ldx, y, ys, ldy, epi); break;
    case 2: gemv_r8_list_kernel<2><<<grid, 256, 0, s>>>(table, list, count, n, k, x, xs, ldx, y, ys, ldy, epi); break;
    case 3: gemv_r8_list_kernel<3><<<grid, 256, 0, s>>>(table, list, count, n, k, x, xs, ldx, y, ys, ldy, epi); break;
    case 4: gemv_r8_list_kernel<4><<<grid, 256, 0, s>>>(table, list, count, n, k, x, xs, ldx, y, ys, ldy, epi); break;
    case 5: gemv_r8_list_kernel<5><<<grid, 256, 0, s>>>(table, list, count, n, k, x, xs, ldx, y, ys, ldy, epi); break;
    case 6: gemv_r8_list_kernel<6><<<grid, 256, 0, s>>>(table, list, count, n, k, x, xs, ldx, y, ys, ldy, epi); break;
    case 7: gemv_r8_list_kernel<7><<<grid, 256, 0, s>>>(table, list, count, n, k, x, xs, ldx, y, ys, ldy, epi); break;
    default: gemv_r8_list_kernel<8><<<grid, 256, 0, s>>>(table, list, count, n, k, x, xs, ldx, y, ys, ldy, epi); break;
    }
}

void router(const uint16_t* w, const float* x, float* y, cudaStream_t s) {
    router_kernel<<<kExperts / 8, 256, 0, s>>>(w, x, y);
}

void router_n(const uint16_t* w, const float* x, int rows, float* y, cudaStream_t s) {
    router_n_kernel<<<kExperts / 8, 256, 0, s>>>(w, x, rows, y);
}

void rmsnorm(const float* x, const float* w, float* y, int rows, cudaStream_t s) {
    rmsnorm_kernel<<<rows, 896, 0, s>>>(x, w, y);
}

void rmsnorm2(const float* x, const float* w1, float* y1, const float* w2, float* y2, cudaStream_t s) {
    rmsnorm2_kernel<<<1, 896, 0, s>>>(x, w1, y1, w2, y2);
}

void embed(const uint16_t* table, const int* ids, const int* pos, float* x, int rows, cudaStream_t s) {
    embed_kernel<<<rows, 896, 0, s>>>(table, ids, pos, x);
}

void mamba_step(const MambaW& w, const float* zxbcdt, float* conv_state, float* ssm_state, float* xbc, float* y,
                float* y_norm, cudaStream_t s) {
    mamba_conv_kernel<<<kMConv / 256, 256, 0, s>>>(w.conv_w, w.conv_b, zxbcdt, conv_state, xbc);
    mamba_ssm_kernel<<<kMHeads, 256, 0, s>>>(w.a, w.d, w.dt_bias, zxbcdt, xbc, ssm_state, y);
    gated_norm_kernel<<<kMGroups, kMNormGroup, 0, s>>>(y, zxbcdt, w.norm_w, y_norm);
}

int attn_max_splits(int max_ctx) { return (max_ctx + kMmaSplit - 1) / kMmaSplit; }

void attn_step(const float* qkv, const KvLayer& kv, const int* pos, int max_ctx, float* part, float* out,
               cudaStream_t s, int rows, bool pdl) {
    const int ms = attn_max_splits(max_ctx);
    // All rows in one launch, the row beside the KV head in x: the rows' blocks of one key range run together and
    // read its K and V from DRAM about once (the others hit L2), where a launch per row read the cache rows times.
    const dim3 grid(kKVHeads * rows, ms);
    if (pdl && kv.k8) {
        launch_pdl(kv8_append_kernel, dim3(rows), 256, 0, s, qkv, kv.k8, kv.v8, kv.ks, kv.vs, pos);
        launch_pdl(attn_mma_kernel<true>, grid, kMmaWarps * 32, 0, s, qkv, nullptr, nullptr, kv.k8, kv.v8,
                   reinterpret_cast<const uint32_t*>(kv.ks), reinterpret_cast<const uint32_t*>(kv.vs), pos, ms, part);
        launch_pdl(attn_mma_combine_kernel, dim3(kQHeads, rows), kHeadDim, ms * sizeof(float), s, part, pos, ms, out);
        return;
    }
    if (kv.k8) {
        kv8_append_kernel<<<rows, 256, 0, s>>>(qkv, kv.k8, kv.v8, kv.ks, kv.vs, pos);
        attn_mma_kernel<true><<<grid, kMmaWarps * 32, 0, s>>>(qkv, nullptr, nullptr, kv.k8, kv.v8,
                                                             reinterpret_cast<const uint32_t*>(kv.ks),
                                                             reinterpret_cast<const uint32_t*>(kv.vs), pos, ms, part);
    } else {
        kv_append_kernel<<<rows, kKVDim, 0, s>>>(qkv, kv.k, kv.v, pos);
        attn_mma_kernel<false><<<grid, kMmaWarps * 32, 0, s>>>(qkv, kv.k, kv.v, nullptr, nullptr, nullptr, nullptr, pos,
                                                              ms, part);
    }
    attn_mma_combine_kernel<<<dim3(kQHeads, rows), kHeadDim, ms * sizeof(float), s>>>(part, pos, ms, out);
}

__global__ void set_expert_place_kernel(int16_t* gpu_slot, R8Dev* hot_up, R8Dev* hot_down, int li, int slot, R8Dev up,
                                        R8Dev down) {
    gpu_slot[li] = static_cast<int16_t>(slot);
    if (slot >= 0) {
        hot_up[slot] = up;
        hot_down[slot] = down;
    }
}
void set_expert_place(int16_t* gpu_slot, R8Dev* hot_up, R8Dev* hot_down, int li, int slot, R8Dev up, R8Dev down,
                      cudaStream_t s) {
    set_expert_place_kernel<<<1, 1, 0, s>>>(gpu_slot, hot_up, hot_down, li, slot, up, down);
}

__global__ void copy_route_kernel(const int* ids, int layer, uint8_t* out) {
    const int r = blockIdx.x, k = threadIdx.x;
    out[(r * kMoeLayers + layer) * kTopK + k] = static_cast<uint8_t>(ids[r * kTopK + k]);
}
void copy_route(const int* ids, int rows, int layer, uint8_t* out, cudaStream_t s) {
    if (rows > 0) copy_route_kernel<<<rows, kTopK, 0, s>>>(ids, layer, out);
}

void moe_hint(const float* logits, const float* bias, const int16_t* gpu_slot, int layer, MoeHint* hint,
              uint32_t* counter, cudaStream_t s) {
    moe_hint_kernel<<<1, kExperts, 0, s>>>(logits, bias, gpu_slot, layer, hint, counter);
}

void moe_select(const float* logits, const float* bias, const int16_t* gpu_slot, const float* xn, int layer,
                const MoeSel& sel, MoeJob* job, cudaStream_t s) {
    moe_select_kernel<<<1, kExperts, 0, s>>>(logits, bias, gpu_slot, xn, layer, sel, job);
}

void moe_wait(const MoeDone* done, const uint32_t* counter, cudaStream_t s) { moe_wait_kernel<<<1, 1, 0, s>>>(done, counter); }

void moe_combine(float* x, const float* shared, const float* yexp, const float* gpu_w, const int* gpu_n,
                 const MoeDone* done, cudaStream_t s) {
    moe_combine_kernel<<<(kHidden + 255) / 256, 256, 0, s>>>(x, shared, yexp, gpu_w, gpu_n, done);
}

void argmax_next(const float* logits, int* ids, int* pos, const int* prompt_end, int* host_out, cudaStream_t s) {
    argmax_part_kernel<<<kArgBlocks, 1024, 0, s>>>(logits);
    argmax_final_kernel<<<1, 1, 0, s>>>(ids, pos, prompt_end, host_out);
}

void set_pos(int* pos, int v, cudaStream_t s) { set_pos_kernel<<<1, 1, 0, s>>>(pos, v); }

void moe_hot_rows(const int* ids, const float* wts, int rows, const int16_t* gpu_slot, int* list, int* count, float* w,
                  cudaStream_t s) {
    moe_hot_rows_kernel<<<1, 64, 0, s>>>(ids, wts, rows, gpu_slot, list, count, w);
}

void moe_combine_rows(float* x, const float* shared, const float* yexp, const float* w, const MoeDone* done, int rows,
                      cudaStream_t s) {
    moe_combine_rows_kernel<<<dim3((kHidden + 255) / 256, rows), 256, 0, s>>>(x, shared, yexp, w, done, rows);
}

}  // namespace fp4::nh
