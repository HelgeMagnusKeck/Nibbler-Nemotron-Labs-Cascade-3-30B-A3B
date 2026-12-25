// verify.cu - the kernels of verify.h. The 4-bit product is kernels.cu's: a lane sums the same inputs in the same
// order, so a row's result does not depend on how many rows run beside it.
#include "src/nh/verify.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>

#include "src/nh/kv8.cuh"
#include "src/nh/pdl.cuh"

namespace fp4::nh {

namespace {

__constant__ float c_e2m1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                 -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

__device__ __forceinline__ float e4m3f(uint32_t b) {
    const uint32_t e = (b >> 3) & 15, m = b & 7;
    return e ? __uint_as_float(((e + 120) << 23) | (m << 20)) : static_cast<float>(m) * 0.001953125f;   // m/8 * 2^-6
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// The warp sums of 8 values, v[i] returned on the lanes with lane >> 2 == i. The same pairs are added as in warp_sum, so
// the same bits, with 9 shuffles instead of 40: a lane passes on the half its partner keeps.
__device__ __forceinline__ float warp_sum8(const float (&v)[8], int lane) {
    float a[4], b[2];
    const bool h2 = lane & 16, h1 = lane & 8, h0 = lane & 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) a[j] = (h2 ? v[j + 4] : v[j]) + __shfl_xor_sync(0xffffffffu, h2 ? v[j] : v[j + 4], 16);
#pragma unroll
    for (int j = 0; j < 2; ++j) b[j] = (h1 ? a[j + 2] : a[j]) + __shfl_xor_sync(0xffffffffu, h1 ? a[j] : a[j + 2], 8);
    float c = (h0 ? b[1] : b[0]) + __shfl_xor_sync(0xffffffffu, h0 ? b[0] : b[1], 4);
    c += __shfl_xor_sync(0xffffffffu, c, 2);
    c += __shfl_xor_sync(0xffffffffu, c, 1);
    return c;
}
__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float softplus(float v) { return v > 20.0f ? v : log1pf(expf(v)); }

__global__ void stamp_kernel(uint64_t* at) {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
    *at = t;
}

// ------------------------------------------------------------------------------------------------ 4-bit products
// 4 warps a block, 4 blocks an SM: at most 128 registers a thread. That is why r8_group decodes one chunk of weights at
// a time: two (3 blocks) took 1.92 ms for 24 Mamba input matrices and 8 rows, this 1.73 (lab/vgemv).
constexpr int kGemvThreads = 128, kGemvPerSm = 4;

__device__ __forceinline__ void load_luts(float* lut, float* slut) {
    if (threadIdx.x < 16) lut[threadIdx.x] = c_e2m1[threadIdx.x];
    slut[threadIdx.x] = e4m3f(threadIdx.x);
    __syncthreads();
}

// Weight rows 8 group .. 8 group + 7 times T token rows, row t at xrow(t) (kernels.cu r8_core and r8_store).
template <int T, class X, class Out>
__device__ __forceinline__ void r8_group(const uint8_t* __restrict__ nib, const uint8_t* __restrict__ scl, float gscale,
                                         int k, X&& xrow, const float* lut, const float* slut, int group,
                                         int lane, Out&& out) {
    const int kb = k / 16, nchunk = k / 4;
    const uint4* pn = reinterpret_cast<const uint4*>(nib + static_cast<size_t>(group) * kb * kR8Block);
    const uint2* ps = reinterpret_cast<const uint2*>(scl + static_cast<size_t>(group) * kb * kR8Scales);
    float acc[T][8];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[t][r] = 0.0f;
    for (int c = lane; c < nchunk; c += 32) {
        const uint4 w = __ldg(pn + c);
        const uint2 sb = __ldg(ps + (c >> 2));
        float4 x[T];
#pragma unroll
        for (int t = 0; t < T; ++t) x[t] = __ldg(reinterpret_cast<const float4*>(xrow(t)) + c);
        const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {   // weight rows q (low nibbles) and q + 4
            const uint32_t v = words[q];
            const float sl = slut[(sb.x >> (8 * q)) & 127], sh = slut[(sb.y >> (8 * q)) & 127];
            float lo[4], hi[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) lo[i] = lut[(v >> (8 * i)) & 15], hi[i] = lut[(v >> (8 * i + 4)) & 15];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float pl = fmaf(lo[3], x[t].w, fmaf(lo[2], x[t].z, fmaf(lo[1], x[t].y, lo[0] * x[t].x)));
                const float ph = fmaf(hi[3], x[t].w, fmaf(hi[2], x[t].z, fmaf(hi[1], x[t].y, hi[0] * x[t].x)));
                acc[t][q] = fmaf(pl, sl, acc[t][q]);
                acc[t][q + 4] = fmaf(ph, sh, acc[t][q + 4]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_sum8(acc[t], lane) * gscale;
        if ((lane & 3) == 0) out(t, 8 * group + (lane >> 2), v);
    }
}

// A warp takes one group of 8 weight rows. K fixed: the token rows are then one pointer and offsets in the instructions
// (a pointer a row made 8 rows spill: 2.9 ms against 2.1 over the Mamba input matrices).
template <int T, int K>
__global__ void __launch_bounds__(kGemvThreads, kGemvPerSm)
gemv_rows_kernel(const uint8_t* __restrict__ nib, const uint8_t* __restrict__ scl, float gscale, int n,
                 const float* __restrict__ x, float* __restrict__ y, int ldy, Epi epi, const VerifyCtl* ctl,
                 int half_rows) {
    __shared__ float lut[16], slut[128];
    load_luts(lut, slut);
    const int group = blockIdx.x * (kGemvThreads / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (group >= n / 8) return;
    if (ctl) y += static_cast<size_t>(ctl->cur) * half_rows * ldy;
    r8_group<T>(nib, scl, gscale, K, [&](int t) { return x + t * K; }, lut, slut, group, lane, [&](int t, int row, float v) {
        float* dst = y + static_cast<size_t>(t) * ldy + row;
        if (epi == Epi::add) v += *dst;
        else if (epi == Epi::relu2) { v = fmaxf(v, 0.0f); v *= v; }
        *dst = v;
    });
}

// ------------------------------------------------------------------------------------------------ on the tensor cores
// X as two FP16 halves, x 2^e = hi + lo 2^-11 (22 bits, e per token row): rows g and g + 8 of an m16n8k16 operand are
// the hi and the lo half of token row g. A lane's 16 bytes of weights are inputs 4 t .. 4 t + 3 (its k slots, gemm.cu's
// order) of the 8 rows of group g (its n8 column): they feed 8 products, one per row of the group, as loaded.
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
__device__ __forceinline__ void mma(float (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a.z), "r"(a.y), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma4(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t half2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// A block a row, a thread 4 inputs: {hi 0 1, hi 2 3, lo 0 1, lo 2 3}.
__global__ void __launch_bounds__(1024) split_rows_kernel(const float* __restrict__ x, int ldx, int k,
                                                          uint4* __restrict__ out, float* __restrict__ inv) {
    __shared__ float red[32];
    const int r = blockIdx.x, i = threadIdx.x, lane = i & 31;
    const bool ok = i < k / 4;
    const float4 v = ok ? reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * ldx)[i] : make_float4(0, 0, 0, 0);
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[i >> 5] = m;
    __syncthreads();
    if (i < 32) {
        m = red[lane];
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (i == 0) red[0] = m;
    }
    __syncthreads();
    const uint32_t e = __float_as_uint(red[0]) >> 23;   // the largest |x| goes to [2^14, 2^15)
    const bool any = e > 14 && e < 255;
    const float up = any ? __uint_as_float((268 - e) << 23) : 0.0f;
    if (i == 0) inv[r] = any ? __uint_as_float((e - 14) << 23) : 0.0f;
    if (!ok) return;
    const float a[4] = {v.x * up, v.y * up, v.z * up, v.w * up};
    float hi[4], lo[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) hi[j] = __half2float(__float2half_rn(a[j])), lo[j] = (a[j] - hi[j]) * 2048.0f;
    out[static_cast<size_t>(r) * (k / 4) + i] =
        make_uint4(half2(hi[0], hi[1]), half2(hi[2], hi[3]), half2(lo[0], lo[1]), half2(lo[2], lo[3]));
}

// A block of W warps for 64 weight rows (group64) and up to 8 S token rows: warp w takes the input blocks w, w + W, ...,
// so that the block reads each weight group in one run (one warp per 64 rows, each reading alone: 200 GB/s against 240),
// and the warps' sums meet in shared memory. xp: lane (g, t)'s inputs of token rows g, 8 + g, ...; out(token row, q, v)
// gets weight rows 64 group64 + 16 t + 4 q + 0 .. 3.
template <int S, int W, class Out>
__device__ __forceinline__ void split_block(const uint8_t* __restrict__ nib, const uint8_t* __restrict__ scl, float gscale,
                                            int k, int group64, const uint4* const (&xp)[S], int nt,
                                            float4 (*part)[W][32], Out&& out) {
    const int kb = k / 16, lane = threadIdx.x & 31, wp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int group = group64 * 8 + g;
    const uint4* pn = reinterpret_cast<const uint4*>(nib + static_cast<size_t>(group) * kb * kR8Block) + t;
    const uint2* ps = reinterpret_cast<const uint2*>(scl + static_cast<size_t>(group) * kb * kR8Scales);
    float acc[S][8][4] = {};
#pragma unroll 2
    for (int b = wp; b < kb; b += W) {
        const uint4 w = __ldg(pn + 4 * b);
        const uint2 sb = __ldg(ps + b);
        uint4 a[S];
#pragma unroll
        for (int i = 0; i < S; ++i) a[i] = __ldg(xp[i] + 4 * b);
        const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {   // gemm.cu dequant: value * 2^-8, exact in FP16
            const uint32_t v = words[q], sel = q * 0x0101u + 0x4040u;
            const uint32_t slo = hmul2(prmt(sb.x, 0, sel) << 7, 0x74007400u), shi = hmul2(prmt(sb.y, 0, sel) << 7, 0x74007400u);
            const uint32_t v0 = prmt(v, 0, 0x4140), v1 = prmt(v, 0, 0x4342);
            const uint32_t l0 = hmul2(((v0 << 12) & 0x80008000u) | ((v0 << 9) & 0x0E000E00u), slo);
            const uint32_t l1 = hmul2(((v1 << 12) & 0x80008000u) | ((v1 << 9) & 0x0E000E00u), slo);
            const uint32_t h0 = hmul2(((v0 << 8) & 0x80008000u) | ((v0 << 5) & 0x0E000E00u), shi);
            const uint32_t h1 = hmul2(((v1 << 8) & 0x80008000u) | ((v1 << 5) & 0x0E000E00u), shi);
#pragma unroll
            for (int i = 0; i < S; ++i) {
                mma(acc[i][q], a[i], l0, l1);
                mma(acc[i][q + 4], a[i], h0, h1);
            }
        }
    }
    // lane (g, t) has token row g, the rows of weight groups 2 t and 2 t + 1 of the eight
    auto join = [](const float (&c)[4], int h) { return c[h] + c[h + 2] * 0x1p-11f; };
#pragma unroll
    for (int i = 0; i < S; ++i)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = 4 * (q & 1), h = q >> 1;
            part[4 * i + q][wp][lane] = make_float4(join(acc[i][r], h), join(acc[i][r + 1], h), join(acc[i][r + 2], h), join(acc[i][r + 3], h));
        }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4 * S; ++j)
        if (j % W == wp && 8 * (j / 4) + g < nt) {
            float4 v = part[j][0][lane];
#pragma unroll
            for (int o = 1; o < W; ++o) {
                const float4 u = part[j][o][lane];
                v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
            }
            const float f = gscale * 256.0f;
            out(8 * (j / 4) + g, j % 4, make_float4(v.x * f, v.y * f, v.z * f, v.w * f));
        }
}

// The tensor core's FP32 sums are cut off, not rounded (the error grows with the number of steps, not with its root):
// 8 warps, so few steps each. S 4 takes 210 registers, one block an SM.
constexpr int kSplitWarps = 8;
template <int S>
__global__ void __launch_bounds__(32 * kSplitWarps, S == 4 ? 1 : 2)
split_gemm_kernel(const uint8_t* __restrict__ nib, const uint8_t* __restrict__ scl, float gscale, int k,
                  const uint4* __restrict__ x, const float* __restrict__ inv, int rows, float* __restrict__ y, int ldy, Epi epi,
                  const VerifyCtl* ctl, int half_rows) {
    constexpr int W = kSplitWarps;
    __shared__ float4 part[4 * S][W][32];
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, t0 = blockIdx.y * 8 * S, nt = rows - t0;
    if (ctl) y += static_cast<size_t>(ctl->cur) * half_rows * ldy;
    const uint4* xp[S];
#pragma unroll
    for (int i = 0; i < S; ++i) xp[i] = x + static_cast<size_t>(t0 + min(8 * i + g, nt - 1)) * (k / 4) + t;
    const int g64 = blockIdx.x;
    split_block<S, W>(nib, scl, gscale, k, g64, xp, nt, part, [&](int tr, int q, float4 v) {
        const float f = inv[t0 + tr];
        v.x *= f, v.y *= f, v.z *= f, v.w *= f;
        float4* p = reinterpret_cast<float4*>(y + static_cast<size_t>(t0 + tr) * ldy + 64 * g64 + 16 * t) + q;
        if (epi == Epi::add) {
            const float4 o = *p;
            v.x += o.x, v.y += o.y, v.z += o.z, v.w += o.w;
        } else if (epi == Epi::relu2) {
            v.x = fmaxf(v.x, 0.0f), v.y = fmaxf(v.y, 0.0f), v.z = fmaxf(v.z, 0.0f), v.w = fmaxf(v.w, 0.0f);
            v.x *= v.x, v.y *= v.y, v.z *= v.z, v.w *= v.w;
        }
        *p = v;
    });
}

// ------------------------------------------------------------------------------------------------ experts
// The experts' products. How much there is to do is known only on the GPU: a fixed number of blocks, as many as run at
// once, whose warps go through the (item, weight group) units in turn.
template <bool kUp, int T>
__device__ __forceinline__ void item_group(const R8Dev& m, const RowItem& it, const float* __restrict__ x,
                                           float* __restrict__ y, const float* lut, const float* slut, int group, int lane) {
    constexpr int k = kUp ? kHidden : kInter, n = kUp ? kInter : kHidden;
    int from[T];
#pragma unroll
    for (int t = 0; t < T; ++t) from[t] = (kUp ? it.at[t] / kTopK : it.at[t]) * k;
    r8_group<T>(m.nib, m.scl, m.gscale, k, [&](int t) { return x + from[t]; }, lut, slut, group, lane, [&](int t, int row, float v) {
        if (kUp) { v = fmaxf(v, 0.0f); v *= v; }
        y[static_cast<size_t>(it.at[t]) * n + row] = v;
    });
}

template <bool kUp>
__global__ void __launch_bounds__(kGemvThreads, kGemvPerSm)
moe_items_gemv_kernel(const R8Dev* __restrict__ table, const RowItem* __restrict__ items, const int* __restrict__ n_items,
                      const float* __restrict__ x, float* __restrict__ y) {
    __shared__ float lut[16], slut[128];
    load_luts(lut, slut);
    constexpr int kGroups = (kUp ? kInter : kHidden) / 8;
    const int lane = threadIdx.x & 31, total = *n_items * kGroups;
    for (int u = blockIdx.x * (kGemvThreads / 32) + (threadIdx.x >> 5); u < total; u += gridDim.x * (kGemvThreads / 32)) {
        const RowItem it = items[u / kGroups];
        const R8Dev m = table[it.slot];
        const int group = u % kGroups;
        switch (it.n) {
        case 1: item_group<kUp, 1>(m, it, x, y, lut, slut, group, lane); break;
        case 2: item_group<kUp, 2>(m, it, x, y, lut, slut, group, lane); break;
        case 3: item_group<kUp, 3>(m, it, x, y, lut, slut, group, lane); break;
        case 4: item_group<kUp, 4>(m, it, x, y, lut, slut, group, lane); break;
        case 5: item_group<kUp, 5>(m, it, x, y, lut, slut, group, lane); break;
        case 6: item_group<kUp, 6>(m, it, x, y, lut, slut, group, lane); break;
        case 7: item_group<kUp, 7>(m, it, x, y, lut, slut, group, lane); break;
        default: item_group<kUp, 8>(m, it, x, y, lut, slut, group, lane); break;
        }
    }
}

// The same on the tensor cores, a block per 64 weight rows of an item.
template <bool kUp, int S>
__device__ __forceinline__ void split_item(const R8Dev& m, const RowItem& it, const uint4* __restrict__ x,
                                           const float* __restrict__ inv, float* __restrict__ y, int g64, float4* part) {
    constexpr int k = kUp ? kHidden : kInter, n = kUp ? kInter : kHidden, W = kSplitWarps;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const uint4* xp[S];
#pragma unroll
    for (int i = 0; i < S; ++i) {
        const int c = it.at[min(8 * i + g, it.n - 1)];
        xp[i] = x + static_cast<size_t>(kUp ? c / kTopK : c) * (k / 4) + t;
    }
    split_block<S, W>(m.nib, m.scl, m.gscale, k, g64, xp, it.n, reinterpret_cast<float4(*)[W][32]>(part),
                      [&](int tr, int q, float4 v) {
        const int c = it.at[tr];
        const float f = inv[kUp ? c / kTopK : c];
        v.x *= f, v.y *= f, v.z *= f, v.w *= f;
        if (kUp) {
            v.x = fmaxf(v.x, 0.0f), v.y = fmaxf(v.y, 0.0f), v.z = fmaxf(v.z, 0.0f), v.w = fmaxf(v.w, 0.0f);
            v.x *= v.x, v.y *= v.y, v.z *= v.z, v.w *= v.w;
        }
        reinterpret_cast<float4*>(y + static_cast<size_t>(c) * n + 64 * g64 + 16 * t)[q] = v;
    });
}
constexpr int kSplitItemsPerSm = 1;
template <bool kUp>
__global__ void __launch_bounds__(32 * kSplitWarps, kSplitItemsPerSm)
split_items_kernel(const R8Dev* __restrict__ table, const RowItem* __restrict__ items, const int* __restrict__ n_items,
                   const uint4* __restrict__ x, const float* __restrict__ inv, float* __restrict__ y) {
    __shared__ float4 part[4 * 4 * kSplitWarps * 32];
    constexpr int kUnits = (kUp ? kInter : kHidden) / 64;
    const int total = *n_items * kUnits;
    for (int u = blockIdx.x; u < total; u += gridDim.x) {
        const RowItem& it = items[u / kUnits];
        const R8Dev m = table[it.slot];
        if (it.n <= 8) split_item<kUp, 1>(m, it, x, inv, y, u % kUnits, part);
        else if (it.n <= 16) split_item<kUp, 2>(m, it, x, inv, y, u % kUnits, part);
        else split_item<kUp, 4>(m, it, x, inv, y, u % kUnits, part);
        __syncthreads();   // part is free for the next unit
    }
}

// ------------------------------------------------------------------------------------------------ routing
constexpr int kRouterIt = kHidden / 4 / 32;
__device__ __forceinline__ float4 bf16x4(uint2 v) {
    return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16),
                       __uint_as_float(v.y & 0xffff0000u));
}
// kernels.cu router_kernel's sums, a warp per expert and token row: a warp with 8 rows waited for one load after the
// other (17 us a layer against 6).
__global__ void __launch_bounds__(256) router_many_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                                                          float* __restrict__ y) {
    const int e = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = blockIdx.y;
    const uint2* wr = reinterpret_cast<const uint2*>(w + static_cast<size_t>(e) * kHidden);
    const float4* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * kHidden);
    uint2 wv[kRouterIt];
    float4 xv[kRouterIt];
#pragma unroll
    for (int j = 0; j < kRouterIt; ++j) wv[j] = __ldg(wr + lane + 32 * j), xv[j] = __ldg(xr + lane + 32 * j);
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < kRouterIt; ++j) {
        const float4 a = bf16x4(wv[j]), b = xv[j];
        acc = fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, acc))));
    }
    acc = warp_sum(acc);
    if (lane == 0) y[static_cast<size_t>(t) * kExperts + e] = acc;
}

// Which place among an expert's rows a choice gets is a race; it moves no result (each choice has its own output).
constexpr int kItemThreads = std::clamp(kVerifyRows * kTopK, kExperts, 1024);
__global__ void __launch_bounds__(kItemThreads) moe_items_kernel(const int* __restrict__ ids, int nc, int most,
                                                                 const int16_t* __restrict__ gpu_slot,
                                                                 RowItem* __restrict__ items, int* __restrict__ n_items) {
    __shared__ int cnt[kExperts], base[kExperts];
    const int tid = threadIdx.x;
    if (tid < kExperts) cnt[tid] = 0;
    __syncthreads();
    int place[(kVerifyRows * kTopK + kItemThreads - 1) / kItemThreads];
    for (int c = tid, i = 0; c < nc; c += kItemThreads, ++i) place[i] = atomicAdd(&cnt[ids[c]], 1);
    __syncthreads();
    if (tid == 0) {
        int n = 0;
        for (int e = 0; e < kExperts; ++e) {
            base[e] = n;
            n += (cnt[e] + most - 1) / most;
        }
        *n_items = n;
    }
    __syncthreads();
    for (int c = tid, i = 0; c < nc; c += kItemThreads, ++i) {
        const int e = ids[c], j = place[i] / most;
        RowItem& it = items[base[e] + j];
        it.at[place[i] % most] = c;
        if (place[i] % most == 0) {
            it.slot = gpu_slot[e];
            it.n = min(most, cnt[e] - most * j);
        }
    }
}

__global__ void moe_combine_items_kernel(float* __restrict__ x, const float* __restrict__ shared,
                                         const float* __restrict__ yexp, const float* __restrict__ wts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= kHidden) return;
    float v = shared[static_cast<size_t>(r) * kHidden + i];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) v += wts[r * kTopK + k] * yexp[(static_cast<size_t>(r) * kTopK + k) * kHidden + i];
    x[static_cast<size_t>(r) * kHidden + i] += v;
}

// ------------------------------------------------------------------------------------------------ Mamba-2
// A thread per 4 channels and 16 rows. The first rows' block finds the 3 inputs before them, among the kept rows or in
// the state, and leaves them as the state.
constexpr int kConvRun = 16, kConvThreads = 128;
__global__ void __launch_bounds__(kConvThreads) verify_conv_kernel(const float* __restrict__ conv_w,
                                                                   const float* __restrict__ conv_b,
                                                                   const float* __restrict__ zx, float* __restrict__ state,
                                                                   float* __restrict__ xbc, int n, const VerifyCtl* ctl) {
    const int ch = 4 * (blockIdx.x * kConvThreads + threadIdx.x), t0 = blockIdx.y * kConvRun, t1 = min(t0 + kConvRun, n);
    const int cur = ctl->cur, pend = ctl->pend;
    auto in = [&](int half, int t) {
        return *reinterpret_cast<const float4*>(zx + (static_cast<size_t>(half) * kVerifyRows + t) * kMInProj + kMInner + ch);
    };
    float win[3][4];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int t = t0 - 3 + j;
        float4 v;
        if (t >= 0) {
            v = in(cur, t);
        } else if (pend + t >= 0) {
            v = in(cur ^ 1, pend + t);
        } else {
            const float* st = state + static_cast<size_t>(ch) * 3 + (pend + t + 3);
            v = make_float4(st[0], st[3], st[6], st[9]);
        }
        win[j][0] = v.x, win[j][1] = v.y, win[j][2] = v.z, win[j][3] = v.w;
    }
    if (t0 == 0 && pend > 0) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float* st = state + static_cast<size_t>(ch + c) * 3;
            st[0] = win[0][c], st[1] = win[1][c], st[2] = win[2][c];
        }
    }
    if (t0 >= t1) return;
    float w[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 v = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch + c) * 4);
        w[c][0] = v.x, w[c][1] = v.y, w[c][2] = v.z, w[c][3] = v.w;
    }
    const float4 bv = *reinterpret_cast<const float4*>(conv_b + ch);
    const float b[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll 4
    for (int t = t0; t < t1; ++t) {
        const float4 v = in(cur, t);
        const float now[4] = {v.x, v.y, v.z, v.w};
        float o[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float s0 = win[0][c], s1 = win[1][c], s2 = win[2][c];
            const float y = b[c] + w[c][0] * s0 + w[c][1] * s1 + w[c][2] * s2 + w[c][3] * now[c];
            o[c] = silu(y);
            win[0][c] = s1, win[1][c] = s2, win[2][c] = now[c];
        }
        *reinterpret_cast<float4*>(xbc + (static_cast<size_t>(cur) * kVerifyRows + t) * kMConv + ch) =
            make_float4(o[0], o[1], o[2], o[3]);
    }
}

// kernels.cu mamba_ssm_kernel's arithmetic, row after row with the state in registers: warp w the dims 8 w .. 8 w + 7,
// a lane the states 4 lane .. 4 lane + 3.
__global__ void __launch_bounds__(256) verify_scan_kernel(const float* __restrict__ a, const float* __restrict__ d,
                                                          const float* __restrict__ dt_bias, const float* __restrict__ zx,
                                                          const float* __restrict__ xbc, int n, float* __restrict__ ssm,
                                                          float* __restrict__ y, const VerifyCtl* ctl) {
    const int h = blockIdx.x, g = h / (kMHeads / kMGroups), p0 = h * kMHeadDim + (threadIdx.x >> 5) * 8;
    const int lane = threadIdx.x & 31, cur = ctl->cur, pend = ctl->pend;
    float4* st = reinterpret_cast<float4*>(ssm + static_cast<size_t>(p0) * kMState);
    float4 s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = st[i * (kMState / 4) + lane];
    const float ah = a[h], db = dt_bias[h];
    struct In {
        float4 b, x0, x1, c;
        float dt;
    };
    const float4* xl = reinterpret_cast<const float4*>(xbc);
    auto load = [&](int half, int t) {
        const size_t row = static_cast<size_t>(half) * kVerifyRows + t;
        const float4* xr = xl + row * (kMConv / 4);
        In v;
        v.dt = zx[row * kMInProj + kMInner + kMConv + h];
        v.b = xr[(kMInner + g * kMState) / 4 + lane];
        v.c = xr[(kMInner + kMGroups * kMState + g * kMState) / 4 + lane];
        v.x0 = xr[p0 / 4], v.x1 = xr[p0 / 4 + 1];
        return v;
    };
    auto advance = [&](const In& v) {
        const float dt = softplus(v.dt + db), da = expf(dt * ah);
        const float xp[8] = {v.x0.x, v.x0.y, v.x0.z, v.x0.w, v.x1.x, v.x1.y, v.x1.z, v.x1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float dx = dt * xp[i];
            s[i].x = fmaf(s[i].x, da, dx * v.b.x);
            s[i].y = fmaf(s[i].y, da, dx * v.b.y);
            s[i].z = fmaf(s[i].z, da, dx * v.b.z);
            s[i].w = fmaf(s[i].w, da, dx * v.b.w);
        }
    };
    // four rows' inputs at a time: they take longer to arrive than a row's sums
    constexpr int kAhead = 4;
    if (pend > 0) {
        for (int t0 = 0; t0 < pend; t0 += kAhead) {
            In v[kAhead];
#pragma unroll
            for (int j = 0; j < kAhead; ++j) v[j] = load(cur ^ 1, min(t0 + j, pend - 1));
#pragma unroll
            for (int j = 0; j < kAhead; ++j)
                if (t0 + j < pend) advance(v[j]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) st[i * (kMState / 4) + lane] = s[i];
    }
    const float dh = d[h];
    for (int t0 = 0; t0 < n; t0 += kAhead) {
        In v[kAhead];
#pragma unroll
        for (int j = 0; j < kAhead; ++j) v[j] = load(cur, min(t0 + j, n - 1));
#pragma unroll
        for (int j = 0; j < kAhead; ++j) {
            if (t0 + j >= n) break;
            advance(v[j]);
            const float xp[8] = {v[j].x0.x, v[j].x0.y, v[j].x0.z, v[j].x0.w, v[j].x1.x, v[j].x1.y, v[j].x1.z, v[j].x1.w};
            const float4 c4 = v[j].c;
            float yp[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) yp[i] = fmaf(s[i].w, c4.w, fmaf(s[i].z, c4.z, fmaf(s[i].y, c4.y, s[i].x * c4.x)));
            float x = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (lane >> 2 == i) x = xp[i];
            const float sum = warp_sum8(yp, lane);
            if ((lane & 3) == 0) y[static_cast<size_t>(t0 + j) * kMInner + p0 + (lane >> 2)] = sum + dh * x;
        }
    }
}

__global__ void __launch_bounds__(512) verify_gated_norm_kernel(const float* __restrict__ zx, const float* __restrict__ y,
                                                                const float* __restrict__ w, float* __restrict__ out,
                                                                const VerifyCtl* ctl) {
    const int t = blockIdx.y, i = blockIdx.x * kMNormGroup + threadIdx.x;
    const float v = y[static_cast<size_t>(t) * kMInner + i] *
                    silu(zx[(static_cast<size_t>(ctl->cur) * kVerifyRows + t) * kMInProj + i]);
    __shared__ float red[16];
    float ss = warp_sum(v * v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float r = threadIdx.x < 16 ? red[threadIdx.x] : 0.0f;
        r = warp_sum(r);
        if (threadIdx.x == 0) red[0] = rsqrtf(r / kMNormGroup + kEps);
    }
    __syncthreads();
    out[static_cast<size_t>(t) * kMInner + i] = v * red[0] * w[i];
}

// ------------------------------------------------------------------------------------------------ attention, wide steps
// attn_step's arithmetic (Q in two FP16 halves, FP32 scores, softmax and sums) for many rows: a block takes 8 token
// rows, a warp each, of one KV head over a range of keys, so a tile of 64 keys is read and decoded once for 128 query
// vectors (64 rows at 34K context, 6 layers: 8.4 ms, 17.8 with attn_step's kernel). The ranges' number is fixed and their
// length follows the context, so neither the launch nor the scratch grows with it.
constexpr int kAttnRows = 8, kAttnThreads = kAttnRows * 32, kTile = 64, kGqa = kQHeads / kKVHeads;
constexpr int kAttnBlocks = 192;                 // 4 an SM
constexpr int kAttnPart = kHeadDim + 2;          // a query vector's sums over a range, their weights' max and sum
constexpr float kAttnLog2 = 1.4426950408889634f * 0.08838834764831845f;   // log2(e) / sqrt(128)
constexpr int kTileBytes = kTile * kHeadDim * 2;
constexpr int kAttnSmem = 2 * kTileBytes + kAttnRows * 8 * 32 * 16;       // K, V and the queries' second halves
constexpr int attn_ranges(int rows) { return kAttnBlocks / (kKVHeads * ((rows + kAttnRows - 1) / kAttnRows)); }

__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ int range_tiles(int len, int ranges) { return max(2, ((len + kTile - 1) / kTile + ranges - 1) / ranges); }

__global__ void kv_rows_kernel(const float* __restrict__ qkv, uint16_t* __restrict__ kc, uint16_t* __restrict__ vc,
                               const int* __restrict__ pos) {
    const int p = *pos + blockIdx.x, i = threadIdx.x;
    const size_t at = static_cast<size_t>(p) * kKVDim + i;
    qkv += static_cast<size_t>(blockIdx.x) * kQKV;
    kc[at] = __half_as_ushort(__float2half_rn(qkv[kQDim + i]));
    vc[at] = __half_as_ushort(__float2half_rn(qkv[kQDim + kKVDim + i]));
}
__global__ void kv8_rows_kernel(const float* __restrict__ qkv, uint8_t* __restrict__ k8, uint8_t* __restrict__ v8,
                                uint16_t* __restrict__ ks, uint16_t* __restrict__ vs, const int* __restrict__ pos) {
    const int p = *pos + blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31, isv = w >> 2, g = w & 3;
    const float2 x = *reinterpret_cast<const float2*>(qkv + static_cast<size_t>(blockIdx.x) * kQKV + kQDim + isv * kKVDim +
                                                      g * 64 + 2 * lane);
    uint16_t scale;
    const uint32_t codes = kv8_quant_pair(x.x, x.y, scale);
    *reinterpret_cast<uint16_t*>((isv ? v8 : k8) + static_cast<size_t>(p) * kKVDim + g * 64 + 2 * lane) = static_cast<uint16_t>(codes);
    if (lane == 0) (isv ? vs : ks)[static_cast<size_t>(p) * 4 + g] = scale;
}

template <bool kKv8>
__global__ void __launch_bounds__(kAttnThreads, 1)
attn_rows_kernel(const float* __restrict__ qkv, const void* __restrict__ kc, const void* __restrict__ vc,
                 const uint32_t* __restrict__ ks, const uint32_t* __restrict__ vs, const int* __restrict__ pos, int rows,
                 float* __restrict__ part) {
    extern __shared__ __align__(128) uint8_t smem[];
    uint4* const kt = reinterpret_cast<uint4*>(smem);                       // [64 keys][16 pieces of 8 dims]
    uint4* const vt = reinterpret_cast<uint4*>(smem + kTileBytes);
    uint4* const qlo = reinterpret_cast<uint4*>(smem + 2 * kTileBytes);     // [row][k step][lane]
    const int nrb = (rows + kAttnRows - 1) / kAttnRows, ranges = kAttnBlocks / (kKVHeads * nrb);
    const int rb = blockIdx.x % nrb, kvh = blockIdx.x / nrb, range = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, c = lane & 3;
    const int p = *pos, row = rb * kAttnRows + warp, all = p + rows;        // keys the step's last row sees
    const int per = range_tiles(all, ranges), k0 = range * per * kTile, k1 = min(k0 + per * kTile, p + min(rows, (rb + 1) * kAttnRows));
    const int len = row < rows ? p + row + 1 : 0;                           // keys this row sees
    if (k0 >= all) return;
    const float neg_inf = __int_as_float(0xff800000);

    // Q as A fragments (kernels.cu attn_mma_kernel): k step 2 j + s, this lane's dims 32 j + 8 c + 4 s + 0 .. 3
    uint32_t qa[8][4];
    {
        const float* q = qkv + static_cast<size_t>(min(row, rows - 1)) * kQKV + static_cast<size_t>(kvh) * kGqa * kHeadDim;
        auto lo = [](float x) { return x - __half2float(__float2half_rn(x)); };
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int d = 32 * (kk >> 1) + 8 * c + 4 * (kk & 1);
            const float4 x0 = *reinterpret_cast<const float4*>(q + gr * kHeadDim + d);
            const float4 x1 = *reinterpret_cast<const float4*>(q + (gr + 8) * kHeadDim + d);
            qa[kk][0] = half2(x0.x, x0.y), qa[kk][1] = half2(x1.x, x1.y);
            qa[kk][2] = half2(x0.z, x0.w), qa[kk][3] = half2(x1.z, x1.w);
            qlo[(warp * 8 + kk) * 32 + lane] = make_uint4(half2(lo(x0.x), lo(x0.y)), half2(lo(x1.x), lo(x1.y)),
                                                          half2(lo(x0.z), lo(x0.w)), half2(lo(x1.z), lo(x1.w)));
        }
    }
    // A thread's 4 pieces of 8 dims of K and of V in a tile. In shared memory a key's pieces are swapped by halves on odd
    // keys: K is read as 64 bytes each of 8 keys at a time.
    struct Tile { uint4 k[4], v[4]; };
    auto fetch = [&](int kb) {
        Tile t;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int at = tid + i * kAttnThreads, key = kb + (at >> 4), piece = at & 15;
            const bool ok = key < k1;
            const size_t kh = static_cast<size_t>(ok ? key : 0) * kKVHeads + kvh;
            if constexpr (kKv8) {
                const uint2 a = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(kc) + kh * kHeadDim)[piece];
                const uint2 b = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(vc) + kh * kHeadDim)[piece];
                t.k[i] = make_uint4(a.x, a.y, ok ? ks[kh] : 0u, 0u);
                t.v[i] = make_uint4(b.x, b.y, ok ? vs[kh] : 0u, 0u);
            } else {
                const uint4 a = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(kc) + kh * kHeadDim)[piece];
                const uint4 b = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(vc) + kh * kHeadDim)[piece];
                const uint4 zero = make_uint4(0u, 0u, 0u, 0u);   // keys past the end: a NaN there would survive p = 0
                t.k[i] = ok ? a : zero, t.v[i] = ok ? b : zero;
            }
        }
        return t;
    };
    auto place = [](int key, int piece) { return key * 16 + (piece ^ ((key & 1) << 2)); };
    auto stage = [&](const Tile& t) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int at = tid + i * kAttnThreads, key = at >> 4, piece = at & 15;
            if constexpr (kKv8) {
                kt[place(key, piece)] = kv8_decode8(make_uint2(t.k[i].x, t.k[i].y), kv8_dup(t.k[i].z, piece >> 3));
                vt[place(key, piece)] = kv8_decode8(make_uint2(t.v[i].x, t.v[i].y), kv8_dup(t.v[i].z, piece >> 3));
            } else {
                kt[place(key, piece)] = t.k[i], vt[place(key, piece)] = t.v[i];
            }
        }
    };

    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float m0 = neg_inf, m1 = neg_inf, l0 = 0.0f, l1 = 0.0f;   // heads gr and gr + 8
    Tile next = fetch(k0);
    for (int kb = k0; kb < k1; kb += kTile) {
        __syncthreads();   // every warp is done with the tile before
        stage(next);
        __syncthreads();
        if (kb + kTile < k1) next = fetch(kb + kTile);
        for (int u = 0; u < kTile && kb + u < len; u += 16) {
            uint4 kr[2][4], vr[4][2];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) kr[t][j] = kt[place(u + 8 * t + gr, 4 * j + c)];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int key = u + 8 * (i >> 1) + 2 * c + (i & 1);
                vr[i][0] = vt[place(key, gr)], vr[i][1] = vt[place(key, 8 + gr)];
            }
            float s[2][4] = {};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const uint4 ql = qlo[(warp * 8 + kk) * 32 + lane];
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const uint4 kv = kr[t][kk >> 1];
                    const uint32_t b0 = (kk & 1) ? kv.z : kv.x, b1 = (kk & 1) ? kv.w : kv.y;
                    mma4(s[t], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
                    mma4(s[t], ql.x, ql.y, ql.z, ql.w, b0, b1);
                }
            }
            if (kb + u + 16 > len) {
#pragma unroll
                for (int t = 0; t < 2; ++t)
#pragma unroll
                    for (int e = 0; e < 2; ++e)
                        if (kb + u + 8 * t + 2 * c + e >= len) s[t][e] = s[t][2 + e] = neg_inf;
            }
            // online softmax in exp2 units; a head with no key yet exponentiates against 0
            float x0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
            float x1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1)), x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2)), x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
            const float n0 = fmaxf(m0, x0 * kAttnLog2), n1 = fmaxf(m1, x1 * kAttnLog2);
            const float b0 = n0 == neg_inf ? 0.0f : n0, b1 = n1 == neg_inf ? 0.0f : n1;
            const float a0 = ex2(m0 - b0), a1 = ex2(m1 - b1);
            m0 = n0, m1 = n1;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                s[t][0] = ex2(__fmaf_rn(s[t][0], kAttnLog2, -b0)), s[t][1] = ex2(__fmaf_rn(s[t][1], kAttnLog2, -b0));
                s[t][2] = ex2(__fmaf_rn(s[t][2], kAttnLog2, -b1)), s[t][3] = ex2(__fmaf_rn(s[t][3], kAttnLog2, -b1));
            }
            l0 = __fmaf_rn(l0, a0, (s[0][0] + s[0][1]) + (s[1][0] + s[1][1]));
            l1 = __fmaf_rn(l1, a1, (s[0][2] + s[0][3]) + (s[1][2] + s[1][3]));
#pragma unroll
            for (int j = 0; j < 16; ++j) o[j][0] *= a0, o[j][1] *= a0, o[j][2] *= a1, o[j][3] *= a1;
            const uint32_t p0 = half2(s[0][0], s[0][1]), p1 = half2(s[0][2], s[0][3]);
            const uint32_t p2 = half2(s[1][0], s[1][1]), p3 = half2(s[1][2], s[1][3]);
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    auto word = [&](const uint4& v) { return e < 2 ? v.x : e < 4 ? v.y : e < 6 ? v.z : v.w; };
                    const uint32_t sel = (e & 1) ? 0x7632u : 0x5410u;
                    mma4(o[8 * h + e], p0, p1, p2, p3, __byte_perm(word(vr[0][h]), word(vr[1][h]), sel),
                         __byte_perm(word(vr[2][h]), word(vr[3][h]), sel));
                }
        }
    }
    if (row >= rows) return;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1), l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2), l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    float* const out = part + ((static_cast<size_t>(row) * kKVHeads + kvh) * ranges + range) * kGqa * kAttnPart;
    float *r0 = out + gr * kAttnPart, *r1 = out + (gr + 8) * kAttnPart;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = 64 * h + 16 * c + e;
            r0[d] = o[8 * h + e][0], r0[d + 8] = o[8 * h + e][1];
            r1[d] = o[8 * h + e][2], r1[d + 8] = o[8 * h + e][3];
        }
    if (c == 0) r0[kHeadDim] = m0, r0[kHeadDim + 1] = l0, r1[kHeadDim] = m1, r1[kHeadDim + 1] = l1;
}

// The ranges of a query vector together: block (head, row), thread = dim.
__global__ void __launch_bounds__(kHeadDim) attn_rows_combine_kernel(const float* __restrict__ part, const int* __restrict__ pos,
                                                                     int rows, float* __restrict__ out) {
    const int h = blockIdx.x, row = blockIdx.y, d = threadIdx.x;
    const int nrb = (rows + kAttnRows - 1) / kAttnRows, ranges = kAttnBlocks / (kKVHeads * nrb);
    const int keys = range_tiles(*pos + rows, ranges) * kTile, used = min(ranges, (*pos + row + keys) / keys);
    constexpr size_t kStride = static_cast<size_t>(kGqa) * kAttnPart;
    const float* p = part + (static_cast<size_t>(row) * kKVHeads + h / kGqa) * ranges * kStride + h % kGqa * kAttnPart;
    float m = __int_as_float(0xff800000), l = 0.0f, a = 0.0f;
    for (int i = 0; i < used; ++i) m = fmaxf(m, p[i * kStride + kHeadDim]);
    for (int i = 0; i < used; ++i) {
        const float f = ex2(p[i * kStride + kHeadDim] - m);
        l = __fmaf_rn(p[i * kStride + kHeadDim + 1], f, l);
        a = __fmaf_rn(p[i * kStride + d], f, a);
    }
    out[static_cast<size_t>(row) * kQDim + h * kHeadDim + d] = a / l;
}

// ------------------------------------------------------------------------------------------------ begin and accept
__global__ void verify_begin_kernel(const VerifyIn* in, int* __restrict__ ids, const int* __restrict__ pos,
                                    int* __restrict__ prompt_end) {
    const int k = in->k, p = *pos, t = threadIdx.x;
    if (t < k) ids[p + 1 + t] = in->drafts[t];
    if (t == 0 && k > 0) *prompt_end = p + k + 1;
}

__global__ void verify_accept_kernel(const VerifyIn* in, const SampleOut* sout, int rows, int* ids, int* pos,
                                     int* prompt_end, SampleParams* sp, VerifyCtl* ctl, uint32_t* tick) {
    pdl_trigger();
    pdl_wait();
    const int p = *pos - rows;   // the sampler moved it once per row
    const int k = in->k;
    int kept;                    // rows whose inputs were right
    if (k > 0) {
        kept = 1;
        while (kept <= k && sout[kept - 1].token == ids[p + kept]) ++kept;
    } else {
        kept = min(in->sure, rows);
    }
    const int np = p + kept;
    if (k > 0 || np >= *prompt_end) {
        ids[np] = sout[kept - 1].token;
        *prompt_end = np;
    }
    *pos = np;
    sp->step -= rows - kept;
    if (ctl) {
        ctl->cur ^= 1;
        ctl->pend = kept;
    }
    if (tick) *tick += 1;
}

__global__ void verify_committed_kernel(VerifyCtl* ctl) { ctl->pend = 0; }

}  // namespace

void stamp(uint64_t* at, cudaStream_t s) { stamp_kernel<<<1, 1, 0, s>>>(at); }

void verify_begin(const VerifyIn* in, int* ids, const int* pos, int* prompt_end, cudaStream_t s) {
    verify_begin_kernel<<<1, kVerifyRows, 0, s>>>(in, ids, pos, prompt_end);
}
void verify_accept(const VerifyIn* in, const SampleOut* sout, int rows, int* ids, int* pos, int* prompt_end,
                   SampleParams* sp, VerifyCtl* ctl, cudaStream_t s, uint32_t* tick) {
    if (tick) launch_pdl(verify_accept_kernel, dim3(1), 1, 0, s, in, sout, rows, ids, pos, prompt_end, sp, ctl, tick);
    else verify_accept_kernel<<<1, 1, 0, s>>>(in, sout, rows, ids, pos, prompt_end, sp, ctl, tick);
}
void verify_committed(VerifyCtl* ctl, cudaStream_t s) { verify_committed_kernel<<<1, 1, 0, s>>>(ctl); }

template <int K>
static void launch_gemv_rows(const R8& w, const float* x, float* y, int ldy, int rows, Epi epi, cudaStream_t s,
                             const VerifyCtl* ctl, int half_rows) {
    const dim3 grid((w.n / 8 + 3) / 4);
    switch (rows) {
    case 1: gemv_rows_kernel<1, K><<<grid, kGemvThreads, 0, s>>>(w.nib, w.scl, w.gscale, w.n, x, y, ldy, epi, ctl, half_rows); break;
    case 2: gemv_rows_kernel<2, K><<<grid, kGemvThreads, 0, s>>>(w.nib, w.scl, w.gscale, w.n, x, y, ldy, epi, ctl, half_rows); break;
    case 3: gemv_rows_kernel<3, K><<<grid, kGemvThreads, 0, s>>>(w.nib, w.scl, w.gscale, w.n, x, y, ldy, epi, ctl, half_rows); break;
    case 4: gemv_rows_kernel<4, K><<<grid, kGemvThreads, 0, s>>>(w.nib, w.scl, w.gscale, w.n, x, y, ldy, epi, ctl, half_rows); break;
    case 5: gemv_rows_kernel<5, K><<<grid, kGemvThreads, 0, s>>>(w.nib, w.scl, w.gscale, w.n, x, y, ldy, epi, ctl, half_rows); break;
    case 6: gemv_rows_kernel<6, K><<<grid, kGemvThreads, 0, s>>>(w.nib, w.scl, w.gscale, w.n, x, y, ldy, epi, ctl, half_rows); break;
    case 7: gemv_rows_kernel<7, K><<<grid, kGemvThreads, 0, s>>>(w.nib, w.scl, w.gscale, w.n, x, y, ldy, epi, ctl, half_rows); break;
    default: gemv_rows_kernel<8, K><<<grid, kGemvThreads, 0, s>>>(w.nib, w.scl, w.gscale, w.n, x, y, ldy, epi, ctl, half_rows); break;
    }
}

void gemv_rows(const R8& w, const float* x, float* y, int ldy, int rows, Epi epi, cudaStream_t s, const VerifyCtl* ctl,
               int half_rows) {
    static_assert(kMInner == kQDim);
    if (w.k == kHidden) launch_gemv_rows<kHidden>(w, x, y, ldy, rows, epi, s, ctl, half_rows);
    else if (w.k == kMInner) launch_gemv_rows<kMInner>(w, x, y, ldy, rows, epi, s, ctl, half_rows);
    else launch_gemv_rows<kSharedInter>(w, x, y, ldy, rows, epi, s, ctl, half_rows);
}

void split_rows(const float* x, int ldx, int k, int rows, const SplitX& out, cudaStream_t s) {
    split_rows_kernel<<<rows, 1024, 0, s>>>(x, ldx, k, out.x, out.inv);
}
void split_gemm(const R8& w, const SplitX& x, int rows, float* y, int ldy, Epi epi, cudaStream_t s, const VerifyCtl* ctl,
                int half_rows) {
    const int S = rows <= 16 ? 2 : 4;
    const dim3 grid(w.n / 64, (rows + 8 * S - 1) / (8 * S));
    if (S == 2) split_gemm_kernel<2><<<grid, 32 * kSplitWarps, 0, s>>>(w.nib, w.scl, w.gscale, w.k, x.x, x.inv, rows, y, ldy, epi, ctl, half_rows);
    else split_gemm_kernel<4><<<grid, 32 * kSplitWarps, 0, s>>>(w.nib, w.scl, w.gscale, w.k, x.x, x.inv, rows, y, ldy, epi, ctl, half_rows);
}

void verify_conv(const MambaW& w, const float* zx, int rows, float* conv_state, float* xbc, const VerifyCtl* ctl,
                 cudaStream_t s) {
    const dim3 grid(kMConv / 4 / kConvThreads, std::max(1, (rows + kConvRun - 1) / kConvRun));
    verify_conv_kernel<<<grid, kConvThreads, 0, s>>>(w.conv_w, w.conv_b, zx, conv_state, xbc, rows, ctl);
}
void verify_scan(const MambaW& w, const float* zx, const float* xbc, int rows, float* ssm_state, float* y,
                 const VerifyCtl* ctl, cudaStream_t s) {
    verify_scan_kernel<<<kMHeads, 256, 0, s>>>(w.a, w.d, w.dt_bias, zx, xbc, rows, ssm_state, y, ctl);
}
void verify_gated_norm(const MambaW& w, const float* zx, const float* y, int rows, float* y_norm, const VerifyCtl* ctl,
                       cudaStream_t s) {
    verify_gated_norm_kernel<<<dim3(kMGroups, rows), kMNormGroup, 0, s>>>(zx, y, w.norm_w, y_norm, ctl);
}

size_t attn_rows_part(int rows) {
    size_t n = 0;
    for (int r = 1; r <= rows; ++r) n = std::max(n, static_cast<size_t>(r) * attn_ranges(r));
    return n * kKVHeads * kGqa * kAttnPart * sizeof(float);
}
void attn_rows(const float* qkv, const KvLayer& kv, const int* pos, int rows, float* part, float* out, cudaStream_t s) {
    static const bool once = [] {
        cudaFuncSetAttribute(attn_rows_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSmem);
        cudaFuncSetAttribute(attn_rows_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSmem);
        return true;
    }();
    (void)once;
    const dim3 grid(kKVHeads * ((rows + kAttnRows - 1) / kAttnRows), attn_ranges(rows));
    if (kv.k8) {
        kv8_rows_kernel<<<rows, 256, 0, s>>>(qkv, kv.k8, kv.v8, kv.ks, kv.vs, pos);
        attn_rows_kernel<true><<<grid, kAttnThreads, kAttnSmem, s>>>(qkv, kv.k8, kv.v8, reinterpret_cast<const uint32_t*>(kv.ks),
                                                                     reinterpret_cast<const uint32_t*>(kv.vs), pos, rows, part);
    } else {
        kv_rows_kernel<<<rows, kKVDim, 0, s>>>(qkv, kv.k, kv.v, pos);
        attn_rows_kernel<false><<<grid, kAttnThreads, kAttnSmem, s>>>(qkv, kv.k, kv.v, nullptr, nullptr, pos, rows, part);
    }
    attn_rows_combine_kernel<<<dim3(kQHeads, rows), kHeadDim, 0, s>>>(part, pos, rows, out);
}

void router_many(const uint16_t* w, const float* x, int rows, float* y, cudaStream_t s) {
    router_many_kernel<<<dim3(kExperts / 8, rows), 256, 0, s>>>(w, x, y);
}
void moe_items(const int* ids, int rows, int most, const int16_t* gpu_slot, RowItem* items, int* n_items, cudaStream_t s) {
    moe_items_kernel<<<1, kItemThreads, 0, s>>>(ids, rows * kTopK, most, gpu_slot, items, n_items);
}
void moe_up_items(const R8Dev* table, const RowItem* items, const int* n_items, const float* xn, float* hh, cudaStream_t s) {
    moe_items_gemv_kernel<true><<<kSMs * kGemvPerSm, kGemvThreads, 0, s>>>(table, items, n_items, xn, hh);
}
void moe_down_items(const R8Dev* table, const RowItem* items, const int* n_items, const float* hh, float* yexp,
                    cudaStream_t s) {
    moe_items_gemv_kernel<false><<<kSMs * kGemvPerSm, kGemvThreads, 0, s>>>(table, items, n_items, hh, yexp);
}
void split_up_items(const R8Dev* table, const RowItem* items, const int* n_items, const SplitX& xn, float* hh, cudaStream_t s) {
    split_items_kernel<true><<<kSMs * kSplitItemsPerSm, 32 * kSplitWarps, 0, s>>>(table, items, n_items, xn.x, xn.inv, hh);
}
void split_down_items(const R8Dev* table, const RowItem* items, const int* n_items, const SplitX& hh, float* yexp, cudaStream_t s) {
    split_items_kernel<false><<<kSMs * kSplitItemsPerSm, 32 * kSplitWarps, 0, s>>>(table, items, n_items, hh.x, hh.inv, yexp);
}
void moe_combine_items(float* x, const float* shared, const float* yexp, const float* wts, int rows, cudaStream_t s) {
    moe_combine_items_kernel<<<dim3((kHidden + 255) / 256, rows), 256, 0, s>>>(x, shared, yexp, wts);
}

}  // namespace fp4::nh
