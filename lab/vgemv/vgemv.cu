// vgemv - one question: how fast can the engine's 4-bit weights (R8: 8 output rows by 4 inputs in 16 bytes, an E4M3
// scale per 16 inputs) be multiplied with 1 to 64 token rows, bit for bit as the one-row kernel does it?
// Random weights, 24 matrices of 10,304 by 2,688 (374 MB, more than the L2 holds), every variant compared with the first.
//
// Answer (N1X, 2026-12-25, best of 6, ms for the 24 matrices; the raw read would take 1.31): FP32 sums keep up with the
// reading to 6 rows, the tensor cores (tcw, x in two FP16 halves, error 2.9e-7 instead of 1.1e-7) to 16.
//   rows                          4      6      8     16     64
//   near: one row's kernel, wide  1.48   1.68   1.87   2.65  12.9    bit-equal
//   lean, 4 blocks an SM          1.51   1.56   1.70   2.84  12.7    bit-equal; served up to 8 rows (verify.cu)
//   lean, 5 blocks an SM          1.54   1.70   3.98   7.42  31.0    bit-equal; its registers spill from 8 rows
//   tcw                           1.52   1.53   1.55   1.71   4.12   served above 8 rows
// Tried before, kernels below that main no longer runs: loads past the L1, weights decoded as denormals (no gain),
// blocks that stay on their SM (slower but at 64 rows), a warp that loads 2 to 8 blocks ahead (200 GB/s at most).
#include <cuda_fp16.h>

#include <cmath>
#include <random>

#include "lab/common/lab.h"

namespace {

constexpr int N = 10304, K = 2688, KB = K / 16, M = 24, SM = 48;
constexpr size_t NIB = static_cast<size_t>(N) * K / 2, SCL = static_cast<size_t>(N) * KB;

__constant__ float c_e2m1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                 -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
__device__ __forceinline__ float e4m3f(uint32_t b) {
    const uint32_t e = (b >> 3) & 15, m = b & 7;
    return e ? __uint_as_float(((e + 120) << 23) | (m << 20)) : static_cast<float>(m) * 0.001953125f;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ uint4 ld_cg(const uint4* p) {   // not kept in the L1
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 ld_cg(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

enum : int { kCg = 1, kDen = 2, kPair = 4 };   // variants
constexpr float kUp = 0x1p100f, kDown = 0x1p26f;

// V kDen: a nibble's magnitude as the exponent and top mantissa bits of an FP32 number is the weight times 2^-126,
// zero and 0.5 included; x carries 2^100 and the scale 2^26.
template <int T, int V, class Out>
__device__ __forceinline__ void group8(const uint8_t* __restrict__ nib, const uint8_t* __restrict__ scl,
                                       const float* const (&xp)[T], const float* lut, const float* slut, int group,
                                       int lane, Out&& out) {
    const uint4* pn = reinterpret_cast<const uint4*>(nib + static_cast<size_t>(group) * KB * 64);
    const uint2* ps = reinterpret_cast<const uint2*>(scl + static_cast<size_t>(group) * KB * 8);
    float acc[T][8] = {};
#pragma unroll 2
    for (int c = lane; c < K / 4; c += 32) {
        const uint4 w = (V & kCg) ? ld_cg(pn + c) : __ldg(pn + c);
        const uint2 sb = (V & kCg) ? ld_cg(ps + (c >> 2)) : __ldg(ps + (c >> 2));
        const uint32_t words[4] = {w.x, w.y, w.z, w.w};
        float wv[8][4], sc[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t v = words[q];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if constexpr (V & kDen) {
                    const uint32_t lo = v << (28 - 8 * i), hi = i == 3 ? v : v << (24 - 8 * i);
                    wv[q][i] = __uint_as_float((lo & 0x80000000u) | ((lo >> 6) & 0x01C00000u));
                    wv[q + 4][i] = __uint_as_float((hi & 0x80000000u) | ((hi >> 6) & 0x01C00000u));
                } else {
                    wv[q][i] = lut[(v >> (8 * i)) & 15];
                    wv[q + 4][i] = lut[(v >> (8 * i + 4)) & 15];
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            sc[r] = slut[(sb.x >> (8 * r)) & 127];
            sc[r + 4] = slut[(sb.y >> (8 * r)) & 127];
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float4 xv = __ldg(reinterpret_cast<const float4*>(xp[t]) + c);
            if constexpr (V & kDen) xv.x *= kUp, xv.y *= kUp, xv.z *= kUp, xv.w *= kUp;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float p = fmaf(wv[r][3], xv.w, fmaf(wv[r][2], xv.z, fmaf(wv[r][1], xv.y, wv[r][0] * xv.x)));
                acc[t][r] = fmaf(p, sc[r], acc[t][r]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float mine = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float v = warp_sum(acc[t][r]);
            if (lane == r) mine = v;
        }
        if (lane < 8) out(t, 8 * group + lane, mine);
    }
}

__device__ __forceinline__ void luts(float* lut, float* slut, bool den) {
    if (threadIdx.x < 16) lut[threadIdx.x] = c_e2m1[threadIdx.x];
    if (threadIdx.x < 128) slut[threadIdx.x] = e4m3f(threadIdx.x) * (den ? kDown : 1.0f);
    __syncthreads();
}

// blocks of 4 warps, slices of a weight group next to each other
template <int T, int V>
__global__ void __launch_bounds__(128, 3) near_kernel(const uint8_t* __restrict__ nib, const uint8_t* __restrict__ scl,
                                                      const float* __restrict__ x, float* __restrict__ y, int slices) {
    __shared__ float lut[16], slut[128];
    luts(lut, slut, V & kDen);
    const int unit = blockIdx.x * 4 + (threadIdx.x >> 5), group = unit / slices, t0 = (unit % slices) * T;
    if (group >= N / 8) return;
    const float* xp[T];
#pragma unroll
    for (int t = 0; t < T; ++t) xp[t] = x + static_cast<size_t>(t0 + t) * K;
    group8<T, V>(nib, scl, xp, lut, slut, group, threadIdx.x & 31,
                 [&](int t, int row, float v) { y[static_cast<size_t>(t0 + t) * N + row] = v; });
}

// near_kernel with fewer registers: the loads run A chunks ahead, only one chunk's weights are decoded at a time, and
// each token row takes its products a weight row at a time
template <int T, int A, int MINB>
__global__ void __launch_bounds__(128, MINB) lean_kernel(const uint8_t* __restrict__ nib, const uint8_t* __restrict__ scl,
                                                         const float* __restrict__ x, float* __restrict__ y, int slices) {
    __shared__ float lut[16], slut[128];
    luts(lut, slut, false);
    const int unit = blockIdx.x * 4 + (threadIdx.x >> 5), group = unit / slices, t0 = (unit % slices) * T, lane = threadIdx.x & 31;
    if (group >= N / 8) return;
    const uint4* pn = reinterpret_cast<const uint4*>(nib + static_cast<size_t>(group) * KB * 64) + lane;
    const uint2* ps = reinterpret_cast<const uint2*>(scl + static_cast<size_t>(group) * KB * 8) + (lane >> 2);
    const float4* px = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0) * K) + lane;
    constexpr int C = K / 4 / 32;
    float acc[T][8] = {};
    for (int c0 = 0; c0 < C; c0 += A) {
        uint4 wa[A];
        uint2 sa[A];
        float4 xa[A][T];
#pragma unroll
        for (int j = 0; j < A; ++j) wa[j] = __ldg(pn + 32 * (c0 + j)), sa[j] = __ldg(ps + 8 * (c0 + j));
#pragma unroll
        for (int j = 0; j < A; ++j)
#pragma unroll
            for (int t = 0; t < T; ++t) xa[j][t] = __ldg(px + 32 * (c0 + j) + t * (K / 4));
#pragma unroll
        for (int j = 0; j < A; ++j) {
            const uint32_t words[4] = {wa[j].x, wa[j].y, wa[j].z, wa[j].w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t v = words[q];
                const float sl = slut[(sa[j].x >> (8 * q)) & 127], sh = slut[(sa[j].y >> (8 * q)) & 127];
                float lo[4], hi[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) lo[i] = lut[(v >> (8 * i)) & 15], hi[i] = lut[(v >> (8 * i + 4)) & 15];
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const float4 xv = xa[j][t];
                    acc[t][q] = fmaf(fmaf(lo[3], xv.w, fmaf(lo[2], xv.z, fmaf(lo[1], xv.y, lo[0] * xv.x))), sl, acc[t][q]);
                    acc[t][q + 4] = fmaf(fmaf(hi[3], xv.w, fmaf(hi[2], xv.z, fmaf(hi[1], xv.y, hi[0] * xv.x))), sh, acc[t][q + 4]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float mine = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float v = warp_sum(acc[t][r]);
            if (lane == r) mine = v;
        }
        if (lane < 8) y[static_cast<size_t>(t0 + t) * N + 8 * group + lane] = mine;
    }
}

// one block of W warps per SM that stays: an SM keeps to one slice of the token rows and walks the weight groups
template <int T, int V, int W>
__global__ void __launch_bounds__(32 * W, 1) stay_kernel(const uint8_t* __restrict__ nib, const uint8_t* __restrict__ scl,
                                                         const float* __restrict__ x, float* __restrict__ y, int slices) {
    __shared__ float lut[16], slut[128];
    luts(lut, slut, V & kDen);
    const int t0 = (blockIdx.x % slices) * T, step = SM / slices * W;
    const float* xp[T];
#pragma unroll
    for (int t = 0; t < T; ++t) xp[t] = x + static_cast<size_t>(t0 + t) * K;
    for (int group = blockIdx.x / slices * W + (threadIdx.x >> 5); group < N / 8; group += step)
        group8<T, V>(nib, scl, xp, lut, slut, group, threadIdx.x & 31,
                     [&](int t, int row, float v) { y[static_cast<size_t>(t0 + t) * N + row] = v; });
}

// ------------------------------------------------------------------------------------------------ tensor cores
// X as two FP16 halves, x * 2^e = hi + lo * 2^-11 (22 bits of it, e per token row): rows g and g + 8 of an m16 operand
// are the hi and the lo half of token row g. A lane's 16 bytes of weights are inputs 4 t .. 4 t + 3 (its k slots) of
// the 8 rows of group g (its n8 column), so they feed 8 products, one per row of the group, without any exchange.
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
__device__ __forceinline__ uint32_t half2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// [rows][K / 4] of {hi 0 1, hi 2 3, lo 0 1, lo 2 3} and the row's 2^-e
__global__ void __launch_bounds__(1024) split_kernel(const float* __restrict__ x, uint4* __restrict__ out, float* __restrict__ inv) {
    __shared__ float red[32];
    const int r = blockIdx.x, i = threadIdx.x, lane = i & 31;
    const bool ok = i < K / 4;
    const float4 v = ok ? reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * K)[i] : make_float4(0, 0, 0, 0);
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
    // 2^e with max |x| 2^e in [2^14, 2^15)
    const uint32_t me = (__float_as_uint(red[0]) >> 23) & 255;
    const float up = me ? __uint_as_float((127 + 14 + 127 - me) << 23) : 0.0f;
    if (i == 0) inv[r] = me ? __uint_as_float((me - 14) << 23) : 0.0f;
    const float a[4] = {v.x * up, v.y * up, v.z * up, v.w * up};
    float hi[4];
    for (int j = 0; j < 4; ++j) hi[j] = __half2float(__float2half_rn(a[j]));
    if (ok)
        out[static_cast<size_t>(r) * (K / 4) + i] =
            make_uint4(half2(hi[0], hi[1]), half2(hi[2], hi[3]), half2((a[0] - hi[0]) * 2048.0f, (a[1] - hi[1]) * 2048.0f),
                       half2((a[2] - hi[2]) * 2048.0f, (a[3] - hi[3]) * 2048.0f));
}

template <int S, int P, class Out>
__device__ __forceinline__ void group64(const uint8_t* __restrict__ nib, const uint8_t* __restrict__ scl,
                                        const uint4* const (&xp)[S], int nt, int g64, int lane, Out&& out) {
    const int g = lane >> 2, t = lane & 3, group = g64 * 8 + g;
    const uint4* pn = reinterpret_cast<const uint4*>(nib + static_cast<size_t>(group) * KB * 64) + t;
    const uint2* ps = reinterpret_cast<const uint2*>(scl + static_cast<size_t>(group) * KB * 8);
    float acc[S][8][4] = {};
    for (int b0 = 0; b0 < KB; b0 += P) {   // P blocks ahead: a group's requests are 64 P bytes in a row
        uint4 wp[P], ap[P][S];
        uint2 sp[P];
#pragma unroll
        for (int j = 0; j < P; ++j) wp[j] = __ldg(pn + 4 * (b0 + j));
#pragma unroll
        for (int j = 0; j < P; j += 2) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(ps + b0 + j));
            sp[j] = make_uint2(v.x, v.y), sp[j + 1] = make_uint2(v.z, v.w);
        }
#pragma unroll
        for (int j = 0; j < P; ++j)
#pragma unroll
            for (int i = 0; i < S; ++i) ap[j][i] = i * 8 + g < nt ? __ldg(xp[i] + 4 * (b0 + j) + t) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const uint4 w = wp[j];
        const uint2 sb = sp[j];
        const uint4 (&a)[S] = ap[j];
        const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t v = words[q], sel = q * 0x0101u + 0x4040u;
            const uint32_t slo = hmul2(prmt(sb.x, 0, sel) << 7, 0x74007400u), shi = hmul2(prmt(sb.y, 0, sel) << 7, 0x74007400u);
            const uint32_t t0 = prmt(v, 0, 0x4140), t1 = prmt(v, 0, 0x4342);
            const uint32_t l0 = hmul2(((t0 << 12) & 0x80008000u) | ((t0 << 9) & 0x0E000E00u), slo);
            const uint32_t l1 = hmul2(((t1 << 12) & 0x80008000u) | ((t1 << 9) & 0x0E000E00u), slo);
            const uint32_t h0 = hmul2(((t0 << 8) & 0x80008000u) | ((t0 << 5) & 0x0E000E00u), shi);
            const uint32_t h1 = hmul2(((t1 << 8) & 0x80008000u) | ((t1 << 5) & 0x0E000E00u), shi);
#pragma unroll
            for (int i = 0; i < S; ++i) {
                mma(acc[i][q], a[i], l0, l1);
                mma(acc[i][q + 4], a[i], h0, h1);
            }
        }
    }
    }
    // lane (g, t): token row g, weight rows 0 .. 7 of groups 2 t and 2 t + 1 of the eight
#pragma unroll
    for (int i = 0; i < S; ++i)
        if (i * 8 + g < nt) {
            float v[16];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                v[r] = acc[i][r][0] + acc[i][r][2] * 0x1p-11f;
                v[r + 8] = acc[i][r][1] + acc[i][r][3] * 0x1p-11f;
            }
            out(i * 8 + g, 64 * g64 + 16 * t, v);
        }
}

// blocks of 4 warps; more than 8 S rows: neighbouring warps
template <int S, int MINB, int P>
__global__ void __launch_bounds__(128, MINB) tc_kernel(const uint8_t* __restrict__ nib, const uint8_t* __restrict__ scl,
                                                       const uint4* __restrict__ x, const float* __restrict__ inv, int rows,
                                                       float* __restrict__ y) {
    const int slices = (rows + 8 * S - 1) / (8 * S);
    const int unit = blockIdx.x * 4 + (threadIdx.x >> 5), g64 = unit / slices, t0 = (unit % slices) * 8 * S;
    if (g64 >= N / 64) return;
    const uint4* xp[S];
#pragma unroll
    for (int i = 0; i < S; ++i) xp[i] = x + static_cast<size_t>(t0 + 8 * i + ((threadIdx.x & 31) >> 2)) * (K / 4);
    group64<S, P>(nib, scl, xp, rows - t0, g64, threadIdx.x & 31, [&](int t, int row, const float (&v)[16]) {
        const float f = inv[t0 + t] * 256.0f;
        float4* p = reinterpret_cast<float4*>(y + static_cast<size_t>(t0 + t) * N + row);
#pragma unroll
        for (int q = 0; q < 4; ++q) p[q] = make_float4(v[4 * q] * f, v[4 * q + 1] * f, v[4 * q + 2] * f, v[4 * q + 3] * f);
    });
}

// a block of W warps for one group of 64 weight rows and 8 S token rows: warp w takes input blocks w, w + W, ...; the
// sums meet in shared memory
template <int S, int W, int MINB>
__global__ void __launch_bounds__(32 * W, MINB) tcw_kernel(const uint8_t* __restrict__ nib, const uint8_t* __restrict__ scl,
                                                           const uint4* __restrict__ x, const float* __restrict__ inv, int rows,
                                                           float* __restrict__ y) {
    __shared__ float4 part[W][S * 4][32];
    const int slices = (rows + 8 * S - 1) / (8 * S);
    const int g64 = blockIdx.x / slices, t0 = (blockIdx.x % slices) * 8 * S, nt = rows - t0;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, group = g64 * 8 + g;
    const uint4* pn = reinterpret_cast<const uint4*>(nib + static_cast<size_t>(group) * KB * 64) + t;
    const uint2* ps = reinterpret_cast<const uint2*>(scl + static_cast<size_t>(group) * KB * 8);
    const uint4* xp[S];
#pragma unroll
    for (int i = 0; i < S; ++i) xp[i] = x + static_cast<size_t>(t0 + min(8 * i + g, nt - 1)) * (K / 4) + t;
    float acc[S][8][4] = {};
#pragma unroll 2
    for (int b = wp; b < KB; b += W) {
        const uint4 w = __ldg(pn + 4 * b);
        const uint2 sb = __ldg(ps + b);
        uint4 a[S];
#pragma unroll
        for (int i = 0; i < S; ++i) a[i] = __ldg(xp[i] + 4 * b);
        const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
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
#pragma unroll
    for (int i = 0; i < S; ++i)
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const float (&c)[8][4] = acc[i];
            const int r = 4 * q;
            part[wp][4 * i + q][lane] = make_float4(c[r][0] + c[r][2] * 0x1p-11f, c[r + 1][0] + c[r + 1][2] * 0x1p-11f,
                                                    c[r + 2][0] + c[r + 2][2] * 0x1p-11f, c[r + 3][0] + c[r + 3][2] * 0x1p-11f);
            part[wp][4 * i + q + 2][lane] = make_float4(c[r][1] + c[r][3] * 0x1p-11f, c[r + 1][1] + c[r + 1][3] * 0x1p-11f,
                                                        c[r + 2][1] + c[r + 2][3] * 0x1p-11f, c[r + 3][1] + c[r + 3][3] * 0x1p-11f);
        }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4 * S; ++j)
        if (j % W == wp) {
            const int tr = 8 * (j / 4) + g;
            if (tr >= nt) continue;
            float4 v = part[0][j][lane];
#pragma unroll
            for (int o = 1; o < W; ++o) v.x += part[o][j][lane].x, v.y += part[o][j][lane].y, v.z += part[o][j][lane].z, v.w += part[o][j][lane].w;
            const float f = inv[t0 + tr] * 256.0f;
            reinterpret_cast<float4*>(y + static_cast<size_t>(t0 + tr) * N + 64 * g64 + 16 * t)[j % 4] = make_float4(v.x * f, v.y * f, v.z * f, v.w * f);
        }
}

// FP64, for the errors
__global__ void exact_kernel(const uint8_t* nib, const uint8_t* scl, const float* x, double* y) {
    const int n = blockIdx.x, lane = threadIdx.x, group = n / 8, r = n % 8;
    double s = 0.0;
    for (int k = lane; k < K; k += 32) {
        const int b = k / 16, c = (k % 16) / 4, i = k % 4;
        const uint8_t by = nib[(static_cast<size_t>(group) * KB + b) * 64 + c * 16 + (r & 3) * 4 + i];
        s += static_cast<double>(c_e2m1[r < 4 ? by & 15 : by >> 4]) * e4m3f(scl[(static_cast<size_t>(group) * KB + b) * 8 + r]) * x[k];
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) y[n] = s;
}

struct Data {
    uint8_t *nib, *scl;
    uint4* xs;
    float* inv;
    double* ex;
    std::vector<double> hex;
    float *x, *y, *ref;
    std::vector<float> hy, hr;
};

template <class F>
void run(Data& d, const char* name, int rows, F&& launch) {
    CK(cudaMemset(d.y, 0, sizeof(float) * N * 64));
    const auto t = lab::time_gpu([&] { for (int m = 0; m < M; ++m) launch(d.nib + m * NIB, d.scl + m * SCL); }, 6);
    // the last matrix's result against the first variant's and against FP64 (token row 0)
    CK(cudaMemcpy(d.hy.data(), d.y, sizeof(float) * N * rows, cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (size_t i = 0; i < static_cast<size_t>(N) * rows; ++i) bad += std::memcmp(&d.hy[i], &d.hr[i], 4) != 0;
    double e2 = 0.0, a2 = 0.0;
    for (int i = 0; i < N; ++i) e2 += (d.hy[i] - d.hex[i]) * (d.hy[i] - d.hex[i]), a2 += d.hex[i] * d.hex[i];
    char label[96];
    std::snprintf(label, sizeof label, "%2d rows %-20s%s %.1e", rows, name, bad ? " !=" : " ==", std::sqrt(e2 / a2));
    lab::report(label, static_cast<double>(NIB + SCL) * M, t);
}

template <int T>
void all(Data& d, int slices) {
    const int rows = T * slices;
    // the reference: one row at a time through the first kernel
    for (int r = 0; r < rows; ++r)
        near_kernel<1, 0><<<(N / 8 + 3) / 4, 128>>>(d.nib + (M - 1) * NIB, d.scl + (M - 1) * SCL, d.x + r * K, d.ref + static_cast<size_t>(r) * N, 1);
    exact_kernel<<<N, 32>>>(d.nib + (M - 1) * NIB, d.scl + (M - 1) * SCL, d.x, d.ex);
    CK(cudaMemcpy(d.hex.data(), d.ex, sizeof(double) * N, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(d.hr.data(), d.ref, sizeof(float) * N * rows, cudaMemcpyDeviceToHost));
    const int g = (N / 8 * slices + 3) / 4;
    run(d, "near", rows, [&](auto* n, auto* s) { near_kernel<T, 0><<<g, 128>>>(n, s, d.x, d.y, slices); });
    auto tcw = [&]<int S, int W, int MINB>(const char* name) {
        const int sl = (rows + 8 * S - 1) / (8 * S);
        split_kernel<<<rows, 1024>>>(d.x, d.xs, d.inv);
        run(d, name, rows, [&](auto* n, auto* s) { tcw_kernel<S, W, MINB><<<N / 64 * sl, 32 * W>>>(n, s, d.xs, d.inv, rows, d.y); });
    };
    run(d, "lean a1 x3", rows, [&](auto* n, auto* s) { lean_kernel<T, 1, 3><<<g, 128>>>(n, s, d.x, d.y, slices); });
    run(d, "lean a1 x4", rows, [&](auto* n, auto* s) { lean_kernel<T, 1, 4><<<g, 128>>>(n, s, d.x, d.y, slices); });
    run(d, "lean a1 x5", rows, [&](auto* n, auto* s) { lean_kernel<T, 1, 5><<<g, 128>>>(n, s, d.x, d.y, slices); });
    run(d, "lean a3 x2", rows, [&](auto* n, auto* s) { lean_kernel<T, 3, 2><<<g, 128>>>(n, s, d.x, d.y, slices); });
    run(d, "lean a3 x3", rows, [&](auto* n, auto* s) { lean_kernel<T, 3, 3><<<g, 128>>>(n, s, d.x, d.y, slices); });
    if constexpr (T == 8) {
        const int g2 = (N / 8 * slices * 2 + 3) / 4;
        run(d, "near, 2 x 4 rows", rows, [&](auto* n, auto* s) { near_kernel<4, 0><<<g2, 128>>>(n, s, d.x, d.y, 2 * slices); });
        run(d, "lean, 2 x 4 rows a1 x5", rows, [&](auto* n, auto* s) { lean_kernel<4, 1, 5><<<g2, 128>>>(n, s, d.x, d.y, 2 * slices); });
        run(d, "lean, 2 x 4 rows a3 x3", rows, [&](auto* n, auto* s) { lean_kernel<4, 3, 3><<<g2, 128>>>(n, s, d.x, d.y, 2 * slices); });
    }
    if (rows <= 16) tcw.template operator()<1, 8, 2>("tcw 1 8 x2");
    else tcw.template operator()<4, 8, 1>("tcw 4 8 x1");
    run(d, "near again", rows, [&](auto* n, auto* s) { near_kernel<T, 0><<<g, 128>>>(n, s, d.x, d.y, slices); });
}

}  // namespace

int main() {
    std::mt19937 rng(7);
    std::vector<uint8_t> h(NIB + SCL);
    Data d;
    CK(cudaMalloc(&d.nib, NIB * M));
    CK(cudaMalloc(&d.scl, SCL * M));
    CK(cudaMalloc(&d.x, sizeof(float) * K * 64));
    CK(cudaMalloc(&d.y, sizeof(float) * N * 64));
    CK(cudaMalloc(&d.ref, sizeof(float) * N * 64));
    CK(cudaMalloc(&d.xs, sizeof(float) * K * 64));
    CK(cudaMalloc(&d.inv, sizeof(float) * 64));
    CK(cudaMalloc(&d.ex, sizeof(double) * N));
    d.hex.resize(N);
    d.hy.resize(static_cast<size_t>(N) * 64);
    d.hr.resize(static_cast<size_t>(N) * 64);
    for (size_t i = 0; i + 4 <= h.size(); i += 4) {
        const uint32_t v = rng();
        std::memcpy(&h[i], &v, 4);
    }
    for (size_t i = 0; i < SCL; ++i) h[NIB + i] = 40 + h[NIB + i] % 48;
    for (int m = 0; m < M; ++m) {
        CK(cudaMemcpy(d.nib + m * NIB, h.data(), NIB, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.scl + m * SCL, h.data() + NIB, SCL, cudaMemcpyHostToDevice));
    }
    std::vector<float> hx(K * 64);
    std::normal_distribution<float> g(0.0f, 0.3f);
    for (auto& v : hx) v = g(rng);
    CK(cudaMemcpy(d.x, hx.data(), sizeof(float) * K * 64, cudaMemcpyHostToDevice));
    lab::report("raw read", static_cast<double>(NIB) * M, lab::raw_read(d.nib, NIB * M, reinterpret_cast<unsigned*>(d.y)));
    all<4>(d, 1);
    all<6>(d, 1);
    all<8>(d, 1);
    all<8>(d, 2);
    all<8>(d, 8);
    return 0;
}
