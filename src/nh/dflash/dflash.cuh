// dflash.cuh - the bodies of the drafter's kernels that a pass for one sequence (dflash.cu) and one for several
// (many.cu) share. For .cu files only.
#pragma once

#include <cuda_fp16.h>

#include <cmath>

#include "src/nh/dflash/dflash_k.h"

namespace fp4::nh::df {

namespace {

constexpr int kRowThreads = 672;   // the kernels over one row of kHidden: 4 values a thread
static_assert(kHidden % kRowThreads == 0);

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// The sum over a block of kRowThreads threads (21 warps), for every thread.
__device__ __forceinline__ float row_sum(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    if (threadIdx.x >= kRowThreads / 32 && threadIdx.x < 32) red[threadIdx.x] = 0.0f;
    __syncthreads();
    v = threadIdx.x < 32 ? warp_sum(red[threadIdx.x]) : 0.0f;
    if (threadIdx.x == 0) red[0] = v;
    __syncthreads();
    return red[0];
}
__device__ __forceinline__ uint16_t half_bits(float v) { return __half_as_ushort(__float2half_rn(v)); }
__device__ __forceinline__ float half_f(uint16_t v) { return __half2float(__ushort_as_half(v)); }
__device__ __forceinline__ float bf(uint32_t v) { return __uint_as_float(v << 16); }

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
__device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// ------------------------------------------------------------------------------------------------ heads
// 32 threads: 128 values normed, weighted, rotated, stored
__device__ __forceinline__ void head_out(const float* __restrict__ s, const float* __restrict__ w, int pos,
                                         const double* __restrict__ freq, float* nrm,
                                         uint16_t* __restrict__ out) {
    const int lane = threadIdx.x;
    float ss = 0.0f;
#pragma unroll
    for (int d = lane; d < kHeadDim; d += 32) ss += s[d] * s[d];
    const float inv = rsqrtf(warp_sum(ss) / kHeadDim + kDEps);
#pragma unroll
    for (int d = lane; d < kHeadDim; d += 32) nrm[d] = s[d] * inv * w[d];
    __syncwarp();
#pragma unroll
    for (int i = lane; i < 64; i += 32) {   // the angle in double: positions of a long context keep their phase
        float sn, cs;
        sincosf(static_cast<float>(static_cast<double>(pos) * freq[i]), &sn, &cs);
        out[i] = half_bits(nrm[i] * cs - nrm[i + 64] * sn);
        out[i + 64] = half_bits(nrm[i + 64] * cs + nrm[i] * sn);
    }
}

// ------------------------------------------------------------------------------------------------ attention
// The target's tensor-core attention (kernels.cu attn_mma_kernel) for a block: a CTA takes one range of kDSplit
// positions and one KV head, warp r the block's row r with its 16 query heads, so the 8 rows read the same keys and
// values side by side. Ranges start at multiples of kDSplit, so one never wraps around the ring.
constexpr float kScaleLog2 = 1.4426950408889634f * 0.08838834764831845f;   // log2(e) / sqrt(128)

__device__ __forceinline__ void window_of(const Ctl* ctl, int& lo, int& hi) {
    hi = ctl->p + kDBlock;
    lo = max(ctl->lo, hi - kDWindow);
}
__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ uint32_t pack2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void attend_body(const uint16_t* __restrict__ q, const uint16_t* __restrict__ ring,
                                            const Ctl* __restrict__ ctl, float* __restrict__ part, int split, int kvh) {
    int lo, hi;
    window_of(ctl, lo, hi);
    const int s0 = ((lo / kDSplit) + split) * kDSplit;
    if (s0 >= hi) return;
    const int row = threadIdx.x >> 5, lane = threadIdx.x & 31, gr = lane >> 2, c = lane & 3;
    const uint16_t* kc = ring + (static_cast<size_t>(s0 & (kDRing - 1)) * kKVHeads + kvh) * kHeadDim;
    const uint16_t* vc = kc + kDRingHalves / 2;
    const float neg_inf = __int_as_float(0xff800000);
    uint32_t qa[8][4];
    {
        const uint16_t* qr = q + row * kQDim + kvh * 16 * kHeadDim;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {   // k-step 2j + s: dims 32j + 8c + 4s + {0, 1} and + {2, 3}
            const int d = 32 * (kk >> 1) + 8 * c + 4 * (kk & 1);
            const uint2 x0 = *reinterpret_cast<const uint2*>(qr + gr * kHeadDim + d);
            const uint2 x1 = *reinterpret_cast<const uint2*>(qr + (gr + 8) * kHeadDim + d);
            qa[kk][0] = x0.x, qa[kk][1] = x1.x, qa[kk][2] = x0.y, qa[kk][3] = x1.y;
        }
    }
    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float m0 = neg_inf, m1 = neg_inf, l0 = 0.0f, l1 = 0.0f;
    const int b0 = max(0, (lo - s0) & ~15), b1 = min(kDSplit, hi - s0);
    struct Step {
        uint4 k[2][4], v[4][2];
    };
    auto load = [&](int kb) {
        Step r;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint4* s = reinterpret_cast<const uint4*>(kc + static_cast<size_t>(kb + 8 * t + gr) * kKVDim + 8 * c);
#pragma unroll
            for (int j = 0; j < 4; ++j) r.k[t][j] = s[4 * j];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4* s = reinterpret_cast<const uint4*>(vc + static_cast<size_t>(kb + 8 * (i >> 1) + 2 * c + (i & 1)) * kKVDim + 8 * gr);
            r.v[i][0] = s[0];
            r.v[i][1] = s[8];
        }
        return r;
    };
    Step nx = load(b0);   // a step's keys and values are asked for while the one before is worked on
    for (int kb = b0; kb < b1; kb += 16) {
        const Step cu = nx;
        if (kb + 16 < b1) nx = load(kb + 16);
        const auto& kr = cu.k;
        const auto& vr = cu.v;
        float s[2][4];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            s[t][0] = s[t][1] = s[t][2] = s[t][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk)
                mma(s[t], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], (kk & 1) ? kr[t][kk >> 1].z : kr[t][kk >> 1].x,
                    (kk & 1) ? kr[t][kk >> 1].w : kr[t][kk >> 1].y);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int at = s0 + kb + 8 * t + 2 * c + e;
                if (at < lo || at >= hi) s[t][e] = s[t][2 + e] = neg_inf;
            }
        }
        float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
        float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float n0 = fmaxf(m0, mx0 * kScaleLog2), n1 = fmaxf(m1, mx1 * kScaleLog2);   // finite: every step has a key
        const float al0 = ex2_approx(m0 - n0), al1 = ex2_approx(m1 - n1);
        m0 = n0;
        m1 = n1;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            s[t][0] = ex2_approx(fmaf(s[t][0], kScaleLog2, -n0));
            s[t][1] = ex2_approx(fmaf(s[t][1], kScaleLog2, -n0));
            s[t][2] = ex2_approx(fmaf(s[t][2], kScaleLog2, -n1));
            s[t][3] = ex2_approx(fmaf(s[t][3], kScaleLog2, -n1));
        }
        l0 = fmaf(l0, al0, (s[0][0] + s[0][1]) + (s[1][0] + s[1][1]));
        l1 = fmaf(l1, al1, (s[0][2] + s[0][3]) + (s[1][2] + s[1][3]));
#pragma unroll
        for (int j = 0; j < 16; ++j) o[j][0] *= al0, o[j][1] *= al0, o[j][2] *= al1, o[j][3] *= al1;
        const uint32_t a0 = pack2(s[0][0], s[0][1]), a1 = pack2(s[0][2], s[0][3]);
        const uint32_t a2 = pack2(s[1][0], s[1][1]), a3 = pack2(s[1][2], s[1][3]);
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int e = 0; e < 8; ++e) {   // column gr = dim 64h + 8gr + e
                const uint32_t sel = (e & 1) ? 0x7632u : 0x5410u;
                mma(o[8 * h + e], a0, a1, a2, a3, prmt(word(vr[0][h], e >> 1), word(vr[1][h], e >> 1), sel),
                    prmt(word(vr[2][h], e >> 1), word(vr[3][h], e >> 1), sel));
            }
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    float* pb = part + ((static_cast<size_t>(split) * kKVHeads + kvh) * kDBlock + row) * kDPart;
    float *p0 = pb + gr * 130, *p1 = pb + (gr + 8) * 130;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = 64 * h + 16 * c + e;
            p0[d] = o[8 * h + e][0];
            p0[d + 8] = o[8 * h + e][1];
            p1[d] = o[8 * h + e][2];
            p1[d + 8] = o[8 * h + e][3];
        }
    if (c == 0) p0[128] = m0, p0[129] = l0, p1[128] = m1, p1[129] = l1;
}

// Head h of the block's row, a thread per dim.
__device__ __forceinline__ void merge_body(const float* __restrict__ part, const Ctl* __restrict__ ctl, uint16_t* __restrict__ out,
                                           int h, int row) {
    int lo, hi;
    window_of(ctl, lo, hi);
    const int kvh = h >> 4, ns = (hi - 1) / kDSplit - lo / kDSplit + 1;
    constexpr size_t kStride = static_cast<size_t>(kKVHeads) * kDBlock * kDPart;
    const float* p = part + (static_cast<size_t>(kvh) * kDBlock + row) * kDPart + (h & 15) * 130;
    float mx = __int_as_float(0xff800000), l = 0.0f, a = 0.0f;
    for (int s = 0; s < ns; ++s) mx = fmaxf(mx, p[s * kStride + 128]);
    for (int s = 0; s < ns; ++s) {
        const float f = ex2_approx(p[s * kStride + 128] - mx);
        l = fmaf(p[s * kStride + 129], f, l);
        a = fmaf(p[s * kStride + threadIdx.x], f, a);
    }
    out[row * kQDim + h * kHeadDim + threadIdx.x] = half_bits(a / l);
}

// ------------------------------------------------------------------------------------------------ the walk
// 128 threads, 8 a candidate with 32 of the 256 ranks each: the drafts after token first().
template <class First>
__device__ __forceinline__ void walk_body(const float* __restrict__ val, const int* __restrict__ id, const float* __restrict__ g,
                                          const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, First first,
                                          Out* __restrict__ out) {
    __shared__ float ag[kDRank], sc[kDTop];
    __shared__ int next;
    const int t = threadIdx.x, cand = t >> 3, u = t & 7;
    if (t == 0) next = first();
    __syncthreads();
    for (int e = 0; e < kDDrafts; ++e) {
        const uint32_t a = *reinterpret_cast<const uint32_t*>(A + static_cast<size_t>(next) * kDRank + 2 * t);
        ag[2 * t] = bf(a & 0xffff) * g[e * kDRank + 2 * t];
        ag[2 * t + 1] = bf(a >> 16) * g[e * kDRank + 2 * t + 1];
        const int c = id[e * kDTop + cand];
        uint4 b[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) b[i] = reinterpret_cast<const uint4*>(B + static_cast<size_t>(c) * kDRank + 32 * u)[i];
        __syncthreads();
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t w = word(b[i >> 2], i & 3);
            s = fmaf(ag[32 * u + 2 * i], bf(w & 0xffff), s);
            s = fmaf(ag[32 * u + 2 * i + 1], bf(w >> 16), s);
        }
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (u == 0) sc[cand] = val[e * kDTop + cand] + s;
        __syncthreads();
        if (t == 0) {
            int best = 0;
            for (int i = 1; i < kDTop; ++i)
                if (sc[i] > sc[best]) best = i;
            float sum = 0.0f;
            for (int i = 0; i < kDTop; ++i) sum += expf(sc[i] - sc[best]);
            next = id[e * kDTop + best];
            out->token[e] = next;
            out->p[e] = 1.0f / sum;
        }
        __syncthreads();
    }
}

}  // namespace

}  // namespace fp4::nh::df
