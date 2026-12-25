// step.cuh - what the N1X's two chains share (step.cu: one token; rows.cu: 2 to 8 rows): loads and waits, sums in
// kernels.cu's order, the 4-bit decode and the replay of waiting tokens.
#pragma once

#include "src/nh/pdl.cuh"
#include "src/nh/step.h"

#include <cfloat>
#include <cmath>

namespace fp4::nh {
namespace {

__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float softplus(float v) { return v > 20.0f ? v : log1pf(expf(v)); }

// weights: read once, kept out of the L1
__device__ __forceinline__ uint4 ldw16(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ uint2 ldw8(const void* p) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}
__device__ __forceinline__ float4 ldf4(const void* p) {
    const uint4 u = ldw16(p);
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
}

// Part of a kernel done (StepSync): each of its blocks adds one to a count that never goes back; the count wanted is a
// multiple of the steps run so far. Every thread of the block takes part in both.
__device__ __forceinline__ void part_done(uint32_t* count) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(count, 1u);
    }
}
__device__ __forceinline__ void wait_part(const uint32_t* count, const uint32_t* tick, int blocks) {
    if (threadIdx.x == 0) {
        uint32_t v, want;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(want) : "l"(tick) : "memory");
        want = (want + 1) * blocks;
        do
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(count) : "memory");
        while (v != want);
    }
    __syncthreads();
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// warp_sum of 8 values with 9 shuffles instead of 40: each lane follows only the sum it ends with, value (lane >> 2)'s.
// The same additions in the same tree (a + b = b + a bit for bit).
__device__ __forceinline__ float warp_sum8(const float (&a)[8], int lane) {
    float b[4], c[2];
    const bool h4 = lane & 16, h3 = lane & 8, h2 = lane & 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = (h4 ? a[i + 4] : a[i]) + __shfl_xor_sync(0xffffffffu, h4 ? a[i] : a[i + 4], 16);
#pragma unroll
    for (int i = 0; i < 2; ++i) c[i] = (h3 ? b[i + 2] : b[i]) + __shfl_xor_sync(0xffffffffu, h3 ? b[i] : b[i + 2], 8);
    float v = (h2 ? c[1] : c[0]) + __shfl_xor_sync(0xffffffffu, h2 ? c[0] : c[1], 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// The products decode their numbers with integer operations: a table in shared memory costs a load per weight, and the
// load units then hold the kernels at about the memory's own rate. A nibble's e and m bits put at 24:22 are a float of
// its value * 2^-126 (e = 0 a denormal, which the multipliers take at full speed), a scale's at 26:20 its value * 2^-120.
// The inputs are staged times kUp and the sums come out times kUp * 2^-126: exact powers of two, so every rounding is
// the one of the plain values as long as nothing underflows. Nothing does when every input is 0 or at least kTiny: then
// each product and sum is a multiple of 2^-93 (an input's last bit 2^-83, half a nibble's step, a scale's 2^-9), above
// the 2^-96 where the scaled sums' last bits would go. The attention does put out smaller values now and then (6e-39 in
// one of 9,000 products); a sum they are lost from can round a tie the other way. Such a product (`tiny`) computes with
// the plain values.
constexpr float kUp = 0x1p96f, kDown = 0x1p30f, kTiny = 0x1p-60f;
__device__ __forceinline__ bool is_tiny(float v) { return fabsf(v) < kTiny && v != 0.0f; }
__device__ __forceinline__ bool any_tiny(const float4& v) { return is_tiny(v.x) || is_tiny(v.y) || is_tiny(v.z) || is_tiny(v.w); }

// v holds two rows' 4 nibbles: row q's at bits 0, 8, 16, 24, row q + 4's at 4, 12, 20, 28. Two nibbles 16 bits apart to
// their places in the two halves of a word.
template <int B>
__device__ __forceinline__ void two(uint32_t v, float& lo, float& hi) {
    const uint32_t e = B <= 6 ? v << ((6 - B) & 31) : v >> ((B - 6) & 31), g = v << (12 - B);
    const uint32_t t = (e & 0x01c001c0u) | (g & 0x80008000u);
    lo = __uint_as_float(t << 16);
    hi = __uint_as_float(t & 0xffff0000u);
}
template <int Q>
__device__ __forceinline__ float scale(uint32_t b) {
    const uint32_t e = 20 >= 8 * Q ? b << ((20 - 8 * Q) & 31) : b >> ((8 * Q - 20) & 31);
    return __uint_as_float(e & 0x07f00000u) * 0x1p120f;
}
template <int Q, bool Plain>
__device__ __forceinline__ void word(uint32_t v, const uint2& sb, const float4& xv, float (&acc)[8]) {
    float a, b, c, d;
    two<0>(v, a, c);
    two<8>(v, b, d);
    if (Plain) a *= 0x1p126f, b *= 0x1p126f, c *= 0x1p126f, d *= 0x1p126f;
    acc[Q] = fmaf(fmaf(d, xv.w, fmaf(c, xv.z, fmaf(b, xv.y, a * xv.x))), scale<Q>(sb.x), acc[Q]);
    two<4>(v, a, c);
    two<12>(v, b, d);
    if (Plain) a *= 0x1p126f, b *= 0x1p126f, c *= 0x1p126f, d *= 0x1p126f;
    acc[Q + 4] = fmaf(fmaf(d, xv.w, fmaf(c, xv.z, fmaf(b, xv.y, a * xv.x))), scale<Q>(sb.y), acc[Q + 4]);
}
// acc[r] += scale[r] * sum over 4 inputs: one 16-byte piece (8 rows x 4 inputs), as kernels.cu's r8_core.
template <bool Plain>
__device__ __forceinline__ void piece(const uint4& w, const uint2& sb, float4 xv, float (&acc)[8]) {
    if (Plain) xv.x *= 0x1p-96f, xv.y *= 0x1p-96f, xv.z *= 0x1p-96f, xv.w *= 0x1p-96f;   // exact, back to the input
    word<0, Plain>(w.x, sb, xv, acc);
    word<1, Plain>(w.y, sb, xv, acc);
    word<2, Plain>(w.z, sb, xv, acc);
    word<3, Plain>(w.w, sb, xv, acc);
}

// Where a row group's weights lie in its matrix (K inputs).
struct Group {
    const uint4* n;
    const uint2* c;
};
template <int K>
__device__ __forceinline__ Group group_at(const uint8_t* nib, const uint8_t* scl, int g) {
    return {reinterpret_cast<const uint4*>(nib) + static_cast<size_t>(g) * (K / 4),
            reinterpret_cast<const uint2*>(scl) + static_cast<size_t>(g) * (K / 16)};
}

__device__ __forceinline__ float4 up(const float4& v) { return make_float4(v.x * kUp, v.y * kUp, v.z * kUp, v.w * kUp); }

// The next kernel's weights behind those it asks for itself, brought into the L2 by the warps of this one as they run out
// of weights of their own: the requests stand in the memory's queue right behind this kernel's last, for the 4-5 us
// until the next kernel has its inputs. Warp w of `warps` takes its share of the row groups.
struct Fetch {
    const Ahead& a;
    int w, warps, lane;
    __device__ __forceinline__ void operator()() const {
        for (int g = a.groups * w / warps, end = a.groups * (w + 1) / warps; g < end; ++g) {
            const uint8_t* p = lane < 16 ? a.nib + static_cast<size_t>(g) * a.k * 4 + 2048 * a.unit + 128 * lane
                                         : a.scl + static_cast<size_t>(g) * a.k / 2 + 256 * a.unit + 64 * (lane - 16);
            if (lane < 20) asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
        }
    }
};

// The waiting tokens' inputs to the state step of head h in shared memory (ends with a barrier).
struct Waiting {
    float4 x[kStepWait][kMHeadDim / 4], b[kStepWait][kMState / 4];
    float dt[kStepWait], da[kStepWait];
};
static_assert((kStepLog & (kStepLog - 1)) == 0);
__device__ __forceinline__ const float* log_row(const float* log, int at) {
    return log + static_cast<size_t>(at & (kStepLog - 1)) * kStepLogRow;
}
// xbc(j), dt(j): the j-th waiting token's row and its dt row's value for the head.
template <class Xbc, class Dt>
__device__ __forceinline__ void stage_waiting(const Xbc& xbc, const Dt& dt, int n, int h, float bias, float a, Waiting& w) {
    constexpr int kX = kMHeadDim / 4, kP = kX + kMState / 4;
    const int t = threadIdx.x, g = h / (kMHeads / kMGroups);
#pragma unroll
    for (int i = 0; i < 2; ++i) {   // 8 x 48 pieces, 256 threads
        const int p = t + 256 * i, j = p / kP, q = p % kP;
        if (p >= n * kP) break;
        const float4* row = reinterpret_cast<const float4*>(xbc(j));
        if (q < kX) w.x[j][q] = row[h * kX + q];
        else w.b[j][q - kX] = row[(kMInner + g * kMState) / 4 + q - kX];
    }
    if (t < n) {
        w.dt[t] = softplus(dt(t) + bias);
        w.da[t] = expf(w.dt[t] * a);
    }
    __syncthreads();
}
__device__ __forceinline__ void stage_waiting(const float* log, int first, int n, int h, float bias, float a, Waiting& w) {
    stage_waiting([=](int j) { return log_row(log, first + j); }, [=](int j) { return log_row(log, first + j)[kMConv + h]; }, n, h,
                  bias, a, w);
}
// The conv's 3 inputs before the running step: the state's, moved on by the last step's `raw` rows (at: the channel's
// input in the first of them, `stride` floats from row to row).
__device__ __forceinline__ void conv_window(const float* st, const float* at, int raw, float (&s)[3], int stride = kMConv) {
#pragma unroll
    for (int j = 0; j < 3; ++j) s[j] = raw + j < 3 ? st[raw + j] : at[static_cast<size_t>(raw + j - 3) * stride];
}
// Eight dims x 4 states of a lane one token on.
__device__ __forceinline__ float4 advance(const float4& s, float da, float dx, const float4& b) {
    return make_float4(fmaf(s.x, da, dx * b.x), fmaf(s.y, da, dx * b.y), fmaf(s.z, da, dx * b.z), fmaf(s.w, da, dx * b.w));
}
__device__ __forceinline__ void replay(const Waiting& w, int n, int warp, int lane, float4 (&s)[8]) {
    for (int j = 0; j < n; ++j) {
        const float4 b = w.b[j][lane], x0 = w.x[j][2 * warp], x1 = w.x[j][2 * warp + 1];
        const float dt = w.dt[j], da = w.da[j];
        const float xp[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = advance(s[i], da, dt * xp[i], b);
    }
}

}  // namespace
}  // namespace fp4::nh
