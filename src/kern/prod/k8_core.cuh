// k8_core.cuh - K8 (k8.h) as a device building block for 1..32 activation rows: prod_core.cuh's K0 loop with int8
// weights. A warp streams one K-chain of a 16-row tile in 8-bit fragment order (half K0's bytes), decodes each byte
// exactly to bf16 in registers and runs K0's mma sequence (same k-slot permutation, same chains, same pairwise
// tree), so the raw f32 sums are K0's on the decoded weights bit for bit. The policy's store applies the row scale.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "src/kern/prod/prod_core.cuh"
#include "src/kern/prod/ptx.cuh"

namespace fp4::kern::k8core {

using prodcore::comp;
using prodcore::kMaxChains;
using prodcore::kMaxRows;
using prodcore::kMaxWarps;
using prodcore::sfor;

// Four excess-128 bytes (k ascending) -> two bf16x2 words, exactly: the byte goes into the mantissa of 2^23 (an f32
// 2^23 + u), minus 2^23 + 128 gives q = u - 128 exactly, and q (|q| <= 128) is exact in bf16.
__device__ __forceinline__ void dec4(uint32_t v, uint32_t& lo, uint32_t& hi) {
    constexpr float kOff = 8388736.0f;   // 2^23 + 128
    const float f0 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7540)) - kOff;
    const float f1 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7541)) - kOff;
    const float f2 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7542)) - kOff;
    const float f3 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7543)) - kOff;
    lo = ptx::pack_bf16(f0, f1);
    hi = ptx::pack_bf16(f2, f3);
}
// 16 bytes = 16 values k ascending -> the 8 bf16x2 words K0's lane holds for one row.
__device__ __forceinline__ void dec16(const uint4& v, uint32_t (&o)[8]) {
    dec4(v.x, o[0], o[1]);
    dec4(v.y, o[2], o[3]);
    dec4(v.z, o[4], o[5]);
    dec4(v.w, o[6], o[7]);
}

// W8A8 groups (kI8G, k8.h prod8g): one m16n8k32 s8 mma per 32-value group (exact s32 sum, |sum| <= 32 * 127 * 127
// < 2^19), float(sum) exact, then acc = fma(float(sum), 2^e, acc) (exact product, one rounding). s0, s1: the group's
// activation scales of columns 2 t and 2 t + 1. The tiles and the 1..32-row loop both call this. (k8_tests a8g: the
// conversion by I2F is ~3 % faster in the tiles than an accumulator input of 0x4B400000 and one FADD; sm_121 has no
// packed f32x2 instructions: ptxas splits them.)
__device__ __forceinline__ void mma_s8g(float (&acc)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], float s0,
                                       float s1) {
    int d[4];
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
    acc[0] = __fmaf_rn(__int2float_rn(d[0]), s0, acc[0]);
    acc[1] = __fmaf_rn(__int2float_rn(d[1]), s1, acc[1]);
    acc[2] = __fmaf_rn(__int2float_rn(d[2]), s0, acc[2]);
    acc[3] = __fmaf_rn(__int2float_rn(d[3]), s1, acc[3]);
}

// W8A8 groups: lane t holds 8-byte pairs 2 t, 2 t + 1 of a row's step (values 16 t .. 16 t + 15, the K8 load) and needs
// pairs t and 4 + t (values 8 t .. + 7 of both groups). Pair p = (p2 p1 p0) sits in lane (p2 p1) slot p0 and goes to
// lane (p1 p0) slot p2: two exchanges, each lane sends one slot and receives into the same slot (lane bit 0, then lane
// bit 1). Shuffles instead of 8-byte global loads (those cost +13 % per 1-row decode round). run() and the staged
// kernel (k8.cu stg8) both call it.
__device__ __forceinline__ uint4 g32_pairs(const uint4& v, int t) {
    uint32_t s0x = v.x, s0y = v.y, s1x = v.z, s1y = v.w;
    auto xchg = [&](bool hi, int m) {   // send and receive slot !hi (hi: this lane's bit)
        const uint32_t ox = hi ? s0x : s1x, oy = hi ? s0y : s1y;
        const uint32_t rx = __shfl_xor_sync(0xffffffffu, ox, m), ry = __shfl_xor_sync(0xffffffffu, oy, m);
        if (hi) s0x = rx, s0y = ry;
        else s1x = rx, s1y = ry;
    };
    xchg(t & 1, 1);
    xchg(t >> 1, 2);
    return make_uint4(s0x, s0y, s1x, s1y);
}

// A unit: G steps of one tile, 2 x 16 bytes per lane and step.
template <int G>
struct Unit {
    uint4 w[2 * G];
};

// The product loop, as prodcore::run. Policy P:
//   static constexpr bool kStaticWeights, void ready(), int items() const, int ncols(int) const,
//   const uint8_t* tile(int item) const     the tile's codes (K / 64 steps of 1,024 bytes)
//   const XT* xrow(int item, int col) const
//   void store(int item, int col, int r, float v_r, float v_r8) const   raw f32 sums (the scale is the policy's)
// W8A8 groups (policy with kG32, k8.h prod8g): XT = int8_t rows in group order (k8.h), const float* xscale(item, col)
// the row's group scales (or nullptr), f32 accumulation per chain (mma_s8g, groups ascending) and K0's tree, as the
// kI8G tiles. (The row form, int32 sums of int8 rows with one scale per row, was removed 2026-12-22.)
template <int NT, int G, class XT, int RB = kMaxWarps, class P>
__device__ __forceinline__ void run(P& pol, const int K, const int C, float* smem, int vblock = -1,
                                    int vgrid = -1) {
    constexpr bool G32 = [] {
        if constexpr (requires { P::kG32; }) return P::kG32;
        else return false;
    }();
    static_assert(G32 == std::is_same_v<XT, int8_t>, "int8 rows: the group form (kG32) only");
    static_assert(NT >= 1 && NT * 8 <= kMaxRows);
    static_assert(G == 2 || G == 4 || G == 8);
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int warp = threadIdx.x >> 5;
    const int R = static_cast<int>(blockDim.x >> 5) / C;
    const int gi = warp / C, chain = warp - gi * C;
    // vblock / vgrid: this CTA's place among the CTAs that share the items (default: the whole grid), so one launch
    // can run several products side by side (moe.cu start_kernel)
    const int group = (vblock < 0 ? static_cast<int>(blockIdx.x) : vblock) * R + gi,
              groups = (vgrid < 0 ? static_cast<int>(gridDim.x) : vgrid) * R;
    const int S = (K >> 6) / C, s0 = chain * S, U = S / G;

    ptx::pdl_trigger();
    if constexpr (!P::kStaticWeights) {
        ptx::pdl_wait();
        pol.ready();
    }
    const int items = pol.items();
    if (group >= items) return;
    const int total = ((items - 1 - group) / groups + 1) * U;

    auto load = [&](Unit<G>& u, const uint8_t* tw, int j) {
        const uint8_t* c = tw + (static_cast<size_t>(s0 + j * G) * 32 + lane) * 32;
#pragma unroll
        for (int jj = 0; jj < G; ++jj) {
            u.w[2 * jj] = ptx::ldw(c + 1024 * jj);
            u.w[2 * jj + 1] = ptx::ldw(c + 1024 * jj + 16);
        }
    };

    float d[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) d[n][i] = 0.f;
    const XT* xp[NT];
    const float* sp[G32 ? NT : 1][2];   // G32: the group scales of columns 8 nt + 2 t, + 1
    int ncol = 0;

    auto pairs = [&](const uint4& v) { return g32_pairs(v, t); };   // G32 (above)

    auto work = [&](const Unit<G>& u, int item, int j) {
        if (j == 0) {
            ncol = pol.ncols(item);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) xp[nt] = pol.xrow(item, 8 * nt + g);
            if constexpr (G32) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) sp[nt][0] = pol.xscale(item, 8 * nt + 2 * t), sp[nt][1] = pol.xscale(item, 8 * nt + 2 * t + 1);
            }
        }
        sfor<G>([&](auto J) {
            constexpr int jj = decltype(J)::value;
            const size_t k0 = static_cast<size_t>(s0 + j * G + jj) * 64;
            if constexpr (G32) {
                // as tile_core's kI8G: group i = mma i, A {row g lo, row g + 8 lo, row g hi, row g + 8 hi}, B the
                // words 2 i, 2 i + 1 of the lane's 16 bytes (group order)
                constexpr uint32_t kX = 0x80808080u;
                const uint4 ga = pairs(u.w[2 * jj]), gb = pairs(u.w[2 * jj + 1]);
                const uint32_t A0[4] = {ga.x ^ kX, gb.x ^ kX, ga.y ^ kX, gb.y ^ kX};
                const uint32_t A1[4] = {ga.z ^ kX, gb.z ^ kX, ga.w ^ kX, gb.w ^ kX};
                const size_t gs = k0 >> 5;   // the step's first group
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if (nt > 0 && 8 * nt >= ncol) break;
                    uint4 xv = make_uint4(0, 0, 0, 0);
                    if (xp[nt]) xv = *reinterpret_cast<const uint4*>(xp[nt] + k0 + 16 * t);
                    float2 sa = make_float2(0.f, 0.f), sb = make_float2(0.f, 0.f);
                    if (sp[nt][0]) sa = *reinterpret_cast<const float2*>(sp[nt][0] + gs);
                    if (sp[nt][1]) sb = *reinterpret_cast<const float2*>(sp[nt][1] + gs);
                    const uint32_t B0[2] = {xv.x, xv.y}, B1[2] = {xv.z, xv.w};
                    mma_s8g(d[nt], A0, B0, sa.x, sb.x);
                    mma_s8g(d[nt], A1, B1, sa.y, sb.y);
                }
            } else {
                // lane (g, t) holds K 16t..16t+15 of the step for rows g and g+8; mma i takes K 16t+4i..16t+4i+3 (K0)
                uint32_t wa[8], wb[8];
                dec16(u.w[2 * jj], wa);
                dec16(u.w[2 * jj + 1], wb);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if (nt > 0 && 8 * nt >= ncol) break;
                    uint32_t xw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    if (xp[nt]) {
                        prodcore::ldx8<prodcore::kBF16>(xp[nt] + k0 + 16 * t, xw);
                        prodcore::ldx8<prodcore::kBF16>(xp[nt] + k0 + 16 * t + 8, xw + 4);
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t A[4] = {wa[2 * i], wb[2 * i], wa[2 * i + 1], wb[2 * i + 1]};
                        const uint32_t B[2] = {xw[2 * i], xw[2 * i + 1]};
                        ptx::mma_bf16(d[nt], A, B);
                    }
                }
            }
        });
    };

    // prodcore::run's finish: the C partial sums of a tile in the fixed pairwise tree ((c0 + c1) + (c2 + c3)) + ...
    auto finish = [&](int item, int k) {
        if (RB == 0 || C == 1) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int p = 0; p < 2; ++p) pol.store(item, 8 * nt + 2 * t + p, g, d[nt][p], d[nt][p + 2]);
        } else {
            constexpr int E = NT * 4;
            float* pb = smem + static_cast<size_t>((gi * 2 + (k & 1)) * C) * E * 32;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) pb[(chain * E + nt * 4 + i) * 32 + lane] = d[nt][i];
            prodcore::group_bar<RB>(gi, C * 32);
            for (int q = chain; q < 2 * NT; q += C) {
                const int e0 = (q >> 1) * 4 + (q & 1);
                float a[kMaxChains], b[kMaxChains];
#pragma unroll
                for (int c = 0; c < kMaxChains; ++c) {
                    a[c] = c < C ? pb[(c * E + e0) * 32 + lane] : 0.f;
                    b[c] = c < C ? pb[(c * E + e0 + 2) * 32 + lane] : 0.f;
                }
#pragma unroll
                for (int s = 1; s < kMaxChains; s *= 2)
#pragma unroll
                    for (int i = 0; i + s < kMaxChains; i += 2 * s)
                        if (i + s < C) {
                            a[i] += a[i + s];
                            b[i] += b[i + s];
                        }
                pol.store(item, 8 * (q >> 1) + 2 * t + (q & 1), g, a[0], b[0]);
            }
        }
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) d[n][i] = 0.f;
    };

    Unit<G> A, B;
    int ka = 0, ja = 0, kb = 0, jb = 0;
    const uint8_t* tra = pol.tile(group);
    const uint8_t* trb = tra;
    load(A, tra, 0);
    bool waited = !P::kStaticWeights;
    for (int u = 0;;) {
        const bool more = u + 1 < total;
        if (more) {
            kb = ka, jb = ja + 1, trb = tra;
            if (jb == U) jb = 0, ++kb, trb = pol.tile(group + kb * groups);
            load(B, trb, jb);
        }
        if (!waited) {
            ptx::pdl_wait();
            pol.ready();
            waited = true;
        }
        if (!FP4_PROBE(::fp4::gpu::probe::kNoMath)) work(A, group + ka * groups, ja);
        if (ja == U - 1) finish(group + ka * groups, ka);
        if (!more) break;
        ++u;
        const bool more2 = u + 1 < total;
        if (more2) {
            ka = kb, ja = jb + 1, tra = trb;
            if (ja == U) ja = 0, ++ka, tra = pol.tile(group + ka * groups);
            load(A, tra, ja);
        }
        if (!FP4_PROBE(::fp4::gpu::probe::kNoMath)) work(B, group + kb * groups, jb);
        if (jb == U - 1) finish(group + kb * groups, kb);
        if (!more2) break;
        ++u;
    }
}

}  // namespace fp4::kern::k8core
