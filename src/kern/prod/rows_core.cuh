// rows_core.cuh - NVFP4 products of 9..128 f16 activation rows with the bits of prod() for each row alone (the matrix's
// K-plan chains, the same mma fragments in ascending k, the pairwise chain tree, weight_scale_2 last), the rows passing
// through shared memory once per CTA and K step, where prod() and the prod_rows tiles let every warp (tile) read them
// from L2 again (src/kern/draft README "Many-row products"). Moved here from src/kern/draft/rows.cu (2026-12-22, lever
// 18) so that the head's screen (head2.cu) runs it too; an epilogue policy says where the sums go.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "src/kern/prod/prod_core.cuh"
#include "src/kern/prod/ptx.cuh"

namespace fp4::kern::rowscore {
// Internal linkage: every .cu that includes this compiles its own kernels (the build has no relocatable device code).
namespace {

constexpr int kWarps = 8, kThreads = 32 * kWarps;

struct Args {
    const uint8_t* w;   // codes, fragment order
    const uint8_t* s;   // scales
    float scale2;
    int M, K, C;
    const uint16_t* x;   // f16 rows
    int ldx;
    float* y;
    int ldy;
    int ncap;
    const int* n_live;
    float* part;   // one-chain form with C > 1: partial sums [job][warp][NT * 4][32 lanes]
    int* ctr;      // one-chain form with C > 1: one counter per tile group, 0 between calls
};

__device__ __forceinline__ void cp_async16(void* smem, const void* g) {
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

// Bytes of one activation row in one stage of SS steps (64 f16 each): 16 bytes of padding put the 8 rows of an n8
// tile into 8 different 16-byte bank groups, so a lane's two 16-byte B loads are conflict-free (4 wavefronts per warp).
template <int SS>
__host__ __device__ constexpr int row_bytes() { return SS * 128 + 16; }
template <int NT, int SS>
__host__ __device__ constexpr int stage_bytes() { return NT * 8 * row_bytes<SS>(); }
template <int NT, int SS, int NS>
__host__ __device__ constexpr int smem_bytes() { return NS * stage_bytes<NT, SS>(); }

// The plain epilogue: y[col][row] = sum * weight_scale_2 for the live columns. Every thread of the CTA calls an
// epilogue (an epilogue may hold a CTA barrier); `has` is false for a warp past the matrix's last tile.
struct StoreY {
    template <int NT>
    __device__ __forceinline__ void operator()(const Args& a, int tile, bool has, int g, int t, int n,
                                               const float (&d)[NT][4]) const {
        if (!has) return;
        float* yt = a.y + tile * 16 + g;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = 8 * nt + 2 * t + p;
                if (col < n) {
                    yt[static_cast<size_t>(col) * a.ldy] = d[nt][p] * a.scale2;
                    yt[static_cast<size_t>(col) * a.ldy + 8] = d[nt][p + 2] * a.scale2;
                }
            }
    }
};

// NS stages of SS steps each in flight (one CTA barrier per stage).
// TC = 0, the one-chain form: a CTA of 8 warps takes one K-chain of 8 tiles (one tile per warp); its job is (tile
// group, chain), so grid = groups x C. C > 1: each warp writes its chain's partial sums, `atomicAdd` on the group's
// counter, and the CTA that finishes a group's last chain adds them in the tree and resets the counter.
// TC = C (2 or 4), all chains in the warp (lever 18, 33..64 rows): a CTA takes 8 tiles over the whole K, each warp runs
// the C chains of its tile one after the other (steps c S .. c S + S - 1 ascending, each from 0) and pushes each
// chain's sum into the pairwise tree in registers: no partial sums in memory, no counters, grid = groups. The rows of
// every K step pass through shared memory once per CTA either way.
// 0 < TC < C (partial(): 4 of 8 chains; lever 18b): a CTA takes TC consecutive chains of its 8 tiles as above (their
// part of the tree in registers), P = C / TC CTAs per group write partial sums, and the last of them adds those in the
// rest of the tree: the tree's lower levels in registers, TC times fewer partial sums than the one-chain form.
template <int NT, int SS, int NS, int TC, class E>
__global__ void __launch_bounds__(kThreads) kernel(const Args a, const E epi) {
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ int last;
    constexpr int RB = row_bytes<SS>(), STAGE = stage_bytes<NT, SS>();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    constexpr int TN = TC > 0 ? TC : 1;               // chains per CTA
    const int C = a.C, P = C / TN, job = blockIdx.x, grp = job / P, c = job - grp * P;   // P CTAs per tile group
    const int tile = grp * kWarps + warp;
    const bool has = tile < (a.M >> 4);
    const int S = (a.K >> 6) / C, s0 = c * TN * S;   // steps of a chain; first step of this CTA's work
    const int W = TN * S;                            // steps this CTA runs
    const int U = W >> 2, stages = W / SS, UC = S >> 2;
    const uint8_t* wc = a.w + static_cast<size_t>(has ? tile : 0) * (a.K >> 6) * 512 + static_cast<size_t>(lane) * 16;
    const uint8_t* wsc = a.s + static_cast<size_t>(has ? tile : 0) * (a.K >> 8) * 256 + static_cast<size_t>(g * 2 + (t >> 1)) * 16;

    ptx::pdl_trigger();
    // A unit: the codes of 4 steps (one 16-byte word per lane and step) and their scale word (prod_core's Unit<.., 4>).
    uint4 ua[5], ub[5];
    auto load = [&](uint4 (&u)[5], int k) {
        const int s = s0 + 4 * k;
#pragma unroll
        for (int j = 0; j < 4; ++j) u[j] = ptx::ldw(wc + static_cast<size_t>(s + j) * 512);
        u[4] = ptx::ldw(wsc + static_cast<size_t>(s >> 2) * 256);
    };
    if (has) {   // static weights: the first two units before the wait
        load(ua, 0);
        if (U > 1) load(ub, 1);
    }
    ptx::pdl_wait();
    const int n = a.n_live ? min(a.ncap, *a.n_live) : a.ncap;

    // Stage st: steps SS st .. SS st + SS - 1 of this CTA's work, rows 0..n-1, into buffer st % NS.
    auto stage = [&](int st) {
        if (st < stages) {
            uint8_t* dst = sm + (st % NS) * STAGE;
            constexpr int per = SS * 8;   // 16-byte pieces per row
            const uint16_t* src = a.x + static_cast<size_t>(s0 + SS * st) * 64;
            for (int i = tid; i < n * per; i += kThreads) {
                const int r = i / per, p = i - r * per;
                cp_async16(dst + r * RB + p * 16, src + static_cast<size_t>(r) * a.ldx + p * 8);
            }
        }
        cp_commit();
    };
#pragma unroll
    for (int i = 0; i < NS - 1; ++i) stage(i);

    float d[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.f;

    // The 4 steps of unit k: decode as prod_core (lane (g, t): rows g / g + 8, values 8t.. and 32 + 8t.. of the step,
    // scale word {g blk t/2, g blk 2+t/2, g+8 blk t/2, g+8 blk 2+t/2}), B words from the stage, the same 4 mma.
    auto unit = [&](const uint4 (&u)[5], int k) {
        prodcore::sfor<4>([&](auto J) {
            constexpr int jj = decltype(J)::value;
            const int step = 4 * k + jj;
            if (jj % SS == 0) {   // a new stage: wait for it, then refill the buffer everyone has finished with
                cp_wait<NS - 2>();
                __syncthreads();
                stage(step / SS + NS - 1);
            }
            if (!has) return;
            const uint8_t* xs = sm + ((step / SS) % NS) * STAGE + (jj % SS) * 128 + 16 * t;
            const uint32_t s4 = prodcore::comp<jj>(u[4]);
            const uint32_t c01 = ptx::e4m3x2_to_f16x2(s4), c23 = ptx::e4m3x2_to_f16x2(s4 >> 16);
            const uint32_t sc[4] = {__byte_perm(c01, 0, 0x1010), __byte_perm(c23, 0, 0x1010), __byte_perm(c01, 0, 0x3232),
                                    __byte_perm(c23, 0, 0x3232)};
            const uint32_t wv[4] = {u[jj].x, u[jj].y, u[jj].z, u[jj].w};
            uint32_t h[4][4];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int p = 0; p < 4; ++p) h[r][p] = ptx::hmul2(ptx::e2m1x2_to_f16x2(wv[r] >> (8 * p)), sc[r]);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if (nt > 0 && 8 * nt >= n) break;
                const uint8_t* xr = xs + (8 * nt + g) * RB;
                const uint4 b0 = *reinterpret_cast<const uint4*>(xr), b1 = *reinterpret_cast<const uint4*>(xr + 64);
                const uint32_t xb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int wr = i < 2 ? 0 : 2, p = 2 * (i & 1);
                    const uint32_t A[4] = {h[wr][p], h[wr + 1][p], h[wr][p + 1], h[wr + 1][p + 1]};
                    const uint32_t Bv[2] = {xb[2 * i], xb[2 * i + 1]};
                    ptx::mma_f16(d[nt], A, Bv);
                }
            }
        });
    };

    // TC: chain `ch` ended with unit k; its sum d goes into prod_core's tree ((v0 + v1) + (v2 + v3)), d starts again
    // from 0. The adds are the tree's own (f32 adds are commutative, so only the grouping matters).
    [[maybe_unused]] float l0[NT][4], l1[NT][4];
    auto chain_end = [&](int k) {
        if constexpr (TC > 0) {
            if ((k + 1) % UC) return;
            const int ch = (k + 1) / UC - 1;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float& v = d[nt][i];
                    if constexpr (TC == 2) {
                        if (ch == 0) l0[nt][i] = v, v = 0.f;
                        else v = l0[nt][i] + v;
                    } else {
                        static_assert(TC == 4);
                        if (ch == 0) l0[nt][i] = v, v = 0.f;
                        else if (ch == 1) l0[nt][i] += v, v = 0.f;
                        else if (ch == 2) l1[nt][i] = v, v = 0.f;
                        else v = l0[nt][i] + (l1[nt][i] + v);
                    }
                }
        }
    };
    for (int k = 0; k < U; k += 2) {
        unit(ua, k);
        chain_end(k);
        if (has && k + 2 < U) load(ua, k + 2);
        if (k + 1 >= U) break;
        unit(ub, k + 1);
        chain_end(k + 1);
        if (has && k + 3 < U) load(ub, k + 3);
    }

    if (P == 1) {
        epi(a, tile, has, g, t, n, d);
        return;
    }
    // Partial sums of this CTA's chains; the last CTA of the group to finish adds them in prod_core's tree (its upper
    // levels when TC > 0: chain sums c TC .. c TC + TC - 1 are already added).
    {
        float* pj = a.part + (static_cast<size_t>(job) * kWarps + warp) * (NT * 4 * 32) + lane;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) pj[(nt * 4 + i) * 32] = d[nt][i];
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(a.ctr + grp, 1) == P - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (has) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            if (nt > 0 && 8 * nt >= n) break;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v[prodcore::kMaxChains];
#pragma unroll
                for (int cc = 0; cc < prodcore::kMaxChains; ++cc)
                    v[cc] = cc < P ? __ldcg(a.part + ((static_cast<size_t>(grp) * P + cc) * kWarps + warp) * (NT * 4 * 32) +
                                            (nt * 4 + i) * 32 + lane)
                                   : 0.f;
#pragma unroll
                for (int s = 1; s < prodcore::kMaxChains; s *= 2)
#pragma unroll
                    for (int q = 0; q + s < prodcore::kMaxChains; q += 2 * s)
                        if (q + s < P) v[q] += v[q + s];
                d[nt][i] = v[0];
            }
        }
    }
    epi(a, tile, has, g, t, n, d);
    if (tid == 0) a.ctr[grp] = 0;
}

template <int NT, int SS, int NS, int TC, class E>
cudaError_t go(const Args& a, const E& epi, cudaStream_t st, bool pdl) {
    static bool attr = false;
    if (!attr) {
        const cudaError_t e = cudaFuncSetAttribute(kernel<NT, SS, NS, TC, E>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   smem_bytes<NT, SS, NS>());
        if (e != cudaSuccess) return e;
        attr = true;
    }
    const int groups = ((a.M >> 4) + kWarps - 1) / kWarps;
    return prodcore::launch(kernel<NT, SS, NS, TC, E>, groups * (a.C / (TC > 0 ? TC : 1)), kThreads, smem_bytes<NT, SS, NS>(),
                            st, pdl, a, epi);
}

// Stages (kern_draft_tests rowspeed, 2026-12-08): 3 stages of 2 K steps up to 56 rows (<= 46 KB: 2 CTAs per SM),
// 2 stages at 64 rows (3 would take 52 KB and 1 CTA per SM: 64-row products 15-30 % slower), 3 of 1 step above.
// Tried at 16..64 rows: 2 stages of 4 steps, 4 of 1, 3 of 1 and 3 of 4 - none faster.
// The all-chains form holds 164-215 registers per thread (1 CTA per SM, no second CTA to run while one waits for its
// rows): 4 stages of 2 steps, two in flight while the third is multiplied.
template <int NT, int TC, class E>
cudaError_t go_nt(const Args& a, const E& epi, cudaStream_t st, bool pdl) {
    if constexpr (TC > 0) return go<NT, 2, 4, TC>(a, epi, st, pdl);
    else if constexpr (NT <= 7) return go<NT, 2, 3, TC>(a, epi, st, pdl);
    else if constexpr (NT == 8) return go<NT, 2, 2, TC>(a, epi, st, pdl);
    else return go<NT, 1, 3, TC>(a, epi, st, pdl);
}

// The one-chain form of the product for any NT (16 slots of the drafter: up to 128 rows).
template <class E>
cudaError_t chains(const Args& a, const E& epi, cudaStream_t st, bool pdl) {
    switch ((a.ncap + 7) / 8) {
    case 1: return go_nt<1, 0>(a, epi, st, pdl);
    case 2: return go_nt<2, 0>(a, epi, st, pdl);
    case 3: return go_nt<3, 0>(a, epi, st, pdl);
    case 4: return go_nt<4, 0>(a, epi, st, pdl);
    case 5: return go_nt<5, 0>(a, epi, st, pdl);
    case 6: return go_nt<6, 0>(a, epi, st, pdl);
    case 7: return go_nt<7, 0>(a, epi, st, pdl);
    case 8: return go_nt<8, 0>(a, epi, st, pdl);
    case 9: case 10: case 11: case 12: return go_nt<12, 0>(a, epi, st, pdl);
    default: return go_nt<16, 0>(a, epi, st, pdl);
    }
}

template <int NT, class E>
cudaError_t tree_nt(const Args& a, const E& epi, cudaStream_t st, bool pdl) {
    return a.C == 2 ? go_nt<NT, 2>(a, epi, st, pdl) : go_nt<NT, 4>(a, epi, st, pdl);
}

// The all-chains form (TC = C = 2 or 4), 33..64 rows.
template <class E>
cudaError_t tree(const Args& a, const E& epi, cudaStream_t st, bool pdl) {
    if (a.C != 2 && a.C != 4) return cudaErrorInvalidValue;
    switch ((a.ncap + 7) / 8) {
    case 5: return tree_nt<5>(a, epi, st, pdl);
    case 6: return tree_nt<6>(a, epi, st, pdl);
    case 7: return tree_nt<7>(a, epi, st, pdl);
    case 8: return tree_nt<8>(a, epi, st, pdl);
    default: return cudaErrorInvalidValue;
    }
}

// The partial tree (lever 18b): 4 of a C = 8 matrix's chains per CTA, 2 CTAs per group and partial sums, at 33..64
// rows with the all-chains form's stages (4 of 2 K steps). kern_draft_tests rowspeed (L2-resident weights, 64 rows):
// o 21.2 against 23.2 us one chain per CTA, q|k|v 22.9 against 26.1; 2 chains per CTA, or the one-chain stages, were
// slower; kp (K = 2048, 512 rows: 4 groups) and down (K = 6144) lose with it (18.4 / 45.8 against 10.9 / 39.3).
template <class E>
cudaError_t partial(const Args& a, const E& epi, cudaStream_t st, bool pdl) {
    if (a.C != 8 || a.ncap <= 32 || a.ncap > 64) return cudaErrorInvalidValue;
    switch ((a.ncap + 7) / 8) {
    case 5: return go<5, 2, 4, 4>(a, epi, st, pdl);
    case 6: return go<6, 2, 4, 4>(a, epi, st, pdl);
    case 7: return go<7, 2, 4, 4>(a, epi, st, pdl);
    default: return go<8, 2, 4, 4>(a, epi, st, pdl);
    }
}

}  // namespace
}  // namespace fp4::kern::rowscore
