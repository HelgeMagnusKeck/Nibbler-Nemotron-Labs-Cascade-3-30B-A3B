// prod_core.cuh - the canonical product of design A1 as a device building block, for every kernel that multiplies
// weights with 1..32 activation rows: one warp streams one K-chain of a 16-row weight tile with the lab/stream
// loads and mma, the chains of a tile meet in a fixed tree inside the CTA, and a policy object says where tiles,
// input rows and outputs are (dense matrices in prod.cu, gathered experts in moe, the head). README.md has the rules.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>
#include <utility>

#include "src/kern/prod/ptx.cuh"
#include "src/kern/prod/sc5.h"

namespace fp4::kern::prodcore {

constexpr int kBF16 = 0;    // K0: BF16 weights as shipped x BF16-rounded activations
constexpr int kNVFP4 = 1;   // K3: NVFP4 weights in fragment order, decoded to f16 x f16-rounded activations
constexpr int kInt8 = 2;    // K8 (k8.h): int8 rows in 8-bit fragment order, decoded to bf16 x BF16-rounded activations
                            // (tile_core.cuh only; the 1..32-row loop is k8_core.cuh)
constexpr int kI8G = 4;     // K8 W8A8 with a power-of-two scale per 32 activation values (k8.h prod8g): one int8 mma
                            // per group (exact s32 sum), float(sum) 2^e added into an f32 accumulator in k order
                            // (3 was kI8A8, the W8A8 row form, removed 2026-12-22)
constexpr int kMaxRows = 32;    // activation rows per product: 4 n8 tiles of the mma
constexpr int kMaxChains = 8;   // K-chains per tile
constexpr int kMaxWarps = 8;    // per CTA (__launch_bounds__(256))

// Where one 16-row tile's weights are. BF16: w = row 0 of the tile, row stride 2 K bytes, `rows` valid rows (the
// last tile of a matrix with M % 16 != 0 has fewer; the others are never read). NVFP4: w = the tile's codes
// (K/64 steps of 512 bytes), s = its scales (K/256 blocks of 256 bytes), see README "NVFP4 fragment order". With a
// policy's kSc5 (sc5.h, the routed experts' scale codes): s = the tile's coded scales, o = the matrix's escape table.
struct TileRef {
    const uint8_t* w;
    const uint8_t* s;
    int rows;
    const uint8_t* o = nullptr;
};

__device__ __forceinline__ TileRef tile_bf16(const void* w, int M, int K, int tile) {
    const int r0 = tile * 16;
    return {static_cast<const uint8_t*>(w) + static_cast<size_t>(r0) * K * 2, nullptr, M - r0 < 16 ? M - r0 : 16};
}
__device__ __forceinline__ TileRef tile_nvfp4(const void* codes, const void* scales, int K, int tile) {
    return {static_cast<const uint8_t*>(codes) + static_cast<size_t>(tile) * (K >> 6) * 512,
            static_cast<const uint8_t*>(scales) + static_cast<size_t>(tile) * (K >> 8) * 256, 16};
}

// Policies with kSc5 keep the NVFP4 scales as sc5 codes (TileRef).
template <class P>
__host__ __device__ constexpr bool policy_sc5() {
    if constexpr (requires { P::kSc5; }) return P::kSc5;
    else return false;
}

// A unit is what one warp loads at once: G steps (64 values of K each) of one tile, for its rows g and g+8.
template <int FMT, int G>
struct Unit {
    static constexpr int NW = FMT == kBF16 ? 4 * G : G + G / 4;
    uint4 w[NW];
};

template <int I>
__device__ __forceinline__ uint32_t comp(const uint4& v) {
    if constexpr (I == 0) return v.x;
    else if constexpr (I == 1) return v.y;
    else if constexpr (I == 2) return v.z;
    else return v.w;
}

template <int N, class F>
__device__ __forceinline__ void sfor(F&& f) {
    [&]<int... J>(std::integer_sequence<int, J...>) { (f(std::integral_constant<int, J>{}), ...); }(
        std::make_integer_sequence<int, N>{});
}

// 8 consecutive activations at p as 4 words for the mma B operand (lower K in the low half), rounded to nearest:
// f32 rows are rounded here (bf16 for K0, f16 for K3); 16-bit rows (XT = uint16_t) arrive already rounded.
template <int FMT, class XT>
__device__ __forceinline__ void ldx8(const XT* p, uint32_t* o) {
    if constexpr (sizeof(XT) == 4) {
        const float4 a = __ldg(reinterpret_cast<const float4*>(p)), b = __ldg(reinterpret_cast<const float4*>(p) + 1);
        if constexpr (FMT == kBF16) {
            o[0] = ptx::pack_bf16(a.x, a.y), o[1] = ptx::pack_bf16(a.z, a.w);
            o[2] = ptx::pack_bf16(b.x, b.y), o[3] = ptx::pack_bf16(b.z, b.w);
        } else {
            o[0] = ptx::pack_f16(a.x, a.y), o[1] = ptx::pack_f16(a.z, a.w);
            o[2] = ptx::pack_f16(b.x, b.y), o[3] = ptx::pack_f16(b.z, b.w);
        }
    } else {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
        o[0] = v.x, o[1] = v.y, o[2] = v.z, o[3] = v.w;
    }
}

// Bytes of shared memory run() needs per CTA: two result buffers per group of C warps (C > 1 only).
__host__ __device__ constexpr int smem_bytes(int nt, int chains, int warps) {
    return chains > 1 ? 2 * warps * nt * 4 * 32 * 4 : 0;
}

// Barrier of group gi (C warps). RB = the most groups a CTA of the kernel has: below kMaxWarps the ids are
// constants 1..RB, so the kernel reserves RB + 1 barriers and several CTAs fit on an SM (ptx::bar_sync_c; the SM
// has 24: 2 barriers allow 12 CTAs, 3 8, 5 4, 9 2; README "Barriers"); RB = kMaxWarps keeps the id in a register
// (all 16 barriers: one CTA per SM). RB = 0: the kernel runs only C = 1 (no chain sum, no barrier at all).
template <int RB>
__device__ __forceinline__ void group_bar(int gi, int threads) {
    if constexpr (RB == 0) {
        (void)gi, (void)threads;
    } else if constexpr (RB >= kMaxWarps) {
        ptx::bar_sync(1 + gi, threads);
    } else {
        sfor<RB>([&](auto I) {
            if (gi == decltype(I)::value) ptx::bar_sync_c<1 + decltype(I)::value>(threads);
        });
    }
}

// The RB a launch of `groups` groups of `chains` warps needs (dispatched by with_rb): 0 for one chain, else the
// groups rounded up to 1, 2 or 4 (chains >= 2 leaves at most 4 groups in 8 warps); one_per_sm: kMaxWarps, the
// register id, which keeps the kernel alone on its SM (where that measured faster, prod.cu / k8.cu).
__host__ __device__ constexpr int rb_for(int chains, int groups, bool one_per_sm = false) {
    return one_per_sm ? kMaxWarps : chains == 1 ? 0 : groups <= 1 ? 1 : groups <= 2 ? 2 : 4;
}
template <class F>
cudaError_t with_rb(int chains, int groups, bool one_per_sm, F&& f) {
    switch (rb_for(chains, groups, one_per_sm)) {
    case 0: return f(std::integral_constant<int, 0>{});
    case 1: return f(std::integral_constant<int, 1>{});
    case 2: return f(std::integral_constant<int, 2>{});
    case 4: return f(std::integral_constant<int, 4>{});
    default: return f(std::integral_constant<int, kMaxWarps>{});
    }
}

// The product loop. Called by every thread of a CTA of C * R warps (R groups of C warps); `smem` holds
// smem_bytes(NT, C, C * R) bytes. Group i of block b takes tiles item = b R + i, + gridDim.x R, ...; warp c of a
// group computes K-chain c (steps c S .. c S + S - 1, S = K / 64 / C) of each tile, in ascending k inside the mma
// accumulator. The C partial sums of a tile are added in a fixed pairwise tree, ((c0 + c1) + (c2 + c3)) + ...,
// so a column's bits depend on the matrix and C only: never on NT, G, R, the grid or the other columns (A1).
//
// Policy P (see prod.cu Dense, moe.cu):
//   static constexpr bool kStaticWeights    items() and tile() may be called before the previous kernel ends
//   void ready()                            called once after pdl_wait(): read per-step values (row counts ...)
//   int items() const                       number of tiles
//   TileRef tile(int item) const
//   static constexpr bool kSc5              (optional) NVFP4 scales as sc5 codes: TileRef s / o = sc5.h's tile, ovf
//   int ncols(int item) const               columns 0..ncols-1 may have rows; n8 tiles beyond are skipped
//   const XT* xrow(int item, int col) const input row of column col (64-byte aligned K run), nullptr = no row
//   void store(int item, int col, int r, float v_r, float v_r8) const
//                                           raw f32 sums of tile rows r and r + 8 (r = 0..7) for column col;
//                                           called for every col < 8 NT, also for columns without a row
template <int FMT, int NT, int G, class XT, int RB = kMaxWarps, class P>
__device__ __forceinline__ void run(P& pol, const int K, const int C, float* smem, int vblock = -1,
                                    int vgrid = -1) {
    static_assert(NT >= 1 && NT * 8 <= kMaxRows);
    static_assert(FMT == kBF16 ? (G == 1 || G == 2) : (G == 4 || G == 8));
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
    constexpr bool SC5 = FMT == kNVFP4 && policy_sc5<P>();

    auto load = [&](Unit<FMT, G>& u, const TileRef& tr, int j) {
        const int s = s0 + j * G;
        if constexpr (FMT == kBF16) {
            const size_t rs = static_cast<size_t>(K) * 2;
            const uint8_t* ra = tr.w + g * rs + static_cast<size_t>(s) * 128 + 32 * t;
            const uint8_t* rb = ra + 8 * rs;
            const bool oa = g < tr.rows, ob = g + 8 < tr.rows;
            const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int jj = 0; jj < G; ++jj) {
                u.w[4 * jj] = oa ? ptx::ldw(ra + 128 * jj) : z;
                u.w[4 * jj + 1] = oa ? ptx::ldw(ra + 128 * jj + 16) : z;
                u.w[4 * jj + 2] = ob ? ptx::ldw(rb + 128 * jj) : z;
                u.w[4 * jj + 3] = ob ? ptx::ldw(rb + 128 * jj + 16) : z;
            }
        } else {
            const uint8_t* c = tr.w + (static_cast<size_t>(s) * 32 + lane) * 16;
#pragma unroll
            for (int jj = 0; jj < G; ++jj) u.w[jj] = ptx::ldw(c + 512 * jj);
            if constexpr (SC5) {   // the coded quads; expanded in work(), once they have arrived
#pragma unroll
                for (int h = 0; h < G / 4; ++h) u.w[G + h] = sc5::load(tr.s, K, (s >> 2) + h, g, t);
            } else {
                const uint8_t* sc = tr.s + (static_cast<size_t>(s >> 2) * 16 + g * 2 + (t >> 1)) * 16;
#pragma unroll
                for (int h = 0; h < G / 4; ++h) u.w[G + h] = ptx::ldw(sc + 256 * h);
            }
        }
    };

    float d[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) d[n][i] = 0.f;
    const XT* xp[NT];
    int ncol = 0;   // live columns of the current tile (warp-uniform)

    // The quads' K3 scale words of unit u: as loaded, or decoded from their sc5 codes. An escaped tile (warp-uniform,
    // rare) loads its raw words here, a dependent load; the next unit of the same tile (nxt, in flight) is reloaded raw
    // at once (nraw), so a tile waits once per two units (the experts' K-plans give U <= 2: once). The common path
    // reads no extra byte.
    bool nraw = false;
    auto scales = [&](const Unit<FMT, G>& u, Unit<FMT, G>& nxt, const TileRef& tr, int j,
                      uint4 (&sq)[FMT == kNVFP4 ? G / 4 : 1]) {
        const bool raw = nraw;
        nraw = false;
#pragma unroll
        for (int h = 0; h < G / 4; ++h) {
            const uint4 c = u.w[G + h];
            if (raw) {
                sq[h] = c;
            } else if (sc5::escaped(c)) {
                const int q = ((s0 + j * G) >> 2) + h;
                sq[h] = ptx::ldw(sc5::raw(tr.o, c, K, q, g, t));
                if (j + 1 < U) nxt.w[G + h] = ptx::ldw(sc5::raw(tr.o, c, K, q + G / 4, g, t)), nraw = true;
            } else {
                sq[h] = sc5::expand(c);
            }
        }
    };

    auto work = [&](const Unit<FMT, G>& u, Unit<FMT, G>& nxt, const TileRef& tr, int item, int j) {
        if (j == 0) {
            ncol = pol.ncols(item);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) xp[nt] = pol.xrow(item, 8 * nt + g);
        }
        uint4 sq[FMT == kNVFP4 ? G / 4 : 1];
        if constexpr (SC5) {
            scales(u, nxt, tr, j, sq);
        } else if constexpr (FMT == kNVFP4) {
#pragma unroll
            for (int h = 0; h < G / 4; ++h) sq[h] = u.w[G + h];
        }
        (void)tr, (void)nxt, (void)scales;
        sfor<G>([&](auto J) {
            constexpr int jj = decltype(J)::value;
            const size_t k0 = static_cast<size_t>(s0 + j * G + jj) * 64;
            if constexpr (FMT == kNVFP4) {
                // lane (g, t): a0/a1 = rows g/g+8, values 8t..8t+7 of the step (block t/2); a2/a3 = values
                // 32+8t..32+8t+7 (block 2+t/2). The scale word is {g blk t/2, g blk 2+t/2, g+8 blk t/2, g+8 blk 2+t/2}.
                const uint32_t s4 = comp<jj % 4>(sq[jj / 4]);
                const uint32_t c01 = ptx::e4m3x2_to_f16x2(s4), c23 = ptx::e4m3x2_to_f16x2(s4 >> 16);
                const uint32_t sc[4] = {__byte_perm(c01, 0, 0x1010), __byte_perm(c23, 0, 0x1010),
                                        __byte_perm(c01, 0, 0x3232), __byte_perm(c23, 0, 0x3232)};
                const uint32_t wv[4] = {u.w[jj].x, u.w[jj].y, u.w[jj].z, u.w[jj].w};
                uint32_t h[4][4];
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int p = 0; p < 4; ++p) h[r][p] = ptx::hmul2(ptx::e2m1x2_to_f16x2(wv[r] >> (8 * p)), sc[r]);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if (nt > 0 && 8 * nt >= ncol) break;
                    uint32_t xb[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    if (xp[nt]) {
                        ldx8<FMT>(xp[nt] + k0 + 8 * t, xb);
                        ldx8<FMT>(xp[nt] + k0 + 32 + 8 * t, xb + 4);
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int wr = i < 2 ? 0 : 2, p = 2 * (i & 1);
                        const uint32_t A[4] = {h[wr][p], h[wr + 1][p], h[wr][p + 1], h[wr + 1][p + 1]};
                        const uint32_t B[2] = {xb[2 * i], xb[2 * i + 1]};
                        ptx::mma_f16(d[nt], A, B);
                    }
                }
            } else {
                // lane (g, t) holds K 16t..16t+15 of the chunk for rows g and g+8; mma i takes K 16t+4i..16t+4i+3
                // of every t (A and B agree, so the sum is the plain dot product).
                const uint32_t wa[8] = {u.w[4 * jj].x,     u.w[4 * jj].y,     u.w[4 * jj].z,     u.w[4 * jj].w,
                                        u.w[4 * jj + 1].x, u.w[4 * jj + 1].y, u.w[4 * jj + 1].z, u.w[4 * jj + 1].w};
                const uint32_t wb[8] = {u.w[4 * jj + 2].x, u.w[4 * jj + 2].y, u.w[4 * jj + 2].z, u.w[4 * jj + 2].w,
                                        u.w[4 * jj + 3].x, u.w[4 * jj + 3].y, u.w[4 * jj + 3].z, u.w[4 * jj + 3].w};
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if (nt > 0 && 8 * nt >= ncol) break;
                    uint32_t xw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    if (xp[nt]) {
                        ldx8<FMT>(xp[nt] + k0 + 16 * t, xw);
                        ldx8<FMT>(xp[nt] + k0 + 16 * t + 8, xw + 4);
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
            group_bar<RB>(gi, C * 32);
            // Warp c finishes the (n-tile, column parity) pairs c, c + C, ...: the result needs no second barrier,
            // and the other parity's buffer is free again once every warp passed the next tile's barrier.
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

    // Two units in registers: the next unit's loads are in flight while the current one is computed. The first two
    // are issued before the wait when the weights do not depend on the previous kernel (lab/stream, lab/graph).
    Unit<FMT, G> A, B;
    int ka = 0, ja = 0, kb = 0, jb = 0;
    TileRef tra = pol.tile(group), trb = tra;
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
        if (!FP4_PROBE(::fp4::gpu::probe::kNoMath)) work(A, B, tra, group + ka * groups, ja);
        if (ja == U - 1) finish(group + ka * groups, ka);
        if (!more) break;
        ++u;
        const bool more2 = u + 1 < total;
        if (more2) {
            ka = kb, ja = jb + 1, tra = trb;
            if (ja == U) ja = 0, ++ka, tra = pol.tile(group + ka * groups);
            load(A, tra, ja);
        }
        if (!FP4_PROBE(::fp4::gpu::probe::kNoMath)) work(B, A, trb, group + kb * groups, jb);
        if (jb == U - 1) finish(group + kb * groups, kb);
        if (!more2) break;
        ++u;
    }
}

// Launches kernel<<<grid, block, smem, stream>>>(args...), with programmatic stream serialization when pdl (the
// kernel may start while the previous one runs; it must pdl_wait() before reading that kernel's output).
template <class K, class... A>
cudaError_t launch(K kernel, int grid, int block, size_t smem, cudaStream_t st, bool pdl, A... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(block);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cfg.attrs = pdl ? attr : nullptr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

}  // namespace fp4::kern::prodcore
