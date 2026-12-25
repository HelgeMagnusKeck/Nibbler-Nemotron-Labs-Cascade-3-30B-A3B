// k8.cu - K8 launches (k8.h): the 1..32-row product on k8_core.cuh, the many-row product (32-row slices, or the
// int8 tiles of tile_core.cuh: codes decoded to bf16 in shared memory, the row scale in the store), the expansion to
// bf16 (tests), and the load-time quantization of BF16 rows.
#include "src/kern/prod/k8.h"
#include "src/kern/prod/k8_core.cuh"
#include "src/kern/prod/q8g.cuh"
#include "src/kern/prod/prod_core.cuh"
#include "src/kern/prod/tile_core.cuh"

#include <algorithm>

namespace fp4::kern {
namespace {

template <class XT>
struct Dense8 {
    static constexpr bool kStaticWeights = true;
    const uint8_t* w;
    const float* scale;
    int M, K;
    const XT* x;
    int ldx;
    float* y;
    int ldy;
    const int* n_live;
    int n;      // ncap until ready()
    int row0;

    __device__ void ready() {
        if (n_live) n = max(0, min(n, *n_live - row0));
    }
    __device__ int items() const { return M >> 4; }
    __device__ int ncols(int) const { return n; }
    __device__ const uint8_t* tile(int i) const { return w + static_cast<size_t>(i) * (K >> 6) * 1024; }
    __device__ const XT* xrow(int, int col) const {
        return col < n ? x + static_cast<size_t>(row0 + col) * ldx : nullptr;
    }
    __device__ void store(int i, int col, int r, float a, float b) const {
        if (col >= n) return;
        float* yc = y + static_cast<size_t>(row0 + col) * ldy;
        const int row = i * 16 + r;
        yc[row] = a * scale[row];
        yc[row + 8] = b * scale[row + 8];
    }
};

// RB (prodcore::rb_for): constant barrier ids, 2 CTAs of 8 warps per SM (README "Barriers").
template <int NT, int G, class XT, int RB>
__global__ void __launch_bounds__(256) dense8_kernel(Dense8<XT> p, int chains) {
    extern __shared__ float sm[];
    k8core::run<NT, G, XT, RB>(p, p.K, chains, sm);
}

template <int NT, int G, class XT>
cudaError_t go(const K8Matrix& m, const void* x, int ldx, float* y, int ldy, int ncap, const int* n_live, cudaStream_t st,
               bool pdl, int row0, const Prod8Launch& L) {
    Dense8<XT> p{m.w, m.scale, m.M, m.K, static_cast<const XT*>(x), ldx, y, ldy, n_live, ncap, row0};
    const int warps = m.chains * L.groups, items = m.M / 16;
    const int grid = (items + L.groups - 1) / L.groups;
    return prodcore::with_rb(m.chains, L.groups, L.sm == 1, [&](auto rb) {
        return prodcore::launch(dense8_kernel<NT, G, XT, decltype(rb)::value>, grid, 32 * warps,
                                prodcore::smem_bytes(NT, m.chains, warps), st, pdl, p, m.chains);
    });
}

template <int NT, class XT>
cudaError_t go_g(const K8Matrix& m, const void* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
                 cudaStream_t st, bool pdl, int row0, const Prod8Launch& L) {
    if (L.G == 2) return go<NT, 2, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, row0, L);
    if (L.G == 8) return go<NT, 8, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, row0, L);
    return go<NT, 4, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, row0, L);
}

template <class XT>
cudaError_t go_nt(const K8Matrix& m, const void* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
                  cudaStream_t st, bool pdl, int row0, const Prod8Launch& L) {
    switch ((ncap + 7) / 8) {
    case 1: return go_g<1, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, row0, L);
    case 2: return go_g<2, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, row0, L);
    case 3: return go_g<3, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, row0, L);
    default: return go_g<4, XT>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, row0, L);
    }
}

// W8A8 groups, 1..32 rows: int8 rows in group order, the rows' group scales (kg = K / 32 per row), f32 sums per chain
// (k8_core.cuh G32); Dense8's store (times the row scale).
struct Dense8G : Dense8<int8_t> {
    static constexpr bool kG32 = true;
    const float* xs;
    int kg;
    __device__ const float* xscale(int, int col) const {
        return col < n ? xs + static_cast<size_t>(row0 + col) * kg : nullptr;
    }
};

template <int NT, int G, int RB>
__global__ void __launch_bounds__(256) dense8g_kernel(Dense8G p, int chains) {
    extern __shared__ float sm[];
    k8core::run<NT, G, int8_t, RB>(p, p.K, chains, sm);
}

template <int NT, int G>
cudaError_t go8g(const K8Matrix& m, const int8_t* q, int ldq, const float* xs, float* y, int ldy, int ncap,
                 const int* n_live, cudaStream_t st, bool pdl, int row0, const Prod8Launch& L) {
    Dense8G p{{m.w, m.scale, m.M, m.K, q, ldq, y, ldy, n_live, ncap, row0}, xs, m.K / 32};
    const int warps = m.chains * L.groups, items = m.M / 16;
    const int grid = (items + L.groups - 1) / L.groups;
    return prodcore::with_rb(m.chains, L.groups, L.sm == 1, [&](auto rb) {
        return prodcore::launch(dense8g_kernel<NT, G, decltype(rb)::value>, grid, 32 * warps,
                                prodcore::smem_bytes(NT, m.chains, warps), st, pdl, p, m.chains);
    });
}

template <int NT>
cudaError_t go8g_g(const K8Matrix& m, const int8_t* q, int ldq, const float* xs, float* y, int ldy, int ncap,
                   const int* n_live, cudaStream_t st, bool pdl, int row0, const Prod8Launch& L) {
    if (L.G == 2) return go8g<NT, 2>(m, q, ldq, xs, y, ldy, ncap, n_live, st, pdl, row0, L);
    if (L.G == 8) return go8g<NT, 8>(m, q, ldq, xs, y, ldy, ncap, n_live, st, pdl, row0, L);
    return go8g<NT, 4>(m, q, ldq, xs, y, ldy, ncap, n_live, st, pdl, row0, L);
}

// ---------------------------------------------------------------------------------------- W8A8 groups, staged rows
// 16..32 rows (lever 15, 2026-12-22). In the loop above every warp reads its chain's activation rows from L1/L2 again
// for each tile: at 32 rows a warp moves 2.25x its weight bytes in activations (64 KB of codes and 8 KB of group scales
// for the 32 KB of a 2048 x 4096 tile's chain). As prod.cu's stg does for NVFP4: a CTA = 8 warps on 8 tiles of ONE
// chain c, the C CTAs of a group of 8 tiles a thread-block cluster (CTA rank = chain). Each CTA copies its chain's
// slice of the rows (codes and group scales) into shared memory once (cp.async, 4 commit groups, the scales with the
// first) and runs persistently over tile groups j, j + clusters, ..; per group the chain sums meet over the cluster's
// shared memory in run()'s pairwise tree, then times the row scale. Same mma, same groups in the same order per chain,
// same tree: the bits of the loop (k8_tests stg).
namespace stg8 {

constexpr int kW = 8;   // warps (tiles) per CTA

struct Args {
    const uint8_t* w;
    const float* scale;
    int M, K, C;
    const int8_t* q;
    int ldq;
    const float* xs;
    int kg;   // group scales per row (K / 32)
    float* y;
    int ldy;
    int ncap;
    const int* n_live;
    int row0;
};

// Shared memory per slice row: the codes of the chain's S steps plus 64 bytes (an odd multiple of 64 for even S, so the
// rows 2i and 2i + 1 a quarter warp reads together sit on the two halves of the 128-byte bank row: conflict-free
// 16-byte loads), then the 2 S group scales plus 16 bytes (the rows 2t, t = 0..3, one float2 load reads land on
// different banks); then the warps' partial sums for the cluster's tree.
__host__ __device__ constexpr int code_row(int S) { return 64 * S + 64; }
__host__ __device__ constexpr int scale_row(int S) { return 8 * S + 16; }
__host__ __device__ constexpr int smem_bytes(int nt, int S) {
    return nt * 8 * (code_row(S) + scale_row(S)) + kW * nt * 4 * 32 * 4;
}

template <int NT, int kG>   // kG: steps per weight load
__global__ void __launch_bounds__(32 * kW, 2) kernel(const Args a, const int nclus) {
    extern __shared__ __align__(16) uint8_t sm[];
    constexpr int T = 32 * kW, E = NT * 4;
    constexpr uint32_t kX = 0x80808080u;   // excess-128 codes -> two's complement
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int C = a.C, clus = static_cast<int>(blockIdx.x) / C, c = static_cast<int>(blockIdx.x) - clus * C;
    const int tiles = a.M >> 4, groups = (tiles + kW - 1) / kW;
    const int S = (a.K >> 6) / C, s0 = c * S, U = S / kG, SC = S >> 2;   // SC: steps per commit group
    const int RB = code_row(S), SB = scale_row(S);
    const int mine = (groups - 1 - clus) / nclus + 1;   // groups of this cluster (nclus <= groups)
    const int total = mine * U;                         // units of every warp of the CTA
    uint8_t* const ssm = sm + NT * 8 * RB;              // the group scales
    float* part = reinterpret_cast<float*>(ssm + NT * 8 * SB) + warp * (E * 32) + lane;
    const size_t tw = static_cast<size_t>(a.K >> 6) * 1024;
    const uint8_t* wb = a.w + static_cast<size_t>(s0) * 1024 + static_cast<size_t>(lane) * 32;
    auto tile_of = [&](int k) { return (clus + k * nclus) * kW + warp; };

    ptx::pdl_trigger();
    k8core::Unit<kG> ua, ub;
    auto load = [&](k8core::Unit<kG>& u, int k, int j) {   // unit j of group k: kG steps, 2 x 16 bytes per lane each
        const int tile = tile_of(k);
        if (tile >= tiles) return;
        const uint8_t* wc = wb + tile * tw + static_cast<size_t>(j) * (kG * 1024);
#pragma unroll
        for (int jj = 0; jj < kG; ++jj) {
            u.w[2 * jj] = ptx::ldw(wc + 1024 * jj);
            u.w[2 * jj + 1] = ptx::ldw(wc + 1024 * jj + 16);
        }
    };
    // static weights: the first two units before the wait
    load(ua, 0, 0);
    if (total > 1) load(ub, U > 1 ? 0 : 1, U > 1 ? 1 : 0);
    ptx::pdl_wait();
    const int n = a.n_live ? max(0, min(a.ncap, *a.n_live - a.row0)) : a.ncap;
    // The chain's slice of rows 0..n-1 (rows n.. stay as they are: they reach only columns that are not stored, the
    // mma's columns being independent).
    {
        const int8_t* src = a.q + static_cast<size_t>(a.row0) * a.ldq + static_cast<size_t>(s0) * 64;
        const float* ssrc = a.xs + static_cast<size_t>(a.row0) * a.kg + 2 * s0;
        const int ps = S / 2;   // 16-byte pieces of a row's group scales
        for (int i = tid; i < n * ps; i += T) {
            const int r = i / ps, p = i - r * ps;
            ptx::cp_async16(ssm + r * SB + p * 16, ssrc + static_cast<size_t>(r) * a.kg + 4 * p);
        }
        const int q4 = SC * 4;   // 16-byte pieces of one row's codes per commit group
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            for (int i = tid; i < n * q4; i += T) {
                const int r = i / q4, p = i - r * q4 + h * q4;
                ptx::cp_async16(sm + r * RB + p * 16, src + static_cast<size_t>(r) * a.ldq + p * 16);
            }
            ptx::cp_commit();
        }
    }

    float d[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.f;

    // The kG steps of unit j: the loop's G32 work (k8core::run) with the B words and the group scales from the slice.
    auto unit = [&](const k8core::Unit<kG>& u, int k, int j, bool has) {
        prodcore::sfor<kG>([&](auto J) {
            constexpr int jj = decltype(J)::value;
            const int st = kG * j + jj;
            if (k == 0 && st % SC == 0) {   // the first group waits for the slice's commit groups one by one
                switch (st / SC) {
                case 0: ptx::cp_wait<3>(); break;
                case 1: ptx::cp_wait<2>(); break;
                case 2: ptx::cp_wait<1>(); break;
                default: ptx::cp_wait<0>(); break;
                }
                __syncthreads();
            }
            if (!has || FP4_PROBE(::fp4::gpu::probe::kNoMath)) return;
            const uint4 ga = k8core::g32_pairs(u.w[2 * jj], t), gb = k8core::g32_pairs(u.w[2 * jj + 1], t);
            const uint32_t A0[4] = {ga.x ^ kX, gb.x ^ kX, ga.y ^ kX, gb.y ^ kX};
            const uint32_t A1[4] = {ga.z ^ kX, gb.z ^ kX, ga.w ^ kX, gb.w ^ kX};
            const uint8_t* xr = sm + st * 64 + 16 * t;
            const uint8_t* sr = ssm + st * 8;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if (nt > 0 && 8 * nt >= n) break;
                const uint4 xv = *reinterpret_cast<const uint4*>(xr + (8 * nt + g) * RB);
                const float2 sa = *reinterpret_cast<const float2*>(sr + (8 * nt + 2 * t) * SB);
                const float2 sb = *reinterpret_cast<const float2*>(sr + (8 * nt + 2 * t + 1) * SB);
                const uint32_t B0[2] = {xv.x, xv.y}, B1[2] = {xv.z, xv.w};
                k8core::mma_s8g(d[nt], A0, B0, sa.x, sb.x);
                k8core::mma_s8g(d[nt], A1, B1, sa.y, sb.y);
            }
        });
    };
    // value e = 4 nt + i of a lane: tile row g (i < 2) or g + 8, column 8 nt + 2 t + (i & 1) (run()'s store order)
    auto put = [&](int tile, int e, float v) {
        const int col = 8 * (e >> 2) + 2 * t + (e & 1), row = tile * 16 + g + ((e & 2) ? 8 : 0);
        if (col < n) a.y[static_cast<size_t>(a.row0 + col) * a.ldy + row] = v * a.scale[row];
    };
    auto finish = [&](int k, int tile, bool has) {
        if (C == 1) {
            if (has)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int i = 0; i < 4; ++i) put(tile, 4 * nt + i, d[nt][i]);
        } else {
            if (k > 0) ptx::cluster_wait();   // the peers have read this CTA's partial sums of group k - 1
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) part[(4 * nt + i) * 32] = d[nt][i];
            ptx::cluster_arrive_publish();
            ptx::cluster_wait();
            if (has)
                for (int e = c; e < E; e += C) {
                    if (8 * (e >> 2) >= n) break;
                    float v[prodcore::kMaxChains];
#pragma unroll
                    for (int cc = 0; cc < prodcore::kMaxChains; ++cc) v[cc] = cc < C ? ptx::ld_cluster(part + e * 32, cc) : 0.f;
#pragma unroll
                    for (int s = 1; s < prodcore::kMaxChains; s *= 2)
#pragma unroll
                        for (int qq = 0; qq + s < prodcore::kMaxChains; qq += 2 * s)
                            if (qq + s < C) v[qq] += v[qq + s];
                    put(tile, e, v[0]);
                }
            ptx::cluster_arrive_relaxed();
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.f;
    };

    // Two units in registers along the warp's sequence (group k, unit j): A holds unit q, B unit q + 1.
    int ka = 0, ja = 0;
    for (int q = 0;;) {
        int kb = ka, jb = ja + 1;
        if (jb == U) jb = 0, ++kb;
        {
            const int tile = tile_of(ka);
            unit(ua, ka, ja, tile < tiles);
            int k2 = kb, j2 = jb + 1;   // unit q + 2
            if (j2 == U) j2 = 0, ++k2;
            if (q + 2 < total) load(ua, k2, j2);
            if (ja == U - 1) finish(ka, tile, tile < tiles);
            ka = k2, ja = j2;
        }
        if (++q >= total) break;
        {
            const int tile = tile_of(kb);
            unit(ub, kb, jb, tile < tiles);
            int k3 = ka, j3 = ja + 1;   // unit q + 2, the one after A's new unit
            if (j3 == U) j3 = 0, ++k3;
            if (q + 2 < total) load(ub, k3, j3);
            if (jb == U - 1) finish(kb, tile, tile < tiles);
        }
        if (++q >= total) break;
    }
    if (C > 1) ptx::cluster_wait();   // no CTA leaves while another may still read its shared memory
}

// Whether the staged product can run this matrix at ncap rows: 4 commit groups of whole steps, whole units, and the
// slice and the partial sums in 99 KB.
bool fits(const K8Matrix& m, int ncap) {
    const int S = m.K / 64 / m.chains;
    return S % 4 == 0 && smem_bytes((ncap + 7) / 8, S) <= 99 * 1024;
}

template <int NT, int G>
cudaError_t go(const Args& a, cudaStream_t st, bool pdl, int cap) {
    const int S = (a.K >> 6) / a.C, smem = smem_bytes(NT, S);
    static bool big = false;
    if (smem > 48 * 1024 && !big) {
        const cudaError_t e = cudaFuncSetAttribute(kernel<NT, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024);
        if (e != cudaSuccess) return e;
        big = true;
    }
    cudaLaunchConfig_t cfg{};
    cfg.blockDim = dim3(32 * kW);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = a.C;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    // the clusters resident at once (occupancy API; cached per chain count and shared-memory size)
    static int occ[prodcore::kMaxChains + 1] = {}, occ_smem[prodcore::kMaxChains + 1] = {};
    if (occ_smem[a.C] != smem) {
        cfg.gridDim = dim3(a.C * 64);
        cfg.numAttrs = 1;
        int nc = 0;
        const cudaError_t e = cudaOccupancyMaxActiveClusters(&nc, kernel<NT, G>, &cfg);
        if (e != cudaSuccess) return e;
        occ[a.C] = nc > 0 ? nc : 1, occ_smem[a.C] = smem;
    }
    const int groups = ((a.M >> 4) + kW - 1) / kW;
    int nclus = std::min(groups, occ[a.C]);
    if (cap > 0) nclus = std::min(nclus, cap);
    cfg.gridDim = dim3(nclus * a.C);
    cfg.numAttrs = pdl ? 2 : 1;
    return cudaLaunchKernelEx(&cfg, kernel<NT, G>, a, nclus);
}

// cap: at most this many clusters (tests: several groups per cluster), 0 = as many as are resident
cudaError_t run(const K8Matrix& m, const int8_t* q, int ldq, const float* xs, float* y, int ldy, int ncap,
                const int* n_live, cudaStream_t st, bool pdl, int row0, int cap, int G) {
    const Args a{m.w, m.scale, m.M, m.K, m.chains, q, ldq, xs, m.K / 32, y, ldy, ncap, n_live, row0};
    auto by_nt = [&](auto g_c) {
        constexpr int GG = decltype(g_c)::value;
        switch ((ncap + 7) / 8) {
        case 1: return go<1, GG>(a, st, pdl, cap);
        case 2: return go<2, GG>(a, st, pdl, cap);
        case 3: return go<3, GG>(a, st, pdl, cap);
        default: return go<4, GG>(a, st, pdl, cap);
        }
    };
    return G == 4 ? by_nt(std::integral_constant<int, 4>{}) : by_nt(std::integral_constant<int, 2>{});
}

}  // namespace stg8

bool valid(const K8Matrix& m) {
    if (m.M <= 0 || m.K <= 0 || !m.w || !m.scale || m.M % 16 || m.K % 256) return false;
    if (m.chains != 1 && m.chains != 2 && m.chains != 4 && m.chains != 8) return false;
    const int steps = m.K / 64;
    return steps % m.chains == 0 && (steps / m.chains) % 2 == 0;
}

// ---------------------------------------------------------------------------------------------- many rows (tiles)

// prod.cu's dense tile policy on the int8 codes (tile_core's kInt8 operand path), with the row scale applied to the
// finished sum.
struct Tile8 {
    const uint8_t* w;
    const float* scale;
    int M, K;
    const uint16_t* x;
    int ldx;
    float* y;
    int ldy;
    const int* n_live;
    int n;
    int bm16, bn, mt, gm;
    int ntn = 0;

    __device__ int jobs() {
        if (n_live) n = min(n, *n_live);
        ntn = (n + bn - 1) / bn;
        return mt * ntn;
    }
    __device__ tilecore::Job job(int i) const {
        const int grp = i / (gm * ntn), m0 = grp * gm, gs = min(gm, mt - m0), l = i - grp * gm * ntn;
        return {(m0 + l % gs) * bm16, (l / gs) * bn, 0};
    }
    __device__ bool m16_valid(const tilecore::Job&, int m16) const { return m16 * 16 < M; }
    __device__ prodcore::TileRef tile(const tilecore::Job&, int m16) const {
        return {w + static_cast<size_t>(m16) * (K >> 6) * 1024, nullptr, 16};
    }
    __device__ const uint16_t* xrow(const tilecore::Job&, int col) const {
        return col < n ? x + static_cast<size_t>(col) * ldx : nullptr;
    }
    __device__ void store(const tilecore::Job&, int m16, int col, int r, float a, float b) const {
        if (col >= n) return;
        float* yc = y + static_cast<size_t>(col) * ldy;
        const int row = m16 * 16 + r;
        yc[row] = a * scale[row];
        yc[row + 8] = b * scale[row + 8];
    }
};

// Behind a row gate (prod.h RowGate): one CTA per job, the activation-row block outermost (the first CTAs take the
// first rows); jobs() waits until the rows of the CTA's own job are published.
struct Tile8G : Tile8 {
    tilecore::Gate gate;
    __device__ int jobs() {
        const int blk = static_cast<int>(blockIdx.x) / mt;
        gate.wait(static_cast<unsigned>(min((blk + 1) * bn, n)));
        return Tile8::jobs();
    }
    __device__ tilecore::Job job(int i) const { return {(i % mt) * bm16, (i / mt) * bn, 0}; }
    __device__ void gate_exit() const { gate.exit(); }
};

constexpr int kSMs = 48;

template <int C, int WM, int WN, int MI, int NI, int ST>
cudaError_t tiles8(const K8Matrix& m, const uint16_t* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
                   cudaStream_t st, bool pdl, const RowGate* gate) {
    using G = tilecore::Cfg<prodcore::kInt8, C, WM, WN, MI, NI, ST>;
    const int mt = (m.M + G::BM - 1) / G::BM, ntn = (ncap + G::BN - 1) / G::BN;
    const double panel = static_cast<double>(G::BM) * m.K;
    const int gm = std::max(1, std::min(mt, static_cast<int>(6.0e6 / panel)));
    Tile8 p{m.w, m.scale, m.M, m.K, x, ldx, y, ldy, n_live, ncap, G::M16, G::BN, mt, gm};
    if (gate) {
        Tile8G q{p, {gate->done, gate->nwords, gate->exits}};
        return tilecore::launch<G>(q, m.K, mt * ntn, st, pdl);
    }
    return tilecore::launch<G>(p, m.K, std::min(mt * ntn, kSMs), st, pdl);
}

// Shapes as prod.cu's ProdTileLaunch: 1 = 64 x 128 (2 x 4 warps, 4 stages), 2 = 128 x 64, 3 = 128 x 128 (2 x 4 warps
// of 64 x 32, 3 stages). Gated: shapes 1 and 3 only (2 becomes 1).
template <int C>
cudaError_t tiles8_s(const K8Matrix& m, const uint16_t* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
                     cudaStream_t st, bool pdl, int shape, const RowGate* gate) {
    if (shape == 0) shape = prod8_default_shape(m, ncap);
    if (gate) {
        if (shape == 3) return tiles8<C, 2, 4, 4, 4, 3>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, gate);
        return tiles8<C, 2, 4, 2, 4, 4>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, gate);
    }
    if (shape == 2) return tiles8<C, 4, 2, 2, 4, 4>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, nullptr);
    if (shape == 3) return tiles8<C, 2, 4, 4, 4, 3>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, nullptr);
    return tiles8<C, 2, 4, 2, 4, 4>(m, x, ldx, y, ldy, ncap, n_live, st, pdl, nullptr);
}

// ---------------------------------------------------------------------------------------------- W8A8 (dense_a8)

// Tile8 on int8 activation rows: the job order and the rows of the group tiles (Tile8Grp adds their scales and store).
struct Tile8A8 {
    const uint8_t* w;
    const float* scale;
    int M, K;
    const int8_t* x;
    int ldx;
    const float* xs;
    float* y;
    int ldy;
    const int* n_live;
    int n;
    int bm16, bn, mt, gm;
    int ntn = 0;

    __device__ int jobs() {
        if (n_live) n = min(n, *n_live);
        ntn = (n + bn - 1) / bn;
        return mt * ntn;
    }
    __device__ tilecore::Job job(int i) const {
        const int grp = i / (gm * ntn), m0 = grp * gm, gs = min(gm, mt - m0), l = i - grp * gm * ntn;
        return {(m0 + l % gs) * bm16, (l / gs) * bn, 0};
    }
    __device__ bool m16_valid(const tilecore::Job&, int m16) const { return m16 * 16 < M; }
    __device__ prodcore::TileRef tile(const tilecore::Job&, int m16) const {
        return {w + static_cast<size_t>(m16) * (K >> 6) * 1024, nullptr, 16};
    }
    __device__ const uint16_t* xrow(const tilecore::Job&, int col) const {
        return col < n ? reinterpret_cast<const uint16_t*>(x + static_cast<size_t>(col) * ldx) : nullptr;
    }
};

template <class B>
struct GatedA8 : B {
    tilecore::Gate gate;
    __device__ int jobs() {
        const int blk = static_cast<int>(blockIdx.x) / this->mt;
        gate.wait(static_cast<unsigned>(min((blk + 1) * this->bn, this->n)));
        return B::jobs();
    }
    __device__ tilecore::Job job(int i) const { return {(i % this->mt) * this->bm16, (i / this->mt) * this->bn, 0}; }
    __device__ void gate_exit() const { gate.exit(); }
};

// W8A8 groups (kI8G): Tile8A8 with the rows' group scales (kg = K / 32 per row) and f32 sums times the row scale.
struct Tile8Grp : Tile8A8 {
    int kg;
    __device__ const float* xscale(const tilecore::Job&, int col) const {
        return col < n ? xs + static_cast<size_t>(col) * kg : nullptr;
    }
    __device__ void store(const tilecore::Job&, int m16, int col, int r, float a, float b) const {
        if (col >= n) return;
        float* yc = y + static_cast<size_t>(col) * ldy;
        const int row = m16 * 16 + r;
        yc[row] = a * scale[row];
        yc[row + 8] = b * scale[row + 8];
    }
};

template <int C, int WM, int WN, int MI, int NI, int ST, int U = 1>
cudaError_t tiles8g(const K8Matrix& m, const int8_t* q, int ldq, const float* xs, float* y, int ldy, int ncap,
                    const int* n_live, cudaStream_t st, bool pdl, const RowGate* gate) {
    using G = tilecore::Cfg<prodcore::kI8G, C, WM, WN, MI, NI, ST, 1, C, U>;
    const int mt = (m.M + G::BM - 1) / G::BM, ntn = (ncap + G::BN - 1) / G::BN;
    const double panel = static_cast<double>(G::BM) * m.K;
    const int gm = std::max(1, std::min(mt, static_cast<int>(6.0e6 / panel)));
    Tile8Grp p{{m.w, m.scale, m.M, m.K, q, ldq, xs, y, ldy, n_live, ncap, G::M16, G::BN, mt, gm}, m.K / 32};
    if (gate) {
        GatedA8<Tile8Grp> g{p, {gate->done, gate->nwords, gate->exits}};
        return tilecore::launch<G>(g, m.K, mt * ntn, st, pdl);
    }
    return tilecore::launch<G>(p, m.K, std::min(mt * ntn, kSMs), st, pdl);
}

// Shapes of the group tiles (k8.h prod8g_rows: 1 = 64 x 128 (2 x 4 warps, 6 stages), 2 = 128 x 64 (4 x 2, 6), 3 = 128 x
// 128 (2 x 4 warps of 64 x 32, 4 stages), 4 = 128 x 128 with 2 steps per barrier (5 stages), 5 = 128 x 128 (5 stages);
// 128-row tiles need C <= 4: the pairwise tree keeps log2(C) partial tiles in registers): C is the matrix's K-plan,
// the chains of the 1..32-row loop.
template <int C>
cudaError_t tiles8g_s(const K8Matrix& m, const int8_t* q, int ldq, const float* xs, float* y, int ldy, int ncap,
                      const int* n_live, cudaStream_t st, bool pdl, int shape, const RowGate* gate) {
    if (C > 4 && shape >= 3) shape = 1;
    if (gate) shape = shape >= 3 ? 3 : 1;
    if constexpr (C <= 4) {
        if (shape == 3) return tiles8g<C, 2, 4, 4, 4, 4>(m, q, ldq, xs, y, ldy, ncap, n_live, st, pdl, gate);
        if (shape == 4) return tiles8g<C, 2, 4, 4, 4, 5, 2>(m, q, ldq, xs, y, ldy, ncap, n_live, st, pdl, nullptr);
        if (shape == 5) return tiles8g<C, 2, 4, 4, 4, 5>(m, q, ldq, xs, y, ldy, ncap, n_live, st, pdl, nullptr);
    }
    if (shape == 2) return tiles8g<C, 4, 2, 2, 4, 6>(m, q, ldq, xs, y, ldy, ncap, n_live, st, pdl, nullptr);
    return tiles8g<C, 2, 4, 2, 4, 6>(m, q, ldq, xs, y, ldy, ncap, n_live, st, pdl, gate);
}

using q8g::pow2_at_least;   // q8g.cuh: the arithmetic shared with the producers that write codes themselves

// One 256-value step of a row in groups of 32 (lanes 4 m .. 4 m + 3 hold group m): p = pow2_at_least(amax / 127) into
// sj[m] (0 for an all-zero group), the codes in group order into qj. Steps are independent of each other, so a warp
// can take a whole row (quant_row) or one step (quant_g32s_kernel) with the same bits.
__device__ __forceinline__ void quant_g32_step(const uint4& vj, int lane, int8_t* qj, float* sj) {
    auto lo = [](uint32_t w) { return __uint_as_float(w << 16); };
    auto hi = [](uint32_t w) { return __uint_as_float(w & 0xffff0000u); };
    const uint32_t w[4] = {vj.x, vj.y, vj.z, vj.w};
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fmaxf(fabsf(lo(w[i])), fabsf(hi(w[i]))));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    const float p = q8g::scale(a);
    if ((lane & 3) == 0) sj[lane >> 2] = p;
    const q8g::Coder c(p);
    const uint2 out = make_uint2(q8g::codes4(c, w[0], w[1]), q8g::codes4(c, w[2], w[3]));
    // natural k = j 256 + 8 lane: step j 4 + lane / 8, group i = (lane / 4) % 2, t = lane % 4 -> 16 t + 8 i
    *reinterpret_cast<uint2*>(qj + (lane >> 3) * 64 + 16 * (lane & 3) + 8 * ((lane >> 2) & 1)) = out;
}

// The codes and scales of one row from its bf16 values in a warp's registers (lane: values j 256 + 8 lane .. + 7 in
// v[j]): per 32 values (lanes 4 m .. 4 m + 3 of each j) p = pow2_at_least(amax / 127) into sr[group] (0 for an
// all-zero group), codes in group order.
template <int KR>
__device__ __forceinline__ void quant_row(const uint4 (&v)[KR], int lane, int8_t* qr, float* sr) {
#pragma unroll
    for (int j = 0; j < KR; ++j) quant_g32_step(v[j], lane, qr + j * 256, sr + j * 8);
}

// One warp per row, one pass: the row's bf16 values in registers (KR = K / 256 uint4 of 8 values per lane, all loads
// in flight at once), then quant_row.
template <class XT, int KR>
__global__ void __launch_bounds__(256) quant_a8_kernel(const XT* x, int ldx, int8_t* q, int ldq, float* xs, int ncap,
                                                       const int* n_live) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n) return;
    const XT* xr = x + static_cast<size_t>(row) * ldx;
    uint4 v[KR];   // bf16 pairs
#pragma unroll
    for (int j = 0; j < KR; ++j) {
        const int c = j * 256 + lane * 8;
        if constexpr (sizeof(XT) == 2) {
            v[j] = *reinterpret_cast<const uint4*>(xr + c);
        } else {
            const float4 a = *reinterpret_cast<const float4*>(xr + c), b = *reinterpret_cast<const float4*>(xr + c + 4);
            // RN to bf16, as the mma input of K0 / K8 (prod_round_rows gives the same bits)
            v[j] = make_uint4(ptx::pack_bf16(a.x, a.y), ptx::pack_bf16(a.z, a.w), ptx::pack_bf16(b.x, b.y),
                              ptx::pack_bf16(b.z, b.w));
        }
    }
    quant_row<KR>(v, lane, q + static_cast<size_t>(row) * ldq, xs + static_cast<size_t>(row) * (KR * 8));
}

// Groups of 32 for decode windows: one warp per 256-value step (row w / KR, step w % KR), not per row. A row's KR
// steps were a serial chain of loads, shuffles and divisions in one warp (9-15 us per call in a 1-request round,
// nsys); KR warps finish it in about the time of one step. Same bits (quant_g32_step).
template <class XT>
__global__ void __launch_bounds__(256) quant_g32s_kernel(const XT* x, int ldx, int KR, int8_t* q, int ldq, float* xs,
                                                         int ncap, const int* n_live) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap;
    const int lane = threadIdx.x & 31;
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int row = w / KR, j = w - row * KR;
    if (row >= n) return;
    const XT* xr = x + static_cast<size_t>(row) * ldx + j * 256 + lane * 8;
    uint4 v;
    if constexpr (sizeof(XT) == 2) {
        v = *reinterpret_cast<const uint4*>(xr);
    } else {
        const float4 a = *reinterpret_cast<const float4*>(xr), b = *reinterpret_cast<const float4*>(xr + 4);
        v = make_uint4(ptx::pack_bf16(a.x, a.y), ptx::pack_bf16(a.z, a.w), ptx::pack_bf16(b.x, b.y), ptx::pack_bf16(b.z, b.w));
    }
    quant_g32_step(v, lane, q + static_cast<size_t>(row) * ldq + j * 256, xs + static_cast<size_t>(row) * (KR * 8) + j * 8);
}

// The same quantization behind a row gate (W8A8 GDN out_proj behind the scan): CTA c of P (out.nwords) quantizes the
// 64-row blocks c, c + P, .. (8 warps x 8 rows); before each block it waits until the writer (in) has published the
// block's rows, after it stores (release) the start row of its next block into out.done[c] (kRowsDone after its last),
// so min(out.done) >= end means every row below end is quantized (tilecore::Gate semantics for the gated tiles).
// At its end it leaves the in-gate as a gated product does (the last CTA waits for the writer and zeroes in's words).
template <int KR>
__global__ void __launch_bounds__(256) quant_a8_gated_kernel(const uint16_t* x, int ldx, int8_t* q, int ldq, float* xs,
                                                             int ncap, const int* n_live, tilecore::Gate in,
                                                             unsigned* out) {
    ptx::pdl_trigger();
    constexpr int BR = 64;
    const int P = gridDim.x, c = blockIdx.x, nb = (ncap + BR - 1) / BR;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int n = ncap;
    bool first = true;
    // the words start at 0 (zeroed by the last gated product): first the start row of this CTA's first block
    if (c < nb && threadIdx.x == 0)
        asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(out + c), "r"(static_cast<unsigned>(c * BR)) : "memory");
    for (int b = c; b < nb; b += P) {
        if (b * BR < n) {
            in.wait(static_cast<unsigned>(min((b + 1) * BR, ncap)));
            if (first) {
                if (n_live) n = min(ncap, *n_live);   // after the acquire (the writer read it after its PDL wait)
                first = false;
            }
            for (int i = 0; i < 8; ++i) {
                const int row = b * BR + 8 * warp + i;
                if (row >= n) break;
                const uint16_t* xr = x + static_cast<size_t>(row) * ldx;
                uint4 v[KR];
#pragma unroll
                for (int j = 0; j < KR; ++j) v[j] = *reinterpret_cast<const uint4*>(xr + j * 256 + lane * 8);
                quant_row<KR>(v, lane, q + static_cast<size_t>(row) * ldq, xs + static_cast<size_t>(row) * (KR * 8));
            }
        }
        __syncthreads();   // every warp's stores of the block before the release (cumulative through the barrier)
        if (threadIdx.x == 0) {
            const unsigned next = b + P < nb ? static_cast<unsigned>((b + P) * BR) : kRowsDone;
            asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(out + c), "r"(next) : "memory");
        }
    }
    if (c >= nb && threadIdx.x == 0)
        asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(out + c), "r"(kRowsDone) : "memory");
    in.exit();
}

constexpr int kQuantSplitRows = 64;

template <class XT>
cudaError_t quant_a8(const XT* x, int ldx, int K, int8_t* q, int ldq, float* xs, int ncap, const int* n_live,
                     cudaStream_t st, bool pdl) {
    // decode windows (<= 64 rows): a warp per step; prompt chunks keep a warp per row
    if (ncap <= kQuantSplitRows && K / 256 <= 16)
        return prodcore::launch(quant_g32s_kernel<XT>, (ncap * (K / 256) + 7) / 8, 256, 0, st, pdl, x, ldx, K / 256, q,
                                ldq, xs, ncap, n_live);
    const int grid = (ncap + 7) / 8;
    switch (K / 256) {
    case 1: return prodcore::launch(quant_a8_kernel<XT, 1>, grid, 256, 0, st, pdl, x, ldx, q, ldq, xs, ncap, n_live);
    case 2: return prodcore::launch(quant_a8_kernel<XT, 2>, grid, 256, 0, st, pdl, x, ldx, q, ldq, xs, ncap, n_live);
    case 4: return prodcore::launch(quant_a8_kernel<XT, 4>, grid, 256, 0, st, pdl, x, ldx, q, ldq, xs, ncap, n_live);
    case 8: return prodcore::launch(quant_a8_kernel<XT, 8>, grid, 256, 0, st, pdl, x, ldx, q, ldq, xs, ncap, n_live);
    case 16: return prodcore::launch(quant_a8_kernel<XT, 16>, grid, 256, 0, st, pdl, x, ldx, q, ldq, xs, ncap, n_live);
    default: return cudaErrorInvalidValue;   // K = 256, 512, 1,024, 2,048 or 4,096
    }
}

// One thread per 16 code bytes (one lane's row half of one step): 16 bf16 values of one row.
__global__ void __launch_bounds__(256) expand_kernel(const uint8_t* w, int M, int K, uint16_t* w16) {
    ptx::pdl_trigger();
    ptx::pdl_wait();   // the previous product may still read w16
    const size_t units = static_cast<size_t>(M) * K / 16;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < units;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        // i = ((tile * steps + s) * 32 + lane) * 2 + hi
        const int hi = static_cast<int>(i & 1), lane = static_cast<int>((i >> 1) & 31);
        const size_t ts = i >> 6;
        const int steps = K >> 6, s = static_cast<int>(ts % steps), tile = static_cast<int>(ts / steps);
        const int r = tile * 16 + (lane >> 2) + 8 * hi, c = s * 64 + (lane & 3) * 16;
        const uint4 v = *reinterpret_cast<const uint4*>(w + i * 16);
        uint32_t o[8];
        k8core::dec16(v, o);
        uint4* dst = reinterpret_cast<uint4*>(w16 + static_cast<size_t>(r) * K + c);
        dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
        dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
    }
}

// One CTA (256 threads) per row: amax, scale, codes.
__global__ void __launch_bounds__(256) quantize_kernel(const uint16_t* src, int M, int K, uint8_t* w8, float* scale) {
    const int r = blockIdx.x;
    const uint16_t* row = src + static_cast<size_t>(r) * K;
    float a = 0.f;
    for (int c = threadIdx.x; c < K; c += blockDim.x) a = fmaxf(a, fabsf(__uint_as_float(static_cast<uint32_t>(row[c]) << 16)));
    __shared__ float red[8];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    float amax = red[0];
    for (int i = 1; i < 8; ++i) amax = fmaxf(amax, red[i]);
    const float s = amax / 127.0f;
    if (threadIdx.x == 0) scale[r] = s;
    for (int c = threadIdx.x; c < K; c += blockDim.x) {
        const float v = __uint_as_float(static_cast<uint32_t>(row[c]) << 16);
        int q = s > 0.f ? __float2int_rn(v / s) : 0;
        q = max(-127, min(127, q));
        w8[k8_offset(r, c, K)] = static_cast<uint8_t>(q + 128);
    }
}

}  // namespace

int prod8_chains(int M, int K) {
    const int steps = K / 64, tiles = M / 16;
    int c = 2;
    while (c < 8 && tiles * c < 256 && steps % (2 * c) == 0 && steps / (2 * c) >= 2) c *= 2;
    return c;
}

// From the sweep (README "K8"): 8 warps per CTA and 2 steps per load at every n (N = 1, 8, 16); larger loads or
// 4-warp CTAs lose 5-40 %, most at 16 rows. CTAs per SM (k8_tests occ and the engine's nsys, README "Barriers"):
// matrices above 4 MiB keep one CTA per SM up to 24 rows (two are 1-7 % slower); above 24 rows those of 8,192 rows
// and more take one group per CTA and as many CTAs as fit (GDN in_proj 120 -> 113 us in the round, q_proj
// within the drift), the 2048x4096 ones stay (alone +11-13 %, in the round 35 -> 53 us, 2 groups 51 us); small
// ones always as many as fit (k_proj 512x2048 +9-35 %).
Prod8Launch prod8_default_launch(const K8Matrix& m, int ncap) {
    Prod8Launch L;
    L.G = 2;
    L.groups = m.chains >= 8 ? 1 : 8 / m.chains;
    const bool big = static_cast<long long>(m.M) * m.K > (4ll << 20), wide = ncap > 24 && m.M >= 8192;
    L.sm = big && !wide ? 1 : 2;
    if (wide) L.groups = 1;
    return L;
}

cudaError_t prod8(const K8Matrix& m, XFmt xf, const void* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
                  cudaStream_t stream, bool pdl, int row0, Prod8Launch L) {
    if (!valid(m) || !x || !y || ncap < 1 || ncap > prodcore::kMaxRows || ldx < m.K || ldy < m.M || row0 < 0)
        return cudaErrorInvalidValue;
    const Prod8Launch D = prod8_default_launch(m, ncap);
    if (L.G == 0) L.G = D.G;
    if (L.groups == 0) L.groups = D.groups;
    if (L.sm == 0) L.sm = D.sm;
    const int S = m.K / 64 / m.chains;
    if ((L.G != 2 && L.G != 4 && L.G != 8) || S % L.G || L.groups < 1 || m.chains * L.groups > prodcore::kMaxWarps)
        return cudaErrorInvalidValue;
    return xf == XFmt::f32 ? go_nt<float>(m, x, ldx, y, ldy, ncap, n_live, stream, pdl, row0, L)
                           : go_nt<uint16_t>(m, x, ldx, y, ldy, ncap, n_live, stream, pdl, row0, L);
}

size_t prod8_rows_scratch(const K8Matrix& m) { return static_cast<size_t>(m.M) * m.K * 2; }

// From k8_tests tiles (README "K8"): 128 x 128 tiles for matrices of at least 2,048 rows and at most 4 chains at
// 1,024 rows and more (GDN in/out, QSA o: 59-66 TFLOPS at 4,096 rows against 50-57 for 64 x 128); small M keeps
// 64 x 128 (too few CTAs: k_proj 512 x 2048 at 4,096 rows 52 against 44).
int prod8_default_shape(const K8Matrix& m, int ncap) { return m.M >= 2048 && m.chains <= 4 && ncap >= 1024 ? 3 : 1; }

cudaError_t prod8_expand(const K8Matrix& m, uint16_t* w16, cudaStream_t stream, bool pdl) {
    if (!valid(m) || !w16) return cudaErrorInvalidValue;
    const size_t units = static_cast<size_t>(m.M) * m.K / 16;
    const int grid = static_cast<int>(std::min<size_t>((units + 255) / 256, kSMs * 8));
    return prodcore::launch(expand_kernel, grid, 256, 0, stream, pdl, m.w, m.M, m.K, w16);
}

cudaError_t prod8_rows(const K8Matrix& m, const uint16_t* x16, int ldx, float* y, int ldy, int ncap, const int* n_live,
                       cudaStream_t stream, bool pdl, uint16_t* w16, Prod8RowsLaunch L, const RowGate* gate) {
    (void)w16;   // no longer needed: the tiles decode the codes themselves
    if (!valid(m) || !x16 || !y || ncap < 1 || ldx < m.K || ldx % 8 || ldy < m.M) return cudaErrorInvalidValue;
    if (L.shape < 0 || L.shape > 3) return cudaErrorInvalidValue;
    if (gate && (ncap <= std::max(L.loop_rows, prodcore::kMaxRows) || !gate->done || !gate->exits || gate->nwords < 1))
        return cudaErrorInvalidValue;   // the gate needs the tiles
    if (ncap <= prodcore::kMaxRows) return prod8(m, XFmt::x16, x16, ldx, y, ldy, ncap, n_live, stream, pdl);
    if (ncap <= L.loop_rows) {
        for (int r0 = 0; r0 < ncap; r0 += prodcore::kMaxRows) {
            const int nc = std::min(prodcore::kMaxRows, ncap - r0);
            // without n_live every slice is full; with it each slice reads the live count after its own wait
            const cudaError_t e = prod8(m, XFmt::x16, x16, ldx, y, ldy, nc, n_live, stream, pdl, r0);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }
    switch (m.chains) {
    case 1: return tiles8_s<1>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, L.shape, gate);
    case 2: return tiles8_s<2>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, L.shape, gate);
    case 4: return tiles8_s<4>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, L.shape, gate);
    default: return tiles8_s<8>(m, x16, ldx, y, ldy, ncap, n_live, stream, pdl, L.shape, gate);
    }
}

namespace {
cudaError_t quantize_any(XFmt xf, const void* x, int ldx, int K, int8_t* q, int ldq, float* xs, int ncap,
                         const int* n_live, cudaStream_t stream, bool pdl) {
    if (!x || !q || !xs || K <= 0 || K % 256 || ldx < K || ldx % 8 || ldq < K || ldq % 16 || ncap < 1)
        return cudaErrorInvalidValue;
    if (xf == XFmt::f32) return quant_a8<float>(static_cast<const float*>(x), ldx, K, q, ldq, xs, ncap, n_live, stream, pdl);
    return quant_a8<uint16_t>(static_cast<const uint16_t*>(x), ldx, K, q, ldq, xs, ncap, n_live, stream, pdl);
}

cudaError_t quantize_gated_any(const uint16_t* x16, int ldx, int K, int8_t* q, int ldq, float* xs, int ncap,
                               const int* n_live, const RowGate& in, const RowGate& out, cudaStream_t stream, bool pdl) {
    if (!x16 || !q || !xs || K % 256 || ldx < K || ldx % 8 || ldq < K || ldq % 16 || ncap < 1 || !in.done || !in.exits ||
        in.nwords < 1 || !out.done || out.nwords < 1)
        return cudaErrorInvalidValue;
    const tilecore::Gate g{in.done, in.nwords, in.exits};
    switch (K / 256) {
    case 8: return prodcore::launch(quant_a8_gated_kernel<8>, out.nwords, 256, 0, stream, pdl, x16, ldx, q, ldq, xs, ncap, n_live, g, out.done);
    case 16: return prodcore::launch(quant_a8_gated_kernel<16>, out.nwords, 256, 0, stream, pdl, x16, ldx, q, ldq, xs, ncap, n_live, g, out.done);
    default: return cudaErrorInvalidValue;   // K = 2,048 or 4,096
    }
}
}  // namespace

cudaError_t prod8g_quantize(XFmt xf, const void* x, int ldx, int K, int8_t* q, int ldq, float* xs, int ncap,
                            const int* n_live, cudaStream_t stream, bool pdl) {
    return quantize_any(xf, x, ldx, K, q, ldq, xs, ncap, n_live, stream, pdl);
}

cudaError_t prod8g_quantize_gated(const uint16_t* x16, int ldx, int K, int8_t* q, int ldq, float* xs, int ncap,
                                  const int* n_live, const RowGate& in, const RowGate& out, cudaStream_t stream,
                                  bool pdl) {
    return quantize_gated_any(x16, ldx, K, q, ldq, xs, ncap, n_live, in, out, stream, pdl);
}

// W8A8 groups. Default tiles (k8_tests a8g, README "W8A8 groups"): see prod8g_default_shape.
// 6 (k8tma.cu, lab/k8tma: 7-16 % faster than shape 4 on in_proj and out_proj at 4,096-16,384 rows) for 2 chains.
int prod8g_default_shape(const K8Matrix& m, int ncap) {
    if (m.M >= 512 && m.chains == 2 && ncap >= 1024 && prod8g_tma_enabled()) return 6;
    return m.M >= 512 && m.chains <= 4 && ncap >= 1024 ? 4 : 1;
}

bool prod8g_staged_fits(const K8Matrix& m, int ncap) { return valid(m) && stg8::fits(m, ncap); }

// From k8_tests stg and the engine's rounds (README "W8A8 groups at 16-32 rows"): the matrices of 2,048 rows and more
// from 24 rows (out_proj / o_proj 2048 x 4096 at 32 rows 54 -> 38 us, in_proj_qkv 85 -> 74; at 16 rows -6 .. 0 % in
// k8_tests but +3.7 % in the engine's 16-row rounds); below and for small matrices (k_proj 512 x 2048, 8 chains: +14-30
// %) the loop.
bool prod8g_staged_default(const K8Matrix& m, int ncap) {
    return ncap >= 24 && m.M >= 2048 && prod8g_staged_fits(m, ncap);
}

cudaError_t prod8g(const K8Matrix& m, const int8_t* q, int ldq, const float* xs, float* y, int ldy, int ncap,
                   const int* n_live, cudaStream_t stream, bool pdl, int row0, Prod8Launch L) {
    if (!valid(m) || !q || !xs || !y || ncap < 1 || ncap > prodcore::kMaxRows || ldq < m.K || ldq % 16 || ldy < m.M ||
        row0 < 0)
        return cudaErrorInvalidValue;
    // the staged rows: cp.async needs 16-byte aligned rows and group scales
    const bool aligned = reinterpret_cast<uintptr_t>(q) % 16 == 0 && reinterpret_cast<uintptr_t>(xs) % 16 == 0;
    if (L.staged == 0) L.staged = aligned && prod8g_staged_default(m, ncap) ? 1 : -1;
    if (L.staged > 0) {
        if (!stg8::fits(m, ncap) || !aligned) return cudaErrorInvalidValue;
        return stg8::run(m, q, ldq, xs, y, ldy, ncap, n_live, stream, pdl, row0, L.ctas, L.G);
    }
    const Prod8Launch D = prod8_default_launch(m, ncap);
    if (L.G == 0) L.G = D.G;
    if (L.groups == 0) L.groups = D.groups;
    if (L.sm == 0) L.sm = D.sm;
    const int S = m.K / 64 / m.chains;
    if ((L.G != 2 && L.G != 4 && L.G != 8) || S % L.G || L.groups < 1 || m.chains * L.groups > prodcore::kMaxWarps)
        return cudaErrorInvalidValue;
    switch ((ncap + 7) / 8) {
    case 1: return go8g_g<1>(m, q, ldq, xs, y, ldy, ncap, n_live, stream, pdl, row0, L);
    case 2: return go8g_g<2>(m, q, ldq, xs, y, ldy, ncap, n_live, stream, pdl, row0, L);
    case 3: return go8g_g<3>(m, q, ldq, xs, y, ldy, ncap, n_live, stream, pdl, row0, L);
    default: return go8g_g<4>(m, q, ldq, xs, y, ldy, ncap, n_live, stream, pdl, row0, L);
    }
}

cudaError_t prod8g_rows(const K8Matrix& m, const int8_t* q, int ldq, const float* xs, float* y, int ldy, int ncap,
                        const int* n_live, cudaStream_t stream, bool pdl, Prod8RowsLaunch L, const RowGate* gate) {
    if (!valid(m) || !q || !xs || !y || ncap < 1 || ldq < m.K || ldq % 16 || ldy < m.M) return cudaErrorInvalidValue;
    if (L.shape < 0 || L.shape > 6) return cudaErrorInvalidValue;
    if (gate && (ncap <= std::max(L.loop_rows, prodcore::kMaxRows) || !gate->done || !gate->exits || gate->nwords < 1))
        return cudaErrorInvalidValue;   // the gate needs the tiles
    if (ncap <= prodcore::kMaxRows) return prod8g(m, q, ldq, xs, y, ldy, ncap, n_live, stream, pdl);
    if (ncap <= L.loop_rows) {
        for (int r0 = 0; r0 < ncap; r0 += prodcore::kMaxRows) {
            const int nc = std::min(prodcore::kMaxRows, ncap - r0);
            const cudaError_t e = prod8g(m, q, ldq, xs, y, ldy, nc, n_live, stream, pdl, r0);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }
    int shape = L.shape ? L.shape : prod8g_default_shape(m, ncap);
    if (shape == 6) {   // TMA tiles: no gate (its rows wait for a writer), 2 chains, aligned operands
        if (!gate && prod8g_tma_ok(m, ncap, q, ldq, xs))
            return prod8g_tma_rows(m, q, ldq, xs, y, ldy, ncap, n_live, stream, pdl);
        shape = m.M >= 512 && m.chains <= 4 && ncap >= 1024 ? 4 : 1;
    }
    switch (m.chains) {
    case 1: return tiles8g_s<1>(m, q, ldq, xs, y, ldy, ncap, n_live, stream, pdl, shape, gate);
    case 2: return tiles8g_s<2>(m, q, ldq, xs, y, ldy, ncap, n_live, stream, pdl, shape, gate);
    case 4: return tiles8g_s<4>(m, q, ldq, xs, y, ldy, ncap, n_live, stream, pdl, shape, gate);
    default: return tiles8g_s<8>(m, q, ldq, xs, y, ldy, ncap, n_live, stream, pdl, shape, gate);
    }
}

cudaError_t prod8_quantize(const uint16_t* bf16, int M, int K, uint8_t* w8, float* scale, cudaStream_t stream) {
    if (!bf16 || !w8 || !scale || M <= 0 || M % 16 || K % 256) return cudaErrorInvalidValue;
    quantize_kernel<<<M, 256, 0, stream>>>(bf16, M, K, w8, scale);
    return cudaGetLastError();
}

}  // namespace fp4::kern

// Bound probes (src/gpu/probe.h): this file's weight loads and product loops as family "k8" (probe builds only).
FP4_PROBE_FAMILY("k8")
