// k8tma.cu - lever 23: is the dense W8A8-groups prompt product (K8 weights x int8 rows with a power-of-two scale
// per 32 values, today's prod8g tiles in src/kern/prod) faster when one thread feeds the stages by TMA, the weight
// fragments come by ldmatrix and a warp holds a 64 x 64 tile? Same arithmetic, so the result must equal today's tiles
// bit for bit (checked on every value). One number: TOPS of the GDN in_proj shape 12352 x 2048 at 8,192 rows.
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "src/kern/prod/k8.h"
#include "src/kern/prod/k8_core.cuh"

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));        \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

using namespace fp4::kern;

namespace {

constexpr int kChains = 2;   // the K-plan of the lab's matrix (prod8_chains(12352, 2048) = 2; checked in main)

__device__ __forceinline__ uint32_t saddr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n"
        " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        " @!p bra WAIT_%=;\n}" ::"r"(bar),
        "r"(parity)
        : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, int c0, int c1, uint32_t bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
            dst),
        "l"(m), "r"(c0), "r"(c1), "r"(bar)
        : "memory");
}
__device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* m, int c0, int c1, int c2, uint32_t bar) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], "
        "[%5];" ::"r"(dst),
        "l"(m), "r"(c0), "r"(c1), "r"(c2), "r"(bar)
        : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

struct Args {
    int M, K, N, ldy;
    const float* wscale;   // the K8 row scales [M]
    float* y;              // [N][ldy]
    int mt, nt, gm, jobs;
    unsigned long long* clk;   // block 0 thread 0: clock64 and globaltimer at its start and end (SM clock of the run)
};

__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}

// One CTA of WM x WN warps, each MI m16 x NI n8 tiles: BM = 16 WM MI weight rows x BN = 8 WN NI activation rows per
// job, persistent over jobs (blockIdx.x, + gridDim.x, ..). A stage = one 64-value K step: the weight tiles as stored
// (K8 fragment order, BM / 16 blocks of 1 KiB) by one 3-D TMA copy with the 128-byte swizzle (16-byte piece c of
// region g at c ^ g), the activation codes (group order, 64 bytes per row) by a 2-D copy with the 64-byte swizzle,
// and every second step the group scales of two steps (4 f32 per row) into a ring of SR entries. Thread 0 issues
// every copy; full[s] completes on the bytes, empty[s] on one arrival per warp. LAG: thread 0 refills the slot of
// step q - LAG after its warp finished step q (0: waits for all warps to finish q; loads run ST - 1 - LAG ahead).
// Arithmetic = prod8g (k8.h): per group one m16n8k32 s8 mma from zero, acc = fma(float(s), p, acc), groups ascending
// in each chain, then c0 + c1, then times the row scale. PARK: chain 0's sums wait in y (f32) instead of registers
// (64 x 64 warp tiles have no room for a second accumulator set); the final pass reads them back.
// MODE (diagnosis only, other bits): 1 = the first ST stages, then no waits and no refills (compute and shared loads
// alone); 2 = int32 sums without the per-group conversion (the D1 cost in this structure); 3 = chain 0's sums dropped
// instead of parked in y (the cost of parking).
template <int WM, int WN, int MI, int NI, int ST, bool PARK, int LAG, int MODE>
__global__ void __launch_bounds__(WM * WN * 32, 1)
    k8g_tma(const __grid_constant__ CUtensorMap tA, const __grid_constant__ CUtensorMap tB,
            const __grid_constant__ CUtensorMap tS, Args a) {
    constexpr int BM = WM * MI * 16, BN = WN * NI * 8, NW = WM * WN;
    constexpr int ABYTES = BM * 64, BBYTES = BN * 64, STAGE = ABYTES + BBYTES, SENT = BN * 16, SR = (ST + 2) / 2;
    extern __shared__ __align__(1024) uint8_t smraw[];
    const uint32_t b0 = saddr(smraw), bal = (b0 + 1023u) & ~1023u;
    uint8_t* sm = smraw + (bal - b0);
    uint8_t* scl = sm + ST * STAGE;
    uint64_t* bars = reinterpret_cast<uint64_t*>(scl + SR * SENT);   // full[ST], empty[ST]
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN;
    const int steps = a.K / 64, cs = steps / kChains;
    const int myjobs = (a.jobs - static_cast<int>(blockIdx.x) + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
    const int total = myjobs * steps;
    unsigned long long c0 = 0, t0 = 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) c0 = clock64(), t0 = gtimer();
    if (threadIdx.x == 0) {
        for (int i = 0; i < ST; ++i) mbar_init(saddr(&bars[i]), 1), mbar_init(saddr(&bars[ST + i]), NW);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    auto job_mn = [&](int jl, int& m0, int& n0) {
        const int i = static_cast<int>(blockIdx.x) + jl * static_cast<int>(gridDim.x);
        const int per = a.gm * a.nt, grp = i / per, rem = i % per;
        const int gs = min(a.gm, a.mt - grp * a.gm);
        m0 = (grp * a.gm + rem % gs) * BM;
        n0 = (rem / gs) * BN;
    };
    auto issue = [&](int q) {
        const int ls = q % steps;
        int m0, n0;
        job_mn(q / steps, m0, n0);
        const int slot = q % ST;
        const uint32_t fb = saddr(&bars[slot]), dst = saddr(sm + slot * STAGE);
        const bool sc = (ls & 1) == 0;
        mbar_expect(fb, STAGE + (sc ? SENT : 0));
        tma3(dst, &tA, 0, 8 * ls, m0 / 16, fb);
        tma2(dst + ABYTES, &tB, 64 * ls, n0, fb);
        if (sc) tma2(saddr(scl + ((q >> 1) % SR) * SENT), &tS, 2 * ls, n0, fb);
    };
    if (threadIdx.x == 0)
        for (int q = 0; q < min(ST, total); ++q) issue(q);
    if constexpr (MODE == 1)
        for (int i = 0; i < ST; ++i) mbar_wait(saddr(&bars[i]), 0);

    float cur[MI][NI][4];
    float stk[PARK ? 1 : MI][PARK ? 1 : NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) cur[mi][ni][e] = 0.f;
    const int mj = lane >> 3, mr = lane & 7;   // ldmatrix: this lane addresses row mr (region) of matrix mj
    const int xs = (g >> 1) & 3;               // the 64-byte swizzle of activation row 8 k + g
    constexpr uint32_t kX = 0x80808080u;       // excess-128 -> two's complement, per byte
    for (int q = 0; q < total; ++q) {
        const int slot = q % ST, ls = q % steps;
        if constexpr (MODE != 1) mbar_wait(saddr(&bars[slot]), static_cast<uint32_t>((q / ST) & 1));
        const uint8_t* As = sm + slot * STAGE;
        const uint8_t* Bs = As + ABYTES;
        const uint8_t* Ss = scl + ((q >> 1) % SR) * SENT + 4 * 2 * (ls & 1);
        const uint32_t abase = saddr(As) + (wm * MI) * 1024 + mr * 128;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            // A: matrix j = piece 4 i + j of region r (row r / r + 8 alternating, values 32 i + 16 (j / 2) ..): lane
            // (g, t) gets {row g, row g + 8} x {values 32 i + 4 t .., 32 i + 16 + 4 t ..}: the mma's k slots 4 t ..
            // and 16 + 4 t .. in natural order. B the same values of column g (group order: chunk t / 2 and
            // 2 + t / 2, word 2 i + t % 2). The int32 sum of a group does not depend on the slot order.
            uint32_t af[MI][4];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                ldsm4(abase + mi * 1024 + (((4 * i + mj) ^ mr) * 16), af[mi]);
#pragma unroll
                for (int e = 0; e < 4; ++e) af[mi][e] ^= kX;
            }
            uint32_t bf[NI][2];
            float s0[NI], s1[NI];
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const uint8_t* br = Bs + (wn * NI * 8 + ni * 8 + g) * 64 + 4 * (2 * i + (t & 1));
                bf[ni][0] = *reinterpret_cast<const uint32_t*>(br + (((t >> 1) ^ xs) * 16));
                bf[ni][1] = *reinterpret_cast<const uint32_t*>(br + (((2 + (t >> 1)) ^ xs) * 16));
                const int c2 = wn * NI * 8 + ni * 8 + 2 * t;
                s0[ni] = *reinterpret_cast<const float*>(Ss + c2 * 16 + 4 * i);
                s1[ni] = *reinterpret_cast<const float*>(Ss + (c2 + 1) * 16 + 4 * i);
            }
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    if constexpr (MODE == 2) {
                        int d[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) d[e] = __float_as_int(cur[mi][ni][e]);
                        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                            "{%0,%1,%2,%3};"
                            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                            : "r"(af[mi][0]), "r"(af[mi][1]), "r"(af[mi][2]), "r"(af[mi][3]), "r"(bf[ni][0]),
                              "r"(bf[ni][1]));
#pragma unroll
                        for (int e = 0; e < 4; ++e) cur[mi][ni][e] = __int_as_float(d[e]);
                    } else {
                        k8core::mma_s8g(cur[mi][ni], af[mi], bf[ni], s0[ni], s1[ni]);
                    }
                }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(saddr(&bars[ST + slot]));
        if (MODE != 1 && threadIdx.x == 0) {
            const int rq = q - LAG;
            if (rq >= 0 && rq + ST < total) {
                mbar_wait(saddr(&bars[ST + rq % ST]), static_cast<uint32_t>((rq / ST) & 1));
                issue(rq + ST);
            }
        }
        if (ls == cs - 1 || ls == steps - 1) {
            int m0, n0;
            job_mn(q / steps, m0, n0);
            const bool fin = ls == steps - 1;
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int r0 = m0 + (wm * MI + mi) * 16 + g;
                const float sc0 = fin && r0 < a.M ? a.wscale[r0] : 0.f, sc8 = fin && r0 + 8 < a.M ? a.wscale[r0 + 8] : 0.f;
                auto yp = [&](int ni, int e) {
                    return a.y + static_cast<size_t>(n0 + wn * NI * 8 + ni * 8 + 2 * t + (e & 1)) * a.ldy + r0 + 8 * (e >> 1);
                };
                const bool ok0 = r0 < a.M, ok8 = r0 + 8 < a.M;
                // PARK, final pass: all parked sums of this m16 tile first (one round trip, not one per value: the
                // stores below may alias the loads, so the compiler would not hoist them)
                float c0[NI][4];
#pragma unroll
                for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        if constexpr (PARK) c0[ni][e] = MODE != 3 && fin && (e >> 1 ? ok8 : ok0) ? *yp(ni, e) : 0.f;
                        else c0[ni][e] = stk[PARK ? 0 : mi][PARK ? 0 : ni][e];
                    }
#pragma unroll
                for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const bool ok = e >> 1 ? ok8 : ok0;
                        if (!fin) {
                            if constexpr (PARK) {
                                if (MODE != 3 && ok) *yp(ni, e) = cur[mi][ni][e];
                            } else {
                                stk[PARK ? 0 : mi][PARK ? 0 : ni][e] = cur[mi][ni][e];
                            }
                        } else if (ok) {
                            *yp(ni, e) = (c0[ni][e] + cur[mi][ni][e]) * (e >> 1 ? sc8 : sc0);
                        }
                        cur[mi][ni][e] = 0.f;
                    }
            }
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0 && a.clk) {
        a.clk[0] = clock64() - c0;
        a.clk[1] = gtimer() - t0;
    }
}

// Chain split (the matrix's C = 2 chains): warps 0-3 sum chain 0 and warps 4-7 chain 1 of the same 128 x 128 job
// (2 x 2 warps of 64 x 64 each, no second accumulator set and nothing parked in memory); a stage holds step s of both
// chains (32 KiB). At the job's end the chain-1 warp of each pair hands its sums to its chain-0 partner through shared
// memory (4 rounds, 2 KiB each way, a named barrier per pair); each finishes half: c0 + c1, row scale, store.
template <int ST, int LAG>
__global__ void __launch_bounds__(256, 1)
    k8g_split(const __grid_constant__ CUtensorMap tA, const __grid_constant__ CUtensorMap tB,
              const __grid_constant__ CUtensorMap tS, Args a) {
    constexpr int MI = 4, NI = 8, BM = 128, BN = 128, NW = 8;
    constexpr int AB = BM * 64, BB = BN * 64, STAGE = 2 * (AB + BB), SENT = 2 * BN * 16, SR = (ST + 2) / 2;
    extern __shared__ __align__(1024) uint8_t smraw[];
    const uint32_t b0 = saddr(smraw), bal = (b0 + 1023u) & ~1023u;
    uint8_t* sm = smraw + (bal - b0);
    uint8_t* scl = sm + ST * STAGE;
    float* xb = reinterpret_cast<float*>(scl + SR * SENT);
    uint64_t* bars = reinterpret_cast<uint64_t*>(xb + 4 * 1024);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int ch = warp >> 2, wt = warp & 3, wm = wt >> 1, wn = wt & 1;
    const int cs = a.K / 64 / kChains;
    const int myjobs = (a.jobs - static_cast<int>(blockIdx.x) + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
    const int total = myjobs * cs;
    unsigned long long c00 = 0, t00 = 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) c00 = clock64(), t00 = gtimer();
    if (threadIdx.x == 0) {
        for (int i = 0; i < ST; ++i) mbar_init(saddr(&bars[i]), 1), mbar_init(saddr(&bars[ST + i]), NW);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    auto job_mn = [&](int jl, int& m0, int& n0) {
        const int i = static_cast<int>(blockIdx.x) + jl * static_cast<int>(gridDim.x);
        const int per = a.gm * a.nt, grp = i / per, rem = i % per;
        const int gs = min(a.gm, a.mt - grp * a.gm);
        m0 = (grp * a.gm + rem % gs) * BM;
        n0 = (rem / gs) * BN;
    };
    auto issue = [&](int q) {
        const int ls = q % cs;
        int m0, n0;
        job_mn(q / cs, m0, n0);
        const int slot = q % ST;
        const uint32_t fb = saddr(&bars[slot]), dst = saddr(sm + slot * STAGE);
        const bool sc = (ls & 1) == 0;
        mbar_expect(fb, STAGE + (sc ? SENT : 0));
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int gs = c * cs + ls;   // the K step of chain c
            tma3(dst + c * AB, &tA, 0, 8 * gs, m0 / 16, fb);
            tma2(dst + 2 * AB + c * BB, &tB, 64 * gs, n0, fb);
            if (sc) tma2(saddr(scl + ((q >> 1) % SR) * SENT + c * BN * 16), &tS, 2 * gs, n0, fb);
        }
    };
    if (threadIdx.x == 0)
        for (int q = 0; q < min(ST, total); ++q) issue(q);

    float cur[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) cur[mi][ni][e] = 0.f;
    const int mj = lane >> 3, mr = lane & 7;
    const int xs = (g >> 1) & 3;
    constexpr uint32_t kX = 0x80808080u;
    for (int q = 0; q < total; ++q) {
        const int slot = q % ST, ls = q % cs;
        mbar_wait(saddr(&bars[slot]), static_cast<uint32_t>((q / ST) & 1));
        const uint8_t* As = sm + slot * STAGE + ch * AB;
        const uint8_t* Bs = sm + slot * STAGE + 2 * AB + ch * BB;
        const uint8_t* Ss = scl + ((q >> 1) % SR) * SENT + ch * BN * 16 + 4 * 2 * (ls & 1);
        const uint32_t abase = saddr(As) + (wm * MI) * 1024 + mr * 128;
#pragma unroll
        for (int i = 0; i < 2; ++i) {   // as k8g_tma
            uint32_t af[MI][4];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                ldsm4(abase + mi * 1024 + (((4 * i + mj) ^ mr) * 16), af[mi]);
#pragma unroll
                for (int e = 0; e < 4; ++e) af[mi][e] ^= kX;
            }
            uint32_t bf[NI][2];
            float s0[NI], s1[NI];
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const uint8_t* br = Bs + (wn * NI * 8 + ni * 8 + g) * 64 + 4 * (2 * i + (t & 1));
                bf[ni][0] = *reinterpret_cast<const uint32_t*>(br + (((t >> 1) ^ xs) * 16));
                bf[ni][1] = *reinterpret_cast<const uint32_t*>(br + (((2 + (t >> 1)) ^ xs) * 16));
                const int c2 = wn * NI * 8 + ni * 8 + 2 * t;
                s0[ni] = *reinterpret_cast<const float*>(Ss + c2 * 16 + 4 * i);
                s1[ni] = *reinterpret_cast<const float*>(Ss + (c2 + 1) * 16 + 4 * i);
            }
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) k8core::mma_s8g(cur[mi][ni], af[mi], bf[ni], s0[ni], s1[ni]);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(saddr(&bars[ST + slot]));
        if (threadIdx.x == 0) {
            const int rq = q - LAG;
            if (rq >= 0 && rq + ST < total) {
                mbar_wait(saddr(&bars[ST + rq % ST]), static_cast<uint32_t>((rq / ST) & 1));
                issue(rq + ST);
            }
        }
        if (ls == cs - 1) {
            int m0, n0;
            job_mn(q / cs, m0, n0);
            // Balanced hand-over: in round r each warp of the pair sends half an m16 tile it does not finish (chain 1
            // sends tiles 0-1, chain 0 tiles 2-3; 2 KiB per direction) and finishes the half it receives.
            float* xo = xb + wt * 1024 + ch * 512;          // what this warp sends
            const float* xi = xb + wt * 1024 + (1 - ch) * 512;   // what its partner sends
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int ms = (ch == 1 ? 0 : 2) + (r >> 1), mf = (ch == 1 ? 2 : 0) + (r >> 1), h = r & 1;
#pragma unroll
                for (int mm = 0; mm < 4; ++mm) {   // compile-time tile index: registers cannot be indexed at run time
                    if (mm != ms) continue;
#pragma unroll
                    for (int nj = 0; nj < 4; ++nj)
#pragma unroll
                        for (int e = 0; e < 4; ++e) xo[(nj * 4 + e) * 32 + lane] = cur[mm][4 * h + nj][e];
                }
                asm volatile("bar.sync %0, 64;" ::"r"(1 + wt) : "memory");
#pragma unroll
                for (int mm = 0; mm < 4; ++mm) {
                    if (mm != mf) continue;
                    const int r0 = m0 + (wm * MI + mm) * 16 + g;
                    const bool ok0 = r0 < a.M, ok8 = r0 + 8 < a.M;
                    const float sc0 = ok0 ? a.wscale[r0] : 0.f, sc8 = ok8 ? a.wscale[r0 + 8] : 0.f;
#pragma unroll
                    for (int nj = 0; nj < 4; ++nj)
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int ni = 4 * h + nj;
                            const bool ok = e >> 1 ? ok8 : ok0;
                            const float other = xi[(nj * 4 + e) * 32 + lane];
                            if (ok)
                                a.y[static_cast<size_t>(n0 + wn * NI * 8 + ni * 8 + 2 * t + (e & 1)) * a.ldy + r0 + 8 * (e >> 1)] =
                                    (cur[mm][ni][e] + other) * (e >> 1 ? sc8 : sc0);
                        }
                }
                asm volatile("bar.sync %0, 64;" ::"r"(1 + wt) : "memory");
            }
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                    for (int e = 0; e < 4; ++e) cur[mi][ni][e] = 0.f;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0 && a.clk) {
        a.clk[0] = clock64() - c00;
        a.clk[1] = gtimer() - t00;
    }
}

__global__ void count_diff(const uint32_t* a, const uint32_t* b, size_t n, unsigned long long* out) {
    unsigned long long c = 0;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        c += a[i] != b[i];
    if (c) atomicAdd(out, c);
}

PFN_cuTensorMapEncodeTiled_v12000 g_enc = nullptr;
unsigned long long* g_clk = nullptr;

CUtensorMap tmap(CUtensorMapDataType dt, int rank, void* p, const cuuint64_t* dims, const cuuint64_t* strides,
                 const cuuint32_t* box, CUtensorMapSwizzle sw) {
    CUtensorMap m;
    const cuuint32_t es[3] = {1, 1, 1};
    const CUresult r = g_enc(&m, dt, rank, p, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
        std::fprintf(stderr, "cuTensorMapEncodeTiled failed: %d\n", static_cast<int>(r));
        std::exit(1);
    }
    return m;
}

struct Problem {
    int M, K, N;
    const uint8_t* w8;   // K8 codes (fragment order), then the row scales
    const int8_t* q;     // activation codes [N][K], group order
    const float* xs;     // group scales [N][K / 32]
};

template <int WM, int WN, int MI, int NI, int ST, bool PARK, int LAG, int MODE = 0>
struct Variant {
    static constexpr int BM = WM * MI * 16, BN = WN * NI * 8, SR = (ST + 2) / 2;
    static constexpr int SMEM = ST * (BM * 64 + BN * 64) + SR * BN * 16 + 2 * ST * 8 + 1024;
    CUtensorMap tA, tB, tS;
    Args a;
    int grid = 0;
    void init(const Problem& p, float* y) {
        const cuuint64_t da[3] = {128, static_cast<cuuint64_t>(8 * (p.K / 64)), static_cast<cuuint64_t>(p.M / 16)};
        const cuuint64_t sa[2] = {128, static_cast<cuuint64_t>(p.K / 64) * 1024};
        const cuuint32_t ba[3] = {128, 8, static_cast<cuuint32_t>(BM / 16)};
        tA = tmap(CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<uint8_t*>(p.w8), da, sa, ba, CU_TENSOR_MAP_SWIZZLE_128B);
        const cuuint64_t db[2] = {static_cast<cuuint64_t>(p.K), static_cast<cuuint64_t>(p.N)};
        const cuuint64_t sb[1] = {static_cast<cuuint64_t>(p.K)};
        const cuuint32_t bb[2] = {64, static_cast<cuuint32_t>(BN)};
        tB = tmap(CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<int8_t*>(p.q), db, sb, bb, CU_TENSOR_MAP_SWIZZLE_64B);
        const cuuint64_t ds[2] = {static_cast<cuuint64_t>(p.K / 32), static_cast<cuuint64_t>(p.N)};
        const cuuint64_t ss[1] = {static_cast<cuuint64_t>(p.K / 32) * 4};
        const cuuint32_t bs[2] = {4, static_cast<cuuint32_t>(BN)};
        tS = tmap(CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, const_cast<float*>(p.xs), ds, ss, bs, CU_TENSOR_MAP_SWIZZLE_NONE);
        a.M = p.M, a.K = p.K, a.N = p.N, a.ldy = p.M;
        a.wscale = reinterpret_cast<const float*>(p.w8 + static_cast<size_t>(p.M) * p.K);
        a.y = y;
        a.mt = (p.M + BM - 1) / BM, a.nt = p.N / BN;
        a.gm = std::max(1, std::min(a.mt, static_cast<int>(6.0e6 / (static_cast<double>(BM) * p.K))));
        a.jobs = a.mt * a.nt;
        a.clk = g_clk;
        grid = std::min(a.jobs, 48);
        CK(cudaFuncSetAttribute(k8g_tma<WM, WN, MI, NI, ST, PARK, LAG, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    }
    void run(cudaStream_t s) const {
        k8g_tma<WM, WN, MI, NI, ST, PARK, LAG, MODE><<<grid, WM * WN * 32, SMEM, s>>>(tA, tB, tS, a);
        CK(cudaGetLastError());
    }
};

template <int ST, int LAG>
struct VariantS {
    static constexpr int BM = 128, BN = 128, SR = (ST + 2) / 2;
    static constexpr int SMEM = ST * 2 * (BM * 64 + BN * 64) + SR * 2 * BN * 16 + 16384 + 2 * ST * 8 + 1024;
    Variant<2, 2, 4, 8, 2, true, 0> base;   // its maps and job grid have the same 128 x 128 tiles
    void init(const Problem& p, float* y) {
        base.init(p, y);
        CK(cudaFuncSetAttribute(k8g_split<ST, LAG>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    }
    void run(cudaStream_t s) const {
        k8g_split<ST, LAG><<<base.grid, 256, SMEM, s>>>(base.tA, base.tB, base.tS, base.a);
        CK(cudaGetLastError());
    }
};

double median_ms(const std::function<void(cudaStream_t)>& record, int reps = 10) {
    CK(cudaDeviceSynchronize());
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaGraph_t gr;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    record(s);
    CK(cudaStreamEndCapture(s, &gr));
    CK(cudaGraphInstantiate(&ge, gr, 0));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    std::vector<double> ms;
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(e0, s));
        CK(cudaGraphLaunch(ge, s));
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        float f = 0;
        CK(cudaEventElapsedTime(&f, e0, e1));
        ms.push_back(f);
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(gr));
    CK(cudaStreamDestroy(s));
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

}  // namespace

int main(int argc, char** argv) {
    int M = 12352, K = 2048;   // the fused GDN in_proj [a; b; qkv; z]; M=.. K=.. for other matrices of 2 chains
    std::vector<int> ns;
    bool diag = false, prof = false, few = false;   // diag: the MODE variants too; prof: one run each, no timing
                                                    // (ncu); few: only today's tiles and the split kernel
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "diag")) diag = true;
        else if (!std::strcmp(argv[i], "prof")) prof = true;
        else if (!std::strcmp(argv[i], "few")) few = true;
        else if (!std::strncmp(argv[i], "M=", 2)) M = std::atoi(argv[i] + 2);
        else if (!std::strncmp(argv[i], "K=", 2)) K = std::atoi(argv[i] + 2);
        else ns.push_back(std::atoi(argv[i]));
    }
    if (ns.empty()) ns = {8192};
    const int NMAX = *std::max_element(ns.begin(), ns.end());
    if (prod8_chains(M, K) != kChains) {
        std::printf("FAIL prod8_chains(%d, %d) = %d, the lab kernel assumes %d\n", M, K, prod8_chains(M, K), kChains);
        return 1;
    }
    cudaDriverEntryPointQueryResult qr;
    CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&g_enc), 12000,
                                        cudaEnableDefault, &qr));
    if (!g_enc || qr != cudaDriverEntryPointSuccess) {
        std::printf("FAIL no cuTensorMapEncodeTiled\n");
        return 1;
    }

    // Weights: int8 codes ~ N(0, 20) clamped (real K8 rows: amax / rms 5-8), stored excess-128; random row scales.
    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint8_t> hw(k8_bytes(M, K));
    for (size_t i = 0; i < static_cast<size_t>(M) * K; ++i)
        hw[i] = static_cast<uint8_t>(128 + std::max(-127, std::min(127, static_cast<int>(std::lround(20.f * nd(rng))))));
    std::vector<float> hsc(M);
    for (int r = 0; r < M; ++r) hsc[r] = 1e-3f * (0.5f + std::uniform_real_distribution<float>(0.f, 1.f)(rng));
    std::memcpy(hw.data() + static_cast<size_t>(M) * K, hsc.data(), 4ull * M);
    // Activations: N(0, 1) bf16 rows, every 97th value x8 (outliers), through the engine's quantizer.
    std::vector<uint16_t> hx(static_cast<size_t>(NMAX) * K);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = to_bf16(nd(rng) * (i % 97 == 0 ? 8.f : 1.f));

    uint8_t* w8;
    uint16_t* x;
    int8_t* q;
    float *xs, *y0, *y1;
    unsigned long long* cnt;
    CK(cudaMalloc(&w8, hw.size()));
    CK(cudaMemcpy(w8, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&x, hx.size() * 2));
    CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&q, static_cast<size_t>(NMAX) * K));
    CK(cudaMalloc(&xs, static_cast<size_t>(NMAX) * (K / 32) * 4));
    CK(cudaMalloc(&y0, static_cast<size_t>(NMAX) * M * 4));
    CK(cudaMalloc(&y1, static_cast<size_t>(NMAX) * M * 4));
    CK(cudaMalloc(&cnt, 8));
    CK(cudaMalloc(&g_clk, 16));
    CK(prod8g_quantize(XFmt::x16, x, K, K, q, K, xs, NMAX, nullptr, nullptr, false));
    CK(cudaDeviceSynchronize());
    K8Matrix km{M, K, kChains, w8, reinterpret_cast<const float*>(w8 + static_cast<size_t>(M) * K)};

    // Host check of today's tiles at a few hundred values (the exact arithmetic of k8.h prod8g), so that "equal to
    // today's tiles" below means "equal to the definition".
    std::vector<int8_t> hq(static_cast<size_t>(NMAX) * K);
    std::vector<float> hxs(static_cast<size_t>(NMAX) * (K / 32));
    CK(cudaMemcpy(hq.data(), q, hq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hxs.data(), xs, hxs.size() * 4, cudaMemcpyDeviceToHost));
    int fails = 0;
    {
        const int N = NMAX;
        CK(prod8g_rows(km, q, K, xs, y0, M, N, nullptr, nullptr, false, Prod8RowsLaunch{64, 4}));
        CK(cudaDeviceSynchronize());
        std::vector<float> got(1);
        int bad = 0;
        for (int it = 0; it < 400; ++it) {
            const int n = static_cast<int>(rng() % N), r = it < 16 ? M - 1 - it : static_cast<int>(rng() % M);
            float acc[kChains] = {};
            for (int gi = 0; gi < K / 32; ++gi) {
                int s = 0;
                for (int v = 0; v < 32; ++v) {
                    const int k = 32 * gi + v, step = k >> 6, w = k & 63, i = w >> 5, ww = w & 31;
                    const int8_t a = hq[static_cast<size_t>(n) * K + step * 64 + 16 * (ww >> 3) + 8 * i + (ww & 7)];
                    s += (static_cast<int>(hw[k8_offset(r, k, K)]) - 128) * a;
                }
                float& c = acc[gi / (K / 32 / kChains)];
                c = std::fmaf(static_cast<float>(s), hxs[static_cast<size_t>(n) * (K / 32) + gi], c);
            }
            const float want = (acc[0] + acc[1]) * hsc[r];
            CK(cudaMemcpy(got.data(), y0 + static_cast<size_t>(n) * M + r, 4, cudaMemcpyDeviceToHost));
            uint32_t ua, ub;
            std::memcpy(&ua, &want, 4);
            std::memcpy(&ub, &got[0], 4);
            bad += ua != ub;
        }
        std::printf("CHECK today's prod8g tiles (shape 4) == host definition at 400 values: %s (%d differ)\n",
                    bad ? "FAIL" : "ok", bad);
        fails += bad != 0;
    }

    Variant<2, 4, 4, 8, 3, true, 1> v1;    // 128 x 256, 64 x 64 warps, 3 stages, refill one step behind
    Variant<2, 4, 4, 8, 3, true, 0> v1b;   // the same, refill right behind
    Variant<4, 2, 4, 8, 3, true, 1> v2;    // 256 x 128, 64 x 64 warps
    Variant<2, 4, 4, 4, 5, false, 1> v3;   // 128 x 128, 64 x 32 warps (today's tile shape), 5 stages, chain stack in registers
    VariantS<2, 0> s1;   // chain split, 128 x 128, 64 x 64 warps, 2 stages of both chains
    Variant<2, 4, 4, 8, 3, true, 0, 1> d1;   // diagnosis: no waits (compute + shared loads alone)
    Variant<2, 4, 4, 8, 3, true, 0, 2> d2;   // diagnosis: int32 sums, no per-group conversion
    Variant<2, 4, 4, 8, 3, true, 0, 3> d5;   // diagnosis: no parking traffic
    Variant<2, 4, 4, 4, 5, false, 1, 1> d3;
    Variant<2, 4, 4, 4, 5, false, 1, 2> d4;
    struct V {
        std::string name;
        std::function<void(int N, float* y)> init;
        std::function<void(cudaStream_t)> run;
        bool check = true;
    };
    std::vector<V> vs;
    if (!few) {
    vs.push_back({"tma 128x256 w64x64 st3 lag1", [&](int N, float* y) { v1.init({M, K, N, w8, q, xs}, y); }, [&](cudaStream_t s) { v1.run(s); }});
    vs.push_back({"tma 128x256 w64x64 st3 lag0", [&](int N, float* y) { v1b.init({M, K, N, w8, q, xs}, y); }, [&](cudaStream_t s) { v1b.run(s); }});
    vs.push_back({"tma 256x128 w64x64 st3 lag1", [&](int N, float* y) { v2.init({M, K, N, w8, q, xs}, y); }, [&](cudaStream_t s) { v2.run(s); }});
    vs.push_back({"tma 128x128 w64x32 st5 lag1", [&](int N, float* y) { v3.init({M, K, N, w8, q, xs}, y); }, [&](cudaStream_t s) { v3.run(s); }});
    }
    vs.push_back({"split 128x128 w64x64 st2 lag0", [&](int N, float* y) { s1.init({M, K, N, w8, q, xs}, y); }, [&](cudaStream_t s) { s1.run(s); }});
    int libn = 0;   // the server's form: prod8g_rows with its default shape (6 = src/kern/prod/k8tma.cu), PDL
    float* liby = nullptr;
    vs.push_back({"server prod8g_rows (default)", [&](int N, float* y) { libn = N, liby = y; },
                  [&](cudaStream_t s) { CK(prod8g_rows(km, q, K, xs, liby, M, libn, nullptr, s, true)); }});
    if (diag) {
        vs.push_back({"diag 128x256 no waits", [&](int N, float* y) { d1.init({M, K, N, w8, q, xs}, y); }, [&](cudaStream_t s) { d1.run(s); }, false});
        vs.push_back({"diag 128x256 int32 sums", [&](int N, float* y) { d2.init({M, K, N, w8, q, xs}, y); }, [&](cudaStream_t s) { d2.run(s); }, false});
        vs.push_back({"diag 128x256 no parking", [&](int N, float* y) { d5.init({M, K, N, w8, q, xs}, y); }, [&](cudaStream_t s) { d5.run(s); }, false});
        vs.push_back({"diag 128x128 no waits", [&](int N, float* y) { d3.init({M, K, N, w8, q, xs}, y); }, [&](cudaStream_t s) { d3.run(s); }, false});
        vs.push_back({"diag 128x128 int32 sums", [&](int N, float* y) { d4.init({M, K, N, w8, q, xs}, y); }, [&](cudaStream_t s) { d4.run(s); }, false});
    }

    for (int N : ns) {
        CK(prod8g_rows(km, q, K, xs, y0, M, N, nullptr, nullptr, false, Prod8RowsLaunch{64, 4}));
        for (auto& v : vs) {
            CK(cudaMemset(y1, 0xff, static_cast<size_t>(N) * M * 4));
            v.init(N, y1);
            v.run(nullptr);
            if (!v.check) continue;
            CK(cudaMemset(cnt, 0, 8));
            count_diff<<<192, 256>>>(reinterpret_cast<const uint32_t*>(y0), reinterpret_cast<const uint32_t*>(y1),
                                     static_cast<size_t>(N) * M, cnt);
            CK(cudaGetLastError());
            unsigned long long d = 0;
            CK(cudaMemcpy(&d, cnt, 8, cudaMemcpyDeviceToHost));
            std::printf("CHECK N=%d %-30s == today's tiles on all %zu values: %s (%llu differ)\n", N, v.name.c_str(),
                        static_cast<size_t>(N) * M, d ? "FAIL" : "ok", d);
            fails += d != 0;
        }
    }
    if (fails) {
        std::printf("FAIL %d checks\n", fails);
        return 1;
    }
    if (prof) {
        CK(cudaDeviceSynchronize());
        std::printf("PASS (prof: one run each above)\n");
        return 0;
    }

    for (int N : ns) {
        const double fl = 2.0 * M * K * N;
        constexpr int P = 4, R = 5;
        std::vector<std::pair<std::string, std::function<void(cudaStream_t)>>> f;
        f.push_back({"today tiles", [&](cudaStream_t s) { CK(prod8g_rows(km, q, K, xs, y0, M, N, nullptr, s, true, Prod8RowsLaunch{64, 4})); }});
        f.push_back({"quant", [&](cudaStream_t s) { CK(prod8g_quantize(XFmt::x16, x, K, K, q, K, xs, N, nullptr, s, true)); }});
        for (auto& v : vs) {
            v.init(N, y1);
            f.push_back({v.name, v.run});
        }
        std::vector<std::vector<double>> ms(f.size());
        for (int it = 0; it < R; ++it)   // the order rotates per round: heat builds up within a round
            for (size_t j = 0; j < f.size(); ++j) {
                const size_t i = (j + it) % f.size();
                ms[i].push_back(median_ms([&](cudaStream_t s) {
                                    for (int p = 0; p < P; ++p) f[i].second(s);
                                }) / P);
            }
        std::vector<double> med(f.size());
        const auto raw = ms;
        for (size_t i = 0; i < f.size(); ++i) {
            std::sort(ms[i].begin(), ms[i].end());
            med[i] = ms[i][R / 2];
        }
        const double qms = med[1];
        std::printf("N=%d, %d x %d, median of %d interleaved rounds (each the median of 10 graphs of %d calls); quant %.1f us\n",
                    N, M, K, R, P, qms * 1e3);
        for (size_t i = 0; i < f.size(); ++i) {
            if (i == 1) continue;
            double mhz = 0;
            if (i >= 2) {   // one more run of the variant: block 0's clock64 over globaltimer = the SM clock under load
                unsigned long long c[2] = {};
                CK(cudaMemset(g_clk, 0, 16));
                f[i].second(nullptr);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(c, g_clk, 16, cudaMemcpyDeviceToHost));
                mhz = c[1] ? 1e3 * static_cast<double>(c[0]) / static_cast<double>(c[1]) : 0;
            }
            std::printf("RESULT N=%-5d %-30s | %7.3f ms | %6.1f TOPS | with quant %6.1f TOPS | %4.0f MHz | rounds", N,
                        f[i].first.c_str(), med[i], fl / (med[i] * 1e-3) / 1e12, fl / ((med[i] + qms) * 1e-3) / 1e12, mhz);
            for (double m : raw[i]) std::printf(" %.3f", m);
            std::printf("\n");
        }
    }
    std::printf("PASS (M=%d K=%d)\n", M, K);
    return 0;
}
