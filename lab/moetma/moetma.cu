// moetma.cu - lever 24's lab: does a warp-specialised routed-expert kernel beat today's k4x2 prompt kernel
// (src/kern/moe moe_a8_prompt.cuh, form kK4) at the real shapes? Producer warps (1-4) fill a ring of shared-memory
// stages (cp.async or bulk copies, completion on mbarriers), consumer warps only compute and release a stage with one
// mbarrier arrive: no CTA barrier anywhere. Same arithmetic as kK4 (per K step term 0's mma, then term 1's, one chain),
// so h and y must be the library's bits: the program runs the library's routed stage on the same weights, rows and
// forced routing and compares byte for byte (exit 1 on any difference), then times both.
//
// usage: moetma [rows=8192] [routing=all|uniform|k4like|skew] [quick|diag|full] [set=1]
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <type_traits>
#include <cstdint>
#include <string>
#include <vector>

#include "lab/common/lab.h"
#include "src/kern/moe/moe.h"
#include "src/kern/prod/ptx.cuh"

using namespace fp4::kern;

namespace {

constexpr int kA4X = moe_a4_row_bytes(kMoeHidden), kA4H = moe_a4_row_bytes(kMoeInner);   // 2,304 and 576
constexpr int kSMs = 48;

// ---- single instructions (the library's moe_a8.cuh forms) ------------------------------------------------------------
__device__ __forceinline__ void mma_fp4(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa,
                                        uint32_t sb) {
    asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}
__device__ __forceinline__ uint32_t e2m1x4(float a0, float a1, float b0, float b1) {
    uint32_t d;
    asm("{ .reg .b8 x, y; .reg .b16 h; cvt.rn.satfinite.e2m1x2.f32 x, %2, %1; cvt.rn.satfinite.e2m1x2.f32 y, %4, %3; "
        "mov.b16 h, {x, y}; cvt.u32.u16 %0, h; }"
        : "=r"(d)
        : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
    return d;
}
__device__ __forceinline__ uint32_t e4m3x2_from_f32(float lo, float hi) {
    uint16_t d;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(hi), "f"(lo));
    return d;
}
__device__ __forceinline__ uint32_t k4_scale(float m, float s, float r6, float& q, float& inv) {
    const uint32_t kb = e4m3x2_from_f32(__fmul_rn(m, r6), 0.f) & 0xffu;
    q = __fmul_rn(__half2float(__ushort_as_half(static_cast<uint16_t>(ptx::e4m3x2_to_f16x2(kb) & 0xffffu))), s);
    inv = q > 0.f ? __frcp_rn(q) : 0.f;
    return kb;
}
__device__ __forceinline__ void k4_residual(uint32_t c, float q, float& v0, float& v1) {
    const uint32_t d = ptx::e2m1x2_to_f16x2(c);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&d));
    v0 = __fmaf_rn(-f.x, q, v0);
    v1 = __fmaf_rn(-f.y, q, v1);
}
__device__ __forceinline__ float h16r(float h) { return __half2float(__float2half_rn(h)); }
__device__ __forceinline__ float silu(float z) { return z / (1.0f + expf(-z)); }
__device__ __forceinline__ uint16_t to_f16(float v) { return __half_as_ushort(__float2half_rn(v)); }

// ---- copies and mbarriers ------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t saddr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cpa16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpa16h(uint32_t dst, const void* src, uint64_t pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "l"(pol) : "memory");
}
// The mbarrier counts one arrival when every earlier cp.async of this thread has landed (.noinc: the init count
// includes these arrivals).
__device__ __forceinline__ void cpa_arrive(uint32_t bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void minit(uint32_t bar, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(n) : "memory");
}
__device__ __forceinline__ void marrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mexpect(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mwait(uint32_t bar, uint32_t parity) {
    asm volatile(
        "{\n .reg .pred p;\n W_%=:\n"
        " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        " @!p bra W_%=;\n}" ::"r"(bar),
        "r"(parity)
        : "memory");
}
__device__ __forceinline__ void bulkh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(dst),
                 "l"(src), "r"(bytes), "r"(bar), "l"(pol)
                 : "memory");
}
__device__ __forceinline__ uint64_t evict_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

// ---- x -> k4x2 rows: the library's xq4_kernel, unchanged (so both sides time the same quantiser) -------------------
__global__ void __launch_bounds__(256) xq4_kernel(const uint16_t* xh, int ldx, int n, float s, float r6, uint8_t* xq) {
    const int r = blockIdx.x;
    if (r >= n) return;
    const int i = threadIdx.x, st = i >> 3, j = i & 7, lane = i & 31;
    const uint4 u = *reinterpret_cast<const uint4*>(xh + static_cast<size_t>(r) * ldx + 8 * i);
    const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
    float v[8];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&uw[p]));
        v[2 * p] = f.x, v[2 * p + 1] = f.y;
    }
    uint8_t* row = xq + static_cast<size_t>(r) * kA4X;
    uint32_t kb[2];
#pragma unroll
    for (int term = 0; term < 2; ++term) {
        float a = 0.f;
#pragma unroll
        for (int p = 0; p < 8; ++p) a = fmaxf(a, fabsf(v[p]));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
        float q, inv;
        kb[term] = k4_scale(a, s, r6, q, inv);
        const uint32_t c = e2m1x4(__fmul_rn(v[0], inv), __fmul_rn(v[1], inv), __fmul_rn(v[2], inv), __fmul_rn(v[3], inv)) |
                           e2m1x4(__fmul_rn(v[4], inv), __fmul_rn(v[5], inv), __fmul_rn(v[6], inv), __fmul_rn(v[7], inv)) << 16;
        *reinterpret_cast<uint32_t*>(row + st * 64 + 16 * (j & 3) + 4 * (j >> 2) + 8 * term) = c;
        if (term == 0)
#pragma unroll
            for (int p = 0; p < 4; ++p) k4_residual(c >> (8 * p), q, v[2 * p], v[2 * p + 1]);
    }
    const int base = lane & ~7;
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        w0 |= __shfl_sync(0xffffffffu, kb[0], base + 2 * b) << (8 * b);
        w1 |= __shfl_sync(0xffffffffu, kb[1], base + 2 * b) << (8 * b);
    }
    if (j == 0) *reinterpret_cast<uint2*>(row + kMoeHidden + (st >> 2) * 32 + (st & 3) * 8) = make_uint2(w0, w1);
}

// f(integral_constant<int, n>) for 1 <= n <= N (nothing for n = 0).
template <int N, class F>
__device__ __forceinline__ void dispatch(int n, F& f) {
    if constexpr (N > 0) {
        if (n == N) f(std::integral_constant<int, N>{});
        else dispatch<N - 1>(n, f);
    }
}

// ---- the warp-specialised kernel -------------------------------------------------------------------------------------
// A task = BM weight rows (m16 tiles m16 .. m16 + BM / 16 - 1) x up to BN columns (n0 .. n0 + nc - 1 of expert e,
// slots base + n0 ..), the whole K. The CTA's WR x WC consumer warps hold MI m16 tiles x NI n8 tiles each; warp
// WR WC is the producer. A stage holds KS steps of 64 values: A codes [BM/16][KS][512] (fragment order, as stored),
// B codes [KS][BN][64] (the k4x2 rows' step blocks); the block scales of 4 steps (A [BM/16][256] as stored, B
// [2][BN][16]) sit in a ring of RS slots written with the stage of the group's first step (RS is large enough that
// a slot is reused only after every stage of its group was released).
// AM: 0 everything by cp.async, 1 the weights by bulk copies (one per m16 tile and stage), 2 as 0 with an L2
// evict-first hint on the weights.
template <int MI_, int NI_, int WR_, int WC_, int KS_, int S_, int MINB_, bool DOWN_, int AM_, int NP_ = 1, int ORD_ = 0>
struct Cfg {
    static constexpr int MI = MI_, NI = NI_, WR = WR_, WC = WC_, KS = KS_, S = S_, MINB = MINB_, AM = AM_, NP = NP_, ORD = ORD_;
    static constexpr bool DOWN = DOWN_;
    static constexpr int NCW = WR * WC, NT = 32 * (NCW + NP), PT = 32 * NP;
    static constexpr int BM = 16 * MI * WR, BN = 8 * NI * WC, TM = BM / 16;
    static constexpr int K = DOWN ? kMoeInner : kMoeHidden, NST = K / 64, MROWS = DOWN ? kMoeHidden : 2 * kMoeInner;
    static constexpr int AB = TM * KS * 512, BB = KS * BN * 64, STAGE = AB + BB;
    static constexpr int SAB = TM * 256, SBB = BN * 32, SLOT = SAB + SBB;
    static constexpr int RS = (3 + (S - 1) * KS) / 4 + 1;
    static constexpr int OFF_SL = S * STAGE, OFF_PTR = OFF_SL + RS * SLOT, OFF_BAR = OFF_PTR + 2 * BN * 8;
    static constexpr int SMEM = OFF_BAR + 2 * S * 8;
    static constexpr size_t CB = DOWN ? kMoeDnCodeBytes : kMoeGuCodeBytes, SBY = DOWN ? kMoeDnScaleBytes : kMoeGuScaleBytes;
    static_assert(MI % 2 == 0 && 4 % KS == 0 && MROWS % BM == 0);
};

struct KParams {
    const int4* tasks;   // x = e | m16 << 8 | nc << 16, y = n0, z = base
    int ntasks;
    const uint8_t* codes;
    const uint8_t* scales;
    const float* s2;
    const uint8_t* act;   // gate+up: x rows (by token), down: h rows (by slot)
    const int* spair;
    uint8_t* hq;
    uint16_t* y;
    float su;    // the product's activation unit: sx (gate+up), sh (down)
    float sh, r6h;
    int mode;    // diagnosis (garbage outputs): bit 0 the consumers skip the mma, bit 1 the producers copy nothing
};

template <class C>
__global__ void __launch_bounds__(C::NT, C::MINB) ws_kernel(KParams p) {
    constexpr int MI = C::MI, NI = C::NI, KS = C::KS, S = C::S;
    extern __shared__ __align__(128) uint8_t sm[];
    const uint32_t sb = saddr(sm);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint32_t full0 = sb + C::OFF_BAR, empty0 = full0 + S * 8;
    if (tid == 0) {
        for (int s = 0; s < S; ++s) minit(full0 + 8 * s, C::PT + (C::AM == 1)), minit(empty0 + 8 * s, C::NCW);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int G = static_cast<int>(gridDim.x);

    if (warp >= C::NCW) {   // ---- producers: NP warps share every stage's copies
        const int pl = tid - 32 * C::NCW;
        uint64_t pol = 0;
        if constexpr (C::AM != 0) pol = evict_first();
        const bool copy = !(p.mode & 2);
        int gs = 0, kk = 0;
        for (int k = static_cast<int>(blockIdx.x); k < p.ntasks; k += G, ++kk) {
            const int4 tk = p.tasks[k];
            const int e = tk.x & 255, m16 = (tk.x >> 8) & 255, nc = tk.x >> 16, n0 = tk.y, base = tk.z;
            // the task's column rows, in a table of two slots (a producer warp may still read the last task's)
            const uint8_t** tab = reinterpret_cast<const uint8_t**>(sm + C::OFF_PTR) + (kk & 1) * C::BN;
            for (int c = pl; c < C::BN; c += C::PT) {
                const uint8_t* r = nullptr;
                if (c < nc) {
                    const int slot = base + n0 + c;
                    r = C::DOWN ? p.act + static_cast<size_t>(slot) * kA4H : p.act + static_cast<size_t>(p.spair[slot] >> 3) * kA4X;
                }
                tab[c] = r;
            }
            asm volatile("bar.sync 1, %0;" ::"n"(C::PT) : "memory");
            const uint8_t* wc = p.codes + e * C::CB + static_cast<size_t>(m16) * C::NST * 512;
            const uint8_t* ws = p.scales + e * C::SBY + static_cast<size_t>(m16) * (C::NST / 4) * 256;
            for (int st = 0; st < C::NST; st += KS, ++gs) {
                const int slot = gs % S;
                const uint32_t full = full0 + 8 * slot;
                if (gs >= S) mwait(empty0 + 8 * slot, ((gs / S) - 1) & 1);
                const uint32_t A = sb + slot * C::STAGE, B = A + C::AB;
                const bool grp = (st & 3) == 0;
                const uint32_t SL = sb + C::OFF_SL + ((gs * KS / 4) % C::RS) * C::SLOT;
                if (copy) {
                    if constexpr (C::AM == 1) {
                        if (pl == 0) mexpect(full, C::TM * KS * 512 + (grp ? C::TM * 256 : 0));
                        for (int i = pl; i < C::TM; i += C::PT) {
                            bulkh(A + i * KS * 512, wc + static_cast<size_t>(i) * C::NST * 512 + st * 512, KS * 512, full, pol);
                            if (grp) bulkh(SL + i * 256, ws + i * (C::NST / 4) * 256 + (st / 4) * 256, 256, full, pol);
                        }
                    } else {
#pragma unroll 4
                        for (int q = pl; q < C::TM * KS * 32; q += C::PT) {   // 32 lanes = 512 contiguous bytes
                            const int tile = q / (KS * 32), r = q % (KS * 32);
                            const uint8_t* src = wc + static_cast<size_t>(tile) * C::NST * 512 + st * 512 + r * 16;
                            if constexpr (C::AM == 2) cpa16h(A + q * 16, src, pol);
                            else cpa16(A + q * 16, src);
                        }
                        if (grp)
                            for (int q = pl; q < C::TM * 16; q += C::PT) {
                                const uint8_t* src = ws + (q >> 4) * (C::NST / 4) * 256 + (st / 4) * 256 + (q & 15) * 16;
                                if constexpr (C::AM == 2) cpa16h(SL + q * 16, src, pol);
                                else cpa16(SL + q * 16, src);
                            }
                    }
                    // B: KS * 4 consecutive lanes take one column's KS * 64 contiguous bytes (whole sectors per request)
                    constexpr int CH = KS * 4;
#pragma unroll 4
                    for (int q = pl; q < C::BN * CH; q += C::PT) {
                        const int c = q / CH, ch = q % CH;
                        const uint8_t* r = tab[c];
                        if (r) cpa16(B + ((ch >> 2) * C::BN + c) * 64 + (ch & 3) * 16, r + st * 64 + ch * 16);
                    }
                    if (grp)
                        for (int q = pl; q < C::BN * 2; q += C::PT) {
                            const int c = q >> 1, h = q & 1;
                            const uint8_t* r = tab[c];
                            if (r) cpa16(SL + C::SAB + h * C::BN * 16 + c * 16, r + C::K + (st / 4) * 32 + h * 16);
                        }
                } else if constexpr (C::AM == 1) {
                    if (pl == 0) mexpect(full, 0);
                }
                cpa_arrive(full);
            }
        }
        return;
    }

    // ---- consumers
    const int wr = warp % C::WR, wcl = warp / C::WR, g = lane >> 2, t = lane & 3;
    const int colw = wcl * NI * 8;
    float cur[MI][NI][4];
    int gs = 0;
    for (int k = static_cast<int>(blockIdx.x); k < p.ntasks; k += G) {
        const int4 tk = p.tasks[k];
        const int e = tk.x & 255, m16 = (tk.x >> 8) & 255, nc = tk.x >> 16, n0 = tk.y, base = tk.z;
        const int na = min(NI, max(0, (nc - colw + 7) >> 3));
        const float sck = __fmul_rn(p.s2[e], p.su);
        int sp[NI][2];
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int pp = 0; pp < 2; ++pp) {
                const int c = colw + ni * 8 + 2 * t + pp;
                sp[ni][pp] = C::DOWN && c < nc ? p.spair[base + n0 + c] : 0;
            }
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) cur[mi][ni][0] = cur[mi][ni][1] = cur[mi][ni][2] = cur[mi][ni][3] = 0.f;
        for (int st = 0; st < C::NST; st += KS, ++gs) {
            const int slot = gs % S;
            mwait(full0 + 8 * slot, (gs / S) & 1);
            const uint8_t* As = sm + slot * C::STAGE;
            const uint8_t* Bs = As + C::AB;
            const uint8_t* SL = sm + C::OFF_SL + ((gs * KS / 4) % C::RS) * C::SLOT;
#pragma unroll
            for (int s = 0; s < KS; ++s) {
                const int ss = (st + s) & 3;
                uint32_t A[MI][4], sa[MI];
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    const int tl = wr * MI + mi;
                    const uint4 wv = *reinterpret_cast<const uint4*>(As + (tl * KS + s) * 512 + lane * 16);
                    A[mi][0] = wv.x, A[mi][1] = wv.y, A[mi][2] = wv.z, A[mi][3] = wv.w;
                    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(SL + tl * 256 + 2 * g * 16 + ss * 4);
                    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(SL + tl * 256 + (2 * g + 1) * 16 + ss * 4);
                    sa[mi] = __byte_perm(w0, w1, (t & 1) ? 0x7362u : 0x5140u);
                }
                if (p.mode & 1) continue;
                // NN = the warp's live n8 tiles, a compile-time count (as the library dispatches it), so ptxas may
                // interleave the independent mma freely; per output the order stays term 0, term 1, steps ascending.
                auto mmas = [&](auto nn) {
                    constexpr int NN = decltype(nn)::value;
                    if constexpr (C::ORD == 0) {
#pragma unroll
                        for (int ni = 0; ni < NN; ++ni) {
                            const int col = colw + ni * 8 + g;
                            const uint4 bv = *reinterpret_cast<const uint4*>(Bs + (s * C::BN + col) * 64 + t * 16);
                            const uint2 sbv = *reinterpret_cast<const uint2*>(SL + C::SAB + (ss >> 1) * C::BN * 16 + col * 16 + (ss & 1) * 8);
#pragma unroll
                            for (int mi = 0; mi < MI; ++mi) mma_fp4(cur[mi][ni], A[mi], bv.x, bv.y, sa[mi], sbv.x);
#pragma unroll
                            for (int mi = 0; mi < MI; ++mi) mma_fp4(cur[mi][ni], A[mi], bv.z, bv.w, sa[mi], sbv.y);
                        }
                    } else {
                        uint4 bv[NN];
                        uint2 sbv[NN];
#pragma unroll
                        for (int ni = 0; ni < NN; ++ni) {
                            const int col = colw + ni * 8 + g;
                            bv[ni] = *reinterpret_cast<const uint4*>(Bs + (s * C::BN + col) * 64 + t * 16);
                            sbv[ni] = *reinterpret_cast<const uint2*>(SL + C::SAB + (ss >> 1) * C::BN * 16 + col * 16 + (ss & 1) * 8);
                        }
#pragma unroll
                        for (int ni = 0; ni < NN; ++ni)
#pragma unroll
                            for (int mi = 0; mi < MI; ++mi) mma_fp4(cur[mi][ni], A[mi], bv[ni].x, bv[ni].y, sa[mi], sbv[ni].x);
#pragma unroll
                        for (int ni = 0; ni < NN; ++ni)
#pragma unroll
                            for (int mi = 0; mi < MI; ++mi) mma_fp4(cur[mi][ni], A[mi], bv[ni].z, bv[ni].w, sa[mi], sbv[ni].y);
                    }
                };
                dispatch<NI>(na, mmas);
            }
            __syncwarp();
            if (lane == 0) marrive(empty0 + 8 * slot);
        }
        if constexpr (C::DOWN) {   // y f16 by pair, whole sectors per store (the library's kK4 down epilogue)
            const int src = ((2 * g) & 7) * 4 + t;
            const uint32_t sel = g < 4 ? 0x5410u : 0x7632u;
#pragma unroll
            for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                for (int pp = 0; pp < 2; ++pp) {
                    const int c = colw + ni * 8 + 2 * t + pp;
                    const bool ok = c < nc;
                    const size_t o = ok ? static_cast<size_t>(sp[ni][pp]) * kMoeHidden + 16 * (m16 + wr * MI) + 2 * g : 0;
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi) {
                        const uint32_t own = static_cast<uint32_t>(to_f16(sck * cur[mi][ni][pp])) |
                                             static_cast<uint32_t>(to_f16(sck * cur[mi][ni][pp + 2])) << 16;
                        const uint32_t x = __shfl_sync(0xffffffffu, own, src), z = __shfl_sync(0xffffffffu, own, src + 4);
                        if (ok) *reinterpret_cast<uint32_t*>(p.y + o + 16 * mi) = __byte_perm(x, z, sel);
                    }
                }
        } else {   // h as two NVFP4 terms (the library's kK4 gate+up epilogue), per 32-row group = one 16-unit block
#pragma unroll
            for (int gi = 0; gi < MI / 2; ++gi) {
                const int T0 = m16 + wr * MI + 2 * gi;
                const int m = T0 >> 3, w = (T0 >> 1) & 3;
                const int tm = g >> 2, pc = (g >> 1) & 1, hm = g & 1;
                const int woff = m * 64 + 16 * ((2 * w + hm) & 3) + 4 * (w >> 1) + 8 * tm;
                const int soff = kMoeInner + (m >> 2) * 32 + (m & 3) * 8 + 4 * (g >> 1) + w;
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    float v[2][2];
#pragma unroll
                    for (int pp = 0; pp < 2; ++pp)
#pragma unroll
                        for (int mi = 0; mi < 2; ++mi)
                            v[pp][mi] = h16r(silu(sck * cur[2 * gi + mi][ni][pp]) * (sck * cur[2 * gi + mi][ni][pp + 2]));
                    uint32_t nib = 0, kbs = 0;
#pragma unroll
                    for (int term = 0; term < 2; ++term) {
                        float a0 = fmaxf(fabsf(v[0][0]), fabsf(v[0][1])), a1 = fmaxf(fabsf(v[1][0]), fabsf(v[1][1]));
#pragma unroll
                        for (int o = 4; o <= 16; o <<= 1) {
                            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
                            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
                        }
                        float q0, i0, q1, i1;
                        kbs |= (k4_scale(a0, p.sh, p.r6h, q0, i0) | k4_scale(a1, p.sh, p.r6h, q1, i1) << 8) << (16 * term);
                        const uint32_t c = e2m1x4(__fmul_rn(v[0][0], i0), __fmul_rn(v[0][1], i0), __fmul_rn(v[1][0], i1),
                                                  __fmul_rn(v[1][1], i1));
                        nib |= c << (16 * term);
                        if (term == 0) {
                            k4_residual(c, q0, v[0][0], v[0][1]);
                            k4_residual(c >> 8, q1, v[1][0], v[1][1]);
                        }
                    }
                    {
                        uint32_t y = __shfl_xor_sync(0xffffffffu, nib, 4);
                        nib = (g & 1) ? (nib & 0xF0F0F0F0u) | ((y >> 4) & 0x0F0F0F0Fu) : (nib & 0x0F0F0F0Fu) | ((y << 4) & 0xF0F0F0F0u);
                        y = __shfl_xor_sync(0xffffffffu, nib, 8);
                        nib = (g & 2) ? (nib & 0xFF00FF00u) | ((y >> 8) & 0x00FF00FFu) : (nib & 0x00FF00FFu) | ((y << 8) & 0xFF00FF00u);
                        y = __shfl_xor_sync(0xffffffffu, nib, 16);
                        nib = (g & 4) ? (nib & 0xFFFF0000u) | (y >> 16) : (nib & 0x0000FFFFu) | (y << 16);
                    }
                    const int c = colw + ni * 8 + 2 * t + pc;
                    if (c < nc) *reinterpret_cast<uint32_t*>(p.hq + static_cast<size_t>(base + n0 + c) * kA4H + woff) = nib;
                    const int cs = colw + ni * 8 + 2 * t + (g & 1);
                    if (g < 4 && cs < nc) p.hq[static_cast<size_t>(base + n0 + cs) * kA4H + soff] = static_cast<uint8_t>(kbs >> (8 * g));
                }
            }
        }
    }
}

// ---- data ------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t hash32(uint64_t i, uint32_t seed) {
    uint64_t z = i * 0x9E3779B97F4A7C15ull + seed * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return static_cast<uint32_t>(z ^ (z >> 31));
}
__global__ void fill_codes(uint8_t* p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = static_cast<uint8_t>(hash32(i, seed));
}
__global__ void fill_scales(uint8_t* p, size_t n, uint32_t seed) {   // E4M3 0x28..0x38 (0.25 .. 1)
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = static_cast<uint8_t>(0x28 + hash32(i, seed) % 17);
}
__global__ void fill_bf16(uint16_t* p, size_t n, uint32_t seed, float amp) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float u = (hash32(i, seed) >> 8) * (1.0f / 16777216.0f) - 0.5f;
        p[i] = __bfloat16_as_ushort(__float2bfloat16_rn(2.f * amp * u));
    }
}
__global__ void fill_x(float* p, size_t n, uint32_t seed) {   // about N(0, 1.16)
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float s = 0.f;
        for (int k = 0; k < 4; ++k) s += (hash32(4 * i + k, seed) >> 8) * (1.0f / 16777216.0f);
        p[i] = 1.16f * 1.7320508f * (s - 2.f);
    }
}

struct Rng {
    uint64_t s;
    uint64_t next() {
        s ^= s >> 12, s ^= s << 25, s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    int below(int n) { return static_cast<int>(next() % static_cast<uint64_t>(n)); }
    double uni() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    double gauss() { return std::sqrt(-2.0 * std::log(uni() + 1e-300)) * std::cos(6.283185307179586 * uni()); }
};

// Forced routing ([n][8] distinct experts per row).
// uniform: every expert alike. k4like: kern_moe_tests speedk4's rows (half are copies of 32 fixture rows, so 32 fixed
// expert sets carry half the pairs; the rest uniform here). skew: expert popularity exp(0.8 N(0, 1)).
std::vector<int> routing(const std::string& kind, int n) {
    Rng r{0x1234567ull + kind.size()};
    std::vector<int> f(static_cast<size_t>(n) * 8);
    std::vector<double> pop(256, 1.0);
    if (kind == "skew")
        for (double& v : pop) v = std::exp(0.8 * r.gauss());
    std::vector<double> cum(257, 0.0);
    for (int e = 0; e < 256; ++e) cum[e + 1] = cum[e] + pop[e];
    auto pick = [&](int* out) {
        for (int k = 0; k < 8;) {
            const double u = r.uni() * cum[256];
            const int e = static_cast<int>(std::upper_bound(cum.begin(), cum.end(), u) - cum.begin()) - 1;
            bool dup = e < 0 || e > 255;
            for (int j = 0; j < k && !dup; ++j) dup = out[j] == e;
            if (!dup) out[k++] = e;
        }
    };
    std::vector<int> sets(32 * 8);
    for (int i = 0; i < 32; ++i) pick(&sets[i * 8]);
    for (int i = 0; i < n; ++i) {
        int* o = &f[static_cast<size_t>(i) * 8];
        if (kind == "k4like" && (i < 32 || r.below(4) < 2)) {
            const int sidx = i < 32 ? i : r.below(32);
            for (int k = 0; k < 8; ++k) o[k] = sets[sidx * 8 + k];
        } else {
            pick(o);
        }
    }
    return f;
}

struct Expert {
    int e, cnt, base;
};

// Tasks of one product: per expert, its column tiles; per column tile, its row tiles (consecutive, so the CTAs of a
// wave share the columns' rows in L2, and an expert's tiles follow each other).
std::vector<int4> make_tasks(const std::vector<Expert>& ex, int BM, int BN, int MROWS) {
    std::vector<int4> t;
    for (const Expert& x : ex)
        for (int n0 = 0; n0 < x.cnt; n0 += BN)
            for (int m = 0; m < MROWS / BM; ++m) {
                const int nc = std::min(BN, x.cnt - n0);
                t.push_back(make_int4(x.e | (m * BM / 16) << 8 | nc << 16, n0, x.base, 0));
            }
    return t;
}

struct Bufs {
    MoeLayer L;
    MoePromptScratch ps;
    uint8_t* xq;   // ours
    uint8_t* hq;
    uint16_t* y;
    int n;
    float r6x, r6h;
};

// One contender: the gate+up and the down kernel of a configuration pair.
struct Runner {
    std::string name;
    int4 *tgu = nullptr, *tdn = nullptr;
    int ngu = 0, ndn = 0;
    void (*launch)(const Runner&, const Bufs&, cudaStream_t, int what, int mode) = nullptr;   // what: 1 x, 2 gate+up, 4 down
    int regs_gu = 0, regs_dn = 0, lmem = 0, smem_gu = 0, smem_dn = 0, grid_gu = 0, grid_dn = 0;
};

template <class C>
int setup_kernel(int& regs, int& lmem) {
    CK(cudaFuncSetAttribute(ws_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    cudaFuncAttributes a{};
    CK(cudaFuncGetAttributes(&a, ws_kernel<C>));
    regs = a.numRegs, lmem = std::max(lmem, static_cast<int>(a.localSizeBytes));
    int per = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, ws_kernel<C>, C::NT, C::SMEM));
    if (per < C::MINB) {
        std::printf("FAIL %d CTAs per SM fit, %d wanted (smem %d, regs %d)\n", per, C::MINB, C::SMEM, regs);
        std::exit(1);
    }
    return kSMs * C::MINB;
}

template <class C>
void launch_one(const int4* tasks, int nt, int grid, const Bufs& b, cudaStream_t s, int mode) {
    KParams p{};
    p.mode = mode;
    p.tasks = tasks, p.ntasks = nt;
    p.codes = static_cast<const uint8_t*>(C::DOWN ? b.L.dn_codes : b.L.gu_codes);
    p.scales = static_cast<const uint8_t*>(C::DOWN ? b.L.dn_scales : b.L.gu_scales);
    p.s2 = C::DOWN ? b.L.dn_scale2 : b.L.gu_scale2;
    p.act = C::DOWN ? b.hq : b.xq;
    p.spair = b.ps.spair, p.hq = b.hq, p.y = b.y;
    p.su = C::DOWN ? b.L.sh : b.L.sx, p.sh = b.L.sh, p.r6h = b.r6h;
    ws_kernel<C><<<std::min(grid, nt), C::NT, C::SMEM, s>>>(p);
}

template <class CG, class CD>
Runner make_runner(const std::string& name, const std::vector<Expert>& ex) {
    Runner r;
    r.name = name;
    const std::vector<int4> gu = make_tasks(ex, CG::BM, CG::BN, CG::MROWS), dn = make_tasks(ex, CD::BM, CD::BN, CD::MROWS);
    r.ngu = static_cast<int>(gu.size()), r.ndn = static_cast<int>(dn.size());
    CK(cudaMalloc(&r.tgu, gu.size() * sizeof(int4)));
    CK(cudaMalloc(&r.tdn, dn.size() * sizeof(int4)));
    CK(cudaMemcpy(r.tgu, gu.data(), gu.size() * sizeof(int4), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(r.tdn, dn.data(), dn.size() * sizeof(int4), cudaMemcpyHostToDevice));
    r.grid_gu = setup_kernel<CG>(r.regs_gu, r.lmem);
    r.grid_dn = setup_kernel<CD>(r.regs_dn, r.lmem);
    r.smem_gu = CG::SMEM, r.smem_dn = CD::SMEM;
    r.launch = [](const Runner& rr, const Bufs& b, cudaStream_t s, int what, int mode) {
        if (what & 1) xq4_kernel<<<b.n, 256, 0, s>>>(b.ps.xh, kMoeHidden, b.n, b.L.sx, b.r6x, b.xq);
        if (what & 2) launch_one<CG>(rr.tgu, rr.ngu, rr.grid_gu, b, s, mode);
        if (what & 4) launch_one<CD>(rr.tdn, rr.ndn, rr.grid_dn, b, s, mode);
    };
    return r;
}

size_t count_diff(const void* a, const void* b, size_t bytes) {
    std::vector<uint8_t> x(bytes), y(bytes);
    CK(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost));
    size_t d = 0;
    for (size_t i = 0; i < bytes; ++i) d += x[i] != y[i];
    return d;
}

// Configurations: <MI, NI, WR, WC, KS, S, MINB, DOWN, AM>. Names: BM x BN, consumer warps + producer, CTAs per SM,
// stage K / ring depth, copy mode.
template <bool D, int AM> using C64 = Cfg<2, 8, 4, 1, 1, 4, 2, D, AM>;    // 128 x 64, 4+1 warps, 2 CTAs/SM, K64 x 4
template <bool D, int AM> using C128 = Cfg<2, 8, 4, 2, 2, 3, 1, D, AM>;   // 128 x 128, 8+1, 1 CTA/SM, K128 x 3
template <bool D, int AM> using C128b = Cfg<2, 8, 4, 2, 1, 6, 1, D, AM>;  // 128 x 128, 8+1, K64 x 6
template <bool D, int AM> using C256 = Cfg<4, 8, 4, 2, 1, 4, 1, D, AM>;   // 256 x 128, 8+1 (64 x 64 warps), K64 x 4
template <bool D, int NP, int O> using C128p = Cfg<2, 8, 4, 2, 2, 3, 1, D, 0, NP, O>;   // 128 x 128, 8+NP, K128 x 3
template <bool D, int NP, int O> using C128q = Cfg<2, 8, 4, 2, 1, 6, 1, D, 0, NP, O>;   // 128 x 128, 8+NP, K64 x 6
template <bool D, int NP, int O> using C256p = Cfg<4, 8, 4, 2, 1, 4, 1, D, 0, NP, O>;   // 256 x 128, 8+NP, K64 x 4
template <bool D, int NP, int O> using C64p = Cfg<2, 8, 4, 1, 1, 4, 2, D, 0, NP, O>;    // 128 x 64, 4+NP, 2 CTAs/SM

}  // namespace

int main(int argc, char** argv) {
    const int N = argc > 1 ? std::atoi(argv[1]) : 8192;
    const std::string which = argc > 2 ? argv[2] : "all";
    const bool quick = argc > 3 && std::string(argv[3]) == "quick";
    const bool diag = argc > 3 && std::string(argv[3]) == "diag";
    const int set = argc > 4 ? std::atoi(argv[4]) : 1;
    int optin = 0;
    CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    std::printf("INFO rows %d, shared memory per block (opt-in) %d B\n", N, optin);

    // One layer: random NVFP4 experts in the load-time layouts (only the byte counts and valid scales matter for
    // speed; the bit check needs no particular values), random BF16 dense parts.
    Bufs b{};
    MoeLayer& L = b.L;
    auto dalloc = [](size_t bytes) {
        void* p;
        CK(cudaMalloc(&p, bytes));
        return p;
    };
    uint8_t* guc = static_cast<uint8_t*>(dalloc(256 * kMoeGuCodeBytes));
    uint8_t* gus = static_cast<uint8_t*>(dalloc(256 * kMoeGuScaleBytes));
    uint8_t* dnc = static_cast<uint8_t*>(dalloc(256 * kMoeDnCodeBytes));
    uint8_t* dns = static_cast<uint8_t*>(dalloc(256 * kMoeDnScaleBytes));
    fill_codes<<<1024, 256>>>(guc, 256 * kMoeGuCodeBytes, 1);
    fill_scales<<<1024, 256>>>(gus, 256 * kMoeGuScaleBytes, 2);
    fill_codes<<<1024, 256>>>(dnc, 256 * kMoeDnCodeBytes, 3);
    fill_scales<<<1024, 256>>>(dns, 256 * kMoeDnScaleBytes, 4);
    uint16_t* router = static_cast<uint16_t*>(dalloc(256 * 2048 * 2));
    uint16_t* gvec = static_cast<uint16_t*>(dalloc(2048 * 2));
    uint16_t* shgu = static_cast<uint16_t*>(dalloc(1024 * 2048 * 2));
    uint16_t* shdn = static_cast<uint16_t*>(dalloc(2048 * 512 * 2));
    fill_bf16<<<256, 256>>>(router, 256 * 2048, 5, 0.05f);
    fill_bf16<<<8, 256>>>(gvec, 2048, 6, 0.05f);
    fill_bf16<<<256, 256>>>(shgu, 1024 * 2048, 7, 0.05f);
    fill_bf16<<<256, 256>>>(shdn, 2048 * 512, 8, 0.05f);
    std::vector<float> s2g(256, 6.3f), s2d(256, 20.0f);
    float* g2 = static_cast<float*>(dalloc(256 * 4));
    float* d2 = static_cast<float*>(dalloc(256 * 4));
    CK(cudaMemcpy(g2, s2g.data(), 1024, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d2, s2d.data(), 1024, cudaMemcpyHostToDevice));
    L.router = router, L.gate_vec = gvec, L.sh_gu = shgu, L.sh_down = shdn;
    L.gu_codes = guc, L.gu_scales = gus, L.dn_codes = dnc, L.dn_scales = dns, L.gu_scale2 = g2, L.dn_scale2 = d2;
    L.yfmt = kMoeYf16, L.a4 = 1, L.sx = 0.002f, L.sh = 0.002f;
    b.r6x = 1.0f / (6.0f * L.sx), b.r6h = 1.0f / (6.0f * L.sh);
    b.n = N;
    float* x = static_cast<float*>(dalloc(static_cast<size_t>(N) * 2048 * 4));
    float* out = static_cast<float*>(dalloc(static_cast<size_t>(N) * 2048 * 4));
    fill_x<<<1024, 256>>>(x, static_cast<size_t>(N) * 2048, 9);
    void* pm = dalloc(moe_prompt_scratch_bytes(N, kMoeYf16));
    b.ps = moe_prompt_scratch(pm, N, kMoeYf16);
    b.xq = static_cast<uint8_t*>(dalloc(static_cast<size_t>(N) * kA4X));
    b.hq = static_cast<uint8_t*>(dalloc(static_cast<size_t>(N) * 8 * kA4H));
    b.y = static_cast<uint16_t*>(dalloc(static_cast<size_t>(N) * 8 * kMoeHidden * 2));
    int* force = static_cast<int*>(dalloc(static_cast<size_t>(N) * 8 * 4));
    L.force = force;
    unsigned* scratch = static_cast<unsigned*>(dalloc(64));
    CK(cudaDeviceSynchronize());

    {   // the byte floor of the stage: experts read once, y written once, x and h read and written once
        const double wbytes = 256.0 * (kMoeGuCodeBytes + kMoeGuScaleBytes + kMoeDnCodeBytes + kMoeDnScaleBytes);
        const lab::Timing rr = lab::raw_read(guc, 256 * kMoeGuCodeBytes, scratch, 5);
        const double gbs = 256.0 * kMoeGuCodeBytes / rr.best_ms / 1e6;
        const double ybytes = N * 8.0 * kMoeHidden * 2, other = N * (double)kA4X + 2.0 * N * 8 * kA4H;
        std::printf("INFO byte floor at %.0f GB/s: experts %.0f MB %.3f ms, y %.0f MB %.3f ms, x + h %.0f MB %.3f ms, sum %.3f ms\n",
                    gbs, wbytes / 1e6, wbytes / gbs / 1e6, ybytes / 1e6, ybytes / gbs / 1e6, other / 1e6, other / gbs / 1e6,
                    (wbytes + ybytes + other) / gbs / 1e6);
        std::printf("INFO tensor floor: %.0f M mma (k64, two terms) at 0.25 per clock per SM, 48 SMs, 2.3 GHz: %.3f ms\n",
                    N * 8.0 * 2 * (1024.0 * 2048 + 2048.0 * 512) / (16 * 8 * 64) / 1e6,
                    N * 8.0 * 2 * (1024.0 * 2048 + 2048.0 * 512) / (16 * 8 * 64) / (0.25 * 48 * 2.3e9) * 1e3);
    }

    std::vector<std::string> kinds = which == "all" ? std::vector<std::string>{"uniform", "k4like", "skew"} : std::vector<std::string>{which};
    int fail = 0;
    for (const std::string& kind : kinds) {
        const std::vector<int> f = routing(kind, N);
        CK(cudaMemcpy(force, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
        CK(moe_prompt(L, x, 2048, out, 2048, N, nullptr, b.ps, nullptr, false));
        CK(cudaDeviceSynchronize());
        int nq = 0;
        CK(cudaMemcpy(&nq, b.ps.nq, 4, cudaMemcpyDeviceToHost));
        std::vector<int4> qt(nq);
        CK(cudaMemcpy(qt.data(), b.ps.qt, nq * sizeof(int4), cudaMemcpyDeviceToHost));
        std::vector<Expert> ex;
        int cmin = 1 << 30, cmax = 0;
        for (const int4& q : qt)
            if (q.y == 0) ex.push_back({q.x, q.z, q.w}), cmin = std::min(cmin, q.z), cmax = std::max(cmax, q.z);
        std::vector<int> cs;
        for (const Expert& e : ex) cs.push_back(e.cnt);
        std::sort(cs.begin(), cs.end());
        std::printf("INFO routing %s: %zu experts used, rows per expert min %d / median %d / max %d, %d column tiles of 64\n", kind.c_str(),
                    ex.size(), cmin, cs[cs.size() / 2], cmax, nq);

        std::vector<Runner> rs;
        if (set == 0) {   // the first round of variants (README table 1)
            rs.push_back(make_runner<C64<false, 0>, C64<true, 0>>("128x64 4+1w 2cta K64x4 cp", ex));
            rs.push_back(make_runner<C128<false, 0>, C128<true, 0>>("128x128 8+1w 1cta K128x3 cp", ex));
            rs.push_back(make_runner<C128b<false, 0>, C128b<true, 0>>("128x128 8+1w 1cta K64x6 cp", ex));
            rs.push_back(make_runner<C128<false, 1>, C128<true, 1>>("128x128 8+1w 1cta K128x3 bulk", ex));
            rs.push_back(make_runner<C128<false, 2>, C128<true, 2>>("128x128 8+1w 1cta K128x3 cp+evf", ex));
            rs.push_back(make_runner<C256<false, 0>, C256<true, 0>>("256x128 8+1w 1cta K64x4 cp", ex));
        } else {   // producer warps, tiles, ring (the consumers with the library's compile-time n8 dispatch)
            rs.push_back(make_runner<C64p<false, 1, 0>, C64p<true, 1, 0>>("128x64 4+1w 2cta K64x4", ex));
            rs.push_back(make_runner<C64p<false, 2, 0>, C64p<true, 2, 0>>("128x64 4+2w 2cta K64x4", ex));
            rs.push_back(make_runner<C64p<false, 2, 1>, C64p<true, 2, 1>>("128x64 4+2w 2cta K64x4 terms apart", ex));
            rs.push_back(make_runner<C128p<false, 2, 0>, C128p<true, 2, 0>>("128x128 8+2w 1cta K128x3", ex));
            rs.push_back(make_runner<C128p<false, 4, 0>, C128p<true, 4, 0>>("128x128 8+4w 1cta K128x3", ex));
            rs.push_back(make_runner<C128q<false, 2, 0>, C128q<true, 2, 0>>("128x128 8+2w 1cta K64x6", ex));
            rs.push_back(make_runner<C256p<false, 2, 0>, C256p<true, 2, 0>>("256x128 8+2w 1cta K64x4", ex));
        }
        for (const Runner& r : rs)
            std::printf("INFO %-34s regs gu %d dn %d, local %d B, smem %d / %d B, tasks %d / %d\n", r.name.c_str(), r.regs_gu, r.regs_dn,
                        r.lmem, r.smem_gu, r.smem_dn, r.ngu, r.ndn);

        // Bits: every contender's x rows, h and y against the library's (the moe_prompt call above).
        const size_t xb = static_cast<size_t>(N) * kA4X, hb = static_cast<size_t>(N) * 8 * kA4H, yb = static_cast<size_t>(N) * 8 * kMoeHidden * 2;
        for (const Runner& r : rs) {
            CK(cudaMemset(b.hq, 0xff, hb));
            CK(cudaMemset(b.y, 0xff, yb));
            r.launch(r, b, nullptr, 7, 0);
            CK(cudaDeviceSynchronize());
            const size_t dx = count_diff(b.xq, b.ps.xq, xb), dh = count_diff(b.hq, b.ps.h, hb), dy = count_diff(b.y, b.ps.y, yb);
            const bool ok = dx == 0 && dh == 0 && dy == 0;
            std::printf("CHECK %-8s %-34s x rows / h / y bytes differing from the library's: %zu / %zu / %zu: %s\n", kind.c_str(),
                        r.name.c_str(), dx, dh, dy, ok ? "ok" : "FAIL");
            if (!ok) fail = 1;
        }
        std::fflush(stdout);
        if (fail) break;

        if (diag) {   // per contender: gate+up and down alone, then each with the consumers' mma or the producers' copies off
            cudaStream_t s;
            CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
            const lab::Timing tl = lab::time_gpu([&] { for (int k = 0; k < 4; ++k) CK(moe_prompt_routed(L, N, b.ps, s)); }, 5, s);
            std::printf("DIAG %-8s library routed stage %8.1f us\n", kind.c_str(), 1000.0 * tl.best_ms / 4);
            for (const Runner& r : rs) {
                double v[3][3];
                for (int w = 0; w < 3; ++w)
                    for (int m = 0; m < 3; ++m) {
                        const int what = w == 0 ? 1 : w == 1 ? 2 : 4;
                        if (w == 0 && m > 0) { v[w][m] = 0; continue; }
                        const lab::Timing tm = lab::time_gpu([&] { for (int k = 0; k < 4; ++k) r.launch(r, b, s, what, m); }, 5, s);
                        v[w][m] = 1000.0 * tm.best_ms / 4;
                    }
                std::printf("DIAG %-8s %-34s x quant %6.1f | gate+up %7.1f (no mma %7.1f, no copies %7.1f) | down %7.1f (no mma %7.1f, no copies %7.1f) us\n",
                            kind.c_str(), r.name.c_str(), v[0][0], v[1][0], v[1][1], v[1][2], v[2][0], v[2][1], v[2][2]);
                std::fflush(stdout);
            }
            CK(cudaStreamDestroy(s));
            for (Runner& r : rs) {
                CK(cudaFree(r.tgu));
                CK(cudaFree(r.tdn));
            }
            continue;
        }

        // Speed: the library's routed stage (memset + x quantiser + kK4 kernel) and each contender (x quantiser + the
        // two kernels), 4 calls per timing, in A B .. B A order twice; per run the best of 5.
        const int nc = static_cast<int>(rs.size()) + 1;
        std::vector<std::vector<double>> t(nc);
        std::vector<int> order;
        for (int i = 0; i < nc; ++i) order.push_back(i);
        for (int i = nc - 1; i >= 0; --i) order.push_back(i);
        if (!quick) order.insert(order.end(), order.begin(), order.end());
        cudaStream_t s;
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        for (int i : order) {
            const lab::Timing tm = lab::time_gpu(
                [&] {
                    for (int k = 0; k < 4; ++k) {
                        if (i == 0) CK(moe_prompt_routed(L, N, b.ps, s));
                        else rs[i - 1].launch(rs[i - 1], b, s, 7, 0);
                    }
                },
                5, s);
            t[i].push_back(1000.0 * tm.best_ms / 4);
        }
        const double base = *std::min_element(t[0].begin(), t[0].end());
        for (int i = 0; i < nc; ++i) {
            std::string runs;
            for (double v : t[i]) runs += std::to_string(static_cast<int>(v + 0.5)) + " ";
            const double best = *std::min_element(t[i].begin(), t[i].end());
            char name[96];
            std::snprintf(name, sizeof name, "%s %s", kind.c_str(), i == 0 ? "library kK4 (routed stage)" : rs[i - 1].name.c_str());
            std::printf("RESULT %-48s | best %8.1f us | %+6.1f %% | %.3f us per row | runs %s\n", name, best, 100.0 * (best / base - 1),
                        best / N, runs.c_str());
        }
        std::fflush(stdout);
        CK(cudaStreamDestroy(s));
        for (Runner& r : rs) {
            CK(cudaFree(r.tgu));
            CK(cudaFree(r.tdn));
        }
    }
    std::printf("%s\n", fail ? "FAIL" : "PASS");
    return fail;
}
