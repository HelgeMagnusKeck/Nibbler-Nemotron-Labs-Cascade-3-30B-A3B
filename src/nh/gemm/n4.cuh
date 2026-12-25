// n4.cuh - the prompt path's product on the N1X's 4-bit tensor instruction (mma.sync m16n8k64 mxf4nvf4: E2M1 codes
// with an E4M3 scale per 16 inputs on both sides). The weights enter as R8 stores them, only regrouped in registers;
// X enters as two NVFP4 terms (the second one the first one's residual), so a k64 step costs two instructions, the
// price of one e4m3 product, without its rounding of the weights and with a third of its error in X.
//
// X in the N4 form (gemm_n4.h): per row and 64 inputs 64 code bytes (term 0's 32, then term 1's) and 8 scale bytes
// (term 0's 4 blocks of 16, then term 1's), and one power of two per row that all its scales share, in the last four
// bytes of the row's scale record. The codes of 8 inputs i0..i7 are 4 bytes, byte j = i_j | i_(4+j) << 4: the order in
// which two R8 words give a B register without moving single codes (the sum over k does not care, as long as both
// sides agree).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "src/nh/gemm/gemm.h"
#include "src/nh/gemm/gemm_n4.h"

namespace fp4::nh::n4 {

__device__ __forceinline__ uint32_t saddr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, uint32_t bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp8(uint32_t dst, const void* src, uint32_t bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}
// the low nibbles of a, the high ones of b
__device__ __forceinline__ uint32_t merge(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, 252645135, 0xE4;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
// a value the compiler keeps in its register instead of computing it again at every use
__device__ __forceinline__ uint32_t held(uint32_t v) {
    asm volatile("" : "+r"(v));
    return v;
}
__device__ __forceinline__ void ldsm4(uint32_t (&a)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
__device__ __forceinline__ uint32_t lds(uint32_t addr, int off) {
    uint32_t v;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr + off));
    return v;
}
__device__ __forceinline__ uint4 lds4(uint32_t addr, int off) {
    uint4 v;
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr + off));
    return v;
}
// D += (A(16x64) * its scales) * (B(64x8) * its scales). kTidA 0: lanes 4g, 4g+1 give the scales of rows g, g+8; 1:
// lanes 4g+2, 4g+3. B's scales: lane 4g gives column g's.
template <int kTidA>
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa,
                                    uint32_t sb) {
    asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, %12}, %11, {0, 0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb), "n"(kTidA));
}
// four values as E2M1 codes in nibbles 0..3, to nearest, saturating
__device__ __forceinline__ uint32_t e2m1x4(float a, float b, float c, float d) {
    uint32_t r;
    asm("{ .reg .b8 x, y; .reg .b16 h; cvt.rn.satfinite.e2m1x2.f32 x, %2, %1; cvt.rn.satfinite.e2m1x2.f32 y, %4, %3; "
        "mov.b16 h, {x, y}; cvt.u32.u16 %0, h; }"
        : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
    return r;
}
// the values of the two codes in the low byte of c
__device__ __forceinline__ float2 e2m1_vals(uint32_t c) {
    uint32_t d;
    asm("{ .reg .b8 lo, hi; .reg .b16 h; cvt.u16.u32 h, %1; mov.b16 {lo, hi}, h; cvt.rn.f16x2.e2m1x2 %0, lo; }"
        : "=r"(d) : "r"(c));
    return __half22float2(*reinterpret_cast<const __half2*>(&d));
}
// v0, v1 -= those values times s (exact products, one rounding)
__device__ __forceinline__ void residual2(uint32_t c, float s, float& v0, float& v1) {
    const float2 f = e2m1_vals(c);
    v0 = __fmaf_rn(-f.x, s, v0);
    v1 = __fmaf_rn(-f.y, s, v1);
}

// ---- scales of X: 8 bits, value 2^(e - 17) (1 + m / 8) for the byte e << 3 | m (e >= 1), 0 is zero ----
// Written so by every producer; e4() turns them into the E4M3 bytes the instruction reads, relative to the row's
// power of two (its largest block at E4M3 exponent 14, blocks 2^-14 below it are dropped).
inline constexpr int kE5Off = (127 - 17) << 3;
__device__ __forceinline__ uint32_t e5_of(float v) {   // v >= 0, to nearest
    const int b = static_cast<int>((__float_as_uint(v) + 0x80000u) >> 20) - kE5Off;
    return static_cast<uint32_t>(b < 8 ? 0 : b > 255 ? 255 : b);
}
__device__ __forceinline__ float e5_val(uint32_t b) { return b ? __uint_as_float((b + kE5Off) << 20) : 0.0f; }
__device__ __forceinline__ uint32_t e4_of(uint32_t b, int off) {   // off: the row's exponent shift
    const int v = static_cast<int>(b) - (off << 3);
    return static_cast<uint32_t>(b == 0u || v < 8 ? 0 : v);
}
__device__ __forceinline__ float row_factor(int off) { return __uint_as_float(static_cast<uint32_t>(127 - 10 + off) << 23); }

// 1 / s to the last bit or so: it only picks the codes, what they miss goes into the next term
__device__ __forceinline__ float rcp(float s) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(s));
    return r;
}

struct PN {
    const uint8_t* nib;   // dense: the matrix
    const uint8_t* scl;
    float gscale;
    const GemmGroup* groups;   // grouped: the matrices and the tile list (group, first row, rows)
    const int* tiles;
    const int* gather;
    const uint8_t* q;    // X: codes [.][k], scale records [.][n4_scales(k)]
    const uint8_t* qs;
    void* y;
    uint8_t* ys;         // kQ: the output's scale records (e5 bytes; n4_fix_kernel makes them E4M3)
    int ldy, n, k, rows;
    float* y2;
    int ldy2, nsplit;
    int gr, gn;          // the tiles: gr along the rows, gn along the outputs
    int rb;              // their order: blocks of rb along the rows; in a block the rows run first, then the outputs
};

// mbarriers in shared memory at address b
__device__ __forceinline__ void bar_init(uint32_t b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint32_t b) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(b) : "memory");
}
// the thread arrives when every copy it has issued is in
__device__ __forceinline__ void bar_arrive_copies(uint32_t b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(b) : "memory");
}
__device__ __forceinline__ void bar_wait(uint32_t b, uint32_t parity) {
    asm volatile("{\n .reg .pred p, q;\n W_%=:\n mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
                 " vote.sync.all.pred q, p, 0xffffffff;\n @!q bra.uni W_%=;\n}" ::"r"(b), "r"(parity) : "memory");
}
// The products whose warps wait for a stage's data and for a free stage by mbarriers, and may be up to two stages
// apart, instead of meeting at a block barrier in every stage. It pays for the experts' first product alone (-5 %):
// its tiles are often part filled and its rows are quantised at a tile's end, so its warps have the most uneven work.
template <GemmEpi E, bool kGrouped>
constexpr bool kDrift = kGrouped && E == GemmEpi::relu2_f16;

// R rows (64 a warp row) x N outputs (64 a warp column) are one tile; k64 stages, ST of them in flight. A CTA works
// through many tiles and its ring of stages runs on over the tile borders, so the first stages of a tile load while
// the last products of the one before run.
template <int WR, int WC, int ST_, int MINB>
struct Cfg {
    static constexpr int R = 64 * WR, N = 64 * WC, GN = 8 * WC, kThreads = WR * WC * 32, ST = ST_, minb = MINB, wr = WR, wc = WC;
    static constexpr int kXB = R * 64, kWB = GN * 256, kWS = GN * 32, kStage = kXB + kWB + kWS;
    // the scales of X come 4 stages (32 bytes a row, one sector) at a time, into a ring of their own
    static constexpr int kSB = 3, kXS = R * 32;
    static constexpr int kBar = 16;   // two mbarriers a stage: its data are in, its readers are done
    static constexpr int kSmem = kStage * ST + kXS * kSB + kBar * ST;
    static constexpr int kWC = GN * 16 / kThreads, kSC = R * 2 / kThreads;   // 16-byte pieces a thread copies
    static_assert(kWC * kThreads == GN * 16 && kSC * kThreads == R * 2 && GN * 2 <= kThreads);
};

struct Tile {
    const uint8_t* nib;
    const uint8_t* scl;
    float gscale;
    int r0, cnt, gbase;
};
template <class C, bool kGrouped>
__device__ __forceinline__ Tile tile_of(const PN& p, int i) {
    const int idx = blockIdx.x + i * gridDim.x;
    const int blk = idx / (p.rb * p.gn), in = idx - blk * p.rb * p.gn, bs = min(p.rb, p.gr - blk * p.rb);
    const int bn = in / bs, br = blk * p.rb + in - bn * bs;
    Tile t;
    t.gbase = bn * C::GN;
    if constexpr (kGrouped) {
        const int* tl = p.tiles + 3 * br;
        t.r0 = tl[1], t.cnt = tl[2];
        const GemmGroup gr = p.groups[tl[0]];
        t.nib = gr.nib, t.scl = gr.scl, t.gscale = gr.gscale;
    } else {
        t.nib = p.nib, t.scl = p.scl, t.gscale = p.gscale;
        t.r0 = br * C::R;
        t.cnt = min(C::R, p.rows - t.r0);
    }
    return t;
}

// kTerms: 2, or 1 to leave the second term of X out (half the products, X with a plain NVFP4 error); a kQ product then
// writes one term too.
template <class C, GemmEpi E, bool kGrouped, bool kQ, int kTerms>
__global__ void __launch_bounds__(C::kThreads, C::minb) kernel(const PN p) {
    constexpr int GN = C::GN, ST = C::ST, kThreads = C::kThreads, WCOL = C::wc;
    constexpr int kOT = E == GemmEpi::relu2_f16 ? kTerms : 2;   // kQ: the terms written
    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    // the warps of a warp row on schedulers 0-3 and of the next one on 2, 3, 0, 1: a tile with one row or with half its
    // columns or fewer has one warp on each of them and takes half the time
    const int wr = warp / WCOL, wc = (warp + (WCOL == 4 ? 2 * wr : 0)) % WCOL;
    const int KB = p.k / 16, KT = p.k / 64, NG = p.n / 8;
    const int mine = (p.gr * p.gn - static_cast<int>(blockIdx.x) + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
    if (mine <= 0) return;
    const uint32_t sbase = saddr(smem), sxbase = sbase + C::kStage * ST, bars = sxbase + C::kXS * C::kSB;
    constexpr bool kBars = kDrift<E, kGrouped>;
    constexpr int kAhead = kBars ? ST - 2 : ST - 1;   // stages loaded ahead; kBars: one more is the warps' to drift in
    uint32_t xpar = 0, rpar = 0;                      // the parity of the stage's phase, loader and products
    if constexpr (kBars) {
        if (tid == 0)
            for (int i = 0; i < ST; ++i) bar_init(bars + C::kBar * i, kThreads), bar_init(bars + C::kBar * i + 8, kThreads / 32);
        __syncthreads();
        if (lane == 0)
            for (int i = 0; i < ST; ++i) bar_arrive(bars + C::kBar * i + 8);   // no stage has readers yet
    }

    // ---- the loader, kAhead stages ahead of the products: X's pieces, then W's. Its tile is cur's or the one after.
    Tile cur, nxt;
    constexpr int kXP = 2 * kTerms, kXC = C::R * kXP / kThreads;   // 16-byte pieces of X a row and stage, a thread's copies
    static_assert(kXC * kThreads == C::R * kXP);
    const uint8_t *xsrc[kXC], *xssrc[C::kSC], *wsrc[C::kWC], *wssrc = nullptr;
    int xi = 0, xk = 0, xslot = 0, xsb = 0;
    const uint32_t xdst = held(sbase + (tid / kXP) * 64 + (((tid % kXP) ^ ((tid / kXP >> 1) & 3)) << 4));   // 8 rows of an ldmatrix fall in 8 banks
    // [pair of groups][blocks 0-1 / 2-3][group][block, chunk]: a line of L2 stays a line here (its sectors would come
    // once for every line they are split over), and the chunks of the odd group change places in pairs, so that a
    // warp's 32 words of one chunk parity fall in 32 banks
    const uint32_t wdst = held(sbase + C::kXB + ((tid >> 5) * 2 + ((tid >> 3) & 1)) * 256 +
                               ((((tid >> 4) & 1) << 3) | (((tid >> 2) & 1) << 2) | ((tid & 3) ^ ((tid >> 4) & 1))) * 16);
    auto load_x = [&]() {
        if (xk == 0 && xi < mine) {
            nxt = tile_of<C, kGrouped>(p, xi);
#pragma unroll
            for (int i = 0; i < kXC; ++i) {
                const int idx = tid + i * kThreads, r = idx / kXP;
                int row = nxt.r0 + (r < nxt.cnt ? r : 0);
                if (p.gather) row = p.gather[row];
                xsrc[i] = p.q + static_cast<size_t>(row) * p.k + (idx % kXP) * 16;
            }
#pragma unroll
            for (int i = 0; i < C::kSC; ++i) {
                const int idx = tid + i * kThreads, r = idx >> 1;
                int row = nxt.r0 + (r < nxt.cnt ? r : 0);
                if (p.gather) row = p.gather[row];
                xssrc[i] = p.qs + static_cast<size_t>(row) * n4_scales(p.k) + (idx & 1) * 16;
            }
        }
        if (xi < mine) {
            if constexpr (kBars) bar_wait(bars + C::kBar * xslot + 8, xpar);
#pragma unroll
            for (int i = 0; i < kXC; ++i)
                cp16(xdst + xslot * C::kStage + i * (kThreads / kXP * 64), xsrc[i] + xk * 64, (tid + i * kThreads) / kXP < nxt.cnt ? 16 : 0);
            if ((xk & 3) == 0) {
#pragma unroll
                for (int i = 0; i < C::kSC; ++i) {
                    const int idx = tid + i * kThreads;
                    cp16(sxbase + xsb * C::kXS + idx * 16, xssrc[i] + xk * 8, (idx >> 1) < nxt.cnt ? 16 : 0);
                }
                xsb = xsb == C::kSB - 1 ? 0 : xsb + 1;
            }
        }
    };
    auto load_w = [&]() {
        if (xk == 0 && xi < mine) {
#pragma unroll
            for (int i = 0; i < C::kWC; ++i) {
                const int idx = tid + i * kThreads, gi = nxt.gbase + (idx >> 4);
                wsrc[i] = nxt.nib + static_cast<size_t>(gi < NG ? gi : 0) * KB * kR8Block + (idx & 15) * 16;
            }
            const int gi = nxt.gbase + (tid >> 1);
            wssrc = nxt.scl + static_cast<size_t>(gi < NG ? gi : 0) * KB * kR8Scales + (tid & 1) * 16;
        }
        if (xi < mine) {
#pragma unroll
            for (int i = 0; i < C::kWC; ++i)
                cp16(wdst + xslot * C::kStage + i * (kThreads / 32 * 512), wsrc[i] + xk * 256,
                     nxt.gbase + ((tid + i * kThreads) >> 4) < NG ? 16 : 0);
            if (tid < GN * 2) cp16(sbase + C::kXB + C::kWB + xslot * C::kStage + tid * 16, wssrc + xk * 32, nxt.gbase + (tid >> 1) < NG ? 16 : 0);
            if constexpr (kBars) bar_arrive_copies(bars + C::kBar * xslot);
        }
        if (++xk == KT) xk = 0, ++xi;
        if (xslot == ST - 1) xslot = 0, xpar ^= 1;
        else ++xslot;
        if constexpr (!kBars) cp_commit();
    };

    float acc[4][4][2][4];
    auto clear = [&](int np) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) acc[i][np][h][0] = acc[i][np][h][1] = acc[i][np][h][2] = acc[i][np][h][3] = 0.0f;
    };
#pragma unroll
    for (int np = 0; np < 4; ++np) clear(np);

    // ldmatrix: lane l addresses row (l & 7) + 8 ((l >> 3) & 1) of an m16 tile, piece l >> 4 of a term
    const int lr = (lane & 7) + 8 * ((lane >> 3) & 1), lp = lane >> 4, lsw = (lr >> 1) & 3;
    const uint32_t aoff = (wr * 64 + lr) * 64;
    const uint32_t a0off = held(sbase + aoff + ((lp ^ lsw) << 4)), a1off = held(sbase + aoff + (((2 + lp) ^ lsw) << 4));
    const uint32_t soff = held(sbase + C::kStage * ST + (wr * 64 + g + 8 * (t & 1)) * 32 + (t >> 1) * 4);
    const uint32_t w0off = held(sbase + C::kXB + wc * 4 * 512 + (((g >> 2) << 3) | ((t >> 1) << 2) | ((2 * (t & 1)) ^ (g >> 2))) * 16 + (g & 3) * 4);
    const uint32_t w1off = held(w0off + ((g >> 2) ? -16 : 16));
    const uint32_t wsoff = held(sbase + C::kXB + C::kWB + wc * 8 * 32 + (g >> 2) * 32);
    const uint32_t bsel = held(static_cast<uint32_t>(g & 3) | static_cast<uint32_t>(4 + (g & 3)) << 4);

    for (int st = 0; st < kAhead; ++st) {
        load_x();
        if (st == 0) cur = nxt;
        load_w();
    }

    uint32_t a[4][2][4], sa[4];
    float fr[4][2];   // gscale * the row factors of the lane's 8 rows, for the tile's end
    int ti = 0, kt = 0, slot = 0, scb = 0;
    struct B {
        uint32_t c[2][2], s[2];   // [outputs 0-7 / 8-15 of the pair]: codes, scales
    };
    auto fetch_b = [&](int np) {
        const uint32_t sp = slot * C::kStage + np * 512;
        B b;
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            const uint32_t w0 = lds(w0off + sp, hb * 256), w1 = lds(w1off + sp, hb * 256);
            b.c[0][hb] = merge(w0, w1 << 4);
            b.c[1][hb] = merge(w0 >> 4, w1);
        }
        const uint4 x = lds4(wsoff + slot * C::kStage, np * 64), y = lds4(wsoff + slot * C::kStage, np * 64 + 16);
        b.s[0] = prmt(prmt(x.x, x.z, bsel), prmt(y.x, y.z, bsel), 0x5410);
        b.s[1] = prmt(prmt(x.y, x.w, bsel), prmt(y.y, y.w, bsel), 0x5410);
        return b;
    };
    auto products = [&](int np, const B& b, int half) {   // rows 0-31 or 32-63 of the warp's 64
#pragma unroll
        for (int mt = half * 2; mt < half * 2 + 2; ++mt)
#pragma unroll
            for (int tm = 0; tm < kTerms; ++tm)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if (tm == 0) mma<0>(acc[mt][np][h], a[mt][0], b.c[h][0], b.c[h][1], sa[mt], b.s[h]);
                    else mma<1>(acc[mt][np][h], a[mt][1], b.c[h][0], b.c[h][1], sa[mt], b.s[h]);
                }
    };
    // the outputs of pairs np0, np0 + 1 leave (kQ: all four, a block of 64 inputs of the next product)
    auto emit = [&](int np0) {
        // lane (g, t): rows g and g + 8 of an m16 tile; pair np, half h: outputs n, n + 1 with
        // n = 8 (2 pair + t / 2) + 4 h + 2 (t & 1). A swap with lane t ^ 1 gives every lane 4 outputs in a row.
        const int colp = (cur.gbase >> 1) + wc * 4;   // the warp's first pair of groups
        const bool odd = t & 1;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int ra = wr * 64 + mt * 16 + g;
            const int row[2] = {cur.r0 + (ra < cur.cnt ? ra : 0), cur.r0 + (ra + 8 < cur.cnt ? ra + 8 : 0)};
            const bool ok[2] = {ra < cur.cnt, ra + 8 < cur.cnt};
            const float* const f = fr[mt];
            if constexpr (kQ) {
                // rows quantised to the N4 form here (relu2: the next product's X): pair np is one block of 16
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    uint32_t hw[2][4];
                    uint32_t sw[2] = {0u, 0u};
#pragma unroll
                    for (int np = 0; np < 4; ++np) {
                        float v[4] = {acc[mt][np][0][2 * r], acc[mt][np][0][2 * r + 1], acc[mt][np][1][2 * r], acc[mt][np][1][2 * r + 1]};
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float u = v[e] * f[r], up = fmaxf(u, 0.0f);
                            v[e] = E == GemmEpi::relu2_f16 ? fminf(up * up, 65504.0f) : u;
                        }
#pragma unroll
                        for (int tm = 0; tm < kOT; ++tm) {
                            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                            const uint32_t sc = e5_of(m * (1.0f / 6.0f));
                            const float s = e5_val(sc), inv = sc ? rcp(s) : 0.0f;
                            const uint32_t c = e2m1x4(v[0] * inv, v[2] * inv, v[1] * inv, v[3] * inv);
                            hw[tm][np] = c;
                            sw[tm] |= sc << (8 * np);
                            if (tm + 1 < kOT) {
                                residual2(c, s, v[0], v[2]);
                                residual2(c >> 8, s, v[1], v[3]);
                            }
                        }
                    }
                    const int step = (colp >> 2);
                    uint8_t* const qy = static_cast<uint8_t*>(p.y) + static_cast<size_t>(row[r]) * p.ldy + step * 64;
                    const bool put = ok[r] && step * 64 < p.n;
#pragma unroll
                    for (int tm = 0; tm < kOT; ++tm) {
                        // 4 x 4 transpose of half-words over the quad: lane t gets block t's 8 code bytes
                        const uint32_t s0 = odd ? (hw[tm][0] | hw[tm][2] << 16) : (hw[tm][1] | hw[tm][3] << 16);
                        const uint32_t k0 = odd ? (hw[tm][1] | hw[tm][3] << 16) : (hw[tm][0] | hw[tm][2] << 16);
                        const uint32_t o0 = __shfl_xor_sync(0xffffffffu, s0, 1);
                        const uint32_t e0 = odd ? o0 : k0, e1 = odd ? k0 : o0;   // from lanes (t & 2), (t & 2) + 1
                        const uint32_t lo = prmt(e0, e1, 0x5410), hi = prmt(e0, e1, 0x7632);   // blocks (t & 1), 2 + (t & 1)
                        const uint32_t o1 = __shfl_xor_sync(0xffffffffu, (t & 2) ? lo : hi, 2);
                        const uint2 w = (t & 2) ? make_uint2(o1, hi) : make_uint2(lo, o1);
                        if (put) *reinterpret_cast<uint2*>(qy + tm * 32 + t * 8) = w;
                    }
                    if (put && t == 0)
                        *reinterpret_cast<uint2*>(p.ys + static_cast<size_t>(row[r]) * n4_scales(p.ldy) + step * 8) = make_uint2(sw[0], sw[1]);
                }
            } else if constexpr (E == GemmEpi::store_f16) {
                const bool f32 = p.y2 && !kGrouped && colp * 16 >= p.nsplit;   // the last outputs in fp32 beside them
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (f32) {
#pragma unroll
                        for (int np = np0; np < np0 + 2; ++np) {
                            const int n = (colp + np) * 16;
                            if (!ok[r] || n >= p.n) continue;
                            float2* const q = reinterpret_cast<float2*>(p.y2 + static_cast<size_t>(row[r]) * p.ldy2 + n - p.nsplit +
                                                                        8 * (t >> 1) + 2 * (t & 1));
                            q[0] = make_float2(acc[mt][np][0][2 * r] * f[r], acc[mt][np][0][2 * r + 1] * f[r]);
                            q[2] = make_float2(acc[mt][np][1][2 * r] * f[r], acc[mt][np][1][2 * r + 1] * f[r]);
                        }
                        continue;
                    }
                    // lanes t, t ^ 1 hold the same 8 outputs of both pairs of two: each takes the 8 of one pair
                    {
                        const int np = np0;
                        uint32_t u[2][2];
#pragma unroll
                        for (int j = 0; j < 2; ++j)
#pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                const __half2 v = __floats2half2_rn(acc[mt][np + j][h][2 * r] * f[r], acc[mt][np + j][h][2 * r + 1] * f[r]);
                                u[j][h] = *reinterpret_cast<const uint32_t*>(&v);
                            }
                        const uint32_t o0 = __shfl_xor_sync(0xffffffffu, odd ? u[0][0] : u[1][0], 1);
                        const uint32_t o1 = __shfl_xor_sync(0xffffffffu, odd ? u[0][1] : u[1][1], 1);
                        const uint4 w = odd ? make_uint4(o0, u[1][0], o1, u[1][1]) : make_uint4(u[0][0], o0, u[0][1], o1);
                        const int n = (colp + np + (t & 1)) * 16 + 8 * (t >> 1);
                        if (ok[r] && n < p.n)
                            *reinterpret_cast<uint4*>(static_cast<__half*>(p.y) + static_cast<size_t>(row[r]) * p.ldy + n) = w;
                    }
                }
            } else {
                // the old values of 16 rows first: the loads do not wait on each other
                float4 old[2][2];
                if constexpr (E == GemmEpi::add_f32) {
#pragma unroll
                    for (int r = 0; r < 2; ++r)
#pragma unroll
                        for (int np = np0; np < np0 + 2; ++np) {
                            const int n = (colp + np) * 16 + 4 * t;
                            old[r][np - np0] = ok[r] && n < p.n ? *reinterpret_cast<const float4*>(static_cast<const float*>(p.y) +
                                                                                           static_cast<size_t>(row[r]) * p.ldy + n)
                                                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                }
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int np = np0; np < np0 + 2; ++np) {
                        const int n = (colp + np) * 16 + 4 * t;
                        const float u[4] = {acc[mt][np][0][2 * r], acc[mt][np][0][2 * r + 1], acc[mt][np][1][2 * r], acc[mt][np][1][2 * r + 1]};
                        const float ox = __shfl_xor_sync(0xffffffffu, odd ? u[0] : u[2], 1);
                        const float oy = __shfl_xor_sync(0xffffffffu, odd ? u[1] : u[3], 1);
                        float4 v = odd ? make_float4(ox, oy, u[2], u[3]) : make_float4(u[0], u[1], ox, oy);
                        v.x *= f[r], v.y *= f[r], v.z *= f[r], v.w *= f[r];
                        if constexpr (E == GemmEpi::add_f32)
                            v.x += old[r][np - np0].x, v.y += old[r][np - np0].y, v.z += old[r][np - np0].z, v.w += old[r][np - np0].w;
                        if (ok[r] && n < p.n)
                            *reinterpret_cast<float4*>(static_cast<float*>(p.y) + static_cast<size_t>(row[r]) * p.ldy + n) = v;
                    }
            }
        }
        clear(np0);
        clear(np0 + 1);
        if (kQ) clear(2), clear(3);
    };

    if constexpr (!kBars) {
        cp_wait<ST - 2>();
        __syncthreads();
    }
    while (true) {
        if constexpr (kBars) bar_wait(bars + C::kBar * slot, rpar);
        const bool last = kt == KT - 1;
        // a tile's missing columns and rows cost no products
        const bool on = cur.gbase * 8 + wc * 64 < p.n, on0 = on && wr * 64 < cur.cnt, on1 = on && wr * 64 + 32 < cur.cnt;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            ldsm4(a[mt][0], slot * C::kStage + a0off + mt * 1024);
            if (kTerms == 2) ldsm4(a[mt][1], slot * C::kStage + a1off + mt * 1024);
            sa[mt] = lds(soff + scb * C::kXS + (kt & 3) * 8, mt * 512);
        }
        // The operands of a pair of outputs are fetched while the products of the one before run, and so is the rest
        // of the stage's bookkeeping: two warps share a scheduler, and what they do between the products is lost only
        // when both do it at once, as they would after the barrier.
#pragma unroll
        for (int np = 0; np < 4; ++np) {
            const B b = fetch_b(np);
            // Once a stage, all warps in it: the next stage's data are in, and no warp reads the stage before, which
            // the loads below overwrite. Not at the stage's start: there the ldmatrix and the loads of all warps would
            // wait at the same time (2026-12-25: shared expert, experts' second product and in_proj -3 to -5 %).
            if constexpr (!kBars) {
                if (np == 0) {
                    cp_wait<ST - 3>();
                    __syncthreads();
                }
            } else if (np == 3) {   // the stage's last reads
                __syncwarp();
                if (lane == 0) bar_arrive(bars + C::kBar * slot + 8);
            }
            if (on0) products(np, b, 0);
            if (np == 0) load_x();
            if (np == 1) load_w();
            if (np == 2 && last) {
#pragma unroll
                for (int m = 0; m < 4; ++m)
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int ra = wr * 64 + m * 16 + g + 8 * r, row = cur.r0 + (ra < cur.cnt ? ra : 0);
                        fr[m][r] = cur.gscale * *reinterpret_cast<const float*>(
                            p.qs + (static_cast<size_t>(p.gather ? p.gather[row] : row) + 1) * n4_scales(p.k) - 4);
                    }
            }
            if constexpr (E == GemmEpi::add_f32) {
                // the old outputs come into L2 a quarter a stage before they are added to: all CTAs reach their last
                // stage at about the same time, and DRAM would have nothing to do before it and too much at it
                const int i = kt - (KT - 6);
                if (np == 3 && i >= 0 && i < 4) {
                    const int r = wr * 64 + i * 16 + (lane >> 1), n = cur.gbase * 8 + wc * 64 + (lane & 1) * 32;
                    if (r < cur.cnt && n < p.n)
                        asm volatile("prefetch.global.L2 [%0];" ::"l"(static_cast<const float*>(p.y) +
                                                                      static_cast<size_t>(cur.r0 + r) * p.ldy + n));
                }
            }
            if (on1) products(np, b, 1);
        }
        if (slot == ST - 1) slot = 0, rpar ^= 1;
        else ++slot;
        if (last || (kt & 3) == 3) scb = scb == C::kSB - 1 ? 0 : scb + 1;
        if (!last) {
            ++kt;
            continue;
        }
        kt = 0;
        emit(0);
        if (!kQ) emit(2);
        if (++ti == mine) break;
        cur = nxt;
    }
    if constexpr (!kBars) cp_wait<0>();
}

// ---- producers of N4 rows: lane t of a quad holds inputs 4 t .. 4 t + 3 of a block of 16 --------------------------
// The exponent shift of a row whose largest |value| is m, and its factor (row_factor).
__device__ __forceinline__ int row_off(float m) { return static_cast<int>(e5_of(m * (1.0f / 6.0f)) >> 3) - 14; }
// Writes the lane's 4 code bytes and, lanes 0 and 1, the scale byte of term t; q64, s64: the codes and scales of the
// block's 64 inputs, blk its place in them. v is used up. kTerms 1: only term 0, the other scales 0.
template <int kTerms = 2>
__device__ __forceinline__ void put_quad(float (&v)[4], int off, int t, uint8_t* q64, uint8_t* s64, int blk) {
    uint32_t c[2] = {0u, 0u}, sc[2] = {0u, 0u};
#pragma unroll
    for (int tm = 0; tm < kTerms; ++tm) {
        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        const uint32_t e5 = e5_of(m * (1.0f / 6.0f));
        const float s = e5_val(e5), inv = e5 ? rcp(s) : 0.0f;
        const uint32_t lo = e2m1x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);   // a code a nibble
        if (tm + 1 < kTerms) {
            residual2(lo, s, v[0], v[1]);
            residual2(lo >> 8, s, v[2], v[3]);
        }
        c[tm] = (lo & 0xfu) | (lo & 0xf0u) << 4 | (lo & 0xf00u) << 8 | (lo & 0xf000u) << 12;   // a code a byte
        sc[tm] = e4_of(e5, off);
    }
    if (t < 2) s64[4 * t + blk] = static_cast<uint8_t>(sc[t]);
    if constexpr (kTerms == 1) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, c[0], 1);
        if (!(t & 1)) *reinterpret_cast<uint32_t*>(q64 + 8 * blk + 4 * (t >> 1)) = c[0] | o << 4;
        return;
    }
    // lane 2 w holds the low nibbles of word w of both terms, lane 2 w + 1 the high ones: each takes one term
    const uint32_t o = __shfl_xor_sync(0xffffffffu, (t & 1) ? c[0] : c[1], 1);
    const uint32_t w = (t & 1) ? (o | c[1] << 4) : (c[0] | o << 4);
    *reinterpret_cast<uint32_t*>(q64 + 32 * (t & 1) + 8 * blk + 4 * (t >> 1)) = w;
}

}  // namespace fp4::nh::n4
