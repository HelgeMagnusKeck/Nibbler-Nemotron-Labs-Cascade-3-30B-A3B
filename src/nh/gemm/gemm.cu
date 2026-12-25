// gemm.cu - the prompt-path product of gemm.h for the RTX 4070 Laptop GPU (sm_89): mma.sync m16n8k16 f16 -> f32,
// the weight fragments built in registers straight from the R8 bytes in shared memory (no f16 copy of the weights),
// cp.async pipeline for the R8 bytes, the scales and the X tile. (An int8 path was measured and dropped: see the
// lab numbers of tests/nh/gemm/mma_peak.cu and the note at the tile configurations.)
//
// How R8 meets the tensor core: one mma's B operand (k16 x n8) is exactly one R8 block of one group of 8 rows. The
// sum over k does not care about the order of the 16 inputs, so mma k-slots {2t, 2t+1, 2t+8, 2t+9} of lane (g, t)
// are mapped to inputs {4t .. 4t+3}: lane t then needs exactly chunk t of the block, and its 32-bit word q holds
// inputs 4t..4t+3 of rows q (low nibbles) and q+4 (high nibbles). The n order is free as well: lanes g = 0..3 take
// word q = g of group 2p, lanes g = 4..7 word q = g-4 of group 2p+1, and the one word feeds two mmas, "lo" (rows q,
// the low nibbles) and "hi" (rows q+4). The A side (X) uses the same input order: lane (g, t) loads inputs 4t..4t+3
// of rows g and g+8 with one 8-byte load each. E2M1 * E4M3 is exact in f16 (6 significant bits, >= 2^-18 after the
// 2^-8 below); gscale * 256 is applied in fp32 at the end.
#include "src/nh/gemm/gemm.h"
#include "src/nh/machine.h"

#include <algorithm>
#include <cstdlib>

namespace fp4::nh {

namespace {

struct Params {
    const uint8_t* nib;   // dense: the matrix
    const uint8_t* scl;
    float gscale;
    const GemmGroup* groups;   // grouped: the matrices and the tile list
    const int* tiles;
    const int* gather;
    const __half* x;
    void* y;
    int ldx, ldy, n, k, rows;
};

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// 16 bytes global -> shared without registers; bytes = 0 fills the 16 bytes with zeros (rows past the end).
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, uint32_t bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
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
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ void cp4(uint32_t dst, const void* src, uint32_t bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void ldsm4(uint32_t (&a)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
// two f16 pairs -> 4 e4m3 bytes (rounded to nearest, saturating), a.lo a.hi b.lo b.hi from the low byte up
__device__ __forceinline__ uint32_t f8pack(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("{ .reg .b16 l, h;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 l, %1;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 h, %2;\n"
        "  mov.b32 %0, {l, h}; }\n"
        : "=r"(d) : "r"(a), "r"(b));
    return d;
}
__device__ __forceinline__ void mma8(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_h(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// One R8 word -> the B fragments of the lo mma (rows q) and the hi mma (rows q+4). w: byte i = input 4t+i, low
// nibble row q, high nibble row q+4. slo / shi: the two rows' block scales as f16 pairs {s*2^6, s*2^6}.
// E2M1 code s.e1.e0.m -> f16 bits with sign at bit 15 and e1.e0.m at bits 11..9 is exactly code * 2^-14 (e = 0,
// m = 1 lands on the f16 subnormal 2^-15 = 0.5 * 2^-14); times s * 2^6 that is value * 2^-8, exact in f16.
__device__ __forceinline__ void dequant(uint32_t w, uint32_t slo, uint32_t shi, uint32_t (&lo)[2], uint32_t (&hi)[2]) {
    const uint32_t t0 = prmt(w, 0, 0x4140), t1 = prmt(w, 0, 0x4342);   // bytes {b0, 0, b1, 0}, {b2, 0, b3, 0}
    const uint32_t l0 = ((t0 << 12) & 0x80008000u) | ((t0 << 9) & 0x0E000E00u);
    const uint32_t l1 = ((t1 << 12) & 0x80008000u) | ((t1 << 9) & 0x0E000E00u);
    const uint32_t h0 = ((t0 << 8) & 0x80008000u) | ((t0 << 5) & 0x0E000E00u);
    const uint32_t h1 = ((t1 << 8) & 0x80008000u) | ((t1 << 5) & 0x0E000E00u);
    lo[0] = hmul2(l0, slo);
    lo[1] = hmul2(l1, slo);
    hi[0] = hmul2(h0, shi);
    hi[1] = hmul2(h1, shi);
}

// E4M3 byte q of a scale word -> {s * 2^6, s * 2^6} as f16: the byte shifted left by 7 is s * 2^-8 in f16 (E4M3
// subnormals included), times 2^14 in f16 (exact, s * 2^6 <= 28672).
// kH (f16 accumulators): {s * 2^2, s * 2^2}, 16 times smaller, so that a stage's f16 sum keeps that much headroom.
template <bool kH>
__device__ __forceinline__ uint32_t scale_pair(uint32_t word, uint32_t sel) {
    return hmul2(prmt(word, 0, sel) << 7, kH ? 0x64006400u : 0x74007400u);
}

template <GemmEpi E>
__device__ __forceinline__ void store2(void* y, size_t off, float v0, float v1) {
    if constexpr (E == GemmEpi::store_f32) {
        *reinterpret_cast<float2*>(static_cast<float*>(y) + off) = make_float2(v0, v1);
    } else if constexpr (E == GemmEpi::add_f32) {
        float2* p = reinterpret_cast<float2*>(static_cast<float*>(y) + off);
        const float2 o = *p;
        *p = make_float2(o.x + v0, o.y + v1);
    } else if constexpr (E == GemmEpi::store_f16) {
        *reinterpret_cast<__half2*>(static_cast<__half*>(y) + off) = __floats2half2_rn(v0, v1);
    } else {
        v0 = fmaxf(v0, 0.0f);
        v1 = fmaxf(v1, 0.0f);
        *reinterpret_cast<__half2*>(static_cast<__half*>(y) + off) =
            __floats2half2_rn(fminf(v0 * v0, 65504.0f), fminf(v1 * v1, 65504.0f));
    }
}

// BM x BN output tile per block, warps of WM x WN, BK inputs per pipeline stage, STAGES stages in flight.
template <int BM, int BN, int WM, int WN, int BK, int STAGES, int MINB>
struct Cfg {
    static constexpr int kWarpsM = BM / WM, kWarpsN = BN / WN, kThreads = kWarpsM * kWarpsN * 32;
    static constexpr int kMT = WM / 16, kNP = WN / 16, kBKB = BK / 16, kCPR = BK / 8;
    static constexpr int kXB = BM * BK * 2, kWB = (BN / 8) * kBKB * 64, kSB = (BN / 8) * kBKB * 8;
    static constexpr int kStage = kXB + kWB + kSB, kSmem = kStage * STAGES;
    static constexpr int kXC = BM * kCPR / kThreads;          // X chunks per thread and stage
    static constexpr int kWC = (BN / 8) * kBKB * 4;            // R8 chunks per stage
    static constexpr int kSC = (BN / 8) * kBKB / 2;            // scale chunks per stage
    static_assert(BM * kCPR % kThreads == 0 && BK >= 32 && BK % 32 == 0 && WM % 16 == 0 && WN % 16 == 0);
    static_assert(BM % WM == 0 && BN % WN == 0 && STAGES >= 2);
    static constexpr int bm = BM, bn = BN, wm = WM, bk = BK, stages = STAGES, minb = MINB;
};

// X rows in shared memory: BK halves per row, 16-byte chunks XOR-swizzled so that the 8-byte loads of lanes g = 0..3
// (rows 0..3 of an m16 tile, chunks 2kk and 2kk+1) hit distinct banks.
template <int CPR>
__device__ __forceinline__ int xswz(int r) {
    if constexpr (CPR >= 8) return (r & 3) << 1;
    else return ((r >> 1) & 1) << 1;
}

template <class C, GemmEpi E, bool kGrouped, bool kH>
__global__ void __launch_bounds__(C::kThreads, C::minb) gemm_kernel(const Params p) {
    constexpr int BM = C::bm, BN = C::bn, WM = C::wm, BK = C::bk, STAGES = C::stages;
    constexpr int MT = C::kMT, NP = C::kNP, BKB = C::kBKB, CPR = C::kCPR, XC = C::kXC;
    extern __shared__ __align__(128) uint8_t smem[];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / C::kWarpsN, wn = warp % C::kWarpsN;
    const int g = lane >> 2, t = lane & 3;

    const uint8_t* nib;
    const uint8_t* scl;
    float gscale;
    int r0, cnt;
    if constexpr (kGrouped) {
        const int* tl = p.tiles + 3 * blockIdx.y;
        cnt = tl[2];
        if (cnt <= 0) return;
        r0 = tl[1];
        const GemmGroup gr = p.groups[tl[0]];
        nib = gr.nib;
        scl = gr.scl;
        gscale = gr.gscale;
    } else {
        nib = p.nib;
        scl = p.scl;
        gscale = p.gscale;
        r0 = blockIdx.y * BM;
        cnt = min(BM, p.rows - r0);
    }
    const int KB = p.k / 16, KT = p.k / BK, NG = p.n / 8;
    const int gbase = blockIdx.x * (BN / 8);

    // The load plan: which 16-byte chunks this thread copies each stage (the same ones every stage, BK further on).
    const __half* xsrc[XC];
    uint32_t xdst[XC], xbytes[XC];
#pragma unroll
    for (int i = 0; i < XC; ++i) {
        const int idx = tid + i * C::kThreads, r = idx / CPR, c = idx % CPR;
        const bool ok = r < cnt;
        int row = r0 + (ok ? r : 0);
        if (p.gather) row = p.gather[row];
        xsrc[i] = p.x + static_cast<size_t>(row) * p.ldx + c * 8;
        xdst[i] = r * (BK * 2) + ((c ^ xswz<CPR>(r)) * 16);
        xbytes[i] = ok ? 16 : 0;
    }
    // R8 bytes: group gi's BKB blocks of a stage are BK * 4 contiguous bytes; in shared memory the two groups of a
    // pair sit side by side per block ([pair][block][2][64]) so a warp's 32 word loads cover 128 distinct bytes.
    constexpr int WCT = (C::kWC + C::kThreads - 1) / C::kThreads, SCT = (C::kSC + C::kThreads - 1) / C::kThreads;
    const uint8_t* wsrc[WCT];
    uint32_t wdst[WCT], wbytes[WCT];
#pragma unroll
    for (int i = 0; i < WCT; ++i) {
        const int idx = min(tid + i * C::kThreads, C::kWC - 1);
        const int gi = idx / (BKB * 4), rem = idx % (BKB * 4), b = rem >> 2, c = rem & 3;
        const bool ok = gbase + gi < NG && tid + i * C::kThreads < C::kWC;
        wsrc[i] = nib + static_cast<size_t>(ok ? gbase + gi : 0) * KB * kR8Block + rem * 16;
        wdst[i] = (((gi >> 1) * BKB + b) * 2 + (gi & 1)) * 64 + c * 16;
        wbytes[i] = ok ? 16 : 0;
    }
    const uint8_t* ssrc[SCT];
    uint32_t sdst[SCT], sbytes[SCT];
#pragma unroll
    for (int i = 0; i < SCT; ++i) {
        const int idx = min(tid + i * C::kThreads, C::kSC - 1);
        const int gi = idx / (BKB / 2), h = idx % (BKB / 2);
        const bool ok = gbase + gi < NG && tid + i * C::kThreads < C::kSC;
        ssrc[i] = scl + static_cast<size_t>(ok ? gbase + gi : 0) * KB * kR8Scales + h * 16;
        sdst[i] = gi * BKB * 8 + h * 16;
        sbytes[i] = ok ? 16 : 0;
    }
    const uint32_t sbase = smem_addr(smem);
    auto load_stage = [&](int slot, int kt) {
        const uint32_t xs = sbase + slot * C::kStage, ws = xs + C::kXB, ss = ws + C::kWB;
#pragma unroll
        for (int i = 0; i < XC; ++i) cp16(xs + xdst[i], xsrc[i] + kt * BK, xbytes[i]);
#pragma unroll
        for (int i = 0; i < WCT; ++i)
            if (C::kWC % C::kThreads == 0 || tid + i * C::kThreads < C::kWC)
                cp16(ws + wdst[i], wsrc[i] + kt * BK * 4, wbytes[i]);
#pragma unroll
        for (int i = 0; i < SCT; ++i)
            if (C::kSC % C::kThreads == 0 || tid + i * C::kThreads < C::kSC)
                cp16(ss + sdst[i], ssrc[i] + kt * BKB * kR8Scales, sbytes[i]);
    };

    float acc[MT][NP][2][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NP; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][j][h][q] = 0.0f;

    // Per-lane constant parts of the shared-memory addresses.
    const int mrows = cnt - wm * WM;   // rows of this warp's band that exist (grouped tiles skip empty m16 tiles)
    const uint32_t ssel = (g & 3) * 0x0101u + 0x4040u;   // prmt: byte q of a word into bytes 0 and 2, zeros between
    int xoff[BKB];
#pragma unroll
    for (int kk = 0; kk < BKB; ++kk)
        xoff[kk] = (wm * WM + g) * (BK * 2) + (((2 * kk + (t >> 1)) ^ xswz<CPR>(g)) * 16) + (t & 1) * 8;
    const int woff = (g >> 2) * 64 + 16 * t + 4 * (g & 3);
    const int soff = (g >> 2) * BKB * 8;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KT) load_stage(s, s);
        cp_commit();
    }

    for (int kt = 0; kt < KT; ++kt) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        if (kt + STAGES - 1 < KT) load_stage((kt + STAGES - 1) % STAGES, kt + STAGES - 1);
        cp_commit();

        const uint8_t* xs = smem + (kt % STAGES) * C::kStage;
        const uint8_t* ws = xs + C::kXB;
        const uint8_t* ss = ws + C::kWB;
        if (kGrouped && mrows <= 0) continue;
        // kH: the sums of every 64 inputs (4 k16 steps) in f16 (twice the mma rate of f32 accumulators), added to
        // the f32 ones after them: a 128-input stage keeps the rounding of a 64-input one
        constexpr int kHK = 4;
        uint32_t hacc[kH ? MT : 1][kH ? NP : 1][2][2];
#pragma unroll
        for (int kk = 0; kk < BKB; ++kk) {
            if constexpr (kH) if (kk % kHK == 0) {
#pragma unroll
                for (int i = 0; i < MT; ++i)
#pragma unroll
                    for (int j = 0; j < NP; ++j)
#pragma unroll
                        for (int h = 0; h < 2; ++h) hacc[i][j][h][0] = hacc[i][j][h][1] = 0u;
            }
            uint32_t a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (kGrouped && mt * 16 >= mrows) break;
                const uint2 v0 = *reinterpret_cast<const uint2*>(xs + xoff[kk] + mt * 16 * (BK * 2));
                const uint2 v1 = *reinterpret_cast<const uint2*>(xs + xoff[kk] + (mt * 16 + 8) * (BK * 2));
                a[mt][0] = v0.x;
                a[mt][1] = v1.x;
                a[mt][2] = v0.y;
                a[mt][3] = v1.y;
            }
#pragma unroll
            for (int np = 0; np < NP; ++np) {
                const int pi = wn * NP + np;
                const uint32_t w = *reinterpret_cast<const uint32_t*>(ws + (pi * BKB + kk) * 128 + woff);
                const uint2 sw = *reinterpret_cast<const uint2*>(ss + pi * 2 * BKB * 8 + soff + kk * 8);
                uint32_t lo[2], hi[2];
                dequant(w, scale_pair<kH>(sw.x, ssel), scale_pair<kH>(sw.y, ssel), lo, hi);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (kGrouped && mt * 16 >= mrows) break;
                    if constexpr (kH) {
                        mma_h(hacc[mt][np][0], a[mt], lo[0], lo[1]);
                        mma_h(hacc[mt][np][1], a[mt], hi[0], hi[1]);
                    } else {
                        mma(acc[mt][np][0], a[mt], lo[0], lo[1]);
                        mma(acc[mt][np][1], a[mt], hi[0], hi[1]);
                    }
                }
            }
            if constexpr (kH) if (kk % kHK == kHK - 1 || kk == BKB - 1) {
#pragma unroll
                for (int i = 0; i < MT; ++i)
#pragma unroll
                    for (int j = 0; j < NP; ++j)
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[i][j][h][0]));
                            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[i][j][h][1]));
                            acc[i][j][h][0] += f0.x;
                            acc[i][j][h][1] += f0.y;
                            acc[i][j][h][2] += f1.x;
                            acc[i][j][h][3] += f1.y;
                        }
            }
        }
    }
    cp_wait<0>();

    // Lane (g, t) holds, per m16 tile, rows g and g+8; per pair and half h, outputs n and n+1 with
    // n = 8 * (group 2pi + t/2) + 4h + 2 (t & 1).
    const float sc = gscale * (kH ? 4096.0f : 256.0f);
#pragma unroll
    for (int np = 0; np < NP; ++np) {
        const int grp = gbase + 2 * (wn * NP + np) + (t >> 1);
        if (grp >= NG) continue;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = 8 * grp + 4 * h + 2 * (t & 1);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int ra = wm * WM + mt * 16 + g;
                if (ra < cnt)
                    store2<E>(p.y, static_cast<size_t>(r0 + ra) * p.ldy + n, acc[mt][np][h][0] * sc, acc[mt][np][h][1] * sc);
                if (ra + 8 < cnt)
                    store2<E>(p.y, static_cast<size_t>(r0 + ra + 8) * p.ldy + n, acc[mt][np][h][2] * sc,
                              acc[mt][np][h][3] * sc);
            }
        }
    }
}

// The f16-accumulator form of a configuration (nh_gemm_bench f16, 2026-12-22). With the f16 sums beside the f32 ones
// the 64 x 32 warp tiles need 164-182 registers (at 2 blocks per SM, 128, they spill 104-208 bytes), so the dense
// form runs 1 block per SM, with 128-input stages (2 of them): 1-4 % faster than 64 inputs at 3 stages at 8192 rows
// (in_proj 49.4 against 47.5 TFLOPS, out_proj 47.7 / 45.7, lm_head 47.0 / 45.6); 16 warps of 32 x 32 with 64-input
// stages reach only 40-44. The kernel moves the f16 sums into f32 every 64 inputs, so the rounding bound and the
// headroom stay those of a 64-input stage: summing all 128 in f16 is 3-7 % faster still (in_proj 52.0, shared up 55.2
// against 51.9) but gives 1.6-1.8 times the worst error in nh_gemm_tests and half the headroom, and the shared
// expert's down product sums relu^2 activations. The grouped form: 8 warps of 32 x 32 on the 64-row tiles, 3 stages,
// 2 blocks per SM: up / down 19.1 / 18.3 against 13.2 / 13.3 TFLOPS at 512 tokens, 33.9 / 32.9 against 28.5 / 28.3 at
// 2048, 38.7 / 38.4 against 36.3 / 35.9 at 8192 (the f32 form's 128-row tiles at 1 block per SM before).
template <class C> struct HCfg { using T = C; };

// Tile configurations, measured with nh_gemm_bench (tile variants side by side, 2026-12-22): 128 x 128 tiles, 8 warps
// of 64 x 32, 2 stages and 2 blocks per SM beat 3 stages at 1 block per SM by 5-20 % (in_proj 4096 rows 34.3 against
// 31.6 TFLOPS, out_proj 1024 rows 34.8 against 28.5). A grid of fewer than two waves of those tiles (out_proj at 512
// rows: 84 tiles for 72 slots) runs better with 64-row tiles (32.8 against 28.2). The grouped product uses tiles of
// kGemmTileRows = 64 rows with empty m16 tiles skipped. With f32 sums 128-row tiles were faster at 2048 and 8192
// tokens (28.4 against 25.9, 34.3 against 32.4 TFLOPS), but the f16 form, used on every tile list at least half full,
// is faster on 64-row ones (above); f32 on 64-row tiles: up 18.7 / 30.1 / 34.6 at 512 / 2048 / 8192. An int8 path
// (X int8 per 16, E2M1 as u8 2 * e2m1 + 12, s8 x u8 mma per R8 block, fp32 rescale per block) reached 34-36 TOPS
// against these tiles' 34-38 TFLOPS: the per-block rescale (I2F, FMUL, FFMA per output) costs more than the 4x faster
// mma saves (without it 73-81 TOPS), and int8 X adds 0.46 % RMS error. Dropped.
using DenseCfg = Cfg<128, 128, 64, 32, 64, 2, 2>;
using SmallCfg = Cfg<64, 128, 64, 16, 64, 3, 2>;
using GroupCfg = Cfg<kGemmTileRows, 128, 64, 32, 64, 2, 2>;
template <> struct HCfg<DenseCfg> { using T = Cfg<128, 128, 64, 32, 128, 2, 1>; };
template <> struct HCfg<GroupCfg> { using T = Cfg<64, 128, 32, 32, 64, 3, 2>; };
constexpr int kSlots = 2 * kSMs;   // DenseCfg blocks resident at once

template <class C, GemmEpi E, bool kGrouped>
void launch_epi(const Params& p, dim3 grid, GemmAcc acc, cudaStream_t s) {
    using H = typename HCfg<C>::T;
    const int bm = acc == GemmAcc::f16 ? H::bm : C::bm;   // the two forms may differ in tile height
    if (!kGrouped) grid.y = (p.rows + bm - 1) / bm;
    static const bool once = [] {
        cudaFuncSetAttribute(gemm_kernel<C, E, kGrouped, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::kSmem);
        cudaFuncSetAttribute(gemm_kernel<H, E, kGrouped, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, H::kSmem);
        return true;
    }();
    (void)once;
    if (acc == GemmAcc::f16) gemm_kernel<H, E, kGrouped, true><<<grid, H::kThreads, H::kSmem, s>>>(p);
    else gemm_kernel<C, E, kGrouped, false><<<grid, C::kThreads, C::kSmem, s>>>(p);
}

template <class C, bool kGrouped>
void launch(const Params& p, dim3 grid, GemmEpi epi, GemmAcc acc, cudaStream_t s) {
    switch (epi) {
    case GemmEpi::store_f32: launch_epi<C, GemmEpi::store_f32, kGrouped>(p, grid, acc, s); break;
    case GemmEpi::store_f16: launch_epi<C, GemmEpi::store_f16, kGrouped>(p, grid, acc, s); break;
    case GemmEpi::add_f32: launch_epi<C, GemmEpi::add_f32, kGrouped>(p, grid, acc, s); break;
    case GemmEpi::relu2_f16: launch_epi<C, GemmEpi::relu2_f16, kGrouped>(p, grid, acc, s); break;
    }
}

// ------------------------------------------------------------------------------------------------ FP8 form
// (lab/hw/f8gemm.cu, 2026-12-22.) mma.sync m16n8k32 e4m3 x e4m3 -> f16 sums: 143 TFLOPS peak on this GPU against
// 71.5 for the f16 form (nh_mma_peak). X arrives as e4m3 with a power-of-two scale per row and 128 inputs
// (gemm_quant_x8: |x^| < 32); a weight enters as e4m3(e2m1 * s * 2^-8), s its E4M3 block scale (<= 448, so
// |w^| <= 10.5), built in registers from the R8 word as dequant() does and rounded by cvt. A 128-input f16 sum stays
// under 128 * 32 * 10.5 = 43008; it is moved into f32 times X's scale. Blocks of 128 rows x 128 outputs, 8 warps of
// 128 rows x 16 outputs (each weight fragment serves 8 m16 tiles), 128-input stages x 3, X fragments by ldmatrix.
// Lab, 1024 rows, NVFP4-like scales: in_proj 79.5 TFLOPS against 46.4 for the f16 form, out_proj 75.7 / 38.8, shared
// up / down 73.1 / 76.5 against 36.5; error 3.6 % RMS of the outputs (X's e4m3) against 4e-4.
namespace f8 {
constexpr int BM = 128, BN = 128, BK = 128, ST = 3, kThreads = 256, MT = BM / 16, BKB = BK / 16, FL = 128;
constexpr int kXB = BM * BK, kWB = (BN / 8) * BKB * 64, kSB = (BN / 8) * BKB * 8, kQB = BM * 4;
constexpr int kStage = kXB + kWB + kSB + kQB, kSmem = kStage * ST;
static_assert(BM * 4 * BN <= kSmem);
constexpr int kQStage = 8192;   // kQ: the e4m3 tile's staging rows, past the row maxima ((kThreads / 32 + 1) * BM floats)
static_assert((kThreads / 32 + 1) * BM * 4 <= kQStage && kQStage + BM * BN <= kSmem);
constexpr int kXC = BM * (BK / 16) / kThreads, kWC = (BN / 8) * BKB * 4 / kThreads, kSC = (BN / 8) * BKB / 2;
static_assert(kXC * kThreads == BM * (BK / 16) && kWC * kThreads == (BN / 8) * BKB * 4 && kSC <= kThreads);
static_assert(BM <= kThreads && BK == FL && BM == kGemmTileRowsF8);
}  // namespace f8

struct P8 {
    const uint8_t* nib;   // dense: the matrix
    const uint8_t* scl;
    float gscale;
    const GemmGroup* groups;   // grouped: the matrices and the tile list
    const int* tiles;
    const int* gather;
    const uint8_t* q;   // X e4m3 [.][k]
    const float* sx;    // [.][ceil(k / 128)]
    void* y;
    float* sy;   // kQ: the e4m3 Y's scales [.][ceil(n / 128)]
    int ldy, n, k, rows;
    float* y2;   // store_f16 with y2: outputs n >= nsplit (a multiple of BN) as f32 to y2[.][n - nsplit]
    int ldy2, nsplit;
    bool stage16;   // fp16 outputs through shared memory (NIBBLER_NO_STAGE16=1: from the fragments, A B runs)
    bool stage32;   // add_f32 through shared memory (NIBBLER_NO_STAGE32=1: from the fragments, A B runs)
};

// A warp per (row, group of 128 inputs), 4 inputs a lane (a row's last group may hold only 64).
__device__ __forceinline__ uint16_t f8x2(float lo, float hi) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}
__global__ void quant_x8_kernel(const __half* __restrict__ x, int ldx, int rows, int k, uint8_t* __restrict__ q,
                                float* __restrict__ sx) {
    const int ks = (k + f8::FL - 1) / f8::FL;
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= rows * ks) return;
    const int r = w / ks, gi = w % ks, c = gi * f8::FL + 4 * lane;
    const bool ok = c < k;
    float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (ok) {
        const uint2 v = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(r) * ldx + c);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        f[0] = a.x, f[1] = a.y, f[2] = b.x, f[3] = b.y;
    }
    float m = fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    int e = 0;
    if (m > 0.0f) frexpf(m, &e);   // m = f * 2^e, f in [0.5, 1): |x| < 2^e
    const float up = ldexpf(1.0f, 5 - e);
    if (lane == 0) sx[static_cast<size_t>(r) * ks + gi] = m > 0.0f ? ldexpf(1.0f, e - 5) : 0.0f;
    if (ok)
        *reinterpret_cast<uint32_t*>(q + static_cast<size_t>(r) * k + c) =
            f8x2(f[0] * up, f[1] * up) | (static_cast<uint32_t>(f8x2(f[2] * up, f[3] * up)) << 16);
}

// kQ: Y = relu2 rounded as relu2_f16, written in gemm_quant_x8's form (a CTA's 128 outputs are one group of 128).
template <GemmEpi E, bool kGrouped, bool kQ = false>
__global__ void __launch_bounds__(f8::kThreads, 1) gemm_f8_kernel(const P8 p) {
    using namespace f8;
    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, lane = tid & 31, wn = tid >> 5, g = lane >> 2, t = lane & 3;
    const uint8_t* nib;
    const uint8_t* scl;
    float gscale;
    int r0, cnt;
    if constexpr (kGrouped) {
        const int* tl = p.tiles + 3 * blockIdx.y;
        cnt = tl[2];
        if (cnt <= 0) return;
        r0 = tl[1];
        const GemmGroup gr = p.groups[tl[0]];
        nib = gr.nib;
        scl = gr.scl;
        gscale = gr.gscale;
    } else {
        nib = p.nib;
        scl = p.scl;
        gscale = p.gscale;
        r0 = blockIdx.y * BM;
        cnt = min(BM, p.rows - r0);
    }
    const int KB = p.k / 16, KT = (p.k + BK - 1) / BK, NG = p.n / 8, KS = (p.k + FL - 1) / FL;
    const int gbase = blockIdx.x * (BN / 8);

    // The load plan; the last stage of a k = 64 mod 128 is half empty (zero bytes: zero products).
    const uint8_t* xsrc[kXC];
    uint32_t xdst[kXC];
    int xcol[kXC];
    bool xok[kXC];
#pragma unroll
    for (int i = 0; i < kXC; ++i) {
        const int idx = tid + i * kThreads, r = idx >> 3, c = idx & 7;
        xok[i] = r < cnt;
        int row = r0 + (xok[i] ? r : 0);
        if (p.gather) row = p.gather[row];
        xsrc[i] = p.q + static_cast<size_t>(row) * p.k + c * 16;
        xdst[i] = r * BK + ((c ^ (r & 7)) * 16);
        xcol[i] = c * 16;
    }
    const uint8_t* wsrc[kWC];
    uint32_t wdst[kWC];
    int wblk[kWC];
    bool wok[kWC];
#pragma unroll
    for (int i = 0; i < kWC; ++i) {
        const int idx = tid + i * kThreads, gi = idx / (BKB * 4), rem = idx % (BKB * 4);
        wok[i] = gbase + gi < NG;
        wsrc[i] = nib + static_cast<size_t>(wok[i] ? gbase + gi : 0) * KB * kR8Block + rem * 16;
        wdst[i] = (((gi >> 1) * BKB + (rem >> 2)) * 2 + (gi & 1)) * 64 + (rem & 3) * 16;
        wblk[i] = rem >> 2;
    }
    const int sgi = tid / (BKB / 2), sh = tid % (BKB / 2);
    const bool sok = tid < kSC && gbase + sgi < NG;
    const uint8_t* ssrc = scl + static_cast<size_t>(sok ? gbase + sgi : 0) * KB * kR8Scales + sh * 16;
    const uint32_t sdst = sgi * BKB * 8 + sh * 16;
    const bool qok = tid < cnt;
    int qrow = r0 + (qok ? tid : 0);
    if (p.gather && tid < BM) qrow = p.gather[qrow];
    const float* qsrc = p.sx + static_cast<size_t>(qrow) * KS;

    const uint32_t sbase = smem_addr(smem);
    auto load_stage = [&](int slot, int kt) {
        const uint32_t xs = sbase + slot * kStage, ws = xs + kXB, ss = ws + kWB, qs = ss + kSB;
        const int k0 = kt * BK, b0 = kt * BKB;
#pragma unroll
        for (int i = 0; i < kXC; ++i) cp16(xs + xdst[i], xsrc[i] + k0, xok[i] && k0 + xcol[i] < p.k ? 16 : 0);
#pragma unroll
        for (int i = 0; i < kWC; ++i) cp16(ws + wdst[i], wsrc[i] + b0 * kR8Block, wok[i] && b0 + wblk[i] < KB ? 16 : 0);
        if (tid < kSC) cp16(ss + sdst, ssrc + b0 * kR8Scales, sok && b0 + 2 * sh < KB ? 16 : 0);
        if (tid < BM) cp4(qs + tid * 4, qsrc + kt, qok ? 4 : 0);
    };

    float acc[MT][2][4];
    uint32_t hacc[MT][2][2];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            acc[i][h][0] = acc[i][h][1] = acc[i][h][2] = acc[i][h][3] = 0.0f;
            hacc[i][h][0] = hacc[i][h][1] = 0u;
        }
    // ldmatrix lane i addresses row (i & 7) + 8 ((i >> 3) & 1) of an m16 tile, 16-byte chunk 2 kk + (i >> 4): the A
    // words a0..a3 of lane (g, t) are rows g / g+8, inputs 4t.. / 16+4t.. of the 32
    uint32_t aoff[BK / 32];
#pragma unroll
    for (int kk = 0; kk < BK / 32; ++kk)
        aoff[kk] = ((lane & 7) + 8 * ((lane >> 3) & 1)) * BK + (((2 * kk + (lane >> 4)) ^ (lane & 7)) * 16);
    const uint32_t ssel = (g & 3) * 0x0101u + 0x4040u;
    const int woff = wn * BKB * 128 + (g >> 2) * 64 + 16 * t + 4 * (g & 3);
    const int soff = wn * 2 * BKB * 8 + (g >> 2) * BKB * 8;
    // A grouped tile's m16 tiles past its rows multiply zero rows: skipping them (a break on (cnt + 15) / 16 in the
    // unrolled loops) cost the compiler its interleaving of ldmatrix and mma (168 registers instead of 184), and an
    // expert batch's up / down product took 1.23-1.28 / 1.13-1.25 ms instead of 1.00-1.04 / 0.99-1.03 (gemm_bench f8,
    // 8,192 rows, tiles 93 % filled).

#pragma unroll
    for (int st = 0; st < ST - 1; ++st) {
        if (st < KT) load_stage(st, st);
        cp_commit();
    }
    for (int kt = 0; kt < KT; ++kt) {
        cp_wait<ST - 2>();
        __syncthreads();
        if (kt + ST - 1 < KT) load_stage((kt + ST - 1) % ST, kt + ST - 1);
        cp_commit();
        const uint32_t xs = sbase + (kt % ST) * kStage;
        const uint8_t* ws = smem + (kt % ST) * kStage + kXB;
        const uint8_t* ss = ws + kWB;
        const float* qs = reinterpret_cast<const float*>(ss + kSB);
#pragma unroll
        for (int kk = 0; kk < BK / 32; ++kk) {
            uint32_t bl[2], bh[2];
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int kb = 2 * kk + b;
                const uint32_t w = *reinterpret_cast<const uint32_t*>(ws + woff + kb * 128);
                const uint2 sw = *reinterpret_cast<const uint2*>(ss + soff + kb * 8);
                uint32_t lo[2], hi[2];
                dequant(w, scale_pair<false>(sw.x, ssel), scale_pair<false>(sw.y, ssel), lo, hi);
                bl[b] = f8pack(lo[0], lo[1]);
                bh[b] = f8pack(hi[0], hi[1]);
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                uint32_t a[4];
                ldsm4(a, xs + aoff[kk] + mt * 16 * BK);
                mma8(hacc[mt][0], a, bl[0], bl[1]);
                mma8(hacc[mt][1], a, bh[0], bh[1]);
            }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const float sa = qs[mt * 16 + g], sb = qs[mt * 16 + g + 8];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mt][h][0]));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[mt][h][1]));
                acc[mt][h][0] = fmaf(f0.x, sa, acc[mt][h][0]);
                acc[mt][h][1] = fmaf(f0.y, sa, acc[mt][h][1]);
                acc[mt][h][2] = fmaf(f1.x, sb, acc[mt][h][2]);
                acc[mt][h][3] = fmaf(f1.y, sb, acc[mt][h][3]);
                hacc[mt][h][0] = hacc[mt][h][1] = 0u;
            }
        }
    }
    cp_wait<0>();
    // lane (g, t): per m16 tile rows g and g+8; half h: outputs n, n+1 of group 2 wn + t/2 (as gemm_kernel)
    const int grp = gbase + 2 * wn + (t >> 1);
    const float sc = gscale * 256.0f;
    if constexpr (kQ) {
        __syncthreads();   // every warp is done with the stages: smem holds the row maxima now
        float* red = reinterpret_cast<float*>(smem);   // [warp][row]; then [8][row]: 2^(5 - e) of the row
        const bool okg = grp < NG;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float v = fmaxf(acc[mt][h][e] * sc, 0.0f);
                    acc[mt][h][e] = okg ? __half2float(__float2half_rn(fminf(v * v, 65504.0f))) : 0.0f;
                }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {   // rows past cnt hold zero sums (their X was zero-filled)
            float ma = fmaxf(fmaxf(acc[mt][0][0], acc[mt][0][1]), fmaxf(acc[mt][1][0], acc[mt][1][1]));
            float mb = fmaxf(fmaxf(acc[mt][0][2], acc[mt][0][3]), fmaxf(acc[mt][1][2], acc[mt][1][3]));
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 1));
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 2));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 1));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 2));
            if (t == 0) {
                red[wn * BM + mt * 16 + g] = ma;
                red[wn * BM + mt * 16 + g + 8] = mb;
            }
        }
        __syncthreads();
        if (tid < BM) {
            float m = red[tid];
#pragma unroll
            for (int w = 1; w < kThreads / 32; ++w) m = fmaxf(m, red[w * BM + tid]);
            int e = 0;
            if (m > 0.0f) frexpf(m, &e);   // as quant_x8_kernel
            red[(kThreads / 32) * BM + tid] = ldexpf(1.0f, 5 - e);
            if (tid < cnt)
                p.sy[static_cast<size_t>(r0 + tid) * ((p.n + FL - 1) / FL) + blockIdx.x] =
                    m > 0.0f ? ldexpf(1.0f, e - 5) : 0.0f;
        }
        __syncthreads();
        // The e4m3 tile goes out through shared memory as whole 16-byte pieces of rows. Stored from the fragments
        // (2 bytes a lane, each 32-byte sector from two warps in four parts) it cost the shared up product 8 % at 16K
        // rows and an expert batch's up 5-6 % (gemm_bench f8 without the stores), more than f16 rows of twice the
        // bytes. Rows of 128 bytes, their 16-byte chunks swizzled by row & 7 (the 8 rows a store writes, and a
        // row's 8 chunks the copy reads, fall in different banks).
        const float* up = red + (kThreads / 32) * BM;
        uint8_t* const stg = smem + kQStage;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int nl = 16 * wn + 8 * (t >> 1) + 4 * h + 2 * (t & 1);   // the byte in the CTA's 128 outputs
            const int col = (((nl >> 4) ^ g) << 4) + (nl & 15);              // rows ra and ra + 8: ra & 7 == g
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int ra = mt * 16 + g;
                *reinterpret_cast<uint16_t*>(stg + ra * BN + col) = f8x2(acc[mt][h][0] * up[ra], acc[mt][h][1] * up[ra]);
                *reinterpret_cast<uint16_t*>(stg + (ra + 8) * BN + col) =
                    f8x2(acc[mt][h][2] * up[ra + 8], acc[mt][h][3] * up[ra + 8]);
            }
        }
        __syncthreads();
        uint8_t* const qy = static_cast<uint8_t*>(p.y) + static_cast<size_t>(blockIdx.x) * BN;
        const int nb = p.n - blockIdx.x * BN;   // this CTA's outputs (n is a multiple of 16)
#pragma unroll
        for (int i = 0; i < BM * (BN / 16) / kThreads; ++i) {
            const int idx = tid + i * kThreads, row = idx >> 3, c = idx & 7;
            if (row < cnt && c * 16 < nb)
                *reinterpret_cast<uint4*>(qy + static_cast<size_t>(r0 + row) * p.ldy + c * 16) =
                    *reinterpret_cast<const uint4*>(stg + row * BN + ((c ^ (row & 7)) << 4));
        }
        return;
    }
    if constexpr (E == GemmEpi::store_f16 || E == GemmEpi::relu2_f16) {
        // fp16 rows through shared memory too, as whole 16-byte pieces (as kQ above): rows of 256 bytes, chunk c
        // of row r at c ^ 2 (r & 7), so a store's 8 rows x 2 chunks and a row's 8 chunks the copy reads spread
        // over the banks. The condition is the same for the whole CTA (the barriers).
        const bool to_y2 = !kGrouped && E == GemmEpi::store_f16 && p.y2 && blockIdx.x * BN >= p.nsplit;
        if (p.stage16 && !to_y2 && (p.ldy & 7) == 0 && (reinterpret_cast<uintptr_t>(p.y) & 15) == 0) {
            __syncthreads();   // every warp is done with the stages
            uint8_t* const stg = smem;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int nl = 16 * wn + 8 * (t >> 1) + 4 * h + 2 * (t & 1);   // the output in the CTA's 128
                const int col = ((((nl >> 3) ^ (2 * g))) << 4) + (nl & 7) * 2;   // rows ra and ra + 8: ra & 7 == g
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int ra = mt * 16 + g;
                    float v[4] = {acc[mt][h][0] * sc, acc[mt][h][1] * sc, acc[mt][h][2] * sc, acc[mt][h][3] * sc};
                    if constexpr (E == GemmEpi::relu2_f16) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float r = fmaxf(v[e], 0.0f);
                            v[e] = fminf(r * r, 65504.0f);
                        }
                    }
                    *reinterpret_cast<__half2*>(stg + ra * (2 * BN) + col) = __floats2half2_rn(v[0], v[1]);
                    *reinterpret_cast<__half2*>(stg + (ra + 8) * (2 * BN) + col) = __floats2half2_rn(v[2], v[3]);
                }
            }
            __syncthreads();
            __half* const y = static_cast<__half*>(p.y) + static_cast<size_t>(blockIdx.x) * BN;
            const int nb = p.n - blockIdx.x * BN;   // this CTA's outputs (n is a multiple of 8)
#pragma unroll
            for (int i = 0; i < BM * (BN / 8) / kThreads; ++i) {
                const int idx = tid + i * kThreads, row = idx >> 4, c = idx & 15;
                if (row < cnt && c * 8 < nb)
                    *reinterpret_cast<uint4*>(y + static_cast<size_t>(r0 + row) * p.ldy + c * 8) =
                        *reinterpret_cast<const uint4*>(stg + row * (2 * BN) + ((c ^ (2 * (row & 7))) << 4));
            }
            return;
        }
    }
    if constexpr (E == GemmEpi::add_f32) {   // before the return below: the barriers need every thread
        if (p.stage32 && (p.ldy & 3) == 0 && (reinterpret_cast<uintptr_t>(p.y) & 15) == 0) {
            // The sums (unscaled) through shared memory, then each thread adds whole 16-byte pieces of rows: Y loaded
            // and stored as 16 bytes a lane, 512 bytes a row, instead of 8-byte pieces from the fragments. Rows of
            // 512 bytes, chunk c of row r at c ^ (r & 7). y + sum * sc rounded as the fragment form rounds it, the
            // product first (with an fma the logits moved: 43.5K forced KL 8.9e-3).
            __syncthreads();   // every warp is done with the stages
            float* const stg = reinterpret_cast<float*>(smem);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int nl = 16 * wn + 8 * (t >> 1) + 4 * h + 2 * (t & 1);   // the output in the CTA's 128
                const int col = (((nl >> 2) ^ g) << 2) + (nl & 3);              // rows ra and ra + 8: ra & 7 == g
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int ra = mt * 16 + g;
                    *reinterpret_cast<float2*>(stg + ra * BN + col) = make_float2(acc[mt][h][0], acc[mt][h][1]);
                    *reinterpret_cast<float2*>(stg + (ra + 8) * BN + col) = make_float2(acc[mt][h][2], acc[mt][h][3]);
                }
            }
            __syncthreads();
            float* const y = static_cast<float*>(p.y) + static_cast<size_t>(blockIdx.x) * BN;
            const int nb = p.n - blockIdx.x * BN;   // this CTA's outputs (n is a multiple of 4)
            constexpr int kPer = BM * (BN / 4) / kThreads, kBatch = 8;
#pragma unroll
            for (int i0 = 0; i0 < kPer; i0 += kBatch) {
                float4 o[kBatch];
#pragma unroll
                for (int i = 0; i < kBatch; ++i) {   // the loads of a batch first: they do not wait on each other
                    const int idx = tid + (i0 + i) * kThreads, row = idx >> 5, c = idx & 31;
                    o[i] = row < cnt && c * 4 < nb
                               ? *reinterpret_cast<const float4*>(y + static_cast<size_t>(r0 + row) * p.ldy + c * 4)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
#pragma unroll
                for (int i = 0; i < kBatch; ++i) {
                    const int idx = tid + (i0 + i) * kThreads, row = idx >> 5, c = idx & 31;
                    if (row < cnt && c * 4 < nb) {
                        const float4 a = *reinterpret_cast<const float4*>(stg + row * BN + ((c ^ (row & 7)) << 2));
                        *reinterpret_cast<float4*>(y + static_cast<size_t>(r0 + row) * p.ldy + c * 4) =
                            make_float4(o[i].x + __fmul_rn(a.x, sc), o[i].y + __fmul_rn(a.y, sc),
                                        o[i].z + __fmul_rn(a.z, sc), o[i].w + __fmul_rn(a.w, sc));
                    }
                }
            }
            return;
        }
    }
    if (grp >= NG) return;
    if constexpr (E == GemmEpi::store_f16 && !kGrouped) {
        if (p.y2 && blockIdx.x * BN >= p.nsplit) {   // the CTA's outputs are all past the split
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int n = 8 * grp + 4 * h + 2 * (t & 1) - p.nsplit;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int ra = mt * 16 + g;
                    if (ra < cnt)
                        store2<GemmEpi::store_f32>(p.y2, static_cast<size_t>(r0 + ra) * p.ldy2 + n, acc[mt][h][0] * sc,
                                                   acc[mt][h][1] * sc);
                    if (ra + 8 < cnt)
                        store2<GemmEpi::store_f32>(p.y2, static_cast<size_t>(r0 + ra + 8) * p.ldy2 + n,
                                                   acc[mt][h][2] * sc, acc[mt][h][3] * sc);
                }
            }
            return;
        }
    }
    if constexpr (E == GemmEpi::add_f32) {
        // All of a half's old values first, then the sums: through store2 each load waited for the store before it
        // (y may alias), 32 memory round trips in a row per thread with one CTA per SM (2688x4096 at 16K rows: 71.6
        // TFLOPS against 83.6 for store_f32).
        float* const y = static_cast<float*>(p.y);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = 8 * grp + 4 * h + 2 * (t & 1);
            float2 o[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int ra = mt * 16 + g;
                o[mt][0] = ra < cnt ? *reinterpret_cast<const float2*>(y + static_cast<size_t>(r0 + ra) * p.ldy + n)
                                    : make_float2(0.0f, 0.0f);
                o[mt][1] = ra + 8 < cnt
                               ? *reinterpret_cast<const float2*>(y + static_cast<size_t>(r0 + ra + 8) * p.ldy + n)
                               : make_float2(0.0f, 0.0f);
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int ra = mt * 16 + g;
                if (ra < cnt)
                    *reinterpret_cast<float2*>(y + static_cast<size_t>(r0 + ra) * p.ldy + n) =
                        make_float2(o[mt][0].x + acc[mt][h][0] * sc, o[mt][0].y + acc[mt][h][1] * sc);
                if (ra + 8 < cnt)
                    *reinterpret_cast<float2*>(y + static_cast<size_t>(r0 + ra + 8) * p.ldy + n) =
                        make_float2(o[mt][1].x + acc[mt][h][2] * sc, o[mt][1].y + acc[mt][h][3] * sc);
            }
        }
        return;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = 8 * grp + 4 * h + 2 * (t & 1);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int ra = mt * 16 + g;
            if (ra < cnt)
                store2<E>(p.y, static_cast<size_t>(r0 + ra) * p.ldy + n, acc[mt][h][0] * sc, acc[mt][h][1] * sc);
            if (ra + 8 < cnt)
                store2<E>(p.y, static_cast<size_t>(r0 + ra + 8) * p.ldy + n, acc[mt][h][2] * sc, acc[mt][h][3] * sc);
        }
    }
}

template <GemmEpi E, bool kGrouped, bool kQ = false>
void launch_f8_epi(const P8& p, dim3 grid, cudaStream_t s) {
    static const bool once = [] {
        cudaFuncSetAttribute(gemm_f8_kernel<E, kGrouped, kQ>, cudaFuncAttributeMaxDynamicSharedMemorySize, f8::kSmem);
        return true;
    }();
    (void)once;
    static const bool stage16 = std::getenv("NIBBLER_NO_STAGE16") == nullptr;
    static const bool stage32 = std::getenv("NIBBLER_NO_STAGE32") == nullptr;
    P8 q = p;
    q.stage16 = stage16;
    q.stage32 = stage32;
    gemm_f8_kernel<E, kGrouped, kQ><<<grid, f8::kThreads, f8::kSmem, s>>>(q);
}

template <bool kGrouped>
void launch_f8(const P8& p, dim3 grid, GemmEpi epi, cudaStream_t s) {
    switch (epi) {
    case GemmEpi::store_f32: launch_f8_epi<GemmEpi::store_f32, kGrouped>(p, grid, s); break;
    case GemmEpi::store_f16: launch_f8_epi<GemmEpi::store_f16, kGrouped>(p, grid, s); break;
    case GemmEpi::add_f32: launch_f8_epi<GemmEpi::add_f32, kGrouped>(p, grid, s); break;
    case GemmEpi::relu2_f16: launch_f8_epi<GemmEpi::relu2_f16, kGrouped>(p, grid, s); break;
    }
}

}  // namespace

void gemm_r8(const R8& w, const __half* x, int ldx, int rows, void* y, int ldy, GemmEpi epi, cudaStream_t s,
             GemmAcc acc) {
    if (rows <= 0) return;
    Params p{};
    p.nib = w.nib;
    p.scl = w.scl;
    p.gscale = w.gscale;
    p.x = x;
    p.y = y;
    p.ldx = ldx;
    p.ldy = ldy;
    p.n = w.n;
    p.k = w.k;
    p.rows = rows;
    const int ntile = (w.n + DenseCfg::bn - 1) / DenseCfg::bn;
    // the f16 dense form runs 128-input stages: k = 64 mod 128 takes the 64-input tiles (lab_f8gemm found the dense
    // f16 form wrong at k = 1856, 2026-12-22; the engine's dense matrices all have k % 128 == 0)
    if (acc == GemmAcc::f16 && w.k % HCfg<DenseCfg>::T::bk != 0)
        launch<SmallCfg, false>(p, dim3(ntile, (rows + SmallCfg::bm - 1) / SmallCfg::bm), epi, acc, s);
    else if (ntile * ((rows + DenseCfg::bm - 1) / DenseCfg::bm) >= 2 * kSlots)
        launch<DenseCfg, false>(p, dim3(ntile, (rows + DenseCfg::bm - 1) / DenseCfg::bm), epi, acc, s);
    else
        launch<SmallCfg, false>(p, dim3(ntile, (rows + SmallCfg::bm - 1) / SmallCfg::bm), epi, acc, s);
}

void gemm_r8_grouped(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const __half* x,
                     int ldx, const int* gather_dev, void* y, int ldy, GemmEpi epi, cudaStream_t s, GemmAcc acc) {
    if (ntiles <= 0) return;
    Params p{};
    p.groups = groups_dev;
    p.tiles = tiles_dev;
    p.gather = gather_dev;
    p.x = x;
    p.y = y;
    p.ldx = ldx;
    p.ldy = ldy;
    p.n = n;
    p.k = k;
    launch<GroupCfg, true>(p, dim3((n + GroupCfg::bn - 1) / GroupCfg::bn, ntiles), epi, acc, s);
}

int gemm_grouped_tiles(const GemmGroup* groups_host, int ngroups, std::vector<int>& tiles_host, int tile_rows) {
    tiles_host.clear();
    for (int gi = 0; gi < ngroups; ++gi)
        for (int r = 0; r < groups_host[gi].rows; r += tile_rows) {
            tiles_host.push_back(gi);
            tiles_host.push_back(groups_host[gi].row0 + r);
            tiles_host.push_back(std::min(tile_rows, groups_host[gi].rows - r));
        }
    return static_cast<int>(tiles_host.size() / 3);
}

void gemm_quant_x8(const __half* x, int ldx, int rows, int k, uint8_t* q, float* sx, cudaStream_t s) {
    if (rows <= 0) return;
    const int warps = rows * ((k + f8::FL - 1) / f8::FL);
    quant_x8_kernel<<<(warps + 7) / 8, 256, 0, s>>>(x, ldx, rows, k, q, sx);
}

void gemm_r8_f8(const R8& w, const uint8_t* q, const float* sx, int rows, void* y, int ldy, GemmEpi epi,
                cudaStream_t s) {
    if (rows <= 0) return;
    P8 p{};
    p.nib = w.nib;
    p.scl = w.scl;
    p.gscale = w.gscale;
    p.q = q;
    p.sx = sx;
    p.y = y;
    p.ldy = ldy;
    p.n = w.n;
    p.k = w.k;
    p.rows = rows;
    launch_f8<false>(p, dim3((w.n + f8::BN - 1) / f8::BN, (rows + f8::BM - 1) / f8::BM), epi, s);
}

void gemm_r8_f8_q(const R8& w, const uint8_t* q, const float* sx, int rows, uint8_t* q_out, float* sx_out,
                  cudaStream_t s) {
    if (rows <= 0) return;
    P8 p{};
    p.nib = w.nib;
    p.scl = w.scl;
    p.gscale = w.gscale;
    p.q = q;
    p.sx = sx;
    p.y = q_out;
    p.sy = sx_out;
    p.ldy = w.n;
    p.n = w.n;
    p.k = w.k;
    p.rows = rows;
    launch_f8_epi<GemmEpi::relu2_f16, false, true>(p, dim3((w.n + f8::BN - 1) / f8::BN, (rows + f8::BM - 1) / f8::BM), s);
}

void gemm_r8_f8_split(const R8& w, const uint8_t* q, const float* sx, int rows, __half* y, int ldy, int nsplit,
                      float* y2, int ldy2, cudaStream_t s) {
    if (rows <= 0) return;
    P8 p{};
    p.nib = w.nib;
    p.scl = w.scl;
    p.gscale = w.gscale;
    p.q = q;
    p.sx = sx;
    p.y = y;
    p.ldy = ldy;
    p.y2 = y2;
    p.ldy2 = ldy2;
    p.nsplit = nsplit;
    p.n = w.n;
    p.k = w.k;
    p.rows = rows;
    launch_f8<false>(p, dim3((w.n + f8::BN - 1) / f8::BN, (rows + f8::BM - 1) / f8::BM), GemmEpi::store_f16, s);
}

void gemm_r8_grouped_f8(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const uint8_t* q,
                        const float* sx, const int* gather_dev, void* y, int ldy, GemmEpi epi, cudaStream_t s) {
    if (ntiles <= 0) return;
    P8 p{};
    p.groups = groups_dev;
    p.tiles = tiles_dev;
    p.gather = gather_dev;
    p.q = q;
    p.sx = sx;
    p.y = y;
    p.ldy = ldy;
    p.n = n;
    p.k = k;
    launch_f8<true>(p, dim3((n + f8::BN - 1) / f8::BN, ntiles), epi, s);
}

void gemm_r8_grouped_f8_q(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles,
                          const uint8_t* q, const float* sx, const int* gather_dev, uint8_t* q_out, float* sx_out,
                          cudaStream_t s) {
    if (ntiles <= 0) return;
    P8 p{};
    p.groups = groups_dev;
    p.tiles = tiles_dev;
    p.gather = gather_dev;
    p.q = q;
    p.sx = sx;
    p.y = q_out;
    p.sy = sx_out;
    p.ldy = n;
    p.n = n;
    p.k = k;
    launch_f8_epi<GemmEpi::relu2_f16, true, true>(p, dim3((n + f8::BN - 1) / f8::BN, ntiles), s);
}

}  // namespace fp4::nh
