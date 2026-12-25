// f8gemm.cu - lab: the prompt-path product with FP8 operands on the RTX 4070 Laptop GPU (sm_89): mma.sync m16n8k32
// e4m3 x e4m3 -> f16 sums, 143 TFLOPS peak against 71.5 for the f16 form src/nh/gemm uses (nh_mma_peak). X is
// quantized to e4m3 with a power-of-two scale per row and 128 inputs; a weight is e2m1 * its E4M3 block scale * 2^cw
// rounded to e4m3 (cw per matrix). Prints time and error against gemm_r8 with f32 sums, beside gemm_r8's f16 form, for
// the dense shapes of the prompt path. usage: lab_f8gemm [rows]
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

#include "src/nh/gemm/gemm.h"

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));        \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

using namespace fp4::nh;

namespace {

// Bounds that keep a 128-input f16 sum finite: |x^| <= 32 (x times 2^(5-E), |x| < 2^E in its group) and |w^| <= 15
// (cw below; 15 is an e4m3 value, so rounding stays at or under it): 128 * 32 * 15 = 61440 < 65504.
constexpr int FL = 128;          // inputs per f16 sum and per X scale
constexpr double kWMax = 15.0;

// ------------------------------------------------------------------------------------------------ X to e4m3
__device__ __forceinline__ uint16_t f8x2(float lo, float hi) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}

// A warp per (row, group of 128 inputs), 4 inputs a lane (the last group of a row may hold only 64). q: [rows][k]
// e4m3; sx: [rows][ceil(k/128)], 2^(E-5), what the group's f16 sum is multiplied by.
__global__ void quant_x_kernel(const __half* __restrict__ x, int ldx, int rows, int k, uint8_t* __restrict__ q,
                               float* __restrict__ sx) {
    const int ks = (k + FL - 1) / FL;
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= rows * ks) return;
    const int r = w / ks, gi = w % ks, c = gi * FL + 4 * lane;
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

// ------------------------------------------------------------------------------------------------ the product
__device__ __forceinline__ uint32_t smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, uint32_t bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src, uint32_t bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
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
// two f16 pairs -> 4 e4m3 bytes, a.lo a.hi b.lo b.hi from the low byte up
__device__ __forceinline__ uint32_t f8pack(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("{ .reg .b16 l, h;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 l, %1;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 h, %2;\n"
        "  mov.b32 %0, {l, h}; }\n"
        : "=r"(d) : "r"(a), "r"(b));
    return d;
}
__device__ __forceinline__ void ldsm4(uint32_t (&a)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
__device__ __forceinline__ void mma8(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// as gemm.cu's dequant: one R8 word -> f16 pairs value * 2^-14 * (the pair's scale), rows q (lo) and q+4 (hi)
__device__ __forceinline__ void dequant(uint32_t w, uint32_t slo, uint32_t shi, uint32_t (&lo)[2], uint32_t (&hi)[2]) {
    const uint32_t t0 = prmt(w, 0, 0x4140), t1 = prmt(w, 0, 0x4342);
    const uint32_t l0 = ((t0 << 12) & 0x80008000u) | ((t0 << 9) & 0x0E000E00u);
    const uint32_t l1 = ((t1 << 12) & 0x80008000u) | ((t1 << 9) & 0x0E000E00u);
    const uint32_t h0 = ((t0 << 8) & 0x80008000u) | ((t0 << 5) & 0x0E000E00u);
    const uint32_t h1 = ((t1 << 8) & 0x80008000u) | ((t1 << 5) & 0x0E000E00u);
    lo[0] = hmul2(l0, slo);
    lo[1] = hmul2(l1, slo);
    hi[0] = hmul2(h0, shi);
    hi[1] = hmul2(h1, shi);
}
// E4M3 byte of a scale word -> {s * 2^(cw+14), same} as f16; (byte << 7) is s * 2^-8. kOne: one multiply by
// m1 = 2^(cw+22) (cw <= -7, as for NVFP4's scales up to 448); else 2^15 and then m2 = 2^(cw+7).
template <bool kOne>
__device__ __forceinline__ uint32_t scale_pair(uint32_t word, uint32_t sel, uint32_t m1, uint32_t m2) {
    const uint32_t s = prmt(word, 0, sel) << 7;
    return kOne ? hmul2(s, m1) : hmul2(hmul2(s, 0x78007800u), m2);
}

// A block: 128 rows x 128 outputs, 8 warps of 128 rows x 16 outputs (one pair of R8 groups: each weight fragment
// built once serves 8 m16 tiles), 128-input stages x 3.
// F8_WM: rows per warp (128: 8 warps, each B fragment serves 8 m16 tiles; 64: 16 warps, 4 schedulers x 4 warps).
// 1024 rows, A B B A (2026-12-22): in_proj 79.9 / 79.8 TFLOPS with 128, 73.1 / 73.4 with 64, every shape slower.
// Probes with 128 (in_proj): no mma 115.7, no mma and no global loads ~139-147 equivalent, no conversion / flush /
// X loads each within 5 %: the work beside the mma costs as much as the mma, and no one part of it does.
#ifndef F8_WM
#define F8_WM 128
#endif
constexpr int BM = 128, BN = 128, WN = 16, WM = F8_WM, BK = 128, ST = 3;
constexpr int kThreads = (BN / WN) * (BM / WM) * 32, MT = WM / 16, BKB = BK / 16;
constexpr int kXB = BM * BK, kWB = (BN / 8) * BKB * 64, kSB = (BN / 8) * BKB * 8, kQB = BM * 4;
constexpr int kStage = kXB + kWB + kSB + kQB, kSmem = kStage * ST;
constexpr int kXC = BM * (BK / 16) / kThreads, kWC = (BN / 8) * BKB * 4 / kThreads, kSC = (BN / 8) * BKB / 2;
static_assert(kXC * kThreads == BM * (BK / 16) && kWC * kThreads == (BN / 8) * BKB * 4 && kSC <= kThreads);
static_assert(BM <= kThreads && BK == FL);

struct P8 {
    const uint8_t* nib;
    const uint8_t* scl;
    float oscale;        // gscale * 2^-cw
    uint32_t m1, m2;     // f16 pairs for scale_pair
    const uint8_t* q;    // X e4m3 [rows][k]
    const float* sx;     // [rows][ceil(k/128)]
    float* y;
    int ldy, n, k, rows;
};

// MODE (speed probes, wrong results): 0 the product; 2 no weight conversion (R8 words as B); 3 no f32 flush; 4 no X
// fragment loads (one ldmatrix per 32 inputs serves all 8 m16 tiles); 5 no mma (fragments XORed into the sums);
// 6 no global loads after the first stages (the stages are computed on as they are); 7 no output stores (the sums
// kept alive by a test that never holds); 8 = 5 + 6
template <int MODE, bool kOne>
__global__ void __launch_bounds__(kThreads, 1) f8_kernel(const P8 p) {
    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, lane = tid & 31, wn = (tid >> 5) % (BN / WN), g = lane >> 2, t = lane & 3;
    const int wr = ((tid >> 5) / (BN / WN)) * WM;   // the warp's first row in the tile
    const int r0 = blockIdx.y * BM, cnt = min(BM, p.rows - r0);
    const int KB = p.k / 16, KT = (p.k + BK - 1) / BK, NG = p.n / 8, KS = (p.k + FL - 1) / FL;
    const int gbase = blockIdx.x * (BN / 8);

    // load plan (the last stage of k = 64 mod 128 is half empty: zero bytes, zero products)
    const uint8_t* xsrc[kXC];
    uint32_t xdst[kXC];
    int xcol[kXC];
    bool xok[kXC];
#pragma unroll
    for (int i = 0; i < kXC; ++i) {
        const int idx = tid + i * kThreads, r = idx >> 3, c = idx & 7;
        xok[i] = r < cnt;
        xsrc[i] = p.q + static_cast<size_t>(r0 + (xok[i] ? r : 0)) * p.k + c * 16;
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
        wsrc[i] = p.nib + static_cast<size_t>(wok[i] ? gbase + gi : 0) * KB * kR8Block + rem * 16;
        wdst[i] = (((gi >> 1) * BKB + (rem >> 2)) * 2 + (gi & 1)) * 64 + (rem & 3) * 16;
        wblk[i] = rem >> 2;
    }
    const int sgi = tid / (BKB / 2), sh = tid % (BKB / 2);
    const bool sok = tid < kSC && gbase + sgi < NG;
    const uint8_t* ssrc = p.scl + static_cast<size_t>(sok ? gbase + sgi : 0) * KB * kR8Scales + sh * 16;
    const uint32_t sdst = sgi * BKB * 8 + sh * 16;
    const bool qok = tid < cnt;
    const float* qsrc = p.sx + static_cast<size_t>(r0 + (qok ? tid : 0)) * KS;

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
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int u = 0; u < 4; ++u) acc[i][h][u] = 0.0f;
    uint32_t hacc[MT][2][2];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) hacc[i][h][0] = hacc[i][h][1] = 0u;

    // per-lane parts of the shared-memory addresses: ldmatrix lane i gives the row (i & 7) + 8 * ((i >> 3) & 1) of
    // the m16 tile and the 16-byte chunk 2 kk + (i >> 4) (A words a0..a3 = rows g / g+8, inputs 4t.. / 16+4t..)
    uint32_t aoff[BK / 32];
#pragma unroll
    for (int kk = 0; kk < BK / 32; ++kk)
        aoff[kk] = ((lane & 7) + 8 * ((lane >> 3) & 1)) * BK + (((2 * kk + (lane >> 4)) ^ (lane & 7)) * 16);
    const uint32_t ssel = (g & 3) * 0x0101u + 0x4040u;
    const int woff = wn * BKB * 128 + (g >> 2) * 64 + 16 * t + 4 * (g & 3);
    const int soff = wn * 2 * BKB * 8 + (g >> 2) * BKB * 8;

#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < KT) load_stage(s, s);
        cp_commit();
    }
    for (int kt = 0; kt < KT; ++kt) {
        cp_wait<ST - 2>();
        __syncthreads();
        if (kt + ST - 1 < KT && MODE != 6 && MODE != 8) load_stage((kt + ST - 1) % ST, kt + ST - 1);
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
                if constexpr (MODE == 2) {
                    bl[b] = w;
                    bh[b] = w >> 4;
                } else {
                    const uint2 sw = *reinterpret_cast<const uint2*>(ss + soff + kb * 8);
                    uint32_t lo[2], hi[2];
                    dequant(w, scale_pair<kOne>(sw.x, ssel, p.m1, p.m2), scale_pair<kOne>(sw.y, ssel, p.m1, p.m2), lo, hi);
                    bl[b] = f8pack(lo[0], lo[1]);
                    bh[b] = f8pack(hi[0], hi[1]);
                }
            }
            uint32_t a0[4];
            if constexpr (MODE == 4) ldsm4(a0, xs + aoff[kk] + wr * BK);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                uint32_t a[4];
                if constexpr (MODE == 4) {
                    a[0] = a0[0], a[1] = a0[1], a[2] = a0[2], a[3] = a0[3];
                } else {
                    ldsm4(a, xs + aoff[kk] + (wr + mt * 16) * BK);
                }
                if constexpr (MODE == 5 || MODE == 8) {   // one op per m16 tile keeps the loads (ldmatrix is volatile)
                    hacc[mt][0][0] ^= a[0];
                    if (mt == 0) hacc[0][1][0] ^= bl[0] ^ bl[1] ^ bh[0] ^ bh[1];
                } else {
                    mma8(hacc[mt][0], a, bl[0], bl[1]);
                    mma8(hacc[mt][1], a, bh[0], bh[1]);
                }
            }
        }
        if (MODE != 3 || kt == KT - 1) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const float sa = qs[wr + mt * 16 + g], sb = qs[wr + mt * 16 + g + 8];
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
    }
    cp_wait<0>();
    // lane (g, t): per m16 tile rows g and g+8; half h: outputs n, n+1 of group 2 wn + t/2
    const int grp = gbase + 2 * wn + (t >> 1);
    if (grp >= NG) return;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = 8 * grp + 4 * h + 2 * (t & 1);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int ra = wr + mt * 16 + g;
            if (MODE == 7 && acc[mt][h][0] != 1234.5f) continue;
            if (ra < cnt)
                *reinterpret_cast<float2*>(p.y + static_cast<size_t>(r0 + ra) * p.ldy + n) =
                    make_float2(acc[mt][h][0] * p.oscale, acc[mt][h][1] * p.oscale);
            if (ra + 8 < cnt)
                *reinterpret_cast<float2*>(p.y + static_cast<size_t>(r0 + ra + 8) * p.ldy + n) =
                    make_float2(acc[mt][h][2] * p.oscale, acc[mt][h][3] * p.oscale);
        }
    }
}

// ------------------------------------------------------------------------------------------------ host
double e4m3_value(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const double v = e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6);
    return (b & 0x80) ? -v : v;
}

struct Rng {
    uint64_t s;
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    double uni() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    double gauss() {
        const double u1 = uni() + 1e-300, u2 = uni();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

double time_ms(const std::function<void()>& fn, int reps = 10) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    fn();
    fn();
    CK(cudaDeviceSynchronize());
    std::vector<float> ms;
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(a));
        fn();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float t;
        CK(cudaEventElapsedTime(&t, a, b));
        ms.push_back(t);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

struct Err {
    double rel_rms, rel_max;
};
Err compare(const std::vector<float>& y, const std::vector<float>& ref) {
    double se = 0, sr = 0, mx = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        const double d = static_cast<double>(y[i]) - ref[i];
        se += d * d;
        sr += static_cast<double>(ref[i]) * ref[i];
        mx = std::max(mx, std::fabs(d));
    }
    const double rms = std::sqrt(sr / y.size());
    return {std::sqrt(se / sr), mx / rms};
}

template <int MODE, bool kOne>
void launch(const P8& p, dim3 grid) {
    f8_kernel<MODE, kOne><<<grid, kThreads, kSmem>>>(p);
}

}  // namespace

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) : 1024;
    struct Shape {
        const char* what;
        int n, k;
    };
    const Shape shapes[] = {{"in_proj", 10304, 2688}, {"out_proj", 2688, 4096}, {"shared up", 3712, 2688},
                            {"shared down", 2688, 3712}, {"qkv", 4608, 2688}, {"o_proj", 2688, 4096},
                            {"expert up", 1856, 2688}, {"expert down", 2688, 1856}};
    CK(cudaFuncSetAttribute(f8_kernel<0, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    CK(cudaFuncSetAttribute(f8_kernel<0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    CK(cudaFuncSetAttribute(f8_kernel<2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    CK(cudaFuncSetAttribute(f8_kernel<3, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    CK(cudaFuncSetAttribute(f8_kernel<4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    CK(cudaFuncSetAttribute(f8_kernel<5, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    CK(cudaFuncSetAttribute(f8_kernel<6, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    CK(cudaFuncSetAttribute(f8_kernel<7, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    CK(cudaFuncSetAttribute(f8_kernel<8, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    Rng rng{0x9E3779B97F4A7C15ull};
    int fails = 0;
    std::printf("rows %d; FP8: %d x %d tiles, %d warps of %d x %d, %d-input stages x %d, f16 sums of %d, %d B shared\n",
                rows, BM, BN, kThreads / 32, WM, WN, BK, ST, FL, kSmem);
    const char* kScaleName[3] = {"narrow", "wide", "nvfp4"};
    for (int sc = 0; sc < 3; ++sc)
        for (const Shape& sh : shapes) {
            if (sc < 2 && (sh.n == 1856 || sh.k == 1856)) continue;
            const int n = sh.n, k = sh.k;
            // X ~ N(0,1) with every 61st channel 30x (outlier channels); weights random nibbles; block scales E4M3
            // 0x30..0x3f (one octave), 0x18..0x57 (eight), 0x28..0x7e (2^-2 .. 448, as ModelOpt's NVFP4)
            std::vector<__half> hx(static_cast<size_t>(rows) * k);
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < k; ++c)
                    hx[static_cast<size_t>(r) * k + c] = __float2half(static_cast<float>(rng.gauss() * (c % 61 == 0 ? 30.0 : 1.0)));
            std::vector<uint8_t> hn(r8_nib_bytes(n, k)), hs(r8_scl_bytes(n, k));
            for (auto& b : hn) b = static_cast<uint8_t>(rng.next());
            for (auto& b : hs)
                b = static_cast<uint8_t>(sc == 0 ? 0x30 + rng.next() % 16 : sc == 1 ? 0x18 + rng.next() % 64 : 0x28 + rng.next() % 87);
            double smax = 0;
            for (uint8_t b : hs) smax = std::max(smax, e4m3_value(b));
            const int cw = static_cast<int>(std::floor(std::log2(kWMax / (6.0 * smax))));
            const bool one = cw + 22 <= 15;
            const float gscale = 1e-3f;

            __half* dx;
            uint8_t *dn, *ds, *dq;
            float *dsx, *dy, *dref;
            const int ks = (k + FL - 1) / FL;
            CK(cudaMalloc(&dx, hx.size() * 2));
            CK(cudaMalloc(&dn, hn.size()));
            CK(cudaMalloc(&ds, hs.size()));
            CK(cudaMalloc(&dq, static_cast<size_t>(rows) * k));
            CK(cudaMalloc(&dsx, static_cast<size_t>(rows) * ks * 4));
            CK(cudaMalloc(&dy, static_cast<size_t>(rows) * n * 4));
            CK(cudaMalloc(&dref, static_cast<size_t>(rows) * n * 4));
            CK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dn, hn.data(), hn.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ds, hs.data(), hs.size(), cudaMemcpyHostToDevice));
            const R8 w{dn, ds, gscale, n, k};

            std::vector<float> ref(static_cast<size_t>(rows) * n), y(ref.size());
            gemm_r8(w, dx, k, rows, dref, n, GemmEpi::store_f32, nullptr, GemmAcc::f32);
            CK(cudaMemcpy(ref.data(), dref, ref.size() * 4, cudaMemcpyDeviceToHost));
            gemm_r8(w, dx, k, rows, dy, n, GemmEpi::store_f32, nullptr, GemmAcc::f16);
            CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
            const Err e16 = compare(y, ref);
            const double t16 = time_ms([&] { gemm_r8(w, dx, k, rows, dy, n, GemmEpi::store_f32, nullptr, GemmAcc::f16); });

            const int qthreads = rows * ks * 32;
            auto quant = [&] { quant_x_kernel<<<(qthreads + 255) / 256, 256>>>(dx, k, rows, k, dq, dsx); };
            auto f16pair = [](float v) {
                const __half h = __float2half(v);
                return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h)) * 0x10001u;
            };
            P8 p{dn, ds, gscale * std::ldexp(1.0f, -cw), one ? f16pair(std::ldexp(1.0f, cw + 22)) : 0u,
                 one ? 0u : f16pair(std::ldexp(1.0f, cw + 7)), dq, dsx, dy, n, n, k, rows};
            const dim3 grid((n / 8 + BN / 8 - 1) / (BN / 8), (rows + BM - 1) / BM);
            auto f8 = [&] { one ? launch<0, true>(p, grid) : launch<0, false>(p, grid); };
            CK(cudaMemset(dy, 0, y.size() * 4));
            quant();
            f8();
            CK(cudaGetLastError());
            CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
            const Err e8 = compare(y, ref);
            const double tq = time_ms(quant), t8 = time_ms(f8);
            const double fl = 2.0 * rows * n * k;
            std::printf("%-11s %-6s n %5d k %4d (cw %+d): f16 %6.3f ms %5.1f TFLOPS err %.2e/%.2e | f8 %6.3f ms %5.1f TFLOPS "
                        "(+quant %.3f ms) err %.2e/%.2e | x%.2f\n",
                        sh.what, kScaleName[sc], n, k, cw, t16, fl / t16 / 1e9, e16.rel_rms, e16.rel_max, t8,
                        fl / t8 / 1e9, tq, e8.rel_rms, e8.rel_max, t16 / (t8 + tq));
            if (!(e8.rel_rms < 0.05)) ++fails;
            if (sc == 2 && sh.n == 10304) {
                const double m2 = time_ms([&] { launch<2, true>(p, grid); });
                const double m3 = time_ms([&] { launch<3, true>(p, grid); });
                const double m4 = time_ms([&] { launch<4, true>(p, grid); });
                const double m5 = time_ms([&] { launch<5, true>(p, grid); });
                const double m6 = time_ms([&] { launch<6, true>(p, grid); });
                const double m7 = time_ms([&] { launch<7, true>(p, grid); });
                const double m8 = time_ms([&] { launch<8, true>(p, grid); });
                std::printf("  probes: no weight conversion %.3f ms (%.1f TFLOPS), no flush %.3f (%.1f), no X loads %.3f "
                            "(%.1f), no mma %.3f (%.1f), no global loads %.3f (%.1f)\n",
                            m2, fl / m2 / 1e9, m3, fl / m3 / 1e9, m4, fl / m4 / 1e9, m5, fl / m5 / 1e9, m6, fl / m6 / 1e9);
                std::printf("          no output stores %.3f (%.1f), no mma and no global loads %.3f (%.1f)\n", m7,
                            fl / m7 / 1e9, m8, fl / m8 / 1e9);
            }
            CK(cudaFree(dx));
            CK(cudaFree(dn));
            CK(cudaFree(ds));
            CK(cudaFree(dq));
            CK(cudaFree(dsx));
            CK(cudaFree(dy));
            CK(cudaFree(dref));
        }
    std::printf("%s\n", fails ? "FAIL: FP8 error above 5 %" : "done");
    return fails ? 1 : 0;
}
