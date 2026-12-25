// mma_peak.cu - the ceiling of the tensor-core instructions the prompt-path product can use on this GPU (RTX 4070
// Laptop, sm_89): mma.sync m16n8k16 f16 with f32 and with f16 accumulators, s8 m16n8k16 / m16n8k32 with s32, e4m3
// m16n8k32 with f32 and f16 accumulators, and what an s32 -> f32 conversion costs next to them (the int8 path rescales
// every 16 inputs). Registers only, no memory.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));        \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

namespace {

constexpr int kChains = 8;   // independent accumulators per warp: enough to cover the mma latency

// Operands are zero (from a runtime value) so the accumulators stay finite and exact; the hardware does not skip
// zero work for mma.sync.
__global__ void __launch_bounds__(256) mma_f16f32(int iters, uint32_t z, float* out) {
    float acc[kChains][4] = {};
    const uint32_t a0 = z * threadIdx.x, a1 = a0 + z, a2 = a1 + z, a3 = a2 + z, b0 = a0 ^ z, b1 = a1 ^ z;
    for (int i = 0; i < iters; ++i)
#pragma unroll
        for (int c = 0; c < kChains; ++c)
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                "{%0,%1,%2,%3};\n"
                : "+f"(acc[c][0]), "+f"(acc[c][1]), "+f"(acc[c][2]), "+f"(acc[c][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    float s = 0;
#pragma unroll
    for (int c = 0; c < kChains; ++c) s += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
    if (s != 0.0f) out[threadIdx.x] = s;
}

__global__ void __launch_bounds__(256) mma_f16f16(int iters, uint32_t z, float* out) {
    uint32_t acc[kChains][2] = {};
    const uint32_t a0 = z * threadIdx.x, a1 = a0 + z, a2 = a1 + z, a3 = a2 + z, b0 = a0 ^ z, b1 = a1 ^ z;
    for (int i = 0; i < iters; ++i)
#pragma unroll
        for (int c = 0; c < kChains; ++c)
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                : "+r"(acc[c][0]), "+r"(acc[c][1])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    uint32_t s = 0;
#pragma unroll
    for (int c = 0; c < kChains; ++c) s |= acc[c][0] | acc[c][1];
    if (s != 0) out[threadIdx.x] = static_cast<float>(s);
}

template <bool F16>
__global__ void __launch_bounds__(256) mma_e4m3(int iters, uint32_t z, float* out) {
    uint32_t acc[kChains][4] = {};
    const uint32_t a0 = z * threadIdx.x, a1 = a0 + z, a2 = a1 + z, a3 = a2 + z, b0 = a0 ^ z, b1 = a1 ^ z;
    for (int i = 0; i < iters; ++i)
#pragma unroll
        for (int c = 0; c < kChains; ++c)
            if constexpr (F16)
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                    : "+r"(acc[c][0]), "+r"(acc[c][1])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            else
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                    "{%0,%1,%2,%3};\n"
                    : "+r"(acc[c][0]), "+r"(acc[c][1]), "+r"(acc[c][2]), "+r"(acc[c][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    uint32_t s = 0;
#pragma unroll
    for (int c = 0; c < kChains; ++c) s |= acc[c][0] | acc[c][1] | acc[c][2] | acc[c][3];
    if (s != 0) out[threadIdx.x] = static_cast<float>(s);
}

__global__ void __launch_bounds__(256) mma_s8k32(int iters, uint32_t z, float* out) {
    int acc[kChains][4] = {};
    const uint32_t a0 = z * threadIdx.x, a1 = a0 + z, a2 = a1 + z, a3 = a2 + z, b0 = a0 ^ z, b1 = a1 ^ z;
    for (int i = 0; i < iters; ++i)
#pragma unroll
        for (int c = 0; c < kChains; ++c)
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                "{%0,%1,%2,%3};\n"
                : "+r"(acc[c][0]), "+r"(acc[c][1]), "+r"(acc[c][2]), "+r"(acc[c][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    int s = 0;
#pragma unroll
    for (int c = 0; c < kChains; ++c) s |= acc[c][0] | acc[c][1] | acc[c][2] | acc[c][3];
    if (s != 0) out[threadIdx.x] = static_cast<float>(s);
}

__global__ void __launch_bounds__(256) mma_s8k16(int iters, uint32_t z, float* out) {
    int acc[kChains][4] = {};
    const uint32_t a0 = z * threadIdx.x, a1 = a0 + z, b0 = a0 ^ z;
    for (int i = 0; i < iters; ++i)
#pragma unroll
        for (int c = 0; c < kChains; ++c)
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                : "+r"(acc[c][0]), "+r"(acc[c][1]), "+r"(acc[c][2]), "+r"(acc[c][3])
                : "r"(a0), "r"(a1), "r"(b0));
    int s = 0;
#pragma unroll
    for (int c = 0; c < kChains; ++c) s |= acc[c][0] | acc[c][1] | acc[c][2] | acc[c][3];
    if (s != 0) out[threadIdx.x] = static_cast<float>(s);
}

// The int8 path's per-16 rescale: s8 m16n8k16 into a fresh s32 accumulator, then acc_f += float(s32) * scale for
// the 4 outputs. Two spellings of the conversion: cvt (I2F) and the add-a-magic-number trick (IADD + FADD).
template <bool kMagic>
__global__ void __launch_bounds__(256) mma_s8k16_rescale(int iters, uint32_t z, float* out) {
    float acc[kChains][4] = {};
    const uint32_t a0 = z * threadIdx.x, a1 = a0 + z, b0 = a0 ^ z;
    const float sc = __uint_as_float(0x3f800000u + z);
    for (int i = 0; i < iters; ++i)
#pragma unroll
        for (int c = 0; c < kChains; ++c) {
            int d[4];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                : "r"(a0), "r"(a1), "r"(b0), "r"(0));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float f;
                if (kMagic) f = __int_as_float(d[j] + 0x4B400000) - 12582912.0f;
                else f = static_cast<float>(d[j]);
                acc[c][j] = __fmaf_rn(f, sc, acc[c][j]);
            }
        }
    float s = 0;
#pragma unroll
    for (int c = 0; c < kChains; ++c) s += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
    if (s != 0.0f) out[threadIdx.x] = s;
}

// The int8 path as it would run: the per-16 scale is a product of the activation's and the weight's scale (one FMUL
// per output, the operands differ per row and column), then I2F and FFMA.
__global__ void __launch_bounds__(256) mma_s8k16_rescale2(int iters, uint32_t z, float* out) {
    float acc[kChains][4] = {};
    const uint32_t a0 = z * threadIdx.x, a1 = a0 + z, b0 = a0 ^ z;
    const float sa = __uint_as_float(0x3f800000u + z), sb = __uint_as_float(0x3f800000u + 2 * z);
    for (int i = 0; i < iters; ++i) {
        const float sai = sa + static_cast<float>(i), sbi = sb * static_cast<float>(i);
#pragma unroll
        for (int c = 0; c < kChains; ++c) {
            int d[4];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                : "r"(a0), "r"(a1), "r"(b0), "r"(0));
            const float s0 = __fmul_rn(sai, sbi), s1 = __fmul_rn(sai + 1.0f, sbi), s2 = __fmul_rn(sai, sbi + 1.0f),
                        s3 = __fmul_rn(sai + 1.0f, sbi + 1.0f);
            acc[c][0] = __fmaf_rn(static_cast<float>(d[0]), s0, acc[c][0]);
            acc[c][1] = __fmaf_rn(static_cast<float>(d[1]), s1, acc[c][1]);
            acc[c][2] = __fmaf_rn(static_cast<float>(d[2]), s2, acc[c][2]);
            acc[c][3] = __fmaf_rn(static_cast<float>(d[3]), s3, acc[c][3]);
        }
    }
    float s = 0;
#pragma unroll
    for (int c = 0; c < kChains; ++c) s += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
    if (s != 0.0f) out[threadIdx.x] = s;
}

// The f16-accumulate alternative: one k16 block into a fresh f16 accumulator, then to f32 with the weight's block
// scale per column (2 conversions per half2, one FFMA per output).
__global__ void __launch_bounds__(256) mma_f16_flush(int iters, uint32_t z, float* out) {
    float acc[kChains][4] = {};
    const uint32_t a0 = z * threadIdx.x, a1 = a0 + z, a2 = a1 + z, a3 = a2 + z, b0 = a0 ^ z, b1 = a1 ^ z;
    const float sb = __uint_as_float(0x3f800000u + 2 * z);
    for (int i = 0; i < iters; ++i) {
        const float s0 = sb * static_cast<float>(i), s1 = s0 + 1.0f;
#pragma unroll
        for (int c = 0; c < kChains; ++c) {
            uint32_t d[2];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};\n"
                : "=r"(d[0]), "=r"(d[1])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d[0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d[1]));
            acc[c][0] = __fmaf_rn(f0.x, s0, acc[c][0]);
            acc[c][1] = __fmaf_rn(f0.y, s1, acc[c][1]);
            acc[c][2] = __fmaf_rn(f1.x, s0, acc[c][2]);
            acc[c][3] = __fmaf_rn(f1.y, s1, acc[c][3]);
        }
    }
    float s = 0;
#pragma unroll
    for (int c = 0; c < kChains; ++c) s += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
    if (s != 0.0f) out[threadIdx.x] = s;
}

template <class K>
double run(K kernel, int blocks, int iters, double ops_per_mma, int mmas_per_iter_per_warp) {
    float* out;
    CK(cudaMalloc(&out, 256 * sizeof(float)));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    kernel<<<blocks, 256>>>(iters, 0u, out);   // warm up (the laptop GPU clocks up)
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> ms;
    for (int r = 0; r < 5; ++r) {
        CK(cudaEventRecord(a));
        kernel<<<blocks, 256>>>(iters, 0u, out);
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float t;
        CK(cudaEventElapsedTime(&t, a, b));
        ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    const double mmas = static_cast<double>(blocks) * 8 * iters * mmas_per_iter_per_warp;
    CK(cudaFree(out));
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return mmas * ops_per_mma / (ms[0] * 1e-3) / 1e12;
}

}  // namespace

int main() {
    int sms = 0, clk = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CK(cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0));
    std::printf("GPU: %d SMs, max clock %.0f MHz\n", sms, clk / 1e3);
    const int blocks = sms * 8;
    const double k16 = 2.0 * 16 * 8 * 16, k32 = 2.0 * 16 * 8 * 32;
    const double f32 = run(mma_f16f32, blocks, 4000, k16, kChains);
    std::printf("RESULT mma m16n8k16 f16 -> f32 acc          %7.1f TFLOPS\n", f32);
    const double f16 = run(mma_f16f16, blocks, 4000, k16, kChains);
    std::printf("RESULT mma m16n8k16 f16 -> f16 acc          %7.1f TFLOPS\n", f16);
    const double s8a = run(mma_s8k32, blocks, 4000, k32, kChains);
    std::printf("RESULT mma m16n8k32 s8 -> s32               %7.1f TOPS\n", s8a);
    const double e4a = run(mma_e4m3<false>, blocks, 4000, k32, kChains);
    std::printf("RESULT mma m16n8k32 e4m3 -> f32 acc         %7.1f TFLOPS\n", e4a);
    const double e4b = run(mma_e4m3<true>, blocks, 4000, k32, kChains);
    std::printf("RESULT mma m16n8k32 e4m3 -> f16 acc         %7.1f TFLOPS\n", e4b);
    const double s8b = run(mma_s8k16, blocks, 4000, k16, kChains);
    std::printf("RESULT mma m16n8k16 s8 -> s32               %7.1f TOPS\n", s8b);
    const double r1 = run(mma_s8k16_rescale<false>, blocks, 2000, k16, kChains);
    std::printf("RESULT s8 m16n8k16 + per-16 rescale (cvt)   %7.1f TOPS\n", r1);
    const double r2 = run(mma_s8k16_rescale<true>, blocks, 2000, k16, kChains);
    std::printf("RESULT s8 m16n8k16 + per-16 rescale (magic) %7.1f TOPS\n", r2);
    const double r3 = run(mma_s8k16_rescale2, blocks, 2000, k16, kChains);
    std::printf("RESULT s8 m16n8k16 + scale product + rescale %6.1f TOPS\n", r3);
    const double r4 = run(mma_f16_flush, blocks, 2000, k16, kChains);
    std::printf("RESULT f16 acc m16n8k16 + flush to f32       %6.1f TFLOPS\n", r4);
    return 0;
}
