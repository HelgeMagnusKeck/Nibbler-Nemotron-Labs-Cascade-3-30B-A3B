// fattn_bench - speed of src/nh/fattn: attn_prefill (FP32 sums) and attn_prefill_pv16 (FP16 sums of P V), A B B A per
// case, for chunks of 512 / 2048 / 8192 rows at p0 = 0, 8192, 32768 and 131072 - n (ms, and TFLOPS of the causal work:
// 4 * 128 * 32 per row and key it sees); kv_append_rows; and for scale the GPU's FP16 mma.sync peak with FP32 sums and
// with FP16 sums at the start and the end (the laptop's clock moves by 10-20 % between runs). `fattn_bench k8`:
// attn_prefill_pv16 against attn_prefill_k8 (K as kv8 codes, Q K in int32) instead. A second and a third argument:
// only that n and that p0. (On the N1X attn_prefill is a kernel of its own, fattn.cu.)
#include "src/nh/fattn/fattn.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::printf("%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));                 \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

namespace {

constexpr int kLdq = 4608, kLdo = 4096, kKV = 256;
constexpr int kMaxCtx = 131072, kMaxN = 8192;

// kv8 codes 1..255 (c = -127..127) and scales 2^-6 for the k8 form
__global__ void fill8_kernel(uint8_t* p, size_t n, uint16_t* sc, size_t ns) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t x = static_cast<uint32_t>(i) * 2654435761u;
        x ^= x >> 15;
        x *= 2246822519u;
        p[i] = static_cast<uint8_t>(1 + (x >> 8) % 255);
        if (i < ns) sc[i] = 0x2400;
    }
}

__global__ void fill_kernel(__half* p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t x = static_cast<uint32_t>(i) * 2654435761u ^ seed;
        x ^= x >> 15;
        x *= 2246822519u;
        x ^= x >> 13;
        p[i] = __float2half_rn((static_cast<float>(x & 0xFFFF) / 65536.0f - 0.5f) * 3.4641f);   // variance 1
    }
}

// FP16 mma.sync m16n8k16 back to back, 8 independent accumulators per warp: the tensor pipe's ceiling.
template <bool kF16Acc>
__global__ void __launch_bounds__(256) peak_kernel(int iters, float* sink) {
    uint32_t a[4], b0 = threadIdx.x * 0x00010001u, b1 = b0 ^ 0x3c003c00u;
    for (int i = 0; i < 4; ++i) a[i] = 0x3c003c00u ^ (threadIdx.x << i);
    float c[8][4] = {};
    uint32_t h[8][2] = {};
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if constexpr (kF16Acc) {
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                             : "+r"(h[j][0]), "+r"(h[j][1])
                             : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
            } else {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                    "{%0,%1,%2,%3};"
                    : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
            }
        }
    }
    float s = 0;
    for (int j = 0; j < 8; ++j) s += c[j][0] + c[j][1] + c[j][2] + c[j][3] + static_cast<float>(h[j][0] ^ h[j][1]);
    if (s == 1.2345f) *sink = s;
}

struct Timer {
    cudaEvent_t a, b;
    Timer() {
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
    }
    template <class F>
    float ms(F f) {
        CK(cudaEventRecord(a));
        f();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float t;
        CK(cudaEventElapsedTime(&t, a, b));
        return t;
    }
};

template <bool kF16Acc>
double peak_tflops(Timer& tm, float* sink) {
    const int blocks = 36 * 4, iters = 4096;
    peak_kernel<kF16Acc><<<blocks, 256>>>(64, sink);
    CK(cudaDeviceSynchronize());
    float best = 1e30f;
    for (int r = 0; r < 5; ++r) best = std::min(best, tm.ms([&] { peak_kernel<kF16Acc><<<blocks, 256>>>(iters, sink); }));
    const double flop = static_cast<double>(blocks) * 8 * iters * 8 * (16.0 * 8 * 16 * 2);
    return flop / (best * 1e-3) / 1e12;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // every line out at once, also when gpu.ps1 stops the run
    const bool e4 = argc > 1 && std::string_view(argv[1]) == "e4";   // the N1X's cheaper form against pv16
    const bool k8 = e4 || (argc > 1 && std::string_view(argv[1]) == "k8");
    const int only_n = argc > 2 ? std::atoi(argv[2]) : 0, only_p0 = argc > 3 ? std::atoi(argv[3]) : -1;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("fattn_bench: %s, %d SMs\n", prop.name, prop.multiProcessorCount);
    __half *qkv, *kc, *vc, *out;
    float* sink;
    void* scratch = nullptr;
    const size_t scratch_bytes = fp4::nh::attn_prefill_scratch(kMaxN, kMaxCtx);
    CK(cudaMalloc(&qkv, static_cast<size_t>(kMaxN) * kLdq * 2));
    CK(cudaMalloc(&kc, static_cast<size_t>(kMaxCtx) * kKV * 2));
    CK(cudaMalloc(&vc, static_cast<size_t>(kMaxCtx) * kKV * 2));
    CK(cudaMalloc(&out, static_cast<size_t>(kMaxN) * kLdo * 2));
    CK(cudaMalloc(&sink, 4));
    uint8_t* k8c;
    uint16_t* k8s;
    CK(cudaMalloc(&k8c, static_cast<size_t>(kMaxCtx) * kKV));
    CK(cudaMalloc(&k8s, static_cast<size_t>(kMaxCtx) * 8));
    fill8_kernel<<<1024, 256>>>(k8c, static_cast<size_t>(kMaxCtx) * kKV, k8s, static_cast<size_t>(kMaxCtx) * 4);
#ifdef NIBBLER_N1X
    uint8_t* v4;
    float* v4s;
    CK(cudaMalloc(&v4, fp4::nh::v4_bytes(kMaxCtx)));
    CK(cudaMalloc(&v4s, fp4::nh::v4_scales(kMaxCtx) * 4));
    fp4::nh::v4_decode_rows(k8c, k8s, 0, kMaxCtx, v4, v4s, nullptr);
#endif
    if (scratch_bytes) CK(cudaMalloc(&scratch, scratch_bytes));
    fill_kernel<<<1024, 256>>>(qkv, static_cast<size_t>(kMaxN) * kLdq, 1);
    fill_kernel<<<1024, 256>>>(kc, static_cast<size_t>(kMaxCtx) * kKV, 2);
    fill_kernel<<<1024, 256>>>(vc, static_cast<size_t>(kMaxCtx) * kKV, 3);
    CK(cudaDeviceSynchronize());
    std::printf("scratch for n <= %d, context <= %d: %.2f MB\n", kMaxN, kMaxCtx, scratch_bytes / 1e6);

    Timer tm;
    std::printf("mma.sync m16n8k16 FP16 peak at the start: f32 sums %.1f TFLOPS, f16 sums %.1f TFLOPS\n",
                peak_tflops<false>(tm, sink), peak_tflops<true>(tm, sink));

    for (int n : {512, 2048, 8192}) {
        std::vector<float> t;   // 50 launches per sample: the gaps between launches stay out of the time
        for (int r = 0; r < 9; ++r)
            t.push_back(tm.ms([&] {
                for (int k = 0; k < 50; ++k) fp4::nh::kv_append_rows(qkv, kLdq, n, kMaxCtx - n, kc, vc, nullptr);
            }) / 50);
        std::sort(t.begin(), t.end());
        std::printf("kv_append_rows n %5d: %.4f ms (%.1f GB/s read + written)\n", n, t[t.size() / 2],
                    2.0 * n * 2 * kKV * 2 / (t[t.size() / 2] * 1e-3) / 1e9);
    }

    if (k8)
        std::printf("%6s %7s %12s %8s %12s %8s %9s\n", "n", "p0", "pv16 ms", "TFLOPS", e4 ? "e4 ms" : "k8 ms", "TFLOPS",
                    e4 ? "e4/pv16" : "k8/pv16");
    else
        std::printf("%6s %7s %12s %8s %12s %8s %9s\n", "n", "p0", "f32 ms", "TFLOPS", "pv16 ms", "TFLOPS", "pv16/f32");
    for (int n : {512, 2048, 8192}) {
        if (only_n > 0 && n != only_n) continue;
        for (int p0 : {0, 8192, 32768, kMaxCtx - n}) {
            if (only_p0 >= 0 && p0 != only_p0) continue;
            const double flop = 4.0 * 128 * 32 * (static_cast<double>(n) * p0 + 0.5 * n * (n + 1.0));
            auto run = [&](bool pv16) {   // with k8: false = pv16, true = k8
#ifdef NIBBLER_N1X
                if (e4 && pv16)
                    return fp4::nh::attn_prefill_e4(qkv, kLdq, k8c, k8s, v4, v4s, p0, n, out, kLdo, scratch, nullptr);
#endif
                if (k8 && pv16)
                    fp4::nh::attn_prefill_k8(qkv, kLdq, k8c, k8s, vc, p0, n, out, kLdo, scratch, nullptr);
                else if (pv16 || k8)
                    fp4::nh::attn_prefill_pv16(qkv, kLdq, kc, vc, p0, n, out, kLdo, scratch, nullptr);
                else
                    fp4::nh::attn_prefill(qkv, kLdq, kc, vc, p0, n, out, kLdo, scratch, nullptr);
            };
            run(true);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            // short cases: several launches per sample, so that a busy host's launch gaps stay out of the time
            const float once = tm.ms([&] { run(false); });
            const int inner = std::clamp(static_cast<int>(3.0f / once), 1, 50);
            std::vector<float> t[2];
            for (bool pv16 : {false, true, true, false}) {   // A B B A
                float total = 0;
                for (int r = 0; r < 3 || (r < 8 && total < 150.0f); ++r) {
                    t[pv16].push_back(tm.ms([&] {
                        for (int k = 0; k < inner; ++k) run(pv16);
                    }) / inner);
                    total += t[pv16].back() * inner;
                }
            }
            float med[2];
            for (int v = 0; v < 2; ++v) {
                std::sort(t[v].begin(), t[v].end());
                med[v] = t[v][t[v].size() / 2];
            }
            std::printf("%6d %7d %12.3f %8.2f %12.3f %8.2f %9.3f\n", n, p0, med[0], flop / (med[0] * 1e-3) / 1e12, med[1],
                        flop / (med[1] * 1e-3) / 1e12, med[0] / med[1]);
        }
    }
    std::printf("mma.sync m16n8k16 FP16 peak at the end: f32 sums %.1f TFLOPS, f16 sums %.1f TFLOPS\n",
                peak_tflops<false>(tm, sink), peak_tflops<true>(tm, sink));
    CK(cudaGetLastError());
    CK(cudaFree(qkv));
    CK(cudaFree(kc));
    CK(cudaFree(vc));
    CK(cudaFree(out));
    CK(cudaFree(sink));
    CK(cudaFree(k8c));
    CK(cudaFree(k8s));
    if (scratch) CK(cudaFree(scratch));
    return 0;
}
