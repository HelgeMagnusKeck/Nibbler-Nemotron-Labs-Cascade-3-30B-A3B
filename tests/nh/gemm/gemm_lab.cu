// gemm_lab.cu - nh_gemm_lab: forms of the N1X's prompt product side by side in one process (n4.cuh's tiles against
// the FP8 form), interleaved, with the tensor pipe's peak measured in between as the yardstick: the clock moves with
// whatever else the machine does, the share of the peak does not.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "src/nh/gemm/gemm.h"
#include "src/nh/gemm/gemm_n4.h"
#include "src/nh/gemm/n4.cuh"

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

__global__ void __launch_bounds__(256) peak_kernel(int iters, uint32_t z, float* out) {
    float acc[8][4] = {};
    const uint32_t a0 = z * threadIdx.x, a1 = a0 + z, a2 = a1 + z, a3 = a2 + z, b0 = a0 ^ z, b1 = a1 ^ z;
    const uint32_t a[4] = {a0, a1, a2, a3};
    for (int i = 0; i < iters; ++i)
#pragma unroll
        for (int c = 0; c < 8; ++c) n4::mma<0>(acc[c], a, b0, b1, z, z);
    float s = 0;
#pragma unroll
    for (int c = 0; c < 8; ++c) s += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
    if (s != 0.0f) out[threadIdx.x] = s;
}

__global__ void fill_bytes(uint8_t* p, size_t n, uint32_t seed, uint32_t mask, uint32_t add) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t h = static_cast<uint32_t>(i) * 2654435761u ^ seed;
        h ^= h >> 15, h *= 2246822519u, h ^= h >> 13;
        p[i] = static_cast<uint8_t>((h & mask) + add);
    }
}
__global__ void fill_half(__half* p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t h = static_cast<uint32_t>(i) * 2654435761u ^ seed;
        h ^= h >> 15, h *= 2246822519u, h ^= h >> 13;
        const float u = static_cast<float>(static_cast<int>(h & 255) - 128) / 64.0f;
        p[i] = __float2half(u * u * u * 0.3f);
    }
}
R8 random_r8(int n, int k, uint32_t seed) {
    uint8_t *nib, *scl;
    CK(cudaMalloc(&nib, r8_nib_bytes(n, k)));
    CK(cudaMalloc(&scl, r8_scl_bytes(n, k)));
    fill_bytes<<<256, 256>>>(nib, r8_nib_bytes(n, k), seed, 0xff, 0);
    fill_bytes<<<256, 256>>>(scl, r8_scl_bytes(n, k), seed + 1, 0x0f, 0x30);
    CK(cudaGetLastError());
    return R8{nib, scl, 1e-3f, n, k};
}

struct Form {
    std::string name;
    std::function<void()> run;
    std::vector<double> ms;
};

double once_ms(const std::function<void()>& fn, int reps) {
    static cudaEvent_t a, b;
    if (!a) {
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
    }
    CK(cudaEventRecord(a));
    for (int i = 0; i < reps; ++i) fn();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float t;
    CK(cudaEventElapsedTime(&t, a, b));
    return t / reps;
}

double rms_diff(const float* a, const float* b, size_t n) {
    double e = 0, r = 0;
    for (size_t i = 0; i < n; ++i) e += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]), r += static_cast<double>(b[i]) * b[i];
    return std::sqrt(e / r);
}

}  // namespace

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) : 4096;
    const int rounds = argc > 2 ? std::atoi(argv[2]) : 7;
    const char* const only = argc > 3 ? argv[3] : "";
    const int kMaxK = 4096;
    __half* x;
    uint8_t *q8, *q, *qs;
    float* sx8;
    void* y;
    uint8_t* ys;
    CK(cudaMalloc(&x, static_cast<size_t>(rows) * kMaxK * 2));
    CK(cudaMalloc(&q8, static_cast<size_t>(rows) * kMaxK));
    CK(cudaMalloc(&sx8, static_cast<size_t>(rows) * 32 * 4));
    CK(cudaMalloc(&q, static_cast<size_t>(rows) * kMaxK));
    CK(cudaMalloc(&qs, static_cast<size_t>(rows) * n4_scales(kMaxK)));
    CK(cudaMalloc(&y, static_cast<size_t>(rows) * 10304 * 4));
    CK(cudaMalloc(&ys, static_cast<size_t>(rows) * 1288));
    fill_half<<<1024, 256>>>(x, static_cast<size_t>(rows) * kMaxK, 7);
    float* dummy;
    CK(cudaMalloc(&dummy, 4096));

    struct Shape { const char* what; int n, k; GemmEpi epi; bool q; };
    const Shape shapes[] = {{"in_proj", 10304, 2688, GemmEpi::store_f16, false},
                            {"out_proj", 2688, 4096, GemmEpi::add_f32, false},
                            {"shared up", 3712, 2688, GemmEpi::relu2_f16, true}};
    for (const Shape& sh : shapes) {
        if (!std::strstr(sh.what, only)) continue;
        R8 w = random_r8(sh.n, sh.k, 11);
        gemm_quant_x8(x, sh.k, rows, sh.k, q8, sx8, nullptr);
        n4_quant_rows(x, sh.k, rows, sh.k, q, qs, nullptr);
        CK(cudaDeviceSynchronize());
        {   // the values: against the f32-sum product of the f16 rows
            const int nr = std::min(rows, 300);
            float *e, *o;
            CK(cudaMalloc(&e, static_cast<size_t>(nr) * sh.n * 4));
            CK(cudaMalloc(&o, static_cast<size_t>(nr) * sh.n * 4));
            std::vector<float> he(static_cast<size_t>(nr) * sh.n), ho(he.size());
            gemm_r8(w, x, sh.k, nr, e, sh.n, GemmEpi::store_f32, nullptr, GemmAcc::f32);
            CK(cudaMemcpy(he.data(), e, he.size() * 4, cudaMemcpyDeviceToHost));
            gemm_r8_f8(w, q8, sx8, nr, o, sh.n, GemmEpi::store_f32, nullptr);
            CK(cudaMemcpy(ho.data(), o, ho.size() * 4, cudaMemcpyDeviceToHost));
            const double d8 = rms_diff(ho.data(), he.data(), he.size());
            gemm_r8_n4(w, q, qs, nr, o, sh.n, GemmEpi::store_f32, nullptr);
            CK(cudaMemcpy(ho.data(), o, ho.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaGetLastError());
            const double d2 = rms_diff(ho.data(), he.data(), he.size());
            gemm_r8_n4(w, q, qs, nr, o, sh.n, GemmEpi::store_f32, nullptr, 1);
            CK(cudaMemcpy(ho.data(), o, ho.size() * 4, cudaMemcpyDeviceToHost));
            std::printf("%s: RMS error FP8 %.2e, N4 %.2e, one term %.2e\n", sh.what, d8, d2, rms_diff(ho.data(), he.data(), he.size()));
            CK(cudaFree(e));
            CK(cudaFree(o));
        }
        std::vector<Form> fs;
        if (sh.q) {
            fs.push_back({"FP8 form", [&] { gemm_r8_f8_q(w, q8, sx8, rows, static_cast<uint8_t*>(y), reinterpret_cast<float*>(ys), nullptr); }, {}});
            fs.push_back({"N4 form", [&] { gemm_r8_n4_q(w, q, qs, rows, static_cast<uint8_t*>(y), ys, nullptr); }, {}});
            fs.push_back({"N4 one term", [&] { gemm_r8_n4_q(w, q, qs, rows, static_cast<uint8_t*>(y), ys, nullptr, 1); }, {}});
        } else {
            fs.push_back({"FP8 form", [&] { gemm_r8_f8(w, q8, sx8, rows, y, sh.n, sh.epi, nullptr); }, {}});
            fs.push_back({"N4 form", [&] { gemm_r8_n4(w, q, qs, rows, y, sh.n, sh.epi, nullptr); }, {}});
            fs.push_back({"N4 one term", [&] { gemm_r8_n4(w, q, qs, rows, y, sh.n, sh.epi, nullptr, 1); }, {}});
        }
        // blocks of kBlockMs a form, the order turned round every time: under load the chip holds its power by its
        // clock, so a form that moves fewer bytes shows its worth only over a while
        constexpr double kBlockMs = 160;
        std::vector<double> pk;
        for (Form& f : fs) once_ms(f.run, std::max(1, static_cast<int>(kBlockMs / 2 / once_ms(f.run, 2))));   // warm
        for (int r = 0; r < rounds; ++r)
            for (size_t i = 0; i < fs.size(); ++i) {
                Form& f = fs[r & 1 ? fs.size() - 1 - i : i];
                const double one = once_ms(f.run, 1);
                f.ms.push_back(once_ms(f.run, std::max(1, static_cast<int>(kBlockMs / one))));
                const double tp = once_ms([&] { peak_kernel<<<96, 256>>>(1500, 0, dummy); }, 1);
                pk.push_back(2.0 * 96 * 8 * 1500 * 8 * (16 * 8 * 64) / (tp * 1e-3) / 1e12 / 2);
            }
        CK(cudaGetLastError());
        std::sort(pk.begin(), pk.end());
        const double peak = pk[pk.size() / 2];
        std::printf("%s %dx%d, %d rows; the pipe's peak for this form %.0f TFLOPS (%.0f..%.0f)\n", sh.what, sh.n, sh.k, rows, peak, pk.front(), pk.back());
        for (Form& f : fs) {
            std::sort(f.ms.begin(), f.ms.end());
            const double fl = 2.0 * sh.n * sh.k * rows, med = f.ms[f.ms.size() / 2];
            std::printf("  %-26s median %7.3f ms %6.1f TFLOPS (%4.1f %% of peak), %7.3f..%7.3f ms\n", f.name.c_str(), med,
                        fl / med / 1e9, 100 * fl / med / 1e9 / peak, f.ms.front(), f.ms.back());
        }
        CK(cudaFree(const_cast<uint8_t*>(w.nib)));
        CK(cudaFree(const_cast<uint8_t*>(w.scl)));
    }
    return 0;
}
