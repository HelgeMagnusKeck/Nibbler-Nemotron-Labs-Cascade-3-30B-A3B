// gemm_bench.cu - nh_gemm_bench: the speed of fp4_nh_gemm on the shapes of Nemotron-H's prompt path, TFLOPS and time
// per shape and row count (median of 10 after warm-up), and the grouped expert products with skewed routing
// (128 experts, 6 per token). Speed does not depend on the values: random bytes with valid E4M3 scales.
// usage: nh_gemm_bench [quick] [f16]   (f16: the products with f16 sums per stage, gemm.h GemmAcc)
//        nh_gemm_bench f8                (the FP8 form as the prompt path runs it: dense products of 1K..16K rows,
//                                         the shared expert's fused pair, an 8,192-row expert batch of a 16K chunk)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#include "src/nh/gemm/gemm.h"
#include "src/nh/prefill.h"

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

GemmAcc g_acc = GemmAcc::f32;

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

__global__ void fill_bytes(uint8_t* p, size_t n, uint32_t seed, uint32_t mask, uint32_t add) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t h = static_cast<uint32_t>(i) * 2654435761u ^ seed;
        h ^= h >> 15;
        h *= 2246822519u;
        h ^= h >> 13;
        p[i] = static_cast<uint8_t>((h & mask) + add);
    }
}
__global__ void fill_half(__half* p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t h = static_cast<uint32_t>(i) * 2654435761u ^ seed;
        h ^= h >> 15;
        h *= 2246822519u;
        h ^= h >> 13;
        p[i] = __float2half(static_cast<float>(static_cast<int>(h & 255) - 128) / 64.0f);
    }
}

R8 random_r8(int n, int k, uint32_t seed) {
    uint8_t *nib, *scl;
    CK(cudaMalloc(&nib, r8_nib_bytes(n, k)));
    CK(cudaMalloc(&scl, r8_scl_bytes(n, k)));
    fill_bytes<<<256, 256>>>(nib, r8_nib_bytes(n, k), seed, 0xff, 0);
    fill_bytes<<<256, 256>>>(scl, r8_scl_bytes(n, k), seed + 1, 0x0f, 0x30);   // E4M3 0x30..0x3f
    CK(cudaGetLastError());
    return R8{nib, scl, 1e-3f, n, k};
}
void free_r8(R8& w) {
    CK(cudaFree(const_cast<uint8_t*>(w.nib)));
    CK(cudaFree(const_cast<uint8_t*>(w.scl)));
}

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

const char* epi_name(GemmEpi e) {
    switch (e) {
    case GemmEpi::store_f32: return "store_f32";
    case GemmEpi::store_f16: return "store_f16";
    case GemmEpi::add_f32: return "add_f32";
    case GemmEpi::relu2_f16: return "relu2_f16";
    }
    return "?";
}

struct Shape {
    const char* what;
    int n, k;
    GemmEpi epi;
    int max_rows;
};

constexpr int kE = 128, kK = 6;

// The routed experts of one MoE layer for `tokens` tokens: each token picks 6 distinct experts with probability
// ~ exp(0.7 * gauss) per expert (the busiest expert gets about 3x the mean, the quietest a few rows). Up: X [tokens]
// [2688] gathered, relu2_f16 into mid [tokens * 6][1856]; down: mid -> store_f32 [tokens * 6][2688].
struct Experts {
    std::vector<R8> up, down;
    std::vector<double> pw;
    double psum = 0;
    __half* mid = nullptr;
    float* out = nullptr;
    int *tiles = nullptr, *gather = nullptr;
    GemmGroup *gu = nullptr, *gd = nullptr;
    int ntiles = 0, total = 0, mn = 0, mx = 0;

    void init(Rng& rng) {
        up.resize(kE);
        down.resize(kE);
        for (int e = 0; e < kE; ++e) {
            up[e] = random_r8(kInter, kHidden, 100 + e);
            down[e] = random_r8(kHidden, kInter, 1000 + e);
        }
        pw.resize(kE);
        for (double& p : pw) psum += (p = std::exp(0.7 * rng.gauss()));
        CK(cudaMalloc(&mid, static_cast<size_t>(8192) * kK * kInter * sizeof(__half)));
        CK(cudaMalloc(&out, static_cast<size_t>(8192) * kK * kHidden * sizeof(float)));
        CK(cudaMalloc(&tiles, 3 * (8192 * kK / kGemmTileRows + kE) * sizeof(int)));
        CK(cudaMalloc(&gather, 8192 * kK * sizeof(int)));
        CK(cudaMalloc(&gu, kE * sizeof(GemmGroup)));
        CK(cudaMalloc(&gd, kE * sizeof(GemmGroup)));
    }
    void route(Rng& rng, int tokens) {
        std::vector<std::vector<int>> rows_of(kE);
        for (int t = 0; t < tokens; ++t) {
            bool used[kE] = {};
            for (int c = 0; c < kK; ++c) {
                int e;
                do {
                    double u = rng.uni() * psum;
                    e = 0;
                    while (e < kE - 1 && (u -= pw[e]) > 0) ++e;
                } while (used[e]);
                used[e] = true;
                rows_of[e].push_back(t);
            }
        }
        std::vector<GemmGroup> hu(kE), hd(kE);
        std::vector<int> gat;
        mx = 0;
        mn = 1 << 30;
        for (int e = 0; e < kE; ++e) {
            const int r0 = static_cast<int>(gat.size()), n = static_cast<int>(rows_of[e].size());
            gat.insert(gat.end(), rows_of[e].begin(), rows_of[e].end());
            hu[e] = GemmGroup{up[e].nib, up[e].scl, up[e].gscale, r0, n};
            hd[e] = GemmGroup{down[e].nib, down[e].scl, down[e].gscale, r0, n};
            mx = std::max(mx, n);
            mn = std::min(mn, n);
        }
        std::vector<int> t;
        ntiles = gemm_grouped_tiles(hu.data(), kE, t);
        total = tokens * kK;
        CK(cudaMemcpy(tiles, t.data(), t.size() * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(gather, gat.data(), gat.size() * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(gu, hu.data(), kE * sizeof(GemmGroup), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(gd, hd.data(), kE * sizeof(GemmGroup), cudaMemcpyHostToDevice));
    }
    double time_up(const __half* x) {
        return time_ms([&] {
            gemm_r8_grouped(gu, kInter, kHidden, tiles, ntiles, x, kHidden, gather, mid, kInter, GemmEpi::relu2_f16, nullptr, g_acc);
        });
    }
    double time_down() {
        return time_ms([&] {
            gemm_r8_grouped(gd, kHidden, kInter, tiles, ntiles, mid, kInter, nullptr, out, kHidden, GemmEpi::store_f32, nullptr, g_acc);
        });
    }
    double flops() const { return 2.0 * total * kInter * kHidden; }
};

double tflops(double flops, double ms) { return flops / (ms * 1e-3) / 1e12; }

// The FP8 form: X quantised once by gemm_quant_x8 (16,384 rows), then the products the prompt path calls.
int f8_main() {
    constexpr int kRows = 16384, kMaxK = 4096;
    __half* x;
    uint8_t* q;
    float* sx;
    void* y;
    CK(cudaMalloc(&x, static_cast<size_t>(kRows) * kMaxK * sizeof(__half)));
    CK(cudaMalloc(&q, static_cast<size_t>(kRows) * kMaxK));
    CK(cudaMalloc(&sx, static_cast<size_t>(kRows) * (kMaxK / 128) * 4));
    CK(cudaMalloc(&y, static_cast<size_t>(kRows) * 10304 * 2));
    fill_half<<<1024, 256>>>(x, static_cast<size_t>(kRows) * kMaxK, 7);
    CK(cudaMemset(y, 0, static_cast<size_t>(kRows) * 10304 * 2));
    struct F8Shape {
        const char* what;
        int n, k;
        GemmEpi epi;   // add_f32 needs n * 4 <= 10304 * 2 bytes a row: the shapes with n = 2688 only
    };
    const F8Shape shapes[] = {{"mamba in_proj", 10304, 2688, GemmEpi::store_f16},
                              {"mamba out_proj", 2688, 4096, GemmEpi::add_f32},
                              {"attn qkv", 4608, 2688, GemmEpi::store_f16},
                              {"attn o_proj", 2688, 4096, GemmEpi::add_f32},
                              {"shared down", 2688, 3712, GemmEpi::add_f32},
                              // probes: n 2688 against k and the epilogue
                              {"probe", 2688, 2688, GemmEpi::store_f16},
                              {"probe", 2688, 4096, GemmEpi::store_f16},
                              {"probe", 2688, 4096, GemmEpi::store_f32},
                              {"probe", 5376, 4096, GemmEpi::store_f16},
                              {"probe", 10304, 4096, GemmEpi::store_f16}};
    {   // the prompt path's norm into e4m3 rows: the 896-thread block per row against a warp per row
        float *xf, *wn, *inv;
        CK(cudaMalloc(&xf, static_cast<size_t>(kRows) * kHidden * 4));
        CK(cudaMalloc(&wn, kHidden * 4));
        CK(cudaMalloc(&inv, kRows * 4));
        fill_bytes<<<1024, 256>>>(reinterpret_cast<uint8_t*>(xf), static_cast<size_t>(kRows) * kHidden * 4, 3, 0x3f, 0);
        fill_bytes<<<16, 256>>>(reinterpret_cast<uint8_t*>(wn), kHidden * 4, 4, 0x3f, 0);
        for (int rows : {1024, 16384}) {
            const double bytes = static_cast<double>(rows) * kHidden * 5;
            const double t0 = time_ms([&] { rmsnorm_rows_q8(xf, wn, rows, nullptr, nullptr, q, sx, nullptr); });
            const double t1 = time_ms([&] { rmsnorm_rows_q8w(xf, wn, rows, q, sx, inv, nullptr); });
            std::printf("RESULT norm to e4m3 rows %5d: 896-thread block %7.3f ms (%5.0f GB/s), warp per row %7.3f ms (%5.0f GB/s)\n",
                        rows, t0, bytes / t0 / 1e6, t1, bytes / t1 / 1e6);
        }
        {   // in the prompt path the norm follows out_proj, which adds into the same rows of x
            R8 w = random_r8(kHidden, kMInner, 13);
            gemm_quant_x8(x, kMInner, 1024, kMInner, q, sx, nullptr);
            uint8_t* q2;
            float* s2;
            CK(cudaMalloc(&q2, 1024 * kHidden));
            CK(cudaMalloc(&s2, 1024 * 21 * 4));
            const double tg = time_ms([&] { gemm_r8_f8(w, q, sx, 1024, xf, kHidden, GemmEpi::add_f32, nullptr); });
            const double tn = time_ms([&] { rmsnorm_rows_q8w(xf, wn, 1024, q2, s2, inv, nullptr); });
            const double tp = time_ms([&] {
                gemm_r8_f8(w, q, sx, 1024, xf, kHidden, GemmEpi::add_f32, nullptr);
                rmsnorm_rows_q8w(xf, wn, 1024, q2, s2, inv, nullptr);
            });
            const double t4 = time_ms([&] {
                for (int i = 0; i < 4; ++i) {
                    gemm_r8_f8(w, q, sx, 1024, xf + static_cast<size_t>(i) * 1024 * kHidden, kHidden, GemmEpi::add_f32, nullptr);
                    rmsnorm_rows_q8w(xf + static_cast<size_t>(i) * 1024 * kHidden, wn, 1024, q2, s2, inv, nullptr);
                }
            });
            std::printf("RESULT out_proj add 1024 rows %.3f ms, norm %.3f ms, the pair %.3f ms, 4 pairs %.3f ms\n", tg, tn, tp, t4);
            CK(cudaFree(q2));
            CK(cudaFree(s2));
            free_r8(w);
        }
        CK(cudaFree(xf));
        CK(cudaFree(wn));
        CK(cudaFree(inv));
    }
    std::printf("FP8 dense products (median of 10)\n");
    for (const F8Shape& sh : shapes) {
        R8 w = random_r8(sh.n, sh.k, 11);
        gemm_quant_x8(x, sh.k, kRows, sh.k, q, sx, nullptr);
        for (int rows : {1024, 2048, 4096, 16384}) {
            const double ms = time_ms([&] { gemm_r8_f8(w, q, sx, rows, y, sh.n, sh.epi, nullptr); });
            CK(cudaGetLastError());
            std::printf("RESULT %-15s %6dx%-5d %-9s rows %5d  %8.3f ms  %6.1f TFLOPS\n", sh.what, sh.n, sh.k,
                        epi_name(sh.epi), rows, ms, tflops(2.0 * sh.n * sh.k * rows, ms));
        }
        free_r8(w);
    }
    {   // the shared expert: up 3712x2688 with relu2 as e4m3 rows (gemm_r8_f8_q), as the prompt path runs it
        R8 w = random_r8(kSharedInter, kHidden, 12);
        uint8_t* qo;
        float* so;
        CK(cudaMalloc(&qo, static_cast<size_t>(kRows) * kSharedInter));
        CK(cudaMalloc(&so, static_cast<size_t>(kRows) * (kSharedInter / 128) * 4));
        gemm_quant_x8(x, kHidden, kRows, kHidden, q, sx, nullptr);
        for (int rows : {1024, 16384}) {
            const double ms = time_ms([&] { gemm_r8_f8_q(w, q, sx, rows, qo, so, nullptr); });
            CK(cudaGetLastError());
            std::printf("RESULT %-15s %6dx%-5d %-9s rows %5d  %8.3f ms  %6.1f TFLOPS\n", "shared up (q)", kSharedInter,
                        kHidden, "e4m3", rows, ms, tflops(2.0 * kSharedInter * kHidden * rows, ms));
        }
        CK(cudaFree(qo));
        CK(cudaFree(so));
        free_r8(w);
    }
    // An expert batch as prefill_run builds it: 16,384 tokens routed (skewed as Experts::route), the experts in index
    // order cut into batches of at most 8,192 compact rows (an expert split across two); the first batch's up
    // (relu2 to e4m3, gather) and down (store_f16) products.
    Rng rng{12345};
    std::vector<double> pw(kE);
    double psum = 0;
    for (double& pv : pw) psum += (pv = std::exp(0.7 * rng.gauss()));
    std::vector<std::vector<int>> rows_of(kE);
    for (int t = 0; t < kRows; ++t) {
        bool used[kE] = {};
        for (int c = 0; c < kK; ++c) {
            int e;
            do {
                double u = rng.uni() * psum;
                e = 0;
                while (e < kE - 1 && (u -= pw[e]) > 0) ++e;
            } while (used[e]);
            used[e] = true;
            rows_of[e].push_back(t);
        }
    }
    std::vector<R8> up, down;
    std::vector<GemmGroup> hu, hd;
    std::vector<int> gat;
    for (int e = 0; e < kE && static_cast<int>(gat.size()) < 8192; ++e) {
        const int take = std::min(static_cast<int>(rows_of[e].size()), 8192 - static_cast<int>(gat.size()));
        up.push_back(random_r8(kInter, kHidden, 100 + e));
        down.push_back(random_r8(kHidden, kInter, 1000 + e));
        const int r0 = static_cast<int>(gat.size());
        gat.insert(gat.end(), rows_of[e].begin(), rows_of[e].begin() + take);
        hu.push_back(GemmGroup{up.back().nib, up.back().scl, up.back().gscale, r0, take});
        hd.push_back(GemmGroup{down.back().nib, down.back().scl, down.back().gscale, r0, take});
    }
    const int ng = static_cast<int>(hu.size()), total = static_cast<int>(gat.size());
    std::vector<int> th;
    const int nt = gemm_grouped_tiles(hu.data(), ng, th, kGemmTileRowsF8);
    int *tiles, *gather;
    GemmGroup* groups;   // up then down, as prefill_run uploads them
    uint8_t* qr;
    float* sr;
    CK(cudaMalloc(&tiles, th.size() * 4));
    CK(cudaMalloc(&gather, gat.size() * 4));
    CK(cudaMalloc(&groups, 2 * ng * sizeof(GemmGroup)));
    CK(cudaMalloc(&qr, static_cast<size_t>(total) * kInter));
    CK(cudaMalloc(&sr, static_cast<size_t>(total) * ((kInter + 127) / 128) * 4));
    CK(cudaMemcpy(tiles, th.data(), th.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(gather, gat.data(), gat.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(groups, hu.data(), ng * sizeof(GemmGroup), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(groups + ng, hd.data(), ng * sizeof(GemmGroup), cudaMemcpyHostToDevice));
    gemm_quant_x8(x, kHidden, kRows, kHidden, q, sx, nullptr);
    const double ms_up = time_ms([&] {
        gemm_r8_grouped_f8_q(groups, kInter, kHidden, tiles, nt, q, sx, gather, qr, sr, nullptr);
    });
    const double ms_dn = time_ms([&] {
        gemm_r8_grouped_f8(groups + ng, kHidden, kInter, tiles, nt, qr, sr, nullptr, y, kHidden, GemmEpi::store_f16,
                           nullptr);
    });
    // probes: the up product with relu2_f16 stored (no fused e4m3 epilogue), and with X rows in order (no gather)
    const double ms_up16 = time_ms([&] {
        gemm_r8_grouped_f8(groups, kInter, kHidden, tiles, nt, q, sx, gather, y, kInter, GemmEpi::relu2_f16, nullptr);
    });
    const double ms_upng = time_ms([&] {
        gemm_r8_grouped_f8_q(groups, kInter, kHidden, tiles, nt, q, sx, nullptr, qr, sr, nullptr);
    });
    const double ms_upd = time_ms([&] { gemm_r8_f8_q(up[0], q, sx, total, qr, sr, nullptr); });   // one matrix, dense
    CK(cudaGetLastError());
    const double fl = 2.0 * total * kInter * kHidden;
    std::printf("RESULT   probes: up relu2_f16 %.3f ms (%.1f), up no gather %.3f (%.1f), up dense one matrix %.3f (%.1f)\n",
                ms_up16, tflops(fl, ms_up16), ms_upng, tflops(fl, ms_upng), ms_upd, tflops(fl, ms_upd));
    std::printf("RESULT expert batch: %d experts, %d rows, %d tiles of %d (%.0f%% filled)\n", ng, total, nt,
                kGemmTileRowsF8, 100.0 * total / (static_cast<double>(nt) * kGemmTileRowsF8));
    std::printf("RESULT   up   1856x2688 relu2 e4m3 %8.3f ms  %6.1f TFLOPS\n", ms_up, tflops(fl, ms_up));
    std::printf("RESULT   down 2688x1856 store_f16  %8.3f ms  %6.1f TFLOPS\n", ms_dn, tflops(fl, ms_dn));
    for (R8& w : up) free_r8(w);
    for (R8& w : down) free_r8(w);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "f8") == 0) return f8_main();
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "quick") == 0) quick = true;
        if (std::strcmp(argv[i], "f16") == 0) g_acc = GemmAcc::f16;
    }
    std::printf("%s sums\n", g_acc == GemmAcc::f16 ? "f16" : "f32");
    const Shape shapes[] = {
        {"mamba in_proj", 10304, 2688, GemmEpi::store_f32, 8192},
        {"mamba out_proj", 2688, 4096, GemmEpi::add_f32, 8192},
        {"attn qkv", 4608, 2688, GemmEpi::store_f16, 8192},
        {"shared up", 3712, 2688, GemmEpi::relu2_f16, 8192},
        {"shared down", 2688, 3712, GemmEpi::add_f32, 8192},
        {"lm_head", 131072, 2688, GemmEpi::store_f16, 1024},
    };
    const int row_list[] = {512, 1024, 2048, 4096, 8192};
    const int max_rows = 8192, max_k = 4096;
    __half* x;
    void* y;
    CK(cudaMalloc(&x, static_cast<size_t>(max_rows) * max_k * sizeof(__half)));
    CK(cudaMalloc(&y, static_cast<size_t>(1024) * 131072 * 4));   // >= 8192 x 10304 x 4
    fill_half<<<1024, 256>>>(x, static_cast<size_t>(max_rows) * max_k, 7);
    CK(cudaMemset(y, 0, static_cast<size_t>(1024) * 131072 * 4));
    Rng rng{12345};
    Experts ex;
    ex.init(rng);

    std::printf("dense products (median of 10)\n");
    for (const Shape& sh : shapes) {
        R8 w = random_r8(sh.n, sh.k, 11);
        for (int rows : row_list) {
            if (rows > sh.max_rows || (quick && rows != 4096 && rows != 512)) continue;
            const double ms = time_ms([&] { gemm_r8(w, x, sh.k, rows, y, sh.n, sh.epi, nullptr, g_acc); });
            CK(cudaGetLastError());
            std::printf("RESULT %-15s %6dx%-5d %-9s rows %5d  %8.3f ms  %6.1f TFLOPS\n", sh.what, sh.n, sh.k,
                        epi_name(sh.epi), rows, ms, tflops(2.0 * sh.n * sh.k * rows, ms));
        }
        free_r8(w);
    }

    std::printf("grouped experts, 128 experts x 6 per token, skewed (median of 10)\n");
    for (int tokens : {512, 768, 1024, 1536, 2048, 8192}) {
        if (quick && tokens != 2048) continue;
        ex.route(rng, tokens);
        const double fill = static_cast<double>(ex.total) / (static_cast<double>(ex.ntiles) * kGemmTileRows);
        const double ms_up = ex.time_up(x), ms_dn = ex.time_down();
        CK(cudaGetLastError());
        std::printf("RESULT experts tokens %5d (rows/expert %d..%d, mean %.0f; %d tiles of %d, %.0f%% filled)\n", tokens,
                    ex.mn, ex.mx, ex.total / 128.0, ex.ntiles, kGemmTileRows, 100 * fill);
        std::printf("RESULT   up   1856x2688 relu2_f16  %8.3f ms  %6.1f TFLOPS\n", ms_up, tflops(ex.flops(), ms_up));
        std::printf("RESULT   down 2688x1856 store_f32  %8.3f ms  %6.1f TFLOPS\n", ms_dn, tflops(ex.flops(), ms_dn));
    }
    return 0;
}
