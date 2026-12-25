// cpumoe.cpp - lab: what one MoE job costs the cores (src/nh/cpu_moe) through the real handoff (job word in, answer
// word out), with 1..6 random experts of one row (or of 8 rows that all chose them: modes 3 and 4), on synthetic
// experts spread over 23 x 128 slots (16.5 GB, far beyond the caches). Prints microseconds per job and the bytes per
// second it reaches. A fifth argument 1 keeps PCIe busy meanwhile (host-to-device copies of a 256 MB pinned buffer in
// a loop): what the cores keep of RAM when the GPU reads it too.
#include <windows.h>

#include <cuda_runtime.h>

#include <atomic>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "src/nh/cpu_moe.h"

using namespace fp4::nh;

int main(int argc, char** argv) {
    const int p_threads = argc > 1 ? std::atoi(argv[1]) : 1;
    const bool e_cores = argc > 2 ? std::atoi(argv[2]) != 0 : true;
    // 1: every job uses the same experts (they stay in the caches): what the kernel does without DRAM
    const int mode = argc > 3 ? std::atoi(argv[3]) : 0;
    // 3: 8 rows that all chose the job's experts (what a many-row job costs); 4: the same, experts in the caches
    const int nrows = mode >= 3 ? kMaxRows : 1;
    const bool hot = mode == 1 || mode == 4;
    // 2: the next job's experts are posted as a hint before the gap (the GPU's guess), read ahead meanwhile
    const bool ahead = mode == 2;
    const double gap_us = argc > 4 ? std::atof(argv[4]) : 100.0;
    const bool pcie = argc > 5 && std::atoi(argv[5]) != 0;
    std::atomic<bool> pstop{false};
    std::atomic<double> pgb{0.0}, psec{0.0};
    std::thread pth;
    if (pcie)
        pth = std::thread([&] {
            constexpr size_t kBytes = 256u << 20;
            void *h = nullptr, *d = nullptr;
            cudaStream_t s;
            if (cudaHostAlloc(&h, kBytes, cudaHostAllocDefault) != cudaSuccess || cudaMalloc(&d, kBytes) != cudaSuccess ||
                cudaStreamCreate(&s) != cudaSuccess) {
                std::printf("PCIe load: CUDA setup failed\n");
                return;
            }
            std::memset(h, 1, kBytes);
            const auto t0 = std::chrono::steady_clock::now();
            double gb = 0;
            while (!pstop.load()) {
                cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice, s);
                cudaStreamSynchronize(s);
                gb += kBytes / 1e9;
            }
            pgb = gb;
            psec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        });
    const int layers = 23;
    const size_t total = static_cast<size_t>(layers) * kExperts * kExpertBytes;
    auto* mem = static_cast<uint8_t*>(VirtualAlloc(nullptr, total, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!mem) { std::printf("cannot allocate %.1f GB\n", total / 1e9); return 1; }
    // random nibbles, scales around 1 (E4M3 0x38 = 1.0 +- a few steps)
    std::mt19937_64 rng(7);
    {
        std::vector<std::thread> th;
        for (int t = 0; t < 16; ++t)
            th.emplace_back([&, t] {
                std::mt19937_64 r(t + 1);
                const size_t lo = total / 16 * t, hi = t == 15 ? total : total / 16 * (t + 1);
                for (size_t i = lo; i + 8 <= hi; i += 8) { const uint64_t v = r(); std::memcpy(mem + i, &v, 8); }
            });
        for (auto& t : th) t.join();
    }
    auto* ex = new CpuExperts{};
    for (int l = 0; l < layers; ++l)
        for (int e = 0; e < kExperts; ++e) {
            uint8_t* b = mem + (static_cast<size_t>(l) * kExperts + e) * kExpertBytes;
            uint8_t* us = b + r8_nib_bytes(kInter, kHidden);
            uint8_t* dn = b + kExpertUpBytes;
            uint8_t* ds = dn + r8_nib_bytes(kHidden, kInter);
            for (uint64_t i = 0; i < r8_scl_bytes(kInter, kHidden); ++i) us[i] = static_cast<uint8_t>(0x34 + (us[i] & 7));
            for (uint64_t i = 0; i < r8_scl_bytes(kHidden, kInter); ++i) ds[i] = static_cast<uint8_t>(0x34 + (ds[i] & 7));
            ex->e[l][e].up = {b, us, 1.0f / 64, kInter, kHidden};
            ex->e[l][e].down = {dn, ds, 1.0f / 64, kHidden, kInter};
        }
    auto* job = static_cast<MoeJob*>(_aligned_malloc(sizeof(MoeJob), 64));
    auto* done = static_cast<MoeDone*>(_aligned_malloc(sizeof(MoeDone), 64));
    std::memset(job, 0, sizeof(MoeJob));
    std::memset(done, 0, sizeof(MoeDone));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(kHidden);
    for (int r = 0; r < nrows; ++r) {
        for (auto& v : x) v = nd(rng);
        quant_s8(x.data(), kHidden, job->xq[r], job->xc[r], job->xs[r]);
    }
    job->rows = nrows;
    CpuMoeOptions opt;
    opt.p_threads_per_core = p_threads;
    opt.use_e_cores = e_cores;
    auto* hint = static_cast<MoeHint*>(_aligned_malloc(sizeof(MoeHint), 64));
    std::memset(hint, 0, sizeof(MoeHint));
    CpuMoe cpu(ex, job, done, opt, ahead ? hint : nullptr);
    std::printf("cores: %d threads (P x%d%s), %d row(s) a job%s, %.0f us between jobs\n", cpu.threads(), p_threads,
                e_cores ? " + E" : "", nrows,
                hot ? ", the same experts every job (caches)" : ahead ? ", the next job's experts read ahead in the gap" : "",
                gap_us);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    uint32_t seq = 0;
    for (int nu = 1; nu <= 6; ++nu) {
        const int jobs = 1500;
        std::vector<double> us;
        us.reserve(jobs);
        // the experts of the next job, chosen one job ahead (so a hint can name them)
        uint32_t next_layer = 0;
        int next_ids[kTopK];
        auto choose = [&] {
            next_layer = hot ? 0u : static_cast<uint32_t>(rng() % layers);
            for (int k = 0; k < nu; ++k) {
                int e;
                if (hot) e = k;
                else do { e = static_cast<int>(rng() % kExperts); } while (std::find(next_ids, next_ids + k, e) != next_ids + k);
                next_ids[k] = e;
            }
        };
        choose();
        for (int it = 0; it < jobs + 50; ++it) {
            job->layer = next_layer;
            for (int r = 0; r < nrows; ++r) {
                for (int k = 0; k < nu; ++k) {
                    job->ids[r][k] = next_ids[k];
                    job->w[r][k] = 0.4f;
                }
                job->n[r] = nu;
            }
            const auto t0 = std::chrono::steady_clock::now();
            std::atomic_thread_fence(std::memory_order_release);
            job->seq = ++seq;
            while (done->seq != seq) _mm_pause();
            const auto t1 = std::chrono::steady_clock::now();
            if (it >= 50) us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            choose();
            if (ahead) {
                hint->layer = next_layer;
                hint->n = nu;
                for (int k = 0; k < nu; ++k) hint->ids[k] = next_ids[k];
                std::atomic_thread_fence(std::memory_order_release);
                hint->seq = hint->seq + 1;
            }
            // the GPU's own work between jobs (the next layers)
            const auto tw = std::chrono::steady_clock::now();
            while (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tw).count() < gap_us) _mm_pause();
        }
        std::sort(us.begin(), us.end());
        double mean = 0;
        for (double v : us) mean += v;
        mean /= us.size();
        const double bytes = nu * static_cast<double>(kExpertBytes);
        std::printf("experts %d: median %.1f us, mean %.1f us, p90 %.1f us -> %.1f GB/s (median)\n", nu, us[us.size() / 2],
                    mean, us[us.size() * 9 / 10], bytes / (us[us.size() / 2] * 1e-6) / 1e9);
    }
    cpu.stop();
    if (pcie) {
        pstop = true;
        pth.join();
        std::printf("PCIe load meanwhile: %.1f GB/s\n", pgb.load() / psec.load());
    }
    return 0;
}
