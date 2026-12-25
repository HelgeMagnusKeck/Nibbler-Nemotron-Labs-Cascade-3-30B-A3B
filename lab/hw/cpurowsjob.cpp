// lab/hw/cpurowsjob - what one prompt chunk's layer job (RowsJob) costs the whole pool, through CpuMoe::post as the
// prompt path hands it: 28 random cold experts of a layer with ~23 token rows each (651 rows, a 1.4K-token chunk's
// share), experts in RAM beyond the caches, a gap between jobs for the GPU's other layers. Prints ms per job and the
// pool's TMAC/s, to set against the single-core rates of lab_cpurows2.
// Usage: lab_cpurowsjob [p_threads_per_core 1] [e_cores 1] [gap_ms 10] [experts 28] [rows_per_expert 23]
#include <windows.h>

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
    const double gap_ms = argc > 3 ? std::atof(argv[3]) : 10.0;
    const int nexp = argc > 4 ? std::atoi(argv[4]) : 28;
    const int per = argc > 5 ? std::atoi(argv[5]) : 23;
    constexpr int kLabLayers = 4, kTokens = 1369;
    const size_t total = static_cast<size_t>(kLabLayers) * kExperts * kExpertBytes;
    auto* mem = static_cast<uint8_t*>(VirtualAlloc(nullptr, total, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!mem) { std::printf("cannot allocate %.1f GB\n", total / 1e9); return 1; }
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
    for (int l = 0; l < kLabLayers; ++l)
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
    std::mt19937_64 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<int8_t> xq(static_cast<size_t>(kTokens) * kHidden);
    std::vector<int32_t> xc(static_cast<size_t>(kTokens) * (kHidden / 16));
    std::vector<float> xs(xc.size()), x(kHidden), y(static_cast<size_t>(kTokens) * kHidden);
    for (int t = 0; t < kTokens; ++t) {
        for (auto& v : x) v = nd(rng);
        quant_s8(x.data(), kHidden, xq.data() + static_cast<size_t>(t) * kHidden, xc.data() + static_cast<size_t>(t) * (kHidden / 16),
                 xs.data() + static_cast<size_t>(t) * (kHidden / 16));
    }
    MoeJob* mj = static_cast<MoeJob*>(_aligned_malloc(sizeof(MoeJob), 64));
    MoeDone* md = static_cast<MoeDone*>(_aligned_malloc(sizeof(MoeDone), 64));
    std::memset(mj, 0, sizeof(MoeJob));
    std::memset(md, 0, sizeof(MoeDone));
    CpuMoeOptions opt;
    opt.p_threads_per_core = p_threads;
    opt.use_e_cores = e_cores;
    CpuMoe cpu(ex, mj, md, opt);
    std::vector<int> tok, toks;
    std::vector<float> w;
    std::vector<uint8_t> used(kTokens);
    volatile uint32_t done = 0;
    RowsJob job;
    std::vector<double> ms;
    const int jobs = 60;
    for (int it = 0; it < jobs + 5; ++it) {
        job.layer = static_cast<int>(rng() % kLabLayers);
        job.nexp = nexp;
        tok.clear();
        w.clear();
        std::fill(used.begin(), used.end(), 0);
        std::vector<int> ids(kExperts);
        for (int e = 0; e < kExperts; ++e) ids[e] = e;
        std::shuffle(ids.begin(), ids.end(), rng);
        for (int i = 0; i < nexp; ++i) {
            job.expert[i] = ids[i];
            job.row0[i] = static_cast<int>(tok.size());
            const int n = std::max(1, per / 2 + static_cast<int>(rng() % per));   // per/2 .. 3 per/2
            for (int r = 0; r < n; ++r) {
                const int t = static_cast<int>(rng() % kTokens);
                tok.push_back(t);
                w.push_back(0.2f);
                used[t] = 1;
            }
        }
        job.row0[nexp] = static_cast<int>(tok.size());
        toks.clear();
        for (int t = 0; t < kTokens; ++t)
            if (used[t]) toks.push_back(t);
        job.tok = tok.data();
        job.w = w.data();
        job.toks = toks.data();
        job.ntoks = static_cast<int>(toks.size());
        job.xq = xq.data();
        job.xc = xc.data();
        job.xs = xs.data();
        job.y = y.data();
        job.done = &done;
        job.seq = static_cast<uint32_t>(it + 1);
        const auto t0 = std::chrono::steady_clock::now();
        cpu.post(&job);
        while (done != job.seq) _mm_pause();
        const auto t1 = std::chrono::steady_clock::now();
        if (it >= 5) ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        if (gap_ms > 0) {
            cpu.wake();
            const auto tw = std::chrono::steady_clock::now();
            while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count() < gap_ms) _mm_pause();
        }
    }
    std::sort(ms.begin(), ms.end());
    const double rows = static_cast<double>(nexp) * per;
    const double macs = rows * 2.0 * kInter * kHidden;
    std::printf("pool %d threads (P x%d%s), %d experts x ~%d rows, gap %.0f ms: median %.2f ms, best %.2f, p90 %.2f -> %.2f TMAC/s "
                "(%.1f us per row and expert)\n",
                cpu.threads(), p_threads, e_cores ? " + E" : "", nexp, per, gap_ms, ms[ms.size() / 2], ms.front(),
                ms[ms.size() * 9 / 10], macs / (ms[ms.size() / 2] * 1e-3) * 1e-12, ms[ms.size() / 2] * 1e3 / rows);
    std::printf("%s", cpu.rows_report().c_str());
    cpu.stop();
    return 0;
}
