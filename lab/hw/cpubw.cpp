// lab/hw/cpubw - how fast the cores read DRAM: P-cores, E-cores and both, one or two threads per P-core.
// The routed experts live in system RAM and are read by the cores at decode, so this is the decode ceiling of the
// CPU half. 4 GiB buffer (far beyond the 24 MiB L3), every pass reads all of it, best of 5 passes.
#include <immintrin.h>
#include <windows.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

struct Cpu { int group = 0, index = 0, eff = 0, core = 0, smt = 0; };

std::vector<Cpu> logical_cpus() {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<uint8_t> buf(len);
    auto* p = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data());
    GetLogicalProcessorInformationEx(RelationProcessorCore, p, &len);
    std::vector<Cpu> out;
    int core = 0;
    for (DWORD off = 0; off < len;) {
        auto* e = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        const auto& pr = e->Processor;
        int smt = 0;
        for (int g = 0; g < pr.GroupCount; ++g)
            for (int b = 0; b < 64; ++b)
                if (pr.GroupMask[g].Mask & (KAFFINITY(1) << b))
                    out.push_back({pr.GroupMask[g].Group, b, pr.EfficiencyClass, core, smt++});
        ++core;
        off += e->Size;
    }
    return out;
}

void pin(const Cpu& c) {
    GROUP_AFFINITY a{};
    a.Group = static_cast<WORD>(c.group);
    a.Mask = KAFFINITY(1) << c.index;
    SetThreadGroupAffinity(GetCurrentThread(), &a, nullptr);
}

uint64_t read_slice(const uint8_t* p, size_t n) {
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    for (size_t i = 0; i < n; i += 128) {
        a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + i)));
        a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + i + 32)));
        a2 = _mm256_xor_si256(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + i + 64)));
        a3 = _mm256_xor_si256(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + i + 96)));
    }
    a0 = _mm256_xor_si256(_mm256_xor_si256(a0, a1), _mm256_xor_si256(a2, a3));
    return static_cast<uint64_t>(_mm256_extract_epi64(a0, 0) ^ _mm256_extract_epi64(a0, 3));
}

double run(const uint8_t* buf, size_t bytes, const std::vector<Cpu>& cpus) {
    const size_t nt = cpus.size();
    const size_t slice = (bytes / nt) & ~size_t(4095);
    std::atomic<int> go{0}, done{0};
    std::atomic<uint64_t> sink{0};
    double best = 0;
    std::vector<std::thread> th;
    std::atomic<int> pass{-1};
    for (size_t t = 0; t < nt; ++t)
        th.emplace_back([&, t] {
            pin(cpus[t]);
            for (int r = 0; r < 5; ++r) {
                while (pass.load(std::memory_order_acquire) < r) _mm_pause();
                sink ^= read_slice(buf + t * slice, slice);
                done.fetch_add(1);
            }
        });
    for (int r = 0; r < 5; ++r) {
        done = 0;
        const auto t0 = std::chrono::steady_clock::now();
        pass.store(r, std::memory_order_release);
        while (done.load() < static_cast<int>(nt)) _mm_pause();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double gbs = static_cast<double>(slice * nt) / s / 1e9;
        if (gbs > best) best = gbs;
    }
    for (auto& t : th) t.join();
    (void)go;
    return best;
}

}  // namespace

int main() {
    const auto all = logical_cpus();
    std::vector<Cpu> p1, p2, e, p1e, p2e;
    int max_eff = 0;
    for (const auto& c : all) max_eff = c.eff > max_eff ? c.eff : max_eff;
    for (const auto& c : all) {
        const bool perf = c.eff == max_eff;
        if (perf) { p2.push_back(c); p2e.push_back(c); if (c.smt == 0) { p1.push_back(c); p1e.push_back(c); } }
        else { e.push_back(c); p1e.push_back(c); p2e.push_back(c); }
    }
    std::printf("logical cpus %zu: P-cores %zu (threads %zu), E-cores %zu\n", all.size(), p1.size(), p2.size(), e.size());
    const size_t bytes = size_t(4) << 30;
    auto* buf = static_cast<uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!buf) { std::printf("alloc failed\n"); return 1; }
    for (size_t i = 0; i < bytes; i += 4096) buf[i] = static_cast<uint8_t>(i >> 12);
    struct Cfg { const char* name; std::vector<Cpu> cpus; };
    std::vector<Cfg> cfgs = {{"1 P-core", {p1[0]}}, {"2 P-cores", {p1[0], p1[1]}}, {"4 P-cores", {p1.begin(), p1.begin() + 4}},
                             {"P-cores x1", p1}, {"P-cores x2 (SMT)", p2}, {"E-cores", e}, {"4 E-cores", {e.begin(), e.begin() + 4}},
                             {"P x1 + E", p1e}, {"P x2 + E (all)", p2e}};
    for (const auto& c : cfgs) std::printf("RESULT cpubw %-18s threads %2zu  %6.1f GB/s\n", c.name, c.cpus.size(), run(buf, bytes, c.cpus));
    VirtualFree(buf, 0, MEM_RELEASE);
    return 0;
}
