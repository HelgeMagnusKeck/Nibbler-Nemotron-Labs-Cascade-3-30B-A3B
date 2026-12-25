// lab/hw/cpurows2 - the prompt path's cores product (RowsJob) for one work item as the engine cuts it: 8 row groups
// (64 outputs) of an expert's up matrix (signed x, 2688 inputs) or 4 row groups (32 outputs) of its down matrix
// (unsigned x, 1856 inputs), for all of the expert's rows. The engine unpacks the nibbles inside the product, once per
// 4 rows; here against unpacking the item once into int8 (32 bytes per 4 inputs of 8 outputs, L1/L2-resident) with
// its E4M3 scales widened to float, then R rows per pass reading the unpacked weights. Same arithmetic in the same
// order: checks the same bits, then prints us per item and GMAC/s on one P-core and one E-core. With a list of
// logical CPUs, all of them run the up item at once for 3 s ("pre": unpacked once), each on its own L2-resident copy.
// Measured 2026-12-22: peaks vpdpbusd ymm 8.55 G/s on a P-core (~2 a cycle), 1.94 on an E-core. Short bursts on one
// core: no gain (P 131 GMAC/s, the turbo hides it). Sustained, 24 rows: one P-core 100 -> 118; all 14 at once (the
// package's power limit: P-cores fall to 60-70, E-cores to 19-20) 515-576 -> 636-640; 40 rows 578 -> 665, 16 rows
// 581 -> 608, 10 rows 555 -> 548, 6 rows 548 -> 476; E-cores never gain. 12 P-core threads (SMT) 460, 20 threads 556.
// Usage: lab_cpurows2 [rows] [reps] [cpu,cpu,... [pre]]
#include <immintrin.h>
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <thread>
#include <vector>

#include "src/nh/cpu_moe.h"
#include "src/nh/nh.h"

using namespace fp4::nh;

namespace {

alignas(16) constexpr int8_t kLut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
alignas(16) constexpr int8_t kLutU[16] = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};
const float kUnbias = std::ldexp(1.0f, 120);

inline __m256 e4m3x8(const uint8_t* s) {
    const __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s)));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(v, _mm256_set1_epi32(0x7f)), 20));
}
inline __m256i bcast4(const void* p) {
    int32_t v;
    std::memcpy(&v, p, 4);
    return _mm256_set1_epi32(v);
}

// Row groups [g0, g1) of m into w8 ([g][b][c][32] int8, lane r = output r, inputs 4c..4c+3 of block b) and sf
// ([g][b][8] float, the E4M3 scales widened as e4m3x8 does).
void unpack(const R8& m, int g0, int g1, const int8_t* table, int8_t* w8, float* sf) {
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(table)));
    const __m256i shift = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4), low = _mm256_set1_epi8(15);
    const int kb = m.k / 16;
    for (int g = g0; g < g1; ++g) {
        const uint8_t* n0 = m.nib + static_cast<size_t>(g) * kb * kR8Block;
        const uint8_t* s0 = m.scl + static_cast<size_t>(g) * kb * kR8Scales;
        for (int b = 0; b < kb; ++b) {
            for (int c = 0; c < 4; ++c) {
                const __m256i w = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(n0 + 64 * b + 16 * c)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(w8), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srlv_epi32(w, shift), low)));
                w8 += 32;
            }
            _mm256_store_ps(sf, e4m3x8(s0 + 8 * b));
            sf += 8;
        }
    }
}

// R rows over ng unpacked row groups. Signed: xq, xc; unsigned: xa. xu = the rows' scales times 2^120.
template <bool kSigned, int R>
void gemvP(const int8_t* w8, const float* sf, int ng, int kb, float gs_, const int8_t* const* xq, const int32_t* const* xc,
           const uint8_t* const* xa, const float* const* xu, float* const* out) {
    const __m256 gs = _mm256_set1_ps(gs_);
    for (int g = 0; g < ng; ++g) {
        __m256 a[R];
        for (int r = 0; r < R; ++r) a[r] = _mm256_setzero_ps();
        for (int b = 0; b < kb; ++b, w8 += 128, sf += 8) {
            __m256i iv[R];
            for (int r = 0; r < R; ++r) iv[r] = kSigned ? _mm256_set1_epi32(xc[r][b]) : _mm256_setzero_si256();
            for (int c = 0; c < 4; ++c) {
                const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(w8 + 32 * c));
                for (int r = 0; r < R; ++r) {
                    if constexpr (kSigned) iv[r] = _mm256_dpbusd_avx_epi32(iv[r], w, bcast4(xq[r] + 16 * b + 4 * c));
                    else iv[r] = _mm256_dpbusd_avx_epi32(iv[r], bcast4(xa[r] + 16 * b + 4 * c), w);
                }
            }
            const __m256 sc = _mm256_load_ps(sf);
            for (int r = 0; r < R; ++r)
                a[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iv[r]), _mm256_mul_ps(sc, _mm256_broadcast_ss(xu[r] + b)), a[r]);
        }
        for (int r = 0; r < R; ++r) _mm256_storeu_ps(out[r] + 8 * g, _mm256_mul_ps(a[r], gs));
    }
}

template <bool kSigned, int R>
void gemvP_all(const int8_t* w8, const float* sf, int ng, int kb, float gs, int rows, const int8_t* const* xq,
               const int32_t* const* xc, const uint8_t* const* xa, const float* const* xu, float* const* out) {
    int r = 0;
    auto at = [&](int rr) {
        return std::make_tuple(kSigned ? xq + rr : nullptr, kSigned ? xc + rr : nullptr, kSigned ? nullptr : xa + rr);
    };
    for (; r + R <= rows; r += R) {
        auto [q, c, a] = at(r);
        gemvP<kSigned, R>(w8, sf, ng, kb, gs, q, c, a, xu + r, out + r);
    }
    while (r < rows) {
        const int left = rows - r;
        auto [q, c, a] = at(r);
        if (left >= 4) { gemvP<kSigned, 4>(w8, sf, ng, kb, gs, q, c, a, xu + r, out + r); r += 4; }
        else if (left == 3) { gemvP<kSigned, 3>(w8, sf, ng, kb, gs, q, c, a, xu + r, out + r); r += 3; }
        else if (left == 2) { gemvP<kSigned, 2>(w8, sf, ng, kb, gs, q, c, a, xu + r, out + r); r += 2; }
        else { gemvP<kSigned, 1>(w8, sf, ng, kb, gs, q, c, a, xu + r, out + r); r += 1; }
    }
}

// The core's own peak: 12 independent vpdpbusd (or vfmadd231ps) chains, G instructions per second.
template <bool kFma>
double peak_rate() {
    __m256i acc[12];
    __m256 fac[12];
    for (int i = 0; i < 12; ++i) { acc[i] = _mm256_set1_epi32(i); fac[i] = _mm256_set1_ps(static_cast<float>(i)); }
    const __m256i w = _mm256_set1_epi8(3), x = _mm256_set1_epi8(5);
    const __m256 fw = _mm256_set1_ps(0.999f), fx = _mm256_set1_ps(1e-7f);
    constexpr int kIters = 1 << 20;
    double best = 1e30;
    for (int t = 0; t < 5; ++t) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i)
            for (int j = 0; j < 12; ++j) {
                if constexpr (kFma) fac[j] = _mm256_fmadd_ps(fac[j], fw, fx);
                else acc[j] = _mm256_dpbusd_avx_epi32(acc[j], w, x);
            }
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    int sink = 0;
    for (int i = 0; i < 12; ++i) sink += _mm256_extract_epi32(acc[i], 0) + static_cast<int>(_mm256_cvtss_f32(fac[i]));
    if (sink == 42) std::printf(" ");
    return 12.0 * kIters / best * 1e-9;
}

void pin_to(int cpu) {
    GROUP_AFFINITY a{};
    a.Group = 0;
    a.Mask = KAFFINITY(1) << cpu;
    SetThreadGroupAffinity(GetCurrentThread(), &a, nullptr);
    Sleep(1);
}

struct Lcg {
    uint64_t s = 88172645463325252ull;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 33);
    }
};

struct Case {
    bool sign;
    int n, k, ng;   // matrix n x k, ng row groups per item
};

// Every listed logical CPU runs the engine's up item (its own L2-resident copy) for `sec` seconds at once: the pool's
// compute rate without RAM. Prints GMAC/s per CPU and in all.
void all_cores(const std::vector<int>& cpus, int rows, double sec, bool pre) {
    const int n = kInter, k = kHidden, kb = k / 16, ng = 8;
    std::vector<double> rate(cpus.size());
    std::vector<std::thread> th;
    std::atomic<int> ready{0};
    for (size_t t = 0; t < cpus.size(); ++t)
        th.emplace_back([&, t] {
            pin_to(cpus[t]);
            std::vector<uint8_t> nib(r8_nib_bytes(n, k)), scl(r8_scl_bytes(n, k));
            Lcg rng;
            for (auto& b : nib) b = static_cast<uint8_t>(rng.next());
            for (auto& b : scl) b = static_cast<uint8_t>(0x30 + rng.next() % 16);
            R8 m{nib.data(), scl.data(), 1.0f / 64, n, k};
            std::vector<float> x(k);
            std::vector<int8_t> q(static_cast<size_t>(rows) * k);
            std::vector<int32_t> c(static_cast<size_t>(rows) * kb);
            std::vector<float> s(c.size()), o(static_cast<size_t>(rows) * n);
            std::vector<const int8_t*> pq(rows);
            std::vector<const int32_t*> pc(rows);
            std::vector<const float*> ps(rows);
            std::vector<float*> po(rows);
            for (int r = 0; r < rows; ++r) {
                for (auto& v : x) v = (static_cast<float>(rng.next() % 2001) - 1000.0f) / 300.0f;
                quant_s8(x.data(), k, q.data() + static_cast<size_t>(r) * k, c.data() + static_cast<size_t>(r) * kb, s.data() + static_cast<size_t>(r) * kb);
                pq[r] = q.data() + static_cast<size_t>(r) * k;
                pc[r] = c.data() + static_cast<size_t>(r) * kb;
                ps[r] = s.data() + static_cast<size_t>(r) * kb;
                po[r] = o.data() + static_cast<size_t>(r) * n;
            }
            int8_t* w8 = static_cast<int8_t*>(_aligned_malloc(static_cast<size_t>(ng) * kb * 128, 64));
            float* sf = static_cast<float*>(_aligned_malloc(static_cast<size_t>(ng) * kb * 32, 64));
            std::vector<float> su(s.size());
            for (size_t i = 0; i < s.size(); ++i) su[i] = s[i] * kUnbias;
            std::vector<const float*> pu(rows);
            for (int r = 0; r < rows; ++r) pu[r] = su.data() + static_cast<size_t>(r) * kb;
            ready.fetch_add(1);
            while (ready.load() < static_cast<int>(cpus.size())) _mm_pause();
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t items = 0;
            while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < sec) {
                if (pre) {
                    unpack(m, 0, ng, kLutU, w8, sf);
                    gemvP_all<true, 4>(w8, sf, ng, kb, m.gscale * 0.5f, rows, pq.data(), pc.data(), nullptr, pu.data(), po.data());
                } else {
                    for (int r0 = 0; r0 < rows; r0 += 16) {
                        const int nr = std::min(16, rows - r0);
                        cpu_gemv_signed(m, nr, pq.data() + r0, pc.data() + r0, ps.data() + r0, 0, ng, po.data() + r0);
                    }
                }
                ++items;
            }
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            rate[t] = static_cast<double>(items) * rows * ng * 8 * k / dt * 1e-9;
        });
    for (auto& t : th) t.join();
    double sum = 0;
    std::printf("all at once (%s), %zu CPUs, %d rows:", pre ? "unpacked once" : "engine", cpus.size(), rows);
    for (size_t t = 0; t < cpus.size(); ++t) {
        std::printf(" %d:%.0f", cpus[t], rate[t]);
        sum += rate[t];
    }
    std::printf(" -> %.0f GMAC/s in all\n", sum);
}

}  // namespace

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) : 24;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 200;
    if (argc > 3) {   // a list of logical CPUs, comma separated: all at once
        std::vector<int> cpus;
        for (const char* p = argv[3]; *p;) {
            cpus.push_back(std::atoi(p));
            while (*p && *p != ',') ++p;
            if (*p == ',') ++p;
        }
        all_cores(cpus, rows, 3.0, argc > 4 && std::strcmp(argv[4], "pre") == 0);
        return 0;
    }
    int bad = 0;
    for (int cpu : {2, 16}) {
        pin_to(cpu);
        const double d = peak_rate<false>(), f = peak_rate<true>();
        std::printf("cpu %d peak: vpdpbusd ymm %.2f G/s (%.0f GMAC/s), vfmadd231ps ymm %.2f G/s\n", cpu, d, d * 32, f);
    }
    const Case cases[2] = {{true, kInter, kHidden, 8}, {false, kHidden, kInter, 4}};
    for (const Case& cs_ : cases) {
        const int n = cs_.n, k = cs_.k, kb = k / 16, ng = cs_.ng;
        std::vector<uint8_t> nib(r8_nib_bytes(n, k)), scl(r8_scl_bytes(n, k));
        Lcg rng;
        for (auto& b : nib) b = static_cast<uint8_t>(rng.next());
        for (auto& b : scl) b = static_cast<uint8_t>(0x30 + rng.next() % 16);
        R8 m{nib.data(), scl.data(), 1.0f / 64, n, k};

        std::vector<float> x(static_cast<size_t>(rows) * k);
        for (auto& v : x) v = cs_.sign ? (static_cast<float>(rng.next() % 2001) - 1000.0f) / 300.0f : static_cast<float>(rng.next() % 1000) / 100.0f;
        std::vector<int8_t> q(x.size());
        std::vector<uint8_t> a(x.size());
        std::vector<float> s(x.size() / 16), su(x.size() / 16);
        std::vector<int32_t> c(x.size() / 16);
        for (int r = 0; r < rows; ++r) {
            const size_t o = static_cast<size_t>(r) * k;
            if (cs_.sign) quant_s8(x.data() + o, k, q.data() + o, c.data() + o / 16, s.data() + o / 16);
            else quant_u8(x.data() + o, k, a.data() + o, s.data() + o / 16);
        }
        for (size_t i = 0; i < s.size(); ++i) su[i] = s[i] * kUnbias;
        std::vector<const int8_t*> pq(rows);
        std::vector<const uint8_t*> pa(rows);
        std::vector<const float*> ps(rows), pu(rows);
        std::vector<const int32_t*> pc(rows);
        std::vector<float> o_ref(static_cast<size_t>(rows) * n), o_new(static_cast<size_t>(rows) * n);
        std::vector<float*> por(rows), pon(rows);
        for (int r = 0; r < rows; ++r) {
            pq[r] = q.data() + static_cast<size_t>(r) * k;
            pa[r] = a.data() + static_cast<size_t>(r) * k;
            ps[r] = s.data() + static_cast<size_t>(r) * kb;
            pu[r] = su.data() + static_cast<size_t>(r) * kb;
            pc[r] = c.data() + static_cast<size_t>(r) * kb;
            por[r] = o_ref.data() + static_cast<size_t>(r) * n;
            pon[r] = o_new.data() + static_cast<size_t>(r) * n;
        }
        int8_t* w8 = static_cast<int8_t*>(_aligned_malloc(static_cast<size_t>(ng) * kb * 128, 64));
        float* sf = static_cast<float*>(_aligned_malloc(static_cast<size_t>(ng) * kb * 32, 64));
        const int8_t* table = cs_.sign ? kLutU : kLut;
        const float gs = m.gscale * 0.5f;

        // the engine: kernel calls of up to 16 rows (RowsJob's tile), unpacking inside
        auto eng = [&] {
            for (int r0 = 0; r0 < rows; r0 += 16) {
                const int nr = std::min(16, rows - r0);
                if (cs_.sign) cpu_gemv_signed(m, nr, pq.data() + r0, pc.data() + r0, ps.data() + r0, 0, ng, por.data() + r0);
                else cpu_gemv_unsigned(m, nr, pa.data() + r0, ps.data() + r0, 0, ng, por.data() + r0);
            }
        };
        auto pre = [&]<int R>() {
            unpack(m, 0, ng, table, w8, sf);
            if (cs_.sign) gemvP_all<true, R>(w8, sf, ng, kb, gs, rows, pq.data(), pc.data(), nullptr, pu.data(), pon.data());
            else gemvP_all<false, R>(w8, sf, ng, kb, gs, rows, nullptr, nullptr, pa.data(), pu.data(), pon.data());
        };
        auto check = [&](const char* name) {
            int diff = 0;
            for (int r = 0; r < rows; ++r)
                for (int i = 0; i < 8 * ng; ++i) diff += por[r][i] != pon[r][i];
            if (diff) std::printf("  %s: FAIL, %d outputs differ\n", name, diff);
            bad |= diff != 0;
        };
        eng();
        pre.template operator()<4>(); check("pre4");
        pre.template operator()<5>(); check("pre5");
        pre.template operator()<6>(); check("pre6");
        pre.template operator()<8>(); check("pre8");

        const double macs = static_cast<double>(rows) * ng * 8 * k;
        auto timeit = [&](auto&& f) {
            double best = 1e30;
            for (int t = 0; t < 5; ++t) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i) f();
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
                best = std::min(best, sec);
            }
            return best;
        };
        const int cpus[2] = {2, 16};
        const char* names[2] = {"P-core", "E-core"};
        for (int ci = 0; ci < 2; ++ci) {
            pin_to(cpus[ci]);
            const double t0 = timeit(eng);
            const double t4 = timeit([&] { pre.template operator()<4>(); });
            const double t5 = timeit([&] { pre.template operator()<5>(); });
            const double t6 = timeit([&] { pre.template operator()<6>(); });
            const double t8 = timeit([&] { pre.template operator()<8>(); });
            const double tu = timeit([&] { unpack(m, 0, ng, table, w8, sf); });
            std::printf("%s %s, %d rows x %d outputs x %d: engine %.1f us (%.0f GMAC/s); unpacked once, rows per pass 4 %.1f "
                        "(%.2fx) 5 %.1f (%.2fx) 6 %.1f (%.2fx) 8 %.1f (%.2fx); the unpack alone %.1f us\n",
                        cs_.sign ? "up  " : "down", names[ci], rows, ng * 8, k, t0 * 1e6, macs / t0 * 1e-9, t4 * 1e6, t0 / t4,
                        t5 * 1e6, t0 / t5, t6 * 1e6, t0 / t6, t8 * 1e6, t0 / t8, tu * 1e6);
        }
        _aligned_free(w8);
        _aligned_free(sf);
    }
    std::printf("%s\n", bad ? "FAIL" : "all variants give the engine's bits");
    return bad ? 1 : 0;
}
