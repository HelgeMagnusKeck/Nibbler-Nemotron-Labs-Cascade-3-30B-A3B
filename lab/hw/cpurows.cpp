// lab/hw/cpurows - the cores' product for many token rows of one expert (the prompt path's RowsJob, the up half:
// signed activations). The sign form the engine had until 2026-12-22 (|x| as the unsigned operand of vpdpbusd, the
// sign moved onto the weights per row) against the engine's cpu_gemv_signed now: the weights as the unsigned operand
// (LUT + 12 -> 0..24) and x as int8 as it is, -12 * sum(x) of each 16 inputs as the accumulator's start, so no sign
// op and one broadcast less per row and 4 inputs. Checks the same bits, then prints us per slice and GMAC/s on one
// P-core and one E-core. Measured 2026-12-22, 16 rows: P-core 162 -> 128 us (1.27x), E-core 401 -> 307 (1.31x);
// 5 or 6 rows per unpacked weight register instead of 4 were slower (register pressure). Usage: lab_cpurows [rows] [reps]
#include <immintrin.h>
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/nh/cpu_moe.h"
#include "src/nh/nh.h"

using namespace fp4::nh;

namespace {

// doubled E2M1 codes, signed
alignas(16) constexpr int8_t kLut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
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

// the sign form: R rows per unpacked weight register, |x| (xa) unsigned, sign(x) moved onto the weights
template <int R>
void gemvR_sign(const R8& m, const int8_t* const* xq, const uint8_t* const* xa, const float* const* xs, int g0, int g1,
                float* const* out) {
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kLut)));
    const __m256i shift = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4), low = _mm256_set1_epi8(15);
    const int kb = m.k / 16;
    const __m256 gs = _mm256_set1_ps(m.gscale * 0.5f);
    for (int g = g0; g < g1; ++g) {
        const uint8_t* n0 = m.nib + static_cast<size_t>(g) * kb * kR8Block;
        const uint8_t* s0 = m.scl + static_cast<size_t>(g) * kb * kR8Scales;
        __m256 a[R];
        for (int r = 0; r < R; ++r) a[r] = _mm256_setzero_ps();
        for (int b = 0; b < kb; ++b, n0 += kR8Block, s0 += kR8Scales) {
            __m256i iv[R];
            for (int r = 0; r < R; ++r) iv[r] = _mm256_setzero_si256();
            for (int c = 0; c < 4; ++c) {
                const __m256i wb = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(n0 + 16 * c)));
                const __m256i w = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srlv_epi32(wb, shift), low));
                for (int r = 0; r < R; ++r)
                    iv[r] = _mm256_dpbusd_avx_epi32(iv[r], bcast4(xa[r] + 16 * b + 4 * c),
                                                    _mm256_sign_epi8(w, bcast4(xq[r] + 16 * b + 4 * c)));
            }
            const __m256 sc = e4m3x8(s0);
            for (int r = 0; r < R; ++r)
                a[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iv[r]), _mm256_mul_ps(sc, _mm256_set1_ps(xs[r][b] * kUnbias)), a[r]);
        }
        for (int r = 0; r < R; ++r) _mm256_storeu_ps(out[r] + 8 * g, _mm256_mul_ps(a[r], gs));
    }
}

void gemv_sign_all(const R8& m, int rows, const int8_t* const* xq, const uint8_t* const* xa, const float* const* xs, int g0,
                   int g1, float* const* out) {
    int r = 0;
    for (; r + 4 <= rows; r += 4) gemvR_sign<4>(m, xq + r, xa + r, xs + r, g0, g1, out + r);
    for (; r < rows; ++r) gemvR_sign<1>(m, xq + r, xa + r, xs + r, g0, g1, out + r);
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

}  // namespace

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) : 16;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 200;
    const int n = kInter, k = kHidden;
    std::vector<uint8_t> nib(r8_nib_bytes(n, k)), scl(r8_scl_bytes(n, k));
    Lcg rng;
    for (auto& b : nib) b = static_cast<uint8_t>(rng.next());
    for (auto& b : scl) b = static_cast<uint8_t>(0x30 + rng.next() % 16);
    R8 m{nib.data(), scl.data(), 1.0f / 64, n, k};

    std::vector<float> x(static_cast<size_t>(rows) * k);
    for (auto& v : x) v = (static_cast<float>(rng.next() % 2001) - 1000.0f) / 300.0f;
    std::vector<int8_t> q(x.size());
    std::vector<uint8_t> a(x.size());
    std::vector<float> s(x.size() / 16);
    std::vector<int32_t> cs(x.size() / 16);
    for (int r = 0; r < rows; ++r)
        quant_s8(x.data() + static_cast<size_t>(r) * k, k, q.data() + static_cast<size_t>(r) * k, cs.data() + static_cast<size_t>(r) * (k / 16),
                 s.data() + static_cast<size_t>(r) * (k / 16));
    for (size_t i = 0; i < q.size(); ++i) a[i] = static_cast<uint8_t>(q[i] < 0 ? -q[i] : q[i]);
    std::vector<const int8_t*> pq(rows);
    std::vector<const uint8_t*> pa(rows);
    std::vector<const float*> ps(rows);
    std::vector<const int32_t*> pc(rows);
    std::vector<float> o_ref(static_cast<size_t>(rows) * n), o_new(static_cast<size_t>(rows) * n);
    std::vector<float*> por(rows), pon(rows);
    for (int r = 0; r < rows; ++r) {
        pq[r] = q.data() + static_cast<size_t>(r) * k;
        pa[r] = a.data() + static_cast<size_t>(r) * k;
        ps[r] = s.data() + static_cast<size_t>(r) * (k / 16);
        pc[r] = cs.data() + static_cast<size_t>(r) * (k / 16);
        por[r] = o_ref.data() + static_cast<size_t>(r) * n;
        pon[r] = o_new.data() + static_cast<size_t>(r) * n;
    }

    // a slice of 32 row groups (256 outputs, 378 KB of weights) stays in L2 as a RowsJob item's does
    constexpr int kG = 32;
    gemv_sign_all(m, rows, pq.data(), pa.data(), ps.data(), 0, n / 8, por.data());
    cpu_gemv_signed(m, rows, pq.data(), pc.data(), ps.data(), 0, n / 8, pon.data());
    int diff = 0;
    for (size_t i = 0; i < o_ref.size(); ++i) diff += o_ref[i] != o_new[i];
    std::printf("engine against the sign form: %s (%d of %zu outputs differ)\n", diff ? "FAIL" : "same bits", diff, o_ref.size());
    const int bad = diff != 0;

    const double macs = static_cast<double>(rows) * kG * 8 * k;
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
    const char* names[2] = {"P-core (cpu 2)", "E-core (cpu 16)"};
    for (int ci = 0; ci < 2; ++ci) {
        pin_to(cpus[ci]);
        const double t_old = timeit([&] { gemv_sign_all(m, rows, pq.data(), pa.data(), ps.data(), 0, kG, por.data()); });
        const double t_new = timeit([&] { cpu_gemv_signed(m, rows, pq.data(), pc.data(), ps.data(), 0, kG, pon.data()); });
        std::printf("%s, %d rows x 256 outputs x 2688: sign form %.1f us (%.1f GMAC/s), engine %.1f us (%.1f GMAC/s), %.2fx\n",
                    names[ci], rows, t_old * 1e6, macs / t_old * 1e-9, t_new * 1e6, macs / t_new * 1e-9, t_old / t_new);
    }
    return bad ? 1 : 0;
}
