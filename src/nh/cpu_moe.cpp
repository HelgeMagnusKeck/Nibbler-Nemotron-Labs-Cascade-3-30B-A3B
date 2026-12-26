// cpu_moe.cpp - the cores' half of the routed experts (cpu_moe.h). The product kernel is lab/hw/fp4cpu's, measured
// at 62 GB/s from RAM for a single row (2026-12-21): nibbles to int8 through vpshufb, products by vpdpbusd, E4M3
// scales widened by a shift (2^120 folded into the activation scale: no denormals). Signed x (the up products): the
// weights are the unsigned operand (codes + 12, 0..24) and x the signed one, the accumulator starting at -12 sum(x)
// of the 16 inputs; until 2026-12-22 |x| was the unsigned operand with the sign moved onto the weights per row, one
// op and one broadcast more per row and 4 inputs (lab/hw/cpurows: 1.27x on a P-core, 1.31x on an E-core, same bits).
#include "src/nh/cpu_moe.h"

#include <immintrin.h>
#ifdef _WIN32
#include <windows.h>

#pragma comment(lib, "synchronization.lib")   // WaitOnAddress
#else
#include "src/sys/linux.h"
#endif

#include <algorithm>
#include <chrono>
#include <format>
#include <cmath>
#include <cstring>
#ifndef _WIN32
#include <cstdlib>
#endif

#ifdef _MSC_VER
#pragma warning(disable : 4324)   // structures padded to their cache-line alignment: wanted
#endif

namespace fp4::nh {

namespace {

// 2 x E2M1, so the codes are integers: 0, .5, 1, 1.5, 2, 3, 4, 6 -> 0..12, negative with bit 3.
alignas(16) constexpr int8_t kLut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
// the same plus 12, unsigned: the weights as vpdpbusd's unsigned operand for signed x (the -12 sum(x) correction
// comes with x)
alignas(16) constexpr int8_t kLutU[16] = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};
const float kUnbias = std::ldexp(1.0f, 120);   // undoes the shift that widens E4M3 into FP32
constexpr float kHalf = 0.5f;                   // undoes the doubled LUT

inline __m256 e4m3x8(const uint8_t* s) {
    const __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s)));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(v, _mm256_set1_epi32(0x7f)), 20));
}

struct Unpack {
    explicit Unpack(const int8_t* table = kLut)
        : lut(_mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(table)))) {}
    __m256i lut;
    __m256i shift = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    __m256i low = _mm256_set1_epi8(15);
    // 16 bytes of an R8 chunk -> 32 int8 weights: lane r = row r, inputs 4c..4c+3
    __m256i operator()(const uint8_t* p) const {
        const __m256i w = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
        return _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srlv_epi32(w, shift), low));
    }
};

inline __m256i bcast4(const void* p) {
    int32_t v;
    std::memcpy(&v, p, 4);
    return _mm256_set1_epi32(v);
}

// One row: two row groups at once (shares the activation broadcasts). Signed: x = xq with xc[b] = -12 sum of block b;
// unsigned: x = xa.
template <bool kSigned>
void gemv1(const R8& m, const int8_t* xq, const int32_t* xc, const uint8_t* xa, const float* xs, int g0, int g1, float* out) {
    const Unpack up(kSigned ? kLutU : kLut);
    const int kb = m.k / 16;
    const __m256 gs = _mm256_set1_ps(m.gscale * kHalf);
    for (int g = g0; g < g1; g += 2) {
        const uint8_t* n0 = m.nib + static_cast<size_t>(g) * kb * kR8Block;
        const uint8_t* n1 = n0 + static_cast<size_t>(kb) * kR8Block;
        const uint8_t* s0 = m.scl + static_cast<size_t>(g) * kb * kR8Scales;
        const uint8_t* s1 = s0 + static_cast<size_t>(kb) * kR8Scales;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        for (int b = 0; b < kb; ++b, n0 += kR8Block, n1 += kR8Block, s0 += kR8Scales, s1 += kR8Scales) {
            __m256i i0, i1;
            if constexpr (kSigned) i0 = i1 = _mm256_set1_epi32(xc[b]);
            else i0 = i1 = _mm256_setzero_si256();
            for (int c = 0; c < 4; ++c) {
                const __m256i w0 = up(n0 + 16 * c), w1 = up(n1 + 16 * c);
                if constexpr (kSigned) {
                    const __m256i xv = bcast4(xq + 16 * b + 4 * c);
                    i0 = _mm256_dpbusd_avx_epi32(i0, w0, xv);
                    i1 = _mm256_dpbusd_avx_epi32(i1, w1, xv);
                } else {
                    const __m256i av = bcast4(xa + 16 * b + 4 * c);
                    i0 = _mm256_dpbusd_avx_epi32(i0, av, w0);
                    i1 = _mm256_dpbusd_avx_epi32(i1, av, w1);
                }
            }
            const __m256 xb = _mm256_set1_ps(xs[b] * kUnbias);
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0), _mm256_mul_ps(e4m3x8(s0), xb), a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i1), _mm256_mul_ps(e4m3x8(s1), xb), a1);
        }
        _mm256_storeu_ps(out + 8 * g, _mm256_mul_ps(a0, gs));
        _mm256_storeu_ps(out + 8 * g + 8, _mm256_mul_ps(a1, gs));
    }
}

// Several rows (2..4): one row group at a time, the weights unpacked once for all rows.
template <bool kSigned, int R>
void gemvR(const R8& m, const int8_t* const* xq, const int32_t* const* xc, const uint8_t* const* xa, const float* const* xs,
           int g0, int g1, float* const* out) {
    const Unpack up(kSigned ? kLutU : kLut);
    const int kb = m.k / 16;
    const __m256 gs = _mm256_set1_ps(m.gscale * kHalf);
    for (int g = g0; g < g1; ++g) {
        const uint8_t* n0 = m.nib + static_cast<size_t>(g) * kb * kR8Block;
        const uint8_t* s0 = m.scl + static_cast<size_t>(g) * kb * kR8Scales;
        __m256 a[R];
        for (int r = 0; r < R; ++r) a[r] = _mm256_setzero_ps();
        for (int b = 0; b < kb; ++b, n0 += kR8Block, s0 += kR8Scales) {
            __m256i iv[R];
            for (int r = 0; r < R; ++r) iv[r] = kSigned ? _mm256_set1_epi32(xc[r][b]) : _mm256_setzero_si256();
            for (int c = 0; c < 4; ++c) {
                const __m256i w = up(n0 + 16 * c);
                for (int r = 0; r < R; ++r) {
                    if constexpr (kSigned) iv[r] = _mm256_dpbusd_avx_epi32(iv[r], w, bcast4(xq[r] + 16 * b + 4 * c));
                    else iv[r] = _mm256_dpbusd_avx_epi32(iv[r], bcast4(xa[r] + 16 * b + 4 * c), w);
                }
            }
            const __m256 sc = e4m3x8(s0);
            for (int r = 0; r < R; ++r)
                a[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iv[r]), _mm256_mul_ps(sc, _mm256_set1_ps(xs[r][b] * kUnbias)), a[r]);
        }
        for (int r = 0; r < R; ++r) _mm256_storeu_ps(out[r] + 8 * g, _mm256_mul_ps(a[r], gs));
    }
}

// Signed: xq and xc (xa unused, may be null); unsigned: xa (xq, xc null).
template <bool kSigned>
void gemv_any(const R8& m, int rows, const int8_t* const* xq, const int32_t* const* xc, const uint8_t* const* xa,
              const float* const* xs, int g0, int g1, float* const* out) {
    int r = 0;
    if (rows == 1) {
        if (((g1 - g0) & 1) == 0) {
            gemv1<kSigned>(m, kSigned ? xq[0] : nullptr, kSigned ? xc[0] : nullptr, kSigned ? nullptr : xa[0], xs[0], g0,
                           g1, out[0]);
            return;
        }
    }
    while (r < rows) {
        const int left = rows - r;
        const int8_t* const* q = kSigned ? xq + r : nullptr;
        const int32_t* const* c = kSigned ? xc + r : nullptr;
        const uint8_t* const* a = kSigned ? nullptr : xa + r;
        if (left >= 4) { gemvR<kSigned, 4>(m, q, c, a, xs + r, g0, g1, out + r); r += 4; }
        else if (left == 3) { gemvR<kSigned, 3>(m, q, c, a, xs + r, g0, g1, out + r); r += 3; }
        else if (left == 2) { gemvR<kSigned, 2>(m, q, c, a, xs + r, g0, g1, out + r); r += 2; }
        else { gemvR<kSigned, 1>(m, q, c, a, xs + r, g0, g1, out + r); r += 1; }
    }
}

// The prompt path's products (RowsJob) on a P-core, for an expert with many rows: the item's row groups unpacked once
// into int8 (32 bytes per 4 inputs of 8 outputs) with their scales widened to float and 2^120 folded in (exact, so
// x's scale goes in as it is), then 4 rows per pass reading them. The same sums in the same order as gemvR: the same
// bits. lab_cpurows2, all 14 cores at once for 3 s (the package's power limit decides): 24 rows 636-640 GMAC/s
// against 515-576, 40 rows 665 against 578, 16 rows 608 against 581, 10 rows 548 against 555; E-cores gain nothing.
constexpr int kUnpackRows = 12;   // fewer rows than this: unpacking inside the product (gemv_any) is no slower
thread_local int tl_slot = -1;    // the pool thread's scratch (CpuMoe::Impl::scr), -1: none (use gemv_any)

void unpack_r8(const R8& m, int g0, int g1, const int8_t* table, int8_t* w8, float* sf) {
    const Unpack up(table);
    const __m256 unbias = _mm256_set1_ps(kUnbias);
    const int kb = m.k / 16;
    for (int g = g0; g < g1; ++g) {
        const uint8_t* n0 = m.nib + static_cast<size_t>(g) * kb * kR8Block;
        const uint8_t* s0 = m.scl + static_cast<size_t>(g) * kb * kR8Scales;
        for (int b = 0; b < kb; ++b, n0 += kR8Block, s0 += kR8Scales, w8 += 128, sf += 8) {
            for (int c = 0; c < 4; ++c) _mm256_store_si256(reinterpret_cast<__m256i*>(w8 + 32 * c), up(n0 + 16 * c));
            _mm256_store_ps(sf, _mm256_mul_ps(e4m3x8(s0), unbias));
        }
    }
}

// R rows over ng unpacked row groups; out[r] + 8 g for g in [0, ng).
template <bool kSigned, int R>
void gemvP(const int8_t* w8, const float* sf, int ng, int kb, float gscale, const int8_t* const* xq, const int32_t* const* xc,
           const uint8_t* const* xa, const float* const* xs, float* const* out) {
    const __m256 gs = _mm256_set1_ps(gscale * kHalf);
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
                a[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iv[r]), _mm256_mul_ps(sc, _mm256_broadcast_ss(xs[r] + b)), a[r]);
        }
        for (int r = 0; r < R; ++r) _mm256_storeu_ps(out[r] + 8 * g, _mm256_mul_ps(a[r], gs));
    }
}

template <bool kSigned>
void gemvP_any(const int8_t* w8, const float* sf, int ng, int kb, float gscale, int rows, const int8_t* const* xq,
               const int32_t* const* xc, const uint8_t* const* xa, const float* const* xs, float* const* out) {
    for (int r = 0; r < rows;) {
        const int left = rows - r;
        const int8_t* const* q = kSigned ? xq + r : nullptr;
        const int32_t* const* c = kSigned ? xc + r : nullptr;
        const uint8_t* const* a = kSigned ? nullptr : xa + r;
        if (left >= 4) { gemvP<kSigned, 4>(w8, sf, ng, kb, gscale, q, c, a, xs + r, out + r); r += 4; }
        else if (left == 3) { gemvP<kSigned, 3>(w8, sf, ng, kb, gscale, q, c, a, xs + r, out + r); r += 3; }
        else if (left == 2) { gemvP<kSigned, 2>(w8, sf, ng, kb, gscale, q, c, a, xs + r, out + r); r += 2; }
        else { gemvP<kSigned, 1>(w8, sf, ng, kb, gscale, q, c, a, xs + r, out + r); r += 1; }
    }
}

// ------------------------------------------------------------------------------------------------ threads

#ifdef _WIN32
struct Cpu { WORD group; int index; int eff; int smt; };

std::vector<Cpu> logical_cpus() {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<uint8_t> buf(len);
    GetLogicalProcessorInformationEx(RelationProcessorCore,
                                     reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data()), &len);
    std::vector<Cpu> out;
    for (DWORD off = 0; off < len;) {
        auto* e = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        int smt = 0;
        for (int g = 0; g < e->Processor.GroupCount; ++g)
            for (int b = 0; b < 64; ++b)
                if (e->Processor.GroupMask[g].Mask & (KAFFINITY(1) << b))
                    out.push_back({e->Processor.GroupMask[g].Group, b, e->Processor.EfficiencyClass, smt++});
        off += e->Size;
    }
    return out;
}

void pin(const Cpu& c) {
    GROUP_AFFINITY a{};
    a.Group = c.group;
    a.Mask = KAFFINITY(1) << c.index;
    SetThreadGroupAffinity(GetCurrentThread(), &a, nullptr);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
}
#else
struct Cpu { int index; int eff; int smt; };   // eff 1: a P-core (or a CPU with one kind of core), 0: an E-core

// A CPU list of /sys ("0-11,16"), empty when the file is not there.
std::vector<int> cpu_list(const std::string& path) {
    std::vector<int> out;
    std::FILE* f = std::fopen(path.c_str(), "re");
    if (!f) return out;
    int a = 0;
    while (std::fscanf(f, "%d", &a) == 1) {
        int b = a, sep = std::fgetc(f);
        if (sep == '-') {
            if (std::fscanf(f, "%d", &b) != 1) break;
            sep = std::fgetc(f);
        }
        for (int c = a; c <= b && c < CPU_SETSIZE; ++c) out.push_back(c);
        if (sep != ',') break;
    }
    std::fclose(f);
    return out;
}

// The CPUs this process may run on (taskset and containers narrow them). /sys/devices/cpu_atom is there only on an Intel
// CPU with two kinds of cores and lists the E-cores; the first of a core's hardware threads is smt 0.
// A virtual machine (WSL) shows cores of one kind, two threads each, whatever the machine has, and Windows places the
// virtual CPUs on real cores itself: P-cores first, then E-cores, the second threads last. So there the count is what
// matters, and what the machine's own layout would give is about 7 of 10 CPUs (6 P-cores and 8 E-cores: 14 of 20). They
// are handed out as smt 0, the rest as smt 1. NIBBLER_CORE_THREADS=<n> sets the count, anywhere.
std::vector<Cpu> logical_cpus() {
    cpu_set_t may;
    CPU_ZERO(&may);
    if (sched_getaffinity(0, sizeof may, &may) != 0) CPU_SET(0, &may);
    const std::vector<int> atom = cpu_list("/sys/devices/cpu_atom/cpus");
    std::vector<Cpu> out;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &may)) continue;
        int smt = 0;
        for (const int s : cpu_list(std::format("/sys/devices/system/cpu/cpu{}/topology/thread_siblings_list", c)))
            smt += s < c && CPU_ISSET(s, &may);
        out.push_back({c, std::find(atom.begin(), atom.end(), c) == atom.end() ? 1 : 0, smt});
    }
    int n = atom.empty() && sys::under_wsl() ? std::max(1, static_cast<int>(out.size()) * 7 / 10) : 0;
    if (const char* v = std::getenv("NIBBLER_CORE_THREADS"); v && std::atoi(v) > 0) n = std::atoi(v);
    if (n > 0) {   // the first n: P-cores, E-cores, then second threads
        std::stable_sort(out.begin(), out.end(), [](const Cpu& a, const Cpu& b) { return a.smt != b.smt ? a.smt < b.smt : a.eff > b.eff; });
        if (static_cast<int>(out.size()) > n) out.resize(static_cast<size_t>(n));
        for (Cpu& c : out) c.smt = 0;
    }
    return out;
}

// The affinity is hard: a pool thread never runs elsewhere. Items are claimed one by one, so a thread that has to share
// its core holds up nothing but the item it has.
void pin(const Cpu& c) {
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(c.index, &one);
    (void)sched_setaffinity(0, sizeof one, &one);
    sys::raise_thread();
}

// _aligned_malloc and _aligned_free of the Windows side (aligned_alloc wants a multiple of the alignment)
void* aligned_room(size_t bytes) { return std::aligned_alloc(64, (bytes + 63) & ~size_t(63)); }
#endif

constexpr int kUpChunk = 8;                       // row groups per work item (64 rows)
constexpr int kUpItems = kInter / 8 / kUpChunk;   // 29 per expert
constexpr int kDownChunk = 4;   // 84 items: 127 us a job against 135 with 42 (decode, 2026-12-22)
constexpr int kDownItems = kHidden / 8 / kDownChunk;   // 84
constexpr int kMaxUnique = kMaxRows * kTopK;
constexpr int kParkMs = 30;                       // spinning without work this long parks a thread
constexpr uint64_t kPrefetchChunk = 128 * 1024;   // bytes per read-ahead item
constexpr int kPrefetchItems = static_cast<int>((kExpertBytes + kPrefetchChunk - 1) / kPrefetchChunk);

}  // namespace

void cpu_gemv_signed(const R8& m, int rows, const int8_t* const* xq, const int32_t* const* xc, const float* const* xs,
                     int g0, int g1, float* const* out) {
    gemv_any<true>(m, rows, xq, xc, nullptr, xs, g0, g1, out);
}
void cpu_gemv_unsigned(const R8& m, int rows, const uint8_t* const* xa, const float* const* xs, int g0, int g1,
                       float* const* out) {
    gemv_any<false>(m, rows, nullptr, nullptr, xa, xs, g0, g1, out);
}

void quant_s8(const float* x, int n, int8_t* q, int32_t* c, float* s) {
    for (int b = 0; b < n / 16; ++b) {
        float mx = 0;
        for (int i = 0; i < 16; ++i) mx = std::max(mx, std::fabs(x[16 * b + i]));
        const float inv = mx > 0 ? 127.0f / mx : 0.0f;
        s[b] = mx / 127.0f;
        int sum = 0;
        for (int i = 0; i < 16; ++i) {
            const int v = static_cast<int>(std::lrintf(x[16 * b + i] * inv));
            q[16 * b + i] = static_cast<int8_t>(v);
            sum += v;
        }
        c[b] = -12 * sum;
    }
}
void quant_u8(const float* x, int n, uint8_t* a, float* s) {
    for (int b = 0; b < n / 16; ++b) {
        float mx = 0;
        for (int i = 0; i < 16; ++i) mx = std::max(mx, x[16 * b + i]);
        const float inv = mx > 0 ? 255.0f / mx : 0.0f;
        s[b] = mx / 255.0f;
        for (int i = 0; i < 16; ++i) a[16 * b + i] = static_cast<uint8_t>(std::lrintf(x[16 * b + i] * inv));
    }
}

struct CpuMoe::Impl {
    const CpuExperts* ex;
    MoeJob* job;
    MoeDone* done;
    const MoeHint* hint = nullptr;
    // read-ahead: the experts' first bytes (each expert's two matrices are one block), and the job word it started at
    const uint8_t* pf[kMaxUnique]{};
    int npf = 0;
    uint32_t pf_job = 0;
    int pf_layer = -1;              // the layer of the last read-ahead, until a job of that layer came
    int pf_e[kMaxUnique]{};
    int npf_e = 0;
    std::atomic<uint64_t> pf_sink{0};
    std::vector<std::thread> th;
    // A run's items are claimed from `next` = (epoch << 32) | index by compare-and-swap, so a thread can only take an
    // item of the run whose epoch it saw; the run ends when `done` reaches its item count. No thread has to check
    // in: one that Windows preempts holds up nothing but the item it holds (lab/hw/cpumoe: a barrier over all
    // threads put the mean job 50 % above the median, 2026-12-22).
    alignas(64) std::atomic<uint64_t> epoch{0};
    alignas(64) std::atomic<uint64_t> next{0};
    alignas(64) std::atomic<int> done_items{0};
    std::atomic<bool> quit{false};
    alignas(64) std::atomic<uint32_t> wake_gen{0};   // the host's wake() count: parked threads wait for it to move
    int nthreads = 0;

    // A worker waits until the host's next wake() (or stop) unless one came since `gen` was read. A run it sleeps
    // through is done by the threads awake (items are claimed, nobody waits for all threads).
    void park(uint32_t gen) {
        while (wake_gen.load(std::memory_order_acquire) == gen && !quit.load(std::memory_order_relaxed))
#ifdef _WIN32
            WaitOnAddress(&wake_gen, &gen, sizeof gen, INFINITE);
#else
            sys::wait_on_word(&wake_gen, gen);
#endif
    }
    // The leader also looks at the job word every time-out: a job can come long after the host's wake() (the GPU
    // still busy, or slow out of its idle clocks: the server's first request hung there, 2026-12-22). Finding one, it
    // wakes the workers itself.
    void park_leader(uint32_t gen, uint32_t last_job) {
        while (wake_gen.load(std::memory_order_acquire) == gen && !quit.load(std::memory_order_relaxed)) {
            if (job->seq != last_job) {
                wake_gen.fetch_add(1, std::memory_order_acq_rel);
#ifdef _WIN32
                WakeByAddressAll(&wake_gen);
#else
                sys::wake_all(&wake_gen);
#endif
                return;
            }
#ifdef _WIN32
            WaitOnAddress(&wake_gen, &gen, sizeof gen, 2);
#else
            sys::wait_on_word(&wake_gen, gen, 2);
#endif
        }
    }
    // A spin loop's idle clock: due once kParkMs passed with no work and no wake() (the clock is read every 4096
    // calls); `gen` is the wake count it last saw.
    struct Idle {
        uint32_t n = 0;
        uint32_t gen = 0;
        std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
        void reset() { n = 0; since = std::chrono::steady_clock::now(); }
        // the wake count to park on, or nothing when a wake() came since the clock started (it restarts)
        bool due(const std::atomic<uint32_t>& wake, uint32_t& g) {
            if ((++n & 4095) != 0) return false;
            if (std::chrono::steady_clock::now() - since <= std::chrono::milliseconds(kParkMs)) return false;
            g = wake.load(std::memory_order_acquire);
            if (g != gen) {
                gen = g;
                reset();
                return false;
            }
            return true;
        }
    };
    struct Desc { int items; void (Impl::*fn)(int); };
    Desc desc[4]{};
    std::atomic<double> busy{0.0};
    // where a job's time goes (leader only writes them): the up and down phases, unique experts served, read-ahead
    // items read against those posted
    double up_s = 0, down_s = 0;
    uint64_t n_jobs = 0, n_experts = 0, n_reused = 0;
    std::atomic<uint64_t> pf_read{0};
    uint64_t pf_posted = 0;

    // RowsJob: the one posted (null: none), its relu^2 products per row and their u8 form (grown, never shrunk)
    std::atomic<const RowsJob*> rows_posted{nullptr};
    const RowsJob* rj = nullptr;
    std::vector<float> rh, rhs;
    std::vector<uint8_t> rha;
    double rows_up_s = 0, rows_down_s = 0;
    uint64_t rows_jobs = 0, rows_rows = 0, rows_experts = 0;

    // the job being served
    const MoeJob* j = nullptr;
    MoeDone* d = nullptr;
    int layer = 0;
    struct Unique { int expert; int nrows; int row[kMaxRows]; int k[kMaxRows]; };   // k: the place in the row's list
    Unique u[kMaxUnique];
    int nu = 0;
    // relu^2 of the up products per (unique expert, its row) and their u8 form
    alignas(64) float h[kMaxUnique][kMaxRows][kInter];
    alignas(64) uint8_t ha[kMaxUnique][kMaxRows][kInter];
    alignas(64) float hs[kMaxUnique][kMaxRows][kInter / 16];

    // Takes items of run e until none is left (or another run began).
    void work(uint64_t e) {
        const Desc& dsc = desc[e & 3];
        uint64_t v = next.load(std::memory_order_acquire);
        for (;;) {
            if ((v >> 32) != (e & 0xffffffffu)) return;
            const int i = static_cast<int>(v & 0xffffffffu);
            if (i >= dsc.items) return;
            if (!next.compare_exchange_weak(v, v + 1, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
            (this->*dsc.fn)(i);
            done_items.fetch_add(1, std::memory_order_acq_rel);
            v = next.load(std::memory_order_acquire);
        }
    }
    void run(int n, void (Impl::*f)(int)) {
        const uint64_t e = epoch.load(std::memory_order_relaxed) + 1;
        desc[e & 3] = {n, f};
        done_items.store(0, std::memory_order_relaxed);
        next.store((e & 0xffffffffu) << 32, std::memory_order_release);
        epoch.store(e, std::memory_order_release);
        work(e);
        while (done_items.load(std::memory_order_acquire) < n) _mm_pause();
    }

    void up_item(int i) {
        const Unique& x = u[i / kUpItems];
        const int g0 = (i % kUpItems) * kUpChunk, g1 = g0 + kUpChunk;
        const R8& m = ex->e[layer][x.expert].up;
        const int8_t* q[kMaxRows];
        const int32_t* cs[kMaxRows];
        const float* s[kMaxRows];
        float* o[kMaxRows];
        const int ui = static_cast<int>(&x - u);
        for (int r = 0; r < x.nrows; ++r) {
            q[r] = j->xq[x.row[r]];
            cs[r] = j->xc[x.row[r]];
            s[r] = j->xs[x.row[r]];
            o[r] = h[ui][r];
        }
        gemv_any<true>(m, x.nrows, q, cs, nullptr, s, g0, g1, o);
        for (int r = 0; r < x.nrows; ++r) {
            float* hr = h[ui][r] + g0 * 8;
            for (int t = 0; t < kUpChunk * 8; ++t) { const float v = std::max(hr[t], 0.0f); hr[t] = v * v; }
            quant_u8(hr, kUpChunk * 8, ha[ui][r] + g0 * 8, hs[ui][r] + g0 * 8 / 16);
        }
    }

    // Reads 128 KB of a guessed expert into the caches, unless the job it was guessed for has arrived meanwhile.
    void prefetch_item(int i) {
        if (job->seq != pf_job) return;
        pf_read.fetch_add(1, std::memory_order_relaxed);
        const uint8_t* p = pf[i / kPrefetchItems] + static_cast<uint64_t>(i % kPrefetchItems) * kPrefetchChunk;
        const uint8_t* end = pf[i / kPrefetchItems] + kExpertBytes;
        const uint8_t* e = std::min(p + kPrefetchChunk, end);
        __m256i acc = _mm256_setzero_si256();
        for (; p + 128 <= e; p += 128)
            acc = _mm256_or_si256(acc, _mm256_or_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)),
                                                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64))));
        pf_sink.fetch_add(static_cast<uint64_t>(_mm256_extract_epi64(acc, 0)) & 1, std::memory_order_relaxed);
    }

    void prefetch(const MoeHint& hn, uint32_t job_seq) {
        const int layer_ = static_cast<int>(hn.layer);
        if (layer_ < 0 || layer_ >= kMoeLayers) return;
        npf = 0;
        for (int k = 0; k < hn.n && k < kMaxUnique; ++k) {
            const int e = hn.ids[k];
            if (e < 0 || e >= kExperts || !ex->e[layer_][e].up.nib) continue;
            pf_e[npf] = e;
            pf[npf++] = ex->e[layer_][e].up.nib;
        }
        npf_e = npf;
        pf_layer = layer_;
        if (npf == 0) return;
        pf_job = job_seq;
        pf_posted += static_cast<uint64_t>(npf) * kPrefetchItems;
        run(npf * kPrefetchItems, &Impl::prefetch_item);
    }

    void down_item(int i) {
        const int g0 = i * kDownChunk, g1 = g0 + kDownChunk;
        // every row's products first, then their sum in the order the row chose its experts: a verify step's rows
        // then round as the plain step's one row does
        alignas(32) float part[kMaxRows][kTopK][kDownChunk * 8];
        for (int ui = 0; ui < nu; ++ui) {
            const Unique& x = u[ui];
            const uint8_t* a[kMaxRows];
            const float* s[kMaxRows];
            float* o[kMaxRows];
            for (int r = 0; r < x.nrows; ++r) {
                a[r] = ha[ui][r];
                s[r] = hs[ui][r];
                o[r] = part[x.row[r]][x.k[r]] - g0 * 8;   // the kernel writes out[8 * g]; part holds rows g0*8..g1*8
            }
            gemv_any<false>(ex->e[layer][x.expert].down, x.nrows, nullptr, nullptr, a, s, g0, g1, o);
        }
        for (int r = 0; r < static_cast<int>(j->rows); ++r) {
            alignas(32) float sum[kDownChunk * 8] = {};
            for (int k = 0; k < j->n[r]; ++k) {
                const float w = j->w[r][k];
                for (int t = 0; t < kDownChunk * 8; ++t) sum[t] += w * part[r][k][t];
            }
            std::memcpy(d->y[r] + g0 * 8, sum, sizeof(sum));
        }
    }

    static constexpr int kRowTile = 16;   // rows per kernel call: the item's weights stay in L1/L2 across tiles

    // Per pool thread (tl_slot): room for an item's unpacked weights and scales (unpack_r8); P-cores only, null for
    // the others.
    static constexpr size_t kScrW = size_t(kUpChunk) * (kHidden / 16) * 128, kScrS = size_t(kUpChunk) * (kHidden / 16) * 8;
    static_assert(size_t(kDownChunk) * (kInter / 16) * 128 <= kScrW && size_t(kDownChunk) * (kInter / 16) * 8 <= kScrS);
    std::vector<int8_t*> scr_w;
    std::vector<float*> scr_s;
    ~Impl() {
#ifdef _WIN32
        for (int8_t* p : scr_w) _aligned_free(p);
        for (float* p : scr_s) _aligned_free(p);
#else
        for (int8_t* p : scr_w) std::free(p);
        for (float* p : scr_s) std::free(p);
#endif
    }
    // This thread's unpack room when an expert with `rows` rows pays for unpacking, else null.
    int8_t* scratch(int rows) const {
        return rows >= kUnpackRows && tl_slot >= 0 && tl_slot < static_cast<int>(scr_w.size()) ? scr_w[tl_slot] : nullptr;
    }

    void up_rows_item(int i) {
        const int ei = i / kUpItems;
        const int g0 = (i % kUpItems) * kUpChunk, g1 = g0 + kUpChunk;
        const R8& m = ex->e[rj->layer][rj->expert[ei]].up;
        const int8_t* q[kRowTile];
        const int32_t* cs[kRowTile];
        const float* s[kRowTile];
        float* o[kRowTile];
        int8_t* w8 = scratch(rj->row0[ei + 1] - rj->row0[ei]);
        if (w8) unpack_r8(m, g0, g1, kLutU, w8, scr_s[tl_slot]);
        const int oc = w8 ? g0 * 8 : 0;   // gemvP writes from column 0 of its groups, gemv_any at 8 g
        for (int r0 = rj->row0[ei]; r0 < rj->row0[ei + 1]; r0 += kRowTile) {
            const int n = std::min(kRowTile, rj->row0[ei + 1] - r0);
            for (int r = 0; r < n; ++r) {
                const size_t t = static_cast<size_t>(rj->tok[r0 + r]);
                q[r] = rj->xq + t * kHidden;
                cs[r] = rj->xc + t * (kHidden / 16);
                s[r] = rj->xs + t * (kHidden / 16);
                o[r] = rh.data() + static_cast<size_t>(r0 + r) * kInter + oc;
            }
            if (w8) gemvP_any<true>(w8, scr_s[tl_slot], kUpChunk, kHidden / 16, m.gscale, n, q, cs, nullptr, s, o);
            else gemv_any<true>(m, n, q, cs, nullptr, s, g0, g1, o);
            for (int r = 0; r < n; ++r) {
                const size_t row = static_cast<size_t>(r0 + r);
                float* hr = rh.data() + row * kInter + g0 * 8;
                for (int t = 0; t < kUpChunk * 8; ++t) { const float v = std::max(hr[t], 0.0f); hr[t] = v * v; }
                quant_u8(hr, kUpChunk * 8, rha.data() + row * kInter + g0 * 8, rhs.data() + row * (kInter / 16) + g0 * 8 / 16);
            }
        }
    }

    // Columns [8 g0, 8 g1) of y for every listed token: zeroed, then each expert's rows added (items own columns, so
    // no two threads add into the same place).
    void down_rows_item(int i) {
        const int g0 = i * kDownChunk, g1 = g0 + kDownChunk;
        constexpr int kCols = kDownChunk * 8;
        for (int k = 0; k < rj->ntoks; ++k) std::memset(rj->y + static_cast<size_t>(rj->toks[k]) * kHidden + g0 * 8, 0, kCols * 4);
        alignas(32) float part[kRowTile][kCols];
        const uint8_t* a[kRowTile];
        const float* s[kRowTile];
        float* o[kRowTile];
        for (int ei = 0; ei < rj->nexp; ++ei) {
            const R8& m = ex->e[rj->layer][rj->expert[ei]].down;
            int8_t* w8 = scratch(rj->row0[ei + 1] - rj->row0[ei]);
            if (w8) unpack_r8(m, g0, g1, kLut, w8, scr_s[tl_slot]);
            for (int r0 = rj->row0[ei]; r0 < rj->row0[ei + 1]; r0 += kRowTile) {
                const int n = std::min(kRowTile, rj->row0[ei + 1] - r0);
                for (int r = 0; r < n; ++r) {
                    const size_t row = static_cast<size_t>(r0 + r);
                    a[r] = rha.data() + row * kInter;
                    s[r] = rhs.data() + row * (kInter / 16);
                    o[r] = w8 ? part[r] : part[r] - g0 * 8;   // gemv_any writes out[8 * g]
                }
                if (w8) gemvP_any<false>(w8, scr_s[tl_slot], kDownChunk, kInter / 16, m.gscale, n, nullptr, nullptr, a, s, o);
                else gemv_any<false>(m, n, nullptr, nullptr, a, s, g0, g1, o);
                for (int r = 0; r < n; ++r) {
                    const float w = rj->w[r0 + r];
                    float* dst = rj->y + static_cast<size_t>(rj->tok[r0 + r]) * kHidden + g0 * 8;
                    for (int c = 0; c < kCols; ++c) dst[c] += w * part[r][c];
                }
            }
        }
    }

    void serve_rows(const RowsJob& job_) {
        rj = &job_;
        const size_t rows = static_cast<size_t>(job_.row0[job_.nexp]);
        if (rh.size() < rows * kInter) {
            rh.resize(rows * kInter);
            rha.resize(rows * kInter);
            rhs.resize(rows * (kInter / 16));
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (job_.nexp > 0) run(job_.nexp * kUpItems, &Impl::up_rows_item);
        const auto t1 = std::chrono::steady_clock::now();
        if (job_.ntoks > 0) run(kDownItems, &Impl::down_rows_item);
        const auto t2 = std::chrono::steady_clock::now();
        if (job_.took) *job_.took = std::chrono::duration<double>(t2 - t0).count();
        rows_up_s += std::chrono::duration<double>(t1 - t0).count();
        rows_down_s += std::chrono::duration<double>(t2 - t1).count();
        ++rows_jobs;
        rows_rows += rows;
        rows_experts += static_cast<uint64_t>(job_.nexp);
    }

    void serve(const MoeJob& job_, MoeDone& done_) {
        j = &job_;
        d = &done_;
        layer = static_cast<int>(job_.layer);
        nu = 0;
        const int rows = static_cast<int>(job_.rows);
        for (int r = 0; r < rows; ++r)
            for (int k = 0; k < job_.n[r]; ++k) {
                const int e = job_.ids[r][k];
                int ui = 0;
                while (ui < nu && u[ui].expert != e) ++ui;
                if (ui == nu) { u[nu].expert = e; u[nu].nrows = 0; ++nu; }
                Unique& x = u[ui];
                x.row[x.nrows] = r;
                x.k[x.nrows] = k;
                ++x.nrows;
            }
        if (nu == 0) {
            for (int r = 0; r < rows; ++r) std::memset(done_.y[r], 0, sizeof(done_.y[r]));
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        run(nu * kUpItems, &Impl::up_item);
        const auto t1 = std::chrono::steady_clock::now();
        run(kDownItems, &Impl::down_item);
        const auto t2 = std::chrono::steady_clock::now();
        up_s += std::chrono::duration<double>(t1 - t0).count();
        down_s += std::chrono::duration<double>(t2 - t1).count();
        ++n_jobs;
        n_experts += static_cast<uint64_t>(nu);
    }
};

CpuMoe::CpuMoe(const CpuExperts* experts, MoeJob* job, MoeDone* done, CpuMoeOptions opt, const MoeHint* hint)
    : impl_(new Impl) {
    impl_->ex = experts;
    impl_->job = job;
    impl_->done = done;
    impl_->hint = hint;
    const auto all = logical_cpus();
    int max_eff = 0;
    for (const auto& c : all) max_eff = std::max(max_eff, c.eff);
    std::vector<Cpu> use;
    for (const auto& c : all)
        if (c.eff == max_eff && c.smt < opt.p_threads_per_core) use.push_back(c);
    if (opt.use_e_cores)
        for (const auto& c : all)
            if (c.eff != max_eff) use.push_back(c);
    nthreads_ = impl_->nthreads = static_cast<int>(use.size());
    Impl* im = impl_.get();
    // scratch slots: the leader 0, the workers 1..
    for (const Cpu& c : use) {
        const bool p = c.eff == max_eff;
#ifdef _WIN32
        im->scr_w.push_back(p ? static_cast<int8_t*>(_aligned_malloc(Impl::kScrW, 64)) : nullptr);
        im->scr_s.push_back(p ? static_cast<float*>(_aligned_malloc(Impl::kScrS * sizeof(float), 64)) : nullptr);
#else
        im->scr_w.push_back(p ? static_cast<int8_t*>(aligned_room(Impl::kScrW)) : nullptr);
        im->scr_s.push_back(p ? static_cast<float*>(aligned_room(Impl::kScrS * sizeof(float))) : nullptr);
#endif
    }
    for (size_t t = 1; t < use.size(); ++t)
        im->th.emplace_back([im, c = use[t], t] {
            pin(c);
            tl_slot = static_cast<int>(t);
            uint64_t seen = 0;
            Impl::Idle idle;
            for (;;) {
                uint64_t e;
                while ((e = im->epoch.load(std::memory_order_acquire)) == seen) {
                    if (im->quit.load(std::memory_order_relaxed)) return;
                    if (uint32_t g = 0; idle.due(im->wake_gen, g)) {
                        if (im->epoch.load(std::memory_order_acquire) == seen) im->park(g);
                        idle.gen = im->wake_gen.load(std::memory_order_acquire);
                        idle.reset();
                    }
                    _mm_pause();
                }
                seen = e;
                im->work(e);
                idle.reset();
            }
        });
    // the leader: watches the GPU's job word, serves, answers. The words it has seen are read here, not in the thread:
    // on a machine full of other work the thread can start after the first job was posted, took that job for an old
    // one, and the GPU waited for ever (nh_cores_tests, 2026-12-25).
    im->th.emplace_back([this, im, c = use[0], last = uint32_t{job->seq}, last_hint = hint ? uint32_t{hint->seq} : 0u]() mutable {
        pin(c);
        tl_slot = 0;
        Impl::Idle idle;
        while (!im->quit.load(std::memory_order_relaxed)) {
            const uint32_t s = im->job->seq;
            if (s == last) {
                if (const RowsJob* rjob = im->rows_posted.load(std::memory_order_acquire)) {
                    im->rows_posted.store(nullptr, std::memory_order_relaxed);
                    const auto t0 = std::chrono::steady_clock::now();
                    im->serve_rows(*rjob);
                    std::atomic_thread_fence(std::memory_order_release);
                    *rjob->done = rjob->seq;
                    im->busy.store(im->busy.load(std::memory_order_relaxed) +
                                       std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                                   std::memory_order_relaxed);
                    idle.reset();
                    continue;
                }
                if (im->hint && im->hint->seq != last_hint) {
                    last_hint = im->hint->seq;
                    std::atomic_thread_fence(std::memory_order_acquire);
                    im->prefetch(*im->hint, last);
                    hints_.fetch_add(1, std::memory_order_relaxed);
                    idle.reset();
                    continue;
                }
                if (uint32_t g = 0; idle.due(im->wake_gen, g)) {   // the host wakes the pool before it launches work
                    im->park_leader(g, last);
                    idle.gen = im->wake_gen.load(std::memory_order_acquire);
                    idle.reset();
                }
                _mm_pause();
                continue;
            }
            idle.reset();
            last = s;
            const auto t0 = std::chrono::steady_clock::now();
            // A hint not read yet is this job's own or older (the GPU writes the next one after this answer): skip it.
            if (im->hint && im->hint->seq != last_hint) last_hint = im->hint->seq;
            if (im->pf_layer == static_cast<int>(im->job->layer)) {
                const MoeJob& jb = *im->job;
                int need[kMaxUnique], nn = 0, hit = 0;
                for (uint32_t r = 0; r < jb.rows; ++r)
                    for (int k = 0; k < jb.n[r]; ++k) {
                        const int e = jb.ids[r][k];
                        bool seen = false;
                        for (int i = 0; i < nn; ++i) seen |= need[i] == e;
                        if (seen) continue;
                        need[nn++] = e;
                        for (int i = 0; i < im->npf_e; ++i) hit += im->pf_e[i] == e;
                    }
                hint_jobs_.fetch_add(1, std::memory_order_relaxed);
                hint_guessed_.fetch_add(static_cast<uint64_t>(im->npf_e), std::memory_order_relaxed);
                hint_needed_.fetch_add(static_cast<uint64_t>(nn), std::memory_order_relaxed);
                hint_hit_.fetch_add(static_cast<uint64_t>(hit), std::memory_order_relaxed);
            }
            im->pf_layer = -1;
            im->serve(*im->job, *im->done);
            std::atomic_thread_fence(std::memory_order_release);
            im->done->seq = s;
            served_.fetch_add(1, std::memory_order_relaxed);
            im->busy.store(im->busy.load(std::memory_order_relaxed) +
                               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                           std::memory_order_relaxed);
        }
    });
}

void CpuMoe::serve(const MoeJob& job, MoeDone& done) {
    wake();
    impl_->serve(job, done);
}

void CpuMoe::post(const RowsJob* job) {
    impl_->rows_posted.store(job, std::memory_order_release);
    wake();
}

std::string CpuMoe::rows_report() const {
    const Impl& m = *impl_;
    if (m.rows_jobs == 0) return {};
    const double rows = static_cast<double>(m.rows_rows);
    return std::format("cores, prompt chunks: {} layer jobs, {:.0f} experts and {:.0f} rows each; up {:.2f} ms, down {:.2f} ms a "
                       "job ({:.1f} us per row and expert)\n",
                       m.rows_jobs, static_cast<double>(m.rows_experts) / m.rows_jobs, rows / m.rows_jobs,
                       m.rows_up_s * 1e3 / m.rows_jobs, m.rows_down_s * 1e3 / m.rows_jobs,
                       rows > 0 ? (m.rows_up_s + m.rows_down_s) * 1e6 / rows : 0.0);
}

void CpuMoe::wake() {
    impl_->wake_gen.fetch_add(1, std::memory_order_acq_rel);
#ifdef _WIN32
    WakeByAddressAll(&impl_->wake_gen);
#else
    sys::wake_all(&impl_->wake_gen);
#endif
}
double CpuMoe::busy_seconds() const { return impl_->busy.load(std::memory_order_relaxed); }

std::string CpuMoe::report() const {
    const Impl& m = *impl_;
    if (m.n_jobs == 0) return "cores: no jobs\n";
    return std::format("cores: {} jobs, {:.2f} experts each; up {:.0f} us, down {:.0f} us a job ({:.1f} GB/s over both); "
                       "read-ahead read {:.0f} % of what was posted\n",
                       m.n_jobs, static_cast<double>(m.n_experts) / m.n_jobs, m.up_s * 1e6 / m.n_jobs,
                       m.down_s * 1e6 / m.n_jobs, m.n_experts * static_cast<double>(kExpertBytes) / (m.up_s + m.down_s) / 1e9,
                       m.pf_posted ? 100.0 * static_cast<double>(m.pf_read.load()) / static_cast<double>(m.pf_posted) : 0.0);
}

void CpuMoe::stop() {
    if (!impl_ || impl_->quit.exchange(true)) return;
    wake();
    for (auto& t : impl_->th) t.join();
}

CpuMoe::~CpuMoe() { stop(); }

}  // namespace fp4::nh
