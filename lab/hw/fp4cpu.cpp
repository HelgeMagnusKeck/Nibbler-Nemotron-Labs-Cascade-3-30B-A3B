// lab/hw/fp4cpu - how fast the cores run the routed experts of one decoded token from system RAM.
// Weights in NVFP4 (E2M1 nibbles, one E4M3 scale per 16 inputs, one FP32 scale per matrix), rows interleaved by 8
// so one AVX2 register holds 4 inputs of 8 rows; activations int8 with one scale per 16; products by AVX-VNNI.
// Simulates decode over the full expert set (23 layers x 128 experts x up+down = 16.5 GB, random routing, 6 per
// token) and prints tokens per second and the bytes per second that implies. Checked first against scalar code.
#include <immintrin.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr int kHidden = 2688, kInter = 1856, kExperts = 128, kLayers = 23, kTopK = 6;

// 2 x E2M1: codes 0..7 are +0, 0.5, 1, 1.5, 2, 3, 4, 6; 8..15 the same negative. Doubled to stay integer.
constexpr int8_t kLut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

float e4m3(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
    return (b & 0x80) ? -v : v;
}

// One matrix: N rows (outputs) x K inputs. Per row group of 8 and block of 16 inputs: 64 bytes of nibbles, then the
// 8 rows' E4M3 scales. Nibble byte j of chunk c (inputs 4c..4c+3): low nibble row j/4 input 4c+j%4, high nibble
// row 4+j/4 input 4c+j%4.
struct Mat { const uint8_t* p; int n, k; float gscale; };
constexpr int kBlockBytes = 72;
size_t mat_bytes(int n, int k) { return static_cast<size_t>(n / 8) * (k / 16) * kBlockBytes; }

uint8_t nib(const Mat& m, int row, int col) {
    const int g = row / 8, r = row % 8, b = col / 16, c = (col % 16) / 4, t = col % 4;
    const uint8_t* blk = m.p + (static_cast<size_t>(g) * (m.k / 16) + b) * kBlockBytes;
    const int j = (r % 4) * 4 + t;
    const uint8_t v = blk[16 * c + j];
    return r < 4 ? (v & 15) : (v >> 4);
}
uint8_t scl(const Mat& m, int row, int col) {
    const uint8_t* blk = m.p + (static_cast<size_t>(row / 8) * (m.k / 16) + col / 16) * kBlockBytes;
    return blk[64 + row % 8];
}

inline __m256 e4m3x8(const uint8_t* s) {
    // E4M3 bits shifted into an FP32's exponent and mantissa: the value times 2^-120, also for subnormals.
    const __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s)));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(v, _mm256_set1_epi32(0x7f)), 20));
}
// 2^120 goes into the activation scale before it meets the shifted E4M3 bits: their product must stay a normal
// float (a denormal operand costs a microcode assist per instruction: 5 GB/s instead of 70, measured 2026-12-21).
const float kUnbias = std::ldexp(1.0f, 120);
constexpr float kHalf = 0.5f;   // the doubled LUT

// Rows [g0*8, g1*8) of m times signed activations (xq int8, xs per 16): out[row] = sum. kSigned: x may be negative
// (sign moved onto the weights, |x| as the unsigned operand); else x is u8 (relu^2 outputs).
template <bool kSigned>
void gemv(const Mat& m, const int8_t* xq, const uint8_t* xa, const float* xs, int g0, int g1, float* out) {
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kLut)));
    const __m256i shift = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    const __m256i low = _mm256_set1_epi8(15);
    const int kb = m.k / 16;
    const __m256 gs = _mm256_set1_ps(m.gscale * kHalf);
    for (int g = g0; g < g1; g += 2) {
        const uint8_t* p0 = m.p + static_cast<size_t>(g) * kb * kBlockBytes;
        const uint8_t* p1 = p0 + static_cast<size_t>(kb) * kBlockBytes;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        for (int b = 0; b < kb; ++b, p0 += kBlockBytes, p1 += kBlockBytes) {
            __m256i i0 = _mm256_setzero_si256(), i1 = _mm256_setzero_si256();
            for (int c = 0; c < 4; ++c) {
                __m256i w0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 16 * c)));
                __m256i w1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + 16 * c)));
                w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srlv_epi32(w0, shift), low));
                w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srlv_epi32(w1, shift), low));
                int32_t a4;
                std::memcpy(&a4, xa + 16 * b + 4 * c, 4);
                const __m256i xav = _mm256_set1_epi32(a4);
                if constexpr (kSigned) {
                    int32_t s4;
                    std::memcpy(&s4, xq + 16 * b + 4 * c, 4);
                    const __m256i xsv = _mm256_set1_epi32(s4);
                    w0 = _mm256_sign_epi8(w0, xsv);
                    w1 = _mm256_sign_epi8(w1, xsv);
                }
                i0 = _mm256_dpbusd_avx_epi32(i0, xav, w0);
                i1 = _mm256_dpbusd_avx_epi32(i1, xav, w1);
            }
            const __m256 xb = _mm256_set1_ps(xs[b] * kUnbias);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0), _mm256_mul_ps(e4m3x8(p0 + 64), xb), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i1), _mm256_mul_ps(e4m3x8(p1 + 64), xb), acc1);
        }
        _mm256_storeu_ps(out + 8 * g, _mm256_mul_ps(acc0, gs));
        _mm256_storeu_ps(out + 8 * g + 8, _mm256_mul_ps(acc1, gs));
    }
}

// int8 with one scale per 16 values; xa = |xq|.
void quant_s8(const float* x, int n, int8_t* q, uint8_t* a, float* s) {
    for (int b = 0; b < n / 16; ++b) {
        float mx = 0;
        for (int i = 0; i < 16; ++i) mx = std::max(mx, std::fabs(x[16 * b + i]));
        const float sc = mx / 127.0f, inv = mx > 0 ? 127.0f / mx : 0.0f;
        s[b] = sc;
        for (int i = 0; i < 16; ++i) {
            const int v = static_cast<int>(std::lrintf(x[16 * b + i] * inv));
            q[16 * b + i] = static_cast<int8_t>(v);
            a[16 * b + i] = static_cast<uint8_t>(v < 0 ? -v : v);
        }
    }
}
// u8 with one scale per 16 values, for relu^2 outputs (never negative).
void quant_u8(const float* x, int n, uint8_t* a, float* s) {
    for (int b = 0; b < n / 16; ++b) {
        float mx = 0;
        for (int i = 0; i < 16; ++i) mx = std::max(mx, x[16 * b + i]);
        const float inv = mx > 0 ? 255.0f / mx : 0.0f;
        s[b] = mx / 255.0f;
        for (int i = 0; i < 16; ++i) a[16 * b + i] = static_cast<uint8_t>(std::lrintf(x[16 * b + i] * inv));
    }
}

struct Cpu { int group = 0, index = 0, eff = 0, smt = 0; };
std::vector<Cpu> logical_cpus() {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<uint8_t> buf(len);
    GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data()), &len);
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
    a.Group = static_cast<WORD>(c.group);
    a.Mask = KAFFINITY(1) << c.index;
    SetThreadGroupAffinity(GetCurrentThread(), &a, nullptr);
}

uint64_t rng(uint64_t& s) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }

int check() {
    const int n = 64, k = 256;
    std::vector<uint8_t> buf(mat_bytes(n, k));
    uint64_t s = 12345;
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(rng(s));
    for (int g = 0; g < n / 8; ++g)
        for (int b = 0; b < k / 16; ++b)
            for (int r = 0; r < 8; ++r) buf[(static_cast<size_t>(g) * (k / 16) + b) * kBlockBytes + 64 + r] = static_cast<uint8_t>(0x08 + rng(s) % 0x60);
    Mat m{buf.data(), n, k, 0.37f};
    std::vector<float> x(k);
    for (auto& v : x) v = static_cast<float>(static_cast<int>(rng(s) % 2001) - 1000) / 300.0f;
    std::vector<int8_t> xq(k); std::vector<uint8_t> xa(k); std::vector<float> xs(k / 16);
    quant_s8(x.data(), k, xq.data(), xa.data(), xs.data());
    std::vector<float> got(n), want(n);
    gemv<true>(m, xq.data(), xa.data(), xs.data(), 0, n / 8, got.data());
    double maxrel = 0;
    for (int r = 0; r < n; ++r) {
        double acc = 0;
        for (int c = 0; c < k; ++c) acc += 0.5 * kLut[nib(m, r, c)] * e4m3(scl(m, r, c)) * xq[c] * xs[c / 16];
        want[r] = static_cast<float>(acc * m.gscale);
        maxrel = std::max(maxrel, std::fabs(got[r] - want[r]) / (std::fabs(want[r]) + 1e-3));
    }
    // u8 path
    std::vector<float> h(k);
    for (auto& v : h) v = static_cast<float>(rng(s) % 1000) / 100.0f;
    std::vector<uint8_t> ha(k); std::vector<float> hs(k / 16);
    quant_u8(h.data(), k, ha.data(), hs.data());
    gemv<false>(m, nullptr, ha.data(), hs.data(), 0, n / 8, got.data());
    double maxrel2 = 0;
    for (int r = 0; r < n; ++r) {
        double acc = 0;
        for (int c = 0; c < k; ++c) acc += 0.5 * kLut[nib(m, r, c)] * e4m3(scl(m, r, c)) * ha[c] * hs[c / 16];
        maxrel2 = std::max(maxrel2, std::fabs(got[r] - acc * m.gscale) / (std::fabs(acc * m.gscale) + 1e-3));
    }
    std::printf("check: signed max rel err %.2e, unsigned %.2e\n", maxrel, maxrel2);
    return (maxrel < 1e-4 && maxrel2 < 1e-4) ? 0 : 1;
}

// A spinning pool: one job at a time, items handed out by an atomic counter (P- and E-cores differ in speed).
struct Pool {
    std::vector<std::thread> th;
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> next{0}, done{0};
    std::atomic<bool> quit{false};
    int items = 0, nthreads = 0;
    void (*fn)(void*, int) = nullptr;
    void* ctx = nullptr;
    explicit Pool(const std::vector<Cpu>& cpus) : nthreads(static_cast<int>(cpus.size())) {
        for (size_t t = 1; t < cpus.size(); ++t)
            th.emplace_back([this, c = cpus[t]] {
                pin(c);
                uint64_t seen = 0;
                for (;;) {
                    uint64_t e;
                    while ((e = epoch.load(std::memory_order_acquire)) == seen) {
                        if (quit.load(std::memory_order_relaxed)) return;
                        _mm_pause();
                    }
                    seen = e;
                    work();
                }
            });
        pin(cpus[0]);
    }
    void work() {
        int i;
        while ((i = next.fetch_add(1, std::memory_order_relaxed)) < items) fn(ctx, i);
        done.fetch_add(1, std::memory_order_acq_rel);
    }
    void run(int n, void (*f)(void*, int), void* c) {
        items = n; fn = f; ctx = c;
        next.store(0, std::memory_order_relaxed);
        done.store(0, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_release);
        work();
        while (done.load(std::memory_order_acquire) < nthreads) _mm_pause();
    }
    ~Pool() { quit = true; for (auto& t : th) t.join(); }
};

struct Layer { std::vector<Mat> up, down; };

struct Token {
    const Layer* layer;
    int experts[kTopK];
    float weights[kTopK];
    int8_t xq[kHidden]; uint8_t xa[kHidden]; float xs[kHidden / 16];
    float h[kTopK][kInter]; uint8_t ha[kTopK][kInter]; float hs[kTopK][kInter / 16];
    float y[kHidden];
};
constexpr int kUpChunk = 8, kDownChunk = 8;   // row groups per work item
constexpr int kUpItems = kInter / 8 / kUpChunk;   // 29 per expert
void up_item(void* c, int i) {
    auto* t = static_cast<Token*>(c);
    const int e = i / kUpItems, g0 = (i % kUpItems) * kUpChunk;
    const Mat& m = t->layer->up[t->experts[e]];
    float* h = t->h[e];
    gemv<true>(m, t->xq, t->xa, t->xs, g0, g0 + kUpChunk, h);
    for (int r = g0 * 8; r < (g0 + kUpChunk) * 8; ++r) { const float v = std::max(h[r], 0.0f); h[r] = v * v; }
    quant_u8(h + g0 * 8, kUpChunk * 8, t->ha[e] + g0 * 8, t->hs[e] + g0 * 8 / 16);
}
void down_item(void* c, int i) {
    auto* t = static_cast<Token*>(c);
    const int g0 = i * kDownChunk;
    float part[kDownChunk * 8], sum[kDownChunk * 8] = {};
    for (int e = 0; e < kTopK; ++e) {
        gemv<false>(t->layer->down[t->experts[e]], nullptr, t->ha[e], t->hs[e], g0, g0 + kDownChunk, part - g0 * 8);
        for (int r = 0; r < kDownChunk * 8; ++r) sum[r] += t->weights[e] * part[r];
    }
    std::memcpy(t->y + g0 * 8, sum, sizeof(sum));
}

}  // namespace

int main(int argc, char** argv) {
    if (check() != 0) { std::printf("FAIL: kernel differs from scalar code\n"); return 1; }
    const int tokens = argc > 1 ? std::atoi(argv[1]) : 64;
    // weights: one allocation, filled in parallel
    const size_t up_b = mat_bytes(kInter, kHidden), down_b = mat_bytes(kHidden, kInter);
    const size_t per_layer = static_cast<size_t>(kExperts) * (up_b + down_b);
    const size_t total = per_layer * kLayers;
    auto* w = static_cast<uint8_t*>(VirtualAlloc(nullptr, total, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!w) { std::printf("alloc of %.1f GB failed\n", total / 1e9); return 1; }
    {
        std::vector<std::thread> f;
        const int nf = 16;
        for (int t = 0; t < nf; ++t)
            f.emplace_back([=] {
                uint64_t s = 0x9E3779B97F4A7C15ull * (t + 1);
                auto* q = reinterpret_cast<uint64_t*>(w + total / nf * t);
                for (size_t i = 0; i < total / nf / 8; ++i) q[i] = rng(s);
            });
        for (auto& t : f) t.join();
        // keep the scales in a sane range (0x10..0x4f)
        for (size_t blk = 0; blk < total / kBlockBytes; ++blk)
            for (int r = 0; r < 8; ++r) { uint8_t& b = w[blk * kBlockBytes + 64 + r]; b = 0x10 + (b & 0x3f); }
    }
    std::vector<Layer> layers(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        uint8_t* base = w + per_layer * l;
        for (int e = 0; e < kExperts; ++e) {
            layers[l].up.push_back({base + e * (up_b + down_b), kInter, kHidden, 1e-3f});
            layers[l].down.push_back({base + e * (up_b + down_b) + up_b, kHidden, kInter, 1e-3f});
        }
    }
    const double bytes_per_token = static_cast<double>(kLayers) * kTopK * (up_b + down_b);
    std::printf("experts %.2f GB, read per token %.1f MB\n", total / 1e9, bytes_per_token / 1e6);

    const auto all = logical_cpus();
    int max_eff = 0;
    for (const auto& c : all) max_eff = std::max(max_eff, c.eff);
    std::vector<Cpu> p1, p2, e;
    for (const auto& c : all) {
        if (c.eff == max_eff) { p2.push_back(c); if (c.smt == 0) p1.push_back(c); }
        else e.push_back(c);
    }
    auto cat = [](std::vector<Cpu> a, const std::vector<Cpu>& b) { a.insert(a.end(), b.begin(), b.end()); return a; };
    struct Cfg { const char* name; std::vector<Cpu> cpus; };
    std::vector<Cfg> cfgs = {{"P x1", p1}, {"P x2", p2}, {"E", e}, {"P x1 + E", cat(p1, e)}, {"P x2 + E", cat(p2, e)}};
    auto* tok = new Token{};
    uint64_t s = 777;
    std::vector<float> x(kHidden);
    for (const auto& cfg : cfgs) {
        Pool pool(cfg.cpus);
        double best = 1e9;
        for (int rep = 0; rep < 3; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int t = 0; t < tokens; ++t)
                for (int l = 0; l < kLayers; ++l) {
                    tok->layer = &layers[l];
                    for (int k = 0; k < kTopK; ++k) {
                        int ex;
                        bool dup;
                        do { ex = static_cast<int>(rng(s) % kExperts); dup = false; for (int j = 0; j < k; ++j) dup |= tok->experts[j] == ex; } while (dup);
                        tok->experts[k] = ex;
                        tok->weights[k] = 0.4f;
                    }
                    for (auto& v : x) v = static_cast<float>(static_cast<int>(rng(s) % 2001) - 1000) / 300.0f;
                    quant_s8(x.data(), kHidden, tok->xq, tok->xa, tok->xs);
                    pool.run(kTopK * kUpItems, up_item, tok);
                    pool.run(kHidden / 8 / kDownChunk, down_item, tok);
                }
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            best = std::min(best, sec);
        }
        const double per_tok_ms = best / tokens * 1e3;
        std::printf("RESULT fp4cpu %-9s threads %2zu  %6.2f ms/token (experts only)  %6.1f tok/s  %5.1f GB/s\n", cfg.name,
                    cfg.cpus.size(), per_tok_ms, 1e3 / per_tok_ms, bytes_per_token / (best / tokens) / 1e9);
    }
    delete tok;
    VirtualFree(w, 0, MEM_RELEASE);
    return 0;
}
