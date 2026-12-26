// attn_dec_tests - decode attention (src/nh/kernels.h attn_step: KV append plus attention of 1..8 rows over the FP16
// or the kv8 cache; src/nh/verify.h attn_rows for the wide verify steps' 9..128) against a CPU reference in double: rows
// on and beside the 16-key steps and 256-key ranges, short and long contexts, flat (q ~ N(0,1)) and peaked
// (q ~ N(0,36)) softmax. Unwritten cache rows hold NaN, so a read past a row's own position shows. kv8: the cache comes from a CPU quantiser of the same form (src/nh/kv8.cuh), the
// reference uses its decoded values, and the codes and scales the append writes must equal the CPU's bit for bit.
// Prints every case; exits 0 when all pass.
#include "src/nh/kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "src/nh/nh.h"
#include "src/nh/verify.h"

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::printf("%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));                 \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

using namespace fp4::nh;

namespace {

constexpr int kMaxCtx = 70000;
constexpr int kMostRows = std::max(kMaxRows, kVerifyRows);
constexpr int kGqa = kQHeads / kKVHeads;
// |err| <= atol + rtol |ref|: Q and P are rounded to FP16 at the mma inputs (2^-11 relative each)
constexpr double kAtol = 1e-3, kRtol = 2e-3;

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

uint16_t h_bits(float f) {
    const __half h = __float2half_rn(f);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}
double h_val(uint16_t b) {
    __half h;
    std::memcpy(static_cast<void*>(&h), &b, 2);
    return static_cast<double>(__half2float(h));
}

// kv8 on the CPU (kv8.cuh): the smallest e with amax <= 127 2^e in -24..9, codes rint(x 2^-e) + 128
int kv8_exp(float amax) {
    if (!(amax > 0.0f)) return -24;
    int big;
    (void)std::frexp(amax, &big);
    int e = big - 7;
    if (amax > std::ldexp(127.0f, e)) ++e;
    return std::clamp(e, -24, 9);
}
uint8_t kv8_code(float x, int e) {
    const float c = std::fmin(std::fmax(std::nearbyint(std::ldexp(x, -e)), -127.0f), 127.0f);
    return static_cast<uint8_t>(static_cast<int>(c) + 128);
}
uint16_t kv8_scale(int e) { return static_cast<uint16_t>(e >= -14 ? (e + 15) << 10 : 1 << (e + 24)); }
// one position's 256 values (2 heads x 128) of K or V: codes, scales [4], and the decoded values as FP16 bits
void kv8_row(const float* x, uint8_t* codes, uint16_t* scales, uint16_t* dec) {
    for (int g = 0; g < 4; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) amax = std::fmax(amax, std::fabs(x[g * 64 + i]));
        const int e = kv8_exp(amax);
        scales[g] = kv8_scale(e);
        for (int i = 0; i < 64; ++i) {
            const uint8_t c = kv8_code(x[g * 64 + i], e);
            codes[g * 64 + i] = c;
            dec[g * 64 + i] = h_bits(std::ldexp(static_cast<float>(static_cast<int>(c) - 128), e));
        }
    }
}

}  // namespace

int main() {
    const size_t cache_n = static_cast<size_t>(kMaxCtx) * kKVDim;
    const int ms = attn_max_splits(kMaxCtx);
    uint16_t *kc = nullptr, *vc = nullptr, *ks = nullptr, *vs = nullptr;
    uint8_t *k8 = nullptr, *v8 = nullptr;
    float *qkv = nullptr, *part = nullptr, *out = nullptr;
    int* pos = nullptr;
    const size_t scale_n = static_cast<size_t>(kMaxCtx) * 4;
    CK(cudaMalloc(&kc, cache_n * 2));
    CK(cudaMalloc(&vc, cache_n * 2));
    CK(cudaMalloc(&k8, cache_n));
    CK(cudaMalloc(&v8, cache_n));
    CK(cudaMalloc(&ks, scale_n * 2));
    CK(cudaMalloc(&vs, scale_n * 2));
    CK(cudaMalloc(&qkv, static_cast<size_t>(kMostRows) * kQKV * 4));
    size_t part_bytes = static_cast<size_t>(kMaxRows) * 2 * ms * 16 * 130 * 4;
    if constexpr (kRowSteps) part_bytes = std::max(part_bytes, attn_rows_part(kMostRows));
    CK(cudaMalloc(&part, part_bytes));
    CK(cudaMalloc(&out, static_cast<size_t>(kMostRows) * kQDim * 4));
    CK(cudaMalloc(&pos, sizeof(int)));
    cudaStream_t s;
    CK(cudaStreamCreate(&s));

    std::vector<uint16_t> hk(cache_n), hv(cache_n), hks(scale_n), hvs(scale_n);
    std::vector<uint8_t> hk8(cache_n), hv8(cache_n);
    std::vector<float> row(kKVDim);
    Rng rng{0x9e3779b97f4a7c15ull};
    struct Case { int pos, rows; double qs; };
    const Case cases[] = {{0, 1, 1}, {1, 1, 1}, {14, 1, 1}, {15, 1, 6}, {16, 2, 1}, {63, 1, 1}, {64, 1, 6},
                          {255, 1, 1}, {256, 1, 1}, {257, 3, 6}, {1000, 8, 1}, {1000, 8, 6}, {4095, 1, 1},
                          {4100, 5, 6}, {0, 8, 1}, {9, 7, 6}, {65000, 8, 1}, {69992, 8, 6},
                          {0, 64, 1}, {1, 9, 6}, {63, 16, 1}, {250, 17, 6}, {1000, 64, 6}, {4090, 33, 1}, {12000, 24, 6},
                          {69991, 9, 1}, {0, 128, 6}, {63, 97, 1}, {5000, 128, 1}};
    int failed = 0;
    for (const bool kv8 : {false, true})
    for (const Case& c : cases) {
        if (c.rows > kMostRows) continue;
        const int n = c.pos + c.rows;   // positions written after the append
        // cache rows before pos random, the rest NaN (the append fills pos .. pos + rows - 1 from qkv)
        for (size_t i = 0; i < cache_n; ++i) hk[i] = hv[i] = 0x7e00;
        std::fill(hk8.begin(), hk8.end(), uint8_t{0xff});
        std::fill(hv8.begin(), hv8.end(), uint8_t{0xff});
        std::fill(hks.begin(), hks.end(), uint16_t{0x7e00});
        std::fill(hvs.begin(), hvs.end(), uint16_t{0x7e00});
        // kv8: rows of K and V as the model makes them, scaled per position and channel so that groups differ
        auto put = [&](int p, const float* kx, const float* vx) {
            if (kv8) {
                kv8_row(kx, &hk8[static_cast<size_t>(p) * kKVDim], &hks[static_cast<size_t>(p) * 4], &hk[static_cast<size_t>(p) * kKVDim]);
                kv8_row(vx, &hv8[static_cast<size_t>(p) * kKVDim], &hvs[static_cast<size_t>(p) * 4], &hv[static_cast<size_t>(p) * kKVDim]);
            } else {
                for (int i = 0; i < kKVDim; ++i) {
                    hk[static_cast<size_t>(p) * kKVDim + i] = h_bits(kx[i]);
                    hv[static_cast<size_t>(p) * kKVDim + i] = h_bits(vx[i]);
                }
            }
        };
        std::vector<float> kx(kKVDim), vx(kKVDim);
        for (int p = 0; p < c.pos; ++p) {
            const double sk = kv8 ? std::exp2(static_cast<int>(rng.next() % 9) - 4) : 1.0;
            for (int i = 0; i < kKVDim; ++i) {
                kx[i] = static_cast<float>(sk * rng.gauss() * (kv8 && i % 37 == 0 ? 8.0 : 1.0));
                vx[i] = static_cast<float>(rng.gauss());
            }
            put(p, kx.data(), vx.data());
        }
        std::vector<float> hq(static_cast<size_t>(c.rows) * kQKV);
        for (int r = 0; r < c.rows; ++r) {
            float* q = hq.data() + static_cast<size_t>(r) * kQKV;
            for (int i = 0; i < kQDim; ++i) q[i] = static_cast<float>(c.qs * rng.gauss());
            for (int i = 0; i < 2 * kKVDim; ++i) q[kQDim + i] = static_cast<float>(rng.gauss());
            put(c.pos + r, q + kQDim, q + kQDim + kKVDim);   // what the append stores
        }
        // the device cache gets NaN at pos.. so that the append's writes are what the kernel reads
        std::vector<uint16_t> dk(hk), dv(hv), dks(hks), dvs(hvs);
        std::vector<uint8_t> dk8(hk8), dv8(hv8);
        for (size_t i = static_cast<size_t>(c.pos) * kKVDim; i < static_cast<size_t>(n) * kKVDim; ++i) {
            dk[i] = dv[i] = 0x7e00;
            dk8[i] = dv8[i] = 0xff;
        }
        for (size_t i = static_cast<size_t>(c.pos) * 4; i < static_cast<size_t>(n) * 4; ++i) dks[i] = dvs[i] = 0x7e00;
        KvLayer kvl;
        if (kv8) {
            CK(cudaMemcpy(k8, dk8.data(), cache_n, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(v8, dv8.data(), cache_n, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ks, dks.data(), scale_n * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(vs, dvs.data(), scale_n * 2, cudaMemcpyHostToDevice));
            kvl.k8 = k8;
            kvl.v8 = v8;
            kvl.ks = ks;
            kvl.vs = vs;
        } else {
            CK(cudaMemcpy(kc, dk.data(), cache_n * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(vc, dv.data(), cache_n * 2, cudaMemcpyHostToDevice));
            kvl.k = kc;
            kvl.v = vc;
        }
        CK(cudaMemcpy(qkv, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(pos, &c.pos, sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemset(out, 0xff, static_cast<size_t>(kMostRows) * kQDim * 4));
        if (c.rows <= kMaxRows) attn_step(qkv, kvl, pos, kMaxCtx, part, out, s, c.rows);
        else if constexpr (kRowSteps) attn_rows(qkv, kvl, pos, c.rows, part, out, s);
        CK(cudaStreamSynchronize(s));
        CK(cudaGetLastError());
        bool codes_ok = true;   // kv8: the append's codes and scales against the CPU's
        if (kv8) {
            const size_t a = static_cast<size_t>(c.pos) * kKVDim, b = static_cast<size_t>(c.rows) * kKVDim;
            std::vector<uint8_t> g8(b);
            std::vector<uint16_t> gs(static_cast<size_t>(c.rows) * 4);
            CK(cudaMemcpy(g8.data(), k8 + a, b, cudaMemcpyDeviceToHost));
            codes_ok &= std::memcmp(g8.data(), &hk8[a], b) == 0;
            CK(cudaMemcpy(g8.data(), v8 + a, b, cudaMemcpyDeviceToHost));
            codes_ok &= std::memcmp(g8.data(), &hv8[a], b) == 0;
            CK(cudaMemcpy(gs.data(), ks + c.pos * 4, gs.size() * 2, cudaMemcpyDeviceToHost));
            codes_ok &= std::memcmp(gs.data(), &hks[static_cast<size_t>(c.pos) * 4], gs.size() * 2) == 0;
            CK(cudaMemcpy(gs.data(), vs + c.pos * 4, gs.size() * 2, cudaMemcpyDeviceToHost));
            codes_ok &= std::memcmp(gs.data(), &hvs[static_cast<size_t>(c.pos) * 4], gs.size() * 2) == 0;
        }
        std::vector<float> got(static_cast<size_t>(c.rows) * kQDim);
        CK(cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost));

        // reference: row r at position pos + r sees keys 0 .. pos + r
        double worst = 0.0, max_err = 0.0;
        bool nan = false;
        std::mutex mu;
        std::atomic<int> next{0};
        auto work = [&] {   // one head of one row at a time, on every core
            std::vector<double> sc;
            double w = 0.0, m = 0.0;
            bool bad = false;
            for (int job; (job = next.fetch_add(1)) < c.rows * kQHeads;) {
                const int r = job / kQHeads, h = job % kQHeads, len = c.pos + r + 1, g = h / kGqa;
                sc.resize(static_cast<size_t>(len));
                const float* q = hq.data() + static_cast<size_t>(r) * kQKV + static_cast<size_t>(h) * kHeadDim;
                double mx = -1e300;
                for (int j = 0; j < len; ++j) {
                    const uint16_t* k = hk.data() + static_cast<size_t>(j) * kKVDim + g * kHeadDim;
                    double d = 0.0;
                    for (int i = 0; i < kHeadDim; ++i) d += static_cast<double>(q[i]) * h_val(k[i]);
                    sc[static_cast<size_t>(j)] = d / std::sqrt(static_cast<double>(kHeadDim));
                    mx = std::max(mx, sc[static_cast<size_t>(j)]);
                }
                double sum = 0.0;
                double o[kHeadDim] = {};
                for (int j = 0; j < len; ++j) {
                    const double e = std::exp(sc[static_cast<size_t>(j)] - mx);
                    sum += e;
                    const uint16_t* v = hv.data() + static_cast<size_t>(j) * kKVDim + g * kHeadDim;
                    for (int i = 0; i < kHeadDim; ++i) o[i] += e * h_val(v[i]);
                }
                for (int i = 0; i < kHeadDim; ++i) {
                    const double ref = o[i] / sum;
                    const double gv = got[static_cast<size_t>(r) * kQDim + h * kHeadDim + i];
                    if (!std::isfinite(gv)) bad = true;
                    const double err = std::fabs(gv - ref);
                    m = std::max(m, err);
                    w = std::max(w, err / (kAtol + kRtol * std::fabs(ref)));
                }
            }
            std::lock_guard lk(mu);
            worst = std::max(worst, w), max_err = std::max(max_err, m), nan |= bad;
        };
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < std::max(1u, std::thread::hardware_concurrency()); ++t) pool.emplace_back(work);
        for (auto& t : pool) t.join();
        const bool ok = !nan && worst <= 1.0 && codes_ok;
        failed += ok ? 0 : 1;
        std::printf("%s  %s pos %5d rows %d q~N(0,%2.0f): max |err| %.2e, worst %.2f of the bound%s%s\n", ok ? "PASS" : "FAIL",
                    kv8 ? "kv8 " : "fp16", c.pos, c.rows, c.qs * c.qs, max_err, worst, nan ? ", NaN or unwritten output" : "",
                    codes_ok ? "" : ", appended codes differ from the CPU's");
    }
    std::printf("%s (%d failed)\n", failed ? "FAIL" : "PASS", failed);
    return failed ? 1 : 0;
}
