// fattn_tests - src/nh/fattn against a CPU reference in double: the KV append (bit-exact, nothing written past the
// chunk), causal attention of fresh prompts and of chunks after a filled cache, chunks that are not a multiple of the
// 8-row block, single rows on and beside tile edges, key splits, flat (q ~ N(0,1)) and peaked (q ~ N(0,36)) softmax,
// for attn_prefill (FP32 sums), attn_prefill_pv16 (FP16 sums of P V, twice the tolerance) and attn_prefill_k8 (K as
// kv8 codes, Q K in int32; against the reference on the decoded K, pv16's tolerance); on the N1X attn_prefill_e4 with
// v4_decode_rows (against the reference on decoded K and V, a wide tolerance a value and 6 % RMS). Unwritten cache rows
// hold NaN, so a read past the chunk shows. kv8 (src/nh/kv8.cuh): kv8_append_rows' codes, scales and decoded rows
// and kv8_decode_rows' rows bit-equal to a CPU quantiser of the same form, nothing written past the chunk. Prints
// every case; exits 0 when all pass.
#include "src/nh/fattn/fattn.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::printf("%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));                 \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

namespace {

constexpr int kQ = 4096, kKV = 256, kLdq = 4608, kHeads = 32, kDim = 128, kGqa = 16;
constexpr int kLdo = 4104;          // padded: a write past column 4095 shows
constexpr int kMaxCtx = 70000;
constexpr int kMaxN = 8192;
// |err| <= atol + rtol |ref|: fp16 output rounding is 4.9e-4 |ref|, P in fp16 adds about as much; FP16 sums of P V
// (attn_prefill_pv16) double the error.
#ifdef NIBBLER_N1X
// attn_prefill_e4 rounds Q to 8 bits and P and V to e4m3 (3 bits after the point): V ~ N(0,1), so an output of a
// peaked softmax can be off by a sixteenth of a value of 3-4 and, with q ~ N(0,36), by the scores' own rounding.
constexpr int kVariants = 4;
constexpr double kAtol[kVariants] = {1e-3, 2e-3, 2e-3, 2.5e-1}, kRtol[kVariants] = {2e-3, 4e-3, 4e-3, 1e-1};
constexpr const char* kName[kVariants] = {"f32", "pv16", "k8", "e4"};
#else
constexpr int kVariants = 3;
constexpr double kAtol[kVariants] = {1e-3, 2e-3, 2e-3}, kRtol[kVariants] = {2e-3, 4e-3, 4e-3};
constexpr const char* kName[kVariants] = {"f32", "pv16", "k8"};
#endif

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
float h_float(uint16_t b) {
    __half h;
    std::memcpy(static_cast<void*>(&h), &b, 2);
    return __half2float(h);
}

template <class F>
void parallel_for(int n, F f) {
    const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    std::atomic<int> next{0};
    std::vector<std::thread> ts;
    for (int i = 0; i < nt; ++i)
        ts.emplace_back([&] {
            for (int k = next++; k < n; k = next++) f(k);
        });
    for (auto& t : ts) t.join();
}

struct Case {
    int p0, n;
    float qscale;
    int sample;   // rows checked against the reference; 0: all
    const char* what;
};

struct Dev {
    __half *qkv, *kc, *vc, *out;
    void* scratch;
};

struct Stat {
    double max_abs = 0, max_rel = 0, worst = 0;   // worst: max |err| / tolerance
    double e2 = 0, r2 = 0;                        // sums of squares: the RMS error
    long bad = 0;
    void add(double ref, double got, int v) {
        const double err = std::fabs(got - ref), tol = kAtol[v] + kRtol[v] * std::fabs(ref);
        if (!(err <= tol)) ++bad;   // NaN counts as bad
        max_abs = std::max(max_abs, std::isnan(err) ? 1e30 : err);
        if (std::fabs(ref) >= 0.1) max_rel = std::max(max_rel, std::isnan(err) ? 1e30 : err / std::fabs(ref));
        worst = std::max(worst, std::isnan(err) ? 1e30 : err / tol);
        e2 += err * err, r2 += ref * ref;
    }
    void merge(const Stat& o) {
        max_abs = std::max(max_abs, o.max_abs);
        max_rel = std::max(max_rel, o.max_rel);
        worst = std::max(worst, o.worst);
        e2 += o.e2, r2 += o.r2;
        bad += o.bad;
    }
};

// kv8 on the CPU (kv8.cuh): the smallest e with amax <= 127 2^e in -24..9, codes rint(x 2^-e) + 128
int kv8_exp(float amax) {
    if (!(amax > 0.0f)) return -24;
    int big;
    (void)std::frexp(amax, &big);
    int e = big - 7;
    if (amax > std::ldexp(127.0f, e)) ++e;
    return std::clamp(e, -24, 9);
}
// one position's 256 values of K or V: codes, scales [4], decoded FP16 bits
void kv8_row(const float* x, uint8_t* codes, uint16_t* scales, uint16_t* dec) {
    for (int g = 0; g < 4; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) amax = std::fmax(amax, std::fabs(x[g * 64 + i]));
        const int e = kv8_exp(amax);
        scales[g] = static_cast<uint16_t>(e >= -14 ? (e + 15) << 10 : 1 << (e + 24));
        for (int i = 0; i < 64; ++i) {
            const int c = static_cast<int>(std::fmin(std::fmax(std::nearbyint(std::ldexp(x[g * 64 + i], -e)), -127.0f), 127.0f));
            codes[g * 64 + i] = static_cast<uint8_t>(c + 128);
            dec[g * 64 + i] = h_bits(std::ldexp(static_cast<float>(c), e));
        }
    }
}

struct Dev8 {
    uint8_t *k8, *v8;
    uint16_t *ks, *vs;
    uint8_t* v4;   // attn_prefill_e4's V
    float* v4s;
};

// Returns the number of failed checks (0..3: one per entry point).
int run_case(const Case& c, const Dev& d, const Dev8& d8, uint64_t seed) {
    Rng rng{seed};
    const int ctx = c.p0 + c.n;
    // host values: cache rows 0..ctx-1 (the chunk's as appended from qkv), qkv rows
    std::vector<uint16_t> kh(static_cast<size_t>(ctx) * kKV), vh(kh.size()), qkv(static_cast<size_t>(c.n) * kLdq);
    for (size_t i = 0; i < static_cast<size_t>(c.p0) * kKV; ++i) {
        kh[i] = h_bits(static_cast<float>(rng.gauss()));
        vh[i] = h_bits(static_cast<float>(rng.gauss()));
    }
    for (int t = 0; t < c.n; ++t) {
        uint16_t* r = qkv.data() + static_cast<size_t>(t) * kLdq;
        for (int i = 0; i < kQ; ++i) r[i] = h_bits(static_cast<float>(rng.gauss() * c.qscale));
        for (int i = kQ; i < kLdq; ++i) r[i] = h_bits(static_cast<float>(rng.gauss()));
        std::memcpy(kh.data() + static_cast<size_t>(c.p0 + t) * kKV, r + kQ, kKV * 2);
        std::memcpy(vh.data() + static_cast<size_t>(c.p0 + t) * kKV, r + kQ + kKV, kKV * 2);
    }

    // device: caches all NaN (0xFFFF), the prefix written, then the chunk appended and attended by both entry points
    const size_t cache_bytes = static_cast<size_t>(kMaxCtx) * kKV * 2, out_bytes = static_cast<size_t>(kMaxN) * kLdo * 2;
    CK(cudaMemset(d.kc, 0xFF, cache_bytes));
    CK(cudaMemset(d.vc, 0xFF, cache_bytes));
    CK(cudaMemcpy(d.kc, kh.data(), static_cast<size_t>(c.p0) * kKV * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.vc, vh.data(), static_cast<size_t>(c.p0) * kKV * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.qkv, qkv.data(), qkv.size() * 2, cudaMemcpyHostToDevice));
    fp4::nh::kv_append_rows(d.qkv, kLdq, c.n, c.p0, d.kc, d.vc, nullptr);
    // k8: every K row as kv8 codes and scales (the rows past ctx all 0xFF: a NaN scale if read)
    std::vector<uint8_t> k8(static_cast<size_t>(ctx) * kKV);
    std::vector<uint16_t> k8s(static_cast<size_t>(ctx) * 4), kdec(k8.size());
    std::vector<uint8_t> v8(k8.size());   // V the same way (attn_prefill_e4)
    std::vector<uint16_t> v8s(k8s.size()), vdec(k8.size());
    {
        std::vector<float> row(kKV);
        for (int p = 0; p < ctx; ++p) {
            for (int i = 0; i < kKV; ++i) row[i] = h_float(kh[static_cast<size_t>(p) * kKV + i]);
            kv8_row(row.data(), &k8[static_cast<size_t>(p) * kKV], &k8s[static_cast<size_t>(p) * 4], &kdec[static_cast<size_t>(p) * kKV]);
            for (int i = 0; i < kKV; ++i) row[i] = h_float(vh[static_cast<size_t>(p) * kKV + i]);
            kv8_row(row.data(), &v8[static_cast<size_t>(p) * kKV], &v8s[static_cast<size_t>(p) * 4], &vdec[static_cast<size_t>(p) * kKV]);
        }
    }
    CK(cudaMemset(d8.k8, 0xFF, static_cast<size_t>(kMaxCtx) * kKV));
    CK(cudaMemset(d8.ks, 0xFF, static_cast<size_t>(kMaxCtx) * 8));
    CK(cudaMemcpy(d8.k8, k8.data(), k8.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d8.ks, k8s.data(), k8s.size() * 2, cudaMemcpyHostToDevice));
#ifdef NIBBLER_N1X
    CK(cudaMemset(d8.v8, 0xFF, static_cast<size_t>(kMaxCtx) * kKV));
    CK(cudaMemset(d8.vs, 0xFF, static_cast<size_t>(kMaxCtx) * 8));
    CK(cudaMemcpy(d8.v8, v8.data(), v8.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d8.vs, v8s.data(), v8s.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemset(d8.v4, 0xFF, fp4::nh::v4_bytes(kMaxCtx)));   // NaNs: a place left out shows
    fp4::nh::v4_decode_rows(d8.v8, d8.vs, 0, c.p0, d8.v4, d8.v4s, nullptr);   // the prefix, then the chunk
    fp4::nh::v4_decode_rows(d8.v8, d8.vs, c.p0, ctx, d8.v4, d8.v4s, nullptr);
#endif
    std::vector<uint16_t> og[kVariants];
    for (int v = 0; v < kVariants; ++v) {
        CK(cudaMemset(d.out, 0xFF, out_bytes));
        if (v == 0)
            fp4::nh::attn_prefill(d.qkv, kLdq, d.kc, d.vc, c.p0, c.n, d.out, kLdo, d.scratch, nullptr);
        else if (v == 1)
            fp4::nh::attn_prefill_pv16(d.qkv, kLdq, d.kc, d.vc, c.p0, c.n, d.out, kLdo, d.scratch, nullptr);
        else if (v == 2)
            fp4::nh::attn_prefill_k8(d.qkv, kLdq, d8.k8, d8.ks, d.vc, c.p0, c.n, d.out, kLdo, d.scratch, nullptr);
#ifdef NIBBLER_N1X
        else
            fp4::nh::attn_prefill_e4(d.qkv, kLdq, d8.k8, d8.ks, d8.v4, d8.v4s, c.p0, c.n, d.out, kLdo, d.scratch, nullptr);
#endif
        CK(cudaGetLastError());
        og[v].resize(static_cast<size_t>(c.n) * kLdo);
        CK(cudaMemcpy(og[v].data(), d.out, og[v].size() * 2, cudaMemcpyDeviceToHost));
    }

    // the append: the caches equal kh / vh up to ctx, row ctx untouched
    std::vector<uint16_t> kg(static_cast<size_t>(ctx + 1) * kKV), vg(kg.size());
    CK(cudaMemcpy(kg.data(), d.kc, kg.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(vg.data(), d.vc, vg.size() * 2, cudaMemcpyDeviceToHost));
    bool append_ok = std::memcmp(kg.data(), kh.data(), kh.size() * 2) == 0 &&
                     std::memcmp(vg.data(), vh.data(), vh.size() * 2) == 0;
    for (int i = 0; i < kKV; ++i)
        append_ok = append_ok && kg[static_cast<size_t>(ctx) * kKV + i] == 0xFFFF && vg[static_cast<size_t>(ctx) * kKV + i] == 0xFFFF;
    bool pad_ok[kVariants];
    std::fill(pad_ok, pad_ok + kVariants, true);
    for (int v = 0; v < kVariants; ++v)
        for (int t = 0; t < c.n; ++t)
            for (int i = kQ; i < kLdo; ++i) pad_ok[v] = pad_ok[v] && og[v][static_cast<size_t>(t) * kLdo + i] == 0xFFFF;

    // rows to check: all, or the edges (first, last, block and tile boundaries) and random ones
    std::vector<int> rows;
    if (c.sample == 0 || c.sample >= c.n) {
        for (int t = 0; t < c.n; ++t) rows.push_back(t);
    } else {
        for (int t : {0, 1, 7, 8, 63, 64, c.n / 2, c.n - 9, c.n - 8, c.n - 2, c.n - 1})
            if (t >= 0 && t < c.n) rows.push_back(t);
        while (static_cast<int>(rows.size()) < c.sample) rows.push_back(static_cast<int>(rng.next() % c.n));
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    }

    std::vector<float> kf(kh.size()), vf(vh.size()), kdf(kh.size()), vdf(vh.size());
    for (size_t i = 0; i < kh.size(); ++i) {
        kf[i] = h_float(kh[i]);
        vf[i] = h_float(vh[i]);
        kdf[i] = h_float(kdec[i]);
        vdf[i] = h_float(vdec[i]);
    }
    std::vector<Stat> st[kVariants];
    for (auto& x : st) x.resize(rows.size());
    parallel_for(static_cast<int>(rows.size()), [&](int ri) {
        const int t = rows[ri], pos = c.p0 + t;
        std::vector<double> s(static_cast<size_t>(pos) + 1), o(kDim), od(kDim);   // od: with the decoded V (e4)
        std::vector<float> q(kDim);
        for (int h = 0; h < kHeads; ++h)
          for (int kv = 0; kv < 2; ++kv) {   // 0: the FP16 K (f32, pv16), 1: the decoded kv8 K (k8)
            const int g = h / kGqa;
            for (int dd = 0; dd < kDim; ++dd) q[dd] = h_float(qkv[static_cast<size_t>(t) * kLdq + h * kDim + dd]);
            double mx = -1e300;
            for (int j = 0; j <= pos; ++j) {
                // a product of two fp16 values is exact in float; four sums in double for speed
                const float* kr = (kv ? kdf : kf).data() + static_cast<size_t>(j) * kKV + g * kDim;
                double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                for (int dd = 0; dd < kDim; dd += 4) {
                    a0 += q[dd] * kr[dd];
                    a1 += q[dd + 1] * kr[dd + 1];
                    a2 += q[dd + 2] * kr[dd + 2];
                    a3 += q[dd + 3] * kr[dd + 3];
                }
                s[j] = ((a0 + a1) + (a2 + a3)) / std::sqrt(128.0);
                mx = std::max(mx, s[j]);
            }
            double l = 0;
            std::fill(o.begin(), o.end(), 0.0);
            std::fill(od.begin(), od.end(), 0.0);
            const bool e4 = kv && kVariants > 3;
            for (int j = 0; j <= pos; ++j) {
                const double e = std::exp(s[j] - mx);
                l += e;
                const float* vr = vf.data() + static_cast<size_t>(j) * kKV + g * kDim;
                for (int dd = 0; dd < kDim; ++dd) o[dd] += e * vr[dd];
                const float* vdr = vdf.data() + static_cast<size_t>(j) * kKV + g * kDim;
                for (int dd = 0; e4 && dd < kDim; ++dd) od[dd] += e * vdr[dd];
            }
            for (int dd = 0; dd < kDim; ++dd)
                for (int v = kv ? 2 : 0; v < (kv ? kVariants : 2); ++v)
                    st[v][ri].add((v == 3 ? od : o)[dd] / l, h_float(og[v][static_cast<size_t>(t) * kLdo + h * kDim + dd]), v);
          }
    });
    int failed = 0;
    for (int v = 0; v < kVariants; ++v) {
        Stat all;
        for (const Stat& x : st[v]) all.merge(x);
        const double rms = std::sqrt(all.e2 / std::max(all.r2, 1e-300));
        const bool ok = append_ok && pad_ok[v] && all.bad == 0 && (v < 3 || rms < 0.06);
        failed += ok ? 0 : 1;
        std::printf("%-4s p0 %6d  n %5d  q*%-3g rows %5zu  max abs %.2e  max rel %.2e  RMS %.1e  worst/tol %.2f  append %s  pad %s"
                    "  %s  (%s)\n",
                    kName[v], c.p0, c.n, static_cast<double>(c.qscale), rows.size(), all.max_abs, all.max_rel, rms, all.worst,
                    append_ok ? "ok" : "BAD", pad_ok[v] ? "ok" : "BAD", ok ? "PASS" : "FAIL", c.what);
        if (all.bad)
            std::printf("     %ld of %zu values outside |err| <= %.0e + %.0e |ref|\n", all.bad, rows.size() * kQ, kAtol[v],
                        kRtol[v]);
    }
    return failed;
}

// kv8: a prefix of p0 positions (CPU codes), the chunk of n rows appended on the GPU, then all decoded again.
int kv8_case(int p0, int n, const Dev& d, const Dev8& d8, uint64_t seed) {
    Rng rng{seed};
    const int ctx = p0 + n;
    const size_t cn = static_cast<size_t>(ctx) * kKV, sn = static_cast<size_t>(ctx) * 4;
    std::vector<uint8_t> k8(cn), v8(cn);
    std::vector<uint16_t> ks(sn), vs(sn), kd(cn), vd(cn), qkv(static_cast<size_t>(n) * kLdq);
    std::vector<float> kx(kKV), vx(kKV);
    for (int p = 0; p < ctx; ++p) {
        const double sc = std::exp2(static_cast<int>(rng.next() % 13) - 6);   // groups of many magnitudes
        for (int i = 0; i < kKV; ++i) {
            kx[i] = h_float(h_bits(static_cast<float>(sc * rng.gauss() * (i % 29 == 0 ? 16.0 : 1.0))));
            vx[i] = h_float(h_bits(static_cast<float>(rng.gauss() * (p % 7 == 0 ? 1e-6 : 1.0))));
        }
        if (p == 3) std::fill(vx.begin(), vx.begin() + 64, 0.0f);   // an all-zero group
        const size_t at = static_cast<size_t>(p) * kKV;
        kv8_row(kx.data(), &k8[at], &ks[static_cast<size_t>(p) * 4], &kd[at]);
        kv8_row(vx.data(), &v8[at], &vs[static_cast<size_t>(p) * 4], &vd[at]);
        if (p >= p0) {
            uint16_t* r = qkv.data() + static_cast<size_t>(p - p0) * kLdq;
            for (int i = 0; i < kKV; ++i) {
                r[kQ + i] = h_bits(kx[i]);
                r[kQ + kKV + i] = h_bits(vx[i]);
            }
        }
    }
    const size_t cache_all = static_cast<size_t>(kMaxCtx) * kKV;
    CK(cudaMemset(d8.k8, 0xFF, cache_all));
    CK(cudaMemset(d8.v8, 0xFF, cache_all));
    CK(cudaMemset(d8.ks, 0xFF, static_cast<size_t>(kMaxCtx) * 8));
    CK(cudaMemset(d8.vs, 0xFF, static_cast<size_t>(kMaxCtx) * 8));
    CK(cudaMemset(d.kc, 0xFF, cache_all * 2));
    CK(cudaMemset(d.vc, 0xFF, cache_all * 2));
    const size_t pn = static_cast<size_t>(p0) * kKV;
    CK(cudaMemcpy(d8.k8, k8.data(), pn, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d8.v8, v8.data(), pn, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d8.ks, ks.data(), static_cast<size_t>(p0) * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d8.vs, vs.data(), static_cast<size_t>(p0) * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.qkv, qkv.data(), qkv.size() * 2, cudaMemcpyHostToDevice));
    fp4::nh::kv8_append_rows(d.qkv, kLdq, n, p0, d8.k8, d8.v8, d8.ks, d8.vs, d.kc, d.vc, nullptr);
    CK(cudaGetLastError());
    auto get = [](const void* src, size_t bytes) {
        std::vector<uint8_t> v(bytes);
        CK(cudaMemcpy(v.data(), src, bytes, cudaMemcpyDeviceToHost));
        return v;
    };
    // codes and scales of 0..ctx (row ctx untouched), the decoded chunk rows
    const auto gk8 = get(d8.k8, cn + kKV), gv8 = get(d8.v8, cn + kKV);
    const auto gks = get(d8.ks, sn * 2 + 8), gvs = get(d8.vs, sn * 2 + 8);
    bool codes = std::memcmp(gk8.data(), k8.data(), cn) == 0 && std::memcmp(gv8.data(), v8.data(), cn) == 0 &&
                 std::memcmp(gks.data(), ks.data(), sn * 2) == 0 && std::memcmp(gvs.data(), vs.data(), sn * 2) == 0;
    for (int i = 0; i < kKV; ++i) codes = codes && gk8[cn + i] == 0xFF && gv8[cn + i] == 0xFF;
    for (int i = 0; i < 8; ++i) codes = codes && gks[sn * 2 + i] == 0xFF && gvs[sn * 2 + i] == 0xFF;
    const auto gtk = get(d.kc + pn, static_cast<size_t>(n) * kKV * 2), gtv = get(d.vc + pn, static_cast<size_t>(n) * kKV * 2);
    const bool dec_append = std::memcmp(gtk.data(), &kd[pn], gtk.size()) == 0 && std::memcmp(gtv.data(), &vd[pn], gtv.size()) == 0;
    // all positions decoded from the codes
    CK(cudaMemset(d.kc, 0xFF, cache_all * 2));
    CK(cudaMemset(d.vc, 0xFF, cache_all * 2));
    fp4::nh::kv8_decode_rows(d8.k8, d8.v8, d8.ks, d8.vs, 0, ctx, d.kc, d.vc, nullptr);
    CK(cudaGetLastError());
    const auto ak = get(d.kc, (cn + kKV) * 2), av = get(d.vc, (cn + kKV) * 2);
    bool dec_all = std::memcmp(ak.data(), kd.data(), cn * 2) == 0 && std::memcmp(av.data(), vd.data(), cn * 2) == 0;
    for (size_t i = cn * 2; i < (cn + kKV) * 2; ++i) dec_all = dec_all && ak[i] == 0xFF && av[i] == 0xFF;
    const bool ok = codes && dec_append && dec_all;
    std::printf("kv8  p0 %6d  n %5d  codes and scales %s  appended rows decoded %s  decode of all %s  %s\n", p0, n,
                codes ? "equal" : "DIFFER", dec_append ? "equal" : "DIFFER", dec_all ? "equal" : "DIFFER", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // every line out at once, also when gpu.ps1 stops the run
    std::printf("fattn_tests: kv_append_rows + attn_prefill (f32) / attn_prefill_pv16 / attn_prefill_k8 against a double\n"
                "reference, |err| <= %.0e + %.0e |ref| (f32), %.0e + %.0e |ref| (pv16, k8)\n",
                kAtol[0], kRtol[0], kAtol[1], kRtol[1]);
    Dev d{};
    const size_t scratch = fp4::nh::attn_prefill_scratch(kMaxN, kMaxCtx);
    std::printf("scratch for n <= %d, context <= %d: %.2f MB\n", kMaxN, kMaxCtx, scratch / 1e6);
    CK(cudaMalloc(&d.qkv, static_cast<size_t>(kMaxN) * kLdq * 2));
    CK(cudaMalloc(&d.kc, static_cast<size_t>(kMaxCtx) * kKV * 2));
    CK(cudaMalloc(&d.vc, static_cast<size_t>(kMaxCtx) * kKV * 2));
    CK(cudaMalloc(&d.out, static_cast<size_t>(kMaxN) * kLdo * 2));
    if (scratch) CK(cudaMalloc(&d.scratch, scratch));
    Dev8 d8{};
    CK(cudaMalloc(&d8.k8, static_cast<size_t>(kMaxCtx) * kKV));
    CK(cudaMalloc(&d8.v8, static_cast<size_t>(kMaxCtx) * kKV));
    CK(cudaMalloc(&d8.ks, static_cast<size_t>(kMaxCtx) * 8));
    CK(cudaMalloc(&d8.vs, static_cast<size_t>(kMaxCtx) * 8));
#ifdef NIBBLER_N1X
    CK(cudaMalloc(&d8.v4, fp4::nh::v4_bytes(kMaxCtx)));
    CK(cudaMalloc(&d8.v4s, fp4::nh::v4_scales(kMaxCtx) * 4));
#endif

    const Case cases[] = {
        {0, 1, 1, 0, "one row, fresh prompt"},
        {0, 7, 1, 0, "one partial row block"},
        {0, 100, 1, 0, "fresh, n % 8 = 4"},
        {0, 100, 6, 0, "fresh, peaked"},
        {37, 77, 1, 0, "after 37"},
        {63, 2, 6, 0, "rows on both sides of a tile edge"},
        {64, 64, 1, 0, "chunk starts on a tile edge"},
        {0, 513, 6, 0, "fresh, 513 rows, peaked"},
        {4095, 1, 6, 0, "one row, last key of a tile"},
        {4096, 1, 6, 0, "one row, first key of a tile (split)"},
        {5000, 1, 1, 0, "one row after 5000 (split)"},
        {12345, 300, 6, 24, "300 rows after 12345 (split)"},
        {0, 1000, 1, 0, "fresh, 1000 rows: rows with no key in a key range their block reads (split)"},
        {1000, 1000, 6, 48, "1000 rows after 1000"},
        {3000, 2049, 1, 48, "2049 rows after 3000"},
        {30000, 561, 1, 16, "561 rows after 30000 (split)"},
        {65000, 64, 6, 12, "64 rows after 65000 (split)"},
        {0, 8192, 6, 48, "fresh 8192 rows, peaked"},
    };
    int failed = 0;
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    for (const Case& c : cases) {
        failed += run_case(c, d, d8, seed);
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
    }
    const int kv8_cases[][2] = {{0, 1}, {0, 100}, {37, 77}, {4096, 513}, {65000, 64}};
    for (const auto& kc : kv8_cases) {
        failed += kv8_case(kc[0], kc[1], d, d8, seed);
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
    }
    CK(cudaFree(d8.k8));
    CK(cudaFree(d8.v8));
    CK(cudaFree(d8.ks));
    CK(cudaFree(d8.vs));
    if (d8.v4) CK(cudaFree(d8.v4));
    if (d8.v4s) CK(cudaFree(d8.v4s));
    CK(cudaFree(d.qkv));
    CK(cudaFree(d.kc));
    CK(cudaFree(d.vc));
    CK(cudaFree(d.out));
    if (d.scratch) CK(cudaFree(d.scratch));
    std::printf("%s: %d of %zu checks failed\n", failed ? "FAIL" : "PASS", failed, kVariants * std::size(cases) + std::size(kv8_cases));
    return failed ? 1 : 0;
}
