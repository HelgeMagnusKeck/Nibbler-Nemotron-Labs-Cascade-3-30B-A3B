// ssd_tests.cu - the chunked scan (mamba_ssd_rows, tensor cores, FP16 operands) against the row scan
// (mamba_scan_rows_dt, the decode kernel's FP32 update) on random inputs of the model's shape: the outputs y and the
// final states, as RMS and worst error relative to the reference's RMS and largest value, for chunk lengths that are
// and are not multiples of the 32-row chunk, and twice in a row (the state carried into the second call); the same for
// the fp16 form (xbc in fp16, y written back in fp16) against the same reference. Also times all three at 1024 rows.
// On the N1X the scan with x's convolution inside (mamba_conv_ssd_rows) against convolution and scan one after the
// other: the same bits.
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <random>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "src/nh/kernels.h"
#include "src/nh/nh.h"
#include "src/nh/prefill.h"

using namespace fp4::nh;

namespace {

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

struct Err {
    double rms = 0, worst = 0;
};
Err compare(const std::vector<float>& ref, const std::vector<float>& got, const std::vector<size_t>& idx) {
    double se = 0, sr = 0, mr = 0, me = 0;
    for (size_t k : idx) {
        const double e = static_cast<double>(got[k]) - ref[k];
        se += e * e;
        sr += static_cast<double>(ref[k]) * ref[k];
        mr = std::fmax(mr, std::fabs(ref[k]));
        me = std::fmax(me, std::fabs(e));
    }
    return {std::sqrt(se / (sr + 1e-30)), me / (mr + 1e-30)};
}

#ifdef NIBBLER_N1X
// convolution and scan apart and in one, from the same fp16 in_proj rows and states, twice in a row
bool fused(MambaW w, cudaStream_t s, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> cw(static_cast<size_t>(kMConv) * kConvK), cb(kMConv);
    for (auto& v : cw) v = 0.5f * nd(rng);
    for (auto& v : cb) v = 0.1f * nd(rng);
    float *dcw, *dcb;
    CK(cudaMalloc(&dcw, cw.size() * 4));
    CK(cudaMalloc(&dcb, cb.size() * 4));
    CK(cudaMemcpy(dcw, cw.data(), cw.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dcb, cb.data(), cb.size() * 4, cudaMemcpyHostToDevice));
    w.conv_w = dcw, w.conv_b = dcb;
    bool ok = true;
    for (const int n : {8192, 1024, 1000, 333, 32, 17, 2}) {
        const size_t nz = static_cast<size_t>(n) * kMInProj, nx = static_cast<size_t>(n) * kMConv, nc = static_cast<size_t>(kMConv) * 3,
                     ns = static_cast<size_t>(kMInner) * kMState;
        std::vector<__half> z(nz);
        std::vector<float> dt(static_cast<size_t>(n) * kMHeads), c0(nc), s0(ns);
        for (size_t i = 0; i < nz; ++i) z[i] = __float2half_rn(i < (size_t{1} << 23) ? nd(rng) : __half2float(z[i - 7654321]));
        for (auto& v : dt) v = nd(rng);
        for (auto& v : c0) v = nd(rng);
        for (auto& v : s0) v = nd(rng) * 0.1f;
        __half *dz, *dx[2];
        float *ddt, *dc[2], *ds[2];
        CK(cudaMalloc(&dz, nz * 2));
        CK(cudaMalloc(&ddt, dt.size() * 4));
        CK(cudaMemcpy(dz, z.data(), nz * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ddt, dt.data(), dt.size() * 4, cudaMemcpyHostToDevice));
        for (int f = 0; f < 2; ++f) {
            CK(cudaMalloc(&dx[f], nx * 2));
            CK(cudaMalloc(&dc[f], nc * 4));
            CK(cudaMalloc(&ds[f], ns * 4));
            CK(cudaMemcpy(dc[f], c0.data(), nc * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ds[f], s0.data(), ns * 4, cudaMemcpyHostToDevice));
        }
        auto run = [&](int f) {
            if (f) mamba_conv_ssd_rows(w, dz, ddt, kMHeads, n, dc[1], dx[1], ds[1], s);
            else mamba_conv_rows(w, dz, n, dc[0], dx[0], s), mamba_ssd_rows(w, ddt, kMHeads, dx[0], n, ds[0], s);
        };
        for (int call = 0; call < 2; ++call) {
            std::vector<__half> x[2];
            std::vector<float> c[2], st[2];
            for (int f = 0; f < 2; ++f) {
                x[f].resize(nx), c[f].resize(nc), st[f].resize(ns);
                run(f);
                CK(cudaStreamSynchronize(s));
                CK(cudaGetLastError());
                CK(cudaMemcpy(x[f].data(), dx[f], nx * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(c[f].data(), dc[f], nc * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(st[f].data(), ds[f], ns * 4, cudaMemcpyDeviceToHost));
            }
            size_t bad[3] = {}, odd = 0;
            for (size_t i = 0; i < nx; ++i) bad[0] += std::memcmp(&x[0][i], &x[1][i], 2) != 0, odd += !std::isfinite(__half2float(x[0][i]));
            for (size_t i = 0; i < nc; ++i) bad[1] += std::memcmp(&c[0][i], &c[1][i], 4) != 0;
            for (size_t i = 0; i < ns; ++i) bad[2] += std::memcmp(&st[0][i], &st[1][i], 4) != 0;
            const bool good = !bad[0] && !bad[1] && !bad[2] && !odd;
            ok &= good;
            std::printf("%-5s convolution in the scan, rows %4d call %d: %zu of %zu outputs, %zu + %zu states differ, %zu not finite\n",
                        good ? "PASS" : "FAIL", n, call + 1, bad[0], nx, bad[1], bad[2], odd);
        }
        if (n >= 1024) {
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0));
            CK(cudaEventCreate(&e1));
            float best[2] = {1e30f, 1e30f};
            for (int it = 0; it < 10; ++it)
                for (int f = 0; f < 2; ++f) {
                    CK(cudaEventRecord(e0, s));
                    run(f);
                    CK(cudaEventRecord(e1, s));
                    CK(cudaEventSynchronize(e1));
                    float ms;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    best[f] = std::fmin(best[f], ms);
                }
            std::printf("      %d rows: convolution and scan %.1f us, in one %.1f us (x%.2f)\n", n, best[0] * 1e3, best[1] * 1e3, best[0] / best[1]);
        }
        cudaFree(dz), cudaFree(ddt);
        for (int f = 0; f < 2; ++f) cudaFree(dx[f]), cudaFree(dc[f]), cudaFree(ds[f]);
    }
    cudaFree(dcw), cudaFree(dcb);
    return ok;
}
#endif

}  // namespace

int main() {
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> a(kMHeads), d(kMHeads), db(kMHeads);
    for (int h = 0; h < kMHeads; ++h) {
        a[h] = -std::exp(nd(rng) * 0.8f);
        d[h] = 1.0f + 0.3f * nd(rng);
        db[h] = -2.0f + nd(rng);
    }
    float *da, *dd, *ddb;
    CK(cudaMalloc(&da, kMHeads * 4));
    CK(cudaMalloc(&dd, kMHeads * 4));
    CK(cudaMalloc(&ddb, kMHeads * 4));
    CK(cudaMemcpy(da, a.data(), kMHeads * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dd, d.data(), kMHeads * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ddb, db.data(), kMHeads * 4, cudaMemcpyHostToDevice));
    MambaW w{};
    w.a = da;
    w.d = dd;
    w.dt_bias = ddb;
    cudaStream_t s;
    CK(cudaStreamCreate(&s));

    bool ok = true;
    constexpr double kTolRms = 4e-3, kTolWorst = 3e-2;
    const int cases[][2] = {{1024, 1}, {1000, 2}, {17, 1}, {32, 1}, {333, 2}};
    for (const auto& cs : cases) {
        const int n = cs[0], calls = cs[1];
        std::vector<float> xbc(static_cast<size_t>(n) * kMConv), dt(static_cast<size_t>(n) * kMHeads),
            st(static_cast<size_t>(kMInner) * kMState);
        for (int t = 0; t < n; ++t)
            for (int i = 0; i < kMConv; ++i) xbc[static_cast<size_t>(t) * kMConv + i] = nd(rng) * (i < kMInner ? 1.0f : 0.5f);
        for (auto& v : dt) v = nd(rng);
        for (auto& v : st) v = nd(rng) * 0.1f;
        float *x1, *x2, *s1, *s2, *s3, *ddt;
        __half* x3;
        const size_t xb = xbc.size() * 4, sb = st.size() * 4, hb = xbc.size() * 2;
        std::vector<__half> xh(xbc.size()), y3h(xbc.size());
        for (size_t k = 0; k < xbc.size(); ++k) xh[k] = __float2half_rn(xbc[k]);
        CK(cudaMalloc(&x3, hb));
        CK(cudaMalloc(&s3, sb));
        CK(cudaMemcpy(s3, st.data(), sb, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&x1, xb));
        CK(cudaMalloc(&x2, xb));
        CK(cudaMalloc(&s1, sb));
        CK(cudaMalloc(&s2, sb));
        CK(cudaMalloc(&ddt, dt.size() * 4));
        CK(cudaMemcpy(ddt, dt.data(), dt.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(s1, st.data(), sb, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(s2, st.data(), sb, cudaMemcpyHostToDevice));
        std::vector<float> y1(xbc.size()), y2(xbc.size()), y3(xbc.size()), f1(st.size()), f2(st.size()), f3(st.size());
        std::vector<size_t> yi;
        for (int t = 0; t < n; ++t)
            for (int i = 0; i < kMInner; ++i) yi.push_back(static_cast<size_t>(t) * kMConv + i);
        std::vector<size_t> si(st.size());
        for (size_t k = 0; k < si.size(); ++k) si[k] = k;
        for (int c = 0; c < calls; ++c) {
            CK(cudaMemcpy(x1, xbc.data(), xb, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(x2, xbc.data(), xb, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(x3, xh.data(), hb, cudaMemcpyHostToDevice));
            mamba_scan_rows_dt(w, ddt, kMHeads, x1, n, s1, s);
            mamba_ssd_rows(w, ddt, kMHeads, x2, n, s2, s);
            mamba_ssd_rows(w, ddt, kMHeads, x3, n, s3, s);
            CK(cudaStreamSynchronize(s));
            CK(cudaGetLastError());
            CK(cudaMemcpy(y1.data(), x1, xb, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(y2.data(), x2, xb, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(y3h.data(), x3, hb, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(f1.data(), s1, sb, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(f2.data(), s2, sb, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(f3.data(), s3, sb, cudaMemcpyDeviceToHost));
            for (size_t k = 0; k < y3.size(); ++k) y3[k] = __half2float(y3h[k]);
            for (int form = 0; form < 2; ++form) {
                const std::vector<float>& yg = form ? y3 : y2;
                const std::vector<float>& fg = form ? f3 : f2;
                const Err ey = compare(y1, yg, yi), es = compare(f1, fg, si);
                bool bad = false;
                for (size_t k : yi) bad |= !std::isfinite(yg[k]);
                const bool good = !bad && ey.rms < kTolRms && ey.worst < kTolWorst && es.rms < kTolRms && es.worst < kTolWorst;
                ok &= good;
                std::printf("%-5s %s rows %4d call %d: y RMS %.2e worst %.2e, state RMS %.2e worst %.2e (tolerance %.0e / %.0e)\n",
                            good ? "PASS" : "FAIL", form ? "fp16" : "fp32", n, c + 1, ey.rms, ey.worst, es.rms, es.worst,
                            kTolRms, kTolWorst);
            }
        }
        {   // the same inputs and state twice: the same bits (no order depends on timing)
            std::vector<float> r1(xbc.size()), r2(xbc.size()), q1(st.size()), q2(st.size());
            for (int rep = 0; rep < 2; ++rep) {
                CK(cudaMemcpy(x2, xbc.data(), xb, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(s2, st.data(), sb, cudaMemcpyHostToDevice));
                mamba_ssd_rows(w, ddt, kMHeads, x2, n, s2, s);
                CK(cudaStreamSynchronize(s));
                CK(cudaMemcpy(rep ? r2.data() : r1.data(), x2, xb, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(rep ? q2.data() : q1.data(), s2, sb, cudaMemcpyDeviceToHost));
            }
            const bool same = std::memcmp(r1.data(), r2.data(), xb) == 0 && std::memcmp(q1.data(), q2.data(), sb) == 0;
            ok &= same;
            std::printf("%-5s rows %4d: two runs bit-identical\n", same ? "PASS" : "FAIL", n);
        }
        if (n == 1024) {
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0));
            CK(cudaEventCreate(&e1));
            float best[3] = {1e30f, 1e30f, 1e30f};
            for (int it = 0; it < 20; ++it)
                for (int k = 0; k < 3; ++k) {
                    if (k < 2) CK(cudaMemcpyAsync(x1, xbc.data(), xb, cudaMemcpyHostToDevice, s));
                    else CK(cudaMemcpyAsync(x3, xh.data(), hb, cudaMemcpyHostToDevice, s));
                    CK(cudaEventRecord(e0, s));
                    if (k == 0) mamba_scan_rows_dt(w, ddt, kMHeads, x1, n, s1, s);
                    else if (k == 1) mamba_ssd_rows(w, ddt, kMHeads, x1, n, s2, s);
                    else mamba_ssd_rows(w, ddt, kMHeads, x3, n, s3, s);
                    CK(cudaEventRecord(e1, s));
                    CK(cudaEventSynchronize(e1));
                    float ms;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    best[k] = std::fmin(best[k], ms);
                }
            std::printf("      1024 rows: row scan %.1f us, chunked %.1f us (x%.2f), chunked fp16 %.1f us (x%.2f)\n",
                        best[0] * 1e3, best[1] * 1e3, best[0] / best[1], best[2] * 1e3, best[0] / best[2]);
        }
        cudaFree(x1), cudaFree(x2), cudaFree(x3), cudaFree(s1), cudaFree(s2), cudaFree(s3), cudaFree(ddt);
    }
#ifdef NIBBLER_N1X
    ok &= fused(w, s, rng);
#endif
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
