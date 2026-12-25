// gemm_tests.cu - nh_gemm_tests: fp4_nh_gemm against a CPU double sum over r8_value (src/nh/quant.h) on random R8
// matrices (quant_bf16_r8 of random BF16 data, with tiny blocks for subnormal E4M3 scales and zero blocks) and random
// FP16 X: every epilogue, partial row and column tiles, odd row counts, strides, gather, empty groups and padded
// tile lists, and that nothing outside the output is written; all of it with f32 sums and with f16 sums per stage
// (GemmAcc). Then the FP8 form: gemm_quant_x8 against a CPU copy of its rounding, the products against a double sum
// over the same e4m3 operands (bound: f16 sums, four roundings per 128 inputs) and their RMS error against the
// unquantised sum, and gemm_r8_f8_q / gemm_r8_grouped_f8_q byte for byte against relu2_f16 + gemm_quant_x8. Prints
// the worst error per case; exits 0 or 1.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#include "src/nh/gemm/gemm.h"
#include "src/nh/quant.h"

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));        \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

using namespace fp4::nh;

namespace {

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
    int below(int n) { return static_cast<int>((next() >> 20) % static_cast<uint64_t>(n)); }
};

uint16_t f_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fff + ((u >> 16) & 1);
    return static_cast<uint16_t>(u >> 16);
}

template <class F>
void parallel_for(int n, F&& f) {
    const int nt = std::max(1, std::min<int>(n, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i)
        th.emplace_back([&, i] {
            for (int j = i; j < n; j += nt) f(j);
        });
    for (auto& t : th) t.join();
}

// A random R8 matrix, its dequantised values (row-major, gscale applied) and its device copy.
struct Mat {
    int n = 0, k = 0;
    float gscale = 0;
    std::vector<uint8_t> nib, scl;
    std::vector<float> w;
    uint8_t* dnib = nullptr;
    uint8_t* dscl = nullptr;
    R8 r8() const { return R8{dnib, dscl, gscale, n, k}; }
};

Mat make_mat(Rng& rng, int n, int k) {
    Mat m;
    m.n = n;
    m.k = k;
    std::vector<uint16_t> bf(static_cast<size_t>(n) * k);
    for (int r = 0; r < n; ++r) {
        const double rowscale = std::exp(rng.gauss());   // rows of different size: a spread of E4M3 scales
        for (int b = 0; b < k / 16; ++b) {
            double bs = rowscale;
            const int kind = rng.below(64);
            if (kind == 0) bs *= 1e-5;   // a tiny block: a subnormal E4M3 scale
            if (kind == 1) bs = 0;       // an all-zero block: scale 0
            for (int i = 0; i < 16; ++i)
                bf[static_cast<size_t>(r) * k + 16 * b + i] = f_to_bf16(static_cast<float>(rng.gauss() * bs * 0.02));
        }
    }
    m.gscale = nvfp4_gscale(bf16_absmax(bf.data(), static_cast<int64_t>(bf.size())));
    m.nib.resize(r8_nib_bytes(n, k));
    m.scl.resize(r8_scl_bytes(n, k));
    quant_bf16_r8(bf.data(), n, k, m.gscale, 0, n, m.nib.data(), m.scl.data());
    m.w.resize(static_cast<size_t>(n) * k);
    parallel_for(n, [&](int r) {
        for (int c = 0; c < k; ++c) m.w[static_cast<size_t>(r) * k + c] = r8_value(m.nib.data(), m.scl.data(), m.gscale, k, r, c);
    });
    CK(cudaMalloc(&m.dnib, m.nib.size()));
    CK(cudaMalloc(&m.dscl, m.scl.size()));
    CK(cudaMemcpy(m.dnib, m.nib.data(), m.nib.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(m.dscl, m.scl.data(), m.scl.size(), cudaMemcpyHostToDevice));
    return m;
}

void free_mat(Mat& m) {
    CK(cudaFree(m.dnib));
    CK(cudaFree(m.dscl));
}

// Random FP16 X [rows][ldx]; xf holds the same values as floats. Some rows are 30x larger.
struct Act {
    int rows = 0, ldx = 0;
    std::vector<__half> h;
    std::vector<float> f;
    __half* d = nullptr;
};

Act make_act(Rng& rng, int rows, int k, int ldx) {
    Act a;
    a.rows = rows;
    a.ldx = ldx;
    a.h.resize(static_cast<size_t>(rows) * ldx);
    a.f.resize(a.h.size());
    for (int r = 0; r < rows; ++r) {
        const double rs = rng.below(8) == 0 ? 30.0 : 1.0;
        for (int c = 0; c < ldx; ++c) {
            const float v = c < k ? static_cast<float>(rng.gauss() * rs) : 0.0f;
            a.h[static_cast<size_t>(r) * ldx + c] = __float2half_rn(v);
            a.f[static_cast<size_t>(r) * ldx + c] = __half2float(a.h[static_cast<size_t>(r) * ldx + c]);
        }
    }
    CK(cudaMalloc(&a.d, a.h.size() * sizeof(__half)));
    CK(cudaMemcpy(a.d, a.h.data(), a.h.size() * sizeof(__half), cudaMemcpyHostToDevice));
    return a;
}

const char* epi_name(GemmEpi e) {
    switch (e) {
    case GemmEpi::store_f32: return "store_f32";
    case GemmEpi::store_f16: return "store_f16";
    case GemmEpi::add_f32: return "add_f32";
    case GemmEpi::relu2_f16: return "relu2_f16";
    }
    return "?";
}
bool is_f16(GemmEpi e) { return e == GemmEpi::store_f16 || e == GemmEpi::relu2_f16; }

// The output buffer: [yrows][ldy] of fp32 or fp16, filled with a sentinel (or random values for add_f32) before the
// run; ref[i][n] / abssum[i][n] the double results for the rows that are written (wrow[i] = Y row, or -1).
struct Check {
    double worst = 0;      // max |gpu - ref| / tolerance
    double maxrel = 0;     // max |gpu - ref| / max(|ref|, sum |w x|) (fp32 outputs) or / |ref| (fp16, |ref| > 1e-3)
    double e2 = 0, r2 = 0;   // sums of err^2 and ref^2: the RMS relative error
    bool untouched = true;
};

const uint32_t kSentinel32 = 0x7fbadbadu;   // a NaN payload no product writes
const uint16_t kSentinel16 = 0x7dbdu;       // an fp16 NaN

int failures = 0;
GemmAcc g_acc = GemmAcc::f32;   // the sums of the pass

void report(const char* name, const Check& c) {
    const bool ok = c.worst <= 1.0 && c.untouched;
    if (!ok) ++failures;
    std::printf("%-58s max rel err %.3e  worst/tol %.3f  %s%s\n", name, c.maxrel, c.worst, c.untouched ? "" : "WROTE OUTSIDE ",
                ok ? "PASS" : "FAIL");
}

// Compares one output against r = sum_k w x (double) with abssum = sum_k |w x|, y0 = the value before (add_f32).
void compare(GemmEpi e, double r, double abssum, double y0, double gpu, Check& c) {
    double ref, tol;
    // f32 accumulation on the tensor cores; f16 sums: four roundings per stage of 64 inputs, each at most 2^-11 of the
    // stage's sum |w x| (gemm.h)
    const double acc_tol = (g_acc == GemmAcc::f16 ? std::ldexp(1.0, -9) + 2e-6 : 2e-6) * abssum + 1e-30;
    switch (e) {
    case GemmEpi::store_f32: ref = r; tol = acc_tol; break;
    case GemmEpi::add_f32: ref = y0 + r; tol = acc_tol + 1.2e-7 * std::fabs(y0 + r); break;
    case GemmEpi::store_f16:
        ref = r;
        tol = acc_tol + std::ldexp(1.0, -11) * std::fabs(r) + 6e-8;
        break;
    default: {
        const double v = std::max(r, 0.0);
        ref = std::min(v * v, 65504.0);
        tol = 2 * v * acc_tol + acc_tol * acc_tol + std::ldexp(1.0, -11) * ref + 6e-8;
    }
    }
    const double err = std::fabs(gpu - ref);
    if (!(err <= tol * 1e30)) {   // NaN
        c.worst = 1e30;
        return;
    }
    c.worst = std::max(c.worst, err / tol);
    c.e2 += err * err;
    c.r2 += (e == GemmEpi::add_f32 ? r * r : ref * ref);
    if (is_f16(e)) {
        if (std::fabs(ref) > 1e-3) c.maxrel = std::max(c.maxrel, err / std::fabs(ref));
    } else {
        c.maxrel = std::max(c.maxrel, err / std::max(std::fabs(ref), abssum));
    }
}

float load_out(const std::vector<uint8_t>& buf, GemmEpi e, size_t idx) {
    if (is_f16(e)) {
        __half h;
        std::memcpy(&h, buf.data() + idx * 2, 2);
        return __half2float(h);
    }
    float f;
    std::memcpy(&f, buf.data() + idx * 4, 4);
    return f;
}
bool is_sentinel(const std::vector<uint8_t>& buf, GemmEpi e, size_t idx) {
    if (is_f16(e)) {
        uint16_t u;
        std::memcpy(&u, buf.data() + idx * 2, 2);
        return u == kSentinel16;
    }
    uint32_t u;
    std::memcpy(&u, buf.data() + idx * 4, 4);
    return u == kSentinel32;
}

// One product check. xrow[i]: the X row of output row i (-1: row i of Y is not written). mat[i]: its matrix.
Check run_check(GemmEpi e, int yrows, int ldy, int n, int k, const Act& x, const std::vector<int>& xrow,
                const std::vector<const Mat*>& mat, Rng& rng, const std::function<void(void*)>& launch) {
    const size_t es = is_f16(e) ? 2 : 4, count = static_cast<size_t>(yrows) * ldy;
    std::vector<uint8_t> init(count * es);
    std::vector<float> y0(count, 0.0f);
    for (size_t i = 0; i < count; ++i) {
        if (e == GemmEpi::add_f32) {
            const float v = static_cast<float>(rng.gauss());
            y0[i] = v;
            std::memcpy(init.data() + 4 * i, &v, 4);
        } else if (es == 4) {
            std::memcpy(init.data() + 4 * i, &kSentinel32, 4);
        } else {
            std::memcpy(init.data() + 2 * i, &kSentinel16, 2);
        }
    }
    void* d;
    CK(cudaMalloc(&d, init.size()));
    CK(cudaMemcpy(d, init.data(), init.size(), cudaMemcpyHostToDevice));
    launch(d);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> out(init.size());
    CK(cudaMemcpy(out.data(), d, out.size(), cudaMemcpyDeviceToHost));
    CK(cudaFree(d));

    std::vector<Check> per(yrows);
    parallel_for(yrows, [&](int i) {
        Check& c = per[i];
        for (int col = 0; col < ldy; ++col) {
            const size_t idx = static_cast<size_t>(i) * ldy + col;
            if (xrow[i] < 0 || col >= n) {   // must be untouched
                if (e == GemmEpi::add_f32) {
                    float f;
                    std::memcpy(&f, out.data() + 4 * idx, 4);
                    if (std::memcmp(&f, &y0[idx], 4) != 0) c.untouched = false;
                } else if (!is_sentinel(out, e, idx)) {
                    c.untouched = false;
                }
                continue;
            }
            const float* xr = x.f.data() + static_cast<size_t>(xrow[i]) * x.ldx;
            const float* wr = mat[i]->w.data() + static_cast<size_t>(col) * k;
            double s = 0, a = 0;
            for (int j = 0; j < k; ++j) {
                const double p = static_cast<double>(wr[j]) * xr[j];
                s += p;
                a += std::fabs(p);
            }
            compare(e, s, a, y0[idx], load_out(out, e, idx), c);
        }
    });
    Check all;
    for (const Check& c : per) {
        all.worst = std::max(all.worst, c.worst);
        all.maxrel = std::max(all.maxrel, c.maxrel);
        all.e2 += c.e2;
        all.r2 += c.r2;
        all.untouched = all.untouched && c.untouched;
    }
    return all;
}

void dense_case(Rng& rng, int n, int k, int rows, int ldx_extra, int ldy_extra, std::initializer_list<GemmEpi> epis) {
    Mat m = make_mat(rng, n, k);
    Act x = make_act(rng, rows, k, k + ldx_extra);
    const int ldy = n + ldy_extra, yrows = rows + 3;   // 3 rows past the end must stay untouched
    std::vector<int> xrow(yrows, -1);
    std::vector<const Mat*> mat(yrows, &m);
    for (int i = 0; i < rows; ++i) xrow[i] = i;
    for (GemmEpi e : epis) {
        const Check c = run_check(e, yrows, ldy, n, k, x, xrow, mat, rng, [&](void* y) {
            gemm_r8(m.r8(), x.d, x.ldx, rows, y, ldy, e, nullptr, g_acc);
        });
        char name[128];
        std::snprintf(name, sizeof name, "dense %5dx%-5d rows %4d ldx+%d ldy+%d %s", n, k, rows, ldx_extra, ldy_extra,
                      epi_name(e));
        report(name, c);
    }
    CK(cudaFree(x.d));
    free_mat(m);
}

// Grouped: groups with the given row counts, each its own matrix; X has xrows rows and compact row i reads
// X row gather[i] (random, repeats allowed like routing) or row i when use_gather is false. pad: empty tiles added.
void grouped_case(Rng& rng, int n, int k, const std::vector<int>& counts, bool use_gather, int pad,
                  std::initializer_list<GemmEpi> epis) {
    const int ng = static_cast<int>(counts.size());
    std::vector<Mat> mats;
    mats.reserve(ng);
    for (int i = 0; i < ng; ++i) mats.push_back(make_mat(rng, n, k));
    std::vector<GemmGroup> groups(ng);
    int total = 0;
    for (int i = 0; i < ng; ++i) {
        groups[i] = GemmGroup{mats[i].dnib, mats[i].dscl, mats[i].gscale, total, counts[i]};
        total += counts[i];
    }
    const int xrows = use_gather ? std::max(1, total / 3 + 5) : std::max(total, 1);
    Act x = make_act(rng, xrows, k, k);
    std::vector<int> gather(std::max(total, 1));
    for (int i = 0; i < total; ++i) gather[i] = use_gather ? rng.below(xrows) : i;
    std::vector<int> tiles;
    int ntiles = gemm_grouped_tiles(groups.data(), ng, tiles);
    for (int i = 0; i < pad; ++i) {   // empty tiles: skipped
        tiles.push_back(0);
        tiles.push_back(0);
        tiles.push_back(0);
        ++ntiles;
    }
    GemmGroup* dgroups;
    int *dtiles, *dgather;
    CK(cudaMalloc(&dgroups, groups.size() * sizeof(GemmGroup)));
    CK(cudaMalloc(&dtiles, std::max<size_t>(tiles.size(), 1) * sizeof(int)));
    CK(cudaMalloc(&dgather, gather.size() * sizeof(int)));
    CK(cudaMemcpy(dgroups, groups.data(), groups.size() * sizeof(GemmGroup), cudaMemcpyHostToDevice));
    if (!tiles.empty()) CK(cudaMemcpy(dtiles, tiles.data(), tiles.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dgather, gather.data(), gather.size() * sizeof(int), cudaMemcpyHostToDevice));

    const int ldy = n, yrows = total + 2;
    std::vector<int> xrow(yrows, -1);
    std::vector<const Mat*> mat(yrows, &mats[0]);
    for (int gi = 0; gi < ng; ++gi)
        for (int r = 0; r < counts[gi]; ++r) {
            xrow[groups[gi].row0 + r] = gather[groups[gi].row0 + r];
            mat[groups[gi].row0 + r] = &mats[gi];
        }
    for (GemmEpi e : epis) {
        const Check c = run_check(e, yrows, ldy, n, k, x, xrow, mat, rng, [&](void* y) {
            gemm_r8_grouped(dgroups, n, k, dtiles, ntiles, x.d, x.ldx, use_gather ? dgather : nullptr, y, ldy, e, nullptr, g_acc);
        });
        char name[160];
        std::snprintf(name, sizeof name, "grouped %4dx%-4d %2d groups %4d rows %3d tiles%s %s", n, k, ng, total, ntiles,
                      use_gather ? " gather" : "", epi_name(e));
        report(name, c);
    }
    CK(cudaFree(dgroups));
    CK(cudaFree(dtiles));
    CK(cudaFree(dgather));
    CK(cudaFree(x.d));
    for (Mat& m : mats) free_mat(m);
}

// ---- the FP8 form ----

uint8_t e4m3_signed(float v) {
    return std::signbit(v) ? static_cast<uint8_t>(0x80 | f32_to_e4m3(-v)) : f32_to_e4m3(v);
}
float e4m3_value(uint8_t b) {
    const float v = e4m3_to_f32(static_cast<uint8_t>(b & 0x7f));
    return (b & 0x80) ? -v : v;
}

// gemm_quant_x8 on the CPU: a power-of-two scale per row and 128 inputs, |x| < 2^e -> x * 2^(5 - e) as e4m3.
void quant_x8_cpu(const Act& x, int k, std::vector<uint8_t>& q, std::vector<float>& sx) {
    const int ks = (k + 127) / 128;
    q.assign(static_cast<size_t>(x.rows) * k, 0);
    sx.assign(static_cast<size_t>(x.rows) * ks, 0.0f);
    for (int r = 0; r < x.rows; ++r)
        for (int gi = 0; gi < ks; ++gi) {
            const float* xr = x.f.data() + static_cast<size_t>(r) * x.ldx;
            const int c1 = std::min(k, (gi + 1) * 128);
            float m = 0.0f;
            for (int c = gi * 128; c < c1; ++c) m = std::max(m, std::fabs(xr[c]));
            int e = 0;
            if (m > 0.0f) (void)std::frexp(m, &e);
            const float up = std::ldexp(1.0f, 5 - e);
            sx[static_cast<size_t>(r) * ks + gi] = m > 0.0f ? std::ldexp(1.0f, e - 5) : 0.0f;
            for (int c = gi * 128; c < c1; ++c) q[static_cast<size_t>(r) * k + c] = e4m3_signed(xr[c] * up);
        }
}

// X as the FP8 products read it (no device copy).
Act f8_act(const Act& x, int k, const std::vector<uint8_t>& q, const std::vector<float>& sx) {
    const int ks = (k + 127) / 128;
    Act a;
    a.rows = x.rows;
    a.ldx = k;
    a.f.resize(static_cast<size_t>(x.rows) * k);
    for (int r = 0; r < x.rows; ++r)
        for (int c = 0; c < k; ++c)
            a.f[static_cast<size_t>(r) * k + c] =
                e4m3_value(q[static_cast<size_t>(r) * k + c]) * sx[static_cast<size_t>(r) * ks + c / 128];
    return a;
}

// The weights as the FP8 products read them: e4m3(e2m1 * s / 256) * 256 * gscale (same device copy).
Mat f8_mat(const Mat& m) {
    Mat f = m;
    parallel_for(m.n, [&](int r) {
        for (int c = 0; c < m.k; ++c)
            f.w[static_cast<size_t>(r) * m.k + c] =
                e4m3_value(e4m3_signed(r8_value(m.nib.data(), m.scl.data(), 1.0f, m.k, r, c) / 256.0f)) * 256.0f *
                m.gscale;
    });
    return f;
}

// gemm_quant_x8 of x into fresh device buffers, checked against quant_x8_cpu.
void f8_quant(const Act& x, int k, uint8_t** dq, float** dsx, std::vector<uint8_t>& q, std::vector<float>& sx) {
    quant_x8_cpu(x, k, q, sx);
    CK(cudaMalloc(dq, q.size()));
    CK(cudaMalloc(dsx, sx.size() * 4));
    gemm_quant_x8(x.d, x.ldx, x.rows, k, *dq, *dsx, nullptr);
    CK(cudaGetLastError());
    std::vector<uint8_t> gq(q.size());
    std::vector<float> gs(sx.size());
    CK(cudaMemcpy(gq.data(), *dq, gq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(gs.data(), *dsx, gs.size() * 4, cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (size_t i = 0; i < q.size(); ++i) bad += e4m3_value(gq[i]) != e4m3_value(q[i]);
    for (size_t i = 0; i < sx.size(); ++i) bad += std::memcmp(&gs[i], &sx[i], 4) != 0;
    if (bad) ++failures;
    std::printf("%-58s %zu of %zu values differ  %s\n", "", bad, q.size() + sx.size(), bad ? "FAIL" : "PASS");
}

// One FP8 product: against the e4m3 operands (bound) and against the exact ones (RMS error under 6 %).
void f8_check(const char* name, GemmEpi e, int yrows, int ldy, int n, int k, const Act& x, const Act& xe,
              const std::vector<int>& xrow, const std::vector<const Mat*>& mat, const std::vector<const Mat*>& mate,
              Rng& rng, const std::function<void(void*)>& launch) {
    g_acc = GemmAcc::f16;
    const Check c = run_check(e, yrows, ldy, n, k, xe, xrow, mate, rng, launch);
    report(name, c);
    const Check cx = run_check(e, yrows, ldy, n, k, x, xrow, mat, rng, launch);
    const double rms = std::sqrt(cx.e2 / std::max(cx.r2, 1e-300));
    const bool ok = rms < 0.06 && cx.untouched;
    if (!ok) ++failures;
    std::printf("%-58s RMS error against the unquantised sum %.4f  %s\n", "", rms, ok ? "PASS" : "FAIL");
}

// The fused relu2 -> e4m3 output (fused(q, sx)) against relu2_f16 (ref(rh)) + gemm_quant_x8 over `rows` rows, byte
// for byte, and nothing written in the yrows - rows rows past them.
template <class R, class F>
void fused_compare(int rows, int yrows, int n, R&& ref, F&& fused) {
    const int ks = (n + 127) / 128;
    const size_t qn = static_cast<size_t>(yrows) * n, sn = static_cast<size_t>(yrows) * ks;
    __half* rh;
    uint8_t *qa, *qb;
    float *sa, *sb;
    CK(cudaMalloc(&rh, static_cast<size_t>(rows) * n * 2));
    CK(cudaMalloc(&qa, qn));
    CK(cudaMalloc(&qb, qn));
    CK(cudaMalloc(&sa, sn * 4));
    CK(cudaMalloc(&sb, sn * 4));
    CK(cudaMemset(qb, 0xa5, qn));
    CK(cudaMemset(sb, 0xa5, sn * 4));
    ref(rh);
    gemm_quant_x8(rh, n, rows, n, qa, sa, nullptr);
    fused(qb, sb);
    CK(cudaGetLastError());
    std::vector<uint8_t> ha(qn), hb(qn);
    std::vector<float> fa(sn), fb(sn);
    CK(cudaMemcpy(ha.data(), qa, qn, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), qb, qn, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(fa.data(), sa, sn * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(fb.data(), sb, sn * 4, cudaMemcpyDeviceToHost));
    const size_t qt = static_cast<size_t>(rows) * n, st = static_cast<size_t>(rows) * ks;
    size_t bad = 0, outside = 0;
    for (size_t i = 0; i < qt; ++i) bad += ha[i] != hb[i];
    for (size_t i = 0; i < st; ++i) bad += std::memcmp(&fa[i], &fb[i], 4) != 0;
    for (size_t i = qt; i < qn; ++i) outside += hb[i] != 0xa5;
    for (size_t i = st; i < sn; ++i) {
        uint32_t u;
        std::memcpy(&u, &fb[i], 4);
        outside += u != 0xa5a5a5a5u;
    }
    const bool ok = bad == 0 && outside == 0;
    if (!ok) ++failures;
    std::printf("%-58s %zu of %zu bytes and scales differ, %zu written outside  %s\n",
                "  fused relu2 -> e4m3 against relu2_f16 + gemm_quant_x8", bad, qt + st, outside, ok ? "PASS" : "FAIL");
    CK(cudaFree(rh));
    CK(cudaFree(qa));
    CK(cudaFree(qb));
    CK(cudaFree(sa));
    CK(cudaFree(sb));
}

// fused: gemm_r8_f8_q (n % 128 == 0) checked by fused_compare.
void f8_dense_case(Rng& rng, int n, int k, int rows, std::initializer_list<GemmEpi> epis, bool fused = false) {
    Mat m = make_mat(rng, n, k);
    const Mat me = f8_mat(m);
    Act x = make_act(rng, rows, k, k);
    std::vector<uint8_t> q;
    std::vector<float> sx;
    uint8_t* dq;
    float* dsx;
    std::printf("f8 dense %5dx%-5d rows %4d: gemm_quant_x8\n", n, k, rows);
    f8_quant(x, k, &dq, &dsx, q, sx);
    const Act xe = f8_act(x, k, q, sx);
    const int ldy = n, yrows = rows + 3;
    std::vector<int> xrow(yrows, -1);
    for (int i = 0; i < rows; ++i) xrow[i] = i;
    const std::vector<const Mat*> mat(yrows, &m), mate(yrows, &me);
    for (GemmEpi e : epis) {
        char name[128];
        std::snprintf(name, sizeof name, "f8 dense %5dx%-5d rows %4d %s", n, k, rows, epi_name(e));
        f8_check(name, e, yrows, ldy, n, k, x, xe, xrow, mat, mate, rng,
                 [&](void* y) { gemm_r8_f8(m.r8(), dq, dsx, rows, y, ldy, e, nullptr); });
    }
    if (fused)
        fused_compare(
            rows, yrows, n, [&](__half* rh) { gemm_r8_f8(m.r8(), dq, dsx, rows, rh, n, GemmEpi::relu2_f16, nullptr); },
            [&](uint8_t* qo, float* so) { gemm_r8_f8_q(m.r8(), dq, dsx, rows, qo, so, nullptr); });
    CK(cudaFree(dq));
    CK(cudaFree(dsx));
    CK(cudaFree(x.d));
    free_mat(m);
}

// Grouped with gather (compact row i reads X row gather[i]); then the fused relu2 -> e4m3 output against
// relu2_f16 + gemm_quant_x8, byte for byte, and nothing written past the last row.
void f8_grouped_case(Rng& rng, int n, int k, const std::vector<int>& counts, int pad,
                     std::initializer_list<GemmEpi> epis, bool fused) {
    const int ng = static_cast<int>(counts.size());
    std::vector<Mat> mats, matse;
    mats.reserve(ng);
    matse.reserve(ng);
    for (int i = 0; i < ng; ++i) {
        mats.push_back(make_mat(rng, n, k));
        matse.push_back(f8_mat(mats.back()));
    }
    std::vector<GemmGroup> groups(ng);
    int total = 0;
    for (int i = 0; i < ng; ++i) {
        groups[i] = GemmGroup{mats[i].dnib, mats[i].dscl, mats[i].gscale, total, counts[i]};
        total += counts[i];
    }
    const int xrows = std::max(1, total / 3 + 5);
    Act x = make_act(rng, xrows, k, k);
    std::vector<uint8_t> q;
    std::vector<float> sx;
    uint8_t* dq;
    float* dsx;
    std::printf("f8 grouped %4dx%-4d %2d groups %4d rows: gemm_quant_x8 of %d rows\n", n, k, ng, total, xrows);
    f8_quant(x, k, &dq, &dsx, q, sx);
    const Act xe = f8_act(x, k, q, sx);
    std::vector<int> gather(std::max(total, 1));
    for (int i = 0; i < total; ++i) gather[i] = rng.below(xrows);
    std::vector<int> tiles;
    int ntiles = gemm_grouped_tiles(groups.data(), ng, tiles, kGemmTileRowsF8);
    for (int i = 0; i < pad; ++i) {
        tiles.push_back(0);
        tiles.push_back(0);
        tiles.push_back(0);
        ++ntiles;
    }
    GemmGroup* dgroups;
    int *dtiles, *dgather;
    CK(cudaMalloc(&dgroups, groups.size() * sizeof(GemmGroup)));
    CK(cudaMalloc(&dtiles, std::max<size_t>(tiles.size(), 1) * sizeof(int)));
    CK(cudaMalloc(&dgather, gather.size() * sizeof(int)));
    CK(cudaMemcpy(dgroups, groups.data(), groups.size() * sizeof(GemmGroup), cudaMemcpyHostToDevice));
    if (!tiles.empty()) CK(cudaMemcpy(dtiles, tiles.data(), tiles.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dgather, gather.data(), gather.size() * sizeof(int), cudaMemcpyHostToDevice));

    const int ldy = n, yrows = total + 2;
    std::vector<int> xrow(yrows, -1);
    std::vector<const Mat*> mat(yrows, &mats[0]), mate(yrows, &matse[0]);
    for (int gi = 0; gi < ng; ++gi)
        for (int r = 0; r < counts[gi]; ++r) {
            xrow[groups[gi].row0 + r] = gather[groups[gi].row0 + r];
            mat[groups[gi].row0 + r] = &mats[gi];
            mate[groups[gi].row0 + r] = &matse[gi];
        }
    for (GemmEpi e : epis) {
        char name[160];
        std::snprintf(name, sizeof name, "f8 grouped %4dx%-4d %2d groups %4d rows %3d tiles %s", n, k, ng, total, ntiles,
                      epi_name(e));
        f8_check(name, e, yrows, ldy, n, k, x, xe, xrow, mat, mate, rng, [&](void* y) {
            gemm_r8_grouped_f8(dgroups, n, k, dtiles, ntiles, dq, dsx, dgather, y, ldy, e, nullptr);
        });
    }
    if (fused && total > 0)
        fused_compare(
            total, yrows, n,
            [&](__half* rh) {
                gemm_r8_grouped_f8(dgroups, n, k, dtiles, ntiles, dq, dsx, dgather, rh, n, GemmEpi::relu2_f16, nullptr);
            },
            [&](uint8_t* qo, float* so) {
                gemm_r8_grouped_f8_q(dgroups, n, k, dtiles, ntiles, dq, dsx, dgather, qo, so, nullptr);
            });
    CK(cudaFree(dgroups));
    CK(cudaFree(dtiles));
    CK(cudaFree(dgather));
    CK(cudaFree(dq));
    CK(cudaFree(dsx));
    CK(cudaFree(x.d));
    for (Mat& m : mats) free_mat(m);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    for (const GemmAcc acc : {GemmAcc::f32, GemmAcc::f16}) {
    g_acc = acc;
    std::printf("%s sums\n", acc == GemmAcc::f32 ? "f32" : "f16");
    Rng rng{0x9e3779b97f4a7c15ull};
    const auto all = {GemmEpi::store_f32, GemmEpi::store_f16, GemmEpi::add_f32, GemmEpi::relu2_f16};
    // Partial column tile (192 = 128 + 64), K of 5 stages, single and odd row counts, every epilogue.
    dense_case(rng, 192, 320, 1, 0, 0, all);
    dense_case(rng, 192, 320, 77, 0, 0, all);
    // One stage of K only (fewer stages than the pipeline holds), rows one past a tile.
    dense_case(rng, 256, 64, 129, 0, 0, {GemmEpi::store_f32, GemmEpi::add_f32});
    // Strided X and Y.
    dense_case(rng, 320, 448, 200, 24, 6, {GemmEpi::store_f32, GemmEpi::relu2_f16});
    // Real shapes: Mamba out_proj 2688x4096, the shared expert's up 3712x2688 and in_proj's odd width 10304.
    dense_case(rng, 2688, 4096, 67, 0, 0, {GemmEpi::add_f32});
    dense_case(rng, 3712, 2688, 131, 0, 0, {GemmEpi::relu2_f16});
    dense_case(rng, 10304, 2688, 33, 0, 0, {GemmEpi::store_f32});
    // Grids of >= 144 tiles of 128 x 128 (gemm_r8's large-tile configuration; the cases above use 64-row tiles):
    // a partial last row tile, and in_proj's width with its half column tile.
    dense_case(rng, 2688, 256, 900, 0, 0, {GemmEpi::store_f32, GemmEpi::relu2_f16});
    dense_case(rng, 10304, 128, 300, 8, 2, {GemmEpi::add_f32, GemmEpi::store_f16});
    // Grouped: empty groups, 1 row, around the tile height (128), a group of several tiles; with and without gather.
    grouped_case(rng, 320, 256, {0, 1, 63, 127, 128, 129, 0, 7, 257, 2}, true, 0, all);
    grouped_case(rng, 192, 128, {5, 0, 128, 300}, false, 3, {GemmEpi::store_f32, GemmEpi::add_f32});
    // Real expert shapes: up 1856x2688 (relu2_f16), down 2688x1856 (store_f32), 6 experts.
    grouped_case(rng, 1856, 2688, {40, 0, 3, 97, 64, 12}, true, 2, {GemmEpi::relu2_f16});
    grouped_case(rng, 2688, 1856, {40, 0, 3, 97, 64, 12}, false, 0, {GemmEpi::store_f32});
    }
    std::printf("fp8 form\n");
    Rng rng{0x2545f4914f6cdd1dull};
    // A partial last stage (k = 320, 1856: 64 mod 128) and column tile (192), one row, odd rows, several row tiles.
    f8_dense_case(rng, 192, 320, 1, {GemmEpi::store_f32, GemmEpi::add_f32, GemmEpi::store_f16});
    f8_dense_case(rng, 192, 320, 77, {GemmEpi::store_f32, GemmEpi::store_f16});
    // The engine's shapes: in_proj 10304x2688, Mamba out_proj 2688x4096, shared down 2688x3712, expert down's k.
    f8_dense_case(rng, 10304, 2688, 33, {GemmEpi::store_f32});
    f8_dense_case(rng, 2688, 4096, 300, {GemmEpi::add_f32});
    f8_dense_case(rng, 2688, 3712, 130, {GemmEpi::add_f32});
    f8_dense_case(rng, 2688, 1856, 129, {GemmEpi::store_f32});
    // The shared expert's up 3712x2688 with the fused output (the prompt path runs it over whole chunks).
    f8_dense_case(rng, 3712, 2688, 333, {GemmEpi::relu2_f16}, true);
    // Grouped: empty groups and padded tiles, 1 row, around the tile height (128), several tiles; then the experts'
    // up 1856x2688 (fused output: the last column tile holds 64 outputs) and down 2688x1856.
    f8_grouped_case(rng, 192, 320, {0, 1, 63, 127, 128, 129, 0, 7, 257, 2}, 2, {GemmEpi::store_f32}, true);
    f8_grouped_case(rng, 1856, 2688, {40, 0, 3, 97, 130, 12, 300}, 1, {GemmEpi::relu2_f16}, true);
    f8_grouped_case(rng, 2688, 1856, {40, 0, 3, 97, 130, 12}, 0, {GemmEpi::store_f32}, false);
    std::printf("%s (%d failed)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
