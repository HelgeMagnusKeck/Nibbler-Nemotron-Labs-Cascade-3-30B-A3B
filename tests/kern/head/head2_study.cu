// head2_study.cu - host only (no GPU): how many ids a lighter head screen would leave for the exact two-plane rescore.
// For every vocab row v: the two-plane weights q_v (head2_convert_row_host), a screen copy s_v (NVFP4 as the drafter's
// screen: E4M3 scale per 16 + one f32 scale2, or 2-bit per 32 as RAD's Q2U) and the error e_v = q_v - s_v. On the 34
// real h of spec 07 (rounded to f16 as head2 does): y_v = s_v . x, z_v = q_v . x (double), bounds b_v >= |e_v . x|:
//   cs   ||e_v||_2 ||x||_2
//   blk  sum over 8 blocks of 256: ||e_vb||_2 ||x_b||_2
//   out  |e_v,S . x_S| + ||e_v,~S||_2 ||x_~S||_2, S = the 32 dims of largest mean |x|  (stores e_v,S: 64 B per id)
// Survivors per row and K (1, 20): sym = #{y + b >= tau}, tau = K-th largest y - b (head2's form); seed = #{y + b >=
// thr}, thr = K-th largest exact z among the 2K best y (TensorFold's form, exact seed values). Reference: head2's own
// pass-1 screen (high plane, its eps) on the same rows. Also: how far a held-out row lies from the span of the other
// half of the rows (would a low-rank split of x tighten the bound?). Result and conclusion: README "Lighter screen".
//   head2_study      (8 s on the CPU; reads lm_head from the checkpoint and H64.npy)
//   head2_study approx [rows.f32 [stride]]   the approximate screen (no bound): recall of the top C, mass lost, for
//     the NVFP4 copy and 3- and 2-bit copies (README "Approximate head", "Screen in 2 or 3 bits"; 11,654 rows ~30 min)
#include "src/kern/head/head2.h"
#include "tests/kern/prod/kt.h"

using namespace fp4::kern;

namespace {
constexpr int V = kHeadVocab, H = kHeadHidden, R = 34, NB = 8, NS = 32;
const char* kRealH = "<ref>/scratch/07-output-head-verify/H64.npy";

std::vector<double> read_npy_f64(const char* path, size_t count) {
    std::vector<double> v;
    FILE* f = std::fopen(path, "rb");
    if (!f) return v;
    unsigned char hdr[10];
    if (std::fread(hdr, 1, 10, f) == 10 && std::memcmp(hdr + 1, "NUMPY", 5) == 0) {
        const int hl = hdr[8] | (hdr[9] << 8);
        std::fseek(f, 10 + hl, SEEK_SET);
        v.resize(count);
        if (std::fread(v.data(), 8, count, f) != count) v.clear();
    }
    std::fclose(f);
    return v;
}

int e2m1_code(float x) {
    const float a = std::fabs(x);
    const int m = (a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) + (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) + (a >= 5.f);
    return (x < 0.f && m ? 8 : 0) | m;
}
// NVFP4 copy of a block of 16 (the drafter's screen_scale: e4m3(amax/6/scale2) and its two neighbours, least SSE)
std::vector<float> g_e4;   // E4M3 values 0..0x7E
void nvfp4_block(const float* x, float scale2, float* q) {
    float a = 0.f;
    for (int j = 0; j < 16; ++j) a = std::fmax(a, std::fabs(x[j]));
    const float t = a / 6.f / scale2;
    int b0 = int(std::lower_bound(g_e4.begin(), g_e4.end(), t) - g_e4.begin());   // values rise with the code
    if (b0 > 0x7E) b0 = 0x7E;
    else if (b0 > 0 && t - g_e4[b0 - 1] <= g_e4[b0] - t) --b0;
    if (b0 == 0) {
        for (int j = 0; j < 16; ++j) q[j] = 0.f;
        return;
    }
    float bestsv = 0.f, best_err = INFINITY;
    for (int b = std::max(b0 - 1, 1); b <= std::min(b0 + 1, 0x7E); ++b) {
        const float sv = g_e4[b] * scale2;
        float err = 0.f;
        for (int j = 0; j < 16; ++j) {
            const float d = x[j] - float(kt::e2m1(e2m1_code(x[j] / sv))) * sv;
            err += d * d;
        }
        if (err < best_err) best_err = err, bestsv = sv;
    }
    for (int j = 0; j < 16; ++j) q[j] = float(kt::e2m1(e2m1_code(x[j] / bestsv))) * bestsv;
}
// 2-bit symmetric per 32 (RAD Q2U form): levels (k - 1.5) d, k = 0..3, d an f16 chosen by least SSE over a sweep
void q2_block(const float* x, float* q) {
    float a = 0.f;
    for (int j = 0; j < 32; ++j) a = std::fmax(a, std::fabs(x[j]));
    if (a == 0.f) {
        for (int j = 0; j < 32; ++j) q[j] = 0.f;
        return;
    }
    float bd = 0.f, be = INFINITY;
    for (int s = 0; s < 64; ++s) {
        const float d = kt::f16_round(a / 1.5f * (0.25f + 0.75f * s / 63.f));
        if (!(d > 0.f)) continue;
        float err = 0.f;
        for (int j = 0; j < 32; ++j) {
            const int k = std::max(0, std::min(3, int(std::floor(x[j] / d + 2.f))));
            const float dd = x[j] - (k - 1.5f) * d;
            err += dd * dd;
        }
        if (err < be) be = err, bd = d;
    }
    for (int j = 0; j < 32; ++j) {
        const int k = std::max(0, std::min(3, int(std::floor(x[j] / bd + 2.f))));
        q[j] = (k - 1.5f) * bd;
    }
}

struct Stat {
    std::vector<int> c;
    void add(int x) { c.push_back(x); }
    std::string str() {
        std::sort(c.begin(), c.end());
        if (c.empty()) return "-";
        char b[96];
        std::snprintf(b, sizeof b, "med %6d  p90 %6d  max %6d", c[c.size() / 2], c[c.size() * 9 / 10], c.back());
        return b;
    }
};

// Uniform symmetric b-bit copy of a group of g (README "Approximate head", lever 4): levels (k - (L - 1) / 2) d,
// k = 0..L - 1, L = 2^b; d least SSE over a sweep of 64, rounded to the scale's format: g = 32 an f16 per group, g = 16
// an E4M3 per group times one f32 scale2b = amax / (((L - 1) / 2) * 448) (as NVFP4 stores its scales).
float e4m3_round(float t) {
    int b0 = int(std::lower_bound(g_e4.begin(), g_e4.end(), t) - g_e4.begin());
    if (b0 > 0x7E) b0 = 0x7E;
    else if (b0 > 0 && t - g_e4[b0 - 1] <= g_e4[b0] - t) --b0;
    return g_e4[b0];
}
// wt (optional): per-value weights of the squared error (activation-aware: the mean x_i^2 of real rows)
void qb_block(const float* x, int bits, int g, float scale2b, float* q, const float* wt = nullptr) {
    const int L = 1 << bits;
    const float half = 0.5f * (L - 1);
    float a = 0.f;
    for (int j = 0; j < g; ++j) a = std::fmax(a, std::fabs(x[j]));
    float bd = 0.f, be = INFINITY;
    for (int s = 0; a > 0.f && s < 64; ++s) {
        const float t = a / half * (0.25f + 0.75f * s / 63.f);
        const float d = g == 32 ? kt::f16_round(t) : e4m3_round(t / scale2b) * scale2b;
        if (!(d > 0.f)) continue;
        float err = 0.f;
        for (int j = 0; j < g; ++j) {
            const int k = std::max(0, std::min(L - 1, int(std::floor(x[j] / d + half + 0.5f))));
            const float dd = x[j] - (k - half) * d;
            err += (wt ? wt[j] : 1.f) * dd * dd;
        }
        if (err < be) be = err, bd = d;
    }
    for (int j = 0; j < g; ++j) {
        const int k = bd > 0.f ? std::max(0, std::min(L - 1, int(std::floor(x[j] / bd + half + 0.5f)))) : 0;
        q[j] = bd > 0.f ? (k - half) * bd : 0.f;
    }
}

// ---- head2_study approx [rows.f32 [stride]]: the APPROXIMATE screen (README "Approximate head"). No bound: per row
// the C ids with the largest screen score y_v (value desc, id asc) are rescored exactly; the result differs from the
// exact head only if an id of the exact top-K is not among them. Rows: the 34 real h of spec 07, plus optionally f32
// rows [n][2048] from a file (every stride-th), all rounded to f16 as head2 does. Screen copies (all in one pass):
// NVFP4 (served, 4.5 bits per weight), 3-bit and 2-bit uniform per 32 (f16 scale) or per 16 (E4M3 scale), 3.5 / 2.5
// bits per weight. Per copy and C: rows whose exact argmax / exact top-20 lies among the C, and the probability mass
// lost: of the full softmax (T = 1) outside the C, and of the default sampler (T = 1, top-k 20, top-p 0.95): total-
// variation distance between the sampler on the C (their exact values) and on the exact row.
int approx_main(int argc, char** argv) {
    std::vector<uint16_t> W;
    {
        const kt::Ckpt ck(FP4_REPO_DIR);
        const kt::Tensor& t = ck.find("lm_head.weight");
        W.resize(t.bytes / 2);
        ck.read_into(t, W.data());
    }
    std::vector<float> x;   // rows, f16-rounded
    {
        const std::vector<double> real = read_npy_f64(kRealH, size_t(R) * H);
        if (real.empty()) return std::printf("FAIL no H64.npy\n"), 1;
        for (double d : real) x.push_back(kt::f16_round(float(d)));
    }
    int extra = 0;
    if (argc > 2) {
        const int stride = argc > 3 ? std::max(1, std::atoi(argv[3])) : 1;
        FILE* f = std::fopen(argv[2], "rb");
        if (!f) return std::printf("FAIL cannot open %s\n", argv[2]), 1;
        std::vector<float> r(H);
        for (long long i = 0; std::fread(r.data(), 4, H, f) == size_t(H); ++i)
            if (i % stride == 0) {
                for (float v : r) x.push_back(kt::f16_round(v));
                ++extra;
            }
        std::fclose(f);
    }
    const int NR = R + extra;
    std::printf("INFO %d rows (34 real of spec 07 + %d from the file)\n", NR, extra);
    g_e4.resize(0x7F);
    for (int b = 0; b <= 0x7E; ++b) g_e4[b] = float(kt::e4m3(b));
    float amax = 0.f;
    for (uint16_t b : W) amax = std::fmax(amax, std::fabs(kt::bf16_to_f(b)));
    const float scale2 = amax / (6.f * 448.f);
    // calibration from the 34 real rows of spec 07 only (held out from the gate rows): wx[i] = mean x_i^2 (the
    // activation-aware weights of the error), S = the 64 dims of largest wx (kept as exact values in the "o64" forms:
    // 64 B per id more as int8)
    std::vector<float> wx(H, 0.f);
    for (int j = 0; j < R; ++j)
        for (int i = 0; i < H; ++i) wx[i] += x[size_t(j) * H + i] * x[size_t(j) * H + i] / R;
    std::vector<char> inS(H, 0);
    {
        std::vector<int> ord(H);
        for (int i = 0; i < H; ++i) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return wx[a] > wx[b]; });
        double top = 0, all = 0;
        for (int i = 0; i < H; ++i) all += wx[ord[i]], top += i < 64 ? wx[ord[i]] : 0.0;
        for (int i = 0; i < 64; ++i) inS[ord[i]] = 1;
        std::printf("INFO the 64 largest dims of the 34 real rows hold %.1f %% of sum x^2\n", 100.0 * top / all);
    }
    constexpr int NF = 7;
    const char* fname[NF] = {"NVFP4 g16 (4.5 b/w)", "3-bit g16 (3.5 b/w)", "2-bit g16 (2.5 b/w)", "2-bit g16 + o64",
                             "2-bit g16 aw (error weighted by x^2)", "2-bit g16 aw + o64", "3-bit g16 aw"};
    const int fbits[NF] = {4, 3, 2, 2, 2, 2, 3}, fg[NF] = {16, 16, 16, 16, 16, 16, 16};
    const bool fo[NF] = {false, false, false, true, false, true, false}, faw[NF] = {false, false, false, false, true, true, true};
    // per id: the two-plane codes (int16) and scale; each screen copy as f16 values / scale2 (exact enough: the
    // copies' values are a few significant bits times a scale)
    std::vector<int16_t> qc(size_t(V) * H);
    std::vector<float> qs(V);
    std::vector<uint16_t> fq[NF];
    for (auto& f : fq) f.resize(size_t(V) * H);
    std::vector<double> enorm[NF];
    for (auto& e : enorm) e.resize(V);
    kt::parallel_for(V / 16, [&](int T) {
        std::vector<float> w(H), s(H);
        for (int r16 = 0; r16 < 16; ++r16) {
            const int v = T * 16 + r16;
            uint8_t hi[H], lo[H];
            float2 sv;
            head2_convert_row_host(&W[size_t(v) * H], hi, lo, &sv);
            qs[v] = sv.x;
            for (int i = 0; i < H; ++i) {
                qc[size_t(v) * H + i] = int16_t(256 * (hi[i] - 128) + (lo[i] - 128));
                w[i] = kt::bf16_to_f(W[size_t(v) * H + i]);
            }
            for (int f = 0; f < NF; ++f) {
                if (f == 0)
                    for (int b = 0; b < H; b += 16) nvfp4_block(&w[b], scale2, &s[b]);
                else {
                    const float s2b = amax / (0.5f * ((1 << fbits[f]) - 1) * 448.f);
                    for (int b = 0; b < H; b += fg[f]) qb_block(&w[b], fbits[f], fg[f], s2b, &s[b], faw[f] ? &wx[b] : nullptr);
                }
                if (fo[f])
                    for (int i = 0; i < H; ++i) s[i] = inS[i] ? w[i] : s[i];
                double e2 = 0;
                for (int i = 0; i < H; ++i) {
                    fq[f][size_t(v) * H + i] = kt::f_to_f16(s[i] / scale2);
                    const double e = double(w[i]) - s[i];
                    e2 += e * e;
                }
                enorm[f][v] = std::sqrt(e2);
            }
        }
    });
    W.clear();
    W.shrink_to_fit();
    for (int f = 0; f < NF; ++f) {
        std::vector<double> e = enorm[f];
        std::sort(e.begin(), e.end());
        std::printf("INFO %s: ||w - s||_2 per id median %.4g p99 %.4g max %.4g\n", fname[f], e[V / 2], e[V * 99 / 100], e[V - 1]);
    }
    const int Cs[] = {64, 128, 256, 480, 1024};
    constexpr int NCs = 5, KT = 20;
    struct Acc {
        long long arg = 0, t20 = 0, miss20 = 0;
        double mass = 0, mass_max = 0, tv = 0, tv_max = 0;
        std::vector<double> masses;
    } acc[NF][NCs];
    std::vector<int> rank_arg[NF];   // rank of the exact argmax in the screen's order
    std::vector<int> rank_20[NF];    // the largest rank among the exact top-20
    constexpr int B = 16;            // rows per batch
    std::vector<float> z(size_t(B) * V), y(size_t(NF) * B * V);
    std::vector<float> xt(size_t(H) * B), lut(65536);
    for (int u = 0; u < 65536; ++u) lut[u] = kt::f16_to_f(uint16_t(u));
    for (int r0 = 0; r0 < NR; r0 += B) {
        const int nb = std::min(B, NR - r0);
        std::fill(xt.begin(), xt.end(), 0.f);
        for (int j = 0; j < nb; ++j)
            for (int i = 0; i < H; ++i) xt[size_t(i) * B + j] = x[size_t(r0 + j) * H + i];
        kt::parallel_for(V / 16, [&](int T) {
            for (int r16 = 0; r16 < 16; ++r16) {
                const int v = T * 16 + r16;
                double zz[B] = {}, yy[NF][B] = {};
                const int16_t* qr = &qc[size_t(v) * H];
                for (int i = 0; i < H; ++i) {
                    const double qi = qr[i];
                    const float* xc = &xt[size_t(i) * B];
                    for (int j = 0; j < B; ++j) zz[j] += qi * xc[j];
                }
                for (int f = 0; f < NF; ++f) {
                    const uint16_t* fr = &fq[f][size_t(v) * H];
                    for (int i = 0; i < H; ++i) {
                        const double fi = lut[fr[i]];
                        const float* xc = &xt[size_t(i) * B];
                        for (int j = 0; j < B; ++j) yy[f][j] += fi * xc[j];
                    }
                }
                for (int j = 0; j < nb; ++j) {
                    z[size_t(j) * V + v] = float(zz[j] * qs[v]);
                    for (int f = 0; f < NF; ++f) y[(size_t(f) * B + j) * V + v] = float(yy[f][j] * scale2);
                }
            }
        });
        struct RowRes {
            int rank_arg = 0, rank20 = 0, argin[NCs] = {}, miss[NCs] = {};
            double mass[NCs] = {}, tv[NCs] = {};
        };
        std::vector<RowRes> res(size_t(NF) * nb);
        kt::parallel_for(NF * nb, [&](int jf) {
            const int j = jf % nb, f = jf / nb;
            const float* zr = &z[size_t(j) * V];
            const float* yr = &y[(size_t(f) * B + j) * V];
            auto by = [](const float* a) { return [a](int p, int q) { return a[p] > a[q] || (a[p] == a[q] && p < q); }; };
            std::vector<int> iy(V), iz;
            for (int v = 0; v < V; ++v) iy[v] = v;
            iz = iy;
            std::sort(iy.begin(), iy.end(), by(yr));   // the screen's whole order
            std::partial_sort(iz.begin(), iz.begin() + KT, iz.end(), by(zr));
            std::vector<int> rk(V);
            for (int r = 0; r < V; ++r) rk[iy[r]] = r;
            const double M = zr[iz[0]];
            double se = 0;
            for (int v = 0; v < V; ++v) se += std::exp(double(zr[v]) - M);
            // the default sampler on ids sorted by z desc: top-k 20, T = 1, top-p 0.95 (smallest prefix reaching p)
            auto sampler = [&](const std::vector<int>& ids) {
                std::vector<std::pair<int, double>> out;
                const int k = std::min<int>(KT, int(ids.size()));
                const double m = zr[ids[0]];
                double tot = 0, cum = 0;
                for (int i = 0; i < k; ++i) tot += std::exp(double(zr[ids[i]]) - m);
                for (int i = 0; i < k; ++i) {
                    const double p = std::exp(double(zr[ids[i]]) - m) / tot;
                    out.push_back({ids[i], p});
                    if ((cum += p) >= 0.95) break;
                }
                for (auto& e : out) e.second /= cum;
                return out;
            };
            const auto pe = sampler(std::vector<int>(iz.begin(), iz.begin() + KT));
            RowRes& o = res[jf];
            o.rank_arg = rk[iz[0]];
            for (int i = 0; i < KT; ++i) o.rank20 = std::max(o.rank20, rk[iz[i]]);
            for (int c = 0; c < NCs; ++c) {
                const int C = Cs[c];
                std::vector<int> cand(iy.begin(), iy.begin() + C);
                std::sort(cand.begin(), cand.end(), by(zr));
                double in = 0;
                for (int v : cand) in += std::exp(double(zr[v]) - M);
                o.mass[c] = std::max(0.0, 1.0 - in / se);
                const auto pa = sampler(cand);
                double tv = 0;
                for (const auto& e : pe) {
                    double q = 0;
                    for (const auto& g : pa) q = g.first == e.first ? g.second : q;
                    tv += std::fabs(e.second - q);
                }
                for (const auto& g : pa) {
                    bool found = false;
                    for (const auto& e : pe) found = found || e.first == g.first;
                    if (!found) tv += g.second;
                }
                o.tv[c] = 0.5 * tv;
                o.argin[c] = o.rank_arg < C;
                for (int i = 0; i < KT; ++i) o.miss[c] += rk[iz[i]] >= C;
            }
        });
        for (int f = 0; f < NF; ++f)
            for (int j = 0; j < nb; ++j) {
                const RowRes& o = res[size_t(f) * nb + j];
                rank_arg[f].push_back(o.rank_arg), rank_20[f].push_back(o.rank20);
                for (int c = 0; c < NCs; ++c) {
                    Acc& a = acc[f][c];
                    a.arg += o.argin[c], a.t20 += o.miss[c] == 0, a.miss20 += o.miss[c];
                    a.mass += o.mass[c], a.mass_max = std::max(a.mass_max, o.mass[c]), a.masses.push_back(o.mass[c]);
                    a.tv += o.tv[c], a.tv_max = std::max(a.tv_max, o.tv[c]);
                }
            }
        std::fprintf(stderr, "\r%d / %d rows", r0 + nb, NR);
    }
    std::fprintf(stderr, "\n");
    auto q = [](const std::vector<int>& v, double p) { return v[std::min<size_t>(v.size() - 1, size_t(v.size() * p))]; };
    for (int f = 0; f < NF; ++f) {
        std::printf("== %s\n", fname[f]);
        std::printf("C     argmax in C        exact top-20 all in C   top-20 ids missed  softmax mass outside C: mean / p99 / max"
                    "   sampler TV (T1 k20 p.95): mean / max\n");
        for (int c = 0; c < NCs; ++c) {
            const Acc& a = acc[f][c];
            std::vector<double> m = a.masses;
            std::sort(m.begin(), m.end());
            std::printf("%-4d  %6lld / %-6d %7.4f %%  %6lld / %-6d %7.3f %%  %8lld         %.3e / %.3e / %.3e        %.3e / %.3e\n",
                        Cs[c], a.arg, NR, 100.0 * a.arg / NR, a.t20, NR, 100.0 * a.t20 / NR, a.miss20, a.mass / NR,
                        m[std::min<size_t>(m.size() - 1, m.size() * 99 / 100)], a.mass_max, a.tv / NR, a.tv_max);
        }
        std::sort(rank_arg[f].begin(), rank_arg[f].end()), std::sort(rank_20[f].begin(), rank_20[f].end());
        std::printf("rank of the exact argmax in the screen order: median %d p99 %d p99.9 %d max %d\n", q(rank_arg[f], .5),
                    q(rank_arg[f], .99), q(rank_arg[f], .999), rank_arg[f].back());
        std::printf("largest rank of the exact top-20:             median %d p99 %d p99.9 %d max %d\n", q(rank_20[f], .5),
                    q(rank_20[f], .99), q(rank_20[f], .999), rank_20[f].back());
    }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "approx") == 0) return approx_main(argc, argv);
    g_e4.resize(0x7F);
    for (int b = 0; b <= 0x7E; ++b) g_e4[b] = float(kt::e4m3(b));
    std::vector<uint16_t> W;
    {
        const kt::Ckpt ck(FP4_REPO_DIR);
        const kt::Tensor& t = ck.find("lm_head.weight");
        W.resize(t.bytes / 2);
        ck.read_into(t, W.data());
    }
    const std::vector<double> real = read_npy_f64(kRealH, size_t(R) * H);
    if (real.empty()) return std::printf("FAIL no H64.npy\n"), 1;
    std::vector<float> x(size_t(R) * H);
    for (size_t i = 0; i < x.size(); ++i) x[i] = kt::f16_round(float(real[i]));
    // per-row norms; S = the NS dims of largest mean |x|
    std::vector<double> mabs(H, 0.0);
    for (int j = 0; j < R; ++j)
        for (int i = 0; i < H; ++i) mabs[i] += std::fabs(x[size_t(j) * H + i]);
    std::vector<int> ord(H);
    for (int i = 0; i < H; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return mabs[a] > mabs[b]; });
    std::vector<char> inS(H, 0);
    for (int i = 0; i < NS; ++i) inS[ord[i]] = 1;
    std::vector<double> n2(R), n1(R), nb(size_t(R) * NB), nrest(R);
    for (int j = 0; j < R; ++j) {
        double s = 0, a = 0, r = 0;
        for (int i = 0; i < H; ++i) {
            const double v = x[size_t(j) * H + i];
            s += v * v, a += std::fabs(v), nb[size_t(j) * NB + i / (H / NB)] += v * v;
            if (!inS[i]) r += v * v;
        }
        n2[j] = std::sqrt(s), n1[j] = a, nrest[j] = std::sqrt(r);
        for (int b = 0; b < NB; ++b) nb[size_t(j) * NB + b] = std::sqrt(nb[size_t(j) * NB + b]);
    }
    {
        double fr = 0;
        for (int j = 0; j < R; ++j) fr += nrest[j] / n2[j];
        std::printf("INFO 34 real rows: ||x||_2 %.1f..%.1f; ||x off the %d largest dims|| / ||x|| mean %.3f\n",
                    *std::min_element(n2.begin(), n2.end()), *std::max_element(n2.begin(), n2.end()), NS, fr / R);
    }
    std::vector<double> xt(size_t(H) * R);
    for (int j = 0; j < R; ++j)
        for (int i = 0; i < H; ++i) xt[size_t(i) * R + j] = x[size_t(j) * H + i];
    {   // held-out: distance of each row of one half to the span of the other half (r = 17), relative to ||x||
        double fr[2] = {0, 0};
        for (int half = 0; half < 2; ++half) {
            std::vector<std::vector<double>> U;
            for (int j = 0; j < R; ++j) {
                if ((j < R / 2) != (half == 0)) continue;
                std::vector<double> u(&xt[0], &xt[0] + 0);
                u.assign(H, 0.0);
                for (int i = 0; i < H; ++i) u[i] = x[size_t(j) * H + i];
                for (const auto& b : U) {
                    double d = 0;
                    for (int i = 0; i < H; ++i) d += u[i] * b[i];
                    for (int i = 0; i < H; ++i) u[i] -= d * b[i];
                }
                double n = 0;
                for (int i = 0; i < H; ++i) n += u[i] * u[i];
                n = std::sqrt(n);
                for (int i = 0; i < H; ++i) u[i] /= n;
                U.push_back(u);
            }
            for (int j = 0; j < R; ++j) {
                if ((j < R / 2) == (half == 0)) continue;
                std::vector<double> u(H);
                for (int i = 0; i < H; ++i) u[i] = x[size_t(j) * H + i];
                for (const auto& b : U) {
                    double d = 0;
                    for (int i = 0; i < H; ++i) d += u[i] * b[i];
                    for (int i = 0; i < H; ++i) u[i] -= d * b[i];
                }
                double n = 0;
                for (int i = 0; i < H; ++i) n += u[i] * u[i];
                fr[half] += std::sqrt(n) / n2[j];
            }
        }
        std::printf("INFO held-out ||x off the span of the other 17 rows|| / ||x||: mean %.3f, %.3f\n", fr[0] / (R / 2),
                    fr[1] / (R / 2));
    }
    float amax = 0.f;
    for (uint16_t b : W) amax = std::fmax(amax, std::fabs(kt::bf16_to_f(b)));
    const float scale2 = amax / (6.f * 448.f);

    // per id and row: z (two-plane), a/eps (head2 pass 1), and for each screen copy y and the three bounds
    constexpr int NC = 2;   // 0 NVFP4, 1 Q2
    std::vector<float> z(size_t(R) * V), a1(size_t(R) * V), ep(size_t(R) * V);
    std::vector<float> y[NC], bcs[NC], bblk[NC], bout[NC];
    for (int c = 0; c < NC; ++c)
        for (auto* p : {&y[c], &bcs[c], &bblk[c], &bout[c]}) p->resize(size_t(R) * V);
    std::vector<double> enorm[NC];
    for (auto& e : enorm) e.resize(V);
    kt::parallel_for(V / 16, [&](int T) {
        std::vector<float> w(H), q(H), s(H), e(H);
        for (int r16 = 0; r16 < 16; ++r16) {
            const int v = T * 16 + r16;
            uint8_t hi[H], lo[H];
            float2 sv;
            head2_convert_row_host(&W[size_t(v) * H], hi, lo, &sv);
            for (int i = 0; i < H; ++i) {
                w[i] = kt::bf16_to_f(W[size_t(v) * H + i]);
                q[i] = sv.x * (256.f * (hi[i] - 128) + (lo[i] - 128));
            }
            double zz[R] = {}, aa[R] = {};
            for (int i = 0; i < H; ++i) {
                const double qi = q[i], hh = hi[i] - 128;
                const double* xc = &xt[size_t(i) * R];
                for (int j = 0; j < R; ++j) zz[j] += qi * xc[j], aa[j] += hh * xc[j];
            }
            for (int j = 0; j < R; ++j) {
                z[size_t(j) * V + v] = float(zz[j]);
                a1[size_t(j) * V + v] = float(sv.x * 256.0 * aa[j]);
                ep[size_t(j) * V + v] = float(sv.x * (std::min(double(sv.y) * n2[j], 128.0 * n1[j]) + 2.14 * n1[j]));
            }
            for (int c = 0; c < NC; ++c) {
                if (c == 0)
                    for (int b = 0; b < H; b += 16) nvfp4_block(&w[b], scale2, &s[b]);
                else
                    for (int b = 0; b < H; b += 32) q2_block(&w[b], &s[b]);
                double eb[NB] = {}, erest = 0, et = 0;
                for (int i = 0; i < H; ++i) {
                    e[i] = q[i] - s[i];
                    const double ee = double(e[i]) * e[i];
                    eb[i / (H / NB)] += ee, et += ee;
                    if (!inS[i]) erest += ee;
                }
                enorm[c][v] = std::sqrt(et);
                double ya[R] = {}, ea[R] = {};
                for (int i = 0; i < H; ++i) {
                    const double si = s[i];
                    const double* xc = &xt[size_t(i) * R];
                    for (int j = 0; j < R; ++j) ya[j] += si * xc[j];
                }
                for (int i = 0; i < NS; ++i) {
                    const double ei = e[ord[i]];
                    const double* xc = &xt[size_t(ord[i]) * R];
                    for (int j = 0; j < R; ++j) ea[j] += ei * xc[j];
                }
                for (int j = 0; j < R; ++j) {
                    const double yy = ya[j], es = ea[j];
                    double blk = 0;
                    for (int b = 0; b < NB; ++b) blk += std::sqrt(eb[b]) * nb[size_t(j) * NB + b];
                    const double slack = 1e-3 * std::fabs(yy) + 1e-3;   // f32 sums of the screen (generous)
                    y[c][size_t(j) * V + v] = float(yy);
                    bcs[c][size_t(j) * V + v] = float(std::sqrt(et) * n2[j] + slack);
                    bblk[c][size_t(j) * V + v] = float(blk + slack);
                    bout[c][size_t(j) * V + v] = float(std::fabs(es) + std::sqrt(erest) * nrest[j] + slack);
                }
            }
        }
    });
    {
        std::vector<double> e0 = enorm[0], e1 = enorm[1];
        std::sort(e0.begin(), e0.end()), std::sort(e1.begin(), e1.end());
        std::printf("INFO ||q - s||_2 per id: NVFP4 median %.4g max %.4g; Q2 median %.4g max %.4g\n", e0[V / 2], e0[V - 1],
                    e1[V / 2], e1[V - 1]);
    }
    auto kth_largest = [](std::vector<float> v, int k) {
        std::nth_element(v.begin(), v.begin() + (k - 1), v.end(), std::greater<float>());
        return v[k - 1];
    };
    for (int K : {1, 20}) {
        Stat ref, sym[NC][3], seed[NC][3];
        std::vector<float> lo(V), up(V);
        for (int j = 0; j < R; ++j) {
            const size_t o = size_t(j) * V;
            for (int v = 0; v < V; ++v) lo[v] = a1[o + v] - ep[o + v];
            const float tau0 = kth_largest(lo, K);
            int c0 = 0;
            for (int v = 0; v < V; ++v) c0 += a1[o + v] + ep[o + v] >= tau0;
            ref.add(c0);
            for (int c = 0; c < NC; ++c) {
                // seeds: 2K best y, exact z, thr = K-th largest
                std::vector<int> id(V);
                for (int v = 0; v < V; ++v) id[v] = v;
                const int ns = 2 * K;
                std::partial_sort(id.begin(), id.begin() + ns, id.end(), [&](int p, int q) { return y[c][o + p] > y[c][o + q]; });
                std::vector<float> zs(ns);
                for (int i = 0; i < ns; ++i) zs[i] = z[o + id[i]];
                const float thr = kth_largest(zs, K);
                const std::vector<float>* bs[3] = {&bcs[c], &bblk[c], &bout[c]};
                for (int b = 0; b < 3; ++b) {
                    const std::vector<float>& bb = *bs[b];
                    for (int v = 0; v < V; ++v) lo[v] = y[c][o + v] - bb[o + v];
                    const float tau = kth_largest(lo, K);
                    int cs = 0, cd = 0;
                    for (int v = 0; v < V; ++v) {
                        const float u = y[c][o + v] + bb[o + v];
                        cs += u >= tau, cd += u >= thr;
                    }
                    sym[c][b].add(cs), seed[c][b].add(cd);
                }
            }
        }
        std::printf("K = %d, 34 real rows: head2 today (high plane)  %s\n", K, ref.str().c_str());
        const char* cn[NC] = {"NVFP4", "Q2   "}, *bn[3] = {"cs ", "blk", "out"};
        for (int c = 0; c < NC; ++c)
            for (int b = 0; b < 3; ++b)
                std::printf("  %s %s  sym: %s | seed: %s\n", cn[c], bn[b], sym[c][b].str().c_str(), seed[c][b].str().c_str());
    }
    return 0;
}
