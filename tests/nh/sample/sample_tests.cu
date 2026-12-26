// sample_tests.cu - nh_sample_tests: src/nh/sample against CPU references: greedy = argmax with ties (and rows of
// near-ties that take the fallback), draw frequencies against the target distribution after top-k / top-p / min-p /
// temperature (chi-square), penalties (greedy exact over the whole vocabulary; a penalized distribution), logprobs
// against a double log-softmax, the prompt_end rule, seeds; on the N1X the rows of a verify step in one call against a
// call each. Then microseconds per call inside a CUDA graph. Exits 0/1.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <vector>

#include "src/nh/sample/sample.h"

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

constexpr int kV = 131072;     // the model's vocabulary
constexpr int kIds = 1 << 17;  // positions in the test's id buffer
constexpr int kRec = 1 << 16;
constexpr int kGraphCalls = 100;

int g_failures = 0;

void report(bool ok, const char* line) {
    std::printf("  %s %s\n", ok ? "PASS" : "FAIL", line);
    if (!ok) ++g_failures;
}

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

struct Dev {
    float* logits = nullptr;
    SampleParams* prm = nullptr;
    int* ids = nullptr;
    int* pos = nullptr;
    int* pend = nullptr;
    SampleOut* out = nullptr;     // mapped host memory
    SampleOut* out_d = nullptr;   // its device address
    int* rec = nullptr;
    int* rec_n = nullptr;
    cudaStream_t s{};
};

// Appends the last call's token to rec (the distribution tests keep ids untouched, so the token is taken from out).
__global__ void record_kernel(const SampleOut* out, int* rec, int* n) {
    const int i = *n;
    rec[i] = *reinterpret_cast<const volatile int*>(&out->token);
    *n = i + 1;
}

SampleParams base_params() {
    SampleParams p{};
    p.temperature = 1.0f;
    p.top_p = 1.0f;
    p.min_p = 0.0f;
    p.top_k = 0;
    p.seed = 42;
    p.presence = 0.0f;
    p.frequency = 0.0f;
    p.repetition = 1.0f;
    p.last_n = 64;
    p.top_logprobs = -1;
    p.step = 0;
    return p;
}

void put_int(int* d, int v) { CK(cudaMemcpy(d, &v, 4, cudaMemcpyHostToDevice)); }
int get_int(const int* d) {
    int v = 0;
    CK(cudaMemcpy(&v, d, 4, cudaMemcpyDeviceToHost));
    return v;
}
void put_logits(Dev& d, const std::vector<float>& lg) {
    CK(cudaMemcpy(d.logits, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
}
void put_params(Dev& d, const SampleParams& p) { CK(cudaMemcpy(d.prm, &p, sizeof p, cudaMemcpyHostToDevice)); }
void call(Dev& d, int vocab) {
    sample_next(d.logits, vocab, d.prm, d.ids, d.pos, d.pend, d.out_d, d.s);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(d.s));
}

cudaGraphExec_t make_graph(Dev& d, int vocab, bool record) {
    CK(cudaStreamBeginCapture(d.s, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < kGraphCalls; ++i) {
        sample_next(d.logits, vocab, d.prm, d.ids, d.pos, d.pend, d.out_d, d.s);
        if (record) record_kernel<<<1, 1, 0, d.s>>>(d.out_d, d.rec, d.rec_n);
    }
    cudaGraph_t g = nullptr;
    CK(cudaStreamEndCapture(d.s, &g));
    cudaGraphExec_t e = nullptr;
    CK(cudaGraphInstantiate(&e, g, 0));
    CK(cudaGraphDestroy(g));
    return e;
}

// ------------------------------------------------------------------------------------------------ CPU references
bool better(const std::vector<float>& l, int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); }

// NaN counts as -inf, as on the GPU
int cpu_argmax(const std::vector<float>& l) {
    int b = 0;
    float bv = -INFINITY;
    for (int i = 0; i < static_cast<int>(l.size()); ++i)
        if (l[i] > bv) {
            bv = l[i];
            b = i;
        }
    return b;
}

float penalize(float x, int c, const SampleParams& P) {
    if (c <= 0) return x;
    if (x <= 0.0f) x *= P.repetition;
    else x /= P.repetition;
    x -= static_cast<float>(c) * P.frequency + static_cast<float>(c > 0) * P.presence;
    return x;
}

std::map<int, int> window_counts(const std::vector<int>& ids, int pos, int last_n) {
    std::map<int, int> c;
    const int w0 = last_n > 0 ? std::max(0, pos + 1 - last_n) : 0;
    for (int j = w0; j <= pos; ++j) ++c[ids[j]];
    return c;
}

// The documented chain: tokens that can be drawn and their probabilities. edge: the closest a top-p / min-p cut came
// to its threshold (relative), to tell a knife edge from a bug.
struct Target {
    std::vector<int> id;
    std::vector<double> p;
    double edge = 1.0;
};

Target reference(const std::vector<float>& lg, const SampleParams& P, const std::vector<int>& ids, int pos) {
    const int V = static_cast<int>(lg.size());
    int nc = std::min(kSampleCandidates, V);
    const int finite = static_cast<int>(std::count_if(lg.begin(), lg.end(), [](float x) { return x > -INFINITY; }));
    if (finite > 0) nc = std::min(nc, finite);   // -inf is never a candidate
    std::vector<int> order(V);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + nc, order.end(), [&](int a, int b) { return better(lg, a, b); });
    order.resize(nc);
    std::vector<float> l(nc);
    for (int i = 0; i < nc; ++i) l[i] = lg[order[i]];
    const bool pen = P.last_n != 0 && (P.repetition != 1.0f || P.frequency != 0.0f || P.presence != 0.0f);
    if (pen) {
        const auto cnt = window_counts(ids, pos, P.last_n);
        for (int i = 0; i < nc; ++i) {
            const auto it = cnt.find(order[i]);
            if (it != cnt.end()) l[i] = penalize(l[i], it->second, P);
        }
        std::vector<int> ix(nc);
        std::iota(ix.begin(), ix.end(), 0);
        std::sort(ix.begin(), ix.end(), [&](int a, int b) {
            return l[a] > l[b] || (l[a] == l[b] && order[a] < order[b]);
        });
        std::vector<int> o2(nc);
        std::vector<float> l2(nc);
        for (int i = 0; i < nc; ++i) {
            o2[i] = order[ix[i]];
            l2[i] = l[ix[i]];
        }
        order = o2;
        l = l2;
    }
    Target t;
    if (!(P.temperature > 0.0f)) {
        t.id = {order[0]};
        t.p = {1.0};
        return t;
    }
    const int kk = P.top_k <= 0 || P.top_k > nc ? nc : P.top_k;
    std::vector<double> e(kk), c(kk);
    for (int i = 0; i < kk; ++i) {
        e[i] = std::exp((static_cast<double>(l[i]) - static_cast<double>(l[0])) / P.temperature);
        c[i] = e[i] + (i ? c[i - 1] : 0.0);
    }
    int keep_p = kk - 1, keep_m = kk - 1;
    if (P.top_p < 1.0f) {
        const double thr = P.top_p * c[kk - 1];
        for (int i = 0; i < kk; ++i) {
            t.edge = std::min(t.edge, std::fabs(c[i] - thr) / c[kk - 1]);
            if (c[i] >= thr) {
                keep_p = i;
                break;
            }
        }
    }
    if (P.min_p > 0.0f) {
        keep_m = 0;
        for (int i = 0; i < kk; ++i) {
            t.edge = std::min(t.edge, std::fabs(e[i] - P.min_p) / P.min_p);
            if (e[i] >= P.min_p) keep_m = i;
        }
    }
    const int keep = std::min(keep_p, keep_m);
    for (int i = 0; i <= keep; ++i)
        if (e[i] > 0.0) {
            t.id.push_back(order[i]);
            t.p.push_back(e[i] / c[keep]);
        }
    return t;
}

// ------------------------------------------------------------------------------------------------ distributions
// Wilson-Hilferty: the chi-square value with upper tail 1e-5 (z = 4.265).
double chi2_limit(int df) {
    const double a = 2.0 / (9.0 * df);
    return df * std::pow(1.0 - a + 4.265 * std::sqrt(a), 3.0);
}

// Draws `draws` tokens (a multiple of kGraphCalls) with the graph that records, from position pos0 with the prompt
// end out of reach (ids stay as uploaded), and compares their frequencies with the reference.
void dist_test(Dev& d, cudaGraphExec_t g, const std::vector<float>& lg, SampleParams P, const std::vector<int>& ids,
               int pos0, int draws, const char* name) {
    put_logits(d, lg);
    P.step = 0;
    put_params(d, P);
    put_int(d.pos, pos0);
    put_int(d.pend, INT_MAX);
    put_int(d.rec_n, 0);
    for (int i = 0; i < draws / kGraphCalls; ++i) CK(cudaGraphLaunch(g, d.s));
    CK(cudaStreamSynchronize(d.s));
    std::vector<int> rec(draws);
    CK(cudaMemcpy(rec.data(), d.rec, draws * 4, cudaMemcpyDeviceToHost));
    const Target t = reference(lg, P, ids, pos0);
    std::map<int, int> seen;
    for (int x : rec) ++seen[x];
    int outside = 0;
    for (const auto& [id, n] : seen)
        if (std::find(t.id.begin(), t.id.end(), id) == t.id.end()) outside += n;
    double chi2 = 0.0, pool_e = 0.0, pool_o = 0.0, maxdiff = 0.0;
    int df = -1;
    for (size_t i = 0; i < t.id.size(); ++i) {
        const double ex = t.p[i] * draws;
        const auto it = seen.find(t.id[i]);
        const double ob = it == seen.end() ? 0.0 : it->second;
        maxdiff = std::max(maxdiff, std::fabs(ob / draws - t.p[i]));
        if (ex >= 5.0) {
            chi2 += (ob - ex) * (ob - ex) / ex;
            ++df;
        } else {
            pool_e += ex;
            pool_o += ob;
        }
    }
    bool pool_ok = true;
    if (pool_e >= 5.0) {
        chi2 += (pool_o - pool_e) * (pool_o - pool_e) / pool_e;
        ++df;
    } else {
        pool_ok = pool_o <= pool_e + 5.0 * std::sqrt(pool_e) + 5.0;
    }
    const double lim = df > 0 ? chi2_limit(df) : 0.0;
    const bool ok = outside == 0 && pool_ok && (df <= 0 || chi2 <= lim);
    char line[320];
    std::snprintf(line, sizeof line,
                  "draw %-34s %d draws, %zu tokens can be drawn: chi2 %.1f (df %d, limit %.1f), max |f - p| %.4f, "
                  "outside the set %d, closest cut %.1e",
                  name, draws, t.id.size(), chi2, df, lim, maxdiff, outside, t.edge);
    report(ok, line);
}

// The model-like test row: 10 large logits at random ids over noise far below (their tail mass is ~1e-5).
std::vector<float> peaked_row(Rng& r, std::vector<int>* big_ids) {
    static const float big[10] = {9.0f, 8.6f, 8.3f, 8.1f, 7.7f, 7.2f, 6.9f, 6.4f, 6.0f, 5.1f};
    std::vector<float> lg(kV);
    for (auto& x : lg) x = static_cast<float>(-15.0 + r.gauss());
    big_ids->clear();
    while (big_ids->size() < 10) {
        const int id = r.below(kV);
        if (std::find(big_ids->begin(), big_ids->end(), id) == big_ids->end()) big_ids->push_back(id);
    }
    for (int i = 0; i < 10; ++i) lg[(*big_ids)[i]] = big[i];
    return lg;
}

// ------------------------------------------------------------------------------------------------ logprobs
struct Soft {
    double lse;
    std::vector<int> top;
};
Soft cpu_soft(const std::vector<float>& lg, int ntop) {
    double m = -INFINITY;
    for (float x : lg) m = std::max(m, static_cast<double>(x));
    double s = 0.0;
    for (float x : lg) s += std::exp(static_cast<double>(x) - m);
    Soft r{m + std::log(s), {}};
    std::vector<int> order(lg.size());
    std::iota(order.begin(), order.end(), 0);
    const int n = std::min<int>(ntop, static_cast<int>(lg.size()));
    std::partial_sort(order.begin(), order.begin() + n, order.end(), [&](int a, int b) { return better(lg, a, b); });
    r.top.assign(order.begin(), order.begin() + n);
    return r;
}

// Checks out's top list and the chosen token's logprob against the CPU; returns the worst abs error (or 1e9 on a
// wrong id or count).
double check_logprobs(const Dev& d, const std::vector<float>& lg, int want_n) {
    const Soft c = cpu_soft(lg, want_n);
    const SampleOut& o = *d.out;
    if (o.n_top != want_n) return 1e9;
    double worst = std::fabs(o.logprob - (lg[o.token] - c.lse));
    for (int i = 0; i < want_n; ++i) {
        if (o.top_ids[i] != c.top[i]) return 1e9;
        worst = std::max(worst, std::fabs(o.top_logprobs[i] - (lg[c.top[i]] - c.lse)));
    }
    return worst;
}

// ------------------------------------------------------------------------------------------------ the shape of
// argmax_next (src/nh/kernels.cu), for the timing's scale: 128 blocks of 1024 threads, then one thread.
__device__ float g_bv[128];
__device__ int g_bi[128];
__global__ void __launch_bounds__(1024) base_part(const float* __restrict__ logits) {
    const int per = kV / 128;
    float bv = -3.4e38f;
    int bi = 0;
    for (int i = blockIdx.x * per + threadIdx.x; i < (blockIdx.x + 1) * per; i += blockDim.x)
        if (logits[i] > bv) {
            bv = logits[i];
            bi = i;
        }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    if ((threadIdx.x & 31) == 0) {
        sv[threadIdx.x >> 5] = bv;
        si[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 32; ++w)
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
                bv = sv[w];
                bi = si[w];
            }
        g_bv[blockIdx.x] = bv;
        g_bi[blockIdx.x] = bi;
    }
}
__global__ void base_final(int* ids, int* pos, const int* prompt_end, int* host_out) {
    float bv = g_bv[0];
    int bi = g_bi[0];
    for (int b = 1; b < 128; ++b)
        if (g_bv[b] > bv || (g_bv[b] == bv && g_bi[b] < bi)) {
            bv = g_bv[b];
            bi = g_bi[b];
        }
    const int p = *pos;
    if (p + 1 >= *prompt_end) ids[p + 1] = bi;
    *host_out = bi;
    __threadfence_system();
    *pos = p + 1;
}

double time_graph(Dev& d, cudaGraphExec_t g, int pos0) {
    put_int(d.pos, pos0);
    for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(g, d.s));
    CK(cudaStreamSynchronize(d.s));
    put_int(d.pos, pos0);
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    constexpr int kLaunches = 10;
    CK(cudaEventRecord(a, d.s));
    for (int i = 0; i < kLaunches; ++i) CK(cudaGraphLaunch(g, d.s));
    CK(cudaEventRecord(b, d.s));
    CK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return ms * 1000.0 / (kLaunches * kGraphCalls);
}

}  // namespace

int main() {
    CK(cudaSetDevice(0));
    CK(cudaSetDeviceFlags(cudaDeviceMapHost));
    Dev d;
    CK(cudaStreamCreateWithFlags(&d.s, cudaStreamNonBlocking));
    CK(cudaMalloc(&d.logits, kV * 4));
    CK(cudaMalloc(&d.prm, sizeof(SampleParams)));
    CK(cudaMalloc(&d.ids, kIds * 4));
    CK(cudaMalloc(&d.pos, 4));
    CK(cudaMalloc(&d.pend, 4));
    CK(cudaMalloc(&d.rec, kRec * 4));
    CK(cudaMalloc(&d.rec_n, 4));
    CK(cudaHostAlloc(&d.out, sizeof(SampleOut), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&d.out_d, d.out, 0));
    CK(cudaMemset(d.ids, 0, kIds * 4));
    Rng rng{0x9E3779B97F4A7C15ull};
    char line[320];

    // ---------------------------------------------------------------------------------------- 1. greedy
    std::printf("1. greedy (temperature 0) = CPU argmax, ties to the lower id; top-k/p, min-p and seed ignored\n");
    {
        int wrong = 0, rows = 0, ids_wrong = 0, fallbacks = 0, second = 0;
        auto greedy_row = [&](const std::vector<float>& lg, int vocab) {
            SampleParams P = base_params();
            P.temperature = 0.0f;
            P.top_k = 1 + rng.below(50);
            P.top_p = 0.5f;
            P.min_p = 0.2f;
            P.seed = rng.next();
            P.step = static_cast<uint32_t>(rng.next());
            P.top_logprobs = 5;
            put_logits(d, lg);
            put_params(d, P);
            put_int(d.pos, 0);
            put_int(d.pend, 0);
            call(d, vocab);
            const int want = cpu_argmax(lg);
            wrong += d.out->token != want;
            ids_wrong += get_int(d.ids + 1) != want || get_int(d.pos) != 1;
            SampleStats st{};
            CK(sample_stats(&st));
            fallbacks += st.fallback;
            second += st.g1 > 1024 && st.g2 <= 1024 && !st.fallback;
            ++rows;
        };
        std::vector<float> lg(kV);
        for (int r = 0; r < 120; ++r) {   // gaussian rows, the maximum copied to 0..3 other ids
            for (auto& x : lg) x = static_cast<float>(3.0 * rng.gauss());
            const int am = cpu_argmax(lg);
            const int copies = r % 4;
            for (int c = 0; c < copies; ++c) lg[rng.below(kV)] = lg[am];
            greedy_row(lg, kV);
        }
        for (int r = 0; r < 60; ++r) {   // values on a 0.5 grid: many ties at the maximum
            for (auto& x : lg) x = static_cast<float>(std::round(4.0 * rng.gauss()) * 0.5);
            greedy_row(lg, kV);
        }
        std::fill(lg.begin(), lg.end(), 1.25f);   // all equal: token 0
        greedy_row(lg, kV);
        std::fill(lg.begin(), lg.end(), 0.0f);    // -0 and +0 tie
        for (int i = 0; i < 7; ++i) lg[i] = -0.0f;
        greedy_row(lg, kV);
        for (auto& x : lg) x = static_cast<float>(rng.gauss());   // maximum at the last id
        lg[kV - 1] = 100.0f;
        greedy_row(lg, kV);
        for (auto& x : lg) x = static_cast<float>(rng.gauss());   // 3000 near-ties at the top (one 24-bit bin)
        for (int i = 0; i < 3000; ++i) lg[rng.below(kV)] = 7.0f + static_cast<float>(rng.uni()) * 1e-5f;
        greedy_row(lg, kV);
        for (int r = 0; r < 4; ++r) {   // a common offset: the first level's bin holds half the row, the second runs
            for (auto& x : lg) x = static_cast<float>(20.0 + 0.5 * rng.gauss());
            greedy_row(lg, kV);
        }
        for (int f : {1, 10, 300}) {   // masked rows: f logits above -inf
            std::fill(lg.begin(), lg.end(), -INFINITY);
            for (int i = 0; i < f; ++i) lg[rng.below(kV)] = static_cast<float>(rng.gauss());
            greedy_row(lg, kV);
        }
        for (auto& x : lg) x = static_cast<float>(rng.gauss());   // NaNs, one at id 0 and one above the maximum's id
        lg[0] = NAN;
        lg[kV - 5] = NAN;
        greedy_row(lg, kV);
        for (int vocab : {1, 200, 1031, 50000}) {   // other vocabulary sizes
            std::vector<float> s(vocab);
            for (int r = 0; r < 5; ++r) {
                for (auto& x : s) x = static_cast<float>(std::round(3.0 * rng.gauss()));
                greedy_row(s, vocab);
            }
        }
        std::snprintf(line, sizeof line, "%d rows (vocab 131072, 1, 200, 1031, 50000; offset 20; masked to 1/10/300 finite; NaNs): "
                      "%d wrong tokens, %d wrong ids[pos+1]/pos; %d rows took the second radix level, %d the near-tie fallback",
                      rows, wrong, ids_wrong, second, fallbacks);
        report(wrong == 0 && ids_wrong == 0 && second >= 4 && fallbacks >= 2, line);
    }

    // ---------------------------------------------------------------------------------------- 2. draws
    std::printf("2. draw frequencies against the CPU target distribution (20000 draws each, 1e-5 chi-square limit)\n");
    cudaGraphExec_t g_rec = make_graph(d, kV, true);
    cudaGraphExec_t g_rec200 = make_graph(d, 200, true);
    std::vector<int> big;
    const std::vector<float> peak = peaked_row(rng, &big);
    std::vector<int> no_ids(kIds, 0);
    {
        SampleParams P = base_params();
        P.last_n = 0;
        dist_test(d, g_rec, peak, P, no_ids, 10, 20000, "T 1");
        P.temperature = 0.7f;
        P.top_k = 5;
        dist_test(d, g_rec, peak, P, no_ids, 10, 20000, "T 0.7, top_k 5");
        P = base_params();
        P.last_n = 0;
        P.temperature = 1.3f;
        P.top_p = 0.8f;
        dist_test(d, g_rec, peak, P, no_ids, 10, 20000, "T 1.3, top_p 0.8");
        P = base_params();
        P.last_n = 0;
        P.min_p = 0.15f;
        dist_test(d, g_rec, peak, P, no_ids, 10, 20000, "T 1, min_p 0.15");
        P = base_params();
        P.last_n = 0;
        P.temperature = 0.8f;
        P.top_k = 8;
        P.top_p = 0.9f;
        P.min_p = 0.05f;
        dist_test(d, g_rec, peak, P, no_ids, 10, 20000, "T 0.8, top_k 8, top_p 0.9, min_p 0.05");
        P = base_params();
        P.last_n = 0;
        P.temperature = 2.0f;
        P.top_p = 0.95f;
        dist_test(d, g_rec, peak, P, no_ids, 10, 20000, "T 2, top_p 0.95");
        std::vector<float> masked(kV, -INFINITY);   // a logit mask leaving 10 tokens
        for (int i = 0; i < 10; ++i) masked[big[i]] = peak[big[i]];
        P = base_params();
        P.last_n = 0;
        P.temperature = 1.2f;
        P.min_p = 0.02f;
        dist_test(d, g_rec, masked, P, no_ids, 10, 20000, "masked to 10 tokens, T 1.2, min_p 0.02");
        SampleStats st{};
        CK(sample_stats(&st));
        std::snprintf(line, sizeof line, "the masked row: %d candidates at the first level, fallback %d (the -inf "
                      "tokens are not candidates)", st.g1, st.fallback);
        report(st.g1 == 10 && st.fallback == 0, line);
        std::vector<float> off(kV);   // the second radix level finds the candidates
        for (auto& x : off) x = static_cast<float>(20.0 + 0.5 * rng.gauss());
        P = base_params();
        P.last_n = 0;
        P.temperature = 0.25f;
        dist_test(d, g_rec, off, P, no_ids, 10, 20000, "offset 20 (second level), T 0.25");
        CK(sample_stats(&st));
        std::snprintf(line, sizeof line, "the offset row: %d logits after the first level, %d after the second, "
                      "fallback %d", st.g1, st.g2, st.fallback);
        report(st.g1 > 1024 && st.g2 <= 1024 && st.fallback == 0, line);
        std::vector<float> s(200);   // the whole vocabulary is the candidate set
        for (auto& x : s) x = static_cast<float>(rng.gauss());
        P = base_params();
        P.last_n = 0;
        P.temperature = 1.5f;
        dist_test(d, g_rec200, s, P, no_ids, 10, 20000, "vocab 200, T 1.5 (all 200)");
    }

    // ---------------------------------------------------------------------------------------- 3. penalties
    std::printf("3. penalties (repeat, then frequency and presence, as llama.cpp)\n");
    {
        int wrong = 0, changed = 0, cases = 0;
        std::vector<float> lg(kV);
        std::vector<int> ids(kIds, 0);
        for (int c = 0; c < 200; ++c) {
            for (auto& x : lg) x = static_cast<float>(-8.0 + 1.5 * rng.gauss());
            std::vector<int> peaks(30);
            for (auto& id : peaks) {
                id = rng.below(kV);
                lg[id] = static_cast<float>(-3.0 + 6.0 * rng.uni());
            }
            const int at = 500 + rng.below(300);
            for (int j = 0; j <= at; ++j) ids[j] = rng.uni() < 0.7 ? peaks[rng.below(30)] : rng.below(kV);
            SampleParams P = base_params();
            P.temperature = 0.0f;
            static const int lasts[5] = {1, 8, 64, 257, -1};
            P.last_n = lasts[c % 5];
            P.presence = c % 7 == 1 ? 0.0f : static_cast<float>(1.5 * rng.uni());
            P.frequency = c % 7 == 2 ? 0.0f : static_cast<float>(0.5 * rng.uni());
            P.repetition = c % 7 == 3 ? 1.0f : static_cast<float>(1.0 + 0.8 * rng.uni());
            // the CPU over the whole vocabulary, no candidate set
            const auto cnt = window_counts(ids, at, P.last_n);
            std::vector<float> pl = lg;
            for (const auto& [id, n] : cnt) pl[id] = penalize(pl[id], n, P);
            const int want = cpu_argmax(pl);
            changed += want != cpu_argmax(lg);
            put_logits(d, lg);
            put_params(d, P);
            CK(cudaMemcpy(d.ids, ids.data(), (at + 1) * 4, cudaMemcpyHostToDevice));
            put_int(d.pos, at);
            put_int(d.pend, 0);
            call(d, kV);
            wrong += d.out->token != want;
            ++cases;
        }
        std::snprintf(line, sizeof line, "greedy with penalties, %d cases (last_n 1/8/64/257/all, logits of both "
                      "signs): %d wrong; the penalties changed the winner in %d", cases, wrong, changed);
        report(wrong == 0 && changed > 50, line);

        // a fixed window: ids periodic with period last_n, so every position's window holds the same counts
        std::vector<int> pid(kIds);
        const int period[16] = {big[0], big[0], big[0], big[1], big[1], big[2], big[5], big[5],
                                big[5], big[5], 17, 4242, 99999, 123456, 77, 31337};
        for (int j = 0; j < kIds; ++j) pid[j] = period[j % 16];
        CK(cudaMemcpy(d.ids, pid.data(), kIds * 4, cudaMemcpyHostToDevice));
        SampleParams P = base_params();
        P.last_n = 16;
        P.presence = 0.4f;
        P.frequency = 0.25f;
        P.repetition = 1.3f;
        dist_test(d, g_rec, peak, P, pid, 100, 20000, "penalized, T 1");
        P.temperature = 0.9f;
        P.top_k = 6;
        P.top_p = 0.92f;
        dist_test(d, g_rec, peak, P, pid, 100, 20000, "penalized, T 0.9, top_k 6, top_p 0.92");
    }

    // ---------------------------------------------------------------------------------------- 4. logprobs
    std::printf("4. logprobs against a double log-softmax over the whole vocabulary\n");
    {
        double worst = 0.0;
        int rows = 0;
        std::vector<float> lg(kV);
        auto lp_row = [&](const std::vector<float>& row, int vocab, int top, int want_n) {
            SampleParams P = base_params();
            P.top_logprobs = top;
            P.seed = rng.next();
            put_logits(d, row);
            put_params(d, P);
            put_int(d.pos, 0);
            put_int(d.pend, 0);
            call(d, vocab);
            worst = std::max(worst, check_logprobs(d, row, want_n));
            ++rows;
        };
        for (int r = 0; r < 60; ++r) {
            for (auto& x : lg) x = static_cast<float>(4.0 * rng.gauss());
            std::vector<int> order(kV);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + 30, order.end(),
                              [&](int a, int b) { return better(lg, a, b); });
            for (int c = 0; c < 6; ++c) lg[rng.below(kV)] = lg[order[rng.below(30)]];   // ties in the top list
            lp_row(lg, kV, 20, 20);
        }
        std::fill(lg.begin(), lg.end(), 1.25f);
        lp_row(lg, kV, 20, 20);
        for (auto& x : lg) x = static_cast<float>(rng.gauss());
        for (int i = 0; i < 3000; ++i) lg[rng.below(kV)] = 7.0f + static_cast<float>(rng.uni()) * 1e-5f;
        lp_row(lg, kV, 20, 20);
        for (int i = 0; i < 3000; ++i) lg[rng.below(kV)] = 7.0f;   // exact ties across the fallback's levels
        lp_row(lg, kV, 20, 20);
        for (auto& x : lg) x = static_cast<float>(4.0 * rng.gauss());
        lp_row(lg, kV, -1, 0);
        lp_row(lg, kV, 0, 0);
        lp_row(lg, kV, 7, 7);
        lp_row(lg, kV, 25, 20);
        std::vector<float> s(10);
        for (auto& x : s) x = static_cast<float>(rng.gauss());
        lp_row(s, 10, 20, 10);
        for (int r = 0; r < 3; ++r) {
            for (auto& x : lg) x = static_cast<float>(20.0 + 0.5 * rng.gauss());
            lp_row(lg, kV, 20, 20);
        }
        std::fill(lg.begin(), lg.end(), -INFINITY);   // masked to 12 tokens: 12 listed
        for (int i = 0; i < 12; ++i) lg[rng.below(kV)] = static_cast<float>(rng.gauss());
        lp_row(lg, kV, 20, 12);
        std::snprintf(line, sizeof line, "%d rows (ties in the top list, all equal, near-ties, n_top -1/0/7/25, "
                      "vocab 10, offset 20, masked to 12): worst |logprob error| %.2e (limit 1e-4; 1e9 = wrong id or count)", rows, worst);
        report(worst <= 1e-4, line);
    }

    // ---------------------------------------------------------------------------------------- 5. prompt rule
    std::printf("5. the prompt_end rule and the position\n");
    {
        std::vector<float> lg(kV);
        for (auto& x : lg) x = static_cast<float>(rng.gauss());
        lg[777] = 50.0f;
        put_logits(d, lg);
        SampleParams P = base_params();
        P.temperature = 0.0f;
        put_params(d, P);
        std::vector<int> init(16);
        for (int i = 0; i < 16; ++i) init[i] = 1000 + i;
        CK(cudaMemcpy(d.ids, init.data(), 16 * 4, cudaMemcpyHostToDevice));
        put_int(d.pos, 2);
        put_int(d.pend, 5);
        bool ok = true;
        for (int k = 0; k < 5; ++k) {
            call(d, kV);
            ok = ok && get_int(d.pos) == 3 + k && d.out->token == 777;
        }
        std::vector<int> got(16);
        CK(cudaMemcpy(got.data(), d.ids, 16 * 4, cudaMemcpyDeviceToHost));
        // positions 3 and 4 are the prompt's (< 5); 5, 6, 7 written; the rest untouched
        for (int i = 0; i < 16; ++i) ok = ok && got[i] == (i >= 5 && i <= 7 ? 777 : 1000 + i);
        SampleParams back{};
        CK(cudaMemcpy(&back, d.prm, sizeof back, cudaMemcpyDeviceToHost));
        ok = ok && back.step == 5;
        report(ok, "pos 2, prompt_end 5, five calls: pos 3..7, ids[3..4] kept, ids[5..7] written, ids[8..] untouched, "
                   "out every call, step 0 -> 5");
    }

    // ---------------------------------------------------------------------------------------- 6. seeds
    std::printf("6. seeds: the same seed and step give the same tokens\n");
    {
        auto run = [&](uint64_t seed) {
            SampleParams P = base_params();
            P.last_n = 0;
            P.seed = seed;
            put_logits(d, peak);
            put_params(d, P);
            put_int(d.pos, 10);
            put_int(d.pend, INT_MAX);
            put_int(d.rec_n, 0);
            for (int i = 0; i < 20; ++i) CK(cudaGraphLaunch(g_rec, d.s));
            CK(cudaStreamSynchronize(d.s));
            std::vector<int> r(2000);
            CK(cudaMemcpy(r.data(), d.rec, 2000 * 4, cudaMemcpyDeviceToHost));
            SampleParams back{};
            CK(cudaMemcpy(&back, d.prm, sizeof back, cudaMemcpyDeviceToHost));
            if (back.step != 2000) r[0] = -1;
            return r;
        };
        const auto a = run(1234), b = run(1234), c = run(1235);
        int diff_ab = 0, diff_ac = 0;
        for (int i = 0; i < 2000; ++i) {
            diff_ab += a[i] != b[i];
            diff_ac += a[i] != c[i];
        }
        std::snprintf(line, sizeof line, "2000 draws: seed 1234 twice differ in %d, seed 1234 / 1235 differ in %d "
                      "(about 1500 expected); step counted to 2000", diff_ab, diff_ac);
        report(diff_ab == 0 && diff_ac > 1200 && a[0] >= 0, line);
    }

#ifdef NIBBLER_N1X
    // ---------------------------------------------------------------------------------------- rows at once
    std::printf("7. sample_rows over 1 .. 64 rows, over 100 and 128 in two calls, = as many sample_next calls, every output, bit for bit\n");
    {
        constexpr int kR = 2 * kSampleRows, kStart = 300;
        float* rl = nullptr;
        SampleOut *o = nullptr, *o_d = nullptr;
        CK(cudaMalloc(&rl, static_cast<size_t>(kR) * kV * 4));
        CK(cudaHostAlloc(&o, kR * sizeof(SampleOut), cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&o_d, o, 0));
        std::vector<float> lg(static_cast<size_t>(kR) * kV);
        for (int t = 0; t < kR; ++t) {   // plain rows between the select's special cases
            float* l = lg.data() + static_cast<size_t>(t) * kV;
            const int kind = t % 6;
            for (int i = 0; i < kV; ++i)
                l[i] = kind == 1 ? static_cast<float>(20.0 + 0.5 * rng.gauss())   // the second radix level
                     : kind == 3 ? -INFINITY : static_cast<float>(2.5 * rng.gauss());
            if (kind == 3) for (int i = 0; i < 10; ++i) l[rng.below(kV)] = static_cast<float>(rng.gauss());
            if (t == 5) std::fill(l, l + kV, 1.25f);   // the fallback
        }
        CK(cudaMemcpy(rl, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
        std::vector<int> ids(kStart + kR + 8), got[2];
        for (int t = 0; t < static_cast<int>(ids.size()); ++t) ids[t] = t % 3 ? rng.below(kV) : ids[t / 2];
        int calls = 0, wrong = 0;
        for (const int rows : {1, 2, 5, 8, 33, 64, 100, 128})
            for (int mode = 0; mode < 4; ++mode) {
                SampleParams P = base_params(), after[2];
                P.temperature = mode & 1 ? 0.8f : 0.0f;
                P.top_p = 0.95f;
                P.last_n = mode & 2 ? 200 : 0;
                P.repetition = 1.1f;
                P.presence = 0.4f;
                P.frequency = 0.2f;
                P.top_logprobs = 5 * mode;
                P.step = 77;
                std::vector<SampleOut> seen[2];
                int at[2];
                for (int way = 0; way < 2; ++way) {
                    CK(cudaMemcpy(d.ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
                    put_params(d, P);
                    put_int(d.pos, kStart);
                    put_int(d.pend, kStart + rows);   // the rows' own ids are given, as drafts are
                    std::memset(o, 0, kR * sizeof(SampleOut));
                    if (way)
                        for (int t = 0; t < rows; t += kSampleRows)
                            sample_rows(rl + static_cast<size_t>(t) * kV, kV, std::min(kSampleRows, rows - t), d.prm, d.ids, d.pos, d.pend, o_d + t, d.s);
                    else
                        for (int t = 0; t < rows; ++t)
                            sample_next(rl + static_cast<size_t>(t) * kV, kV, d.prm, d.ids, d.pos, d.pend, o_d + t, d.s);
                    CK(cudaGetLastError());
                    CK(cudaStreamSynchronize(d.s));
                    seen[way].assign(o, o + kR);
                    got[way].resize(ids.size());
                    CK(cudaMemcpy(got[way].data(), d.ids, ids.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(&after[way], d.prm, sizeof(SampleParams), cudaMemcpyDeviceToHost));
                    at[way] = get_int(d.pos);
                }
                ++calls;
                wrong += std::memcmp(seen[0].data(), seen[1].data(), kR * sizeof(SampleOut)) != 0 || got[0] != got[1] ||
                         got[1][kStart + rows] != o[rows - 1].token || std::memcmp(&after[0], &after[1], sizeof(SampleParams)) != 0 ||
                         at[0] != at[1] || at[1] != kStart + rows;
            }
        std::snprintf(line, sizeof line, "%d calls (greedy, sampled, with and without penalties): %d differ", calls, wrong);
        report(wrong == 0, line);
        {   // own: rows of different texts, each with its own parameters, seed, draw and place in the ids
            constexpr int kEach = 40;
            std::vector<SampleParams> P(kR);
            std::vector<int> at(kR), own_ids(kR * kEach);
            for (int& i : own_ids) i = rng.below(kV);
            for (int t = 0; t < kR; ++t) {
                P[t] = base_params();
                P[t].temperature = t % 2 ? 0.6f + 0.01f * static_cast<float>(t) : 0.0f;
                P[t].top_k = t % 5 ? 0 : 20;
                P[t].top_p = 0.9f;
                P[t].last_n = t % 3 ? 5 + t % 7 : 0;
                P[t].repetition = 1.1f;
                P[t].seed = 1000ull + t, P[t].step = 7u * t, P[t].top_logprobs = t % 4;
                at[t] = t * kEach + 15 + t % 20;
            }
            SampleParams* prm = nullptr;
            int *pos = nullptr, *place = nullptr;
            CK(cudaMalloc(&prm, kR * sizeof(SampleParams)));
            CK(cudaMalloc(&pos, kR * 4));
            CK(cudaMalloc(&place, own_ids.size() * 4));
            CK(cudaMemcpy(prm, P.data(), kR * sizeof(SampleParams), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(pos, at.data(), kR * 4, cudaMemcpyHostToDevice));
            int differ = 0, moved = 0;
            for (const int rows : {2, 8, 64}) {
                std::vector<SampleOut> seen[2];
                for (int way = 0; way < 2; ++way) {
                    CK(cudaMemcpy(place, own_ids.data(), own_ids.size() * 4, cudaMemcpyHostToDevice));
                    put_int(d.pend, 0);
                    std::memset(o, 0, kR * sizeof(SampleOut));
                    if (way) sample_rows(rl, kV, rows, prm, place, pos, d.pend, o_d, d.s, true);
                    else
                        for (int t = 0; t < rows; ++t) {
                            put_params(d, P[t]);
                            put_int(d.pos, at[t]);
                            sample_next(rl + static_cast<size_t>(t) * kV, kV, d.prm, place, d.pos, d.pend, o_d + t, d.s);
                            CK(cudaStreamSynchronize(d.s));
                        }
                    CK(cudaGetLastError());
                    CK(cudaStreamSynchronize(d.s));
                    seen[way].assign(o, o + kR);
                }
                for (int t = 0; t < rows; ++t) differ += std::memcmp(&seen[0][t], &seen[1][t], sizeof(SampleOut)) != 0;
                std::vector<SampleParams> back(kR);
                std::vector<int> back_at(kR);
                CK(cudaMemcpy(back.data(), prm, kR * sizeof(SampleParams), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(back_at.data(), pos, kR * 4, cudaMemcpyDeviceToHost));
                moved += std::memcmp(back.data(), P.data(), kR * sizeof(SampleParams)) != 0 || back_at != at;
            }
            CK(cudaFree(prm));
            CK(cudaFree(pos));
            CK(cudaFree(place));
            std::snprintf(line, sizeof line, "2, 8 and 64 rows with parameters and places of their own: %d rows differ, moved in %d calls", differ, moved);
            report(differ == 0 && moved == 0, line);
        }
        CK(cudaMemcpy(rl + 5ull * kV, lg.data(), kV * 4, cudaMemcpyHostToDevice));   // no fallback row in the times
        for (const int rows : {2, 8, 64}) {
            double us[2];
            for (int way = 0; way < 2; ++way) {
                put_int(d.pos, kStart);
                put_int(d.pend, INT_MAX);
                CK(cudaStreamBeginCapture(d.s, cudaStreamCaptureModeThreadLocal));
                for (int i = 0; i < 10; ++i)
                    if (way) sample_rows(rl, kV, rows, d.prm, d.ids, d.pos, d.pend, o_d, d.s);
                    else
                        for (int t = 0; t < rows; ++t)
                            sample_next(rl + static_cast<size_t>(t) * kV, kV, d.prm, d.ids, d.pos, d.pend, o_d + t, d.s);
                cudaGraph_t g = nullptr;
                CK(cudaStreamEndCapture(d.s, &g));
                cudaGraphExec_t e = nullptr;
                CK(cudaGraphInstantiate(&e, g, 0));
                CK(cudaGraphDestroy(g));
                us[way] = 1e9;
                for (int rep = 0; rep < 5; ++rep) {
                    put_int(d.pos, kStart);
                    const auto t0 = std::chrono::steady_clock::now();
                    CK(cudaGraphLaunch(e, d.s));
                    CK(cudaStreamSynchronize(d.s));
                    us[way] = std::min(us[way], std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10);
                }
                CK(cudaGraphExecDestroy(e));
            }
            std::printf("  %2d rows: one by one %7.1f us, at once %6.1f us\n", rows, us[0], us[1]);
        }
        CK(cudaFree(rl));
        CK(cudaFreeHost(o));
    }

#endif
    // ---------------------------------------------------------------------------------------- timing
    std::printf("timing: microseconds per call, CUDA graph of %d calls (ids written, as in decode)\n", kGraphCalls);
    {
        std::vector<float> lg(kV);
        for (auto& x : lg) x = static_cast<float>(2.5 * rng.gauss());
        for (int i = 0; i < 50; ++i) lg[rng.below(kV)] = static_cast<float>(10.0 + 10.0 * rng.uni());
        put_logits(d, lg);
        std::vector<int> ids(kIds);
        for (auto& x : ids) x = rng.below(kV);
        CK(cudaMemcpy(d.ids, ids.data(), kIds * 4, cudaMemcpyHostToDevice));
        put_int(d.pend, 0);
        cudaGraphExec_t g = make_graph(d, kV, false);

        // the shape of argmax_next, for scale
        CK(cudaStreamBeginCapture(d.s, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < kGraphCalls; ++i) {
            base_part<<<128, 1024, 0, d.s>>>(d.logits);
            base_final<<<1, 1, 0, d.s>>>(d.ids, d.pos, d.pend, reinterpret_cast<int*>(d.out_d));
        }
        cudaGraph_t bg = nullptr;
        CK(cudaStreamEndCapture(d.s, &bg));
        cudaGraphExec_t gb = nullptr;
        CK(cudaGraphInstantiate(&gb, bg, 0));
        CK(cudaGraphDestroy(bg));
        std::printf("  argmax_next's shape (128 x 1024 + 1 thread)          %6.2f us\n", time_graph(d, gb, 0));

        SampleParams P = base_params();
        P.temperature = 0.0f;
        P.last_n = 0;
        put_params(d, P);
        std::printf("  greedy                                                %6.2f us\n", time_graph(d, g, 0));
        SampleStats st{};
        CK(sample_stats(&st));
        P = base_params();
        P.temperature = 0.6f;
        P.top_p = 0.95f;
        P.top_k = 20;
        P.last_n = 0;
        P.top_logprobs = 5;
        put_params(d, P);
        std::printf("  T 0.6, top_p 0.95, top_k 20, 5 logprobs               %6.2f us\n", time_graph(d, g, 0));
        P.presence = 0.5f;
        P.frequency = 0.2f;
        P.repetition = 1.1f;
        P.last_n = 64;
        put_params(d, P);
        std::printf("  + penalties, last_n 64                                %6.2f us\n", time_graph(d, g, 100));
        P.last_n = 8192;
        put_params(d, P);
        std::printf("  + penalties, last_n 8192                              %6.2f us\n", time_graph(d, g, 9000));
        P.last_n = 100000;
        put_params(d, P);
        std::printf("  + penalties, last_n 100000                            %6.2f us\n", time_graph(d, g, 100000));
        std::printf("  (this row's radix levels: %d logits at or above the first threshold bin, %d after the "
                    "second, fallback %d)\n", st.g1, st.g2, st.fallback);
        for (auto& x : lg) x = static_cast<float>(20.0 + 0.5 * rng.gauss());
        put_logits(d, lg);
        P = base_params();
        P.last_n = 0;
        put_params(d, P);
        std::printf("  offset 20 (the second radix level), T 1               %6.2f us\n", time_graph(d, g, 0));
        std::fill(lg.begin(), lg.end(), -INFINITY);
        for (int i = 0; i < 10; ++i) lg[rng.below(kV)] = static_cast<float>(rng.gauss());
        put_logits(d, lg);
        std::printf("  masked to 10 tokens, T 1                              %6.2f us\n", time_graph(d, g, 0));
        std::fill(lg.begin(), lg.end(), 1.25f);
        put_logits(d, lg);
        std::printf("  all logits equal (the near-tie fallback), T 1         %6.2f us\n", time_graph(d, g, 0));
        CK(cudaGraphExecDestroy(g));
        CK(cudaGraphExecDestroy(gb));
    }

    CK(cudaGraphExecDestroy(g_rec));
    CK(cudaGraphExecDestroy(g_rec200));
    std::printf("%s (%d failed)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
