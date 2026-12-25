// cores_tests.cpp - nh_cores_tests: the cores' half of the routed experts (src/nh/cpu_moe.h) without a GPU. The 4-bit
// products against a double sum over the decoded weights; the pool behind the job word, as the GPU uses it, against
// those products bit for bit; a prompt chunk's rows (RowsJob) with few and with many rows an expert; the read-ahead;
// a job that finds the pool parked. Prints a hash of every result: the same number on every machine whose products
// round alike (the laptop, its x64 code under emulation, its code on Arm: tools/check4070.ps1 compares them).
#ifdef _WIN32
#include <windows.h>
#else
#include "src/sys/linux.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "src/nh/cpu_moe.h"

using namespace fp4::nh;

namespace {

#ifndef _WIN32
void SwitchToThread() { fp4::sys::yield_thread(); }
void Sleep(unsigned ms) { fp4::sys::sleep_ms(ms); }
#endif

int g_failed = 0, g_checks = 0;
uint64_t g_hash = 1469598103934665603ull;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_failed;
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
}
void hash(const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) g_hash = (g_hash ^ b[i]) * 1099511628211ull;
}

struct Rng {
    uint64_t s;
    uint32_t next() {
        s ^= s << 13, s ^= s >> 7, s ^= s << 17;
        return static_cast<uint32_t>(s >> 32);
    }
    float unit() { return static_cast<float>(next() >> 8) * (1.0f / 16777216.0f); }   // [0, 1)
};

double e2m1(int c) {
    static constexpr double v[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    return c & 8 ? -v[c & 7] : v[c & 7];
}
double e4m3(int b) {   // positive ones only, as block scales are
    const int e = (b >> 3) & 15, m = b & 7;
    return e == 0 ? 0.0 : std::ldexp(1.0 + m / 8.0, e - 7);
}

struct Mat {
    std::vector<uint8_t> nib, scl;
    R8 r;
    // the decoded weight of row n, input k (nh.h, the R8 layout)
    double at(int n, int k) const {
        const size_t blk = static_cast<size_t>(n / 8) * (r.k / 16) + k / 16;
        const uint8_t b = nib[blk * kR8Block + (k % 16) / 4 * 16 + (n % 4) * 4 + k % 4];
        return e2m1(n % 8 < 4 ? b & 15 : b >> 4) * e4m3(scl[blk * kR8Scales + n % 8]) * r.gscale;
    }
};

Mat make(int n, int k, float gscale, Rng& g) {
    Mat m;
    m.nib.resize(r8_nib_bytes(n, k));
    m.scl.resize(r8_scl_bytes(n, k));
    for (auto& b : m.nib) b = static_cast<uint8_t>(g.next());
    // E4M3 from 2^-6 up (no denormals: the checkpoint's scales have none that matter, the kernels read them as 0..)
    for (auto& b : m.scl) b = static_cast<uint8_t>(8 + g.next() % 104);
    m.r = {m.nib.data(), m.scl.data(), gscale, n, k};
    return m;
}

struct Quant {
    std::vector<int8_t> q;
    std::vector<int32_t> c;
    std::vector<uint8_t> a;
    std::vector<float> s;
};

// ---------------------------------------------------------------------------------------------- products

void products(const Mat& m, bool is_signed, Rng& g) {
    const int k = m.r.k, groups = m.r.n / 8;
    std::vector<Quant> x(kMaxRows);
    std::vector<std::vector<float>> in(kMaxRows, std::vector<float>(k));
    for (int r = 0; r < kMaxRows; ++r) {
        for (int i = 0; i < k; ++i) {
            // One draw a statement: within one expression the compilers draw in different orders, and then the hash differs
            const float scale = std::ldexp(1.0f, static_cast<int>(g.next() % 9) - 4);
            const float v = (g.unit() - 0.5f) * scale;
            in[r][i] = is_signed ? v : std::max(v, 0.0f);   // relu^2 has zeros, whole blocks of them too
        }
        if (!is_signed) std::fill_n(in[r].begin() + 32, 16, 0.0f);
        Quant& q = x[r];
        q.q.resize(k), q.c.resize(k / 16), q.a.resize(k), q.s.resize(k / 16);
        if (is_signed) quant_s8(in[r].data(), k, q.q.data(), q.c.data(), q.s.data());
        else quant_u8(in[r].data(), k, q.a.data(), q.s.data());
    }
    double worst_q = 0;
    bool sums = true;
    for (int r = 0; r < kMaxRows; ++r)
        for (int b = 0; b < k / 16; ++b) {
            int sum = 0;
            for (int i = 16 * b; i < 16 * b + 16; ++i) {
                const int v = is_signed ? x[r].q[i] : x[r].a[i];
                sum += v;
                if (x[r].s[b] > 0) worst_q = std::max(worst_q, std::fabs(v - static_cast<double>(in[r][i]) / x[r].s[b]));
                else if (v != 0) worst_q = 1e9;
            }
            if (is_signed) sums = sums && x[r].c[b] == -12 * sum;
        }
    char what[200];
    std::snprintf(what, sizeof what, "%s quantisation: worst error %.4f of a step (at most half)", is_signed ? "int8" : "u8", worst_q);
    check(worst_q <= 0.5001 && sums, what);

    // the reference: rows x a sample of outputs, in double
    std::vector<std::vector<float>> all(kMaxRows, std::vector<float>(m.r.n));
    const int8_t* xq[kMaxRows];
    const int32_t* xc[kMaxRows];
    const uint8_t* xa[kMaxRows];
    const float* xs[kMaxRows];
    float* out[kMaxRows];
    for (int r = 0; r < kMaxRows; ++r) xq[r] = x[r].q.data(), xc[r] = x[r].c.data(), xa[r] = x[r].a.data(), xs[r] = x[r].s.data(), out[r] = all[r].data();
    auto run = [&](int r0, int rows, int g0, int g1) {
        if (is_signed) cpu_gemv_signed(m.r, rows, xq + r0, xc + r0, xs + r0, g0, g1, out + r0);
        else cpu_gemv_unsigned(m.r, rows, xa + r0, xs + r0, g0, g1, out + r0);
    };
    run(0, kMaxRows, 0, groups);
    double worst = 0;
    for (int r = 0; r < kMaxRows; ++r)
        for (int n = r; n < m.r.n; n += 37) {
            double y = 0, mag = 0;
            for (int i = 0; i < k; ++i) {
                const double t = m.at(n, i) * (is_signed ? x[r].q[i] : x[r].a[i]) * static_cast<double>(x[r].s[i / 16]);
                y += t, mag += std::fabs(t);
            }
            worst = std::max(worst, std::fabs(all[r][n] - y) / mag);
        }
    std::snprintf(what, sizeof what, "%d x %d %s product against a double sum: worst error %.1e of the terms' sum", m.r.n, k,
                  is_signed ? "int8" : "u8", worst);
    check(worst < 1e-6, what);
    hash(all[0].data(), all[0].size() * 4);

    // every row count and split of the groups gives the same bits as all rows at once
    const auto want = all;
    bool same = true;
    for (int rows = 1; rows <= kMaxRows; ++rows) {
        for (auto& o : all) std::fill(o.begin(), o.end(), -1.0f);
        const int cut = rows % 2 ? groups / 2 - 1 : 6;   // odd and even group counts
        for (int r0 = 0; r0 < kMaxRows; r0 += rows) {
            const int n = std::min(rows, kMaxRows - r0);
            run(r0, n, 0, cut), run(r0, n, cut, groups);
        }
        for (int r = 0; r < kMaxRows; ++r) same = same && std::memcmp(all[r].data(), want[r].data(), want[r].size() * 4) == 0;
    }
    check(same, "1 to 8 rows and any split of the outputs: the same bits");
}

// ---------------------------------------------------------------------------------------------- the pool

// One expert on one row with the plain products: relu^2 of up, u8, down.
void expert_row(const CpuExperts::Expert& e, const int8_t* xq, const int32_t* xc, const float* xs, std::vector<float>& y) {
    std::vector<float> h(kInter), s(kInter / 16);
    std::vector<uint8_t> a(kInter);
    float* o = h.data();
    cpu_gemv_signed(e.up, 1, &xq, &xc, &xs, 0, kInter / 8, &o);
    for (float& v : h) { v = std::max(v, 0.0f); v *= v; }
    quant_u8(h.data(), kInter, a.data(), s.data());
    y.resize(kHidden);
    const uint8_t* ap = a.data();
    const float* sp = s.data();
    float* yp = y.data();
    cpu_gemv_unsigned(e.down, 1, &ap, &sp, 0, kHidden / 8, &yp);
}

bool wait_for(const volatile uint32_t* w, uint32_t v, double seconds) {
    const auto t0 = std::chrono::steady_clock::now();
    while (*w != v) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > seconds) return false;
        SwitchToThread();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return true;
}

void random_x(Rng& g, int8_t* q, int32_t* c, float* s) {
    std::vector<float> x(kHidden);
    for (float& v : x) v = (g.unit() - 0.5f) * 3.0f;
    quant_s8(x.data(), kHidden, q, c, s);
}

}  // namespace

int main() {
    // as nh-run and the server's step loop: a normal thread would wait for the pool's spinning ones to park
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#else
    fp4::sys::raise_thread();
#endif
    Rng g{0x9e3779b97f4a7c15ull};
    constexpr int kE = 7, kLayerA = 3, kLayerB = 22;   // experts used, on two layers
    std::vector<Mat> up, down;
    for (int e = 0; e < kE; ++e) {
        up.push_back(make(kInter, kHidden, 0.0017f, g));
        down.push_back(make(kHidden, kInter, 0.0021f, g));
    }
    products(up[0], true, g);
    products(down[0], false, g);

    // expert ids spread over the 128; each expert's two matrices in one block, as the engine keeps them (read-ahead)
    auto ex = std::make_unique<CpuExperts>();
    std::vector<std::vector<uint8_t>> block(kE, std::vector<uint8_t>(kExpertBytes));
    int id[kE];
    for (int e = 0; e < kE; ++e) {
        id[e] = (e * 41 + 5) % kExperts;
        uint8_t* b = block[e].data();
        const auto put = [&](const Mat& m) {
            R8 r = m.r;
            std::memcpy(b, m.nib.data(), m.nib.size());
            r.nib = b;
            b += m.nib.size();
            std::memcpy(b, m.scl.data(), m.scl.size());
            r.scl = b;
            b += m.scl.size();
            return r;
        };
        CpuExperts::Expert x;
        x.up = put(up[e]);
        x.down = put(down[e]);
        ex->e[kLayerA][id[e]] = ex->e[kLayerB][id[e]] = x;
    }
    auto job = std::make_unique<MoeJob>();
    auto done = std::make_unique<MoeDone>();
    auto hint = std::make_unique<MoeHint>();
    std::memset(job.get(), 0, sizeof(MoeJob));
    std::memset(done.get(), 0, sizeof(MoeDone));
    std::memset(hint.get(), 0, sizeof(MoeHint));
    CpuMoe pool(ex.get(), job.get(), done.get(), {}, hint.get());
    std::printf("core pool: %d threads\n", pool.threads());
    // an empty chunk first: once it is answered, the pool's threads run
    RowsJob none;
    volatile uint32_t none_done = 0;
    none.done = &none_done, none.seq = 1;
    pool.post(&none);
    if (!wait_for(&none_done, 1, 20.0)) {
        check(false, "the pool started");
        return 1;
    }

    // the handoff: rows that share experts, as a verify step does; the last job comes to a parked pool without a wake
    bool answered = true, exact = true;
    uint32_t seq = 0;
    for (const int rows : {1, 1, 2, 3, 5, 8, 1}) {
        const bool parked = seq == 6;
        if (parked) Sleep(90);
        else pool.wake();
        job->layer = seq % 2 ? kLayerB : kLayerA;
        job->rows = static_cast<uint32_t>(rows);
        for (int r = 0; r < rows; ++r) {
            random_x(g, job->xq[r], job->xc[r], job->xs[r]);
            job->n[r] = rows == 1 ? static_cast<int>(1 + seq * 5 % kTopK) : static_cast<int>(g.next() % (kTopK + 1));
            const int first = static_cast<int>(g.next() % kE);
            for (int k = 0; k < job->n[r]; ++k) job->ids[r][k] = id[(first + k) % kE], job->w[r][k] = 0.1f + g.unit();
        }
        // expected: the experts in the order the rows name them first, added row by row
        std::vector<std::vector<float>> want(rows, std::vector<float>(kHidden, 0.0f));
        std::vector<int> order;
        for (int r = 0; r < rows; ++r)
            for (int k = 0; k < job->n[r]; ++k)
                if (std::find(order.begin(), order.end(), job->ids[r][k]) == order.end()) order.push_back(job->ids[r][k]);
        std::vector<float> y;
        for (const int e : order)
            for (int r = 0; r < rows; ++r)
                for (int k = 0; k < job->n[r]; ++k)
                    if (job->ids[r][k] == e) {
                        expert_row(ex->e[job->layer][e], job->xq[r], job->xc[r], job->xs[r], y);
                        for (int i = 0; i < kHidden; ++i) want[r][i] += job->w[r][k] * y[i];
                    }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        job->seq = ++seq;
        const bool ok = wait_for(&done->seq, seq, 10.0);
        answered = answered && ok;
        if (!ok) {
            std::printf("      job %u (%d rows) was not answered within 10 s; done says %u, served %llu\n", seq, rows, done->seq,
                        static_cast<unsigned long long>(pool.jobs_served()));
            break;
        }
        for (int r = 0; r < rows; ++r) {
            exact = exact && std::memcmp(done->y[r], want[r].data(), kHidden * 4) == 0;
            hash(done->y[r], kHidden * 4);
        }
    }
    check(answered, "every job word was answered (the last one by a pool that had parked, without a wake)");
    check(exact, "jobs of 1 to 8 rows: the single products' bits");
    check(pool.jobs_served() == seq, "jobs served are the jobs posted");

    // a prompt chunk's share: 5, 12 and 40 rows an expert (kernel tiles of 16, weights unpacked from 12 rows on)
    if (answered) {
        constexpr int kTok = 64;
        std::vector<int8_t> xq(static_cast<size_t>(kTok) * kHidden);
        std::vector<int32_t> xc(static_cast<size_t>(kTok) * (kHidden / 16));
        std::vector<float> xs(xc.size()), yout(static_cast<size_t>(kTok) * kHidden, -7.0f), want(yout);
        for (int t = 0; t < kTok; ++t) random_x(g, &xq[static_cast<size_t>(t) * kHidden], &xc[static_cast<size_t>(t) * (kHidden / 16)], &xs[static_cast<size_t>(t) * (kHidden / 16)]);
        RowsJob rj;
        rj.layer = kLayerA;
        std::vector<int> tok, toks;
        std::vector<float> w;
        for (const int rows : {5, 12, 40}) {
            rj.expert[rj.nexp] = id[rj.nexp];
            for (int i = 0; i < rows; ++i) tok.push_back((i * 3 + rj.nexp) % (kTok - 4)), w.push_back(0.1f + g.unit());
            rj.row0[++rj.nexp] = static_cast<int>(tok.size());
        }
        toks = tok;
        std::sort(toks.begin(), toks.end());
        toks.erase(std::unique(toks.begin(), toks.end()), toks.end());
        for (const int t : toks) std::fill_n(&want[static_cast<size_t>(t) * kHidden], kHidden, 0.0f);
        std::vector<float> y;
        for (int e = 0; e < rj.nexp; ++e)
            for (int i = rj.row0[e]; i < rj.row0[e + 1]; ++i) {
                const size_t t = static_cast<size_t>(tok[i]);
                expert_row(ex->e[kLayerA][rj.expert[e]], &xq[t * kHidden], &xc[t * (kHidden / 16)], &xs[t * (kHidden / 16)], y);
                for (int c = 0; c < kHidden; ++c) want[t * kHidden + c] += w[i] * y[c];
            }
        volatile uint32_t rdone = 0;
        rj.tok = tok.data(), rj.w = w.data(), rj.toks = toks.data(), rj.ntoks = static_cast<int>(toks.size());
        rj.xq = xq.data(), rj.xc = xc.data(), rj.xs = xs.data(), rj.y = yout.data(), rj.done = &rdone, rj.seq = 77;
        pool.post(&rj);
        const bool ok = wait_for(&rdone, 77, 20.0);
        check(ok, "a prompt chunk's rows were answered");
        check(ok && std::memcmp(yout.data(), want.data(), want.size() * 4) == 0,
              "prompt rows, 5 / 12 / 40 an expert: the single products' bits, other tokens untouched");
        hash(yout.data(), yout.size() * 4);
    }

    // the read-ahead: a hint is taken, and the job it was for finds its experts among the guessed
    if (answered) {
        pool.wake();
        hint->layer = kLayerB;
        hint->n = 3;
        for (int k = 0; k < 3; ++k) hint->ids[k] = id[k];
        std::atomic_thread_fence(std::memory_order_seq_cst);
        hint->seq = hint->seq + 1;
        const auto t0 = std::chrono::steady_clock::now();
        while (pool.hints_read() == 0 && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5)) SwitchToThread();
        job->layer = kLayerB;
        job->rows = 1;
        job->n[0] = 2;
        job->ids[0][0] = id[1], job->ids[0][1] = id[5];
        std::atomic_thread_fence(std::memory_order_seq_cst);
        job->seq = ++seq;
        const bool ok = wait_for(&done->seq, seq, 10.0);
        const auto h = pool.hint_stats();
        std::printf("      read-ahead: %llu hints, %llu jobs with one, guessed %llu, needed %llu, both %llu\n", static_cast<unsigned long long>(pool.hints_read()),
                    static_cast<unsigned long long>(h.jobs), static_cast<unsigned long long>(h.guessed),
                    static_cast<unsigned long long>(h.needed), static_cast<unsigned long long>(h.hit));
        check(ok && pool.hints_read() == 1 && h.guessed == 3 && h.needed == 2 && h.hit == 1, "read-ahead: 3 experts guessed, 2 needed, 1 of them guessed");
    }
    pool.stop();
#ifndef FP4_CORES_NO_START_CHECK   // tools/check4070.ps1, for a tree from before the fix
    // a job posted before the pool's threads run (a machine full of other work) must be answered, not taken for old
    {
        bool all = true;
        for (int i = 0; i < 8 && all; ++i) {
            job->layer = kLayerA;
            job->rows = 1;
            job->n[0] = 1;
            CpuMoe late(ex.get(), job.get(), done.get(), {}, hint.get());
            job->seq = ++seq;
            all = wait_for(&done->seq, seq, 10.0);
        }
        check(all, "a job posted while the pool's threads start is answered (8 starts)");
    }
#endif
    std::printf("result hash %016llx\n", static_cast<unsigned long long>(g_hash));
    std::printf("%d of %d checks passed\n", g_checks - g_failed, g_checks);
    return g_failed ? 1 : 0;
}
