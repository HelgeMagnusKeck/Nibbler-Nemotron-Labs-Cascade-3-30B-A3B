// step_tests.cpp - the N1X's plain decode step as a chain of overlapping kernels (step.cu) must give the bits of the
// kernels run one after another (kernels.cu): a product of made-up numbers down to the smallest; the same prompt, the same tokens, every step's logits compared, then the
// states where something else needs them while the chain has not stored them (a snapshot, a verify step); then both
// forms' speeds in turn (A B B A ...). Needs the checkpoint (src/model/devdirs.h).
// nh_step_tests [<ids file> [tokens [speed rounds [tokens of Model::profile, both forms]]]]; about 30 s.
#ifdef _WIN32
#include <windows.h>
#else
#include "src/sys/linux.h"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "src/model/devdirs.h"
#include "src/nh/model.h"
#include "src/nh/nh.h"
#include "src/nh/step.h"

using namespace fp4;

bool read_bound(size_t bytes, int runs, double& best, double& median);   // read_bound.cu

namespace {

int failed = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failed += ok ? 0 : 1;
}

struct Run {
    std::vector<int32_t> ids;
    std::vector<float> logits;   // [tokens][kVocab]
};

// `n` steps; the logits of every step when `keep`.
bool steps(nh::Model& m, int n, bool keep, Run& r) {
    std::vector<float> lg;
    if (keep) r.logits.reserve(r.logits.size() + static_cast<size_t>(n) * nh::kVocab);
    for (int i = 0; i < n; ++i) {
        auto t = m.step();
        if (!t) return false;
        r.ids.push_back(*t);
        if (keep) {
            if (!m.logits(lg)) return false;
            r.logits.insert(r.logits.end(), lg.begin(), lg.end());
        }
    }
    return true;
}
// The prompt and then `tokens` steps; seconds of the steps in `s`.
bool decode(nh::Model& m, const std::vector<int32_t>& prompt, int tokens, bool keep, Run& r, double& s) {
    r = {};
    if (!m.reset()) return false;
    auto t = m.prefill(prompt);
    if (!t) return false;
    r.ids.push_back(*t);
    const auto t0 = std::chrono::steady_clock::now();
    if (!steps(m, tokens, keep, r)) return false;
    s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

// step.cu's product scales its numbers, which loses the smallest unless it notices them: x += W in for inputs of every
// size against kernels.cu's gemv_r8.
void test_product() {
    const int n = nh::kHidden, k = nh::kQDim;
    std::mt19937 rng(7);
    std::vector<uint8_t> w(nh::r8_bytes(n, k));
    for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<uint8_t>(i < nh::r8_nib_bytes(n, k) ? rng() : rng() % 0x68);
    uint8_t* dw = nullptr;
    float *dx = nullptr, *dy = nullptr;
    cudaStream_t s = nullptr;
    if (cudaMalloc(&dw, w.size()) || cudaMalloc(&dx, k * 4) || cudaMalloc(&dy, n * 4) || cudaStreamCreate(&s)) return check(false, "memory");
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    const nh::R8 m{dw, dw + nh::r8_nib_bytes(n, k), 0.0123f, n, k};
    int differ = 0;
    constexpr int kRuns = 40;
    for (int run = 0; run < kRuns; ++run) {
        std::vector<float> x(k), y0(n), y[2] = {std::vector<float>(n), std::vector<float>(n)};
        std::normal_distribution<float> normal;
        for (float& v : y0) v = normal(rng);
        for (float& v : x) {
            v = normal(rng);
            if (run % 4 == 1 && rng() % 8 == 0) v = std::ldexp(v, -static_cast<int>(rng() % 145));   // tiny ones among the rest
            if (run % 4 == 2) v = rng() % 3 ? 0.0f : std::ldexp(v, -static_cast<int>(rng() % 145));
            if (run % 4 == 3) v = std::ldexp(v, static_cast<int>(rng() % 70) - 59);                  // all the scaled form takes
        }
        for (int form = 0; form < 2; ++form) {
            cudaMemcpy(dx, x.data(), k * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dy, y0.data(), n * 4, cudaMemcpyHostToDevice);
            if (form == 0) nh::gemv_r8(m, dx, k, dy, n, 1, nh::Epi::add, s);
            else nh::step_o_proj(m, dx, dy, nh::step_ahead(m), s);
            cudaStreamSynchronize(s);
            cudaMemcpy(y[form].data(), dy, n * 4, cudaMemcpyDeviceToHost);
        }
        differ += std::memcmp(y[0].data(), y[1].data(), n * 4) != 0;
    }
    check(differ == 0 && cudaGetLastError() == cudaSuccess, std::format("{} products, inputs from 2^-149 to 2^12: {} differ", kRuns, differ));
    cudaStreamDestroy(s);
    cudaFree(dw), cudaFree(dx), cudaFree(dy);
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);   // as the server's step loop
#else
    fp4::sys::raise_thread();
#endif
    test_product();
    std::string path = __FILE__;
    path = path.substr(0, path.find_last_of("/\\") + 1) + "../spec/rewrite.ids";
    if (argc > 1) path = argv[1];
    const int tokens = argc > 2 ? std::atoi(argv[2]) : 256, rounds = argc > 3 ? std::atoi(argv[3]) : 4;
    std::vector<int32_t> prompt;
    {
        std::ifstream f(path);
        long x;
        while (f >> x) {
            prompt.push_back(static_cast<int32_t>(x));
            if (f.peek() == ',') f.get();
        }
    }
    if (prompt.empty()) { std::printf("FAIL  cannot read %s\n", path.c_str()); return 1; }
    nh::ModelOptions opt;
    opt.dir = model::dev_model_dir();
    opt.max_ctx = 32768;
    opt.verbose = false;
    auto lm = nh::Model::load(opt);
    if (!lm) { std::printf("FAIL  load: %s\n", lm.error().message.c_str()); return 1; }
    nh::Model& m = **lm;

    Run a, b;
    double s = 0;
    if (tokens > 0) {
        check(m.use_chain(false).has_value() && decode(m, prompt, tokens, true, a, s), "kernels one after another");
        check(m.use_chain(true).has_value() && decode(m, prompt, tokens, true, b, s), "the chain");
        size_t diff = 0;
        int first = -1;
        for (size_t i = 0; i < std::min(a.logits.size(), b.logits.size()); ++i)
            if (std::memcmp(&a.logits[i], &b.logits[i], 4)) {
                if (first < 0) first = static_cast<int>(i / nh::kVocab);
                ++diff;
            }
        check(!a.logits.empty() && a.logits.size() == b.logits.size() && diff == 0,
              std::format("{} prompt tokens, {} steps: {} of {} logits differ (first at step {})", prompt.size(), tokens, diff,
                          a.logits.size(), first));
        check(a.ids == b.ids, "the same tokens");
        if (tokens >= 48) {
            constexpr int kAt = 13, kN = 20;   // three of the 13 steps wait in the chain's log
            nh::StateSnapshot snap;
            Run c, d;
            check(decode(m, prompt, kAt, false, c, s) && m.save(snap) && steps(m, kN, true, c) && m.restore(snap) &&
                      steps(m, kN, true, d), "a snapshot after 13 steps, 20 steps, back, 20 steps");
            const size_t n = static_cast<size_t>(kN) * nh::kVocab, off = static_cast<size_t>(kAt) * nh::kVocab;
            check(c.logits.size() == n && d.logits.size() == n && !std::memcmp(c.logits.data(), a.logits.data() + off, n * 4) &&
                      !std::memcmp(d.logits.data(), a.logits.data() + off, n * 4), "both times the logits of the straight run");
            Run v[2];   // a verify step after 13 steps, then 20 steps: one after another, chain
            const std::vector<int32_t> drafts(a.ids.begin() + kAt + 1, a.ids.begin() + kAt + 4);
            for (int form = 0; form < 2; ++form) {
                std::vector<int32_t> out;
                const bool ok = m.use_chain(form == 1) && decode(m, prompt, kAt, false, v[form], s) && m.verify(drafts, out);
                v[form].ids.insert(v[form].ids.end(), out.begin(), out.end());
                check(ok && out.size() == 4 && steps(m, kN, true, v[form]) &&
                          std::equal(v[form].ids.begin(), v[form].ids.end(), a.ids.begin()),
                      std::format("{}: 13 steps, a verify step that keeps {} of 3 right drafts, 20 steps: the same tokens",
                                  form ? "the chain" : "one after another", static_cast<int>(out.size()) - 1));
            }
            check(v[0].logits.size() == n && v[1].logits.size() == n && !std::memcmp(v[0].logits.data(), v[1].logits.data(), n * 4),
                  "and the same logits in both forms");
        }
    }
    if (rounds > 0) {
        std::vector<double> ms[2];
        std::string line;
        for (int i = 0; i < rounds; ++i) {
            const bool chain = (i & 3) == 1 || (i & 3) == 2;   // A B B A
            if (!m.use_chain(chain) || !decode(m, prompt, std::max(tokens, 256), false, a, s)) { check(false, "speed run"); break; }
            ms[chain].push_back(s * 1e3 / std::max(tokens, 256));
            line += std::format(" {}{:.3f}", chain ? "B" : "A", ms[chain].back());
        }
        double best = 0, median = 0;
        if (read_bound(1874ull * 1000 * 1000, 100, best, median))   // a step's weights and states
            std::printf("only reading a step's 1.874 GB: best %.3f ms, median %.3f\n", best, median);
        auto mean = [](const std::vector<double>& v) { double t = 0; for (double x : v) t += x; return v.empty() ? 0 : t / v.size(); };
        std::printf("ms a token (A one after another, B chain):%s\nmean A %.3f, B %.3f (%.1f %%)\n", line.c_str(), mean(ms[0]),
                    mean(ms[1]), mean(ms[0]) > 0 ? (mean(ms[1]) / mean(ms[0]) - 1) * 100 : 0.0);
    }
    if (const int n = argc > 4 ? std::atoi(argv[4]) : 0; n > 0)
        for (const bool chain : {false, true}) {
            std::string table = "FAILED";
            if (m.use_chain(chain) && decode(m, prompt, 64, false, a, s))
                if (auto t = m.profile(n)) table = *t;
            check(table != "FAILED", std::format("{}: {}", chain ? "the chain" : "one after another", table));
        }
    std::printf("%s\n", failed ? "FAILED" : "all passed");
    return failed ? 1 : 0;
}
