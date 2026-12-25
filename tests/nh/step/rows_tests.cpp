// rows_tests.cpp - a step of 2 to 8 rows (rows.cu) must give every row the bits of the plain step at its position: its
// product with made-up inputs down to the smallest; then two texts, the plain steps' logits (kernels.cu's kernels one
// after another) against those of all kept rows of steps of every width, with drafts wrong at every place and plain steps
// of the chain between them, so that the states' waiting rows pass between all of them; then the same with wider steps
// between them. Needs the checkpoint (src/model/devdirs.h). nh_rows_tests [tokens a text]; about 40 s.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "src/model/devdirs.h"
#include "src/nh/model.h"
#include "src/nh/nh.h"
#include "src/nh/rows.h"

using namespace fp4;

namespace {

int failed = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    std::fflush(stdout);
    failed += ok ? 0 : 1;
}

// rows.cu's products scale their numbers, which loses the smallest unless they notice them (step.cuh kTiny): x += W in
// against kernels.cu's gemv_r8, one row after another.
void test_product() {
    const int n = nh::kHidden, k = nh::kQDim;
    std::mt19937 rng(11);
    std::vector<uint8_t> w(nh::r8_bytes(n, k));
    for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<uint8_t>(i < nh::r8_nib_bytes(n, k) ? rng() : rng() % 0x68);
    uint8_t* dw = nullptr;
    float *dx = nullptr, *dy = nullptr, *xs = nullptr;
    uint32_t* words = nullptr;
    cudaStream_t s = nullptr;
    const size_t in = static_cast<size_t>(nh::kMaxRows) * k * 4, out = static_cast<size_t>(nh::kMaxRows) * n * 4;
    if (cudaMalloc(&dw, w.size()) || cudaMalloc(&dx, in) || cudaMalloc(&xs, in) || cudaMalloc(&dy, out) ||
        cudaMalloc(&words, nh::kRowSyncWords * 4) || cudaStreamCreate(&s))
        return check(false, "memory");
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemset(words, 0, nh::kRowSyncWords * 4);
    const nh::R8 m{dw, dw + nh::r8_nib_bytes(n, k), 0.0123f, n, k};
    int differ = 0;
    constexpr int kRuns = 56;
    for (uint32_t run = 0; run < kRuns; ++run) {
        const int rows = 2 + static_cast<int>(run) % 7;
        std::vector<float> x(in / 4), y0(out / 4), y[2] = {std::vector<float>(out / 4), std::vector<float>(out / 4)};
        std::normal_distribution<float> normal;
        for (float& v : y0) v = normal(rng);
        for (float& v : x) {
            v = normal(rng);
            const uint32_t kind = run / 7 % 4;
            if (kind == 1 && rng() % 8 == 0) v = std::ldexp(v, -static_cast<int>(rng() % 145));   // tiny ones among the rest
            if (kind == 2) v = rng() % 3 ? 0.0f : std::ldexp(v, -static_cast<int>(rng() % 145));
            if (kind == 3) v = std::ldexp(v, static_cast<int>(rng() % 70) - 59);                  // all the scaled form takes
        }
        cudaMemcpy(words, &run, 4, cudaMemcpyHostToDevice);   // the steps so far, as Model counts them
        for (int form = 0; form < 2; ++form) {
            cudaMemcpy(dx, x.data(), in, cudaMemcpyHostToDevice);
            cudaMemcpy(dy, y0.data(), out, cudaMemcpyHostToDevice);
            if (form == 0)
                for (int t = 0; t < rows; ++t) nh::gemv_r8(m, dx + static_cast<size_t>(t) * k, k, dy + static_cast<size_t>(t) * n, n, 1, nh::Epi::add, s);
            else
                nh::rows_o_proj(m, rows, dx, xs, dy, nh::RowSync{words}, 0, s);
            cudaStreamSynchronize(s);
            cudaMemcpy(y[form].data(), dy, out, cudaMemcpyDeviceToHost);
        }
        differ += std::memcmp(y[0].data(), y[1].data(), out) != 0;
    }
    check(differ == 0 && cudaGetLastError() == cudaSuccess, std::format("{} products of 2 to 8 rows, inputs from 2^-149 to 2^12: {} differ", kRuns, differ));
    cudaStreamDestroy(s);
    for (void* p : {static_cast<void*>(dw), static_cast<void*>(dx), static_cast<void*>(xs), static_cast<void*>(dy), static_cast<void*>(words)}) cudaFree(p);
}

std::vector<int32_t> read_ids(const std::string& path) {
    std::vector<int32_t> v;
    std::ifstream f(path);
    long x;
    while (f >> x) v.push_back(static_cast<int32_t>(x));
    return v;
}

// The same steps, some wider than rows.cu takes (verify.cu's rounding, so not the plain step's bits), with the chains and
// with verify.cu and kernels.cu alone: the states pass between the chains' log and the wide steps' own rows.
void test_mixed(nh::Model& m, const char* name, const std::vector<int32_t>& prompt, const std::vector<int32_t>& ref) {
    std::vector<std::vector<float>> want;
    std::vector<float> lg;
    int rows = 0, differ = 0;
    bool ok = true;
    for (const bool chain : {false, true}) {
        ok = ok && m.use_chain(chain) && m.reset() && m.prefill(prompt);
        size_t at = 0, n = 0;
        auto compare = [&](int row) {
            ok = ok && m.logits(lg, row).has_value();
            if (!chain) want.push_back(lg);
            else ++rows, differ += n >= want.size() || std::memcmp(lg.data(), want[n].data(), nh::kVocab * 4) != 0;
            ++n;
        };
        int i = 0;
        for (const int k : {3, 15, 7, 1, 23, 10, 2, 6, 31, 5, 9, 4}) {
            if (!ok || at + k + 4 >= ref.size()) break;
            std::vector<int32_t> d(ref.begin() + at + 1, ref.begin() + at + 1 + k), got;
            const int kept = i % 3 ? k / 2 : k;   // the draft behind it wrong
            if (kept < k) d[kept] = (d[kept] + 7919) % nh::kVocab;
            ok = m.verify(d, got).has_value();
            for (int r = 0; ok && r < static_cast<int>(got.size()); ++r) compare(r);
            at += got.size();
            for (int j = i++ % 4; ok && j > 0; --j, ++at) ok = m.step().has_value(), compare(-1);
        }
    }
    check(ok && differ == 0 && rows > 0, std::format("{}: the logits of {} kept rows of steps of 1 to 32, the chains or not: {} differ", name, rows, differ));
}

void test_text(nh::Model& m, const char* name, const std::vector<int32_t>& prompt, int tokens) {
    std::vector<int32_t> ref;
    std::vector<std::vector<float>> want(tokens);   // [i]: the logits behind token i
    {
        bool ok = m.use_chain(false) && m.reset();
        auto t = m.prefill(prompt);
        ok = ok && t;
        if (ok) ref.push_back(*t);
        for (int i = 0; ok && i < tokens; ++i) {
            auto s = m.step();
            ok = s && m.logits(want[i]);
            if (ok) ref.push_back(*s);
        }
        if (!ok) return check(false, std::format("{}: the plain steps", name));
    }
    bool ok = m.use_chain(true) && m.reset();
    auto t = m.prefill(prompt);
    if (!ok || !t || *t != ref[0]) return check(false, std::format("{}: the prompt again", name));
    std::vector<int32_t> got;
    std::vector<float> lg;
    int at = 0, combo = 0, steps = 0, plain = 0, rows = 0, bad_rows = 0, first = -1, bad_tokens = 0;   // at: the last token
    size_t values = 0;
    auto compare = [&](int i) {
        size_t n = 0;
        if (std::memcmp(lg.data(), want[i].data(), nh::kVocab * 4))
            for (int v = 0; v < nh::kVocab; ++v) n += std::memcmp(&lg[v], &want[i][v], 4) != 0;
        if (n && first < 0) first = i;
        bad_rows += n > 0;
        values += n;
    };
    while (ok) {
        const int k = 1 + combo % (nh::kMaxRows - 1), w = combo / (nh::kMaxRows - 1) % (k + 1);   // drafts, the wrong one's place
        if (at + k + 4 >= tokens) break;
        std::vector<int32_t> d(ref.begin() + at + 1, ref.begin() + at + 1 + k);
        if (w < k) d[w] = (d[w] + 7919) % nh::kVocab;
        got.clear();
        ok = m.verify(d, got).has_value();
        ++steps;
        for (int r = 0; ok && r <= w; ++r, ++rows) ok = m.logits(lg, r).has_value(), compare(at + r);
        bad_tokens += got.size() != static_cast<size_t>(w) + 1 || !std::equal(got.begin(), got.end(), ref.begin() + at + 1);
        at += w + 1;
        for (int i = combo % 4; ok && i > 0; --i, ++plain) {
            auto s = m.step();
            ok = s && m.logits(lg);
            if (ok) compare(at), bad_tokens += *s != ref[++at];
        }
        ++combo;
    }
    check(ok, std::format("{}: {} steps of 2 to 8 rows and {} plain steps", name, steps, plain));
    check(bad_rows == 0 && rows > 0, std::format("{}: the logits of {} kept rows: {} differ{}", name, rows + plain, bad_rows,
                                                 bad_rows ? std::format(" ({} values, first behind token {})", values, first) : ""));
    check(bad_tokens == 0, std::format("{}: the kept drafts and the tokens", name));
    test_mixed(m, name, prompt, ref);
}

}  // namespace

int main(int argc, char** argv) {
    test_product();
    std::string dir = __FILE__;
    dir = dir.substr(0, dir.find_last_of("/\\") + 1);
    const int tokens = argc > 1 ? std::atoi(argv[1]) : 420;
    nh::ModelOptions opt;
    opt.dir = model::dev_model_dir();
    opt.max_ctx = 8192;
    opt.verbose = false;
    auto lm = nh::Model::load(opt);
    if (!lm) { std::printf("FAIL  load: %s\n", lm.error().message.c_str()); return 1; }
    for (const auto& [name, file] : {std::pair{"rewrite", "../spec/rewrite.ids"}, std::pair{"prose", "prose.ids"}}) {
        const auto prompt = read_ids(dir + file);
        if (prompt.empty()) check(false, std::format("cannot read {}", file));
        else test_text(**lm, name, prompt, tokens);
    }
    std::printf("%s\n", failed ? "FAILED" : "all passed");
    return failed ? 1 : 0;
}
