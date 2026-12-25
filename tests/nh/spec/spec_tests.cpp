// spec_tests.cpp - speculation must not change greedy output: Model::verify with prompt-lookup drafts (Drafter, and
// ngram_draft with DraftPolicy), and with drafts that are wrong at a chosen place (lengths 1..7, every kept count; on
// the N1X also 9 .. 63), against plain decode steps on a rewrite prompt (tests/nh/spec/rewrite.ids: a header to repeat
// with two names changed). Needs the checkpoint (src/model/devdirs.h); about 40 s.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "src/model/devdirs.h"
#include "src/nh/draft.h"
#include "src/nh/model.h"
#include "src/nh/nh.h"

using namespace fp4;

namespace {

int failed = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failed += ok ? 0 : 1;
}

std::vector<int32_t> read_ids(const char* path) {
    std::vector<int32_t> v;
    std::ifstream f(path);
    long x;
    while (f >> x) v.push_back(static_cast<int32_t>(x));
    return v;
}

int first_difference(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        if (a[i] != b[i]) return static_cast<int>(i);
    return a.size() == b.size() ? -1 : static_cast<int>(std::min(a.size(), b.size()));
}

}  // namespace

int main() {
    std::string ids_path = __FILE__;
    ids_path = ids_path.substr(0, ids_path.find_last_of("/\\") + 1) + "rewrite.ids";
    const std::vector<int32_t> prompt = read_ids(ids_path.c_str());
    if (prompt.empty()) { std::printf("FAIL  cannot read %s\n", ids_path.c_str()); return 1; }
    nh::ModelOptions opt;
    opt.dir = model::dev_model_dir();
    opt.max_ctx = 8192;
    // A fixed hot set: where an expert runs changes its arithmetic (the GPU's FP8 / fp16 against the cores' int8), and
    // the adaptive set trades at other positions under speculation (per verify step, not per token) and carries its
    // trades into the next prefill. With it on, both runs agreed only while no near-tie met a moved expert: with the
    // FP8 prompt products they parted at token 4 (2026-12-22; adaptive off, or the f16 form: all equal).
    opt.adapt_spares = 0;
    // A fixed cores' share of the prompt, for the same reason: the planned share follows the runner's history and the
    // cores' measured speed, so the second prefill moved other experts to the cores than the first (last-position KL
    // 0.02-0.23 between repeats of this prompt, 2026-12-22); fixed, the repeats are bit-identical.
    opt.prefill_stream_frac = 0.6f;
    auto m = nh::Model::load(opt);
    if (!m) { std::printf("FAIL  load: %s\n", m.error().message.c_str()); return 1; }
    nh::Model& model = **m;
    constexpr int kTokens = 300;

    // plain greedy decode
    std::vector<int32_t> ref;
    {
        auto t = model.prefill(prompt);
        if (!t) { std::printf("FAIL  prefill: %s\n", t.error().message.c_str()); return 1; }
        ref.push_back(*t);
        while (static_cast<int>(ref.size()) < kTokens) {
            auto s = model.step();
            if (!s) { std::printf("FAIL  step: %s\n", s.error().message.c_str()); return 1; }
            ref.push_back(*s);
        }
    }

    // prompt lookup with the policy
    {
        if (auto e = model.reset(); !e) { std::printf("FAIL  reset\n"); return 1; }
        std::vector<int32_t> out, hist(prompt), got;
        auto t = model.prefill(prompt);
        out.push_back(*t);
        hist.push_back(*t);
        nh::DraftPolicy policy;
        int verifies = 0, kept = 0;
        bool ok = true;
        while (ok && static_cast<int>(out.size()) < kTokens) {
            int32_t d[nh::kMaxRows];
            const int room = std::min(nh::kMaxRows - 1, kTokens - static_cast<int>(out.size()));
            const nh::Draft dr = nh::ngram_draft(hist, room, 3, 2, d);
            const int k = dr.n > 0 ? policy.choose(dr, room) : 0;
            if (k == 0) {
                auto s = model.step();
                ok = static_cast<bool>(s);
                if (ok) out.push_back(*s), hist.push_back(*s);
                continue;
            }
            got.clear();
            ok = static_cast<bool>(model.verify(std::span<const int32_t>(d, static_cast<size_t>(k)), got));
            policy.update(k, static_cast<int>(got.size()) - 1);
            ++verifies, kept += static_cast<int>(got.size()) - 1;
            for (int32_t x : got) out.push_back(x), hist.push_back(x);
        }
        out.resize(kTokens);
        const int fd = first_difference(ref, out);
        check(ok && fd < 0, std::format("prompt lookup: {} tokens equal to plain decode ({} verify steps kept {} drafts){}",
                                        kTokens, verifies, kept, fd < 0 ? "" : std::format(", first difference at {}", fd)));
        check(verifies > 20 && kept > verifies, "prompt lookup: the rewrite is mostly drafted");
    }

    // the engine's own choice of drafts
    {
        if (auto e = model.reset(); !e) { std::printf("FAIL  reset\n"); return 1; }
        std::vector<int32_t> out, hist(prompt), got;
        auto t = model.prefill(prompt);
        out.push_back(*t);
        hist.push_back(*t);
        nh::Drafter drafter;
        int verifies = 0, kept = 0, widest = 0;
        bool ok = true;
        while (ok && static_cast<int>(out.size()) < kTokens) {
            int32_t d[nh::kVerifyRows];
            const int k = drafter.draft(hist, {}, kTokens - static_cast<int>(out.size()), d);
            if (k == 0) {
                auto s = model.step();
                ok = static_cast<bool>(s);
                if (ok) out.push_back(*s), hist.push_back(*s);
                continue;
            }
            got.clear();
            ok = static_cast<bool>(model.verify(std::span<const int32_t>(d, static_cast<size_t>(k)), got));
            drafter.update(k, static_cast<int>(got.size()) - 1);
            ++verifies, kept += static_cast<int>(got.size()) - 1, widest = std::max(widest, k + 1);
            for (int32_t x : got) out.push_back(x), hist.push_back(x);
        }
        out.resize(kTokens);
        const int fd = first_difference(ref, out);
        check(ok && fd < 0, std::format("the engine's drafter: {} tokens equal to plain decode ({} verify steps of up to {} rows kept "
                                        "{} drafts){}", kTokens, verifies, widest, kept,
                                        fd < 0 ? "" : std::format(", first difference at {}", fd)));
        check(kept > kTokens / 2, "the engine's drafter: the rewrite is mostly drafted");
    }

    // wrong drafts: length k, wrong from place w (w = k: all right), every (k, w) in turn
    {
        if (auto e = model.reset(); !e) { std::printf("FAIL  reset\n"); return 1; }
        std::vector<int32_t> out, got;
        auto t = model.prefill(prompt);
        out.push_back(*t);
        int combo = 0, verifies = 0;
        bool ok = true, counts_ok = true;
        while (ok && static_cast<int>(out.size()) < kTokens) {
            const int k = 1 + combo % (nh::kMaxRows - 1);
            const int w = (combo / (nh::kMaxRows - 1)) % (k + 1);
            ++combo;
            const int at = static_cast<int>(out.size());   // drafts are the tokens after out.back()
            if (at + k + 1 > kTokens) break;
            int32_t d[nh::kMaxRows];
            for (int i = 0; i < k; ++i) d[i] = ref[static_cast<size_t>(at + i)];
            if (w < k) d[w] = (d[w] + 7919) % 131072;   // surely not the model's choice
            got.clear();
            ok = static_cast<bool>(model.verify(std::span<const int32_t>(d, static_cast<size_t>(k)), got));
            ++verifies;
            counts_ok &= static_cast<int>(got.size()) == w + 1;
            for (int32_t x : got) out.push_back(x);
        }
        while (ok && static_cast<int>(out.size()) < kTokens) {
            auto s = model.step();
            ok = static_cast<bool>(s);
            if (ok) out.push_back(*s);
        }
        out.resize(kTokens);
        const int fd = first_difference(ref, out);
        check(ok && fd < 0, std::format("wrong drafts (lengths 1..7, every kept count, {} verify steps): tokens equal to "
                                        "plain decode{}", verifies, fd < 0 ? "" : std::format(", first difference at {}", fd)));
        check(counts_ok, "wrong drafts: each verify kept exactly the drafts before the wrong one");
    }
    // the same in steps of 9 to 64 rows, wrong at the first, a middle, the last and no place, with plain steps between
    if (nh::kVerifyRows > nh::kMaxRows) {
        if (auto e = model.reset(); !e) { std::printf("FAIL  reset\n"); return 1; }
        std::vector<int32_t> out, got;
        auto t = model.prefill(prompt);
        out.push_back(*t);
        const int lengths[] = {63, 15, 31, 8, 23, 47, 12, 63};
        int combo = 0, verifies = 0;
        bool ok = true, counts_ok = true;
        while (ok && static_cast<int>(out.size()) < kTokens) {
            const int at = static_cast<int>(out.size());
            const int k = lengths[combo % 8], places[] = {k / 3, 0, k, k - 1, k / 2}, w = places[combo % 5];
            ++combo;
            if (at + k + 1 > kTokens) break;
            std::vector<int32_t> d(ref.begin() + at, ref.begin() + at + k);
            if (w < k) d[static_cast<size_t>(w)] = (d[static_cast<size_t>(w)] + 7919) % 131072;
            got.clear();
            ok = static_cast<bool>(model.verify(d, got));
            ++verifies;
            counts_ok &= static_cast<int>(got.size()) == w + 1;
            for (int32_t x : got) out.push_back(x);
            if (combo % 3 == 0 && ok) {
                auto s = model.step();
                ok = static_cast<bool>(s);
                if (ok) out.push_back(*s);
            }
        }
        while (ok && static_cast<int>(out.size()) < kTokens) {
            auto s = model.step();
            ok = static_cast<bool>(s);
            if (ok) out.push_back(*s);
        }
        out.resize(kTokens);
        const int fd = first_difference(ref, out);
        check(ok && fd < 0, std::format("wrong drafts in wide steps (9 .. 64 rows, {} of them): tokens equal to plain decode{}",
                                        verifies, fd < 0 ? "" : std::format(", first difference at {}", fd)));
        check(counts_ok, "wrong drafts in wide steps: each verify kept exactly the drafts before the wrong one");
    }
    std::printf("%s (%d failed)\n", failed == 0 ? "PASS" : "FAIL", failed);
    return failed == 0 ? 0 : 1;
}
