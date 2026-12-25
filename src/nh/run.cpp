// run.cpp - nh-run: loads Cascade-3, reads a prompt given as token ids, decodes greedily and prints the speeds
// (prompt and decode tokens per second, the cores' busy share), the generated ids and optionally the logits of the
// prompt's last position for a comparison with the reference (tools/ref).
#include <windows.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "src/model/devdirs.h"
#include "src/nh/draft.h"
#include "src/nh/model.h"
#include "src/nh/nh.h"

using namespace fp4;

namespace {

int usage() {
    std::fprintf(stderr,
                 "nh-run [--dir <checkpoint>] [--stats routing_stats.json] [--ctx N] [--budget-mib N] [--reserve-mib N] [--no-hint] [--no-adapt] [--adapt-spares N] [--adapt-half-life T] [--adapt-margin M] [--f32-sums] [--no-f8] [--no-pv16] [--no-kv8] [--no-k8attn] [--prefill-rows N] [--prefill-min N] [--prefill-slots N] [--prefill-batch-rows N]\n"
                 "       [--prefill-sub-rows N] [--prefill-cpu-rows N] [--stream-frac F]\n"
                 "       (--ids <file of token ids> | --tokens <id,id,...>) [-n <decode tokens>] [--logits <out.bin>]\n"
                 "       [--save-ids <file>] [--force <ids> --force-out <logits.bin>] [--repeat N] [--profile <tokens>] [--trace <pos,pos,...> --trace-out <file>] [--taps-out <file>]\n");
    return 2;
}

bool read_ids(const char* path, std::vector<int32_t>& ids) {
    std::ifstream f(path);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    std::string t = ss.str();
    for (char& c : t)
        if (c == ',' || c == '[' || c == ']') c = ' ';
    std::istringstream in(t);
    long v;
    while (in >> v) ids.push_back(static_cast<int32_t>(v));
    return !ids.empty();
}

}  // namespace

int main(int argc, char** argv) {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);   // as the server's step loop
    nh::ModelOptions opt;
    opt.dir = fp4::model::kDevModelDir;
    std::vector<int32_t> ids;
    int n = 128, repeat = 1, prof = 0, spec = 0, ngram_max = 3, ngram_min = 2;
    bool fixed_k = false;
    std::vector<int> trace_at;
    int check_snap = -1;
    const char* trace_out = nullptr;
    const char* taps_out = nullptr;
    const char* logits_out = nullptr;
    const char* ids_out = nullptr;
    std::vector<int32_t> forced;           // --force: decode reads these tokens (teacher forcing)
    const char* force_out = nullptr;       // --force-out: every forced step's logits, f32, one after another
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        const char* v = nullptr;
        if (!std::strcmp(a, "--dir") && (v = next())) opt.dir = v;
        else if (!std::strcmp(a, "--stats") && (v = next())) opt.routing_stats = v;
        else if (!std::strcmp(a, "--ctx") && (v = next())) opt.max_ctx = std::atoi(v);
        else if (!std::strcmp(a, "--budget-mib") && (v = next())) opt.expert_budget_mib = std::atoll(v);
        else if (!std::strcmp(a, "--reserve-mib") && (v = next())) opt.reserve_mib = std::atoll(v);
        else if (!std::strcmp(a, "--no-hint")) opt.hint = false;
        else if (!std::strcmp(a, "--no-adapt")) opt.adapt_spares = 0;
        else if (!std::strcmp(a, "--no-lend")) opt.lend = false;
        else if (!std::strcmp(a, "--adapt-spares") && (v = next())) opt.adapt_spares = std::atoi(v);
        else if (!std::strcmp(a, "--adapt-half-life") && (v = next())) opt.adapt_half_life = static_cast<float>(std::atof(v));
        else if (!std::strcmp(a, "--adapt-margin") && (v = next())) opt.adapt_margin = static_cast<float>(std::atof(v));
        else if (!std::strcmp(a, "--f32-sums")) opt.prompt_f16_sums = false;
        else if (!std::strcmp(a, "--no-f8")) opt.prompt_f8 = false;
        else if (!std::strcmp(a, "--no-pv16")) opt.prompt_pv16 = false;
        else if (!std::strcmp(a, "--no-kv8")) opt.kv8 = false;
        else if (!std::strcmp(a, "--no-k8attn")) opt.prompt_k8 = false;
        else if (!std::strcmp(a, "--verify-runner")) opt.verify_graph = false;
        else if (!std::strcmp(a, "--spec-fixed")) fixed_k = true;
        else if (!std::strcmp(a, "--spec") && (v = next())) spec = std::atoi(v);
        else if (!std::strcmp(a, "--ngram") && (v = next())) ngram_max = std::atoi(v);
        else if (!std::strcmp(a, "--ngram-min") && (v = next())) ngram_min = std::atoi(v);
        else if (!std::strcmp(a, "--prefill-rows") && (v = next())) opt.prefill_rows = std::atoi(v);
        else if (!std::strcmp(a, "--prefill-min") && (v = next())) opt.prefill_min = std::atoi(v);
        else if (!std::strcmp(a, "--prefill-slots") && (v = next())) opt.prefill_slots = std::atoi(v);
        else if (!std::strcmp(a, "--prefill-batch-rows") && (v = next())) opt.prefill_batch_rows = std::atoi(v);
        else if (!std::strcmp(a, "--prefill-sub-rows") && (v = next())) opt.prefill_sub_rows = std::atoi(v);
        else if (!std::strcmp(a, "--prefill-cpu-rows") && (v = next())) opt.prefill_cpu_rows = std::atoi(v);
        else if (!std::strcmp(a, "--stream-frac") && (v = next())) opt.prefill_stream_frac = static_cast<float>(std::atof(v));
        else if (!std::strcmp(a, "--ids") && (v = next())) {
            if (!read_ids(v, ids)) { std::fprintf(stderr, "cannot read token ids from %s\n", v); return 2; }
        } else if (!std::strcmp(a, "--tokens") && (v = next())) {
            std::string t = v;
            for (char& c : t) if (c == ',') c = ' ';
            std::istringstream in(t);
            long x;
            while (in >> x) ids.push_back(static_cast<int32_t>(x));
        } else if (!std::strcmp(a, "-n") && (v = next())) n = std::atoi(v);
        else if (!std::strcmp(a, "--repeat") && (v = next())) repeat = std::atoi(v);
        else if (!std::strcmp(a, "--profile") && (v = next())) prof = std::atoi(v);
        else if (!std::strcmp(a, "--trace") && (v = next())) {
            std::string t = v;
            for (char& c : t) if (c == ',') c = ' ';
            std::istringstream in(t);
            int x;
            while (in >> x) trace_at.push_back(x);
        } else if (!std::strcmp(a, "--trace-out") && (v = next())) trace_out = v;
        else if (!std::strcmp(a, "--taps-out") && (v = next())) taps_out = v;
        else if (!std::strcmp(a, "--check-snapshot") && (v = next())) check_snap = std::atoi(v);
        else if (!std::strcmp(a, "--logits") && (v = next())) logits_out = v;
        else if (!std::strcmp(a, "--save-ids") && (v = next())) ids_out = v;
        else if (!std::strcmp(a, "--force") && (v = next())) {
            if (!read_ids(v, forced)) { std::fprintf(stderr, "cannot read token ids from %s\n", v); return 2; }
        } else if (!std::strcmp(a, "--force-out") && (v = next())) force_out = v;
        else return usage();
    }
    if (ids.empty()) return usage();

    auto m = nh::Model::load(opt);
    if (!m) {
        std::fprintf(stderr, "load failed: %s\n", m.error().message.c_str());
        return 1;
    }
    nh::Model& model = **m;
    if (check_snap > 0 && check_snap < static_cast<int>(ids.size())) {
        // prefix, save, rest -> logits A; restore, rest -> logits B: must be equal bit for bit
        std::span<const int32_t> all(ids);
        std::vector<float> a, b;
        nh::StateSnapshot snap;
        auto fail_ = [](const fp4::Error& e) { std::fprintf(stderr, "snapshot check: %s\n", e.message.c_str()); return 1; };
        if (auto e = model.reset(); !e) return fail_(e.error());
        if (auto e = model.prefill(all.subspan(0, check_snap)); !e) return fail_(e.error());
        if (auto e = model.save(snap); !e) return fail_(e.error());
        auto t1 = model.prefill(all.subspan(check_snap));
        if (!t1) return fail_(t1.error());
        if (auto e = model.logits(a); !e) return fail_(e.error());
        if (auto e = model.restore(snap); !e) return fail_(e.error());
        auto t2 = model.prefill(all.subspan(check_snap));
        if (!t2) return fail_(t2.error());
        if (auto e = model.logits(b); !e) return fail_(e.error());
        size_t diff = 0;
        for (size_t i = 0; i < a.size(); ++i) diff += std::memcmp(&a[i], &b[i], 4) != 0;
        std::printf("snapshot check at %d of %zu: next %d / %d, logits differing %zu of %zu: %s\n", check_snap, ids.size(),
                    *t1, *t2, diff, a.size(), diff == 0 && *t1 == *t2 ? "PASS" : "FAIL");
        return diff == 0 && *t1 == *t2 ? 0 : 1;
    }
    if (taps_out) {
        // The residual after every layer for every position (a DFlash 2 drafter's taps are 5 of them): int32 n,
        // int32 layers, the layer ids, [n][layers][2688] f32, then the model's own next token per position (int32 [n])
        int kTapLayers[52];
        for (int l = 0; l < 52; ++l) kTapLayers[l] = l;
        std::vector<float> tv;
        std::vector<int32_t> choice;
        const auto t0 = std::chrono::steady_clock::now();
        if (auto e = model.taps(ids, kTapLayers, tv, choice); !e) { std::fprintf(stderr, "taps failed: %s\n", e.error().message.c_str()); return 1; }
        FILE* f = std::fopen(taps_out, "wb");
        if (!f) { std::fprintf(stderr, "cannot write %s\n", taps_out); return 1; }
        const int32_t hdr[2] = {static_cast<int32_t>(ids.size()), 52};
        std::fwrite(hdr, 4, 2, f);
        std::fwrite(kTapLayers, 4, 52, f);
        std::fwrite(tv.data(), 4, tv.size(), f);
        std::fwrite(choice.data(), 4, choice.size(), f);
        std::fclose(f);
        int same = 0;
        for (size_t t = 0; t + 1 < ids.size(); ++t) same += choice[t] == ids[t + 1];
        std::printf("taps: %zu positions in %.1f s; the model's choice equals the next id at %d of %zu\n", ids.size(),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), same, ids.size() - 1);
        return 0;
    }
    if (!trace_at.empty()) {
        // residual streams after every layer at the given positions, written one after another as f32
        FILE* f = trace_out ? std::fopen(trace_out, "wb") : nullptr;
        for (int at : trace_at) {
            if (at < 0) at += static_cast<int>(ids.size());
            std::vector<float> resid;
            if (auto e = model.trace(ids, at, resid); !e) { std::fprintf(stderr, "trace failed: %s\n", e.error().message.c_str()); return 1; }
            if (f) std::fwrite(resid.data(), 4, resid.size(), f);
            std::printf("traced position %d\n", at);
        }
        if (f) std::fclose(f);
        return 0;
    }
    std::vector<int> out;
    for (int r = 0; r < repeat; ++r) {
        if (auto e = model.reset(); !e) { std::fprintf(stderr, "%s\n", e.error().message.c_str()); return 1; }
        const double cpu0 = model.cpu_busy_seconds();
        const auto t0 = std::chrono::steady_clock::now();
        auto first = model.prefill(ids);
        if (!first) { std::fprintf(stderr, "prefill failed: %s\n", first.error().message.c_str()); return 1; }
        const auto t1 = std::chrono::steady_clock::now();
        if (logits_out) {   // run 0 to the file, run r > 0 to <file>.<r> (is a repeated prefill the same?)
            std::vector<float> lg;
            if (auto e = model.logits(lg); !e) { std::fprintf(stderr, "%s\n", e.error().message.c_str()); return 1; }
            const std::string path = r == 0 ? std::string(logits_out) : std::string(logits_out) + "." + std::to_string(r);
            if (FILE* f = std::fopen(path.c_str(), "wb")) {
                std::fwrite(lg.data(), 4, lg.size(), f);
                std::fclose(f);
            }
        }
        out.assign(1, *first);
        const double cpu1 = model.cpu_busy_seconds();
        int verifies = 0, steps = 0, drafted = 0, kept = 0;
        double verify_s = 0;
        if (spec > 0) {
            std::vector<int32_t> hist(ids.begin(), ids.end()), got;
            hist.push_back(*first);
            nh::DraftPolicy policy;
            while (static_cast<int>(out.size()) < n) {
                int32_t d[nh::kMaxRows];
                const int k = std::min({spec, nh::kMaxRows - 1, n - static_cast<int>(out.size())});
                const nh::Draft dr = k > 0 ? nh::ngram_draft(hist, k, ngram_max, ngram_min, d) : nh::Draft{};
                const int nd = dr.n == 0 ? 0 : fixed_k ? dr.n : policy.choose(dr, k);
                if (nd == 0) {
                    auto t = model.step();
                    if (!t) { std::fprintf(stderr, "step failed: %s\n", t.error().message.c_str()); return 1; }
                    out.push_back(*t);
                    hist.push_back(*t);
                    ++steps;
                    continue;
                }
                got.clear();
                const auto tv = std::chrono::steady_clock::now();
                auto ve = model.verify(std::span<const int32_t>(d, nd), got);
                verify_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tv).count();
                if (auto& e = ve; !e) {
                    std::fprintf(stderr, "verify failed: %s\n", e.error().message.c_str());
                    return 1;
                }
                ++verifies, drafted += nd, kept += static_cast<int>(got.size()) - 1;
                policy.update(nd, static_cast<int>(got.size()) - 1);
                for (int32_t t : got) out.push_back(t), hist.push_back(t);
            }
            out.resize(n);
        } else if (!forced.empty()) {
            FILE* fo = r == 0 && force_out ? std::fopen(force_out, "wb") : nullptr;
            std::vector<float> lg;
            for (int i = 1; i < n && i <= static_cast<int>(forced.size()); ++i) {
                if (auto e = model.set_next(forced[i - 1]); !e) { std::fprintf(stderr, "%s\n", e.error().message.c_str()); return 1; }
                auto t = model.step();
                if (!t) { std::fprintf(stderr, "step failed: %s\n", t.error().message.c_str()); return 1; }
                out.push_back(*t);
                if (fo && model.logits(lg)) std::fwrite(lg.data(), 4, lg.size(), fo);
            }
            if (fo) std::fclose(fo);
        } else {
            for (int i = 1; i < n; ++i) {
                auto t = model.step();
                if (!t) { std::fprintf(stderr, "step failed: %s\n", t.error().message.c_str()); return 1; }
                out.push_back(*t);
            }
        }
        const auto t2 = std::chrono::steady_clock::now();
        const double pre = std::chrono::duration<double>(t1 - t0).count();
        const double dec = std::chrono::duration<double>(t2 - t1).count();
        std::printf("run %d: prompt %zu tokens %.3f s = %.1f tok/s; decode %d tokens %.3f s = %.2f tok/s "
                    "(%.2f ms/token; cores busy %.0f %% of decode time)\n",
                    r, ids.size(), pre, ids.size() / pre, n - 1, dec, (n - 1) / dec, dec * 1e3 / (n - 1),
                    (model.cpu_busy_seconds() - cpu1) / dec * 100.0);
        (void)cpu0;
        if (spec > 0)
            std::printf("speculation: %d steps, %d verify steps, drafted %d, kept %d (%.0f %%), %.2f tokens per verify\n",
                        steps, verifies, drafted, kept, drafted ? 100.0 * kept / drafted : 0.0,
                        verifies ? (kept + verifies) / static_cast<double>(verifies) : 0.0);
        if (spec > 0 && verifies > 0) {
            int vc = 0;
            double vr = 0, vw = 0;
            model.verify_stats(vc, vr, vw);
            std::printf("verify steps: %.2f ms each; in the prompt path's launches %.2f ms, of them blocked on the GPU %.2f ms\n",
                        verify_s * 1e3 / verifies, vr * 1e3 / vc, vw * 1e3 / vc);
        }
    }
    {
        uint64_t hj = 0, hg = 0, hn = 0, hh = 0;
        model.hint_stats(hj, hg, hn, hh);
        if (hj > 0)
            std::printf("read-ahead: %llu jobs with a hint; guessed %llu experts, needed %llu, both %llu "
                        "(recall %.1f %%, precision %.1f %%)\n",
                        static_cast<unsigned long long>(hj), static_cast<unsigned long long>(hg),
                        static_cast<unsigned long long>(hn), static_cast<unsigned long long>(hh),
                        hn ? 100.0 * hh / hn : 0.0, hg ? 100.0 * hh / hg : 0.0);
    }
    std::printf("%s", model.cpu_report().c_str());
    std::printf("adaptive hot set: %llu trades; lent tier: %d blocks, %llu copies\n",
                static_cast<unsigned long long>(model.report().swaps), model.report().lent_slots,
                static_cast<unsigned long long>(model.report().lends));
    {
        const auto h = model.gpu_experts_hist();
        double cnt = 0, sum = 0;
        for (int i = 0; i <= 6; ++i) cnt += h[i], sum += static_cast<double>(i) * h[i];
        std::printf("GPU experts per MoE layer (0..6):");
        for (int i = 0; i <= 6; ++i) std::printf(" %.1f%%", cnt ? 100.0 * h[i] / cnt : 0.0);
        std::printf(", mean %.2f\n", cnt ? sum / cnt : 0.0);
    }
    std::printf("%s", model.prompt_report().c_str());
    std::printf("%s", model.cpu_rows_report().c_str());
    if (prof > 0) {
        auto p = model.profile(prof);
        if (!p) { std::fprintf(stderr, "profile failed: %s\n", p.error().message.c_str()); return 1; }
        std::printf("%s", p->c_str());
    }
    std::printf("generated:");
    for (int t : out) std::printf(" %d", t);
    std::printf("\n");
    if (ids_out)
        if (FILE* f = std::fopen(ids_out, "w")) {
            for (int t : out) std::fprintf(f, "%d\n", t);
            std::fclose(f);
        }
    return 0;
}
