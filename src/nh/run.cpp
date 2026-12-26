// run.cpp - nh-run: loads Cascade-3, reads a prompt given as token ids, decodes greedily and prints the speeds
// (prompt and decode tokens per second, the cores' busy share), the generated ids and optionally the logits of the
// prompt's last position for a comparison with the reference (tools/ref).
#ifdef _WIN32
#include <windows.h>
#else
#include "src/sys/linux.h"
#endif

#include <cmath>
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
#include "src/nh/dflash/share.h"
#include "src/nh/draft.h"
#include "src/nh/machine.h"
#include "src/nh/model.h"
#include "src/nh/nh.h"

using namespace fp4;

namespace {

int usage() {
    std::fprintf(stderr,
                 "nh-run [--dir <checkpoint>] [--stats routing_stats.json] [--ctx N] [--budget-mib N] [--reserve-mib N] [--no-hint] [--no-adapt] [--adapt-spares N] [--adapt-half-life T] [--adapt-margin M] [--f32-sums] [--f8 | --no-f8] [--no-pv16] [--no-kv8] [--no-k8attn] [--moe4] [--attn4] [--prefill-rows N] [--prefill-min N] [--prefill-slots N] [--prefill-batch-rows N]\n"
                 "       [--prefill-sub-rows N] [--prefill-cpu-rows N] [--stream-frac F]\n"
                 "       (--ids <file of token ids> | --tokens <id,id,...>) [-n <decode tokens>] [--logits <out.bin>]\n"
                 "       [--bench <ids>,<ids>,... [--save-ids <prefix>]] [--rows-bench <steps> [--rows <n>,<n>,...] [--verify-prof]] [--follow <reply ids> [--at <place>]] [--parts <ids>=<reply>,...] (with --spec N: written with drafts)\n"
                 "       [--drafter-dir <folder> [--ab] [--draft-fixed K] [--drafts-out <file>]] (a draft model for --spec; --ab: --bench writes each reply without, with, with, without it)\n"
                 "       [--save-ids <file>] [--force <ids> --force-out <logits.bin>] [--repeat N] [--profile <tokens>] [--trace <pos,pos,...> --trace-out <file>] [--taps-out <file> [--taps-gen N] [--tap-layers a,b,...]]\n");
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

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Written {
    std::vector<int32_t> out;
    int steps = 0, verifies = 0, drafted = 0, kept = 0;
    double verify_s = 0;
    int passes = 0, from_model = 0, kept_model = 0;   // of a draft model: its passes, its drafts checked and kept
    double pass_s = 0;
};

// Writes n tokens after a prompt that was just read (first: its next token) with drafts of at most `spec` tokens
// (0: plain steps), as the server's loop does. draft_fixed >= 0: a pass of the draft model and this many of its drafts
// every round.
Result<void> write_tokens(nh::Model& model, const std::vector<int32_t>& ids, int first, int n, int spec, bool fixed_k,
                          int ngram_max, int ngram_min, bool use_model, int draft_fixed, Written& w) {
    std::vector<int32_t> hist(ids), got;
    hist.push_back(first);
    w.out.assign(1, first);
    nh::RoundDrafter drafter(model, true, use_model);
    while (static_cast<int>(w.out.size()) < n) {
        int32_t d[nh::kCopyRows];
        const int k = std::min({spec, nh::kCopyRows - 1, n - static_cast<int>(w.out.size())});
        int nd = 0;
        bool pass = false;
        const double t0 = now_s();
        if (k > 0 && fixed_k) nd = nh::ngram_draft(hist, k, ngram_max, ngram_min, d).n;
        else if (k > 0 && draft_fixed >= 0) {
            auto b = model.draft();
            if (!b) return std::unexpected(b.error());
            nd = std::min({draft_fixed, nh::df::kDDrafts, k});
            std::copy_n((*b)->token, nd, d);
            pass = true;
        } else if (k > 0) {
            auto b = drafter.draft(hist, {}, k, d);
            if (!b) return std::unexpected(b.error());
            nd = *b;
            pass = drafter.from_model();
        }
        if (pass) ++w.passes, w.pass_s += now_s() - t0;
        if (nd == 0) {
            auto t = model.step();
            if (!t) return std::unexpected(t.error());
            w.out.push_back(*t);
            hist.push_back(*t);
            ++w.steps;
            if (k > 0) drafter.update(0, 0);
            continue;
        }
        got.clear();
        const double t1 = now_s();
        if (auto e = model.verify(std::span<const int32_t>(d, nd), got); !e) return e;
        w.verify_s += now_s() - t1;
        const int kept = static_cast<int>(got.size()) - 1;
        ++w.verifies, w.drafted += nd, w.kept += kept;
        if (pass) w.from_model += nd, w.kept_model += kept;
        drafter.update(nd, kept);
        for (int32_t t : got) w.out.push_back(t), hist.push_back(t);
    }
    w.out.resize(n);
    return {};
}

// --bench: one line per prompt file, everything after one load.
int bench(nh::Model& model, const std::string& files, int n, int repeat, int spec, bool fixed_k, int ngram_max,
          int ngram_min, bool ab, int draft_fixed, const char* save) {
    std::vector<std::string> list;
    for (size_t a = 0; a <= files.size();) {
        const size_t b = std::min(files.find(',', a), files.size());
        if (b > a) list.push_back(files.substr(a, b - a));
        a = b + 1;
    }
    const int legs = ab ? 4 : 1;   // without, with, with, without the draft model
    for (int r = 0; r < repeat; ++r)
        for (size_t li = 0; li < list.size() * legs; ++li) {
            const std::string& f = list[li / legs];
            const int leg = static_cast<int>(li % legs);
            const bool use_model = !ab || leg == 1 || leg == 2;
            std::vector<int32_t> ids;
            if (!read_ids(f.c_str(), ids)) { std::fprintf(stderr, "cannot read token ids from %s\n", f.c_str()); return 2; }
            std::string name = f.substr(f.find_last_of("/\\") + 1);
            name = name.substr(0, name.find('.'));
            if (auto e = model.reset(); !e) { std::fprintf(stderr, "%s\n", e.error().message.c_str()); return 1; }
            const double t0 = now_s();
            auto first = model.prefill(ids);
            if (!first) { std::fprintf(stderr, "prefill failed: %s\n", first.error().message.c_str()); return 1; }
            const double t1 = now_s();
            Written w;
            if (auto e = write_tokens(model, ids, *first, n, spec, fixed_k, ngram_max, ngram_min, use_model, use_model ? draft_fixed : -1, w); !e) {
                std::fprintf(stderr, "writing failed: %s\n", e.error().message.c_str());
                return 1;
            }
            const double t2 = now_s();
            const double plain_ms = w.steps ? (t2 - t1 - w.verify_s - w.pass_s) * 1e3 / w.steps : 0.0;
            std::printf("%-10s prompt %6zu %6.3f s | wrote %4d: %7.1f tok/s | plain %4d x %6.2f ms, verify %4d x %6.2f ms, "
                        "drafted %5d kept %5d", name.c_str(), ids.size(), t1 - t0, n - 1, (n - 1) / (t2 - t1), w.steps,
                        plain_ms, w.verifies, w.verifies ? w.verify_s * 1e3 / w.verifies : 0.0, w.drafted, w.kept);
            if (w.passes > 0)
                std::printf(" | draft model %4d x %5.2f ms, drafted %4d kept %4d", w.passes, w.pass_s * 1e3 / w.passes, w.from_model, w.kept_model);
            std::printf("\n");
            std::fflush(stdout);
            if (save && leg < 2)
                if (FILE* o = std::fopen((std::string(save) + (r ? "r" + std::to_string(r) + "." : "") + name + (ab ? leg ? ".b.out" : ".a.out" : ".out")).c_str(), "w")) {
                    for (int32_t t : w.out) std::fprintf(o, "%d\n", t);
                    std::fclose(o);
                }
        }
    return 0;
}

// --rows-bench: a verify step's time by its rows, `reps` steps each, all drafts right and then the middle one wrong
// (the drafts are what plain steps wrote before).
int rows_bench(nh::Model& model, const std::vector<int32_t>& ids, int reps, bool prof, const std::string& only) {
    const auto bad = [](const Error& e) { std::fprintf(stderr, "rows bench: %s\n", e.message.c_str()); return 1; };
    const int cap = model.most_rows();
    std::vector<int32_t> ref;
    auto fresh = [&]() -> Result<int> {
        if (auto e = model.reset(); !e) return std::unexpected(e.error());
        return model.prefill(ids);
    };
    auto f = fresh();
    if (!f) return bad(f.error());
    ref.push_back(*f);
    const int need = 700;
    const double t0 = now_s();
    for (int i = 0; i < need; ++i) {
        auto t = model.step();
        if (!t) return bad(t.error());
        ref.push_back(*t);
    }
    const double plain = (now_s() - t0) / need;
    std::printf("plain step %.3f ms\n", plain * 1e3);
    if (prof) model.profile_verify(true);
    std::vector<int32_t> got;
    for (int rows = 2; rows <= cap; rows += rows < 8 ? 1 : rows < 32 ? 8 : rows < 64 ? 16 : rows < 128 ? 32 : 64) {
        if (!only.empty() && ("," + only + ",").find("," + std::to_string(rows) + ",") == std::string::npos) continue;
        double ms[2] = {};
        for (int wrong = 0; wrong < 2; ++wrong) {
            size_t at = ref.size();
            std::vector<double> t;
            for (int i = 0; i < reps; ++i) {
                if (at + rows + 1 > ref.size()) {
                    if (auto e = fresh(); !e) return bad(e.error());
                    at = 0;   // ref[at] is the token returned last
                }
                std::vector<int32_t> d(ref.begin() + at + 1, ref.begin() + at + rows);
                const int w = (rows - 1) / 2;
                if (wrong) d[w] = (d[w] + 7919) % nh::kVocab;
                got.clear();
                const double a = now_s();
                if (auto e = model.verify(d, got); !e) return bad(e.error());
                t.push_back((now_s() - a) * 1e3);
                const int want = wrong ? w + 1 : rows;
                if (static_cast<int>(got.size()) != want)
                    std::printf("  rows %d at %zu: %zu tokens instead of %d\n", rows, at, got.size(), want);
                at += got.size();
                if (at < ref.size() && got.back() != ref[at]) at = ref.size();   // off the reference: start over
            }
            std::sort(t.begin(), t.end());
            ms[wrong] = t[t.size() / 2];
        }
        std::printf("verify %3d rows: all kept %7.2f ms = %5.2f plain steps; half kept %7.2f ms = %5.2f\n", rows, ms[0],
                    ms[0] / (plain * 1e3), ms[1], ms[1] / (plain * 1e3));
        std::fflush(stdout);
    }
    std::printf("%s", model.verify_profile().c_str());
    return 0;
}

// --follow <reply ids>: the model led along a reply it wrote before, in plain steps, plain steps again, and steps of 8
// and of the most rows with a wrong draft in each and a plain step behind it. Compared at every step's end: by how much
// the reply's token leads the best other one (nats), against the first plain pass. The second one shows what the
// adaptive experts alone change; a wrong state or a wrong expert would stand out from it.
int follow(nh::Model& model, const std::vector<int32_t>& ids, const std::vector<int32_t>& ref, int repeat) {
    const auto bad = [](const Error& e) { std::fprintf(stderr, "follow: %s\n", e.message.c_str()); return 1; };
    const int n = static_cast<int>(ref.size());
    std::vector<float> first(n, 0.0f), lg;
    uint32_t seed = 1;
    const auto roll = [&](int m) { seed = seed * 1664525u + 1013904223u; return static_cast<int>((seed >> 8) % static_cast<uint32_t>(m)); };
    for (int pass = 0; pass < 2 + 2 * repeat; ++pass) {
        const int rows = pass < 2 ? 1 : pass % 2 == 0 ? nh::kMaxRows : model.most_rows();
        if (auto e = model.reset(); !e) return bad(e.error());
        auto f = model.prefill(ids);
        if (!f) return bad(f.error());
        if (auto e = model.set_next(ref[0]); !e) return bad(e.error());
        std::vector<float> off[2];   // after plain steps, after verify steps
        int flips[2] = {};
        std::string where;
        std::vector<int32_t> got;
        bool plain = false;
        for (int at = 0; at + 1 < n; plain = !plain) {   // ref[at] is the token returned last
            const int k = std::min(rows, n - at) - 1;
            const bool one = rows == 1 || k < 1 || plain;
            got.clear();
            if (one) {
                auto s = model.step();
                if (!s) return bad(s.error());
                got.push_back(*s);
            } else {
                std::vector<int32_t> d(ref.begin() + at + 1, ref.begin() + at + 1 + k);
                const int w = roll(std::min(k, 48));
                d[w] = (d[w] + 7919) % nh::kVocab;
                if (auto e = model.verify(d, got); !e) return bad(e.error());
            }
            at += static_cast<int>(got.size());
            if (auto e = model.logits(lg); !e) return bad(e.error());
            const int32_t r = ref[at];
            const float mine = lg[r];
            lg[r] = -1e30f;
            const float lead = mine - *std::max_element(lg.begin(), lg.end());
            if (pass == 0) first[at] = lead;
            off[!one].push_back(std::fabs(lead - first[at]));
            flips[!one] += lead < 0;
            if (off[!one].back() > 3.0f)
                where += " " + std::to_string(at) + (one ? "p" : "v") + "(" + std::to_string(first[at]).substr(0, 4) + " to " + std::to_string(lead).substr(0, 4) + ")";
            if (got.back() != r)
                if (auto e = model.set_next(r); !e) return bad(e.error());
        }
        for (int v = 0; v < 2; ++v) {
            auto& o = off[v];
            if (o.empty()) continue;
            std::sort(o.begin(), o.end());
            double sum = 0;
            for (float x : o) sum += x;
            std::printf("follow %4d rows, after %s steps: %5zu places, lead off by %.3f on average, median %.3f, 99 %% %.2f, most %.2f; another token at %d\n",
                        rows, v ? "verify" : "plain ", o.size(), sum / o.size(), o[o.size() / 2], o[o.size() * 99 / 100], o.back(), flips[v]);
        }
        if (!where.empty()) std::printf("   off by over 3:%s\n", where.c_str());
        std::fflush(stdout);
    }
    return 0;
}

// --parts <prompt>:<reply>,...: which part of the FP8 prompt read moves the model. Each prompt is read exactly and then with
// each set of exact parts; after it 160 plain steps are led along the reply. Printed: how far the leads of the reply's
// tokens are from those after the exact read (nats, average and the 90 % place), and the read's time.
int parts(nh::Model& model, const std::string& list, int repeat) {
    const auto bad = [](const Error& e) { std::fprintf(stderr, "parts: %s\n", e.message.c_str()); return 1; };
    constexpr int kSets[] = {15, 15, 0, 1, 2, 4, 8, 3, 5, 9, 7, 11, 13, 14, 12};
    constexpr int kSetsN = static_cast<int>(std::size(kSets)), kPlaces = 160;
    std::vector<float> all[kSetsN];
    double secs[kSetsN] = {};
    std::vector<float> lg;
    for (size_t a = 0; a < list.size();) {
        const size_t b = std::min(list.find(',', a), list.size()), mid = list.find('=', a);
        std::vector<int32_t> ids, ref;
        if (mid >= b || !read_ids(list.substr(a, mid - a).c_str(), ids) || !read_ids(list.substr(mid + 1, b - mid - 1).c_str(), ref)) return 2;
        a = b + 1;
        const int n = std::min(kPlaces, static_cast<int>(ref.size()));
        std::vector<float> exact(n);
        for (int s = 0; s < kSetsN; ++s) {
            model.prompt_exact_parts(kSets[s]);
            double best = 1e9;
            for (int i = 0; i < repeat; ++i) {
                if (auto e = model.reset(); !e) return bad(e.error());
                const double t0 = now_s();
                if (auto f = model.prefill(ids); !f) return bad(f.error());
                best = std::min(best, now_s() - t0);
            }
            secs[s] += best;
            for (int at = 0; at < n; ++at) {
                if (auto e = model.logits(lg); !e) return bad(e.error());
                const float mine = lg[ref[at]];
                lg[ref[at]] = -1e30f;
                const float lead = mine - *std::max_element(lg.begin(), lg.end());
                if (s == 0) exact[at] = lead;
                else all[s].push_back(std::fabs(lead - exact[at]));
                if (auto e = model.set_next(ref[at]); !e) return bad(e.error());
                if (auto t = model.step(); !t) return bad(t.error());
            }
        }
    }
    for (int s = 1; s < kSetsN; ++s) {
        auto& o = all[s];
        std::sort(o.begin(), o.end());
        double sum = 0;
        for (float x : o) sum += x;
        std::printf("exact:%s%s%s%s%s lead off by %.3f on average, 90 %% %.2f; read %.3f s\n", kSets[s] & 1 ? " mamba" : "", kSets[s] & 2 ? " attention" : "",
                    kSets[s] & 4 ? " shared" : "", kSets[s] & 8 ? " experts" : "", kSets[s] ? "" : " none", sum / o.size(), o[o.size() * 9 / 10], secs[s]);
    }
    return 0;
}

// --follow with --at N: only place N of the reply, `repeat` times each in plain steps, steps of 8 and of the most rows at
// random lengths: by how much the reply's token leads there. A difference between the averages is a lean of the wide form.
int lean(nh::Model& model, const std::vector<int32_t>& ids, const std::vector<int32_t>& ref, int place, int repeat, const std::string& only) {
    const auto bad = [](const Error& e) { std::fprintf(stderr, "lean: %s\n", e.message.c_str()); return 1; };
    uint32_t seed = 1;
    const auto roll = [&](int m) { seed = seed * 1664525u + 1013904223u; return static_cast<int>((seed >> 8) % static_cast<uint32_t>(m)); };
    std::vector<float> lg;
    std::vector<int32_t> got;
    for (int rows : {1, nh::kMaxRows, 64, model.most_rows()}) {
        if (!only.empty() && ("," + only + ",").find("," + std::to_string(rows) + ",") == std::string::npos) continue;
        std::string all;
        double sum = 0, sq = 0;
        for (int i = 0; i < repeat; ++i) {
            if (auto e = model.reset(); !e) return bad(e.error());
            if (auto f = model.prefill(ids); !f) return bad(f.error());
            if (auto e = model.set_next(ref[0]); !e) return bad(e.error());
            for (int at = 0; at < place;) {
                const int k = std::min(rows == 1 ? 0 : rows / 2 + roll(rows / 2), static_cast<int>(ref.size()) - at - 1);
                got.clear();
                if (k == 0) {
                    auto s = model.step();
                    if (!s) return bad(s.error());
                    got.push_back(*s);
                } else {
                    std::vector<int32_t> d(ref.begin() + at + 1, ref.begin() + at + 1 + k);
                    if (at + k >= place) d[place - at - 1] = (d[place - at - 1] + 7919) % nh::kVocab;   // the step ends there
                    if (auto e = model.verify(d, got); !e) return bad(e.error());
                }
                at += static_cast<int>(got.size());
                if (got.back() != ref[at] && at < place)
                    if (auto e = model.set_next(ref[at]); !e) return bad(e.error());
            }
            if (auto e = model.logits(lg); !e) return bad(e.error());
            const float mine = lg[ref[place]];
            lg[ref[place]] = -1e30f;
            const double lead = mine - *std::max_element(lg.begin(), lg.end());
            sum += lead, sq += lead * lead;
            all += " " + std::to_string(lead).substr(0, 5);
        }
        const double mean = sum / repeat;
        std::printf("lean %4d rows: lead %.2f on average, spread %.2f:%s\n", rows, mean, std::sqrt(std::max(0.0, sq / repeat - mean * mean)), all.c_str());
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);   // as the server's step loop
#else
    sys::raise_thread();
#endif
    nh::ModelOptions opt;
#ifdef _WIN32
    opt.dir = fp4::model::kDevModelDir;
#else
    opt.dir = fp4::model::dev_model_dir();   // no folder is compiled in: NIBBLER_MODEL_DIR or NIBBLER_MODELS
#endif
    std::vector<int32_t> ids;
    int n = 128, repeat = 1, prof = 0, spec = 0, ngram_max = 3, ngram_min = 2;
    bool fixed_k = false;
    int draft_fixed = -1;                 // --draft-fixed: a pass and this many of its drafts every round
    const char* drafts_out = nullptr;     // --drafts-out: plain steps, a pass before each: position, 7 tokens, 7 shares
    bool ab = false;                      // --ab
    std::string rows_only;                // --rows 8,64: only these row counts in --rows-bench
    std::vector<int> trace_at;
    int check_snap = -1;
    std::string bench_files;               // --bench
    std::vector<int32_t> reply;            // --follow
    int place = 0;                         // --at
    std::string parts_list;                // --parts
    int rows_reps = 0;                     // --rows-bench
    bool verify_prof = false;              // --verify-prof
    const char* trace_out = nullptr;
    const char* taps_out = nullptr;
    int taps_gen = 0;                      // --taps-gen: decode this many tokens first, dump prompt + reply
    std::vector<int> tap_layers;           // --tap-layers: the layers dumped (default: all 52)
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
        else if (!std::strcmp(a, "--f8")) opt.prompt_f8 = true;
        else if (!std::strcmp(a, "--moe4")) opt.prompt_moe4 = true;
        else if (!std::strcmp(a, "--attn4")) opt.prompt_attn4 = true;
        else if (!std::strcmp(a, "--no-pv16")) opt.prompt_pv16 = false;
        else if (!std::strcmp(a, "--no-kv8")) opt.kv8 = false;
        else if (!std::strcmp(a, "--no-k8attn")) opt.prompt_k8 = false;
        else if (!std::strcmp(a, "--verify-runner")) opt.verify_graph = false;
        else if (!std::strcmp(a, "--spec-fixed")) fixed_k = true;
        else if (!std::strcmp(a, "--drafter-dir") && (v = next())) opt.draft_model = v;
        else if (!std::strcmp(a, "--draft-fixed") && (v = next())) draft_fixed = std::atoi(v);
        else if (!std::strcmp(a, "--drafts-out") && (v = next())) drafts_out = v;
        else if (!std::strcmp(a, "--ab")) ab = true;
        else if (!std::strcmp(a, "--rows") && (v = next())) rows_only = v;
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
        else if (!std::strcmp(a, "--bench") && (v = next())) bench_files = v;
        else if (!std::strcmp(a, "--parts") && (v = next())) parts_list = v;
        else if (!std::strcmp(a, "--at") && (v = next())) place = std::atoi(v);
        else if (!std::strcmp(a, "--rows-bench") && (v = next())) rows_reps = std::atoi(v);
        else if (!std::strcmp(a, "--follow") && (v = next())) {
            if (!read_ids(v, reply)) { std::fprintf(stderr, "cannot read token ids from %s\n", v); return 2; }
        } else if (!std::strcmp(a, "--verify-prof")) verify_prof = true;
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
        else if (!std::strcmp(a, "--taps-gen") && (v = next())) taps_gen = std::atoi(v);
        else if (!std::strcmp(a, "--tap-layers") && (v = next())) {
            std::string t = v;
            for (char& c : t) if (c == ',') c = ' ';
            std::istringstream in(t);
            int x;
            while (in >> x) tap_layers.push_back(x);
        }
        else if (!std::strcmp(a, "--check-snapshot") && (v = next())) check_snap = std::atoi(v);
        else if (!std::strcmp(a, "--logits") && (v = next())) logits_out = v;
        else if (!std::strcmp(a, "--save-ids") && (v = next())) ids_out = v;
        else if (!std::strcmp(a, "--force") && (v = next())) {
            if (!read_ids(v, forced)) { std::fprintf(stderr, "cannot read token ids from %s\n", v); return 2; }
        } else if (!std::strcmp(a, "--force-out") && (v = next())) force_out = v;
        else return usage();
    }
    if (ids.empty() && bench_files.empty() && parts_list.empty()) return usage();

    if (taps_out || !opt.verify_graph) opt.prefill_slots = std::max(opt.prefill_slots, 10);   // these steps copy the Mamba states there
    auto m = nh::Model::load(opt);
    if (!m) {
        std::fprintf(stderr, "load failed: %s\n", m.error().message.c_str());
        return 1;
    }
    nh::Model& model = **m;
    if (!bench_files.empty()) return bench(model, bench_files, n, repeat, spec, fixed_k, ngram_max, ngram_min, ab && model.has_drafter(), model.has_drafter() ? draft_fixed : -1, ids_out);
    if (!parts_list.empty()) return parts(model, parts_list, repeat);
    if (place > 0 && place < static_cast<int>(reply.size())) return lean(model, ids, reply, place, repeat, rows_only);
    if (reply.size() > 1) return follow(model, ids, reply, repeat);
    if (rows_reps > 0) return rows_bench(model, ids, rows_reps, verify_prof, rows_only);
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
        // A drafter's taps: the residual after the chosen layers for every position. int32 n, int32 layers, the layer
        // ids, [n][layers][2688] f32, then the model's own next token per position (int32 [n]), then the ids (int32 [n])
        if (tap_layers.empty())
            for (int l = 0; l < 52; ++l) tap_layers.push_back(l);
        const size_t plen = ids.size();
        if (taps_gen > 0) {
            if (auto e = model.reset(); !e) { std::fprintf(stderr, "%s\n", e.error().message.c_str()); return 1; }
            auto t = model.prefill(ids);
            for (int i = 0; t && i < taps_gen; ++i) {
                ids.push_back(*t);
                if (*t == 2 || *t == 11) break;   // the reply's end
                t = model.step();
            }
            if (!t) { std::fprintf(stderr, "taps: %s\n", t.error().message.c_str()); return 1; }
        }
        std::vector<float> tv;
        std::vector<int32_t> choice;
        const auto t0 = std::chrono::steady_clock::now();
        if (auto e = model.taps(ids, tap_layers, tv, choice); !e) { std::fprintf(stderr, "taps failed: %s\n", e.error().message.c_str()); return 1; }
        FILE* f = std::fopen(taps_out, "wb");
        if (!f) { std::fprintf(stderr, "cannot write %s\n", taps_out); return 1; }
        const int32_t hdr[2] = {static_cast<int32_t>(ids.size()), static_cast<int32_t>(tap_layers.size())};
        std::fwrite(hdr, 4, 2, f);
        std::fwrite(tap_layers.data(), 4, tap_layers.size(), f);
        std::fwrite(tv.data(), 4, tv.size(), f);
        std::fwrite(choice.data(), 4, choice.size(), f);
        std::fwrite(ids.data(), 4, ids.size(), f);
        std::fclose(f);
        int same = 0;
        for (size_t t = 0; t + 1 < ids.size(); ++t) same += choice[t] == ids[t + 1];
        std::printf("taps: %zu positions (prompt %zu) in %.1f s; the model's choice equals the next id at %d of %zu\n", ids.size(), plen,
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
        Written w;
        if (drafts_out) {
            FILE* fd = std::fopen(drafts_out, "w");
            if (!fd) { std::fprintf(stderr, "cannot write %s\n", drafts_out); return 1; }
            for (int i = 1; i < n; ++i) {
                auto dr = model.draft();
                if (!dr) { std::fprintf(stderr, "draft failed: %s\n", dr.error().message.c_str()); return 1; }
                std::fprintf(fd, "%d", model.position());
                for (const int t : (*dr)->token) std::fprintf(fd, " %d", t);
                for (const float p : (*dr)->p) std::fprintf(fd, " %.4f", p);
                std::fprintf(fd, "\n");
                auto t = model.step();
                if (!t) { std::fprintf(stderr, "step failed: %s\n", t.error().message.c_str()); return 1; }
                out.push_back(*t);
            }
            std::fclose(fd);
        } else if (spec > 0) {
            if (auto e = write_tokens(model, ids, *first, n, spec, fixed_k, ngram_max, ngram_min, true, model.has_drafter() ? draft_fixed : -1, w); !e) {
                std::fprintf(stderr, "writing failed: %s\n", e.error().message.c_str());
                return 1;
            }
            out.assign(w.out.begin(), w.out.end());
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
                        w.steps, w.verifies, w.drafted, w.kept, w.drafted ? 100.0 * w.kept / w.drafted : 0.0,
                        w.verifies ? (w.kept + w.verifies) / static_cast<double>(w.verifies) : 0.0);
        if (w.passes > 0)
            std::printf("draft model: %d passes of %.2f ms, %d of its drafts checked, %d kept (%.0f %%)\n", w.passes,
                        w.pass_s * 1e3 / w.passes, w.from_model, w.kept_model, w.from_model ? 100.0 * w.kept_model / w.from_model : 0.0);
        if (spec > 0 && w.verifies > 0) {
            int vc = 0;
            double vr = 0, vw = 0;
            model.verify_stats(vc, vr, vw);
            std::printf("verify steps: %.2f ms each", w.verify_s * 1e3 / w.verifies);
            if (vc > 0) std::printf("; in the prompt path's launches %.2f ms, of them blocked on the GPU %.2f ms", vr * 1e3 / vc, vw * 1e3 / vc);
            std::printf("\n");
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
