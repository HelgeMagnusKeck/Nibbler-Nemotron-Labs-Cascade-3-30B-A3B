// dflash_spec_tests.cpp - nh_dflash_spec_tests: the drafter must not change what the model writes. A rewrite
// (tests/nh/spec/rewrite.ids) token for token as plain decode, as nh_spec_tests asks of prompt lookup; new code
// (newcode.ids) too, and as the same drafts give without the drafter; the same after a restored snapshot, after its K
// and V came back from system RAM, for a prompt read in two calls and with a sampler. Needs the checkpoint and the drafter's folder (src/model/devdirs.h); about 30 s.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "src/model/devdirs.h"
#include "src/nh/dflash/share.h"
#include "src/nh/model.h"
#include "src/nh/nh.h"

using namespace fp4;

namespace {

int failed = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    std::fflush(stdout);   // a run cut off by its time limit still says how far it came
    failed += ok ? 0 : 1;
}
[[noreturn]] void stop(const char* what, const std::string& why) {
    std::printf("FAIL  %s: %s\n", what, why.c_str());
    std::exit(1);
}

struct Run {
    std::vector<int32_t> out;
    std::vector<std::vector<int32_t>> rounds;   // the drafts each round checked (none: a plain step)
    int passes = 0, drafted = 0, kept = 0;
    double seconds = 0;
};
enum class How { plain, policy, all, replay };

// `count` more tokens, the model standing before text's last one. replay: the rounds of `as`, without the drafter.
Run decode(nh::Model& m, std::vector<int32_t> text, int count, How how, const Run* as = nullptr) {
    Run r;
    nh::RoundDrafter drafter(m);
    std::vector<int32_t> got;
    const auto t0 = std::chrono::steady_clock::now();
    while (static_cast<int>(r.out.size()) < count) {
        int32_t d[nh::kCopyRows];
        const int left = count - static_cast<int>(r.out.size()) - 1;
        int k = 0;
        bool pass = false;
        if (how == How::replay) {
            const auto& was = as->rounds[r.rounds.size()];
            k = static_cast<int>(was.size());
            std::copy(was.begin(), was.end(), d);
        } else if (how == How::policy && left > 0) {
            auto n = drafter.draft(text, {}, std::min(left, nh::kCopyRows - 1), d);
            if (!n) stop("draft", n.error().message);
            k = *n;
            pass = drafter.from_model();
        } else if (how == How::all && left > 0) {
            auto b = m.draft();
            if (!b) stop("draft", b.error().message);
            k = std::min(left, nh::df::kDDrafts);
            std::copy_n((*b)->token, k, d);
            pass = true;
        }
        r.rounds.emplace_back(d, d + k);
        got.clear();
        if (k > 0) {
            if (auto v = m.verify(std::span<const int32_t>(d, static_cast<size_t>(k)), got); !v) stop("verify", v.error().message);
        } else {
            auto t = m.step();
            if (!t) stop("step", t.error().message);
            got.push_back(*t);
        }
        const int kept = static_cast<int>(got.size()) - 1;
        if (pass) ++r.passes, r.drafted += k, r.kept += kept;
        if (how == How::policy && left > 0) drafter.update(k, kept);
        r.out.insert(r.out.end(), got.begin(), got.end());
        text.insert(text.end(), got.begin(), got.end());
    }
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return r;
}
std::string compared(const Run& want, const Run& r) {
    const auto at = std::mismatch(want.out.begin(), want.out.end(), r.out.begin(), r.out.end()).first - want.out.begin();
    return std::format("{} passes, {} drafts checked, {} kept{}", r.passes, r.drafted, r.kept,
                       want.out == r.out ? "" : std::format(", first difference at {}", at));
}

std::vector<int32_t> read_ids(const std::string& path) {
    std::vector<int32_t> v;
    std::ifstream f(path);
    for (int32_t x; f >> x;) v.push_back(x);
    if (v.empty()) stop("cannot read", path);
    return v;
}

}  // namespace

int main() {
    const std::string drafter = model::dev_drafter_dir();
    if (!std::filesystem::exists(std::filesystem::path(drafter) / "config.json")) {
        std::printf("FAIL  no drafter in %s, set NIBBLER_DRAFTER_DIR\n", drafter.c_str());
        return 1;
    }
    std::string path = __FILE__;
    path = path.substr(0, path.find_last_of("/\\") + 1);
    const std::vector<int32_t> rewrite = read_ids(path + "../spec/rewrite.ids"), code = read_ids(path + "newcode.ids");
    nh::ModelOptions opt;
    opt.dir = model::dev_model_dir();
    opt.draft_model = drafter;
    opt.max_ctx = 8192;
    opt.adapt_spares = 0;             // as in nh_spec_tests: where an expert runs must not differ between the runs
    opt.prefill_stream_frac = 0.6f;
    auto loaded = nh::Model::load(opt);
    if (!loaded) stop("load", loaded.error().message);
    nh::Model& m = **loaded;
    check(m.has_drafter(), "the drafter is loaded");
    // The RTX 4070's form has the same minute and writes a fifth as fast on the N1X (tools/check4070.ps1: cold experts
    // on cores that others use too).
    constexpr int kTokens = nh::kRowSteps ? 300 : 80, kShort = nh::kRowSteps ? 150 : 40;

    auto start = [&](const std::vector<int32_t>& prompt) {   // read anew: the text up to the first token
        if (auto e = m.reset(); !e) stop("reset", e.error().message);
        auto t = m.prefill(prompt);
        if (!t) stop("prefill", t.error().message);
        std::vector<int32_t> text = prompt;
        text.push_back(*t);
        return text;
    };

    {
        const Run plain = decode(m, start(rewrite), kTokens, How::plain);
        const Run some = decode(m, start(rewrite), kTokens, How::policy), all = decode(m, start(rewrite), kTokens, How::all);
        // The RTX 4070's 8-row steps and those with experts on the cores may round differently from its plain ones, and that goes on
        // in the state, so a reply may part there: how far apart plain decode has the two tokens where it does, and the same
        // drafts without the drafter.
        auto as_plain = [&](const Run& r) {
            if (r.out == plain.out) return true;
            if (nh::kRowSteps) return false;
            const auto at = std::mismatch(plain.out.begin(), plain.out.end(), r.out.begin(), r.out.end()).first - plain.out.begin();
            decode(m, start(rewrite), static_cast<int>(at) + 1, How::plain);
            std::vector<float> l;
            if (auto e = m.logits(l); !e) stop("logits", e.error().message);
            const float gap = l[static_cast<size_t>(plain.out[static_cast<size_t>(at)])] - l[static_cast<size_t>(r.out[static_cast<size_t>(at)])];
            const bool again = decode(m, start(rewrite), kTokens, How::replay, &r).out == r.out;
            std::printf("      they part at token %d: logits %.3f apart, %s without the drafter\n", static_cast<int>(at), gap, again ? "the same" : "another reply");
            return again && gap < 0.25f;
        };
        check(as_plain(some), std::format("rewrite: {} tokens as plain decode, the policy's counts: {}", kTokens, compared(plain, some)));
        check(as_plain(all), std::format("rewrite: the same with 7 drafts every round: {}", compared(plain, all)));
    }

    // New code, where most drafts fail. Verify steps of the N1X (kRowSteps) are plain steps to the bit, so the reply is
    // plain decode's; elsewhere a near-tie may turn it, whoever drafts, but the drafter itself must not: the recorded
    // rounds checked again without it write the same.
    const Run plain = decode(m, start(code), kTokens, How::plain);
    const Run some = decode(m, start(code), kTokens, How::policy), all = decode(m, start(code), kTokens, How::all);
    const Run replay = decode(m, start(code), kTokens, How::replay, &some);
    check(some.out == replay.out, std::format("new code: {} tokens as the same drafts give without the drafter running: {}", kTokens, compared(replay, some)));
    if constexpr (nh::kRowSteps) {
        check(plain.out == some.out, std::format("new code: equal to plain decode, the policy's counts: {}", compared(plain, some)));
        check(plain.out == all.out, std::format("new code: equal to plain decode, 7 drafts every round: {}", compared(plain, all)));
    }
    check(all.kept > kTokens / 3, std::format("new code: the drafter writes a third of the reply when it runs every round: {} of {}", all.kept, kTokens));
    std::printf("      plain %.1f tok/s, with the drafter %.1f\n", kTokens / plain.seconds, kTokens / some.seconds);

    // back to the snapshot taken behind the prompt: the rings keep the prompt, the reply is written again
    {
        const std::vector<int32_t> text = start(code);
        nh::StateSnapshot snap;
        if (auto e = m.save(snap); !e) stop("snapshot", e.error().message);
        const Run once = decode(m, text, kShort, How::all);
        if (auto e = m.restore(snap); !e) stop("restore", e.error().message);
        const Run again = decode(m, text, kShort, How::all);
        check(once.out == again.out && once.kept == again.kept,
              std::format("after a restored snapshot the same {} tokens from the same drafts: {}", kShort, compared(once, again)));
    }

    // The host cache (src/nh/engine): the conversation's K and V parked in system RAM, another one read and written over
    // them, then the first brought back. The drafter's rings hold the other one's rows by then and start empty.
    {
        const std::vector<int32_t> text = start(code);
        const int n = static_cast<int>(code.size());
        nh::StateSnapshot snap;
        std::vector<uint8_t> kv(static_cast<size_t>(n) * static_cast<size_t>(m.memory().kv_position));
        if (auto e = m.save(snap); !e) stop("snapshot", e.error().message);
        if (auto e = m.kv_save(0, n, kv.data(), true); !e) stop("kv_save", e.error().message);
        const Run live = decode(m, text, kShort, How::all);
        decode(m, start(rewrite), 20, How::all);
        if (auto e = m.kv_load(0, n, kv.data(), true); !e) stop("kv_load", e.error().message);
        if (auto e = m.put_ids(0, code); !e) stop("put_ids", e.error().message);
        if (auto e = m.restore(snap); !e) stop("restore", e.error().message);
        if (auto e = m.set_next(text.back()); !e) stop("set_next", e.error().message);   // the other one wrote there
        const Run back = decode(m, text, kShort, How::all);
        if constexpr (nh::kRowSteps)
            check(live.out == back.out, std::format("brought back from system RAM: the same {} tokens: {}", kShort, compared(live, back)));
        std::printf("      drafts kept a pass: %.2f with the prompt in the rings, %.2f after the way through system RAM\n",
                    static_cast<double>(live.kept) / live.passes, static_cast<double>(back.kept) / back.passes);
    }

    // The engine reads a long prompt in several calls: the drafter must know the prompt as from one.
    {
        const size_t cut = rewrite.size() / 2;
        const Run one = decode(m, start(rewrite), kShort, How::all);
        if (auto e = m.reset(); !e) stop("reset", e.error().message);
        const auto first = std::span<const int32_t>(rewrite).first(cut), rest = std::span<const int32_t>(rewrite).subspan(cut);
        if (auto t = m.prefill(first, static_cast<int>(rest.size())); !t) stop("prefill", t.error().message);
        auto t = m.prefill(rest);
        if (!t) stop("prefill", t.error().message);
        std::vector<int32_t> text = rewrite;
        text.push_back(*t);
        const Run two = decode(m, text, kShort, How::all);
        check(std::abs(one.kept - two.kept) <= 5, std::format("a prompt read in two calls: {} drafts kept, from one call {}", two.kept, one.kept));
    }

    // The widest step while hidden states wait for the draft model, as many as may (DFlash::keep_up): none of them may be
    // lost, so the next pass has to see what it sees after steps of 8 rows on the same text.
    if (const int most = m.most_rows(); most > 64) {
        const Run text = decode(m, start(rewrite), kTokens, How::plain);
        nh::df::Out seen[2];
        for (int way = 0; way < 2; ++way) {
            start(rewrite);
            std::vector<int32_t> got;
            bool ok = true;
            for (size_t at = 0; at < 64 + static_cast<size_t>(most);) {
                const int rows = way && at >= 64 ? most : 8;
                got.clear();
                ok &= m.verify(std::span(text.out).subspan(at, static_cast<size_t>(rows) - 1), got).has_value() && static_cast<int>(got.size()) == rows;
                at += static_cast<size_t>(rows);
                if (!ok) break;
            }
            if (!ok) stop("wide step", "a draft of plain decode's was not kept");
            auto b = m.draft();
            if (!b) stop("draft", b.error().message);
            seen[way] = **b;
        }
        int same = 0;
        float apart = 0.0f;
        for (int i = 0; i < nh::df::kDDrafts; ++i) same += seen[0].token[i] == seen[1].token[i], apart = std::max(apart, std::abs(seen[0].p[i] - seen[1].p[i]));
        check(same == nh::df::kDDrafts && apart < 0.005f, std::format("a pass after 64 waiting rows and a step of {}: {} of {} drafts as after steps of 8, "
                                                                     "their chances at most {:.4f} apart (0.005)", most, same, nh::df::kDDrafts, apart));
    }

    // A sampler: a draft stays only where the sampler drew it. The N1X's verify steps draw once per kept row, so a seed
    // gives plain decode's reply; elsewhere the draws are counted per row checked and it is another one, the same every
    // time.
    {
        nh::SampleParams sp{};
        sp.temperature = 0.8f;
        sp.top_p = 0.95f;
        sp.repetition = 1.0f;
        sp.seed = 11;
        auto sampled = [&] {
            if (auto e = m.set_sampling(sp); !e) stop("sampling", e.error().message);
            return decode(m, start(code), kShort, How::policy);
        };
        const Run a = sampled(), b = sampled();
        if constexpr (nh::kRowSteps) {
            if (auto e = m.set_sampling(sp); !e) stop("sampling", e.error().message);
            const Run p = decode(m, start(code), kShort, How::plain);
            check(p.out == a.out, std::format("{} sampled tokens as plain decode draws them: {}", kShort, compared(p, a)));
        }
        check(a.out == b.out && a.kept > 0, std::format("{} sampled tokens, twice the same for a seed: {}", kShort, compared(a, b)));
        check(!std::equal(a.out.begin(), a.out.end(), plain.out.begin()), "and the sampler was on");
    }
    std::printf("%s (%d failed)\n", failed == 0 ? "PASS" : "FAIL", failed);
    return failed == 0 ? 0 : 1;
}
