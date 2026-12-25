// lookup_tests.cpp - the lookup's window policy learning from rounds it did not draft (src/engine/README.md "Both
// draft sources in one round", docs/LEVERS.md 11): WindowPolicy::judge counts a proposal against the tokens a round
// wrote as the policy's own rounds count (kept while equal, refused at the first difference, nothing refused when one
// side ends first), and the trap it ends: a 16+ class that saw one refusal loses the E/T rule to 8-row DFlash rounds
// that keep 7 of 7 and, never tried, never recovers; judged rounds lift it until the lookup wins again. CPU only, no
// model, milliseconds.
// usage: engine_lookup_tests
#include <cstdio>
#include <format>
#include <string>
#include <vector>

#include "src/engine/lookup.h"
#include "src/engine/policy.h"

namespace {

long long g_checks = 0, g_fails = 0;
bool expect(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fails;
    return ok;
}

using V = std::vector<int32_t>;
using fp4::engine::RoundCost;
using fp4::engine::WindowPolicy;

// The class's counts as the policy's own update would leave them, through acceptance(): two policies agree when their
// acceptance agrees after the same history.
bool same(const WindowPolicy& a, const WindowPolicy& b, int L) { return a.acceptance(L) == b.acceptance(L); }

void test_judge() {
    std::printf("judge: a proposal against the written tokens, counted as a drafted round\n");
    {   // refused at the 4th token: 3 kept, one refusal, like a round that offered 4 drafts and kept 3
        WindowPolicy a, b;
        a.judge(40, V{1, 2, 3, 9, 5}, V{1, 2, 3, 4, 5, 6});
        b.update(40, 4, 3, true);
        expect(same(a, b, 40), std::format("refused at the 4th: acceptance {:.4f} = update(4, 3, refused) {:.4f}", a.acceptance(40), b.acceptance(40)));
    }
    {   // all 6 written tokens equal: 6 kept, no refusal (the proposal goes on beyond the round)
        WindowPolicy a, b;
        a.judge(40, V{1, 2, 3, 4, 5, 6, 7, 8}, V{1, 2, 3, 4, 5, 6});
        b.update(40, 6, 6, false);
        expect(same(a, b, 40) && a.acceptance(40) > WindowPolicy().acceptance(40),
               std::format("written tokens end first: acceptance {:.4f} = update(6, 6) {:.4f}, above the prior", a.acceptance(40), b.acceptance(40)));
    }
    {   // the proposal ends first, all equal: no refusal
        WindowPolicy a, b;
        a.judge(40, V{1, 2}, V{1, 2, 3, 4});
        b.update(40, 2, 2, false);
        expect(same(a, b, 40), std::format("proposal ends first: acceptance {:.4f} = update(2, 2) {:.4f}", a.acceptance(40), b.acceptance(40)));
    }
    {   // refused at once, and the empty proposal counts nothing
        WindowPolicy a, b;
        a.judge(40, V{7}, V{1, 2});
        b.update(40, 1, 0, true);
        expect(same(a, b, 40) && a.acceptance(40) < WindowPolicy().acceptance(40),
               std::format("refused at once: acceptance {:.4f}, below the prior", a.acceptance(40)));
        WindowPolicy c;
        c.judge(40, V{}, V{1, 2});
        expect(same(c, WindowPolicy(), 40), "an empty proposal changes nothing");
    }
    {   // only the match's own class learns
        WindowPolicy a;
        a.judge(40, V{1, 2, 3}, V{1, 2, 3});
        expect(same(a, WindowPolicy(), 8) && same(a, WindowPolicy(), 2), "classes of other match lengths unchanged");
    }
}

// The App's C# edit at its sampling (2026-12-22, NIBBLER_SOURCE_TRACE): one lookup round of 21 drafts kept 12 and the
// 16+ class fell to 0.929; from there each 8-row DFlash round keeping 7 of 7 beat the lookup's E/T by a few percent for
// 100+ rounds of a copy the lookup proposed right. Here the same with the prior round costs: the lookup must win again
// after a few judged rounds, and without them it must not (the trap is real).
void test_trap() {
    std::printf("trap: a long copy written by DFlash rounds that keep 7 of 7\n");
    RoundCost cost;
    const double flash = 8.0 / cost.ms(8, true);   // E = 8 (7 of 7 kept) over an 8-row round with the drafter block
    WindowPolicy plain, judged;
    plain.update(64, 21, 12, true);   // the refused copy round
    judged.update(64, 21, 12, true);
    double v = 0;
    plain.drafts(64, 31, cost, true, &v);
    expect(v < flash, std::format("after one refusal the lookup loses: E/T {:.4f} < DFlash {:.4f} (acceptance {:.3f})", v, flash, plain.acceptance(64)));
    int rounds = 0;
    V text(8);
    for (; rounds < 64; ++rounds) {
        for (int j = 0; j < 8; ++j) text[static_cast<size_t>(j)] = 100 + 8 * rounds + j;
        V prop = text;
        prop.push_back(1);   // the proposal goes on past the round
        judged.judge(64, prop, text);
        judged.drafts(64, 31, cost, true, &v);
        if (v > flash) break;
    }
    expect(rounds < 64 && rounds <= 4, std::format("judged rounds lift it: the lookup wins after {} rounds of 8 (E/T {:.4f} > {:.4f}, acceptance {:.3f})",
                                                    rounds + 1, v, flash, judged.acceptance(64)));
    plain.drafts(64, 31, cost, true, &v);
    expect(v < flash, std::format("unjudged it stays below: E/T {:.4f} < {:.4f}", v, flash));
}

}  // namespace

int main() {
    test_judge();
    test_trap();
    std::printf("engine_lookup_tests: %lld checks, %lld failed\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
