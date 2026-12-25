// predict_tests.cpp - RequestSpec::prediction (OpenAI's predicted outputs, src/engine/README.md "Prediction field").
// lookup: PromptLookup's side text on the host (no model): where its places sit among the prompt's and the written
// tokens', that a match never crosses its ends, that tokens() stays prompt + written. engine (loads the model; run
// through tools\gpu.ps1): an edit whose prompt shows the file with line numbers, through fp4::Engine with and without the
// prediction: the same tokens greedy and sampled with a fixed seed (NIBBLER_SPEC=match, the seed-exact acceptance),
// kept drafts from the prediction counted (Finish::prediction_accepted), and the conversation cache keeps the request's
// real tokens (a follow-up resumes as far as without the prediction).
// Lever 10 ("Line-numbered views"): unnumbered - the copies (RequestSpec::unnumbered) in the lookup on the host and
// text::strip_line_numbers on the read tools' formats; engine: the same edit with the view's text without its numbers
// as copies gives the same tokens, greedy and sampled, and its kept drafts do not count as the prediction's.
// Levers 44 and 12 (README "Edit copy", "Copy corpus"): editcopy - replacements learnt while copying, on a model of the
// lookup's rounds (no model): learnt, carried, dropped after refusals, nothing changed when nothing is learnt; corpus -
// the cross-request copy corpus (no model): keys, pieces, ties, the ring, a retry; engine: the same tokens with edit copy
// off and on, and a request's retry from the corpus (the engine is opened with 16 MiB of corpus; salted requests stay
// out of it).
// usage: engine_predict_tests [lookup] [unnumbered] [editcopy] [corpus] [engine] [wide] (none: all but wide; wide: the
// engine part with 128-row rounds)
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "src/engine/corpus.h"
#include "src/engine/edit_copy.h"
#include "src/engine/lookup.h"
#include "src/model/devdirs.h"
#include "src/server/engine_api.h"
#include "src/text/line_numbers.h"
#include "src/text/tokenizer.h"

namespace {

long long g_checks = 0, g_fails = 0;
bool expect(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fails;
    return ok;
}

using V = std::vector<int32_t>;
using fp4::engine::PromptLookup;

std::string show(std::span<const int32_t> v) {
    std::string s;
    for (int32_t t : v) s += std::format("{} ", t);
    return s;
}

void test_lookup() {
    std::printf("lookup: the side text\n");
    {   // no side: as before
        PromptLookup l;
        l.push(V{1, 2, 3, 9, 1, 2, 3});
        const PromptLookup::Match m = l.find();
        expect(m.length == 3 && !m.side && m.start == 3 && m.avail == 4, std::format("no side: length {} start {} avail {}", m.length, m.start, m.avail));
    }
    {   // equal length in the prompt and the side: the side is newer, it wins; tokens() without it
        PromptLookup l;
        l.push(V{5, 1, 2, 7, 8, 9});
        l.set_side(V{1, 2, 3, 4});
        l.push(V{1, 2});
        const PromptLookup::Match m = l.find();
        const auto p = l.proposal(m);
        expect(m.side && m.length == 2 && p.size() == 2 && p[0] == 3 && p[1] == 4,
               std::format("a tie goes to the side: side {} length {} proposes {}", m.side, m.length, show(p)));
        expect(l.tokens().size() == 8 && l.tokens()[6] == 1, std::format("tokens() is prompt + written ({} tokens)", l.tokens().size()));
    }
    {   // a longer match in the prompt beats the side
        PromptLookup l;
        l.push(V{4, 1, 2, 7, 4});
        l.set_side(V{1, 2, 3});
        l.push(V{1, 2});   // suffix 4 1 2: in the prompt with length 3, in the side with length 2
        const PromptLookup::Match m = l.find();
        expect(!m.side && m.length == 3 && l.proposal(m)[0] == 7, std::format("the longer prompt match wins: side {} length {}", m.side, m.length));
    }
    {   // a match does not run across the side's start, and the side's last token proposes nothing
        PromptLookup l;
        l.push(V{6, 9});
        l.set_side(V{9, 6, 9});   // the prompt ends 6 9 and the side starts 9: no match of length 3 across it
        l.push(V{6, 9});          // suffix 9 6 9: side place 2 matches 3 but is its last; the prompt's 6 9 wins
        const PromptLookup::Match m = l.find();
        expect(!m.side && m.length == 2, std::format("the side's last token proposes nothing: side {} length {} avail {}", m.side, m.length, m.avail));
        PromptLookup l2;
        l2.push(V{3, 8});
        l2.set_side(V{8, 5});
        l2.push(V{3, 8});
        const PromptLookup::Match m2 = l2.find();   // 3 8 is in the prompt (length 2); in the side only "8" (length 1)
        expect(!m2.side && m2.length == 2, std::format("no match across the side's start: side {} length {}", m2.side, m2.length));
    }
    {   // written tokens are newer than the side: a tie goes to them
        PromptLookup l;
        l.push(V{0});
        l.set_side(V{1, 2, 3});
        l.push(V{1, 2, 4, 1, 2});
        const PromptLookup::Match m = l.find();
        expect(!m.side && m.length == 2 && l.proposal(m)[0] == 4, std::format("written beat the side on a tie: side {} proposes {}", m.side, show(l.proposal(m))));
    }
    {   // clear() drops the side
        PromptLookup l;
        l.push(V{1});
        l.set_side(V{1, 2});
        l.clear();
        l.push(V{1, 1});
        const PromptLookup::Match m = l.find();
        expect(!m.side && m.length == 1, std::format("clear drops the side: side {} length {}", m.side, m.length));
    }
}

std::string numbered(const std::string& s);
std::string source_file(bool renamed);

// ------------------------------------------------------------------------------------------------ edit copy, corpus

using fp4::engine::CopyCorpus;
using fp4::engine::EditCopy;

// A model of the lookup's rounds on the host: the "model" writes `target` after `prompt`. Each round drafts the
// lookup's proposal (all of it, at most window - 1 tokens), keeps the drafts equal to the target and adds the target's
// next token; a round without a match writes one token. Edit copy on or off, the corpus when given; copies: the
// prompt's file as side text (lever 10's copies).
struct Sim {
    int rounds = 0, kept = 0, edit_kept = 0, corpus_kept = 0;
    int64_t learnt = 0, hits = 0, misses = 0;
    int reps = 0;
    EditCopy::View rep0;
};
Sim simulate(const V& prompt, const V& target, bool edit, const CopyCorpus* corpus = nullptr, int window = 32,
             const V& copies = {}, int offer = 1 << 30, int drafter_every = 0) {
    PromptLookup look;
    look.push(prompt);
    if (!copies.empty()) look.set_side(V{}, copies);
    EditCopy ec;
    ec.clear();
    Sim s;
    size_t pos = 0;
    while (pos < target.size()) {
        PromptLookup::Match m = look.find();
        const int want = window - 1;
        if (corpus && m.length < PromptLookup::kMaxMatch) {
            const int len = corpus->find(look.tokens(), want, &look.built());
            if (len >= 12 && len > m.length && !look.built().empty()) {   // generate.cpp kCorpusMinMatch
                m = PromptLookup::Match{};
                m.length = len, m.avail = static_cast<int>(look.built().size()), m.built = m.corpus = true;
            }
        }
        if (edit) m = ec.propose(look, m, want);
        const std::span<const int32_t> p = look.proposal(m);
        // offer: the batch's grant; drafter_every: every n-th round the drafter's drafts win (no lookup drafts; the
        // round writes one token here)
        const bool drafter = drafter_every > 0 && s.rounds % drafter_every == 0;
        const int d = m.length > 0 && !drafter ? std::min({static_cast<int>(p.size()), want, offer}) : 0;
        const bool carried = edit && ec.carried(d);
        const size_t left = target.size() - pos;
        int k = 0;
        while (k < d && static_cast<size_t>(k) < left && p[static_cast<size_t>(k)] == target[pos + static_cast<size_t>(k)]) ++k;
        const size_t e = std::min(static_cast<size_t>(k) + 1, left);
        look.push(std::span<const int32_t>(target).subspan(pos, e));
        if (edit) ec.observe(look, d > 0, d, k, k < d && static_cast<size_t>(k) < left, static_cast<int>(e));
        if (carried && d > 0) s.edit_kept += k;
        if (m.corpus) s.corpus_kept += k;
        s.kept += k;
        pos += e;
        ++s.rounds;
    }
    s.learnt = ec.learnt(), s.hits = ec.hits(), s.misses = ec.misses(), s.reps = ec.replacements();
    if (s.reps > 0) s.rep0 = ec.replacement(0);
    return s;
}

// A made-up source file of `lines` lines: indentation 5, three tokens of 1000.. (a deterministic sequence, so lines
// differ), the name `name` on the lines in `with` (every k-th), four more tokens, a line end 6.
V make_file(int lines, const V& name, int every, uint32_t seed = 12345) {
    V f;
    uint32_t x = seed;
    auto next = [&] { x = x * 1103515245u + 12345u; return static_cast<int32_t>(1000 + (x >> 8) % 3000); };
    for (int l = 0; l < lines; ++l) {
        f.push_back(5);
        for (int i = 0; i < 3; ++i) f.push_back(next());
        if (every > 0 && l % every == 0) f.insert(f.end(), name.begin(), name.end());
        for (int i = 0; i < 4; ++i) f.push_back(next());
        f.push_back(6);
    }
    return f;
}
V replace_all(const V& v, const V& a, const V& b, size_t from_place = 0, size_t to_place = SIZE_MAX) {
    V out;
    size_t place = 0;
    for (size_t i = 0; i < v.size();) {
        if (i + a.size() <= v.size() && std::equal(a.begin(), a.end(), v.begin() + static_cast<ptrdiff_t>(i))) {
            const bool on = place >= from_place && place < to_place;
            ++place;
            const V& w = on ? b : a;
            out.insert(out.end(), w.begin(), w.end());
            i += a.size();
            continue;
        }
        out.push_back(v[i++]);
    }
    return out;
}
V cat(std::initializer_list<V> parts) {
    V out;
    for (const V& p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

void test_editcopy() {
    std::printf("editcopy: replacements learnt while copying (lever 44)\n");
    const V name{100, 101}, renamed{200};
    const V file = make_file(60, name, 4);                 // 15 places of the name
    const V ask = {7, 100, 101, 8, 200, 9};                 // "rename 100 101 to 200"
    const V prompt = cat({V{1}, file, ask, V{10, 11}});
    {   // nothing learnt, nothing followed: propose hands the plain match back unchanged
        PromptLookup look;
        look.push(prompt);
        look.push(V(file.begin(), file.begin() + 20));
        EditCopy ec;
        ec.clear();
        const PromptLookup::Match m = look.find();
        const PromptLookup::Match r = ec.propose(look, m, 31);
        expect(!r.built && r.start == m.start && r.length == m.length && r.avail == m.avail && !ec.carried(31),
               std::format("nothing learnt: the plain match as it is (built {}, start {} = {})", r.built, r.start, m.start));
    }
    {   // rename everywhere: one replacement learnt, carried at the later places; fewer rounds
        const V target = replace_all(file, name, renamed);
        const Sim off = simulate(prompt, target, false), on = simulate(prompt, target, true);
        expect(on.reps == 1 && on.rep0.a == name && on.rep0.b == renamed,
               std::format("rename: learnt {} replacement(s), the first {} -> {}", on.reps, show(on.rep0.a), show(on.rep0.b)));
        expect(on.rounds < off.rounds && on.hits >= 10 && on.misses == 0,
               std::format("rename everywhere: {} rounds with edit copy, {} without; replacements kept {} times, refused {}",
                           on.rounds, off.rounds, on.hits, on.misses));
        std::printf("  rename: tokens per round %.2f -> %.2f\n", double(target.size()) / off.rounds, double(target.size()) / on.rounds);
        // the same with the file as the copies (lever 10's side text) and only the view of it in the prompt
        const Sim on_side = simulate(cat({V{1}, ask, V{10, 11}}), target, true, nullptr, 32, file);
        const Sim off_side = simulate(cat({V{1}, ask, V{10, 11}}), target, false, nullptr, 32, file);
        expect(on_side.rounds < off_side.rounds && on_side.hits >= 10,
               std::format("rename from the copies (side text): {} rounds with, {} without; kept {} times", on_side.rounds,
                           off_side.rounds, on_side.hits));
        // wide rounds (128 rows)
        const Sim off128 = simulate(prompt, target, false, nullptr, 128), on128 = simulate(prompt, target, true, nullptr, 128);
        expect(on128.rounds < off128.rounds, std::format("rename, 128-row rounds: {} rounds with, {} without", on128.rounds, off128.rounds));
    }
    {   // short rounds (3 to 7 drafts) end inside a longer replacement: the rest of it is proposed, then the source again
        const V longer{200, 201, 202};
        const V target = replace_all(file, name, longer);
        const V p4 = cat({V{1}, file, V{7, 100, 101, 8, 200, 201, 202, 9}, V{10, 11}});
        std::string rows;
        bool fewer = true;
        for (int w = 4; w <= 8; ++w) {
            const Sim off = simulate(p4, target, false, nullptr, w), on = simulate(p4, target, true, nullptr, w);
            fewer &= on.rounds < off.rounds && on.misses == 0;
            rows += std::format(" {}: {} / {}", w - 1, on.rounds, off.rounds);
        }
        expect(fewer, std::format("rename, short rounds (drafts: rounds with / without):{}", rows));
        // proposals of 31 tokens of which the round offers only 3 to 7: the model's own token after the last offered
        // draft may sit inside a replacement and goes on with the proposal
        rows.clear();
        fewer = true;
        for (int g = 3; g <= 7; ++g) {
            const Sim off = simulate(p4, target, false, nullptr, 32, {}, g), on = simulate(p4, target, true, nullptr, 32, {}, g);
            fewer &= on.rounds < off.rounds && on.misses == 0;
            rows += std::format(" {}: {} / {}", g, on.rounds, off.rounds);
        }
        expect(fewer, std::format("rename, fewer drafts offered than proposed (offered: rounds with / without):{}", rows));
    }
    {   // a dense rename (SQL's `o.cust_id = c.cust_id`): two places 2 tokens apart on every other line, the second
        // place closer behind the first than kMinRun (the replay of 2026-12-22 lost all of its gain once to a rule
        // that learnt nothing there)
        V f;
        uint32_t x = 99;
        auto rnd = [&] { x = x * 1103515245u + 12345u; return static_cast<int32_t>(1000 + (x >> 8) % 3000); };
        for (int l = 0; l < 40; ++l) {
            f.insert(f.end(), {5, rnd(), rnd(), rnd(), rnd(), rnd(), rnd(), rnd(), 6});
            f.insert(f.end(), {5, rnd(), rnd(), rnd(), 100, 101, 77, 78, 100, 101, rnd(), rnd(), 6});
        }
        const V target = replace_all(f, name, renamed);
        const V p6 = cat({V{1}, f, ask, V{10, 11}});
        const Sim off = simulate(p6, target, false), on = simulate(p6, target, true);
        expect(on.rounds * 3 < off.rounds * 2 && on.misses == 0,
               std::format("dense rename (2 places a line): {} rounds with, {} without (learnt {}, kept {} times)", on.rounds, off.rounds,
                           on.learnt, on.hits));
        // the same with every other round the drafter's (where copies break often its drafts win): the replacement is
        // still confirmed in the drafter's rounds (the replay's SQL rename once learnt it and never carried it)
        const V one{300}, other{301};
        const V f1 = replace_all(f, name, one), t1 = replace_all(f, name, other);
        const V p7 = cat({V{1}, f1, V{7, 300, 8, 301, 9}, V{10, 11}});
        const Sim offd = simulate(p7, t1, false, nullptr, 32, {}, 1 << 30, 2), ond = simulate(p7, t1, true, nullptr, 32, {}, 1 << 30, 2);
        expect(ond.rounds * 4 < offd.rounds * 3 && ond.hits > 10,
               std::format("dense rename of one token, every other round the drafter's: {} rounds with, {} without (learnt {}, "
                           "kept {} times)", ond.rounds, offd.rounds, ond.learnt, ond.hits));
    }
    {   // an insertion after a token (` scale` -> ` scale` `_by`): learnt with the token before it
        const V nm{300}, nm2{300, 301};
        const V f2 = make_file(60, nm, 4, 999);
        const V target = replace_all(f2, nm, nm2);
        const V p2 = cat({V{1}, f2, V{7, 300, 8, 300, 301, 9}});
        const Sim off = simulate(p2, target, false), on = simulate(p2, target, true);
        expect(on.reps >= 1 && on.rep0.a == nm && on.rep0.b == nm2 && on.rounds < off.rounds,
               std::format("insertion: {} -> {} learnt, {} rounds with, {} without", show(on.rep0.a), show(on.rep0.b), on.rounds, off.rounds));
    }
    {   // a rename at the first 5 places only: the replacement is refused at the 6th place and dropped
        const V target = replace_all(file, name, renamed, 0, 5);
        const Sim off = simulate(prompt, target, false), on = simulate(prompt, target, true);
        expect(on.misses >= 1 && on.reps == 0 && on.rounds <= off.rounds + 2,
               std::format("rename in part of the file: refused {} time(s), {} replacement(s) left, {} rounds with, {} without",
                           on.misses, on.reps, on.rounds, off.rounds));
    }
    {   // an ordinary edit (one line changed, nothing repeats): edit copy costs nothing
        V target = file;
        const size_t at = file.size() / 2;
        target.erase(target.begin() + static_cast<ptrdiff_t>(at), target.begin() + static_cast<ptrdiff_t>(at + 3));
        target.insert(target.begin() + static_cast<ptrdiff_t>(at), {7777, 7778, 7779, 7780});
        const Sim off = simulate(prompt, target, false), on = simulate(prompt, target, true);
        expect(on.rounds <= off.rounds + 1, std::format("ordinary edit: {} rounds with edit copy, {} without (learnt {}, refused {})",
                                                        on.rounds, off.rounds, on.learnt, on.misses));
        // no copy at all (new text): the same rounds
        V fresh;
        for (int i = 0; i < 400; ++i) fresh.push_back(5000 + (i * 7919) % 2000);
        const Sim off2 = simulate(prompt, fresh, false), on2 = simulate(prompt, fresh, true);
        expect(on2.rounds == off2.rounds && on2.learnt == 0,
               std::format("new text: {} rounds with, {} without, learnt {}", on2.rounds, off2.rounds, on2.learnt));
        // host time of edit copy per round when it finds nothing (the ordinary edit: a cursor to walk, nothing learnt
        // that holds; new text: no cursor): the same simulated rounds with and without it, best of 5 x 20 runs
        auto per_round = [&](const V& t, bool edit) {
            double best = 1e30;
            int rounds = 1;
            for (int rep = 0; rep < 5; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int k = 0; k < 20; ++k) rounds = simulate(prompt, t, edit).rounds;
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20);
            }
            return best / rounds;
        };
        std::printf("  host time per round (lookup + simulation, us): ordinary edit %.2f off, %.2f on; new text %.2f off, %.2f on\n",
                    per_round(target, false), per_round(target, true), per_round(fresh, false), per_round(fresh, true));
    }
    {   // records alike but for their values (JSONL), one record's price and bin changed to a price another record has:
        // the plain match jumps to that record, whose values differ from the edited one's neighbours. The replay of
        // 2026-12-22 learnt 9 such record-to-record "replacements" there and lost 9 rounds; none may be carried now.
        V recs;
        uint32_t x = 4711;
        auto rnd = [&] { x = x * 1103515245u + 12345u; return static_cast<int32_t>(3000 + (x >> 8) % 500); };
        std::vector<std::array<int32_t, 2>> price(60);
        for (int i = 0; i < 60; ++i) {
            price[static_cast<size_t>(i)] = {rnd(), rnd()};
            if (i == 48) price[48] = {3333, 3401};
            recs.insert(recs.end(), {5, 900, 1000 + i, 901, rnd(), rnd(), 902, rnd(), 903, rnd(), 904,
                                     price[static_cast<size_t>(i)][0], price[static_cast<size_t>(i)][1], 905, rnd(), 906});
        }
        V target = recs;
        const size_t at = 16 * 16;   // record 17
        target[at + 11] = 3333, target[at + 12] = 3402, target[at + 14] = 3499;
        const V p5 = cat({V{1}, recs, V{7, 3333, 3402, 9}});
        const Sim off = simulate(p5, target, false), on = simulate(p5, target, true);
        expect(on.rounds <= off.rounds && on.misses == 0,
               std::format("records alike, one changed: {} rounds with, {} without (learnt {}, refused {})", on.rounds, off.rounds,
                           on.learnt, on.misses));
    }
    {   // a deletion everywhere (a qualifier dropped at every place)
        const V q{400, 401};
        const V f3 = make_file(60, q, 3, 4242);
        const V target = replace_all(f3, q, V{});
        const V p3 = cat({V{1}, f3, V{7, 400, 401, 9}});
        const Sim off = simulate(p3, target, false), on = simulate(p3, target, true);
        expect(on.rounds < off.rounds, std::format("deletion everywhere: {} rounds with, {} without (learnt {}, kept {} times)",
                                                   on.rounds, off.rounds, on.learnt, on.hits));
    }
}

void test_corpus() {
    std::printf("corpus: the cross-request copy corpus (lever 12)\n");
    V out;
    {
        CopyCorpus c(1 << 20);
        expect(c.capacity() == 65536 && c.memory() == 65536 * 16, std::format("1 MiB: {} tokens, {} bytes", c.capacity(), c.memory()));
        c.add(V{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
        int len = c.find(V{50, 2, 3, 4, 5, 6, 7}, 16, &out);
        expect(len == 6 && out == V{8, 9, 10}, std::format("a 6-token match proposes the rest of its piece: length {} proposes {}", len, show(out)));
        len = c.find(V{3, 4, 5, 6, 7}, 16, &out);
        expect(len == 0 && out.empty(), std::format("5 tokens are below the key: length {}", len));
        len = c.find(V{1, 2, 3, 4, 5, 6, 7, 8}, 2, &out);
        expect(len == 8 && out == V{9, 10}, std::format("max caps the proposal: length {} proposes {}", len, show(out)));
        len = c.find(V{5, 6, 7, 8, 9, 10}, 16, &out);
        expect(len == 0, std::format("a piece's last token proposes nothing: length {}", len));
        c.add(V{11, 12, 13, 14, 15, 16, 17});
        len = c.find(V{7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 16, &out);
        expect(len == 6 && out == V{17}, std::format("no match across a piece's start: length {} (6 within the second piece)", len));
        c.add(V{50, 2, 3, 4, 5, 6, 7, 99});
        len = c.find(V{2, 3, 4, 5, 6, 7}, 16, &out);
        expect(len == 6 && out == V{99}, std::format("a tie goes to the newest piece: length {} proposes {}", len, show(out)));
        len = c.find(V{1, 2, 3, 4, 5, 6, 7}, 16, &out);
        expect(len == 7 && out == V{8, 9, 10}, std::format("a longer older match beats a newer shorter one: length {} proposes {}", len, show(out)));
    }
    {   // the ring: old pieces are overwritten and never matched again
        CopyCorpus c(1);   // the smallest: 4,096 tokens
        expect(c.capacity() == 4096, std::format("the smallest ring: {} tokens", c.capacity()));
        const V first{21, 22, 23, 24, 25, 26, 27, 28};
        c.add(first);
        for (int i = 0; i < 10; ++i) {
            V filler;
            for (int j = 0; j < 1000; ++j) filler.push_back(30000 + i * 1000 + j);
            c.add(filler);
        }
        int len = c.find(V{21, 22, 23, 24, 25, 26, 27}, 16, &out);
        expect(len == 0, std::format("an overwritten piece is gone: length {}", len));
        len = c.find(V{39000, 39001, 39002, 39003, 39004, 39005}, 4, &out);
        expect(len == 6 && out == V{39006, 39007, 39008, 39009}, std::format("the newest piece is found: length {} proposes {}", len, show(out)));
        V big(10000, 7);   // larger than half the ring: its tail only
        big.back() = 8;
        c.add(big);
        expect(c.added() == 8 + 10000 + 2048, std::format("a piece over half the ring keeps its tail ({} tokens added)", c.added()));
    }
    {   // a key repeated thousands of times: the lookup looks at kTries places and still finds the newest
        CopyCorpus c(1 << 20);
        V rep;
        for (int i = 0; i < 3000; ++i) rep.insert(rep.end(), {5, 5, 5, 5, 5, 5, 40 + i % 7});
        c.add(rep);
        const int len = c.find(V{5, 5, 5, 5, 5, 5}, 4, &out);
        expect(len == 6 && !out.empty() && out[0] == 40 + 2999 % 7, std::format("a common key: length {} proposes {}", len, show(out)));
    }
    {   // a retry: the second request copies the first one's reply from the corpus (simulated rounds)
        const V name{100, 101};
        const V file = make_file(80, name, 0, 777);   // the reply of the first request
        const V prompt{1, 2, 3, 4, 5, 6, 7, 8, 9};
        CopyCorpus c(1 << 20);
        c.add(cat({prompt, file}));
        const Sim off = simulate(prompt, file, false), on = simulate(prompt, file, false, &c);
        expect(on.rounds * 5 < off.rounds && on.corpus_kept > static_cast<int>(file.size()) * 9 / 10,
               std::format("retry: {} rounds with the corpus, {} without; {} of {} tokens kept from it", on.rounds, off.rounds,
                           on.corpus_kept, file.size()));
        // a request that matches nothing in the corpus: the same rounds
        V fresh;
        for (int i = 0; i < 300; ++i) fresh.push_back(6000 + (i * 7919) % 2000);
        const Sim a = simulate(prompt, fresh, false), b = simulate(prompt, fresh, false, &c);
        expect(a.rounds == b.rounds && b.corpus_kept == 0, std::format("no match: {} rounds with the corpus, {} without", b.rounds, a.rounds));
    }
    {   // host time: adding a 64K-token request, and a round's lookup that finds nothing in a full 64 MiB corpus
        CopyCorpus c(int64_t{64} << 20);
        uint32_t x = 99;
        auto next = [&] { x = x * 1103515245u + 12345u; return static_cast<int32_t>((x >> 8) % 150000); };
        V piece(65536);
        double add_ms = 0;
        for (int k = 0; k < 64; ++k) {   // 4M tokens: the ring is full
            for (int32_t& t : piece) t = next();
            const auto t0 = std::chrono::steady_clock::now();
            c.add(piece);
            add_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        V seq(4096);
        for (int32_t& t : seq) t = next();
        int found = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < 10000; ++k) {
            seq[static_cast<size_t>(4095 - k % 64)] = next();
            found += c.find(seq, 31, &out) > 0;
        }
        const double find_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10000;
        // a real match: the newest piece's text
        const V hit(piece.begin() + 1000, piece.begin() + 1064);
        const auto t1 = std::chrono::steady_clock::now();
        int len = 0;
        for (int k = 0; k < 10000; ++k) len = c.find(hit, 31, &out);
        const double hit_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / 10000;
        std::printf("  host time, 64 MiB corpus (%lld tokens): add 65,536 tokens %.2f ms; find without a match %.3f us (%d of "
                    "10,000 found one), with a 64-token match %.3f us (length %d)\n",
                    static_cast<long long>(c.capacity()), add_ms, find_us, found, hit_us, len);
        expect(len == 64 && out.size() == 31, std::format("a 64-token match in a full ring: length {}, {} drafts", len, out.size()));
    }
}

void test_unnumbered() {
    std::printf("unnumbered: the copies in the lookup\n");
    constexpr int32_t E = PromptLookup::kPieceEnd;
    {   // a tie: the copies beat the prompt, the prediction beats the copies; Match::copy tells them apart
        PromptLookup l;
        l.push(V{5, 1, 2, 7});
        l.set_side(V{}, V{1, 2, 8});
        l.push(V{1, 2});
        const PromptLookup::Match m = l.find();
        expect(m.side && m.copy && m.length == 2 && l.proposal(m)[0] == 8,
               std::format("a tie goes to the copies over the prompt: side {} copy {} proposes {}", m.side, m.copy, show(l.proposal(m))));
        PromptLookup l2;
        l2.push(V{5});
        l2.set_side(V{1, 2, 9}, V{1, 2, 8});
        l2.push(V{1, 2});
        const PromptLookup::Match m2 = l2.find();
        expect(m2.side && !m2.copy && l2.proposal(m2)[0] == 9,
               std::format("a tie goes to the prediction over the copies: copy {} proposes {}", m2.copy, show(l2.proposal(m2))));
        expect(l2.tokens().size() == 3, std::format("tokens() is prompt + written ({} tokens)", l2.tokens().size()));
    }
    {   // pieces: a match never runs across a piece's end, a proposal stops at it, a piece's last token proposes nothing
        PromptLookup l;
        l.push(V{0});
        l.set_side(V{}, V{3, 4, E, 5, 6, 7, E, 8, 9});
        l.push(V{4, 5});   // 4 5 only across the end: the match is "5" (length 1) in the second piece
        const PromptLookup::Match m = l.find();
        const auto p = l.proposal(m);
        expect(m.copy && m.length == 1 && p.size() == 2 && p[0] == 6 && p[1] == 7,
               std::format("no match across a piece's end, proposal to its end: length {} proposes {}", m.length, show(p)));
        PromptLookup l2;
        l2.push(V{0});
        l2.set_side(V{}, V{3, 4, E, 5});
        l2.push(V{3, 4});   // 3 4 ends at the first piece's last token: nothing to propose there
        const PromptLookup::Match m2 = l2.find();
        expect(!m2.side, std::format("a piece's last token proposes nothing: side {} length {}", m2.side, m2.length));
        PromptLookup l3;
        l3.push(V{0});
        l3.set_side(V{6, 7}, V{3, 4, E, 5, 6});
        l3.push(V{4});   // the copies' last piece ends where the prediction begins: still separate
        const PromptLookup::Match m3 = l3.find();
        expect(!m3.side, std::format("the copies end before the prediction: side {} length {}", m3.side, m3.length));
        l3.push(V{6});
        const PromptLookup::Match m4 = l3.find();
        expect(m4.side && !m4.copy && l3.proposal(m4).size() == 1 && l3.proposal(m4)[0] == 7,
               std::format("a prediction match proposes the prediction: copy {} proposes {}", m4.copy, show(l3.proposal(m4))));
    }
    {   // a large side text never uses up the prompt's tries: 5,000 side places of the last token, then the prompt's
        PromptLookup l;
        l.push(V{7, 8, 9, 100});
        l.set_side(V{}, V(5000, 9));
        l.push(V{7, 8, 9});
        const PromptLookup::Match m = l.find();
        expect(!m.side && m.length == 3 && l.proposal(m)[0] == 100,
               std::format("the prompt's match behind {} side places of the token: side {} length {}", 5000, m.side, m.length));
    }
    {   // the copies' longer match wins over the prompt's numbered view (prompt: "12 \t a \n 13 \t b", copies: "a \n b")
        PromptLookup l;
        l.push(V{12, 30, 1, 2, 13, 31, 3});
        l.set_side(V{}, V{1, 2, 3, 4});
        l.push(V{1, 2, 3});
        const PromptLookup::Match m = l.find();
        expect(m.copy && m.length == 3 && l.proposal(m)[0] == 4, std::format("the copies go on across the line: length {} copy {}", m.length, m.copy));
    }

    std::printf("unnumbered: strip_line_numbers\n");
    using fp4::text::strip_line_numbers;
    auto one = [](std::string_view in, std::string_view want, const char* what) {
        const std::vector<std::string> r = strip_line_numbers(in);
        expect(r.size() == 1 && r[0] == want, std::format("{}: {} run(s){}", what, r.size(), r.size() == 1 && r[0] != want ? ", wrong text" : ""));
    };
    auto none = [](std::string_view in, const char* what) {
        const std::vector<std::string> r = strip_line_numbers(in);
        expect(r.empty(), std::format("{}: {} run(s), none wanted", what, r.size()));
    };
    one("     1\tint a;\n     2\t    b();\n     3\t\n     4\t}\n", "int a;\n    b();\n\n}\n", "cat -n (tab), indent and an empty line");
    one("     1\xE2\x86\x92" "a\n     2\xE2\x86\x92  b\n     3\xE2\x86\x92\n", "a\n  b\n\n", "arrow");
    one("1: a\n2:     b\n3:\n4: \n", "a\n    b\n\n\n", "colon: one space belongs to the prefix, empty lines with and without it");
    one("   9 | a\n  10 |  b\n  11 |\n", "a\n b\n\n", "bar, the number grows a digit");
    one("12|x\n13|y\n", "x\ny\n", "bar without spaces");
    one("  998\tp\n  999\tq\n 1000\tr\n 1001\ts\n", "p\nq\nr\ns\n", "four-digit numbers");
    one("     1\t42 is the answer\n     2\t7\tseven\n     3\t3: x\n", "42 is the answer\n7\tseven\n3: x\n", "text that starts with digits");
    one("     1\ta\r\n     2\tb\r\n", "a\r\nb\r\n", "CRLF kept");
    one("<tool_response>\n     1\tx\n     2\ty\n\n</tool_response>", "x\ny\n", "inside a tool response");
    one("     1\ta\n     2\tb", "a\nb", "the last line without a line end");
    {
        const std::vector<std::string> r = strip_line_numbers("10\ta\n11\tb\n20\tc\n21\td\n22\te\n");
        expect(r.size() == 2 && r[0] == "a\nb\n" && r[1] == "c\nd\ne\n", std::format("a gap in the numbers: {} runs", r.size()));
        const std::vector<std::string> r2 = strip_line_numbers("1\ta\n2\tb\n2\tc\n9\td\n");
        expect(r2.size() == 1 && r2[0] == "a\nb\n", std::format("a repeated number and a lone line after a gap: {} run(s)", r2.size()));
        const std::vector<std::string> r3 = strip_line_numbers("1\ta\n2: b\n3: c\n");
        expect(r3.size() == 1 && r3[0] == "b\nc\n", std::format("another separator starts a new run: {} run(s)", r3.size()));
    }
    none("Steps:\n1. open\n2. close\n", "a numbered list (\"1.\") is not a view");
    none("1: only one line\nthen prose\n", "one numbered line is not a run");
    none("1234567890\ta\n1234567891\tb\n", "ten digits are not a line number");
    none("x 1\ta\nx 2\tb\n", "text before the number");
    // the read tools' formats of a whole file come back as the file itself
    const std::string file = source_file(false);
    const char* fmts[] = {"{:6}\t{}\n", "{:6}\xE2\x86\x92{}\n", "{}: {}\n", "{:4} | {}\n"};
    const char* names[] = {"cat -n", "arrow", "colon", "bar"};
    for (int f = 0; f < 4; ++f) {
        std::string view = "This is include/geometry.h:\n";
        int line = 1;
        for (size_t at = 0; at < file.size();) {
            const size_t nl = file.find('\n', at);
            const std::string_view text = std::string_view(file).substr(at, nl - at);
            view += std::vformat(fmts[f], std::make_format_args(line, text));
            ++line;
            at = nl + 1;
        }
        view += "\nRename it.";
        const std::vector<std::string> r = strip_line_numbers(view);
        expect(r.size() == 1 && r[0] == file, std::format("{} view of a {}-line file: the file itself", names[f], line - 1));
    }
}

class Wait final : public fp4::Sink {
public:
    void tokens(std::span<const int32_t> ids, std::span<const fp4::TokenInfo>) override {
        std::lock_guard l(mu_);
        out_.insert(out_.end(), ids.begin(), ids.end());
    }
    void done(fp4::Finish f) override {
        std::lock_guard l(mu_);
        fin_ = f;
        over_ = true;
        cv_.notify_all();
    }
    fp4::Finish wait() {
        std::unique_lock l(mu_);
        cv_.wait(l, [&] { return over_; });
        return fin_;
    }
    V out() {
        std::lock_guard l(mu_);
        return out_;
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    V out_;
    fp4::Finish fin_;
    bool over_ = false;
};

struct Got {
    bool ok = false;
    fp4::Finish fin;
    V ids;
    double tok_s() const { return fin.predicted_ms > 0 ? fin.decoded_n * 1000.0 / fin.predicted_ms : 0.0; }
};

Got run(fp4::Engine& e, const V& prompt, const V& prediction, float temperature, std::string_view salt, int max_tokens,
        const V& unnumbered = {}) {
    fp4::RequestSpec spec;
    spec.ids = prompt;
    spec.prediction = prediction;
    spec.unnumbered = unnumbered;
    spec.sampling.temperature = temperature;
    spec.sampling.top_p = 0.95f;
    spec.sampling.top_k = 20;
    spec.sampling.seed = 42;
    spec.max_tokens = max_tokens;
    spec.cache_salt = salt;
    Wait w;
    Got g;
    if (!e.submit(spec, &w)) return g;
    g.fin = w.wait();
    g.ok = g.fin.reason == fp4::FinishReason::stop || g.fin.reason == fp4::FinishReason::length;
    g.ids = w.out();
    return g;
}

// A small C++ file: the edit renames `scale` to `scale_by`.
std::string source_file(bool renamed) {
    const char* name = renamed ? "scale_by" : "scale";
    std::string s = "// geometry.h - small vector helpers\n#pragma once\n\n#include <cmath>\n\nstruct Vec3 {\n    float x = 0, y = 0, z = 0;\n};\n\n";
    s += std::format("inline Vec3 {}(Vec3 v, float k) {{ return {{v.x * k, v.y * k, v.z * k}}; }}\n\n", name);
    const char* ops[] = {"add", "sub", "mul", "min", "max"};
    const char* exprs[] = {"a.x + b.x, a.y + b.y, a.z + b.z", "a.x - b.x, a.y - b.y, a.z - b.z", "a.x * b.x, a.y * b.y, a.z * b.z",
                           "std::fmin(a.x, b.x), std::fmin(a.y, b.y), std::fmin(a.z, b.z)",
                           "std::fmax(a.x, b.x), std::fmax(a.y, b.y), std::fmax(a.z, b.z)"};
    for (int i = 0; i < 5; ++i) s += std::format("inline Vec3 {}(Vec3 a, Vec3 b) {{\n    return {{{}}};\n}}\n\n", ops[i], exprs[i]);
    s += "inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }\n\n";
    s += "inline float length(Vec3 v) { return std::sqrt(dot(v, v)); }\n\n";
    s += std::format("inline Vec3 normalize(Vec3 v) {{\n    const float n = length(v);\n    return n > 0 ? {}(v, 1.0f / n) : v;\n}}\n\n", name);
    s += std::format("inline Vec3 lerp(Vec3 a, Vec3 b, float t) {{ return add({}(a, 1.0f - t), {}(b, t)); }}\n\n", name, name);
    s += "inline Vec3 cross(Vec3 a, Vec3 b) {\n    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};\n}\n\n";
    s += std::format("inline Vec3 reflect(Vec3 v, Vec3 n) {{ return sub(v, {}(n, 2.0f * dot(v, n))); }}\n", name);
    return s;
}

std::string numbered(const std::string& s) {   // as agents' read tools show a file (cat -n)
    std::string out;
    int line = 1;
    size_t at = 0;
    while (at < s.size()) {
        size_t nl = s.find('\n', at);
        if (nl == std::string::npos) nl = s.size();
        out += std::format("{:6}\t{}\n", line++, s.substr(at, nl - at));
        at = nl + 1;
    }
    return out;
}

void set_env(const char* name, const char* v) {
#ifdef _WIN32
    _putenv_s(name, v ? v : "");
#else
    if (v) setenv(name, v, 1);
    else unsetenv(name);
#endif
}
void set_spec(const char* v) { set_env("NIBBLER_SPEC", v); }

int test_engine(int wide) {
    fp4::text::Tokenizer tok;
    std::string err;
    const std::string model = fp4::model::dev_model_dir();
    if (!tok.load(model, &err)) {
        std::printf("tokenizer: %s\n", err.c_str());
        return 1;
    }
    fp4::Settings s;
    s.model_dir = model;
    s.drafter_dir = fp4::model::dev_drafter_dir();
    s.w4_file = fp4::model::dev_w4_file();
    s.max_context = 16384;
    s.slots = 2;
    s.kv_gib = 1;
    s.copy_wide = wide;
    s.copy_corpus_mib = 16;   // lever 12: only the unsalted requests below use it
    auto e = fp4::Engine::open(s);
    if (!e) {
        std::printf("engine: %s\n", e.error().message.c_str());
        return 1;
    }
    fp4::Engine& en = **e;
    const std::string file = source_file(false), want = source_file(true);
    V prompt, prediction;
    tok.encode_with_special("<|im_start|>user\nThis is include/geometry.h as the read tool shows it:\n" + numbered(file) +
                                "\nRename the function `scale` to `scale_by` everywhere. Reply with the whole new file in "
                                "one ```cpp block, without line numbers, and nothing else.<|im_end|>\n<|im_start|>assistant\n"
                                "<think>\n\n</think>\n\n",
                            prompt);
    tok.encode("```cpp\n" + want + "```", prediction);
    std::printf("engine (copy_wide %d): prompt %zu tokens, prediction %zu tokens\n", wide, prompt.size(), prediction.size());
    const int max_tokens = static_cast<int>(prediction.size()) + 64;
    // greedy: the same tokens with and without; drafts from the prediction counted only with it
    set_spec(nullptr);
    const Got g0 = run(en, prompt, {}, 0.0f, "g0", max_tokens);
    const Got g1 = run(en, prompt, prediction, 0.0f, "g1", max_tokens);
    expect(g0.ok && g1.ok && g0.ids == g1.ids && !g0.ids.empty(),
           std::format("greedy: the same {} tokens with and without the prediction ({} with it)", g0.ids.size(), g1.ids.size()));
    expect(g0.fin.prediction_accepted == 0 && g1.fin.prediction_accepted > 0 && g1.fin.prediction_accepted <= g1.fin.draft_accepted,
           std::format("greedy: drafts from the prediction kept: {} without, {} with (of {} kept drafts)", g0.fin.prediction_accepted,
                       g1.fin.prediction_accepted, g1.fin.draft_accepted));
    std::printf("  greedy: %.1f tok/s without, %.1f with; kept drafts %d of %d / %d of %d\n", g0.tok_s(), g1.tok_s(),
                g0.fin.draft_accepted, g0.fin.draft_n, g1.fin.draft_accepted, g1.fin.draft_n);
    // lever 10: the view without its numbers as the copies (as the server sends them): the same tokens; its kept drafts
    // are not the prediction's
    V unnumbered;
    for (const std::string& r : fp4::text::strip_line_numbers(numbered(file))) {
        if (!unnumbered.empty()) unnumbered.push_back(PromptLookup::kPieceEnd);
        tok.encode(r, unnumbered);
    }
    const Got g2 = run(en, prompt, {}, 0.0f, "g2", max_tokens, unnumbered);
    expect(g2.ok && g2.ids == g0.ids && g2.fin.prediction_accepted == 0,
           std::format("greedy: the same {} tokens with the unnumbered view ({} with it), prediction_accepted {}", g0.ids.size(),
                       g2.ids.size(), g2.fin.prediction_accepted));
    std::printf("  greedy with the unnumbered view: %.1f tok/s, kept drafts %d of %d (without %d of %d)\n", g2.tok_s(),
                g2.fin.draft_accepted, g2.fin.draft_n, g0.fin.draft_accepted, g0.fin.draft_n);
    // lever 44: edit copy off (NIBBLER_EDIT_COPY=0) gives the same tokens; on, the rename's later places come from its
    // proposals (the copies as the source, as the server sends them)
    set_env("NIBBLER_EDIT_COPY", "0");
    const Got e0 = run(en, prompt, {}, 0.0f, "e0", max_tokens, unnumbered);
    set_env("NIBBLER_EDIT_COPY", nullptr);
    expect(e0.ok && e0.ids == g0.ids && e0.fin.edit_accepted == 0 && g2.fin.edit_accepted > 0,
           std::format("greedy, edit copy off: the same {} tokens ({} off); drafts kept from its proposals {} on, {} off",
                       g0.ids.size(), e0.ids.size(), g2.fin.edit_accepted, e0.fin.edit_accepted));
    std::printf("  edit copy (unnumbered view): kept drafts %d of %d on, %d of %d off; %.1f / %.1f tok/s\n", g2.fin.draft_accepted,
                g2.fin.draft_n, e0.fin.draft_accepted, e0.fin.draft_n, g2.tok_s(), e0.tok_s());
    // sampled with a fixed seed, sample-and-match acceptance (seed-exact): the same tokens
    set_spec("match");
    const Got s0 = run(en, prompt, {}, 0.7f, "s0", max_tokens);
    const Got s1 = run(en, prompt, prediction, 0.7f, "s1", max_tokens);
    const Got s2 = run(en, prompt, {}, 0.7f, "s2", max_tokens, unnumbered);
    set_env("NIBBLER_EDIT_COPY", "0");
    const Got s3 = run(en, prompt, {}, 0.7f, "s3", max_tokens, unnumbered);
    set_env("NIBBLER_EDIT_COPY", nullptr);
    set_spec(nullptr);
    expect(s3.ok && s3.ids == s2.ids, std::format("sampled (T 0.7, seed 42, NIBBLER_SPEC=match): the same {} tokens with edit "
                                                  "copy off ({} off)", s2.ids.size(), s3.ids.size()));
    expect(s2.ok && s2.ids == s0.ids, std::format("sampled (T 0.7, seed 42, NIBBLER_SPEC=match): the same {} tokens with the "
                                                  "unnumbered view ({} with it)", s0.ids.size(), s2.ids.size()));
    expect(s0.ok && s1.ok && s0.ids == s1.ids && !s0.ids.empty(),
           std::format("sampled (T 0.7, seed 42, NIBBLER_SPEC=match): the same {} tokens with and without ({} with it)",
                       s0.ids.size(), s1.ids.size()));
    std::printf("  sampled: %.1f tok/s without, %.1f with; drafts from the prediction kept %d\n", s0.tok_s(), s1.tok_s(),
                s1.fin.prediction_accepted);
    // the conversation cache keeps prompt + written, not the prediction: a follow-up resumes as far either way
    auto follow = [&](const Got& g) {
        V next = prompt;
        next.insert(next.end(), g.ids.begin(), g.ids.end());
        if (!next.empty() && next.back() != 248046) next.push_back(248046);   // <|im_end|> if the reply was cut
        V tail;
        tok.encode_with_special("\n<|im_start|>user\nThanks. Now say OK.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", tail);
        next.insert(next.end(), tail.begin(), tail.end());
        return next;
    };
    const Got f0 = run(en, follow(g0), {}, 0.0f, "g0", 8);
    const Got f1 = run(en, follow(g1), {}, 0.0f, "g1", 8);
    expect(f0.ok && f1.ok && f0.fin.cached_tokens == f1.fin.cached_tokens && f1.fin.cached_tokens > static_cast<int>(prompt.size()),
           std::format("a follow-up resumes at {} tokens after the prediction request, {} after the one without (prompt {})",
                       f1.fin.cached_tokens, f0.fin.cached_tokens, prompt.size()));
    // lever 12: the copy corpus. Every request above had a salt (they stay out of it); an unsalted request and its retry:
    // the same tokens, the retry copies the first one's reply from the corpus
    const Got c1 = run(en, prompt, {}, 0.0f, "", max_tokens);
    const Got c2 = run(en, prompt, {}, 0.0f, "", max_tokens);
    expect(c1.ok && c2.ok && c1.ids == g0.ids && c2.ids == g0.ids,
           std::format("corpus: the same {} tokens in a request and its retry ({} / {})", g0.ids.size(), c1.ids.size(), c2.ids.size()));
    expect(c1.fin.corpus_accepted == 0 && c2.fin.corpus_accepted > static_cast<int>(g0.ids.size()) / 2 && g0.fin.corpus_accepted == 0,
           std::format("corpus: drafts kept from it: {} in the retry, {} in the first, {} with a salt", c2.fin.corpus_accepted,
                       c1.fin.corpus_accepted, g0.fin.corpus_accepted));
    std::printf("  corpus: retry %.1f tok/s (first %.1f), kept drafts %d of %d (first %d of %d)\n", c2.tok_s(), c1.tok_s(),
                c2.fin.draft_accepted, c2.fin.draft_n, c1.fin.draft_accepted, c1.fin.draft_n);
    // sampled retry (seed-exact acceptance): the same tokens as the salted sampled run
    set_spec("match");
    const Got c3 = run(en, prompt, {}, 0.7f, "", max_tokens);
    set_spec(nullptr);
    expect(c3.ok && c3.ids == s0.ids, std::format("corpus: a sampled retry (T 0.7, seed 42, match) writes the same {} tokens ({})",
                                                  s0.ids.size(), c3.ids.size()));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool lookup = false, engine = false, unnumbered = false, editcopy = false, corpus = false;
    int wide = -1;
    for (int a = 1; a < argc; ++a) {
        if (std::strcmp(argv[a], "lookup") == 0) lookup = true;
        else if (std::strcmp(argv[a], "unnumbered") == 0) unnumbered = true;
        else if (std::strcmp(argv[a], "editcopy") == 0) editcopy = true;
        else if (std::strcmp(argv[a], "corpus") == 0) corpus = true;
        else if (std::strcmp(argv[a], "engine") == 0) engine = true;
        else if (std::strcmp(argv[a], "wide") == 0) engine = true, wide = 128;
        else {
            std::printf("usage: engine_predict_tests [lookup] [unnumbered] [editcopy] [corpus] [engine] [wide]\n");
            return 1;
        }
    }
    if (!lookup && !engine && !unnumbered && !editcopy && !corpus) lookup = engine = unnumbered = editcopy = corpus = true;
    if (lookup) test_lookup();
    if (unnumbered) test_unnumbered();
    if (editcopy) test_editcopy();
    if (corpus) test_corpus();
    if (engine && test_engine(wide) != 0) return 1;
    std::printf("engine_predict_tests: %lld checks, %lld failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
