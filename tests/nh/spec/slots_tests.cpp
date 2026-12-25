// slots_tests.cpp - requests written together must not change each other: sequences in slots of their own, stepped by
// Model::batch, against the same sequences written alone by step() (greedy and sampled with a seed, of different
// lengths, one joining late, one ending early, one dropped, one whose tokens a rule replaces), without drafts, with
// drafts up to 8 rows (bit for bit: the logits too) and with up to 64 rows (tensor cores: the same greedy tokens, the
// logits as close as a wide verify step's), and in steps of both kinds in turns. With the draft model's folder (src/model/devdirs.h) also that it drafts for
// a slot what it drafts for the same sequence written alone. Needs the checkpoint; about 30 s. The 4070 laptop's build
// has one slot and nothing to test.
// --bench [context] [most rows] [ids file ...]: what steps cost by rows and slots, and what moving between the two paths
// costs. The slots read rewrite.ids from places near each other, or the files in turn from places far apart, which is
// closer to requests that have nothing to do with each other. NO_DRAFTER=1: without the draft model.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include "src/model/devdirs.h"
#include "src/nh/model.h"
#include "src/nh/nh.h"

using namespace fp4;

namespace {

int failed = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    std::fflush(stdout);
    failed += ok ? 0 : 1;
}
template <class T>
T must(Result<T> r, const char* what) {
    if (!r) {
        std::printf("FAIL  %s: %s\n", what, r.error().message.c_str());
        std::exit(1);
    }
    if constexpr (!std::is_void_v<T>) return std::move(*r);
}
double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::vector<int32_t> read_ids(const char* path) {
    std::vector<int32_t> v;
    std::ifstream f(path);
    long x;
    while (f >> x) v.push_back(static_cast<int32_t>(x));
    return v;
}

// One sequence of the test: what it reads, how its tokens are chosen, what it wrote alone.
struct Seq {
    const char* name = "";
    std::vector<int32_t> prompt;
    int tokens = 0;              // how many to write
    nh::SampleParams sample{};
    bool rule = false;           // tokens divisible by 5 are not allowed: the most likely other one, from the logits
    int join = 0;                // rounds of the others before it starts
    std::vector<int32_t> alone;
    std::vector<float> logits;   // alone: those its last token was chosen from
    std::vector<int32_t> out;    // together
};

nh::SampleParams params(float temperature, uint64_t seed, float repetition = 1.0f, int last_n = 0) {
    nh::SampleParams p{};
    p.temperature = temperature;
    p.top_p = temperature > 0 ? 0.95f : 1.0f;
    p.seed = seed;
    p.repetition = repetition;
    p.last_n = last_n;
    return p;
}
int by_rule(const std::vector<float>& l) {
    int best = -1;
    for (int i = 0; i < static_cast<int>(l.size()); ++i)
        if (i % 5 != 0 && (best < 0 || l[i] > l[best])) best = i;
    return best;
}
// The token of the last single step, or what the rule puts in its place.
int ruled(nh::Model& m, const Seq& q, int t) {
    if (!q.rule || t % 5 != 0) return t;
    std::vector<float> l;
    must(m.logits(l), "logits");
    t = by_rule(l);
    must(m.set_next(t), "set_next");
    return t;
}

// The prompt into the slot in use; the first token.
int start(nh::Model& m, const Seq& q) {
    must(m.reset(), "reset");
    must(m.set_sampling(q.sample), "set_sampling");
    return ruled(m, q, must(m.prefill(q.prompt), "prefill"));
}

int first_difference(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        if (a[i] != b[i]) return static_cast<int>(i);
    return -1;
}

// All sequences together, sequence i in slot (3 i + 1) % slots, at most max_rows rows a step and `most` drafts for one.
// Drafts are what the sequence wrote alone, one of them wrong now and then.
void together(nh::Model& m, std::vector<Seq>& seqs, int max_rows, int most, int drop, const std::string& what, bool exact) {
    const int n = static_cast<int>(seqs.size()), slots = m.slots();
    std::vector<int> slot(n), state(n, 0);   // 0 waiting, 1 writing, 2 done
    for (int i = 0; i < n; ++i) slot[i] = (i * 3 + 1) % slots, seqs[i].out.clear();
    std::vector<std::vector<int32_t>> drafts(n);
    int rounds = 0, wide = 0, kept = 0, single = 0, same_logits = 0, compared = 0;
    for (;; ++rounds) {
        for (int i = 0; i < n; ++i)
            if (state[i] == 0 && rounds >= seqs[i].join) {
                must(m.use(slot[i]), "use");
                seqs[i].out.push_back(start(m, seqs[i]));
                state[i] = 1;
            }
        if (rounds == 25 && drop >= 0) state[drop] = 2;   // cancelled: its slot is simply not stepped any more
        std::vector<int> live;
        for (int i = 0; i < n; ++i)
            if (state[i] == 1) live.push_back(i);
        if (live.empty()) break;
        if (live.size() == 1) {   // the path for one request
            Seq& q = seqs[live[0]];
            must(m.use(slot[live[0]]), "use");
            q.out.push_back(ruled(m, q, must(m.step(), "step")));
            ++single;
            if (static_cast<int>(q.out.size()) >= q.tokens) state[live[0]] = 2;
            continue;
        }
        // drafts in turn, as many as make a step there is a graph for
        std::vector<int> want(live.size(), 0);
        int rows = static_cast<int>(live.size());
        for (int j = 0; most > 0 && j < 256 && rows < max_rows; ++j) {
            const size_t a = static_cast<size_t>(j + rounds) % live.size();
            const Seq& q = seqs[live[a]];
            if (q.rule || want[a] >= most || static_cast<int>(q.out.size()) + want[a] + 1 >= q.tokens) continue;
            ++want[a], ++rows;
        }
        while (!nh::batch_graph(rows))
            for (int& w : want)
                if (w > 0 && !nh::batch_graph(rows)) --w, --rows;
        std::vector<nh::BatchPart> parts(live.size());
        for (size_t a = 0; a < live.size(); ++a) {
            const Seq& q = seqs[live[a]];
            auto& d = drafts[live[a]];
            d.assign(q.alone.begin() + static_cast<ptrdiff_t>(q.out.size()), q.alone.begin() + static_cast<ptrdiff_t>(q.out.size()) + want[a]);
            if (want[a] > 0 && (rounds + a) % 3 == 0) d[static_cast<size_t>(rounds / 3 % want[a])] ^= 1;   // a wrong one
            parts[a].slot = slot[live[a]];
            parts[a].drafts = d;
        }
        must(m.batch(parts), "batch");
        wide += rows > nh::kMaxRows;
        for (size_t a = 0; a < live.size(); ++a) {
            Seq& q = seqs[live[a]];
            const nh::BatchPart& p = parts[a];
            for (int j = 0; j <= p.kept; ++j) q.out.push_back(m.batch_sample(p.row0 + j).token);
            kept += p.kept;
            std::vector<float> l;
            if (q.rule && q.out.back() % 5 == 0) {
                must(m.batch_logits(p.row0 + p.kept, l), "batch_logits");
                q.out.back() = by_rule(l);
                must(m.set_next(p.slot, q.out.back()), "set_next");
            }
            if (static_cast<int>(q.out.size()) < q.tokens) continue;
            state[live[a]] = 2;
            must(m.batch_logits(p.row0 + p.kept, l), "batch_logits");
            ++compared, same_logits += l == q.logits;
        }
    }
    int equal = 0;
    std::string where;
    for (const Seq& q : seqs) {
        const int fd = first_difference(q.alone, q.out);
        // Tensor-core products move the logits by about 1e-3: enough to move a draw now and then. A verify step of 16
        // rows of one sequence alone does the same to these three, at the same tokens (2026-12-25).
        if (fd < 0 || (!exact && q.sample.temperature > 0)) ++equal;
        if (fd >= 0) where += std::format("; '{}' differs from token {} of {}", q.name, fd, q.out.size());
    }
    check(equal == n, std::format("{}: {} of {} sequences as written alone{} ({} rounds, {} of more than 8 rows, {} with one "
                                  "left, {} drafts kept){}", what, equal, n, exact ? "" : " or sampled", rounds, wide, single, kept, where));
    if (exact) check(compared > 0 && same_logits == compared, std::format("{}: the last logits bit for bit, {} of {}", what, same_logits, compared));
}

// Steps of 2 to 32 rows for changing slots, once one after another and once with every slot's states brought up to date
// before each (Model::use): wherever a slot's waiting rows lie, in its log or a wide step's buffers, and whatever kind of
// step takes them in, the numbers must be the same bit for bit.
void switching(nh::Model& m, const std::vector<Seq>& seqs) {
    const int n = static_cast<int>(seqs.size());
    std::vector<uint64_t> seen[2];   // of every kept row the slot and its logits
    int steps[2] = {}, most = 0;     // up to 8 rows, more; the most rows one slot kept in a step
    for (int pass = 0; pass < 2; ++pass) {
        uint32_t rnd = 12345;
        auto random = [&](int below) { return static_cast<int>((rnd = rnd * 1664525u + 1013904223u) >> 8) % below; };
        std::vector<std::vector<int32_t>> out(static_cast<size_t>(n)), drafts(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) must(m.use(i), "use"), out[i].push_back(start(m, seqs[i]));
        for (int step = 0; step < 90; ++step) {
            constexpr int kRows[] = {0, 0, 5, 8, 8, 12, 16, 32};   // 0: no drafts
            const int first = random(n), live = 2 + random(n - 1), target = std::max(live, kRows[random(8)]);
            const bool one = random(3) == 0;   // all drafts for one slot
            std::vector<int> want(static_cast<size_t>(live), 0);
            int rows = live;
            for (int j = 0; j < 200 && rows < target; ++j) {
                const int a = one ? 0 : j % live, i = (first + a) % n;
                if (out[i].size() + static_cast<size_t>(want[a]) + 1 < seqs[i].alone.size()) ++want[a], ++rows;
            }
            while (!nh::batch_graph(rows))
                for (int& w : want)
                    if (w > 0 && !nh::batch_graph(rows)) --w, --rows;
            std::vector<nh::BatchPart> parts(static_cast<size_t>(live));
            for (int a = 0; a < live; ++a) {
                const int i = (first + a) % n;
                const auto from = seqs[i].alone.begin() + static_cast<ptrdiff_t>(std::min(out[i].size(), seqs[i].alone.size()));
                drafts[i].assign(from, from + want[a]);
                if (want[a] > 0 && random(3) == 0) drafts[i][static_cast<size_t>(random(want[a]))] ^= 1;
                parts[a].slot = i, parts[a].drafts = drafts[i];
            }
            if (pass == 1) must(m.use((first + 1) % n), "use");
            must(m.batch(parts), "batch");
            if (pass == 0) ++steps[rows > nh::kMaxRows];
            for (const nh::BatchPart& p : parts) {
                most = std::max(most, p.kept + 1);
                for (int j = 0; j <= p.kept; ++j) {
                    std::vector<float> l;
                    must(m.batch_logits(p.row0 + j, l), "batch_logits");
                    uint64_t h = 1469598103934665603ull + static_cast<uint64_t>(p.slot);
                    for (const float v : l) {
                        uint32_t bits;
                        std::memcpy(&bits, &v, 4);
                        h = (h ^ bits) * 1099511628211ull;
                    }
                    seen[pass].push_back(h);
                    out[p.slot].push_back(m.batch_sample(p.row0 + j).token);
                }
            }
        }
    }
    size_t differ = 0;
    for (size_t i = 0; i < std::max(seen[0].size(), seen[1].size()); ++i)
        differ += i >= seen[0].size() || i >= seen[1].size() || seen[0][i] != seen[1][i];
    check(differ == 0 && most > 8, std::format("{} steps of up to 8 rows and {} of more, changing slots: with the states brought up to date before each "
                                               "or not, {} of {} kept rows differ (up to {} of a slot in a step)", steps[0], steps[1], differ, seen[0].size(), most));
}

// What the draft model says next in the slot in use.
nh::df::Out drafts_of(nh::Model& m) { return *must(m.draft(), "draft"); }
bool same_drafts(const nh::df::Out& a, const nh::df::Out& b) { return std::memcmp(&a, &b, sizeof a) == 0; }

// The draft model over several slots: it must know of a sequence what it knows when that one is written alone, whatever
// path its steps took, for the drafts to be the same to the bit.
void drafter(nh::Model& m, const std::vector<int32_t>& text) {
    constexpr int kSeqs = 4, kTokens = 150;   // more than the cells hold
    std::vector<Seq> q(kSeqs);
    std::vector<nh::df::Out> alone(kSeqs), at_start(kSeqs);
    for (int i = 0; i < kSeqs; ++i) {
        q[i].prompt.assign(text.begin() + 37 * i, text.end() - 101 * i);
        q[i].sample = params(i == 1 ? 0.8f : 0.0f, 5);
        must(m.use(7), "use");
        q[i].alone.push_back(start(m, q[i]));
        at_start[i] = drafts_of(m);
        while (static_cast<int>(q[i].alone.size()) <= kTokens) q[i].alone.push_back(must(m.step(), "step"));
        alone[i] = drafts_of(m);
    }
    for (int i = 0; i < kSeqs; ++i) must(m.use(i), "use"), start(m, q[i]);
    int same = 0;
    for (int i = 0; i < kSeqs; ++i) must(m.use(i), "use"), same += same_drafts(drafts_of(m), at_start[i]);
    check(same == kSeqs, std::format("draft model: {} of {} slots draft after their prompts as alone", same, kSeqs));
    // in batched steps up to the same token, some with drafts, one slot for itself in between
    std::vector<int> have(kSeqs, 1);
    std::vector<nh::BatchPart> parts;
    int steps = 0, single = 0;
    for (;; ++steps) {
        parts.clear();
        for (int i = 0; i < kSeqs; ++i) {
            if (have[i] > kTokens) continue;
            const int k = std::min(kTokens - have[i], steps % 5 == i ? 3 : 0);
            parts.push_back({i, std::span(q[i].alone).subspan(static_cast<size_t>(have[i]), static_cast<size_t>(k))});
        }
        if (parts.empty()) break;
        if (parts.size() == 1 || steps % 40 == 39) {
            const int s = parts[0].slot;
            must(m.use(s), "use");
            must(m.step(), "step");
            ++have[s], ++single;
            continue;
        }
        must(m.batch(parts), "batch");
        for (const nh::BatchPart& p : parts) have[p.slot] += p.kept + 1;
    }
    same = 0;
    for (int i = 0; i < kSeqs; ++i) must(m.use(i), "use"), same += same_drafts(drafts_of(m), alone[i]);
    check(same == kSeqs, std::format("draft model: {} of {} slots draft after {} tokens as alone ({} steps, {} of them "
                                     "alone)", same, kSeqs, kTokens, steps, single));
    // one pass for all of them before every step, and what it drafts in the step, up to 8 rows
    for (int i = 0; i < kSeqs; ++i) must(m.use(i), "use"), start(m, q[i]), q[i].out.assign(1, q[i].alone[0]);
    int slots[kSeqs], passes = 0, kept = 0;
    nh::df::Out out[kSeqs];
    for (int i = 0; i < kSeqs; ++i) slots[i] = i;
    must(m.draft(slots, out), "draft");
    same = 0;
    for (int i = 0; i < kSeqs; ++i) same += same_drafts(out[i], at_start[i]);
    for (;; ++passes) {
        int live[kSeqs], n = 0;
        for (int i = 0; i < kSeqs; ++i)
            if (static_cast<int>(q[i].out.size()) <= kTokens) live[n++] = i;
        if (n < 2) break;
        must(m.draft(std::span<const int>(live, static_cast<size_t>(n)), out), "draft");
        parts.clear();
        for (int a = 0; a < n; ++a) {
            const int spare = nh::kMaxRows - n, left = kTokens - static_cast<int>(q[live[a]].out.size());
            const int k = std::min({spare / n + (a < spare % n), nh::df::kDDrafts, left});
            parts.push_back({live[a], std::span<const int32_t>(out[a].token, static_cast<size_t>(std::max(k, 0)))});
        }
        must(m.batch(parts), "batch");
        for (const nh::BatchPart& p : parts) {
            for (int j = 0; j <= p.kept; ++j) q[p.slot].out.push_back(m.batch_sample(p.row0 + j).token);
            kept += p.kept;
        }
    }
    int equal = 0;
    for (const Seq& s : q) equal += std::equal(s.out.begin(), s.out.end(), s.alone.begin());
    check(same == kSeqs, std::format("draft model: one pass for all slots drafts for {} of {} as alone", same, kSeqs));
    check(equal == kSeqs, std::format("draft model: {} of {} replies with its drafts as alone ({} passes, {} drafts kept)",
                                      equal, kSeqs, passes, kept));
    // another slot goes on from a sequence's beginning while that one is far ahead
    const int n = static_cast<int>(q[0].prompt.size());
    nh::StateSnapshot snap;
    must(m.use(6), "use");
    const int first = start(m, q[0]);
    must(m.save(snap), "save");
    must(m.use(5), "use");
    must(m.copy_from(0, n), "copy_from");
    must(m.restore(snap), "restore");
    must(m.set_next(first), "set_next");
    check(same_drafts(drafts_of(m), at_start[0]), "draft model: a slot that took over another one's beginning drafts as that one did");
}

int bench(nh::Model& m, const std::vector<std::vector<int32_t>>& texts, int context, int most) {
    // Every slot reads a text from another place, and its drafts are the text that follows: rows of different content,
    // which is what decides how many experts a step reads.
    Seq q;
    q.sample = params(0, 0);
    std::vector<std::vector<int32_t>> own(static_cast<size_t>(m.slots()));
    for (int s = 0; s < m.slots(); ++s) {
        const auto& t = texts[static_cast<size_t>(s) % texts.size()];
        const size_t from = static_cast<size_t>(s) * (texts.size() > 1 || t.size() > 8192 ? t.size() / own.size() : 173);
        for (size_t i = 0; i < static_cast<size_t>(context) + 1200; ++i) own[s].push_back(t[(from + i) % t.size()]);
        must(m.use(s), "use");
        q.prompt.assign(own[s].begin(), own[s].begin() + context);
        start(m, q);
    }
    auto plain = [&](int n) {
        const double t0 = now_ms();
        for (int i = 0; i < n; ++i) must(m.step(), "step");
        return (now_ms() - t0) / n;
    };
    must(m.use(0), "use");
    plain(16);
    const double one = plain(48);
    for (int k = 0; k < 2; ++k) {   // to a slot the graph was not made for
        const double t0 = now_ms();
        must(m.use(1 + k), "use");
        const double t1 = now_ms();
        must(m.step(), "step");
        const double t2 = now_ms();
        must(m.step(), "step");
        std::printf("use another slot %.2f ms, first step there %.2f ms, the next %.2f ms\n", t1 - t0, t2 - t1, now_ms() - t2);
    }
    std::printf("context %d, plain step %.2f ms\nslots rows    ms   plain steps\n", context, one);
    double sum = 0;
    int sums = 0;
    size_t at = 0;
    for (int slots : {2, 3, 4, 6, 8}) {
        if (slots > m.slots()) break;
        for (int rows = slots; rows <= most; ++rows) {
            if (!nh::batch_graph(rows) || (rows < 8 && rows != slots)) continue;
            std::vector<nh::BatchPart> parts(static_cast<size_t>(slots));
            std::vector<double> ms;
            for (int i = 0; i < (rows > 8 ? 17 : 33); ++i) {
                for (int s = 0; s < slots; ++s) {
                    parts[s].slot = s;
                    parts[s].drafts = std::span(own[s]).subspan(context + at, static_cast<size_t>((rows - slots) / slots + (s < (rows - slots) % slots)));
                    // the token before the drafts is the text's too, not the last sampled one
                    must(m.set_next(s, own[s][context + at - (at > 0)]), "set_next");
                }
                at = (at + 7) % 1000;
                const double t0 = now_ms();
                must(m.batch(parts), "batch");
                if (i > 0) ms.push_back(now_ms() - t0);
            }
            std::sort(ms.begin(), ms.end());
            std::printf("%5d %4d %6.2f   %.2f\n", slots, rows, ms[ms.size() / 2], ms[ms.size() / 2] / one);
            std::fflush(stdout);
        }
        must(m.use(0), "use");
        plain(8);
        sum += plain(16), ++sums;
    }
    std::printf("plain step in between %.2f ms\n", sum / sums);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (!nh::kRowSteps) {
        std::printf("one slot in this build: nothing to test\n");
        return 0;
    }
    std::string ids_path = __FILE__;
    ids_path = ids_path.substr(0, ids_path.find_last_of("/\\") + 1) + "rewrite.ids";
    const std::vector<int32_t> text = read_ids(ids_path.c_str());
    if (text.size() < 1000) { std::printf("FAIL  cannot read %s\n", ids_path.c_str()); return 1; }
    const bool benching = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const int context = argc > 2 ? std::atoi(argv[2]) : 1400;
    nh::ModelOptions opt;
    opt.dir = model::dev_model_dir();
    opt.max_ctx = benching ? std::max(8192, context + 2048) : 8192;
    opt.slots = 8;
    const std::string folder = model::dev_drafter_dir();
    if (!std::getenv("NO_DRAFTER") && std::filesystem::exists(std::filesystem::path(folder) / "config.json"))
        opt.draft_model = folder;
    auto loaded = nh::Model::load(opt);
    if (!loaded) { std::printf("FAIL  load: %s\n", loaded.error().message.c_str()); return 1; }
    nh::Model& m = **loaded;
    if (benching) {
        std::vector<std::vector<int32_t>> texts;
        for (int i = 4; i < argc; ++i) texts.push_back(read_ids(argv[i]));
        if (texts.empty()) texts.push_back(text);
        for (const auto& t : texts)
            if (t.empty()) { std::printf("FAIL  cannot read the ids\n"); return 1; }
        return bench(m, texts, context, argc > 3 ? std::atoi(argv[3]) : nh::kBatchRows);
    }

    auto cut = [&](int drop) { return std::vector<int32_t>(text.begin(), text.end() - drop); };
    std::vector<Seq> seqs(6);
    auto set = [&](int i, const char* name, std::vector<int32_t> prompt, int tokens, nh::SampleParams p) {
        seqs[i].name = name, seqs[i].prompt = std::move(prompt), seqs[i].tokens = tokens, seqs[i].sample = p;
    };
    set(0, "greedy", cut(0), 120, params(0, 0));
    set(1, "sampled", cut(100), 90, params(0.8f, 1234));
    set(2, "greedy, short prompt", {text.begin(), text.begin() + 30}, 40, params(0, 0));   // not on the prompt path
    set(3, "sampled, penalties", cut(333), 100, params(1.0f, 99, 1.1f, 4000));
    set(4, "by a rule", cut(50), 60, params(0, 0));
    seqs[4].rule = true;
    set(5, "joining late", cut(200), 80, params(0.6f, 7));
    seqs[5].join = 20;
    for (Seq& q : seqs) {
        must(m.use(0), "use");
        q.alone.push_back(start(m, q));
        while (static_cast<int>(q.alone.size()) < q.tokens + 40) {
            q.alone.push_back(ruled(m, q, must(m.step(), "step")));
            if (static_cast<int>(q.alone.size()) == q.tokens) must(m.logits(q.logits), "logits");
        }
    }
    together(m, seqs, 8, 0, -1, "no drafts", true);
    together(m, seqs, 8, 0, 1, "no drafts, one dropped", true);
    together(m, seqs, 8, 3, -1, "drafts, up to 8 rows", true);
    together(m, seqs, 32, 12, -1, "drafts, up to 32 rows", false);
    together(m, seqs, nh::kBatchRows, 20, -1, "drafts, up to 64 rows", false);
    switching(m, seqs);

    // More than 8 rows are close, not equal: how close, beside a wide verify step of one sequence.
    {
        constexpr int kRows = 16;
        auto rms = [](const std::vector<float>& a, const std::vector<float>& b) {
            double e = 0, n = 0;
            for (size_t i = 0; i < a.size(); ++i) e += (a[i] - b[i]) * static_cast<double>(a[i] - b[i]), n += a[i] * static_cast<double>(a[i]);
            return std::sqrt(e / n);
        };
        std::vector<float> plain[2][kRows], l;
        for (int i = 0; i < 2; ++i) {
            must(m.use(i), "use");
            start(m, seqs[i]);
            for (auto& r : plain[i]) must(m.step(), "step"), must(m.logits(r), "logits");
        }
        double one = 0, both = 0;
        for (int i = 0; i < 2; ++i) {
            must(m.use(i), "use");
            start(m, seqs[i]);
            std::vector<int32_t> got;
            must(m.verify(std::span(seqs[i].alone).subspan(1, kRows - 1), got), "verify");
            for (int r = 0; r < kRows; ++r) must(m.batch_logits(r, l), "batch_logits"), one = std::max(one, rms(plain[i][r], l));
        }
        for (int i = 0; i < 2; ++i) must(m.use(i), "use"), start(m, seqs[i]);
        nh::BatchPart parts[2];
        for (int i = 0; i < 2; ++i) parts[i].slot = i, parts[i].drafts = std::span(seqs[i].alone).subspan(1, kRows / 2 - 1);
        must(m.batch(parts), "batch");
        for (int i = 0; i < 2; ++i)
            for (int r = 0; r < kRows / 2; ++r) {
                must(m.batch_logits(parts[i].row0 + r, l), "batch_logits");
                both = std::max(both, rms(plain[i][r], l));
            }
        check(both < 2.0 * one + 1e-6, std::format("16 rows of two sequences: logits {:.1e} from the plain step's (RMS), a verify step of 16 {:.1e}", both, one));
    }

    // a slot goes on from another one's prefix, and two sequences in turns on the path for one
    {
        const Seq& q = seqs[0];
        constexpr int kHalf = 640;
        const std::span<const int32_t> rest = std::span(q.prompt).subspan(kHalf);
        nh::StateSnapshot snap;
        must(m.use(2), "use");
        must(m.reset(), "reset");
        must(m.set_sampling(q.sample), "set_sampling");
        must(m.prefill(std::span(q.prompt).first(kHalf)), "prefill");
        must(m.save(snap), "save");
        std::vector<int32_t> a = {must(m.prefill(rest), "prefill")};
        for (int i = 0; i < 20; ++i) a.push_back(must(m.step(), "step"));
        must(m.use(5), "use");
        must(m.copy_from(2, kHalf), "copy_from");
        must(m.restore(snap), "restore");
        must(m.set_sampling(q.sample), "set_sampling");
        std::vector<int32_t> b = {must(m.prefill(rest), "prefill")};
        for (int i = 0; i < 20; ++i) b.push_back(must(m.step(), "step"));
        for (int i = 0; i < 20; ++i) {
            must(m.use(i & 1 ? 2 : 5), "use");
            (i & 1 ? a : b).push_back(must(m.step(), "step"));
        }
        check(a == b, std::format("a prefix copied to another slot goes on alike ({} tokens), also in turns", a.size()));
    }
    if (m.has_drafter()) drafter(m, text);
    else std::printf("no draft model in %s: not tested\n", model::dev_drafter_dir().c_str());
    if (failed) std::printf("%d FAILED\n", failed);
    else std::printf("all passed\n");
    return failed ? 1 : 0;
}
