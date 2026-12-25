// readorder_tests.cpp - lever 55's read order (src/engine/read_order.h, pick_read): the rank, ties, the ageing cap
// against a stream of shorter reads, the sibling that leads a shared prefix, and the mean wait against arrival order,
// on a model of Batch::step's reads (one at a time, a pick whenever none runs). CPU only, no model.
#include "src/engine/read_order.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using fp4::engine::pick_read;
using fp4::engine::ReadWait;

namespace {

int g_pass = 0, g_fail = 0;
void expect(bool ok, const char* what) {
    ++(ok ? g_pass : g_fail);
    if (!ok) std::printf("FAIL: %s\n", what);
}

// A request of the model: its prompt as a prefix group (requests of one group share `shared` tokens) plus its own rest.
struct Req {
    int64_t arrive = 0;    // read_total when it arrives (its wait_from)
    int64_t length = 0;    // prompt tokens
    int group = -1;        // -1: shares nothing
    int64_t shared = 0;    // tokens shared with its group
    uint64_t seq = 0;
};

// Batch::step's reads on a model cache: a read of a group's member leaves the shared prefix in the cache (the
// leader's point (6)), so later members have only their rest left. Requests arrive when read_total reaches `arrive`.
// Returns the pick order; waits[i] = read_total at its pick - its arrival (tokens read for others while it waited).
std::vector<size_t> simulate(const std::vector<Req>& reqs, bool fifo, std::vector<int64_t>* waits = nullptr,
                             std::vector<int64_t>* left_at_pick = nullptr) {
    std::vector<size_t> order;
    std::vector<bool> done(reqs.size(), false);
    std::vector<bool> cached_group(64, false);
    int64_t total = 0;
    if (waits) waits->assign(reqs.size(), 0);
    if (left_at_pick) left_at_pick->assign(reqs.size(), 0);
    while (order.size() < reqs.size()) {
        std::vector<size_t> idx;
        std::vector<ReadWait> w;
        for (size_t i = 0; i < reqs.size(); ++i) {
            if (done[i] || reqs[i].arrive > total) continue;
            const Req& r = reqs[i];
            const int64_t left = r.group >= 0 && cached_group[static_cast<size_t>(r.group)] ? r.length - r.shared : r.length;
            idx.push_back(i);
            w.push_back({left, total - r.arrive, r.seq});
        }
        if (idx.empty()) {   // nothing waiting: the next arrival
            int64_t next = INT64_MAX;
            for (size_t i = 0; i < reqs.size(); ++i)
                if (!done[i]) next = std::min(next, reqs[i].arrive);
            total = next;
            continue;
        }
        size_t k = 0;
        if (!fifo) k = pick_read(w);
        else
            for (size_t j = 1; j < w.size(); ++j)
                if (w[j].seq < w[k].seq) k = j;
        const size_t i = idx[k];
        done[i] = true;
        order.push_back(i);
        if (waits) (*waits)[i] = total - reqs[i].arrive;
        if (left_at_pick) (*left_at_pick)[i] = w[k].left;
        total += w[k].left;
        if (reqs[i].group >= 0) cached_group[static_cast<size_t>(reqs[i].group)] = true;
    }
    return order;
}

}  // namespace

int main() {
    std::printf("rank:\n");
    {
        const ReadWait a[] = {{30000, 0, 1}, {2000, 0, 2}, {9000, 0, 3}};
        expect(pick_read(a) == 1, "the shortest rest is read first");
        const ReadWait b[] = {{5000, 0, 7}, {5000, 0, 3}, {5000, 0, 5}};
        expect(pick_read(b) == 1, "equal ranks: the earliest arrival");
        const ReadWait c[] = {{30000, 29000, 1}, {2000, 0, 2}};
        expect(pick_read(c) == 0, "aged: 30000 left after 29000 read for others ranks 1000, before a fresh 2000");
        const ReadWait d[] = {{30000, 28000, 1}, {2000, 0, 2}};
        expect(pick_read(d) == 0, "a tie at rank 2000 goes to the earlier arrival");
        const ReadWait e[] = {{0, 0, 9}, {100, 0, 1}};
        expect(pick_read(e) == 0, "all cached (0 left) first");
        std::printf("  5 cases\n");
    }

    std::printf("ageing cap:\n");
    {
        // one 30K read, then a 2K read arriving every 2K tokens read: shortest-first without ageing would starve it
        std::vector<Req> reqs{{0, 30000, -1, 0, 1}, {0, 2000, -1, 0, 2}};
        for (int k = 1; k < 40; ++k) reqs.push_back({2000 * k, 2000, -1, 0, static_cast<uint64_t>(k + 2)});
        std::vector<int64_t> waits;
        const std::vector<size_t> order = simulate(reqs, false, &waits);
        const size_t at = static_cast<size_t>(std::find(order.begin(), order.end(), size_t{0}) - order.begin());
        std::printf("  the 30K read goes %zu-th after %lld tokens read for others (FIFO: first)\n", at + 1,
                    static_cast<long long>(waits[0]));
        expect(waits[0] <= 30000 + 2000, "the long read waits at most its own length plus one read");
        expect(at > 0, "shorter reads go first");
        // the cap on random mixes: a request arriving after X's waited tokens reached X's length never goes before X
        std::mt19937 rng(55);
        int violations = 0, runs = 0;
        for (int run = 0; run < 2000; ++run, ++runs) {
            std::vector<Req> rs;
            int64_t t = 0;
            const int n = 4 + static_cast<int>(rng() % 20);
            for (int i = 0; i < n; ++i) {
                t += static_cast<int64_t>(rng() % 8000);
                rs.push_back({t, 1 + static_cast<int64_t>(rng() % 40000), -1, 0, static_cast<uint64_t>(i + 1)});
            }
            std::vector<int64_t> w;
            const std::vector<size_t> o = simulate(rs, false, &w);
            std::vector<int64_t> pick_total(rs.size());
            for (size_t i = 0; i < rs.size(); ++i) pick_total[i] = rs[i].arrive + w[i];
            for (size_t x = 0; x < rs.size(); ++x)
                for (size_t y = 0; y < rs.size(); ++y)
                    if (rs[y].arrive >= rs[x].arrive + rs[x].length && pick_total[y] < pick_total[x]) ++violations;
        }
        std::printf("  %d random mixes: %d reads overtaken by a later arrival after their cap\n", runs, violations);
        expect(violations == 0, "no read is overtaken by a request that arrived after its waited tokens reached its length");
    }

    std::printf("sibling leader:\n");
    {
        // arrival order: long 3000, sibling 1 and 2 (2000 shared, 2100 each), short 300 - all at once
        const std::vector<Req> reqs{{0, 3000, -1, 0, 1}, {0, 2100, 0, 2000, 2}, {0, 2100, 0, 2000, 3}, {0, 300, -1, 0, 4}};
        std::vector<int64_t> waits, left;
        const std::vector<size_t> o = simulate(reqs, false, &waits, &left);
        std::printf("  order %zu %zu %zu %zu, sibling 2 read %lld tokens\n", o[0], o[1], o[2], o[3], static_cast<long long>(left[2]));
        expect(o == std::vector<size_t>({3, 1, 2, 0}), "short, sibling 1 (the leader), sibling 2, long");
        expect(left[2] == 100, "sibling 2 ranks by its rest after the leader's read");
        std::vector<int64_t> wf, lf;
        simulate(reqs, true, &wf, &lf);
        double m = 0, mf = 0;
        for (size_t i = 0; i < reqs.size(); ++i)
            m += static_cast<double>(waits[i] + left[i]) / 4, mf += static_cast<double>(wf[i] + lf[i]) / 4;
        std::printf("  mean tokens read until each one's read ends: %.0f (arrival order %.0f)\n", m, mf);
        expect(m < mf, "the sibling set waits less than in arrival order");
    }

    std::printf("mean wait against arrival order:\n");
    {
        // 16 reads of 1K-30K tokens at once, 4 of them siblings of a 12K prefix: tokens read until each one's read ends
        std::mt19937 rng(7);
        double sum_s = 0, sum_f = 0, max_s = 0, max_f = 0;
        const int runs = 200;
        for (int run = 0; run < runs; ++run) {
            std::vector<Req> rs;
            for (int i = 0; i < 16; ++i) {
                Req r{0, 1000 + static_cast<int64_t>(rng() % 29000), -1, 0, static_cast<uint64_t>(i + 1)};
                if (i % 4 == 1) r.group = 0, r.shared = 12000, r.length = 12000 + 200 + static_cast<int64_t>(rng() % 2000);
                rs.push_back(r);
            }
            for (int pass = 0; pass < 2; ++pass) {
                std::vector<int64_t> w, l;
                simulate(rs, pass == 1, &w, &l);
                double mean = 0, mx = 0;
                for (size_t i = 0; i < rs.size(); ++i) mean += static_cast<double>(w[i] + l[i]) / 16, mx = std::max(mx, static_cast<double>(w[i] + l[i]));
                (pass ? sum_f : sum_s) += mean / runs;
                (pass ? max_f : max_s) += mx / runs;
            }
        }
        std::printf("  tokens read until a read ends, mean / max of 16: shortest rest first %.0f / %.0f, arrival order %.0f / %.0f "
                    "(%.0f %% / %.0f %%)\n", sum_s, max_s, sum_f, max_f, 100.0 * (sum_s / sum_f - 1), 100.0 * (max_s / max_f - 1));
        expect(sum_s < sum_f, "shortest rest first lowers the mean wait");
    }

    std::printf("%d checks passed, %d failed\nRESULT %s\n", g_pass, g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
