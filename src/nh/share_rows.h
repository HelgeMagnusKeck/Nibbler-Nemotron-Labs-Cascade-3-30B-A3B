// share_rows.h - which drafts a step of several requests checks (batch.h). Every request has its last token in the step;
// the rows beyond those go to the drafts most likely to be right, whosever they are, and the step gets as many as bring
// the most tokens for its time. Plain C++.
#pragma once

#include <algorithm>
#include <span>

namespace fp4::nh {

inline constexpr int kBatchRows = 64;      // rows of a batched step, drafts included
inline constexpr int kMixedRows = 32;      // the same while a request has no drafts: 50 ms, what it waits for one token
// The row counts a step can have: a graph each.
constexpr bool batch_graph(int rows) { return (rows >= 2 && rows <= 8) || rows == 12 || rows == 16 || rows == 24 || rows == 32 || rows == 48 || rows == 64; }

// A batched step's cost in plain steps of 7.45 ms, by its requests and the drafts it checks beside their last tokens
// (n + drafts: a row count that has a graph). On the server (NIBBLER_STEP_REPORT=1, N1X, 2026-12-25: 2, 4 and 8 programs
// or puzzles at once) 2 / 4 / 8 requests without drafts took 10.3 / 15.6 / 25.5 ms, and up to 8 rows a draft more 2.0,
// whatever the requests. A row of another text costs more than a draft, which chooses many of the experts its text's
// other rows choose; the experts are most of what a step reads. Wider steps are other kernels (batch.cpp): 28 ms for 12
// rows of two requests, 0.9 more for each further request. 3 and 5 to 7 requests and 48 and 64 rows are nh_slots_tests --bench's.
inline float batch_cost(int requests, int drafts) {
    constexpr float alone[9] = {0.0f, 1.0f, 1.38f, 1.75f, 2.10f, 2.43f, 2.76f, 3.09f, 3.42f};
    struct Point { int rows; float c; };
    constexpr Point wide[] = {{12, 3.81f}, {16, 4.38f}, {24, 5.54f}, {32, 6.34f}, {48, 7.50f}, {64, 8.45f}};   // of two requests
    const int rows = requests + drafts;
    if (rows <= 8) return alone[requests] + 0.265f * static_cast<float>(drafts);
    int i = 0;
    while (wide[i].rows < rows && i + 1 < static_cast<int>(std::size(wide))) ++i;
    return wide[i].c + 0.125f * static_cast<float>(requests - 2);
}
// A pass of the draft model for that many of them, in plain steps: 2.1 / 2.5 / 3.2 ms for 2 / 4 / 8 after short prompts,
// 2.7 / 3.5 / 4.9 where every one has 4,096 tokens or more before it (nh_dflash_tests, 2026-12-25); these are between.
inline float batch_pass_cost(int requests) { return requests <= 2 ? 0.33f : requests <= 4 ? 0.41f : 0.55f; }
inline constexpr float kPassMore = 0.036f;   // what one request more adds to it: 0.18 and 0.37 ms
// Drafts have to promise this much more than a step without any: on new code, where they pay least, their chances
// proved about a tenth too high (8 requests: 262-267 tok/s with drafts at a factor of 1, 267-272 without any).
inline constexpr float kDraftMargin = 1.05f;

// One request's drafts: how many it has, and right[i], the chance that draft i and all before it are right (falling).
struct Offer {
    std::span<const float> right;
    int take = 0;                          // out: how many of them the step checks
};
// Fills in `take` for 2 to 8 requests; their rows and the drafts' are at most `most` together (kMaxRows: a step whose
// numbers are the plain step's, so no reply depends on what else is written).
inline void share_rows(std::span<Offer> offers, int most = kBatchRows) {
    const int n = static_cast<int>(offers.size());
    for (Offer& o : offers) o.take = 0;
    if (n < 2 || n > 8) return;
    int owner[kBatchRows];                 // of each row beyond the first n, in the order they are given away
    int best = n;
    float tokens = static_cast<float>(n), best_rate = kDraftMargin * tokens / batch_cost(n, 0);
    for (int rows = n; rows < std::min(most, kBatchRows); ++rows) {
        int who = -1;
        for (int i = 0; i < n; ++i)
            if (offers[i].take < static_cast<int>(offers[i].right.size()) &&
                (who < 0 || offers[i].right[offers[i].take] > offers[who].right[offers[who].take]))
                who = i;
        if (who < 0) break;
        tokens += offers[who].right[offers[who].take++];
        owner[rows] = who;
        if (!batch_graph(rows + 1)) continue;
        if (const float rate = tokens / batch_cost(n, rows + 1 - n); rate > best_rate) best_rate = rate, best = rows + 1;
    }
    for (Offer& o : offers) o.take = 0;
    for (int r = n; r < best; ++r) ++offers[owner[r]].take;
}

}  // namespace fp4::nh
