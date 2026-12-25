// draft.h - drafts for speculation without a second model (prompt lookup): the tokens that followed the latest
// earlier occurrence of the text's last few tokens. Rewriting and editing repeat long runs of the prompt, so the
// model's own next tokens are often right there; Model::verify (model.h) checks them in one step. How many to check is
// a matter of cost: a verify step of r rows costs more than a plain step, and on new text most drafts fail. Drafter
// answers both questions for the engine: on the laptop with ngram_draft and DraftPolicy, on the N1X, whose steps take
// up to 64 rows, with CopyDrafter.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

#include "src/nh/machine.h"

namespace fp4::nh {

struct Draft {
    int n = 0;       // tokens written to d
    int match = 0;   // how many tokens before them matched the text's end (at most 32)
};

// Writes to d at most k tokens that followed the latest earlier occurrence of h's last n tokens, trying n = max_n
// down to min_n. A backward scan: about 30 us over 64K tokens, against a 12 ms step.
inline Draft ngram_draft(std::span<const int32_t> h, int k, int max_n, int min_n, int32_t* d) {
    const int size = static_cast<int>(h.size());
    for (int n = max_n; n >= min_n; --n) {
        if (size <= n) continue;
        const int32_t* pat = h.data() + size - n;
        for (int i = size - n - 1; i >= 0; --i) {
            if (h[i] != pat[0]) continue;
            int j = 1;
            while (j < n && h[i + j] == pat[j]) ++j;
            if (j < n) continue;
            Draft r;
            while (r.n < k && i + n + r.n < size) { d[r.n] = h[i + n + r.n]; ++r.n; }
            r.match = n;
            while (r.match < 32 && i - (r.match - n) - 1 >= 0 && h[i - (r.match - n) - 1] == h[size - r.match - 1]) ++r.match;
            return r;
        }
    }
    return {};
}

// The same with the occurrence searched in another text (a request's `prediction`): all of src may match.
inline Draft ngram_draft_from(std::span<const int32_t> h, std::span<const int32_t> src, int k, int max_n, int min_n,
                              int32_t* d) {
    const int size = static_cast<int>(h.size()), ns = static_cast<int>(src.size());
    for (int n = max_n; n >= min_n; --n) {
        if (size < n) continue;
        const int32_t* pat = h.data() + size - n;
        for (int i = ns - n - 1; i >= 0; --i) {   // at least one token after the occurrence
            if (src[i] != pat[0]) continue;
            int j = 1;
            while (j < n && src[i + j] == pat[j]) ++j;
            if (j < n) continue;
            Draft r;
            while (r.n < k && i + n + r.n < ns) { d[r.n] = src[i + n + r.n]; ++r.n; }
            r.match = n;
            while (r.match < 32 && i - (r.match - n) - 1 >= 0 && size - r.match - 1 >= 0 &&
                   src[i - (r.match - n) - 1] == h[size - r.match - 1])
                ++r.match;
            return r;
        }
    }
    return {};
}

// How many drafts to check. Each draft is kept with probability p (estimated per bucket of match length from what
// earlier verify steps kept, decaying toward a prior); k drafts give 1 + p + ... + p^k tokens for the cost of a verify
// step of k + 1 rows. Chooses the k with the most tokens per cost; 0: a plain step pays more.
class DraftPolicy {
public:
    // Cost of a verify step of r rows in plain steps (RTX 4070 Laptop, 887 GPU experts, 1.4K context, 2026-12-22:
    // 11.7 / 18.4 / 29.3 / 48.2 ms for 1 / 2 / 4 / 8 rows; 3, 5, 6, 7 interpolated).
    static constexpr float kCost[9] = {0.0f, 1.0f, 1.57f, 2.04f, 2.50f, 2.91f, 3.32f, 3.72f, 4.12f};

    int choose(const Draft& d, int max_k) {
        const int b = bucket(d.match);
        for (auto& x : s_) { x.kept *= kDecay; x.miss *= kDecay; }   // every chance counts as time
        const float p = prob(b);
        int best = 0;
        float best_rate = 1.0f;   // a plain step: one token per step
        float tokens = 1.0f, pk = 1.0f;
        for (int k = 1; k <= std::min(max_k, d.n); ++k) {
            pk *= p;
            tokens += pk;
            const float rate = tokens / kCost[k + 1];
            if (rate > best_rate) best_rate = rate, best = k;
        }
        last_ = b;
        rate_ = best_rate;
        return best;
    }
    // The tokens per plain step's time the last choose() expected (1: a plain step).
    float rate() const { return rate_; }
    // After a verify step of `drafted` drafts that kept `kept`.
    void update(int drafted, int kept) {
        s_[last_].kept += static_cast<float>(kept);
        s_[last_].miss += kept < drafted ? 1.0f : 0.0f;
    }

private:
    static constexpr float kDecay = 0.98f;   // per chance: about 50 chances of memory
    static constexpr float kPrior = 2.0f;    // weight of the prior, in observations
    static int bucket(int match) { return match >= 12 ? 3 : match >= 6 ? 2 : match >= 4 ? 1 : 0; }
    float prob(int b) const {
        static constexpr float prior[4] = {0.35f, 0.5f, 0.65f, 0.8f};
        // a draft row is kept until the first miss: kept / (kept + misses) estimates p (geometric)
        return (s_[b].kept + kPrior * prior[b]) / (s_[b].kept + s_[b].miss + kPrior);
    }
    struct Seen { float kept = 0, miss = 0; };
    Seen s_[4];
    int last_ = 0;
    float rate_ = 1.0f;
};

// A verify step's cost by rows, in plain steps, on the N1X (nh-run --rows-bench 12, 1.4K context, 2026-12-25; the plain
// step 7.45 ms in it; up to 8 rows the chain of rows.cu). 0: a size the drafter does not use.
struct StepCost {
    float c[kVerifyRows + 1] = {};
    constexpr StepCost() {
        constexpr float few[9] = {0.0f, 1.0f, 1.28f, 1.55f, 1.80f, 2.01f, 2.26f, 2.49f, 2.79f};
        for (int r = 0; r <= 8; ++r) c[r] = few[r];
        if constexpr (kVerifyRows >= 64) c[16] = 4.08f, c[24] = 5.2f, c[32] = 5.95f, c[64] = 8.5f;
    }
};
inline constexpr StepCost kStepCost;

// Drafts as copies of earlier text, up to kVerifyRows - 1 of them. Of all places where the text's last two or more
// tokens occurred before, it takes the one with the longest common context; a place just behind the last copy counts
// 8 tokens more, because a rewrite goes on in its source after a change. The chance that a copy goes on for one more
// token depends on how long it has lasted (tokens in common before it): 0.35 at two tokens, 0.98 from 128. Those
// chances are learned per request, and the drafts reach as far as they pay.
// Simulated on 1,024 tokens each of the bench texts before it was built (tok/s; DraftPolicy up to 8 rows with this
// table / up to 64 rows / this): edit 318 / 719 / 884, rewrite 295 / 407 / 618, rw1400 312 / 581 / 664, new code 146 /
// 146 / 152. Also tried there: the token behind a replaced one as a source at once (no gain, -17 % at worst), one-token
// matches near the last copy (rw1400 +4 %, new code -3 %).
class CopyDrafter {
public:
    // How many drafts to check next, written to d (at most room); 0: a plain step pays more. h: the text so far;
    // expected: what the client expects to be written (may be empty), another source.
    int draft(std::span<const int32_t> h, std::span<const int32_t> expected, int room, int32_t* d) {
        float right[kVerifyRows];
        const std::span<const int32_t> from = find(h, expected, room, right);
        rate_ = 1.0f;
        int k = 0;
        float best_rate = 1.0f, tokens = 1.0f;
        for (int i = 1; i <= static_cast<int>(from.size()); ++i) {
            tokens += right[i - 1];
            const float cost = kStepCost.c[i + 1];
            if (cost > 0.0f && tokens > best_rate * cost) best_rate = tokens / cost, k = i;
        }
        std::copy_n(from.begin(), k, d);
        rate_ = best_rate;
        return k;
    }
    // All it has, at most `room`, for a step that several requests share (share_rows): right[i] is the chance that draft
    // i and all before it are right.
    int propose(std::span<const int32_t> h, std::span<const int32_t> expected, int room, int32_t* d, float* right) {
        const std::span<const int32_t> from = find(h, expected, room, right);
        std::copy(from.begin(), from.end(), d);
        return static_cast<int>(from.size());
    }
    // After the verify step of `drafted` of them, `kept` right.
    void update(int drafted, int kept) {
        for (int i = 0; i < kept; ++i) seen_[bucket(place_.score + i)].kept += 1.0f;
        if (kept < drafted) seen_[bucket(place_.score + kept)].miss += 1.0f;
        if (kept > 0) last_text_ = place_.text, last_at_ = place_.at + kept;
    }
    bool from_expected() const { return place_.text == 1; }
    // The tokens per plain step's time the last draft() expected (1: a plain step).
    float rate() const { return rate_; }

private:
    struct Place {
        int text = 0;    // 0: the text itself, 1: expected
        int at = 0;      // the first draft's index there
        int score = 0;   // tokens in common before it, and kNear if it is just behind the last copy
    };
    static constexpr int kBuckets = 8, kCap = 256, kNear = 8, kNearBack = 8, kNearAhead = 16;
    static constexpr float kPrior[kBuckets] = {0.35f, 0.5f, 0.65f, 0.8f, 0.9f, 0.95f, 0.97f, 0.98f};
    static constexpr float kWeight[kBuckets] = {3, 3, 3, 3, 6, 9, 15, 24};   // the prior's, in observations
    static constexpr float kDecay = 0.99f;
    static int bucket(int score) {
        return score < 4 ? 0 : score < 6 ? 1 : score < 9 ? 2 : score < 16 ? 3 : score < 32 ? 4 : score < 64 ? 5 : score < 128 ? 6 : 7;
    }
    // The copy that starts at the best place, at most `room` tokens of it, and each one's chance to be kept.
    std::span<const int32_t> find(std::span<const int32_t> h, std::span<const int32_t> expected, int room, float* right) {
        Place best;
        search(h, h.first(h.empty() ? 0 : h.size() - 1), 0, best);
        search(h, expected, 1, best);
        for (auto& s : seen_) s.kept *= kDecay, s.miss *= kDecay;   // every chance counts as time
        place_ = best;
        if (best.score == 0) return {};
        const std::span<const int32_t> src = best.text == 0 ? h : expected;
        const int n = std::max(0, std::min({room, kVerifyRows - 1, static_cast<int>(src.size()) - best.at}));
        float p[kBuckets], alive = 1.0f;
        for (int b = 0; b < kBuckets; ++b) p[b] = (seen_[b].kept + kWeight[b] * kPrior[b]) / (seen_[b].kept + seen_[b].miss + kWeight[b]);
        for (int i = 0; i < n; ++i) right[i] = alive *= p[bucket(best.score + i)];
        return src.subspan(static_cast<size_t>(best.at), static_cast<size_t>(n));
    }
    // One pass from the end; the latest place wins a tie, and `expected` one with the text.
    void search(std::span<const int32_t> h, std::span<const int32_t> src, int text, Place& best) const {
        const int nh = static_cast<int>(h.size()), ns = static_cast<int>(src.size());
        if (nh < 2) return;
        const int32_t a = h[nh - 1], b = h[nh - 2];
        const int32_t* s = src.data();
        int floor = best.score - (text == 1 ? 1 : 0);
        for (int i = ns - (text == 1 ? 2 : 1); i >= 1; --i) {   // in `expected` at least one token has to follow
            if (s[i] != a || s[i - 1] != b) continue;
            int m = 2;
            while (m < kCap && m <= i && m < nh && s[i - m] == h[nh - 1 - m]) ++m;
            const int ahead = i + 1 - last_at_;
            if (last_text_ == text && ahead >= -kNearBack && ahead <= kNearAhead) m += kNear;
            if (m > floor) best = {text, i + 1, m}, floor = m;
        }
    }
    struct Seen { float kept = 0, miss = 0; };
    Seen seen_[kBuckets];
    Place place_;
    int last_text_ = -1, last_at_ = 0;   // the source token behind the last kept draft
    float rate_ = 1.0f;
};

// What the engine asks before every step.
class Drafter {
public:
    int draft(std::span<const int32_t> h, std::span<const int32_t> expected, int room, int32_t* d) {
        if constexpr (kRowSteps) {
            return copies_.draft(h, expected, room, d);
        } else {
            room = std::min(room, kVerifyRows - 1);
            if (room <= 0) return 0;
            Draft dr = ngram_draft(h, room, 3, 2, d);
            from_expected_ = false;
            if (dr.n == 0 && !expected.empty()) {
                dr = ngram_draft_from(h, expected, room, 3, 2, d);
                from_expected_ = dr.n > 0;
            }
            return dr.n > 0 ? policy_.choose(dr, std::min(room, dr.n)) : 0;
        }
    }
    int propose(std::span<const int32_t> h, std::span<const int32_t> expected, int room, int32_t* d, float* right) {
        return copies_.propose(h, expected, room, d, right);
    }
    void update(int drafted, int kept) {
        if constexpr (kRowSteps) copies_.update(drafted, kept);
        else policy_.update(drafted, kept);
    }
    bool from_expected() const {
        if constexpr (kRowSteps) return copies_.from_expected();
        else return from_expected_;
    }
    // The tokens per plain step's time the last draft() expected (1: a plain step).
    float rate() const {
        if constexpr (kRowSteps) return copies_.rate();
        else return policy_.rate();
    }

private:
    CopyDrafter copies_;
    DraftPolicy policy_;
    bool from_expected_ = false;
};

}  // namespace fp4::nh
