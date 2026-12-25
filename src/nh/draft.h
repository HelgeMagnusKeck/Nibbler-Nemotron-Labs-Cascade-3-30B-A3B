// draft.h - drafts for speculation without a second model (prompt lookup): the tokens that followed the latest
// earlier occurrence of the text's last few tokens. Rewriting and editing repeat long runs of the prompt, so the
// model's own next tokens are often right there; Model::verify (model.h) checks them in one step. DraftPolicy decides
// how many to check: a verify step of r rows costs more than a plain step, and on new text most drafts fail.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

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
        return best;
    }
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
};

}  // namespace fp4::nh
