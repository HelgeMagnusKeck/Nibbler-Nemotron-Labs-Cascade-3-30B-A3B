// edit_copy.cpp - edit copy: replacements learnt from the written tokens, carried into later lookup drafts (edit_copy.h).
#include "src/engine/edit_copy.h"

#include <algorithm>

namespace fp4::engine {

namespace {
constexpr int16_t kCountMax = 1000;   // hits and misses saturate here
}  // namespace

void EditCopy::clear() {
    for (Rep& r : reps_) r = Rep{};
    nreps_ = 0;
    clock_ = 0;
    learnt_ = hits_ = misses_ = 0;
    cur_kind_ = kNone;
    cur_ = 0;
    run_ = 0;
    edit_end_ = -1;
    pend_kind_ = kNone;
    pend_s_ = pend_o_ = pend_run_ = 0;
    plan_fresh_ = false;
    plan_kind_ = kNone;
    plan_identity_ = true;
    plan_start_ = 0;
    plan_follow_ = plan_continues_ = plan_boosted_ = false;
    plan_credit_ = 0;
    plan_end_ = -1;
    plan_resolves_ = false;
    plan_tok_.clear(), plan_after_.clear(), plan_refuse_.clear(), plan_at_.clear(), plan_ends_.clear(), plan_q_.clear();
    plan_pre_ = 0;
    napps_ = 0;
}

EditCopy::View EditCopy::replacement(int i) const {
    View v;
    if (i < 0 || i >= nreps_) return v;
    const Rep& r = reps_[i];
    v.a.assign(r.a, r.a + r.na);
    v.b.assign(r.b, r.b + r.nb);
    v.hits = r.hits, v.misses = r.misses;
    return v;
}

void EditCopy::drop_rep(int r) {
    reps_[r] = reps_[nreps_ - 1];
    reps_[--nreps_] = Rep{};
}

bool EditCopy::learn(const int32_t* a, int na, const int32_t* b, int nb, bool may_add) {
    for (int i = 0; i < nreps_; ++i) {
        Rep& r = reps_[i];
        if (r.na != na || !std::equal(a, a + na, r.a)) continue;
        if (r.nb == nb && std::equal(b, b + nb, r.b)) {   // the model made it again by itself: one more place it holds
            r.used = clock_;
            r.hits = static_cast<int16_t>(std::min<int>(r.hits + 1, kCountMax));
            return true;
        }
        if (!may_add) return false;
        r.used = clock_;
        r.nb = static_cast<int8_t>(nb);   // the same text replaced otherwise now: the newer one counts
        std::copy(b, b + nb, r.b);
        r.hits = r.misses = 0;
        ++learnt_;
        return false;
    }
    if (!may_add) return false;
    int slot = nreps_;
    if (nreps_ == kMaxReps) {   // full: the least recently used goes
        slot = 0;
        for (int i = 1; i < nreps_; ++i)
            if (reps_[i].used < reps_[slot].used) slot = i;
    } else {
        ++nreps_;
    }
    Rep& r = reps_[slot];
    r = Rep{};
    r.na = static_cast<int8_t>(na), r.nb = static_cast<int8_t>(nb);
    std::copy(a, a + na, r.a);
    std::copy(b, b + nb, r.b);
    r.used = clock_;
    ++learnt_;
    return false;
}

PromptLookup::Match EditCopy::propose(PromptLookup& look, const PromptLookup::Match& m, int max) {
    // the plain match, tracked as it is (observe walks the output against it)
    napps_ = 0;
    plan_fresh_ = true;
    plan_follow_ = plan_resolves_ = plan_boosted_ = false;
    plan_identity_ = true;
    plan_kind_ = m.length > 0 && !m.corpus ? (m.side ? kSide : kSeq) : kNone;
    plan_start_ = m.start;
    plan_credit_ = m.length;
    plan_end_ = -1;
    plan_continues_ = plan_kind_ != kNone && plan_kind_ == cur_kind_ && plan_start_ == cur_;
    if ((nreps_ == 0 && edit_end_ < 0) || max <= 0) return m;   // nothing learnt, no edit crossed: one branch per round
    const std::span<const int32_t> out = look.tokens();
    const int n = static_cast<int>(out.size());
    // Follow: the cursor crossed an edit within the last kMaxMatch tokens and has copied at least as long as the plain
    // match, which then cannot see past the edit (its suffix ends at the replaced text) or found the same text
    // elsewhere (an earlier place of the renamed line in the output, whose continuation is another).
    bool follow = cur_kind_ != kNone && edit_end_ >= 0 && n - edit_end_ < PromptLookup::kMaxMatch &&
                  std::min(run_, PromptLookup::kMaxMatch) >= m.length && !plan_continues_;
    Kind bk = follow ? cur_kind_ : plan_kind_;
    int32_t bs = follow ? cur_ : m.start;
    int credit = follow ? std::min(run_, PromptLookup::kMaxMatch) : m.length;
    // the plain match at the cursor's own place right after an edit: judged by the cursor's run too (its suffix started
    // again at the edit, the copy did not)
    PromptLookup::Match plain = m;
    if (plan_continues_ && edit_end_ >= 0 && n - edit_end_ < PromptLookup::kMaxMatch) {
        plain.length = std::max(m.length, std::min(run_, PromptLookup::kMaxMatch));
        plan_boosted_ = plain.length > m.length;
    }
    plan_credit_ = plain.length;
    // A replacement already begun: (b) the model wrote the first tokens of a learnt replacement where the source has
    // its text (the round ended inside it): the rest of it, then the source behind the text; (a) the plain or followed
    // source goes on right after the token an insertion goes behind (` scale`, then `_by`): the insertion first.
    int pre_rep = -1, pre_from = 0;
    int32_t pre_at = 0;   // the source index of the replacement's text
    bool pre_b = false;
    if (cur_kind_ == kNone && pend_kind_ != kNone && std::min(pend_run_, PromptLookup::kMaxMatch) >= m.length) {
        const int w = n - pend_o_;
        for (int r = 0; r < nreps_ && w >= 1; ++r) {
            const Rep& rp = reps_[r];
            if (rp.nb <= w) continue;
            bool ok = true;
            for (int q = 0; q < rp.na && ok; ++q) ok = src(look, pend_kind_, pend_s_ + q) == rp.a[q];
            for (int q = 0; q < w && ok; ++q) ok = out[static_cast<size_t>(pend_o_ + q)] == rp.b[q];
            if (!ok) continue;
            pre_rep = r, pre_from = w, pre_at = pend_s_, pre_b = true;
            bk = pend_kind_, bs = pend_s_ + rp.na, credit = std::min(pend_run_, PromptLookup::kMaxMatch);
            follow = true;
            break;
        }
    }
    const bool corpus = !follow && m.corpus;
    if (bk == kNone && !corpus) return plain;   // no match at all
    if (pre_rep < 0 && !corpus && bs >= 1 && n >= 1 && out[static_cast<size_t>(n - 1)] == src(look, bk, bs - 1)) {
        const int32_t before = src(look, bk, bs - 1);   // just written (not the end of an insertion carried already)
        for (int r = 0; r < nreps_; ++r) {
            const Rep& rp = reps_[r];
            if (rp.hits > 0 && rp.na == 1 && rp.nb >= 2 && rp.a[0] == before && rp.b[0] == before) {
                pre_rep = r, pre_from = 1, pre_at = bs - 1;
                break;
            }
        }
    }
    if (nreps_ == 0 && !follow) return plain;
    if (corpus) {   // the corpus proposal is in look.built(), which the result overwrites
        const std::span<const int32_t> p = look.proposal(m);
        base_.assign(p.begin(), p.end());
    }
    auto tok = [&](int32_t i) -> int32_t {
        if (corpus) return i < static_cast<int32_t>(base_.size()) ? base_[static_cast<size_t>(i)] : -1;
        return src(look, bk, i);
    };
    plan_tok_.clear(), plan_after_.clear(), plan_refuse_.clear(), plan_at_.clear(), plan_ends_.clear(), plan_q_.clear();
    plan_pre_ = 0;
    auto push = [&](int32_t t, int32_t after, int32_t refuse, bool ends, int32_t at = -1, int q = 0) {
        plan_tok_.push_back(t);
        plan_after_.push_back(after);
        plan_refuse_.push_back(refuse);
        plan_ends_.push_back(ends ? 1 : 0);
        plan_at_.push_back(at);
        plan_q_.push_back(static_cast<uint8_t>(q));
    };
    // B's tokens from `from` on for A at source index i. Where B begins with A's own tokens (an insertion after A), the
    // source is still followed through them: refused there, the source's own text goes on.
    int32_t refuse_next = -2;   // B a prefix of A (a deletion): the cursor if the draft after it is refused
    auto push_rep = [&](const Rep& rp, int32_t i, int from) {
        int p = 0;
        while (p < rp.na && p < rp.nb && rp.a[p] == rp.b[p]) ++p;
        for (int q = from; q < rp.nb; ++q)
            push(rp.b[q], q == rp.nb - 1 ? i + rp.na : q < p ? i + q + 1 : kInside, q <= p ? i + q : -1, q == rp.nb - 1, i, q);
        refuse_next = p == rp.nb ? i + rp.nb : -2;
    };
    if (pre_rep >= 0 && reps_[pre_rep].nb - pre_from <= max) {
        apps_[napps_++] = {pre_rep, 0, reps_[pre_rep].nb - pre_from};
        push_rep(reps_[pre_rep], pre_at, pre_from);
        plan_resolves_ = pre_b;
        plan_pre_ = pre_b ? static_cast<int>(plan_tok_.size()) : 0;
    }
    int32_t i = corpus ? 0 : bs;
    for (int32_t t = tok(i); t >= 0 && static_cast<int>(plan_tok_.size()) < max; t = tok(i)) {
        int best = -1;   // the learnt replacement whose text starts here (the longest)
        for (int r = 0; r < nreps_; ++r) {
            const Rep& rp = reps_[r];
            if (rp.a[0] != t || !carry(rp) || (best >= 0 && rp.na <= reps_[best].na)) continue;
            int q = 1;
            while (q < rp.na && tok(i + q) == rp.a[q]) ++q;
            if (q == rp.na) best = r;
        }
        if (best >= 0) {
            const Rep& rp = reps_[best];
            // a replacement goes in whole or the proposal ends before it
            if (static_cast<int>(plan_tok_.size()) + rp.nb > max || napps_ == kMaxApps) break;
            apps_[napps_++] = {best, static_cast<int>(plan_tok_.size()), rp.nb};
            push_rep(rp, i, 0);
            i += rp.na;
            continue;
        }
        push(t, i + 1, refuse_next != -2 ? refuse_next : i, false);
        refuse_next = -2;
        ++i;
    }
    if ((napps_ == 0 && !follow) || plan_tok_.empty()) {   // nothing replaced (or nothing to follow): the plain match
        napps_ = 0;
        plan_resolves_ = false;
        return plain;
    }
    PromptLookup::Match r = plain;
    r.built = true;
    r.start = 0;
    r.avail = static_cast<int>(plan_tok_.size());
    if (follow) {
        r.length = credit;
        r.side = bk == kSide;
        r.copy = r.side && bs < look.copies_end();
        r.corpus = false;
    }
    look.built().assign(plan_tok_.begin(), plan_tok_.end());
    plan_identity_ = false;
    plan_follow_ = follow;
    plan_kind_ = corpus ? kNone : bk;
    plan_start_ = bs;
    plan_credit_ = r.length;
    plan_end_ = corpus ? -1 : i;
    plan_continues_ = plan_kind_ != kNone && plan_kind_ == cur_kind_ && bs == cur_;
    return r;
}

int EditCopy::written(const PromptLookup& look, Kind k, int32_t i, int o, int n, bool insertions) const {
    const std::span<const int32_t> out = look.tokens();
    for (int r = 0; r < nreps_; ++r) {
        const Rep& rp = reps_[r];
        if (o < 0 || o + rp.nb > n) continue;
        if (insertions && !(rp.na == 1 && rp.nb >= 2 && rp.b[0] == rp.a[0])) continue;
        bool ok = true;
        for (int q = 0; q < rp.na && ok; ++q) ok = src(look, k, i + q) == rp.a[q];
        for (int q = 0; q < rp.nb && ok; ++q) ok = out[static_cast<size_t>(o + q)] == rp.b[q];
        if (ok && rp.nb == 0) ok = o < n && out[static_cast<size_t>(o)] == src(look, k, i + rp.na);   // a deletion
        if (ok) return r;
    }
    return -1;
}

bool EditCopy::carry(const Rep& r) {
    // A substitution (A and B neither begin nor end alike: a rename) is carried from its first place on; an insertion
    // or deletion, often one-off and anchored on a common token (` return` -> ` return min(64,`, `)` ->
    // ` || !std::isfinite(ms))`), only once the model made it a second time.
    if (r.hits > 0) return true;
    return r.na > 0 && r.nb > 0 && r.a[0] != r.b[0] && r.a[r.na - 1] != r.b[r.nb - 1];
}

bool EditCopy::begun(const PromptLookup& look, Kind k, int32_t i, int o, int n) const {
    const std::span<const int32_t> out = look.tokens();
    const int w = n - o;
    for (int r = 0; r < nreps_; ++r) {
        const Rep& rp = reps_[r];
        if (w < 1 || w >= rp.nb) continue;
        bool ok = true;
        for (int q = 0; q < rp.na && ok; ++q) ok = src(look, k, i + q) == rp.a[q];
        for (int q = 0; q < w && ok; ++q) ok = out[static_cast<size_t>(o + q)] == rp.b[q];
        if (ok) return true;
    }
    return false;
}

void EditCopy::follow(const PromptLookup& look, int o, int n) {
    const std::span<const int32_t> out = look.tokens();
    while (o < n && cur_kind_ != kNone) {
        const int32_t s = src(look, cur_kind_, cur_);
        if (s == out[static_cast<size_t>(o)]) {
            ++cur_, ++run_, ++o;
            continue;
        }
        // a learnt replacement the model wrote by itself (its drafts did not carry it): the copy goes on behind it. An
        // insertion learnt with the token before it (` scale` -> ` scale` `_by`) starts one token back.
        int r = written(look, cur_kind_, cur_, o, n), back = 0;
        if (r < 0 && o >= 1) r = written(look, cur_kind_, cur_ - 1, o - 1, n, true), back = 1;
        if (r >= 0) {
            Rep& rp = reps_[r];
            cur_ += rp.na - back;
            o += rp.nb - back;
            run_ += rp.nb - back;
            edit_end_ = o;
            rp.hits = static_cast<int16_t>(std::min<int>(rp.hits + 1, kCountMax));
            rp.used = clock_;
            continue;
        }
        // a difference after a real copy waits for the output to come back (a short run keeps the older one); so does
        // the beginning of a learnt replacement at its text whatever the run (the replacement's own text at the cursor
        // is the evidence: places closer together than kMinRun, SQL's `o.cust_id = c.cust_id`), and the next
        // proposal finishes it (propose, case b), which confirms it
        if (s >= 0 && (run_ >= kMinRun || begun(look, cur_kind_, cur_, o, n)))
            pend_kind_ = cur_kind_, pend_s_ = cur_, pend_o_ = o, pend_run_ = std::max(run_, kMinRun);
        cur_kind_ = kNone;
        run_ = 0;
    }
}

bool EditCopy::resync(const PromptLookup& look) {
    const std::span<const int32_t> out = look.tokens();
    const int n = static_cast<int>(out.size());
    const Kind k = pend_kind_;
    const int o0 = pend_o_;
    const int32_t s0 = pend_s_;
    // the smallest edit first: lb tokens written for la tokens of the source, lb + la = d
    for (int d = 1; d <= 2 * kMaxSpan; ++d) {
        for (int lb = std::max(0, d - kMaxSpan); lb <= std::min(d, kMaxSpan); ++lb) {
            const int la = d - lb;
            const int o1 = o0 + lb;
            const int32_t s1 = s0 + la;
            if (o1 + kResync > n) continue;
            bool ok = true;
            for (int r = 0; r < kResync && ok; ++r) ok = src(look, k, s1 + r) == out[static_cast<size_t>(o1 + r)];
            if (!ok) continue;
            int32_t a[kMaxSpan + 1], b[kMaxSpan + 1];
            bool real = true;
            for (int q = 0; q < la; ++q) real &= (a[q] = src(look, k, s0 + q)) >= 0;
            if (!real) continue;
            for (int q = 0; q < lb; ++q) b[q] = out[static_cast<size_t>(o0 + q)];
            // A new edit right behind the last one (closer than kMinRun) is more likely the cursor following another
            // place than the model (records alike but for their values: every value "differs") than a real edit: it
            // is not learnt and the run starts over, so such differences cannot chain. A replacement learnt before
            // counts there as usual (a rename twice on one line).
            const bool near = edit_end_ >= 0 && o0 - edit_end_ < kMinRun;
            bool known = false;
            if (la > 0) {
                known = learn(a, la, b, lb, !near);
            } else if (s0 >= 1 && o0 >= 1 && lb < kMaxSpan && src(look, k, s0 - 1) == out[static_cast<size_t>(o0 - 1)] &&
                       out[static_cast<size_t>(o0 - 1)] >= 0) {
                // an insertion (` scale` -> ` scale` `_by`): the token before it is the place it goes after
                int32_t a1[1] = {out[static_cast<size_t>(o0 - 1)]}, b1[kMaxSpan + 1];
                b1[0] = a1[0];
                std::copy(b, b + lb, b1 + 1);
                known = learn(a1, 1, b1, lb + 1, !near);
            }
            pend_kind_ = kNone;
            cur_kind_ = k;
            cur_ = s1 + kResync;
            run_ = near && !known ? kResync : pend_run_ + kResync;
            edit_end_ = o1;
            follow(look, o1 + kResync, n);
            return true;
        }
    }
    if (n - o0 >= kMaxSpan + kResync) pend_kind_ = kNone;   // every candidate was decidable and none held: not an edit
    return false;
}

void EditCopy::observe(const PromptLookup& look, bool drafted, int offered, int kept, bool rejected, int emitted) {
    const int n = static_cast<int>(look.tokens().size());
    const int first = std::max(0, n - emitted);
    ++clock_;
    // 1. the replacements the drafts carried: kept whole is a hit, refused inside is a miss; more misses than hits drop it
    if (drafted && napps_ > 0) {
        bool drop[kMaxReps]{};
        for (int a = 0; a < napps_; ++a) {
            const App& ap = apps_[a];
            const int span = std::max(ap.len, 1);   // a deletion is judged by the token after it
            if (ap.at >= offered) continue;
            Rep& rp = reps_[ap.rep];
            if (kept >= ap.at + span) {
                rp.hits = static_cast<int16_t>(std::min<int>(rp.hits + 1, kCountMax));
                rp.used = clock_;
                ++hits_;
            } else if (kept >= ap.at && rejected) {
                rp.misses = static_cast<int16_t>(std::min<int>(rp.misses + 1, kCountMax));
                ++misses_;
                if (rp.misses > rp.hits) drop[ap.rep] = true;
            }
        }
        for (int r = nreps_ - 1; r >= 0; --r)
            if (drop[r]) drop_rep(r);
    }
    // 2. the cursor. A pending difference first: the output may have come back to the source in this round.
    const bool resynced = pend_kind_ != kNone && resync(look);
    if (resynced) {
        // resync walked the output to its end
    } else if (drafted && offered > 0 && plan_fresh_ && plan_kind_ != kNone) {
        // the round copied from the proposal: the kept drafts equal the output, then the model's own token
        // (and the model's own token goes on with the proposal where it equals its next token: the round offered fewer
        // drafts than the proposal had, and its last token may sit inside a replacement)
        cur_kind_ = plan_kind_;
        if (!plan_continues_) run_ = plan_credit_;
        const std::span<const int32_t> out = look.tokens();
        const int total = plan_identity_ ? offered : static_cast<int>(plan_tok_.size());
        int o = first, j = 0;
        for (; o < n && (j < kept || (!plan_identity_ && j < total && out[static_cast<size_t>(o)] == plan_tok_[static_cast<size_t>(j)]));
             ++j, ++o, ++run_) {
            if (plan_identity_) {
                cur_ = plan_start_ + j + 1;
                continue;
            }
            const size_t jj = static_cast<size_t>(j);
            if (plan_after_[jj] != kInside) cur_ = plan_after_[jj];
            if (plan_ends_[jj]) {   // a replacement kept whole: an edit crossed
                edit_end_ = o + 1;
                if (plan_resolves_) pend_kind_ = kNone, plan_resolves_ = false;
            }
        }
        if (o >= n && j > 0 && !plan_identity_ && plan_after_[static_cast<size_t>(j - 1)] == kInside) {
            // the round ended inside a replacement (the model's own token was its next one): the rest of it waits as
            // the pending difference, which the next proposal finishes (propose, case b)
            if (j - 1 >= plan_pre_) {
                pend_kind_ = plan_kind_;
                pend_s_ = plan_at_[static_cast<size_t>(j - 1)];
                pend_o_ = o - 1 - plan_q_[static_cast<size_t>(j - 1)];
                pend_run_ = run_;
            }
            cur_kind_ = kNone;
        } else if (o < n) {
            if (plan_identity_) cur_ = plan_start_ + j;
            else if (j >= total) cur_ = plan_end_;
            else if (plan_refuse_[static_cast<size_t>(j)] >= 0) cur_ = plan_refuse_[static_cast<size_t>(j)];
            else cur_kind_ = kNone;   // refused inside a replacement: no place to follow
            follow(look, o, n);
        }
    } else if (cur_kind_ != kNone) {
        follow(look, first, n);
    } else if (plan_fresh_ && plan_kind_ != kNone && plan_identity_) {
        // a round without lookup drafts (the drafter's won, as they often do where copies break every few tokens)
        // while the cursor was lost: the round's plain match places it, so a learnt replacement the model writes there
        // is still seen (and confirmed)
        cur_kind_ = plan_kind_;
        cur_ = plan_start_;
        run_ = plan_credit_;
        follow(look, first, n);
    }
    // a difference found in this round may already be followed by the output's way back
    for (int guard = 0; guard < 8 && cur_kind_ == kNone && pend_kind_ != kNone; ++guard)
        if (!resync(look)) break;
    plan_fresh_ = false;
}

}  // namespace fp4::engine
