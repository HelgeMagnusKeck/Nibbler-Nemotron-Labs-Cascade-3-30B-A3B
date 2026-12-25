// edit_copy.h - edit copy (docs/LEVERS.md lever 44, src/engine/README.md "Edit copy"): while the model copies a source
// (the prompt's file, the line-numbered views' copies, its own earlier text), a difference it writes and then copies on
// after (a rename: ` max` `_dr` `afts` -> ` draft` `_cap`) is learnt as a replacement, and later lookup drafts carry
// it at the replacement's next places, so a copy runs on through them instead of breaking at each. Drafts only: the
// device keeps a draft only where the model agrees, so the text is the same with and without it.
#pragma once

#include <cstdint>
#include <vector>

#include "src/engine/lookup.h"

namespace fp4::engine {

class EditCopy {
public:
    static constexpr int kMaxReps = 16;   // replacements kept (the least recently used goes)
    static constexpr int kMaxSpan = 8;    // tokens of either side of a replacement at most
    static constexpr int kResync = 4;     // tokens the output must copy the source again after a difference
    static constexpr int kMinRun = 12;    // tokens copied in a row before a difference counts (a real copy, not a
                                          // short lookup match that happened to propose something: 8 let a JSONL
                                          // record's `, "price": 9.9` place the cursor in another record); a new
                                          // edit closer than this behind the last one is not learnt (see resync)
    static constexpr int kMaxApps = 16;   // replacements carried by one proposal at most (each counted for hits)

    void clear();
    // Before a round: the plain lookup match m (PromptLookup::find, or the copy corpus') and the draft limit max. Returns
    // m itself when there is nothing to add (no replacement learnt, no edit just crossed: one branch), else a built
    // match (Match::built, its tokens in look.built()): the source followed across the last edit when the plain match
    // cannot see past it, and the learnt replacements applied in the proposal: a substitution (a rename) from its
    // first place on, an insertion or deletion only once the model made it a second time (a one-off change of an
    // ordinary edit, ` return` -> ` return min(64,`, is not proposed at every later ` return`); before that it is
    // proposed only to finish what the model already began writing.
    PromptLookup::Match propose(PromptLookup& look, const PromptLookup::Match& m, int max);
    // After the round, its tokens already pushed to look (emitted of them). drafted: the round's drafts came from the
    // match propose returned (offered of them, kept kept; rejected as in Generator::finish).
    void observe(const PromptLookup& look, bool drafted, int offered, int kept, bool rejected, int emitted);

    // the proposal in flight is edit copy's own within its first `offered` drafts (followed, or a replacement in them)
    bool carried(int offered) const { return plan_follow_ || (napps_ > 0 && apps_[0].at < offered); }
    // it is judged as edit copy's (WindowPolicy::kEdit when 16+): followed, a replacement in it, or the plain match at
    // the cursor's place right after an edit, credited with the cursor's run
    bool edit_class() const { return plan_follow_ || napps_ > 0 || plan_boosted_; }
    int replacements() const { return nreps_; }
    int64_t learnt() const { return learnt_; }
    int64_t hits() const { return hits_; }
    int64_t misses() const { return misses_; }

    // A replacement as learnt (tests): the source's tokens a and what the model wrote instead, b.
    struct View {
        std::vector<int32_t> a, b;
        int hits = 0, misses = 0;
    };
    View replacement(int i) const;

private:
    enum Kind : int8_t { kNone = -1, kSeq = 0, kSide = 1 };
    struct Rep {
        int32_t a[kMaxSpan]{}, b[kMaxSpan]{};
        int8_t na = 0, nb = 0;
        int16_t hits = 0, misses = 0;
        uint32_t used = 0;   // clock_ at the last use (learnt, applied or confirmed)
    };
    struct App {
        int rep = 0, at = 0, len = 0;   // the replacement, its first draft, its tokens in the draft (B)
    };

    int32_t src(const PromptLookup& look, Kind k, int32_t i) const { return k == kNone ? -1 : look.at(k == kSide, i); }
    // Learns A -> B; true when it was learnt before (one more hit). may_add false: only that (nothing new, nothing
    // overwritten).
    bool learn(const int32_t* a, int na, const int32_t* b, int nb, bool may_add = true);
    void drop_rep(int r);
    // Walks the output's tokens [o, n) against the cursor (cur_kind_, cur_); a learnt replacement the model wrote by
    // itself is stepped over, any other difference after a long enough run becomes the pending one.
    void follow(const PromptLookup& look, int o, int n);
    // The learnt replacement whose text starts at source index i and which the output wrote whole at o (< n); -1: none.
    // insertions: only those learnt as an insertion after a token (B starts with A's one token).
    int written(const PromptLookup& look, Kind k, int32_t i, int o, int n, bool insertions = false) const;
    // Whether proposals carry r yet (a substitution at once, an insertion or deletion once confirmed).
    static bool carry(const Rep& r);
    // True when the output's tokens [o, n) are the first tokens (not all) of a learnt replacement whose text starts at
    // source index i: the model began it.
    bool begun(const PromptLookup& look, Kind k, int32_t i, int o, int n) const;
    // The pending difference: the first place after it where the output copies the source again (kResync tokens)
    // with at most kMaxSpan tokens on either side; learns the replacement and walks on from there.
    bool resync(const PromptLookup& look);

    Rep reps_[kMaxReps];
    int nreps_ = 0;
    uint32_t clock_ = 0;
    int64_t learnt_ = 0, hits_ = 0, misses_ = 0;
    // the cursor: the output's next token should be src(cur_kind_, cur_)
    Kind cur_kind_ = kNone;
    int32_t cur_ = 0;
    int run_ = 0;         // tokens copied in a row (across replacements)
    int edit_end_ = -1;   // output index right after the last edit the cursor crossed (-1: none)
    // a difference waiting for the output to copy the source again
    Kind pend_kind_ = kNone;
    int32_t pend_s_ = 0;   // the source token the model did not write
    int pend_o_ = 0;       // the output index of the token it wrote instead
    int pend_run_ = 0;
    // the proposal in flight (propose -> observe)
    bool plan_fresh_ = false;  // propose ran for this round (a forced round or one without drafting does not)
    Kind plan_kind_ = kNone;   // its source (kNone: none or the corpus: no cursor)
    bool plan_identity_ = true;   // drafts j = src(plan_kind_, plan_start_ + j)
    int32_t plan_start_ = 0;
    bool plan_follow_ = false;    // the cursor's source, not the plain match's
    bool plan_continues_ = false; // it starts where the cursor is (the run goes on)
    bool plan_boosted_ = false;   // the plain match, credited with the cursor's run
    int plan_credit_ = 0;         // the match length it was judged by
    int32_t plan_end_ = -1;       // the source index after its last token
    bool plan_resolves_ = false;  // it finishes the replacement the pending difference began (prefix case b)
    // built: per draft its token, the cursor once it is kept (kInside: within a replacement), the cursor when the model
    // refuses it (-1: no place to follow), whether it ends a replacement, and for a replacement's token the source
    // index of its text and its index in B (a round that ends inside it leaves the rest as the pending difference)
    static constexpr int32_t kInside = -2;
    std::vector<int32_t> plan_tok_, plan_after_, plan_refuse_, plan_at_;
    std::vector<uint8_t> plan_ends_, plan_q_;
    int plan_pre_ = 0;   // drafts of the rest of the pending replacement in front (case b; its B[0] is at pend_o_)
    App apps_[kMaxApps];
    int napps_ = 0;
    std::vector<int32_t> base_;   // a corpus proposal copied out of look.built() before it is rebuilt
};

}  // namespace fp4::engine
