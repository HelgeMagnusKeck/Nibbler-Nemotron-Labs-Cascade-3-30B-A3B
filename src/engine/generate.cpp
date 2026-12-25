// generate.cpp - one request on one Core slot: the prompt read (chunks or windows), decode rounds with DFlash 2 or
// prompt-lookup drafts chosen by the A13 rule.
#include "src/engine/generate.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <string_view>

#include "src/engine/corpus.h"

namespace fp4::engine {
namespace {

// Prompts of more tokens than this go through the chunk path (design A16); shorter ones through 32-row windows.
constexpr int kChunkMin = kMaxWindow;
// A round whose lookup drafts are this long and this likely to hold skips the DFlash 2 block: if they hold, the next
// round continues the copy from the lookup; if not, it runs one row and the block (src/engine/README.md, measured).
constexpr int kSkipDrafterRows = 8;
constexpr double kSkipDrafterAcceptance = 0.8;
constexpr int32_t kThinkEnd = 248069;   // </think>
// Wide copy rounds (core.h kMaxWide): a lookup round that kept all of at least this many drafts makes the next 16+
// match a confirmed one (lookup.h WindowPolicy), the only class that may grow a round past 32 rows.
constexpr int kConfirmDrafts = 15;
// A lookup match at least this long that a round did not draft is judged against the tokens the round wrote and
// counted in its class as if it had drafted (README "Both draft sources in one round"). Shorter matches stay with
// what their own rounds teach: judged this way too, they lost 2-6 % on the writing tests in the replay.
constexpr int kPassiveMatch = 32;
// The copy corpus (corpus.h) proposes only from a match at least this long: its shortest key (6 tokens) also matches
// common code (`    return 0;\n}\n`) whose continuation in another request's text is another; a retry or a copied
// file matches longer within a few tokens.
constexpr int kCorpusMinMatch = 12;

static_assert(kMaskWords == grammar::kMaskWords && kVocab == grammar::kVocab);
static_assert(kMaxWindow <= grammar::kMaxRollback);   // the plan's walk is taken back at most a window at once

using Clock = std::chrono::steady_clock;
double us_since(Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now() - t).count(); }

}  // namespace

bool Generator::begin(std::span<const int32_t> prompt, const GenConfig& cfg, std::string* error) {
    cfg_ = cfg;
    cfg_.max_window = std::clamp(cfg_.max_window, 1, kMaxWindow);
    cfg_.prompt_window = std::clamp(cfg_.prompt_window, 1, kMaxWindow);
    if (cfg_.n_ctx <= 0 || cfg_.n_ctx > core_.max_context()) cfg_.n_ctx = core_.max_context();
    generated_ = rounds_ = 0;
    offered_ = accepted_ = pred_kept_ = 0;
    std::fill(std::begin(by_source_), std::end(by_source_), 0);
    policy_ = WindowPolicy();
    cost_ = RoundCost();
    calib_ = DraftCalibration();
    alt_cal_ = AltCalibration();
    tree_ = cfg_.tree < 0 ? 1 : cfg_.tree;
    dflash_ = cfg_.dflash && core_.has_drafter();
    int spec = cfg_.spec;
    if (spec < 0) {
        const char* e = std::getenv("NIBBLER_SPEC");
        spec = e && std::string_view(e) == "rs" ? 1 : 0;
    }
    rs_ = spec == 1 && dflash_ && cfg_.sampling.temperature > 0.0f;
    have_drafts_ = have_alt_ = false;
    wide_ = core_.wide_rows();
    confirmed_ = plan_confirmed_ = false;
    runs_.clear();
    run_age_ = 0;
    lookup_.clear();
    // edit copy (edit_copy.h): on unless the request or NIBBLER_EDIT_COPY=0 turns it off; the copy corpus as the Batch
    // set it
    edit_.clear();
    edit_on_ = cfg_.edit_copy > 0;
    if (cfg_.edit_copy < 0) {
        const char* e = std::getenv("NIBBLER_EDIT_COPY");
        edit_on_ = !(e && e[0] == '0');
    }
    corpus_ = cfg_.corpus;
    edit_kept_ = corpus_kept_ = 0;
    plan_edit_ = false;
    if (prompt.empty()) {
        if (error) *error = "empty prompt";
        return false;
    }
    if (static_cast<int>(prompt.size()) >= cfg_.n_ctx) {
        if (error) *error = "the prompt does not fit into the context";
        return false;
    }
    lookup_.push(prompt);
    // the prediction right after the prompt (README "Prediction field"), and before it the line-numbered views
    // without their numbers (README "Line-numbered views"); their copies in cfg_ are not needed again
    if (!cfg_.prediction.empty() || !cfg_.unnumbered.empty()) {
        lookup_.set_side(cfg_.prediction, cfg_.unnumbered);
        std::vector<int32_t>().swap(cfg_.prediction);
        std::vector<int32_t>().swap(cfg_.unnumbered);
    }
    anchor_ = prompt.back();
    in_think_ = cfg_.think.thinking;
    thought_ = run_n_ = 0;
    run_id_ = -1;
    forced_.clear();
    forced_at_ = 0;
    forced_round_ = false;
    think_stops_.clear();
    if (in_think_ && !cfg_.think.after.empty()) {
        think_stops_.push_back(kThinkEnd);
        think_stops_.insert(think_stops_.end(), cfg_.stop_ids.begin(), cfg_.stop_ids.end());
    }
    // a forced call's name (README "Call names"): from the first round when the prompt ends with the opening, else
    // once ThinkControl's `after` (the opening) has been written
    names_ = cfg_.names && !cfg_.names->empty() ? cfg_.names.get() : nullptr;
    name_ = names_ && cfg_.names_now ? 0 : kNameOff;
    name_armed_ = false;
    allow_.clear();
    // structured output (README "Grammar masks"): its State and where it starts; a forced call's name is not used beside it
    gram_ = Gram::off;
    gstate_.reset();
    think_seen_ = gplan_ = garmed_ = false;
    gwalk_ = gextra_ = gmasked_ = 0;
    gstop_done_ = -1;
    gram_us_ = 0, gram_rows_ = gram_bit_rows_ = 0;
    if (cfg_.grammar) {
        if (!core_.masks()) {
            if (error) *error = "structured output needs the stage-2 head (masked rows)";
            return false;
        }
        if (cfg_.grammar_start == GrammarStart::on_trigger && (cfg_.grammar_trigger < 0 || cfg_.grammar_trigger >= kVocab)) {
            if (error) *error = "structured output: the grammar's trigger id is out of range";
            return false;
        }
        if (names_) std::fprintf(stderr, "engine: slot %d: a request with a grammar and call names: the names are not used\n", slot_);
        names_ = nullptr, name_ = kNameOff;
        if (gbits_.empty()) {
            gbits_.resize(static_cast<size_t>(kGramRows) * kMaskWords);
            for (auto& l : glist_) l.reserve(kMaxMaskIds);
        }
        // without an open thinking (or with it already closed in the prompt) the answer starts right after the prompt;
        // inside the thinking an on_trigger grammar's trigger is text (as the reply parser reads it): it arms where the
        // answer starts, as after_think does
        const bool thinks = cfg_.think.thinking || cfg_.grammar_think;
        switch (cfg_.grammar_start) {
        case GrammarStart::now: gram_ = Gram::on; break;
        case GrammarStart::after_think: gram_ = thinks ? Gram::wait : Gram::on; break;
        case GrammarStart::on_trigger: gram_ = thinks ? Gram::wait : Gram::idle; break;
        }
        if (gram_ == Gram::on) gstate_ = cfg_.grammar->start();
    }
    return true;
}

bool Generator::start(std::span<const int32_t> prompt, const GenConfig& cfg, const std::function<bool(int)>& progress,
                      std::string* error) {
    if (!begin(prompt, cfg, error)) return false;
    if (!core_.reset(slot_, error)) return false;
    const int body = static_cast<int>(prompt.size()) - 1;
    if (cfg_.prompt_chunks && core_.prompt_chunk() > 0 && body > kChunkMin) {
        if (!core_.prompt(slot_, prompt.first(static_cast<size_t>(body)), progress, error)) return false;
        return true;
    }
    WindowOut wo[1];
    for (int i = 0; i < body;) {
        const int n = std::min(cfg_.prompt_window, body - i);
        const WindowIn wi{slot_, prompt.subspan(static_cast<size_t>(i), static_cast<size_t>(n))};
        if (!core_.window(std::span(&wi, 1), Mode::prompt, wo, error)) return false;
        i += n;
        if (progress && !progress(i)) {
            if (error) error->clear();
            return false;
        }
    }
    return true;
}

Generator::Proposal Generator::propose(int max_rows, const RoundCost* cost_in) {
    Proposal p;
    const RoundCost& cost = cost_in ? *cost_in : cost_;
    const int pos0 = core_.position(slot_);
    trace_ = SourceTrace{};
    trace_.pos0 = pos0;
    // tokens this round may emit: max_tokens and the context end (the last emitted token sits at n_ctx - 1)
    int budget = cfg_.n_ctx - 1 - pos0;
    if (cfg_.max_tokens > 0) budget = std::min(budget, cfg_.max_tokens - generated_);
    p.budget = std::max(0, budget);
    match_ = PromptLookup::Match{};
    plan_edit_ = plan_edit_class_ = false;
    if (budget <= 0) return p;
    if (forced_pending() > 0) {   // ThinkControl: the engine's own ids go in as forced rows, no drafts
        p.forced = std::max(0, std::min({forced_pending(), kMaxWindow - 1, max_rows - 1, budget - 1}));
        p.drafter = dflash_ && p.forced == forced_pending();
        return p;
    }
    budget = std::min(budget, think_cap());   // inside the thinking the round ends where the engine may take over
    const int max_drafts = std::max(0, std::min({cfg_.max_window - 1, budget - 1, max_rows - 1}));
    const bool sampled = cfg_.sampling.temperature > 0.0f;
    // design A13: each source's best number of drafts and its expected tokens per ms; the higher one wins
    double v_flash = 0, v_look = 0;
    int d_flash = 0, d_look = 0;
    int l_flash = 0;
    if (dflash_ && have_drafts_) {
        const std::span<const float> q(drafts_q_, static_cast<size_t>(std::min(max_drafts, kDraftCount)));
        // the tree only for sampled requests: greedy (code) rarely takes a leaf under stage 2 (m5 -2 %)
        const bool tree = tree_ == 2 || (tree_ == 1 && sampled);
        const int max_leaves = tree && have_alt_ && budget >= 2 ? kMaxLeaves : 0;
        if (rs_) {   // a stopping rule: offering draft j must not depend on d_j (policy.h stop_dflash)
            double sel = 0;
            d_flash = stop_dflash(calib_, cost, sampled, q, max_drafts, true, &sel, &v_flash);
            // leaves after the drafts: they may depend on d_1, so they stay out of v_flash (the source choice)
            const int max_rows_t = std::min(cfg_.max_window, max_rows);
            if (d_flash >= 1 && max_leaves)
                l_flash = tree_ == 2 ? std::clamp(max_rows_t - 1 - d_flash, 0, max_leaves)
                                     : best_leaves(alt_cal_, cost, sampled, sel * cost.ms(1 + d_flash, true), 1 + d_flash,
                                                   std::span<const float>(alt_q_, kMaxLeaves), max_leaves, max_rows_t, true);
        } else if (max_leaves && tree_ == 2 && max_drafts >= 1) {   // tests: the drafts of the plain rule plus both leaves
            d_flash = std::max(1, best_dflash(calib_, cost, sampled, q, max_drafts, true, &v_flash));
            l_flash = std::clamp(std::min(cfg_.max_window, max_rows) - 1 - d_flash, 0, max_leaves);
        } else if (max_leaves) {
            d_flash = best_tree(calib_, alt_cal_, cost, sampled, q, std::span<const float>(alt_q_, kMaxLeaves),
                                std::min(cfg_.max_window, max_rows), max_leaves, true, &l_flash, &v_flash);
        } else {
            d_flash = best_dflash(calib_, cost, sampled, q, max_drafts, true, &v_flash);
        }
    }
    // wide copy rounds: lookup drafts may fill up to the wide rows (not when the request itself narrowed its rounds,
    // nor while a forced call's name or a grammar's rows are written: masked rows need a window of at most kMaxWindow
    // rows)
    const bool wide = wide_ > 0 && cfg_.wide && max_rows > kMaxWindow && cfg_.max_window >= kMaxWindow && name_ < 0 &&
                      gram_ != Gram::on;
    const int max_look = wide ? std::max(0, std::min({std::min(max_rows, wide_) - 1, budget - 1})) : max_drafts;
    const bool confirmed = wide && confirmed_;
    if (cfg_.draft) {
        match_ = lookup_.find();
        const int want = std::max(max_drafts, max_look);   // the most drafts this round can take
        // the copy corpus (corpus.h): an earlier request's text, when it matches longer than this request's own
        if (corpus_ && match_.length < PromptLookup::kMaxMatch && want > 0) {
            const int len = corpus_->find(lookup_.tokens(), want, &lookup_.built());
            if (len >= kCorpusMinMatch && len > match_.length && !lookup_.built().empty()) {
                match_ = PromptLookup::Match{};
                match_.length = len, match_.avail = static_cast<int>(lookup_.built().size());
                match_.built = match_.corpus = true;
            }
        }
        // edit copy (edit_copy.h): the learnt replacements in the proposal, the source followed across the last edit
        if (edit_on_) match_ = edit_.propose(lookup_, match_, want);
        plan_edit_ = edit_on_;
        plan_edit_class_ = edit_on_ && edit_.edit_class();
        // Only a confirmed copy may grow past 32 rows (README "Wide round policy"); the plain 16+ class once did too
        // (master 0a02a0a: right after an edit its learnt ~0.99 sent a 128-row round that kept 1-20 tokens).
        d_look = policy_.drafts(match_.length, std::min(match_.avail, max_drafts), cost, dflash_, &v_look, confirmed,
                                plan_edit_class_);
    }
    trace_.d_flash = d_flash, trace_.d_look = d_look, trace_.v_flash = v_flash, trace_.v_look = v_look;
    // (rs: v_flash is judged from q_1 alone, so the choice does not depend on d_1)
    if (d_flash > 0 && (d_look == 0 || v_flash >= v_look)) p.source = kSourceDflash, p.drafts = d_flash, p.leaves = l_flash;
    else if (d_look > 0) p.source = kSourceLookup, p.drafts = d_look;
    // the drafter block runs unless a long, reliable lookup copy makes its drafts unlikely to be wanted next round
    auto skip_drafter = [&] {
        return p.source == kSourceLookup && p.drafts + 1 >= kSkipDrafterRows &&
               policy_.acceptance(match_.length, confirmed, plan_edit_class_) >= kSkipDrafterAcceptance;
    };
    p.drafter = dflash_ && !skip_drafter();
    // A confirmed copy that the 32-row rule takes with a full window: 64 or 128 rows when the copy's expected length
    // (CopyRuns: the age of this run, the runs this request has finished) saves time against 32-row rounds at the
    // learnt round costs.
    if (confirmed && p.source == kSourceLookup && p.drafts >= std::min(match_.avail, max_drafts) &&
        p.drafts >= kConfirmDrafts) {
        const int d_max = std::min(match_.avail, max_look);
        const int w = wide_rows(runs_, run_age_, d_max, std::min(max_rows, wide_), cost, p.drafter);
        if (w > kMaxWindow) {
            p.drafts = std::min(d_max, w - 1);
            p.drafter = dflash_ && !skip_drafter();
        }
    }
    p.confirmed = confirmed && p.source == kSourceLookup;
    stat_dstar_ = -1;
    if (p.source == kSourceDflash && core_.expert_stats() && !rs_) {   // measurement: offer every draft, log the rule's
        stat_dstar_ = p.drafts, p.drafts = std::min(max_drafts, kDraftCount), p.leaves = 0;
    }
    double c = 1.0;
    if (p.source == kSourceDflash) {
        for (int j = 0; j < p.drafts; ++j) c *= calib_.survival(sampled, drafts_q_[j]), p.chance[j] = c;
        for (int k = 0; k < kMaxLeaves && have_alt_ && (tree_ == 2 || (tree_ == 1 && sampled)); ++k) p.leaf_chance[k] = alt_cal_.chance(sampled, k, alt_q_[k]);
        p.leaves_always = tree_ == 2 && have_alt_;
    }
    else if (p.source == kSourceLookup) {
        const double a = policy_.acceptance(match_.length, confirmed, plan_edit_class_);
        for (int j = 0; j < p.drafts; ++j) c *= a, p.chance[j] = c;
    }
    return p;
}

WindowIn Generator::plan(const Proposal& p, int drafts, int leaves) {
    plan_ = p;
    plan_drafts_ = std::clamp(drafts, 0, p.drafts);
    plan_leaves_ = 0;
    plan_confirmed_ = p.confirmed;
    plan_alt_ = have_drafts_ && have_alt_;
    rows_.assign(1, anchor_);
    forced_round_ = forced_pending() > 0;
    if (forced_round_) {   // ThinkControl: forced rows, every row kept (Core force_keep)
        plan_drafts_ = 0;
        const auto f = static_cast<ptrdiff_t>(std::clamp(p.forced, 0, forced_pending()));
        const auto at = forced_.begin() + static_cast<ptrdiff_t>(forced_at_);
        rows_.insert(rows_.end(), at, at + f);
        plan_.drafter = p.drafter && f == forced_pending();
    } else if (p.source == kSourceDflash) {
        rows_.insert(rows_.end(), drafts_, drafts_ + plan_drafts_);
        if (plan_drafts_ >= 1 && have_alt_)   // the tree: leaves beside the first draft
            plan_leaves_ = std::clamp(leaves < 0 ? p.leaves : leaves, 0, kMaxLeaves);
        // two leaves only if they differ (the selector's candidates are distinct ids; checked anyway)
        if (plan_leaves_ == 2 && alt_[1] == alt_[0]) plan_leaves_ = 1;
        for (int k = 0; k < plan_leaves_; ++k)
            if (alt_[k] < 0 || alt_[k] >= kVocab || alt_[k] == drafts_[0]) plan_leaves_ = k;
    }
    else if (p.source == kSourceLookup) {
        const std::span<const int32_t> from = lookup_.proposal(match_);
        rows_.insert(rows_.end(), from.begin(), from.begin() + plan_drafts_);
    }
    allow_.clear();
    gplan_ = garmed_ = false;
    gwalk_ = gextra_ = gmasked_ = 0;
    gstop_done_ = -1;
    if (gram_ != Gram::off) gram_plan();   // the grammar's masks; may end the window early (README "Grammar masks")
    dp_ = cfg_.sampling;
    dp_.budget = std::min(p.budget, think_cap());
    dp_.stop_ids = in_think_ && !think_stops_.empty() ? std::span<const int32_t>(think_stops_) : cfg_.stop_ids;
    if (gram_ != Gram::off) dp_.stop_ids = gram_stops(dp_.stop_ids);
    WindowIn wi{slot_, rows_, &dp_};
    wi.draft = plan_.drafter;
    if (rs_) {   // the drafter draws this slot's drafts from q; DFlash drafts of such a block are accepted by the rule
        wi.spec = kSpecDraw;
        if (!forced_round_ && p.source == kSourceDflash && plan_drafts_ > 0) wi.spec |= kSpecAccept;
    }
    wi.leaves = std::span<const int32_t>(alt_, static_cast<size_t>(plan_leaves_));
    if (forced_round_) wi.force_keep = static_cast<int>(rows_.size());
    // A forced call's name (README "Call names"). Row j's choice follows d_1..d_j, so its list is the state after them;
    // rows past the name's end or past a draft that leaves the names get none: a draft outside its row's list is never
    // kept (the row's choice, every rule's, is a listed id), so nothing after it is emitted. Drafts are not cut there:
    // that would make the drafts offered depend on d_j, which the rs rule must not see. Leaves follow row 0.
    if (names_ && name_ >= 0 && !forced_round_) {
        allow_.resize(rows_.size() + static_cast<size_t>(plan_leaves_));
        int s = name_;
        allow_[0].ids = names_->allowed(s);
        for (size_t j = 1; j < rows_.size() && s >= 0; ++j)
            if ((s = names_->next(s, rows_[j])) >= 0) allow_[j].ids = names_->allowed(s);
        for (int k = 0; k < plan_leaves_; ++k)
            if (const int32_t sl = names_->next(name_, alt_[k]); sl >= 0)
                allow_[rows_.size() + static_cast<size_t>(k)].ids = names_->allowed(sl);
    } else if (names_ && name_armed_ && forced_round_ && static_cast<int>(rows_.size()) - 1 == forced_pending()) {
        allow_.resize(rows_.size());   // the round writes the rest of the opening: its last row chooses the name's start
        allow_.back().ids = names_->allowed(0);
    }
    if (!allow_.empty()) wi.allow = allow_;
    return wi;
}

bool Generator::round(bool want_info, Round* out, std::string* error) {
    *out = Round{};
    const Proposal p = propose(wide_ > 0 ? wide_ : kMaxWindow, nullptr);
    if (p.budget <= 0) {
        if (error) *error = "nothing left to generate (max_tokens or context)";
        return false;
    }
    WindowIn wi = plan(p, p.drafts);
    wi.full_head = want_info;
    WindowOut wo[1];
    const auto t0 = std::chrono::steady_clock::now();
    if (!core_.window(std::span(&wi, 1), Mode::decode, wo, error)) return false;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return finish(wo[0], 0, ms, true, want_info, out, error);   // the leaves' rows follow the chain's
}

bool Generator::finish(const WindowOut& o, int row0, double ms, bool observe, bool want_info, Round* out,
                       std::string* error) {
    *out = Round{};
    out->ms = ms;
    const int d = plan_drafts_;
    const int source = d > 0 ? plan_.source : kSourceNone;
    const bool sampled = cfg_.sampling.temperature > 0.0f;
    const int W = static_cast<int>(rows_.size());
    if (forced_round_) {
        // every row kept, nothing emitted by the device: the forced ids, then the model's choice after the last one
        if (o.keep != W) {
            if (error) *error = "a forced round did not keep its rows";
            return false;
        }
        out->tokens.assign(rows_.begin() + 1, rows_.end());
        out->forced.assign(static_cast<size_t>(W - 1), 1);
        if (want_info) out->info.assign(static_cast<size_t>(W - 1), StepResult{});
        forced_at_ += static_cast<size_t>(W - 1);
        if (forced_pending() > 0) {
            take_forced(out, want_info);   // more to come: the model's choice gives way to the next forced id
        } else {
            const int32_t t = o.choice[W - 1];
            out->tokens.push_back(t);
            out->forced.push_back(0);
            if (name_armed_) {   // the opening is written; t is the name's first token (its row was masked)
                name_armed_ = false;
                name_ = 0;
                feed_name(std::span(&t, 1));
            }
            if (want_info) {
                out->info.emplace_back();
                if (!core_.row_result(row0 + W - 1, &out->info.back(), error)) return false;
            }
            if (t == kEndOfTurn || t == kEndOfText || std::find(cfg_.stop_ids.begin(), cfg_.stop_ids.end(), t) != cfg_.stop_ids.end())
                out->finish = kFinishStop;
        }
    } else {
        if (o.emitted < 1 || o.keep != o.emitted) {
            if (error) *error = "the round emitted nothing";
            return false;
        }
        int e = o.emitted;
        out->finish = o.finish;
        // stop ids beyond the first kMaxStopIds: cut on the host (the state has committed past the cut, like a stop
        // string)
        const std::span<const int32_t> stops = dp_.stop_ids;
        if (stops.size() > static_cast<size_t>(kMaxStopIds))
            for (int j = 0; j < e; ++j)
                if (std::find(stops.begin() + kMaxStopIds, stops.end(), o.token[j]) != stops.end()) {
                    e = j + 1;
                    out->finish = kFinishStop;
                    break;
                }
        out->tokens.assign(o.token, o.token + e);
        if (name_ >= 0) feed_name(out->tokens);
        if (want_info) {
            out->info.resize(static_cast<size_t>(e));
            for (int j = 0; j < e; ++j) {   // a kept leaf's row sits after the chain's rows
                const int row = j == 1 && o.taken ? row0 + W + o.taken - 1 : row0 + j;
                if (!core_.row_result(row, &out->info[static_cast<size_t>(j)], error)) return false;
            }
        }
        if (out->finish == kFinishLength && e < plan_.budget) out->finish = kFinishNone;   // the thinking's cap
        if (in_think_) think_tokens(out, want_info);
    }
    if (gram_ != Gram::off) gram_finish(out);   // README "Grammar masks": the State follows the delivered tokens
    const int e = static_cast<int>(out->tokens.size());
    if (out->finish == kFinishNone && e >= plan_.budget) out->finish = kFinishLength;
    out->rows = W + plan_leaves_;
    out->drafts = d;
    out->leaves = plan_leaves_;
    out->taken = o.taken;
    out->accepted = forced_round_ ? 0 : o.keep - 1;
    out->match = match_.length;
    out->source = source;
    out->drafter = plan_.drafter;
    const bool rejected = o.finish == kFinishNone && out->accepted < d;
    write_source_trace(*out);
    if (observe) cost_.observe(out->rows, plan_.drafter, out->ms);
    if (const int32_t* xs = core_.expert_stats(); xs && stat_dstar_ >= 0 && source == kSourceDflash && row0 == 0) {
        static FILE* f = [] { return std::fopen(std::getenv("NIBBLER_TRIM_STATS"), "a"); }();
        if (f) {   // R dstar drafts accepted ms | c_1..c_d | q_1..q_d | per row, per layer 8 experts
            std::fprintf(f, "R %d %d %d %.4f |", stat_dstar_, d, o.taken ? 0 : out->accepted, out->ms);
            double c = 1.0;
            for (int j = 0; j < d; ++j) c *= calib_.survival(sampled, drafts_q_[j]), std::fprintf(f, " %.4f", c);
            std::fprintf(f, " |");
            for (int j = 0; j < d; ++j) std::fprintf(f, " %.4f", drafts_q_[j]);
            std::fprintf(f, " |");
            for (int r = 0; r < W; ++r)
                for (int l = 0; l < 40; ++l)
                    for (int k = 0; k < 8; ++k) std::fprintf(f, " %d", xs[(l * 32 + r) * 8 + k]);
            std::fprintf(f, "\n");
            std::fflush(f);
        }
    }
    if (source == kSourceLookup)
        policy_.update(match_.length, d, out->accepted, rejected, plan_confirmed_, plan_edit_class_);
    else if (!forced_round_ && out->forced.empty() && match_.length >= kPassiveMatch && match_.avail > 0) {
        // A DFlash round beside a long lookup match: what the lookup proposed is checked against what the round wrote
        // (the target's own tokens: greedy, or drawn from the target's distribution), so the class keeps learning
        // while DFlash wins. Otherwise one refused copy draft can lock a copy of hundreds of tokens into 8-row DFlash
        // rounds: they keep 7 of 7 and win the E/T rule by a few percent, the lookup is never tried again and its
        // class never recovers (the App's C# edit, sampled: 162 rounds where 80 do). Exact: drafts only, and the
        // next round's choice depends on this round's outcome as the calibrations' do.
        policy_.judge(match_.length, lookup_.proposal(match_), out->tokens, plan_edit_class_);
    }
    if (source == kSourceLookup && match_.side && !match_.copy) pred_kept_ += out->accepted;
    if (source == kSourceLookup && plan_edit_ && edit_.carried(d)) edit_kept_ += out->accepted;
    if (source == kSourceLookup && match_.corpus) corpus_kept_ += out->accepted;
    confirmed_ = source == kSourceLookup && d >= kConfirmDrafts && out->accepted == d;
    // the copy run (CopyRuns): its age grows with every full lookup round; a refused draft ends it
    if (confirmed_) run_age_ += e;
    else {
        if (run_age_ > 0 && source == kSourceLookup && rejected) runs_.observe(run_age_ + out->accepted);
        run_age_ = 0;
    }
    if (source == kSourceDflash)   // a kept leaf: the first draft was refused
        calib_.update(sampled, std::span<const float>(drafts_q_, kDraftCount), d, o.taken ? 0 : out->accepted,
                      rejected || o.taken);
    // the alternatives against the draw t_0, every drafted round (rs: only rounds that offered d_1, since there t_0
    // depends on whether d_1 was offered: a leaf's id is drawn only after d_1 was refused)
    if (plan_alt_ && !forced_round_ && o.emitted >= 1 && (!rs_ || (source == kSourceDflash && d >= 1)))
        for (int k = 0; k < kMaxLeaves; ++k) alt_cal_.update(sampled, k, alt_q_[k], o.token[0] == alt_[k]);
    // the drafter block drafted for the device's last choice: useless when a forced id took its place
    have_drafts_ = o.drafted && (out->forced.empty() || !out->forced.back());
    if (have_drafts_) {
        std::copy(o.draft, o.draft + kDraftCount, drafts_);
        std::copy(o.draft_q, o.draft_q + kDraftCount, drafts_q_);
        std::copy(o.alt, o.alt + kDraftAlt, alt_);
        std::copy(o.alt_q, o.alt_q + kDraftAlt, alt_q_);
    }
    have_alt_ = have_drafts_;
    lookup_.push(out->tokens);
    if (edit_on_) edit_.observe(lookup_, source == kSourceLookup, d, out->accepted, rejected, e);
    anchor_ = out->tokens.back();
    generated_ += e;
    ++rounds_;
    ++by_source_[source];
    offered_ += d;
    accepted_ += out->accepted;
    return true;
}

// NIBBLER_SOURCE_TRACE=<file> (measurement, off by default; README "Both draft sources in one round"): one line per
// round with what both draft sources offered for its anchor and what the round emitted, so a replay can tell how often
// the source not taken would have been right (the first emitted token is the target's own choice for row 0 whatever
// the drafts were, and the tokens of the later rounds continue the text). Called before the round's outcome updates
// the drafts, the lookup and the calibrations. Fields, tab-separated:
//   R slot pos sampled rs forced source drafts leaves taken accepted finish ms rows drafter d_flash v_flash d_look
//   v_look match avail look_acc c_1 E T(rows) T(rows + 1) | tokens | D_1..D_7 | q_1..q_7 | alt_0 alt_1 | altq_0
//   altq_1 | L_1..L_32 (the lookup's proposal, at most 32)
// A request starts with "B slot prompt_tokens sampled rs".
void Generator::write_source_trace(const Round& out) {
    static FILE* f = [] {
        const char* e = std::getenv("NIBBLER_SOURCE_TRACE");
        return e && *e ? std::fopen(e, "a") : nullptr;
    }();
    if (!f) return;
    const bool sampled = cfg_.sampling.temperature > 0.0f;
    if (rounds_ == 0) std::fprintf(f, "B\t%d\t%d\t%d\t%d\n", slot_, trace_.pos0 + 1, sampled ? 1 : 0, rs_ ? 1 : 0);
    const int W = static_cast<int>(rows_.size()) + plan_leaves_;
    double E = 1.0;
    for (int j = 0; j < plan_drafts_; ++j) E += plan_.chance[j];
    for (int k = 0; k < plan_leaves_; ++k) E += plan_.leaf_chance[k];
    const bool hd = have_drafts_ && !forced_round_;
    const double c1 = hd ? calib_.survival(sampled, drafts_q_[0]) : 0.0;
    const double la = match_.length > 0 ? policy_.acceptance(match_.length, plan_confirmed_) : 0.0;
    std::fprintf(f,
                 "R\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.3f\t%d\t%d\t"
                 "%d\t%.5f\t%d\t%.5f\t%d\t%d\t%.4f\t%.4f\t%.4f\t%.3f\t%.3f\t",
                 slot_, trace_.pos0, sampled ? 1 : 0, rs_ ? 1 : 0, forced_round_ ? 1 : 0, out.source, out.drafts,
                 out.leaves, out.taken, out.accepted, out.finish, out.ms, W, plan_.drafter ? 1 : 0, trace_.d_flash,
                 trace_.v_flash, trace_.d_look, trace_.v_look, match_.length, match_.avail, la, c1, E,
                 cost_.ms(W, plan_.drafter), cost_.ms(W + 1, plan_.drafter));
    auto ids = [&](const int32_t* v, int n) {
        for (int j = 0; j < n; ++j) std::fprintf(f, j ? ",%d" : "%d", v[j]);
        std::fputc('\t', f);
    };
    auto shares = [&](const float* v, int n) {
        for (int j = 0; j < n; ++j) std::fprintf(f, j ? ",%.4f" : "%.4f", static_cast<double>(v[j]));
        std::fputc('\t', f);
    };
    ids(out.tokens.data(), static_cast<int>(out.tokens.size()));
    ids(drafts_, hd ? kDraftCount : 0);
    shares(drafts_q_, hd ? kDraftCount : 0);
    ids(alt_, hd ? kMaxLeaves : 0);
    shares(alt_q_, hd ? kMaxLeaves : 0);
    const std::span<const int32_t> lp =
        match_.length > 0 && !forced_round_ ? lookup_.proposal(match_) : std::span<const int32_t>();
    ids(lp.data(), std::min(static_cast<int>(lp.size()), 32));
    std::fputc('\n', f);
    if (out.finish != kFinishNone) std::fflush(f);
}

// ThinkControl (M8): tokens per round inside the thinking at most, so a wrap-up or close lands right after the token
// that calls for it (the budget's last thinking token, or the loop's limit if the run goes on).
int Generator::think_cap() const {
    if (!in_think_) return INT_MAX;
    int cap = INT_MAX;
    if (cfg_.think.budget > 0) cap = std::max(1, cfg_.think.budget - thought_);
    if (cfg_.think.loop_tokens > 0) cap = std::min(cap, std::max(1, cfg_.think.loop_tokens - run_n_));
    return cap;
}

// b is always ThinkControl's `after`: with GenConfig::names it is the forced call's opening, so the name follows it.
void Generator::force(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    if (forced_at_ >= forced_.size()) forced_.clear(), forced_at_ = 0;
    forced_.insert(forced_.end(), a.begin(), a.end());
    forced_.insert(forced_.end(), b.begin(), b.end());
    if (names_ && !b.empty()) name_armed_ = true;
}

// Delivers the next forced id in place of the model's last choice (which is not delivered and not yet committed: it
// would have been the next round's anchor, so the forced id becomes that anchor).
void Generator::take_forced(Round* out, bool want_info) {
    if (out->forced.empty()) out->forced.assign(out->tokens.size(), 0);
    out->tokens.push_back(forced_[forced_at_++]);
    out->forced.push_back(1);
    if (want_info) out->info.emplace_back();
    if (name_armed_ && forced_pending() == 0) name_armed_ = false, name_ = 0;   // the opening is the next anchor
}

// The name tokens a round emitted, through the automaton until the name is complete.
void Generator::feed_name(std::span<const int32_t> tokens) {
    for (const int32_t t : tokens) {
        const int32_t nx = names_->next(name_, t);
        if (nx >= 0) {
            name_ = nx;
            continue;
        }
        if (nx == chat::CallNames::kDead)   // every row that may emit a name token was masked: a broken invariant
            std::fprintf(stderr, "engine: slot %d: a forced call's name left the offered names (token %d)\n", slot_, t);
        name_ = kNameOff;
        return;
    }
}

// The model's tokens of a round that began inside the thinking. The round's cap and the device stop at </think>
// (when `after` follows it) leave every trigger on the round's last token.
void Generator::think_tokens(Round* out, bool want_info) {
    const ThinkConfig& t = cfg_.think;
    std::vector<int32_t>& tok = out->tokens;
    const bool end_token = out->finish == kFinishStop && !t.close.empty() && (tok.back() == kEndOfTurn || tok.back() == kEndOfText);
    const size_t n = tok.size() - (end_token ? 1 : 0);
    for (size_t j = 0; j < n && in_think_; ++j) {
        const int32_t id = tok[j];
        if (id == kThinkEnd) {
            in_think_ = false;
            force({}, t.after);
            if (out->finish == kFinishStop && j + 1 == tok.size() &&
                std::find(cfg_.stop_ids.begin(), cfg_.stop_ids.end(), kThinkEnd) == cfg_.stop_ids.end())
                out->finish = kFinishNone;   // our own stop at </think>, for `after`
            break;
        }
        ++thought_;
        run_n_ = id == run_id_ ? run_n_ + 1 : 1;
        run_id_ = id;
        if (t.budget > 0 && thought_ >= t.budget) in_think_ = false, force(t.wrap, t.after);
        else if (t.loop_tokens > 0 && run_n_ >= t.loop_tokens) in_think_ = false, force(t.close, t.after);
    }
    if (end_token && in_think_) {   // the turn ended inside the thinking: `close` instead, and the model goes on
        tok.pop_back();
        if (want_info) out->info.pop_back();
        in_think_ = false;
        force(t.close, t.after);
        out->finish = kFinishNone;
        take_forced(out, want_info);
    }
}

// ---------------------------------------------------------------------------------------------- structured output
// README "Grammar masks". gstate_ has accepted every token delivered since the grammar started, the anchor included, so
// row 0's allowed ids are its fill(); row j's are the fill() after the drafts d_1..d_j, which the plan accepts and
// finish() takes back as far as the round did not keep them.

// Buffer b's mask from the State as it stands: a list of at most kMaxMaskIds ids, or a bitmask. False: it allows
// nothing (a State does so only once done()).
bool Generator::gram_fill(int b) {
    std::vector<int32_t>& l = glist_[b];
    uint32_t* bits = gbits_.data() + static_cast<size_t>(b) * kMaskWords;
    const int n = gstate_->fill(std::span<uint32_t>(bits, static_cast<size_t>(kMaskWords)), l, kMaxMaskIds);
    gmask_[b] = RowMask{};
    if (n > 0 && n <= kMaxMaskIds && static_cast<size_t>(n) <= l.size()) gmask_[b].ids = std::span<const int32_t>(l.data(), static_cast<size_t>(n));
    else if (n < 0) gmask_[b].bits = bits;
    else return false;
    return true;
}

// The round's masks (plan, after the rows are chosen). The window ends at the first draft past which the masks cannot
// follow: one the State refuses, one that completes a now / after_think grammar (nothing is allowed after it), and,
// outside an on_trigger grammar's part, the trigger (the rows after it would need a new State). A slot whose drafts
// the match rule judges drops that draft: its row's choice, greedy or drawn from the target by position, is the same
// with or without the draft, so the output is too. A slot whose DFlash drafts the rs rule accepts keeps a refused or
// completing draft as its last row (a trigger stays in the window: the device stops there), so the rule tests it as the
// uncut window would: p of the row before is 0 at a refused draft, which the rule therefore refuses surely, drawing
// the same residual; a completing draft becomes a stop id of the round (gstop_done_). Cutting before such a draft
// would make the rs rule's drafts depend on their own values, which it must not see.
void Generator::gram_plan() {
    const auto t0 = Clock::now();
    const size_t W = rows_.size();
    const bool trig = cfg_.grammar_start == GrammarStart::on_trigger;
    int nb = 0;
    if (forced_round_) {
        // ThinkControl's ids (every row kept): fed while the grammar is on; the model's choice after the last row is
        // delivered only when the queue ends in this round, and then that row is masked
        const bool last = static_cast<int>(W) - 1 == forced_pending();
        if (gram_ == Gram::on) {
            gplan_ = true;
            bool open = true;
            for (size_t j = 1; j < W && open; ++j) {
                if (!gstate_->accept(rows_[j])) {
                    gstate_->rollback(gwalk_);
                    gwalk_ = 0;
                    gram_drop("a forced id is outside the grammar", rows_[j]);
                    gram_us_ += us_since(t0);
                    return;
                }
                ++gwalk_;
                open = !gstate_->done();
            }
            if (open && last && gram_fill(kMaxWindow - 1)) nb = 1;
        } else if (gram_ == Gram::wait && !trig && thinking_over() && last) {
            gstate_ = cfg_.grammar->start();   // the answer starts with this round's last choice
            garmed_ = true;
            if (gram_fill(kMaxWindow - 1)) nb = 1;
        }
        if (nb) {
            allow_.assign(W, RowMask{});
            allow_.back() = gmask_[kMaxWindow - 1];
        }
    } else {
        const bool keep = rs_ && plan_.source == kSourceDflash && plan_drafts_ > 0;   // the rs rule accepts these drafts
        size_t cut = W;
        if (gram_ == Gram::on) {
            gplan_ = true;
            for (size_t j = 0; j < W; ++j) gmask_[j] = RowMask{};   // rows the walk does not reach stay free
            for (int k = 0; k < kMaxLeaves; ++k) gmask_[kMaxWindow + k] = RowMask{};
            if (!gram_fill(0)) {
                gram_drop("the grammar allows nothing and is not done", -1);
                gram_us_ += us_since(t0);
                return;
            }
            // leaves (children of row 0): a prefix of alt_ the State accepts and that leaves something allowed (an
            // on_trigger grammar's part may end with a leaf: its row is free); a refused leaf could never be taken
            int nl = 0;
            for (; nl < plan_leaves_; ++nl) {
                if (!gstate_->accept(alt_[nl])) break;
                const bool ok = gstate_->done() ? trig : gram_fill(kMaxWindow + nl);
                gstate_->rollback(1);
                if (!ok) break;
            }
            plan_leaves_ = nl;
            bool free_rest = false;   // on_trigger: the grammar's part ended inside the window; the rows after are free
            for (size_t j = 1; j < W; ++j) {
                const int32_t d = rows_[j];
                if (free_rest) {
                    if (d == cfg_.grammar_trigger && !keep) {
                        cut = j;
                        break;
                    }
                    continue;
                }
                if (!gstate_->accept(d)) {
                    cut = keep ? j + 1 : j;
                    break;
                }
                ++gwalk_;
                if (gstate_->done()) {
                    if (trig) {
                        free_rest = true;
                        continue;
                    }
                    if (keep) {
                        cut = j + 1, gstop_done_ = d;
                    } else {
                        gstate_->rollback(1), --gwalk_;
                        cut = j;
                    }
                    break;
                }
                if (!gram_fill(static_cast<int>(j))) {   // not done, yet nothing allowed: a broken grammar
                    gstate_->rollback(gwalk_);
                    gwalk_ = 0, gplan_ = false;
                    gram_drop("the grammar allows nothing and is not done", d);
                    gram_us_ += us_since(t0);
                    return;
                }
            }
        } else if (gram_ == Gram::idle && !keep) {
            for (size_t j = 1; j < W; ++j)
                if (rows_[j] == cfg_.grammar_trigger) {
                    cut = j;
                    break;
                }
        }
        if (cut < W) {
            rows_.resize(cut);
            plan_drafts_ = static_cast<int>(cut) - 1;
            if (plan_drafts_ < 1) plan_leaves_ = 0;
        }
        if (gplan_) {
            const size_t n = rows_.size();
            allow_.resize(n + static_cast<size_t>(plan_leaves_));
            for (size_t j = 0; j < n; ++j) allow_[j] = gmask_[j];
            for (int k = 0; k < plan_leaves_; ++k) allow_[n + static_cast<size_t>(k)] = gmask_[kMaxWindow + k];
            for (const RowMask& m : allow_) nb += !m.empty();
        }
    }
    gmasked_ = nb;
    gram_rows_ += nb;
    for (const RowMask& m : allow_) gram_bit_rows_ += m.bits != nullptr;
    if (nb == 0) allow_.clear();
    gram_us_ += us_since(t0);
}

// The round's stop ids with the grammar's own first: an armed on_trigger grammar's trigger (the rows after it need the
// grammar), </think> while the grammar waits for the thinking's end, a completing rs draft (gram_plan). The device
// takes the first kMaxStopIds, so these are always among them.
std::span<const int32_t> Generator::gram_stops(std::span<const int32_t> base) {
    int32_t extra[3];
    int n = 0;
    if (cfg_.grammar_start == GrammarStart::on_trigger && gram_ != Gram::wait) extra[n++] = cfg_.grammar_trigger;
    if (gram_ == Gram::wait && !thinking_over() && (base.empty() || base[0] != kThinkEnd)) extra[n++] = kThinkEnd;
    if (gstop_done_ >= 0) extra[n++] = gstop_done_;
    gextra_ = n;
    if (n == 0) return base;
    gstops_.assign(extra, extra + n);
    gstops_.insert(gstops_.end(), base.begin(), base.end());
    return gstops_;
}

// After the round: the plan's walk taken back to what the round kept, then every delivered token through the State (or
// the trigger and </think> watched for), so the State matches the text exactly.
void Generator::gram_finish(Round* out) {
    const auto t0 = Clock::now();
    std::vector<int32_t>& tok = out->tokens;
    out->masked = gmasked_;
    // the device stopped at an id only the grammar asked for: not the end of the request
    if (!forced_round_ && gextra_ > 0 && out->finish == kFinishStop && !tok.empty()) {
        const int32_t last = tok.back();
        const bool own = std::find(gstops_.begin(), gstops_.begin() + gextra_, last) != gstops_.begin() + gextra_;
        const bool real = last == kEndOfTurn || last == kEndOfText ||
                          std::find(cfg_.stop_ids.begin(), cfg_.stop_ids.end(), last) != cfg_.stop_ids.end();
        if (own && !real) out->finish = kFinishNone;
    }
    size_t from = 0;
    bool fed = true;
    if (gplan_) {
        size_t common = 0;   // the walk's tokens the round delivered as they were
        while (common < static_cast<size_t>(gwalk_) && common < tok.size() && rows_[1 + common] == tok[common]) ++common;
        gstate_->rollback(gwalk_ - static_cast<int>(common));
        from = common;
        // a walk stops at a completing token, so the State is done only after all of it (the done transition)
        if (common > 0 && common == static_cast<size_t>(gwalk_) && gstate_->done()) {
            fed = gram_done(out);
            if (!fed) tok.resize(common);
        }
    } else if (garmed_) {
        gram_ = Gram::on;   // started for the forced round's last row: the model's choice there is its first token
        from = tok.size() - 1;
    }
    for (size_t i = from; fed && i < tok.size(); ++i)
        if (!gram_step(tok[i], !out->forced.empty() && out->forced[i], out)) {   // a now / after_think grammar is done
            tok.resize(i + 1);
            break;
        }
    if (out->forced.size() > tok.size()) out->forced.resize(tok.size());
    if (out->info.size() > tok.size()) out->info.resize(tok.size());
    if (gram_ == Gram::wait && thinking_over() && forced_pending() == 0) {   // the answer starts with the next token
        if (cfg_.grammar_start == GrammarStart::on_trigger) {
            gram_ = Gram::idle;
        } else {
            gstate_ = cfg_.grammar->start();
            gram_ = Gram::on;
        }
    }
    gplan_ = garmed_ = false;
    gwalk_ = 0;
    gram_us_ += us_since(t0);
}

// One delivered token. False: the request ends here (a now / after_think grammar is complete).
bool Generator::gram_step(int32_t t, bool forced, Round* out) {
    switch (gram_) {
    case Gram::on:
        if (!gstate_->accept(t)) {   // every row that may emit a grammar token is masked: a broken invariant
            gram_drop("a delivered token left the grammar", t);
            return true;
        }
        return gstate_->done() ? gram_done(out) : true;
    case Gram::idle:   // the model's trigger starts a part (a forced one does not: the model did not write it)
        if (t == cfg_.grammar_trigger && !forced) gstate_ = cfg_.grammar->start(), gram_ = Gram::on;
        return true;
    case Gram::wait:   // the thinking's end: </think> (the model's or ThinkControl's), then its forced `after` ids
        if (t == kThinkEnd) {
            think_seen_ = true;
        } else if (think_seen_ && !forced && cfg_.grammar_start == GrammarStart::on_trigger) {
            gram_ = Gram::idle;   // the answer's first token (a forced round's last choice): the trigger counts from here
            return gram_step(t, forced, out);
        }
        return true;
    case Gram::off: break;
    }
    return true;
}

// The State is done(): an on_trigger grammar's part ends (free text until the next trigger); any other grammar ends the
// request (its last terminal is <|im_end|> as a rule; another one still ends it). False: the request ends.
bool Generator::gram_done(Round* out) {
    gstate_.reset();
    if (cfg_.grammar_start == GrammarStart::on_trigger) {
        gram_ = Gram::idle;
        return true;
    }
    gram_ = Gram::off;
    out->finish = kFinishStop;
    return false;
}

void Generator::gram_drop(const char* why, int32_t t) {
    std::fprintf(stderr, "engine: slot %d: structured output: %s (token %d); the rest of the reply is not masked\n", slot_, why, t);
    gram_ = Gram::off;
    gstate_.reset();
    gplan_ = garmed_ = false;
    allow_.clear();
}

}  // namespace fp4::engine
