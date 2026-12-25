// generate.h - one request on one slot of the Core (design A10, A13, A16; M2, M3, M5): the prompt read in chunks (or
// windows of up to 32 rows; every row kept, no head), then decode rounds whose row 0 is the anchor (the newest token,
// not yet run through the model) and whose rows 1.. are drafts: DFlash 2 drafts from the previous round's drafter
// block or prompt-lookup drafts (lookup.h), whichever promises more tokens per millisecond (policy.h). The device
// accepts by token match (A14), so the output never depends on the drafts: drafting changes speed only. Used by the
// Engine and by the tests.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/chat/call_names.h"
#include "src/engine/core.h"
#include "src/grammar/constraint.h"
#include "src/engine/edit_copy.h"
#include "src/engine/lookup.h"

namespace fp4::engine {

class CopyCorpus;

// The ends of the thinking the engine writes itself (src/server/engine_api.h ThinkControl, M8). Inside the thinking
// (from the start when `thinking`, until a </think> 248069 is written): after `budget` thinking tokens `wrap`, after
// `loop_tokens` equal tokens in a row `close`, and `close` in place of an end token (which is not delivered); `after`
// right after every </think> (the model's or our own). These ids go in as forced rows of the next round (every row
// kept, Core force_keep), so the state and the conversation cache hold exactly the delivered ids.
struct ThinkConfig {
    bool thinking = false;
    int budget = 0;                     // > 0: thinking tokens before `wrap`
    int loop_tokens = 0;                // > 0: the repeat limit
    std::vector<int32_t> wrap, close, after;
};

// Where a request's grammar starts (RequestSpec::GrammarSpec::Start, README "Grammar masks").
enum class GrammarStart : uint8_t {
    now,           // right after the prompt; the request ends when the State is done()
    after_think,   // where the answer starts: once the thinking's end and ThinkControl's `after` have been written
    on_trigger,    // right after the model writes the trigger id where the answer starts (inside the thinking the
                   // trigger is text); done(): free again until the next trigger
};

struct GenConfig {
    DecodeParams sampling;              // temperature .. seed; budget and stop_ids are set per round
    std::vector<int32_t> stop_ids;      // besides the two end tokens
    int max_tokens = 0;                 // <= 0: until the context ends
    int n_ctx = 0;                      // context limit, <= core max_context (0: core max_context)
    bool draft = true;                  // prompt-lookup drafts
    bool dflash = true;                 // DFlash 2 drafts (when the core has the drafter); both false: one row
    int max_window = kMaxWindow;        // rows per decode round, 1..32
    bool wide = true;                   // wide copy rounds (core.h kMaxWide) when the core has them and max_window is 32
    int prompt_window = kMaxWindow;     // rows per prompt window, 1..32 (prompts the chunk path does not take)
    bool prompt_chunks = true;          // read prompts through the chunk path (design A16) when the core has it
    ThinkConfig think;                  // M8: the thinking's ends (off unless think.thinking)
    int tree = -1;                      // the draft tree (README "Draft tree"): leaves beside the first DFlash draft.
                                        // 0 off, 1 for sampled requests when the A13 rule says they pay, 2 always both
                                        // (tests); -1: 1
    int spec = -1;                      // acceptance of sampled requests' DFlash drafts (design A14): 0 sample-and-match
                                        // (output independent of drafting), 1 speculative sampling ("rs": drafts drawn
                                        // from the drafter's q); -1: from NIBBLER_SPEC (match, rs), else 0. The server (engine.cpp) sets 1.
                                        // Greedy requests are the same in both
    std::vector<int32_t> prediction;    // RequestSpec::prediction: a side text for the lookup drafts (lookup.h
                                        // set_side), right after the prompt; empty: none
    std::vector<int32_t> unnumbered;    // RequestSpec::unnumbered: the lookup's copies (lookup.h set_side), pieces
                                        // separated by PromptLookup::kPieceEnd; empty: none
    int edit_copy = -1;                 // edit copy (edit_copy.h, docs/LEVERS.md 44): replacements the model made while
                                        // copying are carried into later lookup drafts. 1 on, 0 off, -1: off when
                                        // NIBBLER_EDIT_COPY=0, else on (drafts only: the same tokens either way)
    const CopyCorpus* corpus = nullptr; // the cross-request copy corpus (corpus.h, docs/LEVERS.md 12): lookup drafts may
                                        // also copy from earlier requests; set by the Batch (--copy-corpus, no salt)
    // A forced call's name (README "Call names"; needs Core::masks()): after the opening "<tool_call>\n<function" the
    // rows that may write the name are masked (WindowIn::allow) to the ids that keep it on the way to one of these
    // names. names_now: the prompt ends with the opening; else it is think.after, and the mask starts once that has
    // been written. Null or empty: no mask.
    std::shared_ptr<const chat::CallNames> names;
    bool names_now = false;
    // Structured output (README "Grammar masks", RequestSpec::grammar; needs Core::masks()): every row the grammar
    // covers is masked to the ids its State allows. Null: none (no work and the same bits as without). With a grammar,
    // `names` is not used.
    std::shared_ptr<const grammar::Program> grammar;
    GrammarStart grammar_start = GrammarStart::now;
    int32_t grammar_trigger = -1;       // on_trigger: the id after which the grammar starts (written freely itself)
    bool grammar_think = false;         // the prompt ends inside an open <think> (RequestSpec::think.thinking, also
                                        // without ThinkControl): after_think and on_trigger wait for its end; false:
                                        // they start (on_trigger: arm) right after the prompt
};

// Where a round's drafts came from.
inline constexpr int kSourceNone = 0, kSourceDflash = 1, kSourceLookup = 2;

struct Round {
    std::vector<int32_t> tokens;        // emitted this round (1..32, up to 128 in a wide copy round); the last one is the new anchor
    std::vector<StepResult> info;       // per emitted token, when asked for
    int rows = 0;                       // window rows (1 + drafts + leaves)
    int drafts = 0, accepted = 0;       // drafts offered and kept (a kept leaf counts as a kept draft)
    int leaves = 0, taken = 0;          // the draft tree: leaves offered, 1 + the leaf kept (0: none)
    int match = 0;                      // length of the lookup match the drafts came from
    int source = kSourceNone;           // kSourceDflash or kSourceLookup
    bool drafter = false;               // the round ran the DFlash 2 block (drafts for the next round)
    int finish = kFinishNone;           // kFinishStop (last token is a stop token) or kFinishLength
    double ms = 0;                      // host time of the round (launch to done word)
    std::vector<uint8_t> forced;        // per token, 1: written by the engine itself (ThinkControl; its info entry
                                        // is empty); empty vector: every token is the model's
    int masked = 0;                     // rows the grammar masked (README "Grammar masks"); 0 without one
};

class Generator {
public:
    Generator(Core& core, int slot) : core_(core), slot_(slot) {}

    // Resets the slot and reads prompt[0 .. P-2]; prompt[P-1] becomes the anchor. progress(tokens read) is called
    // after every window; when it returns false the read stops and start returns false with an empty *error.
    bool start(std::span<const int32_t> prompt, const GenConfig& cfg, const std::function<bool(int)>& progress,
               std::string* error);
    // One decode round. want_info: head results (top-20 ids, logits, logprobs) of every emitted token.
    bool round(bool want_info, Round* out, std::string* error);

    // Several slots in one round (design A18, batch.h). begin() sets up the request without any GPU work: the slot
    // already holds prompt[0 .. resumed) (a cache resume, A17, or a fresh reset with resumed = 0) and the caller reads
    // prompt[resumed .. P-2] itself. Then per round: propose() gives this slot's best draft source and how much each
    // further draft is worth, plan() fixes the drafts and the slot's WindowIn, and after the window finish() takes
    // its WindowOut (row0 = the slot's first row in the window, for want_info).
    bool begin(std::span<const int32_t> prompt, const GenConfig& cfg, std::string* error);
    struct Proposal {
        int source = kSourceNone;
        int drafts = 0;                     // the slot's own best number of drafts (single-slot E/T rule)
        double chance[kMaxWide]{};          // chance[j]: draft j + 1 is kept (all before it kept)
        bool drafter = false;               // run the DFlash 2 block for the next round
        int budget = 0;                     // tokens this round may emit (0: the request is done)
        int leaves = 0;                     // the draft tree: leaves this slot would add (with >= 1 draft)
        double leaf_chance[kMaxLeaves]{};   // leaf k is the target's draw (all exclusive with draft 1); 0 = tree off
        bool leaves_always = false;         // tree = 2 (tests): every round with >= 1 draft gets both leaves
        bool confirmed = false;             // lookup drafts judged by the confirmed class (wide copy rounds)
        int forced = 0;                     // forced rows after the anchor (ThinkControl; such a round has no drafts).
                                            // The caller may lower it to fit the window; below forced_pending() the
                                            // drafter block must be off (the round's last choice is then replaced)
    };
    // cost: the round cost table to judge with (null: the generator's own); max_rows: rows this slot may use. Above
    // kMaxWindow (wide copy rounds, core.h kMaxWide; only with Core::wide_rows() > 0) only lookup drafts may use the
    // extra rows; DFlash drafts and forced rows stay within 32.
    Proposal propose(int max_rows, const RoundCost* cost);
    // leaves < 0: the proposal's own (when drafts >= 1); the window then holds drafts + 1 + leaves rows of this slot.
    WindowIn plan(const Proposal& p, int drafts, int leaves = -1);
    bool finish(const WindowOut& o, int row0, double ms, bool observe, bool want_info, Round* out, std::string* error);
    bool sampled() const { return cfg_.sampling.temperature > 0.0f; }
    bool spec_rs() const { return rs_; }
    const GenConfig& config() const { return cfg_; }
    int slot() const { return slot_; }
    int forced_pending() const { return static_cast<int>(forced_.size() - forced_at_); }   // ThinkControl ids to come
    bool in_thinking() const { return in_think_; }

    int generated() const { return generated_; }
    int rounds() const { return rounds_; }
    int64_t drafts_offered() const { return offered_; }
    int64_t drafts_accepted() const { return accepted_; }
    int64_t prediction_accepted() const { return pred_kept_; }   // of those: drafts proposed from GenConfig::prediction
    int64_t edit_accepted() const { return edit_kept_; }         // ... from proposals edit copy built (edit_copy.h)
    int64_t corpus_accepted() const { return corpus_kept_; }     // ... from the copy corpus (corpus.h)
    int64_t edit_learnt() const { return edit_.learnt(); }       // replacements edit copy learnt
    int rounds_of(int source) const { return by_source_[source]; }
    std::span<const int32_t> sequence() const { return lookup_.tokens(); }
    // Structured output (README "Grammar masks"): host time in the grammar's State and the mask buffers (plan and finish),
    // the masked rows of which bitmask rows, and whether the grammar is covering the next round's rows.
    double grammar_us() const { return gram_us_; }
    int64_t grammar_rows() const { return gram_rows_; }
    int64_t grammar_bit_rows() const { return gram_bit_rows_; }
    bool grammar_active() const { return gram_ == Gram::on; }

private:
    Core& core_;
    int slot_;
    GenConfig cfg_;
    PromptLookup lookup_;
    WindowPolicy policy_;
    RoundCost cost_;
    DraftCalibration calib_;
    AltCalibration alt_cal_;
    int tree_ = 0;                      // GenConfig::tree resolved
    bool rs_ = false;                   // speculative sampling for this request (GenConfig::spec, sampled, DFlash)
    bool dflash_ = false;               // cfg.dflash and the core has the drafter
    bool have_drafts_ = false;          // drafts_ belong to the current anchor and position
    int32_t drafts_[kDraftCount]{};
    float drafts_q_[kDraftCount]{};
    int stat_dstar_ = -1;               // NIBBLER_TRIM_STATS: the rule's own draft count (all drafts are offered)
    int wide_ = 0;                      // Core::wide_rows(): rows a wide copy round may have (0: off)
    bool confirmed_ = false;            // the last round was a lookup round that kept all of >= kConfirmDrafts drafts
    bool plan_confirmed_ = false;       // the round in flight judged its lookup drafts by the confirmed class
    bool plan_edit_class_ = false;      // ... by edit copy's class (WindowPolicy::kEdit, when 16+)
    CopyRuns runs_;                     // wide copy rounds: the copy runs this request has finished
    int run_age_ = 0;                   // tokens of the current copy run (full lookup rounds since the last break)
    int32_t alt_[kDraftAlt]{};          // the first draft's alternatives (WindowOut::alt) for the same anchor
    float alt_q_[kDraftAlt]{};
    bool have_alt_ = false;
    int32_t anchor_ = 0;
    int generated_ = 0, rounds_ = 0;
    int by_source_[3]{};
    int64_t offered_ = 0, accepted_ = 0;
    int64_t pred_kept_ = 0;             // kept drafts that came from the prediction (a lookup match in the side text)
    EditCopy edit_;                     // edit copy (GenConfig::edit_copy)
    bool edit_on_ = false;
    const CopyCorpus* corpus_ = nullptr;   // GenConfig::corpus
    int64_t edit_kept_ = 0, corpus_kept_ = 0;
    bool plan_edit_ = false;            // the round in flight drafts from a proposal edit copy built
    std::vector<int32_t> rows_;
    // the plan of the round in flight (plan -> finish)
    Proposal plan_{};
    int plan_drafts_ = 0, plan_leaves_ = 0;
    bool plan_alt_ = false;             // the round's anchor had alternatives (alt calibration after the round)
    PromptLookup::Match match_{};
    DecodeParams dp_{};
    // NIBBLER_SOURCE_TRACE (measurement, README "Both draft sources in one round"): both sources' offers of the
    // round in flight, written with the round's outcome by finish()
    struct SourceTrace {
        int pos0 = 0;                   // the anchor's position
        int d_flash = 0, d_look = 0;
        double v_flash = 0, v_look = 0;
    } trace_{};
    void write_source_trace(const Round& out);
    // ThinkControl (M8): the state of the thinking and the ids still to be forced
    bool in_think_ = false;
    int thought_ = 0, run_n_ = 0;
    int32_t run_id_ = -1;
    std::vector<int32_t> forced_;
    size_t forced_at_ = 0;
    bool forced_round_ = false;         // the round in flight is a forced one (plan -> finish)
    std::vector<int32_t> think_stops_;  // </think> + the request's stop ids: the device stops at </think> when
                                        // `after` must follow it
    int think_cap() const;
    void think_tokens(Round* out, bool ended_by_end_token);
    void force(const std::vector<int32_t>& a, const std::vector<int32_t>& b);
    void take_forced(Round* out, bool want_info);
    // GenConfig::names: the automaton's state after the name tokens written so far (kNameOff: no name being written);
    // armed: the forced queue ends with the opening, the mask starts when it drains. allow_: the round in flight's masks
    // (lists: spans into *names or glist_; bitmasks: into gbits_), the WindowIn's allow.
    static constexpr int kNameOff = -3;
    const chat::CallNames* names_ = nullptr;
    int name_ = kNameOff;
    bool name_armed_ = false;
    std::vector<RowMask> allow_;
    void feed_name(std::span<const int32_t> tokens);
    // GenConfig::grammar (README "Grammar masks"). off: none; wait: after_think or on_trigger before the answer starts;
    // idle: on_trigger between calls; on: gstate_ covers the rows after the anchor (it has accepted every token written
    // since it started, the anchor included).
    enum class Gram : uint8_t { off, wait, idle, on };
    static constexpr int kGramRows = kMaxWindow + kMaxLeaves;   // mask buffers: the chain's rows, then the leaves
    Gram gram_ = Gram::off;
    std::unique_ptr<grammar::State> gstate_;
    bool think_seen_ = false;           // while waiting: a </think> was delivered (the model's or ThinkControl's)
    bool gplan_ = false;                // the round in flight's rows were walked through gstate_ ...
    int gwalk_ = 0;                     // ... which accepted rows_[1 .. gwalk_] beyond the round's start (finish rolls back)
    bool garmed_ = false;               // the round in flight starts the grammar at its last row (after_think, forced)
    int32_t gstop_done_ = -1;           // rs: a draft that completes a now / after_think grammar: the device stops at it
    int gextra_ = 0;                    // the round's stop ids the grammar added (the first gextra_ of gstops_)
    int gmasked_ = 0;                   // rows the round in flight masked
    std::vector<int32_t> glist_[kGramRows];
    std::vector<uint32_t> gbits_;       // [kGramRows][kMaskWords]
    RowMask gmask_[kGramRows];
    std::vector<int32_t> gstops_;       // the round's stop ids when the grammar adds its own (trigger, </think>, ...)
    double gram_us_ = 0;
    int64_t gram_rows_ = 0, gram_bit_rows_ = 0;
    bool thinking_over() const { return cfg_.think.thinking ? !in_think_ : think_seen_; }
    bool gram_fill(int buf);
    void gram_plan();
    std::span<const int32_t> gram_stops(std::span<const int32_t> base);
    void gram_finish(Round* out);
    bool gram_step(int32_t t, bool forced, Round* out);
    bool gram_done(Round* out);
    void gram_drop(const char* why, int32_t t);
};

}  // namespace fp4::engine
