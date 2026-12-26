// share.h - who drafts a round when a draft model is loaded: the text itself (a copy of an earlier place, draft.h) or
// the drafter (dflash.h), and how many of the drafter's tokens to check (DraftShare). All in plain steps: a round is
// worth its tokens against the time it takes, the drafter's own pass included. RoundDrafter is what a loop asks before
// every step, with or without a draft model.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

#include "src/gpu/result.h"
#include "src/nh/dflash/dflash_k.h"
#include "src/nh/draft.h"
#include "src/nh/machine.h"
#include "src/nh/model.h"

namespace fp4::nh {

class DraftShare {
public:
#ifdef NIBBLER_N1X
    static constexpr float kPass = 0.28f;   // the drafter's pass in plain steps: 2.08 of 7.46 ms (nh-run, 2026-12-25)
#else
    static constexpr float kPass = 0.25f;   // 2.35 of 9.6 ms (nh_dflash_tests on the laptop, 2026-12-25)
#endif

    // A verify step of r rows (up to 8) in plain steps.
    static constexpr float cost(int r) { return kStepCost.c[r]; }

    // Before a round: run the drafter? copy_rate: the tokens per plain step the text's own drafts promise (0: none).
    bool ask(float copy_rate) {
        if (copy_rate > 1.0f && copy_rate >= rate_tok_ / rate_cost_) return false;
        if (pause_ > 0) {
            --pause_;
            return false;
        }
        return true;
    }
    // After the pass: how many of its drafts to check, at most `room` (0: a plain step).
    int choose(const float* conf, int room) {
        const float worth = std::max(1.0f, rate_tok_ / rate_cost_);   // tokens a plain step's time would bring otherwise
        float right[df::kDDrafts], tokens = 1.0f, best = 1.0f - worth;
        chances(conf, right);
        int k = 0;
        for (int j = 0; j < std::min(room, df::kDDrafts); ++j) {
            tokens += right[j];
            const float v = tokens - worth * cost(j + 2);
            if (v > best) best = v, k = j + 1;
        }
        return k;
    }
    // After a round the drafter ran in: `drafted` of its tokens checked (0: a plain step), `kept` of them right.
    void update(int drafted, int kept) {
        const float tok = static_cast<float>(kept + 1), spent = cost(drafted + 1) + kPass;
        rate_tok_ = 0.95f * rate_tok_ + 0.05f * tok;
        rate_cost_ = 0.95f * rate_cost_ + 0.05f * spent;
        account(drafted, kept, tok - spent, 64);
    }

    // The same for a step that several requests share (share_rows.h). copies: the tokens the text's own drafts promise.
    bool ask_shared(float copies) {
        if (copies >= kCopies) return false;
        return pause_ == 0 || (--pause_, false);
    }
    // right[j]: the chance that draft j and all before it are right.
    void chances(const float* conf, float* right) {
        float alive = 1.0f;
        for (int j = 0; j < df::kDDrafts; ++j) {
            b_[j] = bucket(conf[j]);
            p_[j] = std::min(1.0f, share(conf[j]) * (seen_[b_[j]].kept + kWeight) / (seen_[b_[j]].hoped + kWeight));
            right[j] = alive *= p_[j];
        }
    }
    // spent: the time this request's drafts and pass took of the step, in the tokens it would have brought otherwise.
    // They gain less here than alone, too little to tell from a few rounds' luck: what the drafts promised is counted,
    // not how many were kept. In the simulation 8 replies of new code at once gained 14 % so and 4 % the other way.
    void update_shared(int drafted, int kept, float spent) {
        float right = 1.0f, hope = 0.0f;
        for (int j = 0; j < drafted; ++j) hope += right *= p_[j];
        account(drafted, kept, hope - spent, 128);
    }

private:
    // What a round teaches: how far the confidences can be trusted, and whether the passes earn their time.
    // longest: the rounds it may rest at most.
    void account(int drafted, int kept, float gain, int longest) {
        for (auto& s : seen_) s.kept *= kDecay, s.hoped *= kDecay;
        for (int j = 0; j < std::min(kept + 1, drafted); ++j) {
            seen_[b_[j]].hoped += p_[j];
            if (j < kept) seen_[b_[j]].kept += 1.0f;
        }
        // Prose keeps few drafts: where the passes do not earn their time the drafter rests, longer each time. Over
        // recorded drafts (nh-run --drafts-out) that leaves prose at 0.99-1.01 of plain decoding instead of 0.88.
        gain_ = 0.95f * gain_ + 0.05f * gain;
        if (++rounds_ > 8 && gain_ < -0.03f) {
            pause_ = wait_;
            wait_ = std::min(2 * wait_, longest);
            gain_ = -0.015f;
        } else if (gain_ > 0.0f) {
            wait_ = 16;
        }
    }
    // The share of drafts kept by confidence, slots after a miss not counted: four 1,024-token replies (code, Python,
    // think then code; dflash2_eval.py), greedy.
    static float share(float c) {
        constexpr std::array<float, 11> x = {0.0f, 0.22f, 0.31f, 0.44f, 0.55f, 0.68f, 0.77f, 0.89f, 0.95f, 0.986f, 1.0f};
        constexpr std::array<float, 11> y = {0.05f, 0.15f, 0.21f, 0.29f, 0.43f, 0.56f, 0.61f, 0.79f, 0.83f, 0.94f, 1.0f};
        size_t i = 1;
        while (i + 1 < x.size() && c > x[i]) ++i;
        return y[i - 1] + (y[i] - y[i - 1]) * std::clamp((c - x[i - 1]) / (x[i] - x[i - 1]), 0.0f, 1.0f);
    }
    static int bucket(float c) { return c < 0.4f ? 0 : c < 0.7f ? 1 : c < 0.95f ? 2 : 3; }
    static constexpr float kWeight = 12.0f, kDecay = 0.98f;
    static constexpr float kCopies = 2.0f;   // copies that promise this many tokens are not worth a pass to beat
    struct Seen { float kept = 0, hoped = 0; };   // per bucket: drafts kept, and how many the table promised
    Seen seen_[4];
    int b_[df::kDDrafts] = {};
    float p_[df::kDDrafts] = {};
    float rate_tok_ = 2.0f, rate_cost_ = 1.7f, gain_ = 0.0f;
    int rounds_ = 0, pause_ = 0, wait_ = 16;
};

// Asked before every step as nh::Drafter is, whose copies it takes when they promise more than the draft model.
class RoundDrafter {
public:
    // copies false: no drafts from the text itself; use_model false: none of the draft model's, whatever is loaded.
    explicit RoundDrafter(Model& m, bool copies = true, bool use_model = true)
        : m_(m), copies_(copies), on_(use_model && m.has_drafter()) {}
    // How many drafts to check next, written to d (at most room); 0: a plain step.
    Result<int> draft(std::span<const int32_t> h, std::span<const int32_t> expected, int room, int32_t* d) {
        pass_ = false;
        room = std::min(room, m_.most_rows() - 1);
        if (room <= 0) return 0;
        const int copy = copies_ ? text_.draft(h, expected, room, d) : 0;
        pass_ = on_ && share_.ask(copy > 0 ? text_.rate() : 0.0f);
        if (!pass_) return copy;
        auto b = m_.draft();
        if (!b) return std::unexpected(b.error());
        const int k = share_.choose((*b)->p, room);
        std::copy_n((*b)->token, k, d);
        return k;
    }
    // For a step that several requests share: the text's own drafts (Drafter::propose). With `model` it may choose the
    // draft model instead (from_model()): after its pass (Model::draft) take() writes that one's drafts over them.
    int propose(std::span<const int32_t> h, std::span<const int32_t> expected, int room, bool model, int32_t* d, float* right) {
        const int k = copies_ && room > 0 ? text_.propose(h, expected, room, d, right) : 0;
        float hope = 0.0f;
        for (int j = 0; j < std::min(k, df::kDDrafts); ++j) hope += right[j];
        pass_ = on_ && model && room > 0 && share_.ask_shared(hope);
        return k;
    }
    int take(const df::Out& o, int room, int32_t* d, float* right) {
        float all[df::kDDrafts];
        share_.chances(o.p, all);
        const int k = std::min(room, df::kDDrafts);
        std::copy_n(all, k, right);
        std::copy_n(o.token, k, d);
        return k;
    }
    // After that step; spent: DraftShare::update_shared.
    void update_shared(int drafted, int kept, float spent) {
        if (pass_) share_.update_shared(drafted, kept, spent);
        else if (drafted > 0) text_.update(drafted, kept);
    }
    // After the step: `drafted` tokens checked (0: a plain step), `kept` of them right.
    void update(int drafted, int kept) {
        if (pass_) share_.update(drafted, kept);
        else if (drafted > 0) text_.update(drafted, kept);
    }
    bool from_expected() const { return !pass_ && text_.from_expected(); }
    bool from_model() const { return pass_; }

private:
    Model& m_;
    const bool copies_, on_;
    Drafter text_;
    DraftShare share_;
    bool pass_ = false;
};

}  // namespace fp4::nh
