// constraint.h - what a request's rules allow the model to write next: a forced call's name (chat::CallNames) and
// structured output (a grammar, src/grammar). The sampler on the GPU knows nothing of them. The model chooses freely;
// a choice the rules refuse is replaced by one drawn from the same logits among the ids they allow (resample), which
// for a greedy request is the masked argmax and for a sampled one the distribution given that the rules hold. Drafts
// are cut before they are checked (admit), so only the last token of a round can be refused and speculation needs no
// masks on the GPU. Plain C++ on the launch thread: about 0.2 us per accepted token, ~0.1 ms per refused one.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "src/chat/call_names.h"
#include "src/grammar/constraint.h"
#include "src/nh/sample/sample.h"
#include "src/server/engine_api.h"

namespace fp4::nh {

inline constexpr int32_t kThinkId = 12, kThinkEndId = 13, kToolCallEndId = 15;   // <think>, </think>, </tool_call>

// Whether a prompt ends inside an open <think> (only the template writes the think tokens; typed text never does).
bool ends_in_thinking(std::span<const int32_t> ids);

class Constraint {
public:
    // `names`: the ids end with the opening of a forced call whose name is to be one of these (null: no). `thinking`:
    // the prompt ends inside an open <think>, so an after_think or on_trigger grammar waits for its end.
    void start(const RequestSpec::GrammarSpec& grammar, std::shared_ptr<const chat::CallNames> names, bool thinking);

    // Whether any token of this request may be refused from now on.
    bool on() const { return names_ != nullptr || gram_ != Gram::off; }
    // How many of `drafts` may be checked as the next tokens: all before the first one the rules refuse, and none
    // after one that starts or ends a rule's part (the tokens after it are bound by another state). State unchanged.
    int admit(std::span<const int32_t> drafts);
    // The next token as chosen. False: the rules refuse it, nothing changed.
    bool take(int32_t id);
    // A now or after_think grammar is complete: the reply ends here, whatever the token was.
    bool finished() const { return finished_; }
    // The ids allowed next, ascending. Empty when no rule binds the next token.
    std::span<const int32_t> allowed();

private:
    enum class Gram : uint8_t { off, wait, idle, bound };
    void grammar_step(int32_t id);

    std::shared_ptr<const chat::CallNames> names_;   // null once the name is written
    int name_state_ = 0;
    std::shared_ptr<const grammar::Program> program_;
    std::unique_ptr<grammar::State> state_;
    RequestSpec::GrammarSpec::Start when_ = RequestSpec::GrammarSpec::Start::now;
    int32_t trigger_ = -1;
    Gram gram_ = Gram::off;
    bool finished_ = false;
    std::vector<uint32_t> bits_;
    std::vector<int32_t> list_;
};

// The sampler's chain (sample.h) on the CPU over the ids in `allowed` only: penalties over `window` (the ids so far,
// the newest last), top-k, temperature, top-p, min-p, one draw. The draw has its own counter `n` (a refused choice used
// up the draw of its step, so using that again would skew the replacement). -1: every allowed logit is -inf.
int32_t resample(std::span<const float> logits, std::span<const int32_t> allowed, const SampleParams& p,
                 std::span<const int32_t> window, uint32_t n);

// ln p of `id` under the softmax of all the logits, as SampleOut::logprob.
float logprob_of(std::span<const float> logits, int32_t id);

}  // namespace fp4::nh
