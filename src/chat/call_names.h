// call_names.h - the name constraint of a forced tool call (GitHub issue #16): after the opening the server writes for
// tool_choice "required" ("<tool_call>\n<function"), the model's text must spell "=" + one of the request's tool names +
// ">". CallNames is that rule as a small automaton over token ids, built once per request on the server's thread and
// walked row by row by the engine (src/engine README "Call names"): per state the ids that keep the text on the way to
// some name, and the state each of them leads to. TokenIndex is the vocabulary sorted by bytes that builds it.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/text/tokenizer.h"

namespace fp4::chat {

// The tokenizer's base tokens (ids from special_count() up, added tokens left out) sorted by their bytes, unsigned, a
// shorter token before the longer ones it begins: every set of tokens that begin with the same bytes is one range.
// About 50 ms and 1 MB, built once per server; read-only afterwards (any number of threads).
class TokenIndex {
public:
    explicit TokenIndex(const text::Tokenizer& tok);

    const text::Tokenizer& tokenizer() const { return *tok_; }
    int size() const { return static_cast<int>(order_.size()); }
    int32_t id(int i) const { return order_[static_cast<size_t>(i)]; }
    std::string_view bytes(int i) const { return tok_->token_bytes(order_[static_cast<size_t>(i)]); }
    // Within [lo, hi), whose tokens all begin with the same d bytes: the range of those whose byte d is c.
    void narrow(int& lo, int& hi, size_t d, uint8_t c) const;

private:
    const text::Tokenizer* tok_;
    std::vector<int32_t> order_;
};

class CallNames {
public:
    static constexpr int32_t kDone = -1;   // the text after this token begins with "=" + name + ">": the name is complete
    static constexpr int32_t kDead = -2;   // the token leads to no name
    // Ids per state at most: the engine rescores them as the head's candidate list (src/kern/head head2.h
    // kHead2MaxCand). A state with more keeps the tokens inside the names first, then the shortest that run past ">".
    static constexpr int kMaxIds = 2048;

    // The automaton for the texts "=" + name + ">" of `names` (empty names, names with '>' or a line break, which the
    // reply parser could not read back, and repeats are left out). False, and empty(), when no name is left.
    bool build(const TokenIndex& index, std::span<const std::string_view> names);

    bool empty() const { return first_.size() < 2; }
    int states() const { return static_cast<int>(first_.size()) - 1; }
    // State 0: nothing written yet after the opening. The ids allowed in `state`, ascending.
    std::span<const int32_t> allowed(int state) const {
        return {ids_.data() + first_[static_cast<size_t>(state)],
                static_cast<size_t>(first_[static_cast<size_t>(state) + 1] - first_[static_cast<size_t>(state)])};
    }
    // The state after `id` in `state`: >= 0, kDone or kDead.
    int32_t next(int state, int32_t id) const;
    // The names the automaton spells, in the order given (without the ones left out).
    std::span<const std::string> names() const { return names_; }
    size_t largest() const { return largest_; }   // the most ids of any state (before the cap)

private:
    std::vector<int32_t> first_, ids_, next_;
    std::vector<std::string> names_;
    size_t largest_ = 0;
};

}  // namespace fp4::chat
