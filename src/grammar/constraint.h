// constraint.h - the token constraint of a request (structured output, docs/LEVERS.md 45): what the engine asks of a
// grammar while it writes. A Program is compiled once (gbnf.h) and shared by any number of requests; each request
// walks its own State on the engine's thread, row by row, and takes rejected drafts back.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace fp4::grammar {

inline constexpr int kVocab = 131072;                    // Cascade-3's ids (src/text/tokenizer.h vocab_size)
inline constexpr int kMaskWords = (kVocab + 31) / 32;    // 4,096: one bit per id, bit (id & 31) of word (id >> 5)
inline constexpr int kMaxRollback = 160;                 // the most tokens the engine takes back at once

// One request's place in the grammar. Not thread-safe; the engine calls it from one thread at a time.
class State {
public:
    virtual ~State() = default;
    // Advances by one token. False: `id` is not allowed here, and the state is unchanged.
    virtual bool accept(int32_t id) = 0;
    // Takes back the last n accepted tokens (n <= kMaxRollback, and no more than were accepted since start()).
    virtual void rollback(int n) = 0;
    // The ids allowed next. When at most `list_cap` ids are allowed: writes them ascending to `list` (resized) and
    // returns their count. Otherwise: writes the mask to `bits` (kMaskWords words, every bit set or cleared) and
    // returns -1. A grammar returns 0 only once done().
    virtual int fill(std::span<uint32_t> bits, std::vector<int32_t>& list, int list_cap) = 0;
    // The root rule is complete and nothing more may follow (its last terminal, e.g. <|im_end|> or </tool_call>, has
    // been accepted).
    virtual bool done() const = 0;
};

// A compiled grammar over Cascade-3's vocabulary: immutable, shared.
class Program {
public:
    virtual ~Program() = default;
    virtual std::unique_ptr<State> start() const = 0;
};

}  // namespace fp4::grammar
