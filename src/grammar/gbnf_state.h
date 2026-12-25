// gbnf_state.h - the compiled grammar behind constraint.h's Program and the State a request walks: the Machine, its
// precomputed masks and the tokenizer's bytes. compile_gbnf (gbnf.cpp) fills one; start() hands out States that keep
// it alive.
#pragma once

#include <memory>

#include "src/grammar/constraint.h"
#include "src/grammar/gbnf_fsm.h"
#include "src/grammar/gbnf_mask.h"
#include "src/text/tokenizer.h"

namespace fp4::grammar::gbnf {

class Compiled final : public Program, public std::enable_shared_from_this<Compiled> {
public:
    Machine m;
    Masks masks;
    const text::Tokenizer* tok = nullptr;
    int32_t first_byte = 0, vocab = 0;   // ids below first_byte are added tokens (token terminals)

    std::unique_ptr<State> start() const override;
    size_t bytes() const { return sizeof(*this) + m.bytes() + masks.bytes(); }
};

}  // namespace fp4::grammar::gbnf
