// gbnf.h - grammar text (the GBNF dialect in src/grammar/README.md) compiled into a Program over Qwen4's vocabulary:
// the fast matcher the engine walks while it writes (constraint.h). Compiled once per grammar text and cached by the
// server; the tokenizer's byte strings come from chat::TokenIndex (src/chat/call_names.h). In strings and classes
// `\xHH` is the code point U+00HH, written as its UTF-8 bytes (`\xE9` is C3 A9, as `\u00E9`), never one raw byte.
#pragma once

#include <memory>
#include <string>
#include <string_view>

#include "src/chat/call_names.h"
#include "src/grammar/constraint.h"

namespace fp4::grammar {

struct CompileStats {
    double ms = 0;            // compile time
    size_t bytes = 0;         // memory the Program holds
    int rules = 0, states = 0;
    bool timed_out = false;   // refused by the time limit alone (a busy machine): the same text may compile later
};

// Null and `err` set (with the line and column) when the text is not valid GBNF, names an undefined rule, has no
// rule "root", or lets a rule recurse on the left; also ("grammar too large" / "grammar too expensive") when the
// automaton or the masks would take more than the engine's limits, which a compile reaches within about 1.5 s
// (README.md "The engine"). `vocab` must outlive the Program.
std::shared_ptr<const Program> compile_gbnf(std::string_view text, const chat::TokenIndex& vocab, std::string& err,
                                            CompileStats* stats = nullptr);

}  // namespace fp4::grammar
