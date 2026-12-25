// gbnf_parse.h - the GBNF dialect of src/grammar/README.md read into a tree of expressions per rule: the first stage of
// compile_gbnf (gbnf.cpp). Errors name the line and column; rule references are resolved to rule indices here, so
// every later stage sees a grammar whose names all exist and whose root is known.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fp4::grammar::gbnf {

// A state loop (README.md "The GBNF dialect"): `@{m,n} s` runs m..n rounds through state rules, starting in rule s.
// A state rule's alternatives are rounds, `text @t` (read the text, count a round, go on in state t), and ways out
// (any alternative without a marker: the text after the last round, once at least m rounds are done).
struct Expr {
    enum Kind : uint8_t { kEmpty, kSeq, kAlt, kBytes, kClass, kRef, kSpecial, kRepeat, kStateLoop, kNext };
    Kind kind = kEmpty;
    int32_t a = 0, b = 0;        // kRef: rule index; kSpecial: token id; kRepeat, kStateLoop: min, max (-1: no limit);
                                 // kNext: the state rule a round goes on in
    int32_t c = 0;               // kStateLoop: the state rule it starts in
    std::vector<int32_t> kids;   // kSeq, kAlt: the parts; kRepeat: the one repeated expression
    std::string bytes;           // kBytes: the literal's UTF-8 bytes
    std::vector<std::pair<uint32_t, uint32_t>> ranges;   // kClass: code points, sorted, disjoint, no surrogates
    int32_t pos = 0;             // byte offset in the text, for errors
};

struct Rule {
    std::string name;
    int32_t expr = -1;
    int32_t pos = 0;
};

struct Ast {
    std::vector<Expr> exprs;
    std::vector<Rule> rules;
    int32_t root = -1;
};

// The ids a token terminal <[ID]> may name: the special tokens.
struct ParseLimits {
    int32_t special_lo = 248044, special_hi = 248320;
};

// False and `err` ("line L, column C: ...") on a syntax error, an undefined or twice-defined rule, no rule "root", or
// a token id outside [special_lo, special_hi).
bool parse(std::string_view text, const ParseLimits& limits, Ast& ast, std::string& err);

// "line L, column C" of a byte offset (columns count bytes from 1).
std::string where(std::string_view text, int32_t pos);

// Appends the UTF-8 form of a code point (no checks).
void put_utf8(uint32_t cp, std::string& out);

}  // namespace fp4::grammar::gbnf
