// schema_numbers.h - internal to src/grammar: numbers held to a JSON schema's bounds as digit grammars (README.md
// "Numbers"): integers in a range and a multiple of a step, decimals between exact decimal bounds. Bounds are exact
// decimals of any size, so nothing here rounds.
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "src/grammar/gbnf_writer.h"
#include "src/json/json.h"

namespace fp4::grammar::num {

// An exact decimal: sign, integer digits without leading zeros ("0" for zero), fraction digits without trailing
// zeros. Zero is never negative.
struct Dec {
    bool neg = false;
    std::string i = "0";
    std::string f;
};

// A JSON number as the decimal it was written as (a real: the shortest digits that read back as it).
Dec from_value(const json::Value& v);
// The decimal of a number text ("-12.50", "1e-05"); false when it is not one.
bool parse(std::string_view text, Dec& out);
int compare(const Dec& a, const Dec& b);
bool is_integer(const Dec& d);

struct Bound {
    Dec v;
    bool excl = false;
};

// The step of a multipleOf for integers: the integers that are multiples of it are those that are multiples of
// `step` (an integer, 1 when every integer is). False when it cannot be reduced (too large).
bool integer_step(const Dec& multiple, Dec& step);

// Integers within the bounds that are multiples of `step` (a positive integer; 1: any). never when there are none.
// False with `why` when the step is too large to write as a grammar.
bool integers(const std::optional<Bound>& lo, const std::optional<Bound>& hi, const Dec& step, gw::Rules& rules,
              gw::Ex& out, std::string& why);

// Decimal numbers written without an exponent, within the bounds, with at most `max_frac` fraction digits
// (< 0: any number).
gw::Ex decimals(const std::optional<Bound>& lo, const std::optional<Bound>& hi, int max_frac);

}  // namespace fp4::grammar::num
