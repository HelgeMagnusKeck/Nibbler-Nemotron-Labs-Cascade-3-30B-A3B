// schema_guard.h - internal to src/grammar: constrained strings inside a tool call (a pattern, a format, lengths)
// that keep out the tags ending a call's blocks for src/chat's parser (schema_compiler.h kCallTags) and nothing
// else: the pattern's tree (schema_regex.h) walked with the automaton of the tags' prefixes (README.md "Tool calls").
#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/grammar/gbnf_writer.h"
#include "src/grammar/schema_regex.h"

namespace fp4::grammar::guard {

// The automaton of the tags' prefixes, every tag cut to its first `cut` characters (a shorter cut keeps out a little
// more text, "</par" for "</parameter>", and needs fewer states). State 0: no tag begun. The tags hold '<' only first.
class Tags {
public:
    Tags(std::span<const std::string_view> tags, int cut);
    int states() const { return static_cast<int>(nodes_.size()); }
    int cut() const { return cut_; }
    // The state after character c from state s, -1 when c completes a (cut) tag.
    int step(int s, uint32_t c) const;
    // The characters whose step from s does not lead to state 0: '<', the next characters of a tag, ascending.
    const std::string& specials(int s) const { return specials_[static_cast<size_t>(s)]; }
    // The tags as cut.
    const std::vector<std::string>& tags() const { return tags_; }

private:
    int cut_;
    std::vector<std::string> tags_, nodes_, specials_;
    int find(std::string_view prefix) const;
};

// The longest tag: `cut` at or above it cuts nothing.
int full_cut(std::span<const std::string_view> tags);

// One character of `set` written from state s: (the state it leads to, the expression) per target. A character that
// would complete a tag is left out or written so that it does not (a JSON escape).
using Units = std::function<void(int s, const gw::CharSet& set, std::vector<std::pair<int, gw::Ex>>& out)>;

// Product rules (by estimate an upper bound: a rule per tag state and continuation, per copy of a lattice) one
// string may take, and all strings of one grammar (README.md "Tool calls"). A counted repetition whose body can begin
// a tag is a state loop (a rule per tag state, the count kept by the matcher), so lengths cost nothing; what is left
// are lattices of short repetitions and continuations, each rule a few byte nodes with a vocabulary walk. These are
// a safety net for patterns of many of those: no schema of the tests comes near them at the full cut.
inline constexpr double kStringBudget = 512;
inline constexpr double kGrammarBudget = 2048;

// The cut for the strings of `branches`: the longest whose product rules stay within `budget`; `cost` gets their
// estimate.
int choose_cut(std::span<const std::string_view> tags, std::span<const rx::Node> branches, double budget,
               double& cost);

// The strings of any of `branches` (each matched whole) in which no tag of `tags` appears, written from state 0.
gw::Ex strings(gw::Rules& rules, const Tags& tags, std::span<const rx::Node> branches, const Units& units);

}  // namespace fp4::grammar::guard
