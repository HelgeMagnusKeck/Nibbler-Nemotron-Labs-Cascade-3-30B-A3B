// schema_regex.h - internal to src/grammar: the ECMAScript regular expressions of a JSON schema's "pattern" (the
// subset in README.md "Patterns") and the string formats, written as such patterns, read into a tree of character
// sets the schema compiler turns into GBNF. A small matcher on the same tree checks enum values against a pattern.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "src/grammar/gbnf_writer.h"

namespace fp4::grammar::rx {

struct Node {
    enum Kind : uint8_t { set, seq, alt, rep, bol, eol } k = seq;
    gw::CharSet chars;             // set: one character of these
    std::vector<Node> kids;        // seq, alt, rep (one kid)
    int64_t min = 0, max = 0;      // rep; max < 0: no limit
};

// A pattern as alternatives, each anchored at the start and/or the end or free there (JSON schema patterns match
// anywhere unless anchored).
struct Regex {
    struct Branch {
        Node body;
        bool at_start = false, at_end = false;
    };
    std::vector<Branch> branches;
};

enum class Status : uint8_t { ok, unsupported, invalid };

// Reads a pattern. unsupported: a feature outside the subset (look-around, back references, \b, \p{..}, anchors
// inside a group); invalid: not a regular expression. `why` says which.
Status parse(std::string_view pattern, Regex& out, std::string& why);

// The lengths in code points of the strings the pattern matches (max < 0: no limit).
void lengths(const Regex& re, int64_t& min, int64_t& max);

// Holds the pattern to strings of min..max code points (max < 0: no limit) where that stays a pattern: every branch
// anchored at both ends, with one length, or with one part of varying length that is a repeated character set
// (^[a-z0-9_]+$, ^v[0-9]{1,8}$). Branches left with no length are removed. False (the pattern unchanged in what it
// means) when a branch is of another form.
bool clamp_lengths(Regex& re, int64_t min, int64_t max);

// The pattern matches somewhere in `s` (valid UTF-8), as ECMAScript's RegExp.test. False with `known` false when
// the pattern is too large to run here.
bool search(const Regex& re, std::string_view s, bool& known);

// The pattern of a string format, anchored at both ends, or nullptr for a format not supported (README.md
// "Formats").
const char* format_pattern(std::string_view format);

// The GBNF for the strings `re` matches: `unit` gives the expression for one character of a set (written as JSON
// escapes or raw text), `any` the expression for any run of characters where a branch is not anchored.
template <class Unit>
gw::Ex emit(const Node& n, Unit&& unit) {
    switch (n.k) {
        case Node::set: return unit(n.chars);
        case Node::seq: {
            std::vector<gw::Ex> parts;
            for (const Node& k : n.kids) parts.push_back(emit(k, unit));
            return gw::seq(parts);
        }
        case Node::alt: {
            std::vector<gw::Ex> parts;
            for (const Node& k : n.kids) parts.push_back(emit(k, unit));
            return gw::alt(parts);
        }
        case Node::rep: return gw::rep(emit(n.kids[0], unit), n.min, n.max);
        default: return gw::eps();
    }
}

}  // namespace fp4::grammar::rx
