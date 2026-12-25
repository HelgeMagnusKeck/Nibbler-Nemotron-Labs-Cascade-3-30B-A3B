// gbnf_writer.h - internal to src/grammar: writing GBNF text (the dialect of README.md) for the schema compiler and
// the tool grammar. Expressions are built as text with just enough structure to place parentheses and to fold the
// empty text and the empty language; rules are named under one prefix and shared when their bodies are equal.
#pragma once

#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fp4::grammar::gw {

// A set of Unicode code points (no surrogates): sorted, disjoint, inclusive ranges.
class CharSet {
public:
    static constexpr uint32_t kMax = 0x10FFFF;
    static CharSet all();
    static CharSet one(uint32_t cp) { return range(cp, cp); }
    static CharSet range(uint32_t lo, uint32_t hi);
    static CharSet of(std::string_view ascii);   // the listed ASCII characters

    void add(uint32_t lo, uint32_t hi);
    void add(const CharSet& other);
    CharSet minus(const CharSet& other) const;
    CharSet inter(const CharSet& other) const;
    CharSet complement() const;
    bool empty() const { return r_.empty(); }
    bool has(uint32_t cp) const;
    bool single(uint32_t& cp) const;
    const std::vector<std::pair<uint32_t, uint32_t>>& ranges() const { return r_; }
    bool operator==(const CharSet& o) const { return r_ == o.r_; }

private:
    void normalize();
    std::vector<std::pair<uint32_t, uint32_t>> r_;
};

// An expression: GBNF text and how tightly it binds. Empty text is the empty string; `never` the empty language.
struct Ex {
    std::string t;
    uint8_t prec = 2;        // 0: alternatives, 1: a sequence, 2: one factor
    bool never = false;
    bool suffixed = false;   // a factor that ends in ?, *, +, {..}: wrapped before another suffix
    bool is_eps() const { return !never && t.empty(); }
};

Ex eps();
Ex never();
Ex lit(std::string_view utf8);       // these bytes (valid UTF-8)
Ex cls(const CharSet& set);          // one character of the set; never when empty
Ex tok(int32_t id);                  // the token <[id]>
Ex ref(std::string_view name);
Ex seq(std::span<const Ex> parts);
Ex seq(std::initializer_list<Ex> parts);
Ex alt(std::span<const Ex> parts);
Ex alt(std::initializer_list<Ex> parts);
Ex opt(const Ex& x);
Ex star(const Ex& x);
Ex plus(const Ex& x);
Ex rep(const Ex& x, int64_t min, int64_t max);   // max < 0: no limit

void append_utf8(uint32_t cp, std::string& out);
// The next code point of valid UTF-8 text at i (advanced), or false.
bool next_utf8(std::string_view s, size_t& i, uint32_t& cp);

// The rules of one prefix, appended to `out` as they are defined.
class Rules {
public:
    Rules(std::string_view prefix, std::string& out) : prefix_(prefix), out_(out) {}
    const std::string& prefix() const { return prefix_; }
    // A fresh name: prefix + "-" + hint (characters outside [a-zA-Z0-9_-] become '-'), numbered when taken.
    std::string fresh(std::string_view hint);
    // Writes `name ::= body`. The body must match something (not never) and not only the empty text.
    void define(const std::string& name, const Ex& body);
    // The rules written so far.
    size_t defined() const { return defined_; }
    // A rule for `body` unless it is short enough to stay inline; equal bodies share one rule. never and the empty
    // text come back as they are.
    Ex rule(std::string_view hint, const Ex& body, size_t inline_below = 24);
    // The same, always a rule (unless never or empty): for bodies used in many places.
    Ex named(std::string_view hint, const Ex& body) { return rule(hint, body, 0); }
    // The rule of one kind this prefix shares everywhere (white space, any string, ...), built once by `make`, which
    // may refer to the rule itself (it is named before it is built).
    // Names for `count` rules that refer to each other by name (a state loop's states, README.md), shared by every
    // caller with the same `key` (their bodies written with the names left out); `fresh` tells the caller to define
    // them.
    const std::vector<std::string>& group(std::string_view hint, const std::string& key, size_t count, bool& fresh);
    template <class F>
    Ex shared(std::string_view kind, F&& make) {
        auto it = shared_.find(std::string(kind));
        if (it != shared_.end()) return gw::ref(it->second);
        const std::string n = fresh(kind);
        shared_.emplace(std::string(kind), n);
        define(n, make());
        return gw::ref(n);
    }

private:
    std::string prefix_;
    std::string& out_;
    std::unordered_set<std::string> taken_;
    std::unordered_map<std::string, std::string> by_body_, shared_;
    std::unordered_map<std::string, std::vector<std::string>> groups_;
    std::unordered_map<std::string, int> numbered_;
    size_t defined_ = 0;
};

// Reads the GBNF text this writer produced and checks it: every rule referenced is defined, no rule recurses on its
// left, and `root` derives some finite text. False with a sentence in `err` otherwise.
bool check_rules(std::string_view gbnf, std::string_view root, std::string& err);

}  // namespace fp4::grammar::gw
