// gbnf_oracle.h - a reference recognizer for the GBNF dialect of src/grammar/README.md, test-only: an Earley parser
// over bytes (classes match one UTF-8 character by its code point, <[ID]> matches a token marker). Slow and plain on
// purpose: it is the independent check for the schema and tool grammars and, at integration, for the matcher's masks.
// It shares no code with src/grammar.
#pragma once

#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace fp4::grammar::oracle {

// Input symbols: 0-255 are bytes, kToken + ID is the special token ID (the grammar's <[ID]>).
inline constexpr int32_t kToken = 256;

std::vector<int32_t> symbols(std::string_view bytes);
// Symbols as text: bytes as they are, a token as "<[ID]>".
std::string text(std::span<const int32_t> input);

class Grammar {
public:
    // Reads a grammar. False and `err` set when the text is not the dialect, a rule is undefined, the start rule is
    // missing or derives no finite text, or (check_left_recursion) a rule recurses on its left.
    bool load(std::string_view gbnf, std::string& err, std::string_view start = "root",
              bool check_left_recursion = true);

    // The whole input is a sentence of the start rule.
    bool match(std::span<const int32_t> input) const;
    // Some continuation of the input is a sentence (a cut UTF-8 character at the end counts when a class could
    // finish it).
    bool prefix(std::span<const int32_t> input) const;

    struct GenOptions {
        int max_len = 3000;        // past this many symbols, every choice heads for the shortest finish
        int max_depth = 80;        // the same past this nesting of rules
        double go_on = 0.6;        // chance to take another round of ?, *, +, {m,n}
        bool bmp_only = false;     // class characters from U+0000-U+FFFF only (std::wregex on Windows is UTF-16)
    };
    // A random sentence: a top-down walk through the rules.
    std::vector<int32_t> generate(std::mt19937_64& rng, const GenOptions& options) const;

    size_t user_rules() const { return user_rules_; }
    size_t productions() const { return prods_.size(); }

private:
    struct Sym {
        enum Kind : uint8_t { nt, byte, cls, tok } kind;
        int32_t v;
    };
    struct Prod {
        int32_t lhs;
        bool loop;   // the "one more" production of a repetition (generation weighs it by go_on)
        std::vector<Sym> rhs;
    };
    struct Ranges {
        std::vector<std::pair<uint32_t, uint32_t>> r;   // sorted, disjoint code point ranges
        bool has(uint32_t cp) const;
    };

    bool scan_class(const Ranges& c, std::span<const int32_t> in, size_t k, size_t& len, bool& cut_ok) const;
    bool run(std::span<const int32_t> in, bool& viable) const;

    std::vector<Prod> prods_;
    std::vector<std::vector<int32_t>> by_lhs_;
    std::vector<Ranges> classes_;
    std::vector<bool> nullable_;
    std::vector<int32_t> height_;
    int32_t start_prod_ = -1;
    size_t user_rules_ = 0;
    friend struct Loader;
    friend class Chart;
};

// The same Earley recognizer as Grammar::match / prefix, grown one symbol at a time and shrunk again, for checking
// many continuations of one input (every token of a vocabulary after a text) without parsing the text each time.
// The Grammar must be loaded and outlive the Chart. Not thread-safe; one Chart per thread.
class Chart {
public:
    explicit Chart(const Grammar& g);
    void clear();                     // back to the empty input
    bool push(int32_t symbol);        // appends a symbol (a byte or kToken + ID); returns viable()
    void pop();                       // takes the last symbol back
    bool viable() const;              // Grammar::prefix of the input so far
    bool complete() const;            // Grammar::match of the input so far
    size_t size() const { return n_; }

private:
    struct Item {
        int32_t prod, dot, origin;
    };
    // A class character begun at some earlier position and not finished: the item it advances, and the decoding.
    struct Scan {
        Item next;
        int32_t cls;
        uint32_t cp;
        uint8_t need, have, lo2, hi2;
    };
    struct Level {
        std::vector<Item> items;
        std::vector<int32_t> wants;      // per item: the nonterminal after the dot, -1 for none
        std::vector<int32_t> terms;      // the items whose next symbol is a terminal
        std::vector<Scan> scans;
        std::vector<uint64_t> table;     // open addressing over packed items + 1; 0 is empty
        std::vector<uint32_t> used;      // the table's filled slots, to clear them
    };
    void reset(Level& l);
    void add(Level& l, Item it);
    void close(size_t k);
    bool cut_ok(const Scan& s) const;

    const Grammar* g_;
    std::vector<Level> levels_;   // levels_[0 .. n_] hold the chart; the rest are kept for reuse
    size_t n_ = 0;
    std::vector<uint32_t> predicted_;
    uint32_t stamp_ = 0;
};

}  // namespace fp4::grammar::oracle
