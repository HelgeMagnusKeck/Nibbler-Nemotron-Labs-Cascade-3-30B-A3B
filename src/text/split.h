// The Cascade-3 pre-split scanner: cuts valid UTF-8 text into the pieces that the Split pattern of tokenizer.json finds
// (leftmost-first alternation with backtracking, as the reference's regex engine runs it), by hand instead of with a
// regular expression. Internal to fp4_text (the tests include it). The rule is written out in src/text/README.md.
#pragma once

#include <cstddef>
#include <cstdint>

namespace fp4::text::detail {

// Upper: Lu, Lt. Lower: Ll. Caseless: Lm, Lo (letters without case). The pattern's two letter classes are
//   A = [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] = upper, caseless, mark      B = [\p{Ll}\p{Lm}\p{Lo}\p{M}] = lower, caseless, mark
enum Class : std::uint8_t { kOther = 0, kUpper = 1, kLower = 2, kCaseless = 3, kMark = 4, kNumber = 5, kSpace = 6 };

#include "src/text/unicode_tables.inc"

inline constexpr unsigned kInA = 1u << kUpper | 1u << kCaseless | 1u << kMark;
inline constexpr unsigned kInB = 1u << kLower | 1u << kCaseless | 1u << kMark;
inline constexpr unsigned kInPunct = 1u << kOther | 1u << kMark;   // [^\s\p{L}\p{N}]

inline Class class_of(std::uint32_t cp) {
    return static_cast<Class>(kStage2[kStage1[cp >> 7] * 128u + (cp & 127u)]);
}

// ASCII from the same table, so the two can never disagree.
struct AsciiInfo {
    Class cls[128];
};
inline constexpr AsciiInfo make_ascii_info() {
    AsciiInfo a{};
    for (int c = 0; c < 128; ++c) a.cls[c] = static_cast<Class>(kStage2[kStage1[0] * 128u + static_cast<unsigned>(c)]);
    return a;
}
inline constexpr AsciiInfo kAscii = make_ascii_info();

// One code point of valid UTF-8 at s (the caller guarantees validity and that the whole sequence is inside the text).
struct Char {
    std::uint32_t cp;
    std::uint32_t len;
};
inline Char decode(const std::uint8_t* s) {
    const std::uint32_t b = s[0];
    if (b < 0x80) return {b, 1};
    if (b < 0xE0) return {((b & 0x1F) << 6) | (s[1] & 0x3Fu), 2};
    if (b < 0xF0) return {((b & 0x0F) << 12) | ((s[1] & 0x3Fu) << 6) | (s[2] & 0x3Fu), 3};
    return {((b & 0x07) << 18) | ((s[1] & 0x3Fu) << 12) | ((s[2] & 0x3Fu) << 6) | (s[3] & 0x3Fu), 4};
}

// Class and length of the character at s[p] (p < n).
struct Cls {
    Class cls;
    std::uint32_t len;
};
inline Cls class_at(const std::uint8_t* s, std::size_t p) {
    if (s[p] < 0x80) return {kAscii.cls[s[p]], 1};
    const Char c = decode(s + p);
    return {class_of(c.cp), c.len};
}

// End of the maximal run of characters whose class is in `set` (a bit mask of classes), starting at p.
inline std::size_t run_end(const std::uint8_t* s, std::size_t p, std::size_t n, unsigned set) {
    while (p < n) {
        const std::uint8_t c = s[p];
        if (c < 0x80) {
            if (!(set >> kAscii.cls[c] & 1u)) break;
            ++p;
        } else {
            const Char ch = decode(s + p);
            if (!(set >> class_of(ch.cp) & 1u)) break;
            p += ch.len;
        }
    }
    return p;
}

// The two letter alternatives from `from` (after the optional prefix character): the end of A*B+ (alternative 1, A*
// giving back until B+ can start), else, if `second`, the end of A+B* (alternative 2), else 0 for no match.
// A* stops at k; B+ starts at k if the character there is lower case (it is not in A, so being in B means lower
// case), else at the last caseless letter or mark inside the run (in A and in B), giving back what follows it.
// Alternative 2 is reached only when the run holds nothing but upper-case letters and no lower-case letter follows:
// then B* is empty.
inline std::size_t letters(const std::uint8_t* s, std::size_t from, std::size_t n, bool second) {
    std::size_t i = from, last_ab = 0;
    while (i < n) {
        const Cls k = class_at(s, i);
        if (!(kInA >> k.cls & 1u)) {
            if (k.cls == kLower) return run_end(s, i + k.len, n, kInB);
            break;
        }
        i += k.len;
        if (k.cls != kUpper) last_ab = i;
    }
    if (last_ab != 0) return last_ab;
    return second && i > from ? i : 0;
}

// The punctuation alternative from the first character of its run: the run, then any \r, \n and '/' after it.
inline std::size_t punct_end(const std::uint8_t* s, std::size_t from, std::size_t n) {
    std::size_t r = run_end(s, from, n, kInPunct);
    while (r < n && (s[r] == '\r' || s[r] == '\n' || s[r] == '/')) ++r;
    return r;
}

// End of the piece that starts at p (p < n). n is the end of the text as the pattern sees it: the lookahead of
// \s+(?!\S) succeeds there. The alternatives in their order:
//   1 [^\r\n\p{L}\p{N}]?[A]*[B]+   2 [^\r\n\p{L}\p{N}]?[A]+[B]*   3 \p{N}   4  ?[^\s\p{L}\p{N}]+[\r\n/]*
//   5 \s*[\r\n]+   6 \s+(?!\S)   7 \s+
inline std::size_t piece_end(const std::uint8_t* s, std::size_t p, std::size_t n) {
    const std::uint8_t b = s[p];
    Class c;
    std::uint32_t len;
    if (b < 0x80) {
        c = kAscii.cls[b];
        len = 1;
    } else {
        const Char ch = decode(s + p);
        c = class_of(ch.cp);
        len = ch.len;
    }
    const std::size_t q = p + len;
    switch (c) {
        case kUpper:
        case kLower:
        case kCaseless:   // a letter cannot be the prefix; 1 or 2 always matches from p
            return letters(s, p, n, true);
        case kMark: {     // 1 with the mark as prefix, else 1 without: A* empty, B+ the mark alone (before 2)
            const std::size_t e = letters(s, q, n, false);
            return e != 0 ? e : q;
        }
        case kNumber:
            return q;
        case kOther: {    // 1 or 2 with it as prefix, else 4
            const std::size_t e = letters(s, q, n, true);
            return e != 0 ? e : punct_end(s, q, n);
        }
        case kSpace:
            break;
    }
    if (b != '\r' && b != '\n') {   // white space other than a line end can be the prefix of 1 or 2
        const std::size_t e = letters(s, q, n, true);
        if (e != 0) return e;
        if (b == ' ' && q < n && kInPunct >> class_at(s, q).cls & 1u) return punct_end(s, q, n);   // 4's space
    }
    // 5: the run up to and including its last \r or \n; 6: the run less its last character, unless the run ends the
    // text; 7: one character.
    std::size_t r = p, last_newline = SIZE_MAX, last_start = p;
    while (r < n) {
        const std::uint8_t w = s[r];
        if (w < 0x80) {
            if (kAscii.cls[w] != kSpace) break;
            if (w == '\r' || w == '\n') last_newline = r;
            last_start = r;
            ++r;
        } else {
            const Char ch = decode(s + r);
            if (class_of(ch.cp) != kSpace) break;
            last_start = r;
            r += ch.len;
        }
    }
    if (last_newline != SIZE_MAX) return last_newline + 1;
    if (r == n || last_start == p) return r;
    return last_start;
}

}  // namespace fp4::text::detail
