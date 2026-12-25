// schema_regex.cpp - ECMAScript patterns (the subset of README.md "Patterns") read into character-set trees, their
// lengths, a Thompson matcher for checking enum values, and the string formats written as such patterns.
#include "src/grammar/schema_regex.h"

#include <algorithm>
#include <unordered_map>

namespace fp4::grammar::rx {

namespace {

using gw::CharSet;

CharSet digits() { return CharSet::range('0', '9'); }

CharSet word() {
    CharSet s = CharSet::range('a', 'z');
    s.add('A', 'Z');
    s.add('0', '9');
    s.add('_', '_');
    return s;
}

// ECMAScript's WhiteSpace and LineTerminator.
CharSet space() {
    CharSet s;
    for (uint32_t c : {0x09u, 0x0Au, 0x0Bu, 0x0Cu, 0x0Du, 0x20u, 0xA0u, 0x1680u, 0x2028u, 0x2029u, 0x202Fu, 0x205Fu,
                       0x3000u, 0xFEFFu})
        s.add(c, c);
    s.add(0x2000, 0x200A);
    return s;
}

CharSet line_terminators() {
    CharSet s;
    for (uint32_t c : {0x0Au, 0x0Du, 0x2028u, 0x2029u}) s.add(c, c);
    return s;
}

struct Parser {
    std::vector<uint32_t> p;
    size_t i = 0;
    Status st = Status::ok;
    std::string why;

    bool unsupported(const char* w) {
        if (st == Status::ok) st = Status::unsupported, why = w;
        return false;
    }
    bool invalid(const char* w) {
        if (st == Status::ok) st = Status::invalid, why = w;
        return false;
    }
    bool at(uint32_t c) const { return i < p.size() && p[i] == c; }
    bool more() const { return i < p.size(); }

    static int hexval(uint32_t c) {
        if (c >= '0' && c <= '9') return static_cast<int>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<int>(c - 'a' + 10);
        if (c >= 'A' && c <= 'F') return static_cast<int>(c - 'A' + 10);
        return -1;
    }
    bool hex(int n, uint32_t& v) {
        v = 0;
        for (int k = 0; k < n; ++k) {
            if (!more() || hexval(p[i]) < 0) return invalid("bad hexadecimal escape");
            v = v * 16 + static_cast<uint32_t>(hexval(p[i++]));
        }
        return true;
    }
    // \u escapes: \uHHHH, a surrogate pair of two of them, or \u{H..}.
    bool unicode(uint32_t& cp) {
        if (at('{')) {
            ++i;
            cp = 0;
            size_t n = 0;
            while (more() && hexval(p[i]) >= 0) {
                cp = cp * 16 + static_cast<uint32_t>(hexval(p[i++]));
                if (++n > 8 || cp > CharSet::kMax) return invalid("\\u{...} beyond U+10FFFF");
            }
            if (n == 0 || !at('}')) return invalid("bad \\u{...} escape");
            ++i;
            return true;
        }
        if (!hex(4, cp)) return false;
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 5 < p.size() && p[i] == '\\' && p[i + 1] == 'u') {
            uint32_t lo = 0;
            bool ok = true;
            for (size_t k = 2; k < 6; ++k) {
                const int h = hexval(p[i + k]);
                ok = ok && h >= 0;
                lo = lo * 16 + static_cast<uint32_t>(h < 0 ? 0 : h);
            }
            if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                i += 6;
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                return true;
            }
        }
        if (cp >= 0xD800 && cp <= 0xDFFF) return unsupported("a lone surrogate escape");
        return true;
    }

    // An escape after the backslash: a class (\d ...) or one character, written into `out`.
    bool escape(CharSet& out, bool in_class) {
        if (!more()) return invalid("pattern ends in a backslash");
        const uint32_t c = p[i++];
        uint32_t cp;
        switch (c) {
            case 'd': out = digits(); return true;
            case 'D': out = digits().complement(); return true;
            case 'w': out = word(); return true;
            case 'W': out = word().complement(); return true;
            case 's': out = space(); return true;
            case 'S': out = space().complement(); return true;
            case 'b':
                if (!in_class) return unsupported("\\b (word boundary)");
                out = CharSet::one(0x08);
                return true;
            case 'B': return unsupported("\\B (not a word boundary)");
            case 't': out = CharSet::one('\t'); return true;
            case 'n': out = CharSet::one('\n'); return true;
            case 'r': out = CharSet::one('\r'); return true;
            case 'v': out = CharSet::one(0x0B); return true;
            case 'f': out = CharSet::one(0x0C); return true;
            case '0':
                if (more() && p[i] >= '0' && p[i] <= '9') return unsupported("octal escapes");
                out = CharSet::one(0);
                return true;
            case 'c':
                if (more() && ((p[i] >= 'a' && p[i] <= 'z') || (p[i] >= 'A' && p[i] <= 'Z'))) {
                    out = CharSet::one(p[i++] % 32);
                    return true;
                }
                return unsupported("\\c without a letter");
            case 'x':
                if (!hex(2, cp)) return false;
                out = CharSet::one(cp);
                return true;
            case 'u':
                if (!unicode(cp)) return false;
                out = CharSet::one(cp);
                return true;
            case 'k': return unsupported("named back references");
            case 'p':
            case 'P': return unsupported("Unicode property escapes (\\p{...})");
            default:
                if (c >= '1' && c <= '9') return unsupported("back references");
                if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return invalid("unknown escape");
                out = CharSet::one(c);   // \. \/ \- \$ and the other identity escapes
                return true;
        }
    }

    bool class_atom(CharSet& out, bool& single, uint32_t& cp) {
        single = false;
        if (at('\\')) {
            ++i;
            if (!escape(out, true)) return false;
            single = out.single(cp);
            return true;
        }
        cp = p[i++];
        out = CharSet::one(cp);
        single = true;
        return true;
    }

    bool char_class(CharSet& out) {
        ++i;   // [
        bool negate = false;
        if (at('^')) {
            negate = true;
            ++i;
        }
        CharSet set;
        while (true) {
            if (!more()) return invalid("unterminated character class");
            if (at(']')) {
                ++i;
                break;
            }
            CharSet a;
            bool single_a;
            uint32_t lo;
            if (!class_atom(a, single_a, lo)) return false;
            if (at('-') && i + 1 < p.size() && p[i + 1] != ']') {
                ++i;
                CharSet b;
                bool single_b;
                uint32_t hi;
                if (!class_atom(b, single_b, hi)) return false;
                if (!single_a || !single_b) return invalid("a class escape inside a range");
                if (hi < lo) return invalid("character range out of order");
                set.add(lo, hi);
            } else {
                set.add(a);
            }
        }
        out = negate ? set.complement() : set;
        return true;
    }

    // {n}, {n,}, {n,m} at i, read into min/max; false (i unchanged) when the text there is not a quantifier.
    bool braces(int64_t& mn, int64_t& mx) {
        const size_t save = i;
        if (!at('{')) return false;
        ++i;
        const auto num = [&](int64_t& v) {
            if (!more() || p[i] < '0' || p[i] > '9') return false;
            v = 0;
            while (more() && p[i] >= '0' && p[i] <= '9') {
                v = v * 10 + (p[i++] - '0');
                if (v > 100000000) v = 100000000;
            }
            return true;
        };
        if (!num(mn)) {
            i = save;
            return false;
        }
        mx = mn;
        if (at(',')) {
            ++i;
            if (at('}')) mx = -1;
            else if (!num(mx)) {
                i = save;
                return false;
            }
        }
        if (!at('}')) {
            i = save;
            return false;
        }
        ++i;
        return true;
    }

    bool atom(Node& out) {
        const uint32_t c = p[i];
        if (c == '(') {
            ++i;
            if (at('?')) {
                ++i;
                if (at(':')) {
                    ++i;
                } else if (at('<') && i + 1 < p.size() && p[i + 1] != '=' && p[i + 1] != '!') {
                    ++i;   // a named group: the name is skipped
                    while (more() && !at('>')) ++i;
                    if (!more()) return invalid("unterminated group name");
                    ++i;
                } else if (at('=') || at('!') || at('<')) {
                    return unsupported("look-ahead and look-behind");
                } else {
                    return invalid("unknown group");
                }
            }
            if (!alternation(out)) return false;
            if (!at(')')) return invalid("missing )");
            ++i;
            return true;
        }
        if (c == '[') {
            out.k = Node::set;
            return char_class(out.chars);
        }
        if (c == '.') {
            ++i;
            out.k = Node::set;
            out.chars = line_terminators().complement();
            return true;
        }
        if (c == '^') {
            ++i;
            out.k = Node::bol;
            return true;
        }
        if (c == '$') {
            ++i;
            out.k = Node::eol;
            return true;
        }
        if (c == '\\') {
            ++i;
            out.k = Node::set;
            return escape(out.chars, false);
        }
        if (c == '*' || c == '+' || c == '?') return invalid("nothing to repeat");
        if (c == '{') {
            int64_t a, b;
            if (braces(a, b)) return invalid("nothing to repeat");
        }
        ++i;   // a literal character, also a lone { } ]
        out.k = Node::set;
        out.chars = CharSet::one(c);
        return true;
    }

    bool sequence(Node& out) {
        out.k = Node::seq;
        while (more() && !at('|') && !at(')')) {
            Node a;
            if (!atom(a)) return false;
            int64_t mn, mx;
            bool q = true;
            if (at('*')) mn = 0, mx = -1, ++i;
            else if (at('+')) mn = 1, mx = -1, ++i;
            else if (at('?')) mn = 0, mx = 1, ++i;
            else if (!braces(mn, mx)) q = false;
            if (q) {
                if (a.k == Node::bol || a.k == Node::eol) return unsupported("a repeated anchor");
                if (mx >= 0 && mx < mn) return invalid("numbers out of order in {} quantifier");
                if (mn > 100000 || mx > 100000) return unsupported("a repetition count above 100000");
                if (at('?')) ++i;   // lazy: the same strings
                if (at('*') || at('+') || at('?') || at('{')) {
                    int64_t a2, b2;
                    const size_t save = i;
                    if (!at('{') || braces(a2, b2)) return invalid("nothing to repeat");
                    i = save;
                }
                Node r;
                r.k = Node::rep;
                r.min = mn;
                r.max = mx;
                r.kids.push_back(std::move(a));
                a = std::move(r);
            }
            out.kids.push_back(std::move(a));
        }
        return true;
    }

    bool alternation(Node& out) {
        Node first;
        if (!sequence(first)) return false;
        if (!at('|')) {
            out = std::move(first);
            return true;
        }
        out = Node();
        out.k = Node::alt;
        out.kids.push_back(std::move(first));
        while (at('|')) {
            ++i;
            Node s;
            if (!sequence(s)) return false;
            out.kids.push_back(std::move(s));
        }
        return true;
    }
};

bool has_anchor(const Node& n) {
    if (n.k == Node::bol || n.k == Node::eol) return true;
    for (const Node& k : n.kids)
        if (has_anchor(k)) return true;
    return false;
}

// Splits a top-level alternative into branches: anchors may stand at its ends, and a group that is the whole
// alternative is opened up.
bool branches(Node n, std::vector<Regex::Branch>& out) {
    if (n.k == Node::alt) {
        for (Node& k : n.kids)
            if (!branches(std::move(k), out)) return false;
        return true;
    }
    if (n.k != Node::seq) {
        Node s;
        s.k = Node::seq;
        s.kids.push_back(std::move(n));
        n = std::move(s);
    }
    Regex::Branch b;
    size_t lo = 0, hi = n.kids.size();
    while (lo < hi && n.kids[lo].k == Node::bol) b.at_start = true, ++lo;
    while (hi > lo && n.kids[hi - 1].k == Node::eol) b.at_end = true, --hi;
    if (!b.at_start && !b.at_end && hi - lo == 1 && n.kids[lo].k == Node::alt) return branches(std::move(n.kids[lo]), out);
    b.body.k = Node::seq;
    for (size_t k = lo; k < hi; ++k) {
        if (has_anchor(n.kids[k])) return false;
        b.body.kids.push_back(std::move(n.kids[k]));
    }
    out.push_back(std::move(b));
    return true;
}

constexpr int64_t kLenCap = int64_t{1} << 40;

void node_lengths(const Node& n, int64_t& mn, int64_t& mx) {
    switch (n.k) {
        case Node::set: mn = mx = 1; return;
        case Node::bol:
        case Node::eol: mn = mx = 0; return;
        case Node::seq:
            mn = mx = 0;
            for (const Node& k : n.kids) {
                int64_t a, b;
                node_lengths(k, a, b);
                mn = std::min(kLenCap, mn + a);
                mx = mx < 0 || b < 0 ? -1 : std::min(kLenCap, mx + b);
            }
            return;
        case Node::alt:
            mn = kLenCap, mx = 0;
            for (const Node& k : n.kids) {
                int64_t a, b;
                node_lengths(k, a, b);
                mn = std::min(mn, a);
                mx = mx < 0 || b < 0 ? -1 : std::max(mx, b);
            }
            return;
        case Node::rep: {
            int64_t a, b;
            node_lengths(n.kids[0], a, b);
            mn = std::min(kLenCap, a * n.min);
            if (b == 0) mx = 0;
            else if (b < 0 || n.max < 0) mx = -1;
            else mx = std::min(kLenCap, b * n.max);
            return;
        }
    }
}

// ---- the matcher ----

struct Nfa {
    struct St {
        int32_t set = -1;   // >= 0: a character state; -1: a split; -2: the match
        int32_t out = -1, out1 = -1;
    };
    std::vector<St> st;
    std::vector<const CharSet*> sets;
    bool too_big = false;
    static constexpr size_t kCap = 200000;

    int32_t add(St s) {
        if (st.size() >= kCap) {
            too_big = true;
            return 0;
        }
        st.push_back(s);
        return static_cast<int32_t>(st.size() - 1);
    }
    int32_t build(const Node& n, int32_t next) {
        if (too_big) return 0;
        switch (n.k) {
            case Node::set:
                sets.push_back(&n.chars);
                return add({static_cast<int32_t>(sets.size() - 1), next, -1});
            case Node::seq:
                for (size_t k = n.kids.size(); k-- > 0;) next = build(n.kids[k], next);
                return next;
            case Node::alt: {
                int32_t cur = build(n.kids.back(), next);
                for (size_t k = n.kids.size() - 1; k-- > 0;) cur = add({-1, build(n.kids[k], next), cur});
                return cur;
            }
            case Node::rep: {
                int32_t cur = next;
                if (n.max < 0) {
                    const int32_t loop = add({-1, -1, next});
                    if (too_big) return 0;
                    st[loop].out = build(n.kids[0], loop);
                    cur = loop;
                } else {
                    for (int64_t k = n.min; k < n.max && !too_big; ++k) cur = add({-1, build(n.kids[0], cur), next});
                }
                for (int64_t k = 0; k < n.min && !too_big; ++k) cur = build(n.kids[0], cur);
                return cur;
            }
            default: return next;
        }
    }
};

void closure(const Nfa& a, int32_t s, std::vector<int32_t>& list, std::vector<uint32_t>& mark, uint32_t gen) {
    std::vector<int32_t> todo{s};
    while (!todo.empty()) {
        const int32_t x = todo.back();
        todo.pop_back();
        if (x < 0 || mark[x] == gen) continue;
        mark[x] = gen;
        if (a.st[x].set == -1) {
            todo.push_back(a.st[x].out1);
            todo.push_back(a.st[x].out);
        } else {
            list.push_back(x);
        }
    }
}

bool search_branch(const Regex::Branch& b, std::string_view s, bool& known) {
    Nfa a;
    const int32_t match = a.add({-2, -1, -1});
    const int32_t start = a.build(b.body, match);
    if (a.too_big) {
        known = false;
        return false;
    }
    std::vector<uint32_t> mark(a.st.size(), 0);
    uint32_t gen = 1;
    std::vector<int32_t> cur, next;
    closure(a, start, cur, mark, gen);
    size_t i = 0;
    while (true) {
        for (int32_t x : cur)
            if (x == match && (!b.at_end || i == s.size())) return true;
        if (i >= s.size()) return false;
        uint32_t cp;
        if (!gw::next_utf8(s, i, cp)) return false;
        ++gen;
        next.clear();
        for (int32_t x : cur)
            if (a.st[x].set >= 0 && a.sets[a.st[x].set]->has(cp)) closure(a, a.st[x].out, next, mark, gen);
        if (!b.at_start) closure(a, start, next, mark, gen);
        cur.swap(next);
    }
}

}  // namespace

Status parse(std::string_view pattern, Regex& out, std::string& why) {
    Parser ps;
    for (size_t i = 0; i < pattern.size();) {
        uint32_t cp;
        if (!gw::next_utf8(pattern, i, cp)) {
            why = "the pattern is not UTF-8";
            return Status::invalid;
        }
        ps.p.push_back(cp);
    }
    Node top;
    if (!ps.alternation(top)) {
        why = ps.why;
        return ps.st;
    }
    if (ps.more()) {
        why = "unmatched )";
        return Status::invalid;
    }
    out = Regex();
    if (!branches(std::move(top), out.branches)) {
        why = "an anchor (^ or $) inside the pattern";
        return Status::unsupported;
    }
    return Status::ok;
}

void lengths(const Regex& re, int64_t& min, int64_t& max) {
    min = kLenCap, max = 0;
    for (const Regex::Branch& b : re.branches) {
        int64_t a, c;
        node_lengths(b.body, a, c);
        if (!b.at_start || !b.at_end) c = -1;
        min = std::min(min, a);
        max = max < 0 || c < 0 ? -1 : std::max(max, c);
    }
    if (re.branches.empty()) min = 0;
}

bool clamp_lengths(Regex& re, int64_t min, int64_t max) {
    std::vector<Regex::Branch> work = re.branches, kept;
    for (Regex::Branch& b : work) {
        if (!b.at_start || !b.at_end) return false;
        int64_t bmin, bmax;
        node_lengths(b.body, bmin, bmax);
        if (bmin == bmax) {   // one length: the branch stays or goes whole
            if (bmin >= min && (max < 0 || bmin <= max)) kept.push_back(std::move(b));
            continue;
        }
        // the one part of varying length must be a repeated character set; the rest has one length
        Node* var = nullptr;
        int64_t fixed = 0;
        if (b.body.k == Node::rep) {
            var = &b.body;
        } else if (b.body.k == Node::seq) {
            for (Node& k : b.body.kids) {
                int64_t a, c;
                node_lengths(k, a, c);
                if (a == c) {
                    fixed += a;
                } else if (var) {
                    return false;
                } else {
                    var = &k;
                }
            }
        }
        if (!var || var->k != Node::rep || var->kids[0].k != Node::set) return false;
        const int64_t lo = std::max(var->min, min - fixed);
        int64_t hi = var->max;
        if (max >= 0) hi = hi < 0 ? max - fixed : std::min(hi, max - fixed);
        if (hi >= 0 && lo > hi) continue;
        var->min = lo;
        var->max = hi;
        kept.push_back(std::move(b));
    }
    re.branches = std::move(kept);
    return true;
}

bool search(const Regex& re, std::string_view s, bool& known) {
    known = true;
    for (const Regex::Branch& b : re.branches) {
        if (search_branch(b, s, known)) return true;
        if (!known) return false;
    }
    return false;
}

// ---- formats ----

#define RX_DATE                                                                                                    \
    "(?:[0-9]{4}-(?:(?:0[13578]|1[02])-(?:0[1-9]|[12][0-9]|3[01])|(?:0[469]|11)-(?:0[1-9]|[12][0-9]|30)|02-(?:0[1-9]|" \
    "1[0-9]|2[0-8]))|(?:[0-9]{2}(?:[02468][48]|[13579][26]|[2468]0)|(?:[02468][048]|[13579][26])00)-02-29)"
#define RX_TIME                                                                                                    \
    "(?:(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](?:\\.[0-9]{1,9})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9]))"
#define RX_N "[0-9]{1,9}"
#define RX_DUR_TIME "T(?:" RX_N "H(?:" RX_N "M(?:" RX_N "S)?)?|" RX_N "M(?:" RX_N "S)?|" RX_N "S)"
#define RX_DURATION                                                                                                \
    "P(?:(?:" RX_N "D|" RX_N "M(?:" RX_N "D)?|" RX_N "Y(?:" RX_N "M(?:" RX_N "D)?)?)(?:" RX_DUR_TIME ")?|" RX_DUR_TIME \
    "|" RX_N "W)"
#define RX_L63 "[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
#define RX_L30 "[A-Za-z0-9](?:[A-Za-z0-9-]{0,28}[A-Za-z0-9])?"
#define RX_HOST "(?:" RX_L63 "(?:\\." RX_L30 "){0,6})"
#define RX_ATOM "[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+"
#define RX_EMAIL RX_ATOM "(?:\\." RX_ATOM ")*@" RX_HOST
#define RX_OCT "(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
#define RX_IPV4 "(?:" RX_OCT "(?:\\." RX_OCT "){3})"
#define RX_H16 "[0-9A-Fa-f]{1,4}"
#define RX_LS32 "(?:" RX_H16 ":" RX_H16 "|" RX_IPV4 ")"
#define RX_IPV6                                                                       \
    "(?:(?:" RX_H16 ":){6}" RX_LS32 "|::(?:" RX_H16 ":){5}" RX_LS32 "|(?:" RX_H16 ")?::(?:" RX_H16 \
    ":){4}" RX_LS32 "|(?:(?:" RX_H16 ":){0,1}" RX_H16 ")?::(?:" RX_H16 ":){3}" RX_LS32           \
    "|(?:(?:" RX_H16 ":){0,2}" RX_H16 ")?::(?:" RX_H16 ":){2}" RX_LS32 "|(?:(?:" RX_H16 ":){0,3}" \
    RX_H16 ")?::" RX_H16 ":" RX_LS32 "|(?:(?:" RX_H16 ":){0,4}" RX_H16 ")?::" RX_LS32          \
    "|(?:(?:" RX_H16 ":){0,5}" RX_H16 ")?::" RX_H16 "|(?:(?:" RX_H16 ":){0,6}" RX_H16 ")?::)"
#define RX_UUID "[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}"
#define RX_PCT "%[0-9A-Fa-f]{2}"
#define RX_PCHAR "(?:[A-Za-z0-9._~!$&'()*+,;=:@-]|" RX_PCT ")"
#define RX_AUTH                                                                                                     \
    "(?:(?:[A-Za-z0-9._~!$&'()*+,;=:-]|" RX_PCT ")*@)?(?:\\[" RX_IPV6 "\\]|(?:[A-Za-z0-9._~!$&'()*+,;=-]|" RX_PCT \
    ")*)(?::[0-9]*)?"
// RFC 3986: hier-part / relative-part are "//" authority path-abempty, path-absolute, path-rootless (path-noscheme
// in a relative reference) or path-empty.
#define RX_ABEMPTY "(?:/" RX_PCHAR "*)*"
#define RX_ABSOLUTE "/(?:" RX_PCHAR "+" RX_ABEMPTY ")?"
#define RX_TAIL "(?:\\?(?:" RX_PCHAR "|[/?])*)?(?:#(?:" RX_PCHAR "|[/?])*)?"
#define RX_URI                                                                                                     \
    "(?:[A-Za-z][A-Za-z0-9+.-]*:(?://" RX_AUTH RX_ABEMPTY "|" RX_ABSOLUTE "|" RX_PCHAR "+" RX_ABEMPTY ")?" RX_TAIL \
    ")"
#define RX_SEGNC "(?:[A-Za-z0-9._~!$&'()*+,;=@-]|" RX_PCT ")+"
#define RX_RELREF "(?:(?://" RX_AUTH RX_ABEMPTY "|" RX_ABSOLUTE "|" RX_SEGNC RX_ABEMPTY ")?" RX_TAIL ")"
#define RX_JPTR "(?:/(?:[^~/]|~[01])*)*"

const char* format_pattern(std::string_view format) {
    static const std::unordered_map<std::string_view, const char*> kFormats = {
        {"date", "^" RX_DATE "$"},
        {"time", "^" RX_TIME "$"},
        {"date-time", "^" RX_DATE "T" RX_TIME "$"},
        {"duration", "^" RX_DURATION "$"},
        {"email", "^" RX_EMAIL "$"},
        {"hostname", "^" RX_HOST "$"},
        {"ipv4", "^" RX_IPV4 "$"},
        {"ipv6", "^" RX_IPV6 "$"},
        {"uuid", "^" RX_UUID "$"},
        {"uri", "^" RX_URI "$"},
        {"uri-reference", "^(?:" RX_URI "|" RX_RELREF ")$"},
        {"json-pointer", "^" RX_JPTR "$"},
        {"relative-json-pointer", "^(?:0|[1-9][0-9]*)(?:#|" RX_JPTR ")$"},
    };
    auto it = kFormats.find(format);
    return it == kFormats.end() ? nullptr : it->second;
}

}  // namespace fp4::grammar::rx
