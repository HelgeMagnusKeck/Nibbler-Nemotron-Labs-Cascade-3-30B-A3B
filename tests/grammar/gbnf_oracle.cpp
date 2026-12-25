// gbnf_oracle.cpp - the reference recognizer (gbnf_oracle.h): the GBNF text is read into expression trees, lowered
// into plain productions (a repetition becomes a chain of optional nonterminals), and an Earley parser runs over the
// input bytes. Nothing here is fast; everything is meant to be checked by reading.
#include "tests/grammar/gbnf_oracle.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace fp4::grammar::oracle {

namespace {

constexpr uint32_t kMaxCp = 0x10FFFF;

using RangeList = std::vector<std::pair<uint32_t, uint32_t>>;

// Sorted, merged, surrogates removed: the code points a UTF-8 character can have.
RangeList normalize(RangeList r) {
    RangeList cut;
    for (auto [lo, hi] : r) {
        if (lo > hi) continue;
        hi = std::min(hi, kMaxCp);
        if (lo < 0xD800 && hi >= 0xD800) cut.push_back({lo, 0xD7FF});
        if (hi > 0xDFFF && lo <= 0xDFFF) cut.push_back({0xE000, hi});
        if (hi < 0xD800 || lo > 0xDFFF) cut.push_back({lo, hi});
    }
    std::sort(cut.begin(), cut.end());
    RangeList out;
    for (auto [lo, hi] : cut) {
        if (!out.empty() && lo <= out.back().second + 1) out.back().second = std::max(out.back().second, hi);
        else out.push_back({lo, hi});
    }
    return out;
}

RangeList complement(const RangeList& r) {
    RangeList out;
    uint32_t next = 0;
    for (auto [lo, hi] : r) {
        if (lo > next) out.push_back({next, lo - 1});
        next = hi + 1;
    }
    if (next <= kMaxCp) out.push_back({next, kMaxCp});
    return normalize(out);
}

void put_utf8(uint32_t cp, std::string& out) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// One UTF-8 character at the start of s (bytes), or false. The rules of RFC 3629: no overlong forms, no surrogates,
// nothing above U+10FFFF.
bool get_utf8(std::string_view s, size_t& i, uint32_t& cp) {
    const auto b = [&](size_t k) { return static_cast<uint8_t>(s[k]); };
    const uint8_t lead = b(i);
    size_t n;
    if (lead < 0x80) {
        cp = lead;
        ++i;
        return true;
    }
    if (lead >= 0xC2 && lead <= 0xDF) n = 2, cp = lead & 0x1F;
    else if (lead >= 0xE0 && lead <= 0xEF) n = 3, cp = lead & 0x0F;
    else if (lead >= 0xF0 && lead <= 0xF4) n = 4, cp = lead & 0x07;
    else return false;
    if (i + n > s.size()) return false;
    for (size_t k = 1; k < n; ++k) {
        if ((b(i + k) & 0xC0) != 0x80) return false;
        cp = cp << 6 | (b(i + k) & 0x3F);
    }
    const uint32_t min_cp[] = {0, 0, 0x80, 0x800, 0x10000};
    if (cp < min_cp[n] || cp > kMaxCp || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
    i += n;
    return true;
}

// ---- the dialect read into trees ----

// sloop: a state loop "@{min,max} name"; next: a round's marker "@name" (the last part of a state rule's alternative).
struct Node {
    enum Kind : uint8_t { alt, seq, lit, cls, tok, ref, rep, sloop, next } k = seq;
    std::vector<Node> kids;
    std::string bytes;   // lit
    RangeList ranges;    // cls, complement already taken
    std::string name;    // ref, sloop, next
    int32_t id = 0;      // tok
    int min = 0, max = 0;   // rep, sloop; max -1: no limit
};

bool is_name_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
}

}  // namespace

struct Loader {
    std::string_view s;
    size_t i = 0;
    std::string err;

    bool fail(const char* what) {
        if (err.empty()) {
            size_t line = 1, col = 1;
            for (size_t k = 0; k < i && k < s.size(); ++k) {
                if (s[k] == '\n') ++line, col = 1;
                else ++col;
            }
            char buf[160];
            std::snprintf(buf, sizeof buf, "line %zu column %zu: %s", line, col, what);
            err = buf;
        }
        return false;
    }

    void skip() {
        while (i < s.size()) {
            if (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r') {
                ++i;
            } else if (s[i] == '#') {
                while (i < s.size() && s[i] != '\n') ++i;
            } else {
                break;
            }
        }
    }

    bool name(std::string& out) {
        const size_t b = i;
        while (i < s.size() && is_name_char(s[i])) ++i;
        out.assign(s.substr(b, i - b));
        return i > b;
    }

    // A rule definition starts here: name, then "::=".
    bool at_rule() {
        const size_t save = i;
        std::string n;
        bool yes = false;
        if (name(n)) {
            skip();
            yes = s.substr(i, 3) == "::=";
        }
        i = save;
        return yes;
    }

    bool hex(int digits, uint32_t& v) {
        v = 0;
        for (int d = 0; d < digits; ++d) {
            if (i >= s.size()) return fail("escape cut off");
            const char c = s[i++];
            uint32_t x;
            if (c >= '0' && c <= '9') x = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') x = static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') x = static_cast<uint32_t>(c - 'A' + 10);
            else return fail("bad hex digit");
            v = v * 16 + x;
        }
        return true;
    }

    // One escape after the backslash. `byte`: \xHH gave a byte (in a literal); otherwise `cp` is a code point.
    bool escape(uint32_t& cp, bool& byte) {
        byte = false;
        if (i >= s.size()) return fail("escape cut off");
        const char c = s[i++];
        switch (c) {
            case 'n': cp = '\n'; return true;
            case 'r': cp = '\r'; return true;
            case 't': cp = '\t'; return true;
            case '\\': cp = '\\'; return true;
            case '"': cp = '"'; return true;
            case '[': cp = '['; return true;
            case ']': cp = ']'; return true;
            case 'x': byte = true; return hex(2, cp);
            case 'u': return hex(4, cp);
            case 'U': return hex(8, cp);
            default: return fail("unknown escape");
        }
    }

    bool literal(Node& n) {
        n.k = Node::lit;
        ++i;   // "
        while (true) {
            if (i >= s.size()) return fail("literal not closed");
            const char c = s[i];
            if (c == '"') {
                ++i;
                return true;
            }
            if (c == '\\') {
                ++i;
                uint32_t cp;
                bool byte;
                if (!escape(cp, byte)) return false;
                if (byte) {
                    n.bytes += static_cast<char>(cp);
                } else {
                    if (cp > kMaxCp || (cp >= 0xD800 && cp <= 0xDFFF)) return fail("escape is no character");
                    put_utf8(cp, n.bytes);
                }
                continue;
            }
            n.bytes += c;
            ++i;
        }
    }

    bool class_char(uint32_t& cp) {
        if (s[i] == '\\') {
            ++i;
            bool byte;
            if (!escape(cp, byte)) return false;   // \xHH in a class is the code point U+00HH
        } else if (!get_utf8(s, i, cp)) {
            return fail("class holds bytes that are not UTF-8");
        }
        if (cp > kMaxCp) return fail("code point too large");
        return true;
    }

    bool char_class(Node& n) {
        n.k = Node::cls;
        ++i;   // [
        bool negate = false;
        if (i < s.size() && s[i] == '^') {
            negate = true;
            ++i;
        }
        RangeList r;
        bool first = true;
        while (true) {
            if (i >= s.size()) return fail("class not closed");
            if (s[i] == ']') {
                ++i;
                break;
            }
            uint32_t lo;
            if (s[i] == '-' && (first || (i + 1 < s.size() && s[i + 1] == ']'))) {
                lo = '-';
                ++i;
            } else if (!class_char(lo)) {
                return false;
            }
            first = false;
            uint32_t hi = lo;
            if (i + 1 < s.size() && s[i] == '-' && s[i + 1] != ']') {
                ++i;
                if (!class_char(hi)) return false;
                if (hi < lo) return fail("class range backwards");
            }
            r.push_back({lo, hi});
        }
        n.ranges = negate ? complement(normalize(r)) : normalize(r);
        return true;
    }

    bool number(int& v) {
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("number expected");
        long long x = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            x = x * 10 + (s[i++] - '0');
            if (x > 100000000) return fail("repetition count too large");
        }
        v = static_cast<int>(x);
        return true;
    }

    bool factor(Node& n) {
        const char c = s[i];
        if (c == '"') {
            if (!literal(n)) return false;
        } else if (c == '[') {
            if (!char_class(n)) return false;
        } else if (c == '.') {
            ++i;
            n.k = Node::cls;
            n.ranges = normalize({{0, kMaxCp}});
        } else if (c == '<' && s.substr(i, 2) == "<[") {
            i += 2;
            int id;
            if (!number(id)) return false;
            if (s.substr(i, 2) != "]>") return fail("token terminal not closed");
            i += 2;
            n.k = Node::tok;
            n.id = id;
        } else if (c == '(') {
            ++i;
            if (!alternatives(n)) return false;
            skip();
            if (i >= s.size() || s[i] != ')') return fail("')' expected");
            ++i;
        } else if (is_name_char(c)) {
            n.k = Node::ref;
            name(n.name);
        } else if (c == '@') {
            ++i;
            n.k = Node::next;
            if (i < s.size() && s[i] == '{') {
                ++i;
                skip();
                if (!number(n.min)) return false;
                skip();
                n.max = n.min;
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    skip();
                    if (i < s.size() && s[i] == '}') n.max = -1;
                    else if (!number(n.max)) return false;
                    skip();
                }
                if (i >= s.size() || s[i] != '}') return fail("'}' expected");
                ++i;
                if (n.max >= 0 && n.max < n.min) return fail("state loop {m,n} with n < m");
                skip();
                n.k = Node::sloop;
            }
            if (!name(n.name)) return fail("state rule name expected after '@'");
            return true;   // no suffixes
        } else {
            return fail("unexpected character");
        }
        // suffixes
        while (i < s.size()) {
            const char q = s[i];
            int mn, mx;
            if (q == '?') mn = 0, mx = 1, ++i;
            else if (q == '*') mn = 0, mx = -1, ++i;
            else if (q == '+') mn = 1, mx = -1, ++i;
            else if (q == '{') {
                ++i;
                skip();
                if (!number(mn)) return false;
                skip();
                mx = mn;
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    skip();
                    if (i < s.size() && s[i] == '}') mx = -1;
                    else if (!number(mx)) return false;
                    skip();
                }
                if (i >= s.size() || s[i] != '}') return fail("'}' expected");
                ++i;
                if (mx >= 0 && mx < mn) return fail("repetition {m,n} with n < m");
            } else {
                break;
            }
            Node r;
            r.k = Node::rep;
            r.min = mn;
            r.max = mx;
            r.kids.push_back(std::move(n));
            n = std::move(r);
        }
        return true;
    }

    bool sequence(Node& n) {
        n.k = Node::seq;
        while (true) {
            skip();
            if (i >= s.size() || s[i] == '|' || s[i] == ')' || at_rule()) return true;
            Node f;
            if (!factor(f)) return false;
            n.kids.push_back(std::move(f));
        }
    }

    bool alternatives(Node& n) {
        n.k = Node::alt;
        while (true) {
            Node q;
            if (!sequence(q)) return false;
            n.kids.push_back(std::move(q));
            skip();
            if (i < s.size() && s[i] == '|') {
                ++i;
                continue;
            }
            return true;
        }
    }
};

bool Grammar::Ranges::has(uint32_t cp) const {
    auto it = std::upper_bound(r.begin(), r.end(), std::make_pair(cp, kMaxCp + 1));
    return it != r.begin() && std::prev(it)->second >= cp;
}

namespace {

bool nullable_node(const Node& n, const std::unordered_map<std::string, bool>& rule_null) {
    switch (n.k) {
        case Node::lit: return n.bytes.empty();
        case Node::cls:
        case Node::tok: return false;
        case Node::ref: {
            auto it = rule_null.find(n.name);
            return it != rule_null.end() && it->second;
        }
        case Node::seq:
            for (const Node& k : n.kids)
                if (!nullable_node(k, rule_null)) return false;
            return true;
        case Node::alt:
            for (const Node& k : n.kids)
                if (nullable_node(k, rule_null)) return true;
            return false;
        case Node::rep: return n.min == 0 || nullable_node(n.kids[0], rule_null);
        case Node::sloop:
        case Node::next: {   // a state loop as its first state (its rounds read something), a marker as its state
            if (n.k == Node::sloop && n.min > 0 && n.max != 0) return false;
            auto it = rule_null.find(n.name);
            return it != rule_null.end() && it->second;
        }
    }
    return false;
}

// The rules that can come first in n (through parts that may match nothing).
void left_refs(const Node& n, const std::unordered_map<std::string, bool>& rule_null, std::vector<std::string>& out) {
    switch (n.k) {
        case Node::ref:
        case Node::sloop:   // its first state's rounds and ways out (the latter not first after a round: an over-guess)
        case Node::next: out.push_back(n.name); return;
        case Node::seq:
            for (const Node& k : n.kids) {
                left_refs(k, rule_null, out);
                if (!nullable_node(k, rule_null)) return;
            }
            return;
        case Node::alt:
            for (const Node& k : n.kids) left_refs(k, rule_null, out);
            return;
        case Node::rep:
            if (n.max != 0) left_refs(n.kids[0], rule_null, out);
            return;
        default: return;
    }
}

}  // namespace

bool Grammar::load(std::string_view gbnf, std::string& err, std::string_view start, bool check_left_recursion) {
    *this = Grammar();
    Loader ld;
    ld.s = gbnf;
    std::vector<std::pair<std::string, Node>> rules;
    std::unordered_map<std::string, int32_t> index;
    while (true) {
        ld.skip();
        if (ld.i >= gbnf.size()) break;
        std::string n;
        if (!ld.name(n)) {
            ld.fail("rule name expected");
            err = ld.err;
            return false;
        }
        ld.skip();
        if (gbnf.substr(ld.i, 3) != "::=") {
            ld.fail("'::=' expected");
            err = ld.err;
            return false;
        }
        ld.i += 3;
        Node body;
        if (!ld.alternatives(body)) {
            err = ld.err;
            return false;
        }
        if (!index.emplace(n, static_cast<int32_t>(rules.size())).second) {
            err = "rule '" + n + "' defined twice";
            return false;
        }
        rules.emplace_back(std::move(n), std::move(body));
    }
    user_rules_ = rules.size();
    if (!index.count(std::string(start))) {
        err = "no rule '" + std::string(start) + "'";
        return false;
    }
    // undefined names
    std::vector<const Node*> todo;
    for (auto& [n, body] : rules) todo.push_back(&body);
    while (!todo.empty()) {
        const Node* n = todo.back();
        todo.pop_back();
        if ((n->k == Node::ref || n->k == Node::sloop || n->k == Node::next) && !index.count(n->name)) {
            err = "undefined rule '" + n->name + "'";
            return false;
        }
        for (const Node& k : n->kids) todo.push_back(&k);
    }
    // left recursion among the rules as written
    if (check_left_recursion) {
        std::unordered_map<std::string, bool> rule_null;
        for (bool changed = true; changed;) {
            changed = false;
            for (auto& [n, body] : rules)
                if (!rule_null[n] && nullable_node(body, rule_null)) rule_null[n] = changed = true;
        }
        std::vector<std::vector<int32_t>> edges(rules.size());
        for (size_t r = 0; r < rules.size(); ++r) {
            std::vector<std::string> first;
            left_refs(rules[r].second, rule_null, first);
            for (const std::string& f : first) edges[r].push_back(index[f]);
        }
        std::vector<int> color(rules.size(), 0);   // 0 new, 1 on the path, 2 done
        std::vector<std::pair<int32_t, size_t>> stack;
        for (size_t r0 = 0; r0 < rules.size(); ++r0) {
            if (color[r0]) continue;
            stack.push_back({static_cast<int32_t>(r0), 0});
            color[r0] = 1;
            while (!stack.empty()) {
                auto& [r, e] = stack.back();
                if (e < edges[r].size()) {
                    const int32_t t = edges[r][e++];
                    if (color[t] == 1) {
                        err = "rule '" + rules[t].first + "' recurses on its left";
                        return false;
                    }
                    if (color[t] == 0) {
                        color[t] = 1;
                        stack.push_back({t, 0});
                    }
                } else {
                    color[r] = 2;
                    stack.pop_back();
                }
            }
        }
    }

    // lowering: rule r is nonterminal r; more nonterminals follow for groups and repetitions
    int32_t nts = static_cast<int32_t>(rules.size());
    std::map<std::pair<std::pair<int, int32_t>, int>, int32_t> chains;   // (symbol, count) -> optional chain
    const auto new_prod = [&](int32_t lhs, std::vector<Sym> rhs, bool loop) {
        prods_.push_back({lhs, loop, std::move(rhs)});
    };
    std::vector<Sym> scratch;
    // Appends the symbols of n to out.
    // the state rules: what state loops start in and markers go on in; they get no productions of their own
    std::vector<bool> is_state(rules.size(), false);
    {
        std::vector<const Node*> todo2;
        for (auto& [n, body] : rules) todo2.push_back(&body);
        while (!todo2.empty()) {
            const Node* n = todo2.back();
            todo2.pop_back();
            if (n->k == Node::sloop || n->k == Node::next) is_state[static_cast<size_t>(index[n->name])] = true;
            for (const Node& k : n->kids) todo2.push_back(&k);
        }
    }
    struct Lower {
        Grammar& g;
        int32_t& nts;
        std::unordered_map<std::string, int32_t>& index;
        std::map<std::pair<std::pair<int, int32_t>, int>, int32_t>& chains;
        const decltype(new_prod)& prod;
        const std::vector<std::pair<std::string, Node>>& rules;
        // per state rule: its rounds (the text before the marker as one symbol, the state after) and its ways out
        struct State {
            bool read = false;
            std::vector<std::pair<Sym, int32_t>> rounds;
            std::vector<Sym> exits;
        };
        std::vector<State> states = std::vector<State>(rules.size());
        std::map<std::tuple<int, int, int32_t>, int32_t> loops;   // (min, max, first state) -> its nonterminal

        State& state(int32_t r) {
            State& st = states[static_cast<size_t>(r)];
            if (st.read) return st;
            st.read = true;
            std::vector<const Node*> alts, todo{&rules[static_cast<size_t>(r)].second};
            while (!todo.empty()) {   // nested alternatives flattened
                const Node* n = todo.back();
                todo.pop_back();
                if (n->k == Node::alt) {
                    for (auto it = n->kids.rbegin(); it != n->kids.rend(); ++it) todo.push_back(&*it);
                } else if (n->k == Node::seq && n->kids.size() == 1 && n->kids[0].k == Node::alt) {
                    todo.push_back(&n->kids[0]);
                } else {
                    alts.push_back(n);
                }
            }
            for (const Node* a : alts) {
                if (a->k == Node::seq && !a->kids.empty() && a->kids.back().k == Node::next) {
                    Node body;
                    body.k = Node::seq;
                    body.kids.assign(a->kids.begin(), a->kids.end() - 1);
                    st.rounds.push_back({single(body), index[a->kids.back().name]});
                } else {
                    st.exits.push_back(single(*a));
                }
            }
            return st;
        }
        // N(i, t) ::= way out of t (i >= min) | round of t, N(i + 1, its state) (i < max; past min the count stays)
        Sym state_loop(const Node& n) {
            const int32_t first = index[n.name];
            const auto key = std::make_tuple(n.min, n.max, first);
            if (auto it = loops.find(key); it != loops.end()) return {Sym::nt, it->second};
            std::map<std::pair<int, int32_t>, int32_t> lattice;
            std::vector<std::pair<int, int32_t>> todo;
            const auto at = [&](int i, int32_t t) {
                auto [it, fresh] = lattice.try_emplace({i, t}, nts);
                if (fresh) ++nts, todo.push_back({i, t});
                return it->second;
            };
            const int32_t top = at(0, first);
            loops.emplace(key, top);
            while (!todo.empty()) {
                const auto [i, t] = todo.back();
                todo.pop_back();
                const int32_t nt = lattice[{i, t}];
                State& st = state(t);
                if (i >= n.min || n.max == 0)
                    for (const Sym& x : st.exits) prod(nt, {x}, false);
                if (n.max < 0 || i < n.max)
                    for (const auto& [x, to] : st.rounds) {
                        const int ni = n.max < 0 ? std::min(i + 1, n.min) : i + 1;
                        prod(nt, {x, {Sym::nt, at(ni, to)}}, true);
                    }
            }
            return {Sym::nt, top};
        }

        Sym single(const Node& n) {
            std::vector<Sym> rhs;
            seq(n, rhs);
            if (rhs.size() == 1) return rhs[0];
            const int32_t nt = nts++;
            prod(nt, std::move(rhs), false);
            return {Sym::nt, nt};
        }
        // ε | x chain(count - 1)
        Sym chain(Sym x, int count) {
            const auto key = std::make_pair(std::make_pair(static_cast<int>(x.kind), x.v), count);
            auto it = chains.find(key);
            if (it != chains.end()) return {Sym::nt, it->second};
            const int32_t nt = nts++;
            chains[key] = nt;
            prod(nt, {}, false);
            if (count == 1) prod(nt, {x}, true);
            else prod(nt, {x, chain(x, count - 1)}, true);
            return {Sym::nt, nt};
        }
        void seq(const Node& n, std::vector<Sym>& out) {
            switch (n.k) {
                case Node::lit:
                    for (char c : n.bytes) out.push_back({Sym::byte, static_cast<uint8_t>(c)});
                    return;
                case Node::cls:
                    g.classes_.push_back({n.ranges});
                    out.push_back({Sym::cls, static_cast<int32_t>(g.classes_.size() - 1)});
                    return;
                case Node::tok: out.push_back({Sym::tok, n.id}); return;
                case Node::ref: out.push_back({Sym::nt, index[n.name]}); return;
                case Node::seq:
                    for (const Node& k : n.kids) seq(k, out);
                    return;
                case Node::alt: {
                    if (n.kids.size() == 1) {
                        seq(n.kids[0], out);
                        return;
                    }
                    const int32_t nt = nts++;
                    for (const Node& k : n.kids) {
                        std::vector<Sym> rhs;
                        seq(k, rhs);
                        prod(nt, std::move(rhs), false);
                    }
                    out.push_back({Sym::nt, nt});
                    return;
                }
                case Node::sloop: out.push_back(state_loop(n)); return;
                case Node::next: return;   // only in state rules, which are read by state()
                case Node::rep: {
                    const Sym x = single(n.kids[0]);
                    for (int c = 0; c < n.min; ++c) out.push_back(x);
                    if (n.max < 0) {   // L ::= ε | L x
                        const int32_t nt = nts++;
                        prod(nt, {}, false);
                        prod(nt, {{Sym::nt, nt}, x}, true);
                        out.push_back({Sym::nt, nt});
                    } else if (n.max > n.min) {
                        out.push_back(chain(x, n.max - n.min));
                    }
                    return;
                }
            }
        }
    } lower{*this, nts, index, chains, new_prod, rules};
    for (size_t r = 0; r < rules.size(); ++r) {
        if (is_state[r]) continue;
        const Node& body = rules[r].second;
        if (body.k == Node::alt) {
            for (const Node& k : body.kids) {
                std::vector<Sym> rhs;
                lower.seq(k, rhs);
                new_prod(static_cast<int32_t>(r), std::move(rhs), false);
            }
        } else {
            std::vector<Sym> rhs;
            lower.seq(body, rhs);
            new_prod(static_cast<int32_t>(r), std::move(rhs), false);
        }
    }
    const int32_t top = nts++;
    new_prod(top, {{Sym::nt, index[std::string(start)]}}, false);
    if (prods_.size() >= (1u << 22)) {
        err = "grammar too large for the oracle";
        return false;
    }
    for (const Prod& p : prods_)
        if (p.rhs.size() >= (1u << 14)) {
            err = "sequence too long for the oracle";
            return false;
        }

    // productive nonterminals; productions through others are dropped
    std::vector<bool> productive(static_cast<size_t>(nts), false);
    for (bool changed = true; changed;) {
        changed = false;
        for (const Prod& p : prods_) {
            if (productive[p.lhs]) continue;
            bool ok = true;
            for (const Sym& x : p.rhs) ok = ok && (x.kind != Sym::nt || productive[x.v]);
            if (ok) productive[p.lhs] = changed = true;
        }
    }
    if (!productive[top]) {
        err = "rule '" + std::string(start) + "' derives no finite text";
        return false;
    }
    std::vector<Prod> kept;
    for (Prod& p : prods_) {
        bool ok = productive[p.lhs];
        for (const Sym& x : p.rhs) ok = ok && (x.kind != Sym::nt || productive[x.v]);
        if (ok) kept.push_back(std::move(p));
    }
    prods_ = std::move(kept);
    by_lhs_.assign(static_cast<size_t>(nts), {});
    for (size_t p = 0; p < prods_.size(); ++p) {
        by_lhs_[prods_[p].lhs].push_back(static_cast<int32_t>(p));
        if (prods_[p].lhs == top) start_prod_ = static_cast<int32_t>(p);
    }
    nullable_.assign(static_cast<size_t>(nts), false);
    for (bool changed = true; changed;) {
        changed = false;
        for (const Prod& p : prods_) {
            if (nullable_[p.lhs]) continue;
            bool ok = true;
            for (const Sym& x : p.rhs) ok = ok && x.kind == Sym::nt && nullable_[x.v];
            if (ok) nullable_[p.lhs] = changed = true;
        }
    }
    constexpr int32_t kInf = 1 << 30;
    height_.assign(static_cast<size_t>(nts), kInf);
    for (bool changed = true; changed;) {
        changed = false;
        for (const Prod& p : prods_) {
            int32_t h = 0;
            for (const Sym& x : p.rhs) h = std::max(h, x.kind == Sym::nt ? height_[x.v] : 0);
            if (h < kInf && h + 1 < height_[p.lhs]) {
                height_[p.lhs] = h + 1;
                changed = true;
            }
        }
    }
    return true;
}

// The class terminal at input position k: a whole character in the class (len set), or, when the input ends inside
// a character, whether some character in the class begins with those bytes (cut_ok).
bool Grammar::scan_class(const Ranges& c, std::span<const int32_t> in, size_t k, size_t& len, bool& cut_ok) const {
    cut_ok = false;
    if (k >= in.size() || in[k] < 0 || in[k] > 255) return false;
    const auto lead = static_cast<uint8_t>(in[k]);
    size_t n;
    uint32_t cp;
    uint8_t lo2 = 0x80, hi2 = 0xBF;   // the second byte's range
    if (lead < 0x80) n = 1, cp = lead;
    else if (lead >= 0xC2 && lead <= 0xDF) n = 2, cp = lead & 0x1F;
    else if (lead >= 0xE0 && lead <= 0xEF) n = 3, cp = lead & 0x0F, lo2 = lead == 0xE0 ? 0xA0 : 0x80, hi2 = lead == 0xED ? 0x9F : 0xBF;
    else if (lead >= 0xF0 && lead <= 0xF4) n = 4, cp = lead & 0x07, lo2 = lead == 0xF0 ? 0x90 : 0x80, hi2 = lead == 0xF4 ? 0x8F : 0xBF;
    else return false;
    const size_t have = std::min(n, in.size() - k);
    for (size_t j = 1; j < have; ++j) {
        if (in[k + j] < 0 || in[k + j] > 255) return false;
        const auto b = static_cast<uint8_t>(in[k + j]);
        if (j == 1 ? (b < lo2 || b > hi2) : (b & 0xC0) != 0x80) return false;
        cp = cp << 6 | (b & 0x3F);
    }
    if (have == n) {
        if (!c.has(cp)) return false;
        len = n;
        return true;
    }
    // cut: the code points that start with these bytes
    uint32_t lo = cp, hi = cp;
    for (size_t j = have; j < n; ++j) {
        const uint8_t bl = j == 1 ? lo2 : 0x80, bh = j == 1 ? hi2 : 0xBF;
        lo = lo << 6 | (bl & 0x3F);
        hi = hi << 6 | (bh & 0x3F);
    }
    for (auto [a, b] : c.r)
        if (a <= hi && b >= lo) {
            cut_ok = true;
            break;
        }
    return false;
}

bool Grammar::run(std::span<const int32_t> in, bool& viable) const {
    struct Item {
        int32_t prod, dot, origin;
    };
    const auto pack = [](const Item& it) {
        return static_cast<uint64_t>(it.prod) << 42 | static_cast<uint64_t>(it.dot) << 28 |
               static_cast<uint64_t>(it.origin);
    };
    const size_t n = in.size();
    std::vector<std::vector<Item>> sets(n + 1);
    std::vector<std::unordered_set<uint64_t>> seen(n + 1);
    std::vector<std::unordered_map<int32_t, std::vector<int32_t>>> waiting(n + 1);
    const auto add = [&](size_t k, Item it) {
        if (!seen[k].insert(pack(it)).second) return;
        const Prod& p = prods_[it.prod];
        if (it.dot < static_cast<int32_t>(p.rhs.size()) && p.rhs[it.dot].kind == Sym::nt)
            waiting[k][p.rhs[it.dot].v].push_back(static_cast<int32_t>(sets[k].size()));
        sets[k].push_back(it);
    };
    viable = false;
    add(0, {start_prod_, 0, 0});
    std::vector<size_t> predicted(by_lhs_.size(), SIZE_MAX);
    for (size_t k = 0; k <= n; ++k) {
        for (size_t i = 0; i < sets[k].size(); ++i) {
            const Item it = sets[k][i];
            const Prod& p = prods_[it.prod];
            if (it.dot == static_cast<int32_t>(p.rhs.size())) {
                auto w = waiting[it.origin].find(p.lhs);
                if (w == waiting[it.origin].end()) continue;
                const std::vector<int32_t>* list = &w->second;   // element references survive a rehash
                for (size_t j = 0; j < list->size(); ++j) {
                    const Item b = sets[it.origin][(*list)[j]];
                    add(k, {b.prod, b.dot + 1, b.origin});
                }
                continue;
            }
            const Sym x = p.rhs[it.dot];
            const Item next{it.prod, it.dot + 1, it.origin};
            switch (x.kind) {
                case Sym::nt:
                    if (predicted[x.v] != k) {
                        predicted[x.v] = k;
                        for (int32_t q : by_lhs_[x.v]) add(k, {q, 0, static_cast<int32_t>(k)});
                    }
                    if (nullable_[x.v]) add(k, next);
                    break;
                case Sym::byte:
                    if (k < n && in[k] == x.v) add(k + 1, next);
                    break;
                case Sym::tok:
                    if (k < n && in[k] == kToken + x.v) add(k + 1, next);
                    break;
                case Sym::cls: {
                    size_t len = 0;
                    bool cut = false;
                    if (scan_class(classes_[x.v], in, k, len, cut)) add(k + len, next);
                    else if (cut) viable = true;
                    break;
                }
            }
        }
    }
    if (!sets[n].empty()) viable = true;
    return seen[n].count(pack({start_prod_, 1, 0})) != 0;
}

bool Grammar::match(std::span<const int32_t> input) const {
    bool viable;
    return start_prod_ >= 0 && run(input, viable);
}

bool Grammar::prefix(std::span<const int32_t> input) const {
    if (start_prod_ < 0) return false;
    bool viable;
    run(input, viable);
    return viable;
}

std::vector<int32_t> Grammar::generate(std::mt19937_64& rng, const GenOptions& o) const {
    std::vector<int32_t> out;
    if (start_prod_ < 0) return out;
    struct Frame {
        Sym s;
        int depth;
    };
    std::vector<Frame> stack{{{Sym::nt, prods_[start_prod_].lhs}, 0}};
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::string buf;
    while (!stack.empty()) {
        const Frame f = stack.back();
        stack.pop_back();
        switch (f.s.kind) {
            case Sym::byte: out.push_back(f.s.v); break;
            case Sym::tok: out.push_back(kToken + f.s.v); break;
            case Sym::cls: {
                RangeList r = classes_[f.s.v].r;
                if (o.bmp_only) {
                    RangeList b;
                    for (auto [lo, hi] : r)
                        if (lo <= 0xFFFF) b.push_back({lo, std::min<uint32_t>(hi, 0xFFFF)});
                    if (!b.empty()) r = b;
                }
                RangeList ascii;
                for (auto [lo, hi] : r)
                    if (lo <= 0x7E && hi >= 0x20) ascii.push_back({std::max<uint32_t>(lo, 0x20), std::min<uint32_t>(hi, 0x7E)});
                const RangeList& from = !ascii.empty() && unit(rng) < 0.75 ? ascii : r;
                uint64_t total = 0;
                for (auto [lo, hi] : from) total += hi - lo + 1;
                uint64_t pick = std::uniform_int_distribution<uint64_t>(0, total - 1)(rng);
                uint32_t cp = 0;
                for (auto [lo, hi] : from) {
                    if (pick <= hi - lo) {
                        cp = lo + static_cast<uint32_t>(pick);
                        break;
                    }
                    pick -= hi - lo + 1;
                }
                buf.clear();
                put_utf8(cp, buf);
                for (char c : buf) out.push_back(static_cast<uint8_t>(c));
                break;
            }
            case Sym::nt: {
                const std::vector<int32_t>& ps = by_lhs_[f.s.v];
                const auto prod_height = [&](int32_t p) {
                    int32_t h = 0;
                    for (const Sym& x : prods_[p].rhs) h = std::max(h, x.kind == Sym::nt ? height_[x.v] : 0);
                    return h;
                };
                std::vector<int32_t> pool;
                if (f.depth > o.max_depth || static_cast<int>(out.size()) > o.max_len) {
                    int32_t best = 1 << 30;
                    for (int32_t p : ps) best = std::min(best, prod_height(p));
                    for (int32_t p : ps)
                        if (prod_height(p) == best) pool.push_back(p);
                } else {
                    std::vector<int32_t> loops, rest;
                    for (int32_t p : ps) (prods_[p].loop ? loops : rest).push_back(p);
                    if (!loops.empty() && (rest.empty() || unit(rng) < o.go_on)) pool = loops;
                    else pool = rest;
                }
                const int32_t p = pool[std::uniform_int_distribution<size_t>(0, pool.size() - 1)(rng)];
                const std::vector<Sym>& rhs = prods_[p].rhs;
                for (size_t j = rhs.size(); j-- > 0;) stack.push_back({rhs[j], f.depth + 1});
                break;
            }
        }
    }
    return out;
}

std::vector<int32_t> symbols(std::string_view bytes) {
    std::vector<int32_t> out;
    out.reserve(bytes.size());
    for (char c : bytes) out.push_back(static_cast<uint8_t>(c));
    return out;
}

std::string text(std::span<const int32_t> input) {
    std::string out;
    for (int32_t s : input) {
        if (s < kToken) {
            out += static_cast<char>(s);
        } else {
            out += "<[" + std::to_string(s - kToken) + "]>";
        }
    }
    return out;
}

// ---- the chart, one symbol at a time ----
//
// The same steps as Grammar::run, reordered: run scans a set's terminals while it walks the set, with the whole input
// at hand; here a set is closed (predictions and completions) when its symbol arrives, and its terminals are scanned
// by the next push. A class character that runs over several bytes waits in `scans` until its last byte.

Chart::Chart(const Grammar& g) : g_(&g), predicted_(g.by_lhs_.size(), 0) { clear(); }

void Chart::reset(Level& l) {
    for (uint32_t s : l.used) l.table[s] = 0;
    l.used.clear();
    l.items.clear();
    l.wants.clear();
    l.terms.clear();
    l.scans.clear();
}

void Chart::add(Level& l, Item it) {
    const uint64_t key = (static_cast<uint64_t>(it.prod) << 42 | static_cast<uint64_t>(it.dot) << 28 |
                          static_cast<uint64_t>(it.origin)) + 1;
    if (l.table.size() < 2 * (l.items.size() + 1)) {   // grow: keep the table at most half full
        std::vector<uint64_t> bigger(std::max<size_t>(64, l.table.size() * 2), 0);
        l.used.clear();
        for (uint64_t old : l.table) {
            if (old == 0) continue;
            size_t s = static_cast<size_t>((old * 0x9E3779B97F4A7C15ull) >> 20) & (bigger.size() - 1);
            while (bigger[s] != 0) s = (s + 1) & (bigger.size() - 1);
            bigger[s] = old;
            l.used.push_back(static_cast<uint32_t>(s));
        }
        l.table = std::move(bigger);
    }
    size_t s = static_cast<size_t>((key * 0x9E3779B97F4A7C15ull) >> 20) & (l.table.size() - 1);
    while (l.table[s] != 0) {
        if (l.table[s] == key) return;
        s = (s + 1) & (l.table.size() - 1);
    }
    l.table[s] = key;
    l.used.push_back(static_cast<uint32_t>(s));
    const Grammar::Prod& p = g_->prods_[it.prod];
    int32_t want = -1;
    if (it.dot < static_cast<int32_t>(p.rhs.size())) {
        if (p.rhs[it.dot].kind == Grammar::Sym::nt) want = p.rhs[it.dot].v;
        else l.terms.push_back(static_cast<int32_t>(l.items.size()));
    }
    l.items.push_back(it);
    l.wants.push_back(want);
}

void Chart::close(size_t k) {
    if (++stamp_ == 0) {
        std::fill(predicted_.begin(), predicted_.end(), 0u);
        stamp_ = 1;
    }
    Level& l = levels_[k];
    for (size_t i = 0; i < l.items.size(); ++i) {
        const Item it = l.items[i];
        const Grammar::Prod& p = g_->prods_[it.prod];
        if (it.dot == static_cast<int32_t>(p.rhs.size())) {   // complete: advance what waits for p.lhs at the origin
            const Level& o = levels_[static_cast<size_t>(it.origin)];
            for (size_t j = 0; j < o.items.size(); ++j)       // o may be l: items added meanwhile are seen too
                if (o.wants[j] == p.lhs) {
                    const Item b = o.items[j];
                    add(l, {b.prod, b.dot + 1, b.origin});
                }
            continue;
        }
        const Grammar::Sym x = p.rhs[it.dot];
        if (x.kind != Grammar::Sym::nt) continue;
        if (predicted_[x.v] != stamp_) {
            predicted_[x.v] = stamp_;
            for (int32_t q : g_->by_lhs_[x.v]) add(l, {q, 0, static_cast<int32_t>(k)});
        }
        if (g_->nullable_[x.v]) add(l, {it.prod, it.dot + 1, it.origin});
    }
}

void Chart::clear() {
    n_ = 0;
    if (levels_.empty()) levels_.resize(1);
    reset(levels_[0]);
    if (g_->start_prod_ < 0) return;
    add(levels_[0], {g_->start_prod_, 0, 0});
    close(0);
}

// Whether some character of the scan's class begins with the bytes read so far (Grammar::scan_class's cut case).
bool Chart::cut_ok(const Scan& s) const {
    uint32_t lo = s.cp, hi = s.cp;
    for (size_t j = s.have; j < s.need; ++j) {
        const uint8_t bl = j == 1 ? s.lo2 : 0x80, bh = j == 1 ? s.hi2 : 0xBF;
        lo = lo << 6 | (bl & 0x3F);
        hi = hi << 6 | (bh & 0x3F);
    }
    for (auto [a, b] : g_->classes_[static_cast<size_t>(s.cls)].r)
        if (a <= hi && b >= lo) return true;
    return false;
}

bool Chart::push(int32_t sym) {
    if (levels_.size() < n_ + 2) levels_.resize(n_ + 2);
    Level& prev = levels_[n_];
    Level& l = levels_[n_ + 1];
    reset(l);
    const size_t k = n_ + 1;
    const bool byte = sym >= 0 && sym < 256;
    for (int32_t t : prev.terms) {
        const Item it = prev.items[static_cast<size_t>(t)];
        const Grammar::Sym x = g_->prods_[it.prod].rhs[it.dot];
        const Item next{it.prod, it.dot + 1, it.origin};
        if (x.kind == Grammar::Sym::byte) {
            if (sym == x.v) add(l, next);
        } else if (x.kind == Grammar::Sym::tok) {
            if (sym == kToken + x.v) add(l, next);
        } else if (byte) {   // a class: the first byte of a character
            const auto lead = static_cast<uint8_t>(sym);
            Scan s{next, x.v, 0, 0, 1, 0x80, 0xBF};
            if (lead < 0x80) {
                if (g_->classes_[static_cast<size_t>(x.v)].has(lead)) add(l, next);
                continue;
            }
            if (lead >= 0xC2 && lead <= 0xDF) s.need = 2, s.cp = lead & 0x1F;
            else if (lead >= 0xE0 && lead <= 0xEF)
                s.need = 3, s.cp = lead & 0x0F, s.lo2 = lead == 0xE0 ? 0xA0 : 0x80, s.hi2 = lead == 0xED ? 0x9F : 0xBF;
            else if (lead >= 0xF0 && lead <= 0xF4)
                s.need = 4, s.cp = lead & 0x07, s.lo2 = lead == 0xF0 ? 0x90 : 0x80, s.hi2 = lead == 0xF4 ? 0x8F : 0xBF;
            else continue;
            if (cut_ok(s)) l.scans.push_back(s);
        }
    }
    if (byte) {
        const auto b = static_cast<uint8_t>(sym);
        for (Scan s : prev.scans) {
            if (s.have == 1 ? (b < s.lo2 || b > s.hi2) : (b & 0xC0) != 0x80) continue;
            s.cp = s.cp << 6 | (b & 0x3F);
            if (++s.have == s.need) {
                if (g_->classes_[static_cast<size_t>(s.cls)].has(s.cp)) add(l, s.next);
            } else if (cut_ok(s)) {
                l.scans.push_back(s);
            }
        }
    }
    n_ = k;
    close(k);
    return viable();
}

void Chart::pop() {
    if (n_ > 0) --n_;
}

bool Chart::viable() const {
    if (g_->start_prod_ < 0) return false;
    const Level& l = levels_[n_];
    return !l.items.empty() || !l.scans.empty();
}

bool Chart::complete() const {
    if (g_->start_prod_ < 0) return false;
    for (const Item& it : levels_[n_].items)
        if (it.prod == g_->start_prod_ && it.dot == 1 && it.origin == 0) return true;
    return false;
}

}  // namespace fp4::grammar::oracle
