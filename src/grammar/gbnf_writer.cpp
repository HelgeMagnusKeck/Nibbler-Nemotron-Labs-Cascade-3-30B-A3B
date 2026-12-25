// gbnf_writer.cpp - GBNF text for the schema compiler and the tool grammar (gbnf_writer.h): character sets,
// expressions, named rules, and the check that a written grammar is closed, free of left recursion and finite.
#include "src/grammar/gbnf_writer.h"

#include <algorithm>
#include <cstdio>

namespace fp4::grammar::gw {

// ---- character sets ----

CharSet CharSet::all() { return range(0, kMax); }

CharSet CharSet::range(uint32_t lo, uint32_t hi) {
    CharSet s;
    s.add(lo, hi);
    return s;
}

CharSet CharSet::of(std::string_view ascii) {
    CharSet s;
    for (char c : ascii) s.add(static_cast<uint8_t>(c), static_cast<uint8_t>(c));
    return s;
}

void CharSet::normalize() {
    std::vector<std::pair<uint32_t, uint32_t>> cut;
    for (auto [lo, hi] : r_) {
        hi = std::min(hi, kMax);
        if (lo > hi) continue;
        if (lo < 0xD800) cut.push_back({lo, std::min<uint32_t>(hi, 0xD7FF)});
        if (hi > 0xDFFF) cut.push_back({std::max<uint32_t>(lo, 0xE000), hi});
    }
    std::sort(cut.begin(), cut.end());
    r_.clear();
    for (auto [lo, hi] : cut) {
        if (!r_.empty() && lo <= r_.back().second + 1) r_.back().second = std::max(r_.back().second, hi);
        else r_.push_back({lo, hi});
    }
}

void CharSet::add(uint32_t lo, uint32_t hi) {
    r_.push_back({lo, hi});
    normalize();
}

void CharSet::add(const CharSet& other) {
    r_.insert(r_.end(), other.r_.begin(), other.r_.end());
    normalize();
}

CharSet CharSet::complement() const {
    CharSet s;
    uint32_t next = 0;
    for (auto [lo, hi] : r_) {
        if (lo > next) s.r_.push_back({next, lo - 1});
        next = hi + 1;
    }
    if (next <= kMax) s.r_.push_back({next, kMax});
    s.normalize();
    return s;
}

CharSet CharSet::inter(const CharSet& other) const {
    CharSet s;
    size_t i = 0, j = 0;
    while (i < r_.size() && j < other.r_.size()) {
        const uint32_t lo = std::max(r_[i].first, other.r_[j].first);
        const uint32_t hi = std::min(r_[i].second, other.r_[j].second);
        if (lo <= hi) s.r_.push_back({lo, hi});
        if (r_[i].second < other.r_[j].second) ++i;
        else ++j;
    }
    return s;
}

CharSet CharSet::minus(const CharSet& other) const { return inter(other.complement()); }

bool CharSet::has(uint32_t cp) const {
    for (auto [lo, hi] : r_)
        if (cp >= lo && cp <= hi) return true;
    return false;
}

bool CharSet::single(uint32_t& cp) const {
    if (r_.size() != 1 || r_[0].first != r_[0].second) return false;
    cp = r_[0].first;
    return true;
}

// ---- UTF-8 ----

void append_utf8(uint32_t cp, std::string& out) {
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

bool next_utf8(std::string_view s, size_t& i, uint32_t& cp) {
    if (i >= s.size()) return false;
    const auto b0 = static_cast<uint8_t>(s[i]);
    size_t n;
    if (b0 < 0x80) {
        cp = b0;
        ++i;
        return true;
    }
    if (b0 >= 0xC2 && b0 <= 0xDF) n = 2, cp = b0 & 0x1F;
    else if (b0 >= 0xE0 && b0 <= 0xEF) n = 3, cp = b0 & 0x0F;
    else if (b0 >= 0xF0 && b0 <= 0xF4) n = 4, cp = b0 & 0x07;
    else return false;
    if (i + n > s.size()) return false;
    for (size_t k = 1; k < n; ++k) {
        const auto b = static_cast<uint8_t>(s[i + k]);
        if ((b & 0xC0) != 0x80) return false;
        cp = cp << 6 | (b & 0x3F);
    }
    static constexpr uint32_t kMin[] = {0, 0, 0x80, 0x800, 0x10000};
    if (cp < kMin[n] || cp > CharSet::kMax || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
    i += n;
    return true;
}

// ---- expressions ----

namespace {

void hex_escape(char kind, int digits, uint32_t v, std::string& out) {
    char buf[16];
    std::snprintf(buf, sizeof buf, "\\%c%0*X", kind, digits, v);
    out += buf;
}

void put_code(uint32_t cp, std::string& out) {
    if (cp < 0x80) hex_escape('x', 2, cp, out);
    else if (cp <= 0xFFFF) hex_escape('u', 4, cp, out);
    else hex_escape('U', 8, cp, out);
}

void put_class_char(uint32_t cp, std::string& out) {
    if (cp == '\\') out += "\\\\";
    else if (cp == ']') out += "\\]";
    else if (cp == '[') out += "\\[";
    else if (cp >= 0x20 && cp < 0x7F && cp != '^' && cp != '-') out += static_cast<char>(cp);
    else put_code(cp, out);
}

std::string class_text(const std::vector<std::pair<uint32_t, uint32_t>>& r, bool negate) {
    std::string t = negate ? "[^" : "[";
    for (auto [lo, hi] : r) {
        put_class_char(lo, t);
        if (hi == lo) continue;
        if (hi > lo + 1) t += '-';
        put_class_char(hi, t);
    }
    t += ']';
    return t;
}

std::string wrap(const Ex& x) { return x.prec < 2 || x.suffixed ? "(" + x.t + ")" : x.t; }

Ex suffix(const Ex& x, std::string_view s) { return Ex{wrap(x) + std::string(s), 2, false, true}; }

}  // namespace

Ex eps() { return Ex{}; }
Ex never() { return Ex{{}, 2, true, false}; }

Ex lit(std::string_view s) {
    if (s.empty()) return eps();
    std::string t = "\"";
    for (size_t i = 0; i < s.size();) {
        const auto b = static_cast<uint8_t>(s[i]);
        if (b >= 0x80) {
            uint32_t cp;
            if (next_utf8(s, i, cp)) {
                put_code(cp, t);
            } else {   // not UTF-8: cannot happen for JSON text; written as the byte
                hex_escape('x', 2, b, t);
                ++i;
            }
            continue;
        }
        ++i;
        if (b == '"') t += "\\\"";
        else if (b == '\\') t += "\\\\";
        else if (b == '\n') t += "\\n";
        else if (b == '\r') t += "\\r";
        else if (b == '\t') t += "\\t";
        else if (b < 0x20 || b == 0x7F) hex_escape('x', 2, b, t);
        else t += static_cast<char>(b);
    }
    t += '"';
    return Ex{std::move(t), 2, false, false};
}

Ex cls(const CharSet& set) {
    if (set.empty()) return never();
    uint32_t cp;
    if (set.single(cp)) {
        std::string s;
        append_utf8(cp, s);
        return lit(s);
    }
    if (set == CharSet::all()) return Ex{".", 2, false, false};
    std::string a = class_text(set.ranges(), false);
    std::string b = class_text(set.complement().ranges(), true);
    return Ex{a.size() <= b.size() ? std::move(a) : std::move(b), 2, false, false};
}

Ex tok(int32_t id) { return Ex{"<[" + std::to_string(id) + "]>", 2, false, false}; }

Ex ref(std::string_view name) { return Ex{std::string(name), 2, false, false}; }

Ex seq(std::span<const Ex> parts) {
    std::vector<const Ex*> keep;
    for (const Ex& p : parts) {
        if (p.never) return never();
        if (!p.is_eps()) keep.push_back(&p);
    }
    if (keep.empty()) return eps();
    if (keep.size() == 1) return *keep[0];
    std::string t;
    for (const Ex* p : keep) {
        if (!t.empty()) t += ' ';
        t += p->prec == 0 ? "(" + p->t + ")" : p->t;
    }
    return Ex{std::move(t), 1, false, false};
}

Ex seq(std::initializer_list<Ex> parts) { return seq(std::span<const Ex>(parts.begin(), parts.size())); }

Ex alt(std::span<const Ex> parts) {
    std::vector<const Ex*> keep;
    std::unordered_set<std::string> seen;
    bool empty_ok = false;
    for (const Ex& p : parts) {
        if (p.never) continue;
        if (p.is_eps()) {
            empty_ok = true;
            continue;
        }
        if (seen.insert(p.t).second) keep.push_back(&p);
    }
    if (keep.empty()) return empty_ok ? eps() : never();
    Ex r;
    if (keep.size() == 1) {
        r = *keep[0];
    } else {
        std::string t;
        for (const Ex* p : keep) {
            if (!t.empty()) t += " | ";
            t += p->t;
        }
        r = Ex{std::move(t), 0, false, false};
    }
    return empty_ok ? opt(r) : r;
}

Ex alt(std::initializer_list<Ex> parts) { return alt(std::span<const Ex>(parts.begin(), parts.size())); }

Ex opt(const Ex& x) {
    if (x.never || x.is_eps()) return eps();
    return suffix(x, "?");
}

Ex star(const Ex& x) {
    if (x.never || x.is_eps()) return eps();
    return suffix(x, "*");
}

Ex plus(const Ex& x) {
    if (x.never) return never();
    if (x.is_eps()) return eps();
    return suffix(x, "+");
}

Ex rep(const Ex& x, int64_t min, int64_t max) {
    if (max == 0) return eps();
    if (x.never) return min == 0 ? eps() : never();
    if (x.is_eps()) return eps();
    if (min == 1 && max == 1) return x;
    if (min == 0 && max == 1) return opt(x);
    if (min == 0 && max < 0) return star(x);
    if (min == 1 && max < 0) return plus(x);
    std::string s = "{" + std::to_string(min);
    if (max < 0) s += ",";
    else if (max != min) s += "," + std::to_string(max);
    s += "}";
    return suffix(x, s);
}

// ---- rules ----

std::string Rules::fresh(std::string_view hint) {
    std::string base = prefix_ + "-";
    size_t n = 0;
    for (char c : hint) {
        if (++n > 40) break;
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
        base += ok ? c : '-';
    }
    if (hint.empty()) base += 'r';
    std::string name = base;
    int& k = numbered_[base];   // the next number to try: thousands of rules of one hint stay linear
    if (k == 0) k = 2;
    while (!taken_.insert(name).second) name = base + "-" + std::to_string(k++);
    return name;
}

void Rules::define(const std::string& name, const Ex& body) {
    ++defined_;
    out_ += name;
    out_ += " ::= ";
    out_ += body.t;
    out_ += '\n';
}

const std::vector<std::string>& Rules::group(std::string_view hint, const std::string& key, size_t count, bool& fresh) {
    auto [it, made] = groups_.try_emplace(key);
    fresh = made;
    if (made)
        for (size_t k = 0; k < count; ++k) it->second.push_back(this->fresh(hint));
    return it->second;
}

Ex Rules::rule(std::string_view hint, const Ex& body, size_t inline_below) {
    if (body.never || body.is_eps()) return body;
    if (body.prec == 2 && body.t.size() < inline_below) return body;
    if (body.t.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == std::string::npos)
        return body;   // already a rule's name
    auto it = by_body_.find(body.t);
    if (it != by_body_.end()) return gw::ref(it->second);
    const std::string n = fresh(hint);
    define(n, body);
    by_body_.emplace(body.t, n);
    return gw::ref(n);
}

// ---- the check ----

namespace {

// A reading of the writer's own output: just the shape needed for the three questions. A state loop "@{m,n} s" is
// read as a call of its first state, a round's marker "@t" as a call of its next state: the engine checks the rest.
struct Node {
    enum Kind : uint8_t { alt, seq, term, empty_term, ref, rep, sloop } k = seq;
    std::vector<Node> kids;
    std::string name;
    int64_t min = 0, max = 0;
};

struct Reader {
    std::string_view s;
    size_t i = 0;
    std::string err;

    bool fail(const char* what) {
        if (err.empty()) err = std::string(what) + " at byte " + std::to_string(i);
        return false;
    }
    static bool name_char(char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    }
    void skip() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }
    bool at_rule() {
        size_t j = i;
        while (j < s.size() && name_char(s[j])) ++j;
        if (j == i) return false;
        while (j < s.size() && s[j] == ' ') ++j;
        return s.substr(j, 3) == "::=";
    }
    bool number(int64_t& v) {
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("number expected");
        v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') v = v * 10 + (s[i++] - '0');
        return true;
    }
    bool factor(Node& n) {
        const char c = s[i];
        if (c == '"') {
            const size_t b = ++i;
            while (i < s.size() && s[i] != '"') i += s[i] == '\\' ? 2 : 1;
            if (i >= s.size()) return fail("literal not closed");
            n.k = i == b ? Node::empty_term : Node::term;
            ++i;
        } else if (c == '[') {
            ++i;
            while (i < s.size() && s[i] != ']') i += s[i] == '\\' ? 2 : 1;
            if (i >= s.size()) return fail("class not closed");
            ++i;
            n.k = Node::term;
        } else if (c == '.') {
            ++i;
            n.k = Node::term;
        } else if (c == '<' && s.substr(i, 2) == "<[") {
            const size_t e = s.find("]>", i);
            if (e == std::string_view::npos) return fail("token not closed");
            i = e + 2;
            n.k = Node::term;
        } else if (c == '(') {
            ++i;
            if (!alternatives(n)) return false;
            skip();
            if (i >= s.size() || s[i] != ')') return fail("')' expected");
            ++i;
        } else if (name_char(c) || c == '@') {
            n.k = Node::ref;
            if (c == '@' && ++i < s.size() && s[i] == '{') {
                ++i;
                n.k = Node::sloop;
                if (!number(n.min)) return false;
                n.max = n.min;
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    if (i < s.size() && s[i] == '}') n.max = -1;
                    else if (!number(n.max)) return false;
                }
                if (i >= s.size() || s[i] != '}') return fail("'}' expected");
                ++i;
                skip();
            }
            const size_t b = i;
            while (i < s.size() && name_char(s[i])) ++i;
            if (i == b) return fail("name expected");
            n.name.assign(s.substr(b, i - b));
            if (c == '@') return true;
        } else {
            return fail("unexpected character");
        }
        while (i < s.size() && (s[i] == '?' || s[i] == '*' || s[i] == '+' || s[i] == '{')) {
            Node r;
            r.k = Node::rep;
            if (s[i] == '?') r.min = 0, r.max = 1, ++i;
            else if (s[i] == '*') r.min = 0, r.max = -1, ++i;
            else if (s[i] == '+') r.min = 1, r.max = -1, ++i;
            else {
                ++i;
                if (!number(r.min)) return false;
                r.max = r.min;
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    if (i < s.size() && s[i] == '}') r.max = -1;
                    else if (!number(r.max)) return false;
                }
                if (i >= s.size() || s[i] != '}') return fail("'}' expected");
                ++i;
            }
            r.kids.push_back(std::move(n));
            n = std::move(r);
        }
        return true;
    }
    bool sequence(Node& n) {
        n.k = Node::seq;
        for (;;) {
            skip();
            if (i >= s.size() || s[i] == '|' || s[i] == ')' || at_rule()) return true;
            Node f;
            if (!factor(f)) return false;
            n.kids.push_back(std::move(f));
        }
    }
    bool alternatives(Node& n) {
        n.k = Node::alt;
        for (;;) {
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

using Facts = std::unordered_map<std::string, bool>;

bool fact(const Facts& f, const std::string& name, bool unknown) {
    auto it = f.find(name);
    return it == f.end() ? unknown : it->second;
}

bool productive(const Node& n, const Facts& prod, const Facts& defined) {
    switch (n.k) {
        case Node::term:
        case Node::empty_term: return true;
        case Node::ref:
        case Node::sloop: return !defined.count(n.name) || fact(prod, n.name, false);   // rules of other names: assumed
        case Node::seq:
            for (const Node& k : n.kids)
                if (!productive(k, prod, defined)) return false;
            return true;
        case Node::alt:
            for (const Node& k : n.kids)
                if (productive(k, prod, defined)) return true;
            return false;
        case Node::rep: return n.min == 0 || productive(n.kids[0], prod, defined);
    }
    return false;
}

bool nullable(const Node& n, const Facts& null) {
    switch (n.k) {
        case Node::term: return false;
        case Node::empty_term: return true;
        case Node::ref: return fact(null, n.name, false);
        case Node::sloop: return (n.min == 0 || n.max == 0) && fact(null, n.name, false);   // rounds read something
        case Node::seq:
            for (const Node& k : n.kids)
                if (!nullable(k, null)) return false;
            return true;
        case Node::alt:
            for (const Node& k : n.kids)
                if (nullable(k, null)) return true;
            return false;
        case Node::rep: return n.min == 0 || nullable(n.kids[0], null);
    }
    return false;
}

void firsts(const Node& n, const Facts& null, std::vector<std::string>& out) {
    switch (n.k) {
        case Node::ref:
        case Node::sloop: out.push_back(n.name); return;
        case Node::seq:
            for (const Node& k : n.kids) {
                firsts(k, null, out);
                if (!nullable(k, null)) return;
            }
            return;
        case Node::alt:
            for (const Node& k : n.kids) firsts(k, null, out);
            return;
        case Node::rep:
            if (n.max != 0) firsts(n.kids[0], null, out);
            return;
        default: return;
    }
}

}  // namespace

bool check_rules(std::string_view gbnf, std::string_view root, std::string& err) {
    Reader rd{gbnf};
    std::vector<std::pair<std::string, Node>> rules;
    Facts defined;
    for (;;) {
        rd.skip();
        if (rd.i >= gbnf.size()) break;
        const size_t b = rd.i;
        while (rd.i < gbnf.size() && Reader::name_char(gbnf[rd.i])) ++rd.i;
        std::string name(gbnf.substr(b, rd.i - b));
        rd.skip();
        if (name.empty() || gbnf.substr(rd.i, 3) != "::=") {
            err = "grammar text: rule expected at byte " + std::to_string(b);
            return false;
        }
        rd.i += 3;
        Node body;
        if (!rd.alternatives(body)) {
            err = "grammar text: " + rd.err;
            return false;
        }
        if (!defined.emplace(name, true).second) {
            err = "grammar text: rule " + name + " defined twice";
            return false;
        }
        rules.emplace_back(std::move(name), std::move(body));
    }
    Facts prod, null;
    for (bool changed = true; changed;) {
        changed = false;
        for (auto& [n, body] : rules) {
            if (!fact(prod, n, false) && productive(body, prod, defined)) prod[n] = changed = true;
            if (!fact(null, n, false) && nullable(body, null)) null[n] = changed = true;
        }
    }
    if (defined.count(std::string(root)) && !fact(prod, std::string(root), false)) {
        err = "the schema allows no finite value (a required part refers back to itself)";
        return false;
    }
    // unproductive rules reachable from the root would let the model enter a value it can never finish
    for (auto& [n, body] : rules)
        if (!fact(prod, n, false)) {
            err = "the schema allows no finite value at rule " + n;
            return false;
        }
    // left recursion
    std::unordered_map<std::string, size_t> index;
    for (size_t k = 0; k < rules.size(); ++k) index[rules[k].first] = k;
    std::vector<std::vector<size_t>> edges(rules.size());
    for (size_t k = 0; k < rules.size(); ++k) {
        std::vector<std::string> f;
        firsts(rules[k].second, null, f);
        for (const std::string& x : f) {
            auto it = index.find(x);
            if (it != index.end()) edges[k].push_back(it->second);
        }
    }
    std::vector<uint8_t> color(rules.size(), 0);
    for (size_t r0 = 0; r0 < rules.size(); ++r0) {
        if (color[r0]) continue;
        std::vector<std::pair<size_t, size_t>> stack{{r0, 0}};
        color[r0] = 1;
        while (!stack.empty()) {
            auto& [r, e] = stack.back();
            if (e < edges[r].size()) {
                const size_t t = edges[r][e++];
                if (color[t] == 1) {
                    err = "the schema refers to itself before any text (left recursion at rule " + rules[t].first + ")";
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
    return true;
}

}  // namespace fp4::grammar::gw
