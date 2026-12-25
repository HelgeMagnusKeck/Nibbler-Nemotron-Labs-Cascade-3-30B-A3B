// gbnf_parse.cpp - the GBNF reader (gbnf_parse.h): a hand-written recursive descent over the text, one expression tree
// per rule, names resolved at the end. Speed hardly matters here (grammars are a few KB, compiled once and cached).
#include "src/grammar/gbnf_parse.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <unordered_map>

namespace fp4::grammar::gbnf {

namespace {

constexpr uint32_t kMaxCp = 0x10FFFF;
constexpr int32_t kMaxRepeat = 100000;   // bounds beyond this are surely a mistake; the NFA budget catches the rest
constexpr int kMaxNesting = 500;         // parentheses, so that a hostile grammar cannot overflow the stack

bool name_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
}

int hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

struct Parser {
    std::string_view s;
    const ParseLimits& lim;
    Ast& ast;
    std::string& err;
    size_t p = 0;
    std::vector<std::pair<int32_t, std::string>> refs;   // kRef and kNext expressions waiting for their rule index
    std::vector<std::pair<int32_t, std::string>> loops;  // kStateLoop expressions waiting for their first state

    bool fail(size_t at, const char* fmt, ...) {
        char msg[256];
        std::va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(msg, sizeof msg, fmt, ap);
        va_end(ap);
        err = where(s, static_cast<int32_t>(at)) + ": " + msg;
        return false;
    }

    int32_t add(Expr e) {
        ast.exprs.push_back(std::move(e));
        return static_cast<int32_t>(ast.exprs.size() - 1);
    }

    // White space and comments (a rule may span lines: a new one starts where `name ::=` stands, see rule_start).
    void skip() {
        while (p < s.size()) {
            const char c = s[p];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++p;
            } else if (c == '#') {
                while (p < s.size() && s[p] != '\n') ++p;
            } else {
                break;
            }
        }
    }

    size_t name_end(size_t q) const {
        while (q < s.size() && name_char(s[q])) ++q;
        return q;
    }

    bool rule_start(size_t q) const {
        size_t e = name_end(q);
        if (e == q) return false;
        while (e < s.size() && (s[e] == ' ' || s[e] == '\t')) ++e;
        return s.substr(e, 3) == "::=";
    }

    // One code point of the grammar text: raw UTF-8 or an escape. `in_class` allows the escapes only classes need
    // and surrogate code points (a class range may span them; they are taken out afterwards).
    bool code_point(uint32_t& cp, bool in_class) {
        const size_t at = p;
        const auto c = static_cast<unsigned char>(s[p]);
        if (c == '\\') {
            if (p + 1 >= s.size()) return fail(at, "escape at the end of the text");
            const char e = s[p + 1];
            p += 2;
            int digits = 0;
            switch (e) {
                case 'n': cp = '\n'; return true;
                case 'r': cp = '\r'; return true;
                case 't': cp = '\t'; return true;
                case '\\': case '"': case '[': case ']': case '-': case '^':
                    cp = static_cast<unsigned char>(e);
                    return true;
                case 'x': digits = 2; break;
                case 'u': digits = 4; break;
                case 'U': digits = 8; break;
                default: return fail(at, "unknown escape '\\%c'", e);
            }
            uint64_t v = 0;
            for (int i = 0; i < digits; ++i) {
                const int h = p < s.size() ? hex_value(s[p]) : -1;
                if (h < 0) return fail(p, "expected %d hex digits after '\\%c'", digits, e);
                v = v * 16 + static_cast<uint64_t>(h);
                ++p;
            }
            if (v > kMaxCp) return fail(at, "code point U+%llX is beyond U+10FFFF", static_cast<unsigned long long>(v));
            if (!in_class && v >= 0xD800 && v <= 0xDFFF)
                return fail(at, "a surrogate (U+%04llX) has no UTF-8 form", static_cast<unsigned long long>(v));
            cp = static_cast<uint32_t>(v);
            return true;
        }
        // raw UTF-8 from the text
        int n = 0;
        uint32_t v = 0;
        if (c < 0x80) n = 1, v = c;
        else if (c >= 0xC2 && c <= 0xDF) n = 2, v = c & 0x1F;
        else if (c >= 0xE0 && c <= 0xEF) n = 3, v = c & 0x0F;
        else if (c >= 0xF0 && c <= 0xF4) n = 4, v = c & 0x07;
        else return fail(at, "invalid UTF-8 in the grammar text");
        if (p + static_cast<size_t>(n) > s.size()) return fail(at, "invalid UTF-8 in the grammar text");
        for (int i = 1; i < n; ++i) {
            const auto d = static_cast<unsigned char>(s[p + static_cast<size_t>(i)]);
            if ((d & 0xC0) != 0x80) return fail(at, "invalid UTF-8 in the grammar text");
            v = v << 6 | (d & 0x3F);
        }
        static constexpr uint32_t kMin[5] = {0, 0, 0x80, 0x800, 0x10000};
        if (v < kMin[n] || v > kMaxCp || (v >= 0xD800 && v <= 0xDFFF)) return fail(at, "invalid UTF-8 in the grammar text");
        p += static_cast<size_t>(n);
        cp = v;
        return true;
    }

    bool literal(int32_t& out) {
        const size_t at = p++;
        Expr e;
        e.kind = Expr::kBytes;
        e.pos = static_cast<int32_t>(at);
        for (;;) {
            if (p >= s.size()) return fail(at, "unterminated string");
            if (s[p] == '"') {
                ++p;
                break;
            }
            uint32_t cp = 0;
            if (!code_point(cp, false)) return false;
            put_utf8(cp, e.bytes);
        }
        out = e.bytes.empty() ? add(Expr{.kind = Expr::kEmpty, .pos = static_cast<int32_t>(at)}) : add(std::move(e));
        return true;
    }

    bool char_class(int32_t& out) {
        const size_t at = p++;
        bool negated = false;
        if (p < s.size() && s[p] == '^') negated = true, ++p;
        std::vector<std::pair<uint32_t, uint32_t>> r;
        for (;;) {
            if (p >= s.size()) return fail(at, "unterminated character class");
            if (s[p] == ']') {
                ++p;
                break;
            }
            const size_t item = p;
            uint32_t lo = 0, hi = 0;
            if (!code_point(lo, true)) return false;
            hi = lo;
            if (p + 1 < s.size() && s[p] == '-' && s[p + 1] != ']') {
                ++p;
                if (!code_point(hi, true)) return false;
                if (hi < lo) return fail(item, "range end U+%04X before its start U+%04X", hi, lo);
            }
            r.emplace_back(lo, hi);
        }
        std::sort(r.begin(), r.end());
        std::vector<std::pair<uint32_t, uint32_t>> merged;
        for (const auto& x : r) {
            if (!merged.empty() && x.first <= merged.back().second + 1) merged.back().second = std::max(merged.back().second, x.second);
            else merged.push_back(x);
        }
        if (negated) {
            std::vector<std::pair<uint32_t, uint32_t>> inv;
            uint32_t next = 0;
            for (const auto& x : merged) {
                if (x.first > next) inv.emplace_back(next, x.first - 1);
                next = x.second + 1;
            }
            if (next <= kMaxCp) inv.emplace_back(next, kMaxCp);
            merged.swap(inv);
        }
        Expr e;
        e.kind = Expr::kClass;
        e.pos = static_cast<int32_t>(at);
        for (const auto& x : merged) {   // surrogates have no UTF-8 form
            if (x.second < 0xD800 || x.first > 0xDFFF) {
                e.ranges.push_back(x);
                continue;
            }
            if (x.first < 0xD800) e.ranges.emplace_back(x.first, 0xD7FFu);
            if (x.second > 0xDFFF) e.ranges.emplace_back(0xE000u, x.second);
        }
        out = add(std::move(e));
        return true;
    }

    bool number(int32_t& v) {
        const size_t at = p;
        int64_t x = 0;
        if (p >= s.size() || s[p] < '0' || s[p] > '9') return fail(at, "expected a number");
        while (p < s.size() && s[p] >= '0' && s[p] <= '9') {
            x = x * 10 + (s[p] - '0');
            if (x > 1000000000) return fail(at, "number too large");
            ++p;
        }
        v = static_cast<int32_t>(x);
        return true;
    }

    // "{m}", "{m,}" or "{m,n}" at p (on '{').
    bool bounds(int32_t& lo, int32_t& hi) {
        const size_t at = p;
        ++p;
        skip();
        if (!number(lo)) return false;
        skip();
        hi = lo;
        if (p < s.size() && s[p] == ',') {
            ++p;
            skip();
            hi = -1;
            if (p < s.size() && s[p] >= '0' && s[p] <= '9') {
                if (!number(hi)) return false;
                skip();
            }
        }
        if (p >= s.size() || s[p] != '}') return fail(at, "expected '}' to close the repetition");
        ++p;
        if (hi >= 0 && hi < lo) return fail(at, "repetition {%d,%d}: the maximum is below the minimum", lo, hi);
        if (lo > kMaxRepeat || hi > kMaxRepeat) return fail(at, "repetition bound above %d", kMaxRepeat);
        return true;
    }

    bool element(int depth, int32_t& out) {
        const size_t at = p;
        const char c = s[p];
        if (c == '@') {   // a state loop "@{m,n} name" or a round's marker "@name"
            ++p;
            Expr e;
            e.pos = static_cast<int32_t>(at);
            if (p < s.size() && s[p] == '{') {
                if (!bounds(e.a, e.b)) return false;
                skip();
                e.kind = Expr::kStateLoop;
            } else {
                e.kind = Expr::kNext;
            }
            const size_t ne = name_end(p);
            if (ne == p) return fail(p, "expected a state rule's name after '@'");
            out = add(std::move(e));
            (ast.exprs[static_cast<size_t>(out)].kind == Expr::kNext ? refs : loops).emplace_back(out, std::string(s.substr(p, ne - p)));
            p = ne;
            return true;
        }
        if (c == '"') return literal(out);
        if (c == '[') return char_class(out);
        if (c == '.') {
            ++p;
            Expr e;
            e.kind = Expr::kClass;
            e.pos = static_cast<int32_t>(at);
            e.ranges = {{0u, 0xD7FFu}, {0xE000u, kMaxCp}};
            out = add(std::move(e));
            return true;
        }
        if (c == '(') {
            if (depth >= kMaxNesting) return fail(at, "parentheses nested too deep");
            ++p;
            if (!alternatives(depth + 1, out)) return false;
            skip();
            if (p >= s.size() || s[p] != ')') return fail(at, "'(' without ')'");
            ++p;
            return true;
        }
        if (c == '<' && p + 1 < s.size() && s[p + 1] == '[') {
            p += 2;
            int32_t id = 0;
            if (!number(id)) return false;
            if (s.substr(p, 2) != "]>") return fail(p, "expected ']>' after the token id");
            p += 2;
            if (id < lim.special_lo || id >= lim.special_hi)
                return fail(at, "<[%d]> is not a special token (ids %d to %d)", id, lim.special_lo, lim.special_hi - 1);
            out = add(Expr{.kind = Expr::kSpecial, .a = id, .pos = static_cast<int32_t>(at)});
            return true;
        }
        if (name_char(c)) {
            const size_t e = name_end(p);
            out = add(Expr{.kind = Expr::kRef, .pos = static_cast<int32_t>(at)});
            refs.emplace_back(out, std::string(s.substr(p, e - p)));
            p = e;
            return true;
        }
        return fail(at, "unexpected '%c'", c);
    }

    bool postfix(int32_t& x) {
        for (;;) {
            const size_t save = p;
            skip();
            if (p >= s.size()) {
                p = save;
                return true;
            }
            const size_t at = p;
            int32_t lo = 0, hi = -1;
            const char c = s[p];
            if (c == '*') ++p, lo = 0, hi = -1;
            else if (c == '+') ++p, lo = 1, hi = -1;
            else if (c == '?') ++p, lo = 0, hi = 1;
            else if (c == '{') {
                if (!bounds(lo, hi)) return false;
            } else {
                p = save;
                return true;
            }
            Expr e;
            e.kind = Expr::kRepeat;
            e.a = lo, e.b = hi;
            e.kids = {x};
            e.pos = static_cast<int32_t>(at);
            x = add(std::move(e));
        }
    }

    bool sequence(int depth, int32_t& out) {
        const size_t at = p;
        std::vector<int32_t> items;
        for (;;) {
            skip();
            if (p >= s.size()) break;
            const char c = s[p];
            if (c == '|' || c == ')') break;
            if (name_char(c) && rule_start(p)) break;
            int32_t x = -1;
            if (!element(depth, x) || !postfix(x)) return false;
            items.push_back(x);
        }
        if (items.empty()) out = add(Expr{.kind = Expr::kEmpty, .pos = static_cast<int32_t>(at)});
        else if (items.size() == 1) out = items[0];
        else out = add(Expr{.kind = Expr::kSeq, .kids = std::move(items), .pos = static_cast<int32_t>(at)});
        return true;
    }

    bool alternatives(int depth, int32_t& out) {
        const size_t at = p;
        std::vector<int32_t> alts;
        int32_t x = -1;
        if (!sequence(depth, x)) return false;
        alts.push_back(x);
        for (;;) {
            skip();
            if (p < s.size() && s[p] == '|') {
                ++p;
                if (!sequence(depth, x)) return false;
                alts.push_back(x);
            } else {
                break;
            }
        }
        out = alts.size() == 1 ? alts[0] : add(Expr{.kind = Expr::kAlt, .kids = std::move(alts), .pos = static_cast<int32_t>(at)});
        return true;
    }

    bool grammar() {
        std::unordered_map<std::string, int32_t> index;
        for (;;) {
            skip();
            if (p >= s.size()) break;
            const size_t at = p;
            const size_t e = name_end(p);
            if (e == p) return fail(p, "expected a rule name");
            std::string name(s.substr(p, e - p));
            p = e;
            while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) ++p;
            if (s.substr(p, 3) != "::=") return fail(p, "expected '::=' after the rule name '%s'", name.c_str());
            p += 3;
            int32_t x = -1;
            if (!alternatives(0, x)) return false;
            skip();
            if (p < s.size() && s[p] == ')') return fail(p, "')' without '('");
            if (!index.emplace(name, static_cast<int32_t>(ast.rules.size())).second)
                return fail(at, "rule '%s' is defined twice", name.c_str());
            ast.rules.push_back(Rule{std::move(name), x, static_cast<int32_t>(at)});
        }
        for (const auto& [expr, name] : refs) {
            const auto it = index.find(name);
            if (it == index.end()) return fail(static_cast<size_t>(ast.exprs[static_cast<size_t>(expr)].pos), "undefined rule '%s'", name.c_str());
            ast.exprs[static_cast<size_t>(expr)].a = it->second;
        }
        for (const auto& [expr, name] : loops) {
            const auto it = index.find(name);
            if (it == index.end()) return fail(static_cast<size_t>(ast.exprs[static_cast<size_t>(expr)].pos), "undefined rule '%s'", name.c_str());
            ast.exprs[static_cast<size_t>(expr)].c = it->second;
        }
        const auto root = index.find("root");
        if (root == index.end()) return fail(s.size(), "no rule 'root'");
        ast.root = root->second;
        return true;
    }
};

}  // namespace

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

std::string where(std::string_view text, int32_t pos) {
    int line = 1, col = 1;
    for (int32_t i = 0; i < pos && static_cast<size_t>(i) < text.size(); ++i) {
        if (text[static_cast<size_t>(i)] == '\n') ++line, col = 1;
        else ++col;
    }
    return "line " + std::to_string(line) + ", column " + std::to_string(col);
}

bool parse(std::string_view text, const ParseLimits& limits, Ast& ast, std::string& err) {
    ast = Ast{};
    Parser parser{text, limits, ast, err};
    return parser.grammar();
}

}  // namespace fp4::grammar::gbnf
