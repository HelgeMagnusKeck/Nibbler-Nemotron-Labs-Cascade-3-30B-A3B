// gbnf_ref.h - the tests' slow reference matcher for GBNF (gbnf_tests.cpp): it walks the parse tree itself (no
// automaton, no precomputed masks, no trie), with stacks of (expression, progress) items, character classes matched
// by code point with its own UTF-8 prefix rules and state loops read from their rules as written, the rounds counted
// on the stack. Correctness first; stacks are numbered and each (stack, byte) step is remembered, so that a mask over
// all 248,320 ids costs tens of milliseconds.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/chat/call_names.h"
#include "src/grammar/constraint.h"
#include "src/grammar/gbnf_parse.h"

namespace fp4::grammar::test {

class RefMatcher {
public:
    using Stack = std::vector<uint64_t>;   // items: expr << 32 | progress; the top is the back
    using Set = std::vector<int32_t>;      // stack numbers, sorted, unique; the empty stack: the root has ended

    explicit RefMatcher(const gbnf::Ast& ast) : ast_(ast) {}

    Set start() {
        std::vector<Stack> out, seen;
        close(Stack{item(ast_.rules[static_cast<size_t>(ast_.root)].expr, 0)}, out, seen);
        return number(out);
    }

    void step_byte(const Set& s, uint8_t b, Set& out) {
        out.clear();
        for (const int32_t st : s) {
            const Set& r = memo_step(st, b);
            out.insert(out.end(), r.begin(), r.end());
        }
        if (s.size() > 1) canon(out);
    }

    Set step_special(const Set& s, int32_t id) {
        std::vector<Stack> out, seen;
        for (const int32_t n : s) {
            const Stack st = stacks_[static_cast<size_t>(n)];
            if (st.empty()) continue;
            const Expr& e = expr(st.back());
            if (e.kind == Expr::kSpecial && e.a == id) {
                Stack c = st;
                c.pop_back();
                seen.clear();
                close(std::move(c), out, seen);
            }
        }
        return number(out);
    }

    Set step_token(const Set& s, int32_t id, const text::Tokenizer& tok) {
        if (tok.is_special(id)) return step_special(s, id);
        Set cur = s, nx;
        for (const char c : tok.token_bytes(id)) {
            step_byte(cur, static_cast<uint8_t>(c), nx);
            cur.swap(nx);
            if (cur.empty()) break;
        }
        return cur;
    }

    bool done(const Set& s) const {
        if (s.empty()) return false;
        for (const int32_t n : s)
            if (!stacks_[static_cast<size_t>(n)].empty()) return false;
        return true;
    }

    // Every id the set allows next, one bit each (kMaskWords words): each token's bytes stepped from the set, the steps
    // of a prefix shared with the previous token (in byte order) reused.
    void mask(const Set& s, const chat::TokenIndex& index, std::vector<uint32_t>& bits) {
        bits.assign(static_cast<size_t>(kMaskWords), 0u);
        lv_.resize(260);
        lv_[0] = s;
        size_t valid = 0;
        std::string_view prev;
        for (int i = 0; i < index.size(); ++i) {
            const std::string_view b = index.bytes(i);
            size_t d = 0;
            const size_t lim = std::min({b.size(), prev.size(), valid});
            while (d < lim && b[d] == prev[d]) ++d;
            while (d < b.size()) {
                step_byte(lv_[d], static_cast<uint8_t>(b[d]), lv_[d + 1]);
                ++d;
                if (lv_[d].empty()) break;
            }
            valid = d;
            prev = b;
            if (d == b.size() && !lv_[d].empty()) bits[static_cast<size_t>(index.id(i)) >> 5] |= 1u << (index.id(i) & 31);
        }
        for (const int32_t n : s) {
            const Stack& st = stacks_[static_cast<size_t>(n)];
            if (st.empty()) continue;
            const Expr& e = expr(st.back());
            if (e.kind == Expr::kSpecial) bits[static_cast<size_t>(e.a) >> 5] |= 1u << (e.a & 31);
        }
    }

private:
    using Expr = gbnf::Expr;
    struct StackHash {
        size_t operator()(const Stack& s) const {
            uint64_t h = 1469598103934665603ull;
            for (const uint64_t x : s) h = (h ^ x) * 1099511628211ull;
            return static_cast<size_t>(h ^ (h >> 31));
        }
    };

    static uint64_t item(int32_t e, uint32_t k) { return static_cast<uint64_t>(static_cast<uint32_t>(e)) << 32 | k; }
    static int32_t ex(uint64_t it) { return static_cast<int32_t>(it >> 32); }
    static uint32_t pr(uint64_t it) { return static_cast<uint32_t>(it); }
    const Expr& expr(uint64_t it) const { return ast_.exprs[static_cast<size_t>(ex(it))]; }

    // A state rule's alternatives, nested ones flattened.
    const std::vector<int32_t>& alternatives(int32_t rule) {
        auto [it, fresh] = alts_.try_emplace(rule);
        if (fresh) {
            std::vector<int32_t> todo{ast_.rules[static_cast<size_t>(rule)].expr};
            while (!todo.empty()) {
                const int32_t x = todo.back();
                todo.pop_back();
                const Expr& e = ast_.exprs[static_cast<size_t>(x)];
                if (e.kind == Expr::kAlt) todo.insert(todo.end(), e.kids.rbegin(), e.kids.rend());
                else it->second.push_back(x);
            }
        }
        return it->second;
    }

    static void canon(Set& s) {
        std::sort(s.begin(), s.end());
        s.erase(std::unique(s.begin(), s.end()), s.end());
    }

    int32_t id_of(const Stack& st) {
        const auto it = ids_.find(st);
        if (it != ids_.end()) return it->second;
        const int32_t id = static_cast<int32_t>(stacks_.size());
        stacks_.push_back(st);
        ids_.emplace(st, id);
        return id;
    }

    Set number(const std::vector<Stack>& v) {
        Set s;
        for (const Stack& st : v) s.push_back(id_of(st));
        canon(s);
        return s;
    }

    // Expands the top until it is a terminal (or the stack is empty), every way the grammar allows.
    void close(Stack st, std::vector<Stack>& out, std::vector<Stack>& seen) {
        for (;;) {
            if (st.empty()) {
                out.push_back(st);
                return;
            }
            const uint64_t t = st.back();
            const Expr& e = expr(t);
            switch (e.kind) {
                case Expr::kEmpty: st.pop_back(); continue;
                case Expr::kSeq:
                    if (pr(t) == e.kids.size()) {
                        st.pop_back();
                        continue;
                    }
                    // an item that would only pop once reached is not kept: the last part takes the sequence's place
                    if (pr(t) + 1 == e.kids.size()) {
                        st.back() = item(e.kids[pr(t)], 0);
                        continue;
                    }
                    st.back() = item(ex(t), pr(t) + 1);
                    st.push_back(item(e.kids[pr(t)], 0));
                    continue;
                case Expr::kRef: st.back() = item(ast_.rules[static_cast<size_t>(e.a)].expr, 0); continue;
                case Expr::kNext: st.pop_back(); continue;   // the round's state was taken when the round began
                case Expr::kStateLoop: {
                    // progress: 0 before the first round, else (rounds << 16 | state rule) + 1
                    if (std::find(seen.begin(), seen.end(), st) != seen.end()) return;
                    seen.push_back(st);
                    const uint32_t k = pr(t) == 0 ? 0 : (pr(t) - 1) >> 16;
                    const int32_t rule = pr(t) == 0 ? e.c : static_cast<int32_t>((pr(t) - 1) & 0xFFFF);
                    const uint32_t lo = static_cast<uint32_t>(e.a);
                    for (const int32_t a : alternatives(rule)) {
                        const Expr& x = ast_.exprs[static_cast<size_t>(a)];
                        const bool round = x.kind == Expr::kSeq && ast_.exprs[static_cast<size_t>(x.kids.back())].kind == Expr::kNext;
                        Stack c = st;
                        if (!round) {   // a way out
                            if (k < lo && e.b != 0) continue;
                            c.back() = item(a, 0);
                        } else {
                            if (e.b >= 0 && k >= static_cast<uint32_t>(e.b)) continue;
                            const uint32_t nk = e.b < 0 ? std::min(k + 1, lo) : k + 1;
                            const int32_t to = ast_.exprs[static_cast<size_t>(x.kids.back())].a;
                            c.back() = item(ex(t), (nk << 16 | static_cast<uint32_t>(to)) + 1);
                            c.push_back(item(a, 0));
                        }
                        close(std::move(c), out, seen);
                    }
                    return;
                }
                case Expr::kAlt:
                case Expr::kRepeat: {
                    if (std::find(seen.begin(), seen.end(), st) != seen.end()) return;   // a loop that read nothing
                    seen.push_back(st);
                    if (e.kind == Expr::kAlt) {
                        for (const int32_t k : e.kids) {
                            Stack c = st;
                            c.back() = item(k, 0);
                            close(std::move(c), out, seen);
                        }
                        return;
                    }
                    const uint32_t k = pr(t), lo = static_cast<uint32_t>(e.a);
                    if (k >= lo) {
                        Stack c = st;
                        c.pop_back();
                        close(std::move(c), out, seen);
                    }
                    if (e.b < 0 || k < static_cast<uint32_t>(e.b)) {
                        Stack c = st;
                        if (e.b >= 0 && k + 1 == static_cast<uint32_t>(e.b)) {   // the last round: the body takes its place
                            c.back() = item(e.kids[0], 0);
                        } else {
                            c.back() = item(ex(t), e.b < 0 ? std::min(k + 1, lo) : k + 1);
                            c.push_back(item(e.kids[0], 0));
                        }
                        close(std::move(c), out, seen);
                    }
                    return;
                }
                case Expr::kBytes:
                case Expr::kClass:
                case Expr::kSpecial: out.push_back(st); return;
            }
        }
    }

    // The code points a valid UTF-8 prefix p (n bytes) can still become: -1 invalid, 0 unfinished, 1 complete.
    static int utf8_prefix(const uint8_t* p, int n, uint32_t& lo, uint32_t& hi) {
        const uint8_t b0 = p[0];
        int need = 0;
        uint32_t v = 0;
        uint8_t lo2 = 0x80, hi2 = 0xBF;
        if (b0 < 0x80) need = 1, v = b0;
        else if (b0 >= 0xC2 && b0 <= 0xDF) need = 2, v = b0 & 0x1Fu;
        else if (b0 >= 0xE0 && b0 <= 0xEF) need = 3, v = b0 & 0x0Fu;
        else if (b0 >= 0xF0 && b0 <= 0xF4) need = 4, v = b0 & 0x07u;
        else return -1;
        if (b0 == 0xE0) lo2 = 0xA0;
        if (b0 == 0xED) hi2 = 0x9F;
        if (b0 == 0xF0) lo2 = 0x90;
        if (b0 == 0xF4) hi2 = 0x8F;
        if (n > need) return -1;
        uint32_t a = v, z = v;
        for (int i = 1; i < need; ++i) {
            const uint8_t mn = i == 1 ? lo2 : 0x80, mx = i == 1 ? hi2 : 0xBF;
            if (i < n) {
                if (p[i] < mn || p[i] > mx) return -1;
                a = a << 6 | (p[i] & 0x3Fu);
                z = z << 6 | (p[i] & 0x3Fu);
            } else {
                a = a << 6 | (mn & 0x3Fu);
                z = z << 6 | (mx & 0x3Fu);
            }
        }
        lo = a, hi = z;
        return n == need ? 1 : 0;
    }

    const Set& memo_step(int32_t sid, uint8_t b) {
        const uint64_t key = static_cast<uint64_t>(static_cast<uint32_t>(sid)) << 8 | b;
        auto it = memo_.find(key);
        if (it != memo_.end()) return it->second;
        std::vector<Stack> out, seen;
        const Stack st = stacks_[static_cast<size_t>(sid)];
        if (!st.empty()) {
            const uint64_t t = st.back();
            const Expr& e = expr(t);
            if (e.kind == Expr::kBytes) {
                const uint32_t k = pr(t);
                if (static_cast<uint8_t>(e.bytes[k]) == b) {
                    Stack c = st;
                    if (k + 1 == e.bytes.size()) c.pop_back();
                    else c.back() = item(ex(t), k + 1);
                    close(std::move(c), out, seen);
                }
            } else if (e.kind == Expr::kClass) {
                // progress: the bytes of the unfinished character, their count in the top byte
                const uint32_t k = pr(t);
                const int n = static_cast<int>(k >> 24);
                uint8_t p[4] = {static_cast<uint8_t>(k), static_cast<uint8_t>(k >> 8), static_cast<uint8_t>(k >> 16), 0};
                p[n] = b;
                uint32_t lo = 0, hi = 0;
                const int r = utf8_prefix(p, n + 1, lo, hi);
                bool hit = false;
                for (const auto& [a, z] : e.ranges)
                    if (a <= hi && z >= lo) hit = true;
                if (r == 1 && hit) {
                    Stack c = st;
                    c.pop_back();
                    close(std::move(c), out, seen);
                } else if (r == 0 && hit) {
                    Stack c = st;
                    const uint32_t nk = static_cast<uint32_t>(n + 1) << 24 | p[0] | static_cast<uint32_t>(p[1]) << 8 |
                                        static_cast<uint32_t>(p[2]) << 16;
                    c.back() = item(ex(t), nk);
                    out.push_back(std::move(c));
                }
            }
        }
        Set ids = number(out);
        return memo_.emplace(key, std::move(ids)).first->second;
    }

    const gbnf::Ast& ast_;
    std::vector<Stack> stacks_;
    std::unordered_map<Stack, int32_t, StackHash> ids_;
    std::unordered_map<uint64_t, Set> memo_;
    std::unordered_map<int32_t, std::vector<int32_t>> alts_;
    std::vector<Set> lv_;
};

}  // namespace fp4::grammar::test
