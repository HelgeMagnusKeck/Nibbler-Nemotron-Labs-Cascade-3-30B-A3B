// gbnf_fsm.cpp - from expression trees to the Machine (gbnf_fsm.h): a Thompson NFA per rule (character classes as
// UTF-8 byte sequences), the checks (left recursion, rules that can never end), inlining, subset construction per
// rule over byte classes, and a trim that leaves only nodes from which the root can still be completed - so that any
// stack the matcher holds is a viable prefix of some sentence.
#include "src/grammar/gbnf_fsm.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <unordered_map>

namespace fp4::grammar::gbnf {

namespace {

enum : uint8_t { kEByte, kERef, kESpec, kELoop };

struct NEdge {
    int32_t to;
    int32_t arg;   // kERef: AST rule; kESpec: token id; kELoop: the loop (Builder::loops)
    uint8_t kind, lo, hi;
    int32_t src;   // kERef: the reference expression
};

struct NState {
    std::vector<int32_t> eps;
    std::vector<NEdge> out;
};

// One pool of NFA states for any number of rules.
struct Nfa {
    std::vector<NState> st;
    size_t budget = 0;
    bool overflow = false;

    int32_t make() {
        if (st.size() >= budget) overflow = true;
        st.emplace_back();
        return static_cast<int32_t>(st.size() - 1);
    }
    void eps(int32_t a, int32_t b) {
        if (a != b) st[static_cast<size_t>(a)].eps.push_back(b);
    }
    void edge(int32_t a, uint8_t kind, int32_t arg, uint8_t lo, uint8_t hi, int32_t to, int32_t src = -1) {
        st[static_cast<size_t>(a)].out.push_back(NEdge{to, arg, kind, lo, hi, src});
    }
};

// One run of the UTF-8 forms of a code point range: n bytes, byte i in [lo[i], hi[i]].
struct Seq {
    int n = 0;
    uint8_t lo[4] = {}, hi[4] = {};
};

int encode(uint32_t cp, uint8_t* b) {
    std::string s;
    put_utf8(cp, s);
    std::memcpy(b, s.data(), s.size());
    return static_cast<int>(s.size());
}

// Splits [lo, hi] until every piece's UTF-8 forms are a product of byte ranges (the classic construction: first by
// encoded length, then wherever a continuation byte's range would not be full).
void utf8_split(uint32_t lo, uint32_t hi, std::vector<Seq>& out) {
    if (lo > hi) return;
    static constexpr uint32_t kLast[3] = {0x7F, 0x7FF, 0xFFFF};
    for (const uint32_t b : kLast) {
        if (lo <= b && hi > b) {
            utf8_split(lo, b, out);
            utf8_split(b + 1, hi, out);
            return;
        }
    }
    const int n = hi <= 0x7F ? 1 : hi <= 0x7FF ? 2 : hi <= 0xFFFF ? 3 : 4;
    for (int i = 1; i < n; ++i) {
        const uint32_t m = (1u << (6 * i)) - 1;
        if ((lo & ~m) == (hi & ~m)) continue;
        if ((lo & m) != 0) {
            utf8_split(lo, lo | m, out);
            utf8_split((lo | m) + 1, hi, out);
            return;
        }
        if ((hi & m) != m) {
            utf8_split(lo, (hi & ~m) - 1, out);
            utf8_split(hi & ~m, hi, out);
            return;
        }
    }
    Seq s;
    s.n = n;
    encode(lo, s.lo);
    encode(hi, s.hi);
    out.push_back(s);
}

// A state rule read apart (gbnf_parse.h): its rounds (the parts before the marker, the state rule after) and its
// ways out.
struct Round {
    std::vector<int32_t> parts;
    int32_t to;
};
struct StateRule {
    std::vector<Round> rounds;
    std::vector<int32_t> exits;
};

// The counted loops of the NFA (gbnf_fsm.h Loop): the rounds' bodies, each built apart (a machine rule of its own) with
// the slot it leads to, and per slot the rounds that may follow; a plain loop is one slot with one round.
struct NBody {
    int32_t start, fin, to;
};
struct NMove {
    int32_t body, to;
};
struct NGroup {
    int32_t min, max, first, count;   // the entry slot is `first`
};
struct NLoops {
    std::vector<NBody> bodies;
    std::vector<int32_t> slot_group, slot_rule;   // per slot: its loop, its state rule (-1 for a plain loop)
    std::vector<std::vector<NMove>> slot_moves;
    std::vector<NGroup> groups;
};

struct Builder {
    const Ast& ast;
    Nfa& nfa;
    const std::vector<uint8_t>* inline_rule = nullptr;   // per reference expression; null: every reference a call
    const std::vector<uint8_t>* dead_rule = nullptr;     // references to these lead nowhere
    const std::vector<uint8_t>* tail = nullptr;          // per expression: a rule's call of itself in tail position
    std::vector<std::pair<int32_t, int32_t>> active;     // the rules being built, innermost last: (rule, start state)
    int loop_from = 0;                                   // repeats this long are counted loops (BuildOptions)
    bool cap = false;   // copy such repeats at most three times: the facts of step 1 come out the same as for all copies
    NLoops* loops = nullptr;                             // where they become loops (needs the two below)
    const std::vector<uint8_t>* nullable_rule = nullptr;
    const std::vector<uint8_t>* productive_rule = nullptr;
    const std::vector<StateRule>* states = nullptr;      // per rule (empty for rules that are no state rule)
    const std::vector<std::vector<int32_t>>* reached = nullptr;   // per state loop's first state: the states, it first

    bool dead(int32_t r) const { return dead_rule && (*dead_rule)[static_cast<size_t>(r)]; }
    const StateRule& srule(int32_t r) const { return (*states)[static_cast<size_t>(r)]; }
    bool parts_empty(const std::vector<int32_t>& v) const {
        for (const int32_t k : v)
            if (!empty(k)) return false;
        return true;
    }
    bool parts_live(const std::vector<int32_t>& v) const {
        for (const int32_t k : v)
            if (!live(k)) return false;
        return true;
    }
    // The expression's structure as text, rules by index: equal texts match equal strings (the rounds and ways out of
    // a state loop are built once per text).
    std::string canon(int32_t x) const {
        const Expr& e = ast.exprs[static_cast<size_t>(x)];
        std::string k(1, static_cast<char>('A' + e.kind));
        k += std::to_string(e.a) + ',' + std::to_string(e.b) + ',' + std::to_string(e.c);
        if (e.kind == Expr::kBytes) k += ':' + std::to_string(e.bytes.size()) + ':' + e.bytes;
        for (const auto& [lo, hi] : e.ranges) k += ':' + std::to_string(lo) + '-' + std::to_string(hi);
        for (const int32_t c : e.kids) k += '(' + canon(c) + ')';
        return k;
    }
    // Whether expression x can match the empty text / matches some text.
    bool empty(int32_t x) const {
        const Expr& e = ast.exprs[static_cast<size_t>(x)];
        switch (e.kind) {
            case Expr::kStateLoop:
                if (e.a > 0 && e.b != 0) return false;
                for (const int32_t k : srule(e.c).exits)
                    if (empty(k)) return true;
                return false;
            case Expr::kEmpty:
            case Expr::kNext: return true;
            case Expr::kSeq:
                for (const int32_t k : e.kids)
                    if (!empty(k)) return false;
                return true;
            case Expr::kAlt:
                for (const int32_t k : e.kids)
                    if (empty(k)) return true;
                return false;
            case Expr::kBytes: return e.bytes.empty();
            case Expr::kRef: return (*nullable_rule)[static_cast<size_t>(e.a)] && !dead(e.a);
            case Expr::kRepeat: return e.a == 0 || empty(e.kids[0]);
            default: return false;
        }
    }
    bool live(int32_t x) const {
        const Expr& e = ast.exprs[static_cast<size_t>(x)];
        switch (e.kind) {
            case Expr::kSeq:
                for (const int32_t k : e.kids)
                    if (!live(k)) return false;
                return true;
            case Expr::kAlt:
                for (const int32_t k : e.kids)
                    if (live(k)) return true;
                return false;
            case Expr::kClass: return !e.ranges.empty();
            case Expr::kRef: return (*productive_rule)[static_cast<size_t>(e.a)] && !dead(e.a);
            case Expr::kRepeat: return e.a == 0 || live(e.kids[0]);
            case Expr::kStateLoop: {   // every state can go on and end (checked): a way out of the first, or a round
                const StateRule& r = srule(e.c);
                if (e.a == 0 || e.b == 0) {
                    for (const int32_t k : r.exits)
                        if (live(k)) return true;
                    return false;
                }
                for (const Round& rd : r.rounds)
                    if (parts_live(rd.parts)) return true;
                return false;
            }
            default: return true;
        }
    }
    int32_t build_parts(const std::vector<int32_t>& parts, int32_t from) {
        for (const int32_t k : parts) from = build(k, from);
        return from;
    }
    // The ways out of state rule r from q, all to `end`; with `memo` each text once per loop.
    void exits(int32_t r, int32_t q, int32_t end, std::unordered_map<std::string, int32_t>* memo) {
        for (const int32_t x : srule(r).exits) {
            if (memo) {
                const auto [it, fresh] = memo->try_emplace(canon(x), -1);
                if (!fresh) {
                    nfa.eps(q, it->second);
                    continue;
                }
                it->second = nfa.make();
                nfa.eps(q, it->second);
                nfa.eps(build(x, it->second), end);
                continue;
            }
            const int32_t s = nfa.make();
            nfa.eps(q, s);
            nfa.eps(build(x, s), end);
        }
    }
    // A state loop: in step 1 (no `loops`) the states as plain loop states, with a first round copied out when one is
    // needed, which gives the facts; else slots, rounds built apart and each slot's ways out (NLoops).
    int32_t state_loop(const Expr& e, int32_t from) {
        const std::vector<int32_t>& grp = (*reached)[static_cast<size_t>(e.c)];
        const int32_t end = nfa.make();
        if (e.b == 0) {
            exits(e.c, from, end, nullptr);
            return end;
        }
        if (!loops) {
            std::unordered_map<int32_t, int32_t> q;
            for (const int32_t r : grp) q[r] = nfa.make();
            const auto rounds = [&](int32_t r, int32_t at) {
                for (const Round& rd : srule(r).rounds) {
                    const int32_t s = nfa.make();
                    nfa.eps(at, s);
                    nfa.eps(build_parts(rd.parts, s), q[rd.to]);
                }
            };
            for (const int32_t r : grp) {
                exits(r, q[r], end, nullptr);
                rounds(r, q[r]);
            }
            if (e.a == 0) nfa.eps(from, q[e.c]);
            else rounds(e.c, from);
            return end;
        }
        NLoops& L = *loops;
        const auto g = static_cast<int32_t>(L.groups.size());
        const auto first = static_cast<int32_t>(L.slot_group.size());
        std::unordered_map<int32_t, int32_t> slot;
        for (size_t k = 0; k < grp.size(); ++k) slot[grp[k]] = first + static_cast<int32_t>(k);
        std::unordered_map<std::string, int32_t> memo;
        for (size_t k = 0; k < grp.size(); ++k) {
            const int32_t x = nfa.make();
            nfa.edge(from, kELoop, first + static_cast<int32_t>(k), 0, 0, x);
            if (k == 0 && e.a == 0) nfa.eps(from, x);
            exits(grp[k], x, end, &memo);
            L.slot_group.push_back(g);
            L.slot_rule.push_back(grp[k]);
            L.slot_moves.emplace_back();
        }
        std::unordered_map<std::string, int32_t> bodies;
        for (size_t k = 0; k < grp.size(); ++k)
            for (const Round& rd : srule(grp[k]).rounds) {
                const int32_t to = slot[rd.to];
                std::string key = std::to_string(to);
                for (const int32_t p : rd.parts) key += ';' + canon(p);
                const auto [it, fresh] = bodies.try_emplace(key, static_cast<int32_t>(L.bodies.size()));
                if (fresh) {
                    const int32_t sb = nfa.make();
                    std::vector<std::pair<int32_t, int32_t>> around;
                    around.swap(active);
                    const int32_t fb = build_parts(rd.parts, sb);
                    active.swap(around);
                    L.bodies.push_back(NBody{sb, fb, to});
                }
                L.slot_moves[static_cast<size_t>(first) + k].push_back(NMove{it->second, to});
            }
        L.groups.push_back(NGroup{std::max(e.a, 1), e.b, first, static_cast<int32_t>(grp.size())});
        return end;
    }

    void class_edges(const std::vector<std::pair<uint32_t, uint32_t>>& ranges, int32_t from, int32_t end) {
        std::vector<Seq> seqs;
        for (const auto& r : ranges) utf8_split(r.first, r.second, seqs);
        // states shared by suffix: every run that ends with the same continuation ranges ends through the same states
        std::unordered_map<std::string, int32_t> memo;
        for (const Seq& s : seqs) {
            int32_t to = end;
            std::string key;
            for (int i = s.n - 1; i >= 1; --i) {
                key.insert(key.begin(), {static_cast<char>(s.lo[i]), static_cast<char>(s.hi[i])});
                const auto it = memo.find(key);
                if (it != memo.end()) {
                    to = it->second;
                    continue;
                }
                const int32_t st = nfa.make();
                nfa.edge(st, kEByte, 0, s.lo[i], s.hi[i], to);
                memo.emplace(key, st);
                to = st;
            }
            nfa.edge(from, kEByte, 0, s.lo[0], s.hi[0], to);
        }
    }

    // Thompson construction from `from`; returns the end state.
    int32_t build(int32_t x, int32_t from) {
        if (nfa.overflow) return from;
        const Expr& e = ast.exprs[static_cast<size_t>(x)];
        switch (e.kind) {
            case Expr::kEmpty: return from;
            case Expr::kSeq: {
                int32_t cur = from;
                for (const int32_t k : e.kids) cur = build(k, cur);
                return cur;
            }
            case Expr::kAlt: {
                const int32_t end = nfa.make();
                for (const int32_t k : e.kids) {
                    const int32_t s = nfa.make();
                    nfa.eps(from, s);
                    nfa.eps(build(k, s), end);
                }
                return end;
            }
            case Expr::kBytes: {
                int32_t cur = from;
                for (const char c : e.bytes) {
                    const int32_t n = nfa.make();
                    const auto b = static_cast<uint8_t>(c);
                    nfa.edge(cur, kEByte, 0, b, b, n);
                    cur = n;
                }
                return cur;
            }
            case Expr::kClass: {
                const int32_t end = nfa.make();
                class_edges(e.ranges, from, end);
                return end;
            }
            case Expr::kRef: {
                if (dead_rule && (*dead_rule)[static_cast<size_t>(e.a)]) return nfa.make();   // unreachable end
                if (tail && (*tail)[static_cast<size_t>(x)]) {
                    // calling itself and then only ending is going round again: a jump to this copy's start, no frame
                    for (auto it = active.rbegin(); it != active.rend(); ++it)
                        if (it->first == e.a) {
                            nfa.eps(from, it->second);
                            return nfa.make();   // nothing follows the call but the end the jump reaches anyway
                        }
                }
                if (inline_rule && (*inline_rule)[static_cast<size_t>(x)]) {
                    const int32_t s = nfa.make();   // a start of its own, which the copy's tail calls may jump to
                    nfa.eps(from, s);
                    active.emplace_back(e.a, s);
                    const int32_t end = build(ast.rules[static_cast<size_t>(e.a)].expr, s);
                    active.pop_back();
                    return end;
                }
                const int32_t n = nfa.make();
                nfa.edge(from, kERef, e.a, 0, 0, n, x);
                return n;
            }
            case Expr::kSpecial: {
                const int32_t n = nfa.make();
                nfa.edge(from, kESpec, e.a, 0, 0, n);
                return n;
            }
            case Expr::kStateLoop: return state_loop(e, from);
            case Expr::kNext: return nfa.make();   // only in state rules, which are read apart, never built alone
            case Expr::kRepeat: {
                const int32_t kid = e.kids[0];
                const bool counted = loop_from > 0 && (e.b >= loop_from || (e.b < 0 && e.a >= loop_from));
                if (counted && loops && !empty(kid) && live(kid)) {
                    // the body as a rule of its own, built apart: no jumps from it to the starts of the rules around
                    const int32_t sb = nfa.make();
                    std::vector<std::pair<int32_t, int32_t>> around;
                    around.swap(active);
                    const int32_t fb = build(kid, sb);
                    active.swap(around);
                    const auto j = static_cast<int32_t>(loops->slot_group.size());
                    loops->slot_group.push_back(static_cast<int32_t>(loops->groups.size()));
                    loops->slot_rule.push_back(-1);
                    loops->slot_moves.push_back({NMove{static_cast<int32_t>(loops->bodies.size()), j}});
                    loops->bodies.push_back(NBody{sb, fb, j});
                    loops->groups.push_back(NGroup{std::max(e.a, 1), e.b, j, 1});
                    const int32_t exit = nfa.make();
                    nfa.edge(from, kELoop, j, 0, 0, exit);
                    if (e.a == 0) nfa.eps(from, exit);
                    return exit;
                }
                const int32_t lo = counted && cap ? std::min(e.a, 2) : e.a;
                const int32_t hi = counted && cap && e.b >= 0 ? std::min(e.b, 3) : e.b;
                int32_t cur = from;
                for (int32_t i = 0; i < lo && !nfa.overflow; ++i) cur = build(kid, cur);
                if (hi < 0) {   // a fresh loop state, so that the loop cannot reach back into what came before
                    const int32_t s = nfa.make();
                    nfa.eps(cur, s);
                    nfa.eps(build(kid, s), s);
                    return s;
                }
                const int32_t end = nfa.make();
                nfa.eps(cur, end);
                for (int32_t i = lo; i < hi && !nfa.overflow; ++i) {
                    cur = build(kid, cur);
                    nfa.eps(cur, end);
                }
                return end;
            }
        }
        return from;
    }
};

// Breadth-first from `start` along eps edges and the edges `pass` lets through; true when `fin` is reached. The
// callees of every reference met on the way go to `calls`.
template <class Pass>
bool reach(const Nfa& nfa, int32_t start, int32_t fin, Pass&& pass, std::vector<int32_t>* calls, std::vector<uint32_t>& stamp,
           uint32_t& gen, uint64_t& visits) {
    ++gen;
    std::vector<int32_t> todo{start};
    stamp[static_cast<size_t>(start)] = gen;
    bool found = false;
    while (!todo.empty()) {
        const int32_t s = todo.back();
        todo.pop_back();
        ++visits;
        if (s == fin) found = true;
        const NState& n = nfa.st[static_cast<size_t>(s)];
        auto visit = [&](int32_t t) {
            if (stamp[static_cast<size_t>(t)] != gen) stamp[static_cast<size_t>(t)] = gen, todo.push_back(t);
        };
        for (const int32_t t : n.eps) visit(t);
        for (const NEdge& e : n.out) {
            if (calls && e.kind == kERef) calls->push_back(e.arg);
            if (pass(e)) visit(e.to);
        }
    }
    return found;
}

// Whether expression x holds a large character class (`big`) and a loop that reads one (`broad`), looking into the
// rules it inlines (`inl`: per reference expression).
void breadth(const Ast& ast, int32_t x, bool in_loop, const std::vector<uint8_t>& inl, const std::vector<uint8_t>& rbig,
             const std::vector<uint8_t>& rbroad, uint8_t& big, uint8_t& broad) {
    constexpr uint64_t kBigClass = 16;   // code points: [ \t\n] and [0-9] stay narrow, [^"\\] and [a-z] do not
    const Expr& e = ast.exprs[static_cast<size_t>(x)];
    switch (e.kind) {
        case Expr::kClass: {
            uint64_t n = 0;
            for (const auto& [lo, hi] : e.ranges) n += hi - lo + 1;
            if (n >= kBigClass) big = 1, broad = static_cast<uint8_t>(broad | (in_loop ? 1 : 0));
            break;
        }
        case Expr::kRef: {
            const size_t c = static_cast<size_t>(e.a);
            if (!inl[static_cast<size_t>(x)]) break;
            big = static_cast<uint8_t>(big | rbig[c]);
            broad = static_cast<uint8_t>(broad | rbroad[c] | (in_loop && rbig[c] ? 1 : 0));
            break;
        }
        case Expr::kRepeat:
            breadth(ast, e.kids[0], in_loop || e.b < 0 || e.b > 4, inl, rbig, rbroad, big, broad);
            break;
        case Expr::kStateLoop:   // its rounds are rules of every copy: a rule holding one is not copied about
            big = 1, broad = 1;
            break;
        case Expr::kSeq:
        case Expr::kAlt:
            for (const int32_t k : e.kids) breadth(ast, k, in_loop, inl, rbig, rbroad, big, broad);
            break;
        default: break;
    }
}

struct VecHash {
    size_t operator()(const std::vector<int32_t>& v) const {
        uint64_t h = 1469598103934665603ull;
        for (const int32_t x : v) h = (h ^ static_cast<uint32_t>(x)) * 1099511628211ull;
        return static_cast<size_t>(h ^ (h >> 29));
    }
};

struct DNode {
    std::vector<std::pair<int32_t, int32_t>> bytes;   // (class, node)
    std::vector<std::pair<int32_t, int32_t>> refs;    // (machine rule, node)
    std::vector<std::pair<int32_t, int32_t>> specs;   // (token id, node)
    std::vector<std::pair<int32_t, int32_t>> loops;   // (loop, its exit node)
    bool fin = false;
};

}  // namespace

size_t Machine::bytes() const {
    size_t b = sizeof(Machine);
    b += next.capacity() * sizeof(uint16_t) + flags.capacity() + rule_of.capacity() * sizeof(int32_t) + ends_text.capacity();
    b += (ref_at.capacity() + spec_at.capacity() + ret_at.capacity()) * sizeof(uint32_t);
    b += (refs.capacity() + specs.capacity()) * sizeof(Edge);
    b += (rule_start.capacity() + rets.capacity() + loop_of_rule.capacity()) * sizeof(int32_t) + loops.capacity() * sizeof(Loop) +
         moves.capacity() * sizeof(Move);
    for (const std::string& s : rule_name) b += sizeof(std::string) + s.capacity();
    return b;
}

bool build_machine(const Ast& ast, std::string_view text, const BuildOptions& opt, Machine& m, std::string& err,
                   Budget* budget) {
    const size_t nrules = ast.rules.size();
    Nfa nfa;
    nfa.budget = opt.max_nfa_states;
    auto too_large = [&] {
        err = "grammar too large: over " + std::to_string(opt.max_nfa_states) + " automaton states (a large {m,n}?)";
        return false;
    };
    Budget own(opt.max_machine_work, deadline_in(opt.max_ms));
    Budget& bud = budget ? *budget : own;
    uint64_t visits = 0, charged = 0;   // automaton states visited, and how many of them the budget has seen
    auto spent = [&] {
        if (visits - charged < 4096) return bud.over();
        const bool ok = bud.charge(visits - charged);
        charged = visits;
        return !ok;
    };
    auto too_costly = [&] {
        err = bud.out_of_time() ? "grammar too expensive: building its automaton took over " + std::to_string(static_cast<int>(opt.max_ms)) + " ms"
                                : "grammar too expensive: building its automaton takes over " + std::to_string(opt.max_machine_work / 1000000) + "M steps";
        return false;
    };

    // 0. State rules (gbnf_parse.h): what state loops start in and rounds go on in. They are read apart: their
    //    alternatives are rounds (a sequence ending in the marker, nowhere else) and ways out; they are never called.
    std::vector<StateRule> srules(nrules);
    std::vector<std::vector<int32_t>> reached(nrules);
    {
        std::vector<uint8_t> is_state(nrules, 0);
        for (const Expr& e : ast.exprs) {
            if (e.kind == Expr::kStateLoop) is_state[static_cast<size_t>(e.c)] = 1;
            if (e.kind == Expr::kNext) is_state[static_cast<size_t>(e.a)] = 1;
        }
        for (const Expr& e : ast.exprs)
            if (e.kind == Expr::kRef && is_state[static_cast<size_t>(e.a)]) {
                err = where(text, e.pos) + ": '" + ast.rules[static_cast<size_t>(e.a)].name +
                      "' is a state rule (a state loop's), not a rule to call";
                return false;
            }
        if (is_state[static_cast<size_t>(ast.root)]) {
            err = where(text, ast.rules[static_cast<size_t>(ast.root)].pos) + ": 'root' cannot be a state rule";
            return false;
        }
        // the first marker in x, or -1
        const auto marker = [&](int32_t x, auto&& self) -> int32_t {
            const Expr& e = ast.exprs[static_cast<size_t>(x)];
            if (e.kind == Expr::kNext) return x;
            for (const int32_t k : e.kids)
                if (const int32_t found = self(k, self); found >= 0) return found;
            return -1;
        };
        const auto misplaced = [&](int32_t mk) {
            err = where(text, ast.exprs[static_cast<size_t>(mk)].pos) +
                  ": a round's marker '@' stands only at the end of a state rule's alternative";
            return false;
        };
        for (size_t r = 0; r < nrules; ++r) {
            if (!is_state[r]) {
                if (const int32_t mk = marker(ast.rules[r].expr, marker); mk >= 0) return misplaced(mk);
                continue;
            }
            std::vector<int32_t> alts, todo{ast.rules[r].expr};
            while (!todo.empty()) {   // the alternatives, nested ones flattened
                const int32_t x = todo.back();
                todo.pop_back();
                const Expr& e = ast.exprs[static_cast<size_t>(x)];
                if (e.kind == Expr::kAlt) todo.insert(todo.end(), e.kids.rbegin(), e.kids.rend());
                else alts.push_back(x);
            }
            for (const int32_t a : alts) {
                const Expr& e = ast.exprs[static_cast<size_t>(a)];
                if (e.kind == Expr::kSeq && ast.exprs[static_cast<size_t>(e.kids.back())].kind == Expr::kNext) {
                    Round rd{std::vector<int32_t>(e.kids.begin(), e.kids.end() - 1), ast.exprs[static_cast<size_t>(e.kids.back())].a};
                    for (const int32_t k : rd.parts)
                        if (const int32_t mk = marker(k, marker); mk >= 0) return misplaced(mk);
                    srules[r].rounds.push_back(std::move(rd));
                } else if (e.kind == Expr::kNext) {
                    err = where(text, e.pos) + ": state rule '" + ast.rules[r].name + "': a round reads nothing";
                    return false;
                } else {
                    if (const int32_t mk = marker(a, marker); mk >= 0) return misplaced(mk);
                    srules[r].exits.push_back(a);
                }
            }
        }
        for (const Expr& e : ast.exprs) {
            if (e.kind != Expr::kStateLoop || !reached[static_cast<size_t>(e.c)].empty()) continue;
            std::vector<int32_t>& grp = reached[static_cast<size_t>(e.c)];
            std::vector<uint8_t> seen(nrules, 0);
            grp.push_back(e.c);
            seen[static_cast<size_t>(e.c)] = 1;
            for (size_t i = 0; i < grp.size(); ++i)
                for (const Round& rd : srules[static_cast<size_t>(grp[i])].rounds)
                    if (!seen[static_cast<size_t>(rd.to)]) seen[static_cast<size_t>(rd.to)] = 1, grp.push_back(rd.to);
        }
    }

    // 1. Every rule alone, references as calls: the facts the checks and the inlining need (state rules: their loops'
    //    rules hold them).
    std::vector<int32_t> s0(nrules), f0(nrules);
    {
        Builder b{ast, nfa};
        b.loop_from = opt.loop_from;
        b.cap = true;
        b.states = &srules;
        b.reached = &reached;
        for (size_t r = 0; r < nrules; ++r) {
            s0[r] = nfa.make();
            const bool state = !srules[r].rounds.empty() || !srules[r].exits.empty();
            f0[r] = state ? s0[r] : b.build(ast.rules[r].expr, s0[r]);
        }
    }
    if (nfa.overflow) return too_large();
    std::vector<int32_t> size0(nrules);
    {
        // states per rule: each rule's states were made in one stretch
        for (size_t r = 0; r < nrules; ++r) {
            const size_t end = r + 1 < nrules ? static_cast<size_t>(s0[r + 1]) : nfa.st.size();
            size0[r] = static_cast<int32_t>(end - static_cast<size_t>(s0[r]));
        }
    }
    std::vector<uint32_t> stamp(nfa.st.size() + 1, 0);
    uint32_t gen = 0;

    std::vector<uint8_t> nullable(nrules, 0), productive(nrules, 0);
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t r = 0; r < nrules; ++r) {
            if (nullable[r]) continue;
            auto pass = [&](const NEdge& e) { return e.kind == kERef && nullable[static_cast<size_t>(e.arg)]; };
            if (reach(nfa, s0[r], f0[r], pass, nullptr, stamp, gen, visits)) nullable[r] = 1, changed = true;
            if (spent()) return too_costly();
        }
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t r = 0; r < nrules; ++r) {
            if (productive[r]) continue;
            auto pass = [&](const NEdge& e) { return e.kind != kERef || productive[static_cast<size_t>(e.arg)]; };
            if (reach(nfa, s0[r], f0[r], pass, nullptr, stamp, gen, visits)) productive[r] = 1, changed = true;
            if (spent()) return too_costly();
        }
    }

    // Every state of a state loop goes on and ends: a round that reads something, a way out; so no count within the
    // loop's bounds strands a text (gbnf_fsm.h Loop).
    {
        Builder b{ast, nfa};
        b.nullable_rule = &nullable;
        b.productive_rule = &productive;
        b.states = &srules;
        for (size_t c = 0; c < nrules; ++c)
            for (const int32_t r : reached[c]) {
                const StateRule& sr = srules[static_cast<size_t>(r)];
                const std::string& name = ast.rules[static_cast<size_t>(r)].name;
                const std::string at = where(text, ast.rules[static_cast<size_t>(r)].pos);
                bool round = false, out = false;
                for (const Round& rd : sr.rounds) {
                    if (b.parts_empty(rd.parts)) {
                        err = at + ": state rule '" + name + "': a round may read nothing";
                        return false;
                    }
                    round = round || b.parts_live(rd.parts);
                }
                for (const int32_t x : sr.exits) out = out || b.live(x);
                if (!round || !out) {
                    err = at + ": state rule '" + name + "' has " + (round ? "no way out (an alternative without '@')" : "no round");
                    return false;
                }
            }
    }

    // 2. Left recursion: the rules a rule may call before it has read anything.
    std::vector<std::vector<int32_t>> left(nrules), calls(nrules);
    for (size_t r = 0; r < nrules; ++r) {
        auto pass = [&](const NEdge& e) { return e.kind == kERef && nullable[static_cast<size_t>(e.arg)]; };
        reach(nfa, s0[r], f0[r], pass, &left[r], stamp, gen, visits);
        auto all = [](const NEdge&) { return true; };
        reach(nfa, s0[r], f0[r], all, &calls[r], stamp, gen, visits);
        if (spent()) return too_costly();
        for (auto* v : {&left[r], &calls[r]}) {
            std::sort(v->begin(), v->end());
            v->erase(std::unique(v->begin(), v->end()), v->end());
        }
    }
    {
        std::vector<uint8_t> color(nrules, 0);   // 0 new, 1 on the path, 2 done
        std::vector<int32_t> path;
        std::vector<std::pair<int32_t, size_t>> st;
        for (size_t r0 = 0; r0 < nrules; ++r0) {
            if (color[r0]) continue;
            st.emplace_back(static_cast<int32_t>(r0), 0);
            color[r0] = 1;
            path.push_back(static_cast<int32_t>(r0));
            while (!st.empty()) {
                auto& [r, i] = st.back();
                const auto& kids = left[static_cast<size_t>(r)];
                if (i < kids.size()) {
                    const int32_t c = kids[i++];
                    if (color[static_cast<size_t>(c)] == 1) {
                        std::string cycle;
                        const auto at = std::find(path.begin(), path.end(), c);
                        for (auto it = at; it != path.end(); ++it) cycle += ast.rules[static_cast<size_t>(*it)].name + " -> ";
                        cycle += ast.rules[static_cast<size_t>(c)].name;
                        err = where(text, ast.rules[static_cast<size_t>(c)].pos) + ": rule '" + ast.rules[static_cast<size_t>(c)].name +
                              "' recurses on the left (" + cycle + ")";
                        return false;
                    }
                    if (color[static_cast<size_t>(c)] == 0) {
                        color[static_cast<size_t>(c)] = 1;
                        path.push_back(c);
                        st.emplace_back(c, 0);
                    }
                } else {
                    color[static_cast<size_t>(r)] = 2;
                    path.pop_back();
                    st.pop_back();
                }
            }
        }
    }
    // Tail calls: a rule calling itself where afterwards it can only end (ws ::= ( " " ws )?, a list's rest) is a loop.
    // Such calls neither make a rule recursive nor stop it from being inlined.
    // tpos: every occurrence of a reference (of any rule) is followed by nothing but its rule's end. A rule called
    // there (and at the machine rule's end, step 3) and from elsewhere is not copied in (the call becomes a jump,
    // kTailCall), which keeps chains of rules that call the next at their ends (a counted lattice) one copy each.
    std::vector<uint8_t> tail(ast.exprs.size(), 0), tpos(ast.exprs.size(), 0);
    {
        std::vector<int32_t> occ(ast.exprs.size(), 0), tocc(ast.exprs.size(), 0), tany(ast.exprs.size(), 0);
        auto only_ends = [&](int32_t b, int32_t fin) {
            ++gen;
            std::vector<int32_t> todo{b};
            stamp[static_cast<size_t>(b)] = gen;
            bool found = false;
            while (!todo.empty()) {
                const int32_t q = todo.back();
                todo.pop_back();
                ++visits;
                if (!nfa.st[static_cast<size_t>(q)].out.empty()) return false;
                if (q == fin) found = true;
                for (const int32_t t : nfa.st[static_cast<size_t>(q)].eps)
                    if (stamp[static_cast<size_t>(t)] != gen) stamp[static_cast<size_t>(t)] = gen, todo.push_back(t);
            }
            return found;
        };
        for (size_t r = 0; r < nrules; ++r) {
            const size_t end = r + 1 < nrules ? static_cast<size_t>(s0[r + 1]) : nfa.st.size();
            for (size_t q = static_cast<size_t>(s0[r]); q < end; ++q)
                for (const NEdge& e : nfa.st[q].out) {
                    if (e.kind != kERef) continue;
                    ++occ[static_cast<size_t>(e.src)];
                    if (!only_ends(e.to, f0[r])) continue;
                    ++tany[static_cast<size_t>(e.src)];
                    if (static_cast<size_t>(e.arg) == r) ++tocc[static_cast<size_t>(e.src)];
                }
        }
        for (size_t x = 0; x < tail.size(); ++x) {
            tail[x] = occ[x] > 0 && occ[x] == tocc[x];
            tpos[x] = occ[x] > 0 && occ[x] == tany[x];
        }
        // the calls without them
        for (size_t r = 0; r < nrules; ++r) {
            calls[r].clear();
            ++gen;
            std::vector<int32_t> todo{s0[r]};
            stamp[static_cast<size_t>(s0[r])] = gen;
            while (!todo.empty()) {
                const int32_t q = todo.back();
                todo.pop_back();
                ++visits;
                auto visit = [&](int32_t t) {
                    if (stamp[static_cast<size_t>(t)] != gen) stamp[static_cast<size_t>(t)] = gen, todo.push_back(t);
                };
                for (const int32_t t : nfa.st[static_cast<size_t>(q)].eps) visit(t);
                for (const NEdge& e : nfa.st[static_cast<size_t>(q)].out) {
                    if (e.kind == kERef && !tail[static_cast<size_t>(e.src)]) calls[r].push_back(e.arg);
                    visit(e.to);
                }
            }
            std::sort(calls[r].begin(), calls[r].end());
            calls[r].erase(std::unique(calls[r].begin(), calls[r].end()), calls[r].end());
            if (spent()) return too_costly();
        }
    }
    const size_t root = static_cast<size_t>(ast.root);
    if (!productive[root]) {
        err = where(text, ast.rules[root].pos) + ": rule 'root' matches no text (every way through it recurses forever)";
        return false;
    }

    // 3. Which rules to inline: not recursive, and used once or small. Post-order over the calls from the root, so a
    //    callee's size with its own inlining is known before its callers.
    std::vector<uint8_t> dead(nrules, 0), reach_root(nrules, 0), recursive(nrules, 0), inl(nrules, 0);
    std::vector<uint8_t> inl_x(ast.exprs.size(), 0);   // per reference expression: the callee is copied in there
    for (size_t r = 0; r < nrules; ++r) dead[r] = !productive[r];
    {
        // Tarjan's strongly connected components over the calls
        std::vector<int32_t> index(nrules, -1), low(nrules, 0), stk;
        std::vector<uint8_t> on(nrules, 0);
        int32_t counter = 0;
        std::vector<std::pair<int32_t, size_t>> cs;
        for (size_t r0 = 0; r0 < nrules; ++r0) {
            if (index[r0] >= 0) continue;
            cs.emplace_back(static_cast<int32_t>(r0), 0);
            while (!cs.empty()) {
                auto [r, i] = cs.back();
                const size_t ur = static_cast<size_t>(r);
                if (i == 0 && index[ur] < 0) {
                    index[ur] = low[ur] = counter++;
                    stk.push_back(r);
                    on[ur] = 1;
                }
                if (i < calls[ur].size()) {
                    cs.back().second = i + 1;
                    const int32_t c = calls[ur][i];
                    const size_t uc = static_cast<size_t>(c);
                    if (c == r) recursive[ur] = 1;
                    if (index[uc] < 0) cs.emplace_back(c, 0);
                    else if (on[uc]) low[ur] = std::min(low[ur], index[uc]);
                    continue;
                }
                if (low[ur] == index[ur]) {
                    size_t count = 0;
                    std::vector<int32_t> comp;
                    for (;;) {
                        const int32_t w = stk.back();
                        stk.pop_back();
                        on[static_cast<size_t>(w)] = 0;
                        comp.push_back(w);
                        ++count;
                        if (w == r) break;
                    }
                    if (count > 1)
                        for (const int32_t w : comp) recursive[static_cast<size_t>(w)] = 1;
                }
                cs.pop_back();
                if (!cs.empty()) {
                    const size_t up = static_cast<size_t>(cs.back().first);
                    low[up] = std::min(low[up], low[ur]);
                }
            }
        }
    }
    std::vector<int32_t> uses(nrules, 0), order;
    {
        std::vector<std::pair<int32_t, size_t>> st{{ast.root, 0}};
        reach_root[root] = 1;
        while (!st.empty()) {
            auto& [r, i] = st.back();
            const auto& kids = calls[static_cast<size_t>(r)];
            if (i < kids.size()) {
                const int32_t c = kids[i++];
                if (!reach_root[static_cast<size_t>(c)]) reach_root[static_cast<size_t>(c)] = 1, st.emplace_back(c, 0);
            } else {
                order.push_back(r);
                st.pop_back();
            }
        }
        // uses: references met in the reachable rules' own NFAs
        for (size_t r = 0; r < nrules; ++r) {
            if (!reach_root[r]) continue;
            const size_t end = r + 1 < nrules ? static_cast<size_t>(s0[r + 1]) : nfa.st.size();
            for (size_t s = static_cast<size_t>(s0[r]); s < end; ++s)
                for (const NEdge& e : nfa.st[s].out)
                    if (e.kind == kERef && !tail[static_cast<size_t>(e.src)]) ++uses[static_cast<size_t>(e.arg)];
        }
    }
    {
        // A broad rule loops over a large class (a JSON string's characters): every copy costs a walk over most of the
        // vocabulary at compile time, while as a call it only leaves the few tokens that run past its end to be checked
        // at fill time. So a broad rule is inlined only where it is used once.
        std::vector<int64_t> isize(nrules, 0);
        std::vector<uint8_t> big(nrules, 0), broad(nrules, 0);
        std::vector<std::vector<int32_t>> refs_to(nrules);   // the reference expressions of each rule
        for (size_t x = 0; x < ast.exprs.size(); ++x)
            if (ast.exprs[x].kind == Expr::kRef) refs_to[static_cast<size_t>(ast.exprs[x].a)].push_back(static_cast<int32_t>(x));
        for (const int32_t r : order) {   // callees first
            const size_t ur = static_cast<size_t>(r);
            int64_t sz = size0[ur];
            const size_t end = ur + 1 < nrules ? static_cast<size_t>(s0[ur + 1]) : nfa.st.size();
            for (size_t s = static_cast<size_t>(s0[ur]); s < end; ++s)
                for (const NEdge& e : nfa.st[s].out)
                    if (e.kind == kERef && inl_x[static_cast<size_t>(e.src)]) sz += isize[static_cast<size_t>(e.arg)];
            isize[ur] = std::min<int64_t>(sz, int64_t{1} << 40);
            breadth(ast, ast.rules[ur].expr, false, inl_x, big, broad, big[ur], broad[ur]);
            if (r != ast.root && !recursive[ur] && !dead[ur] && (uses[ur] <= 1 || (!broad[ur] && sz <= opt.inline_states)))
                inl[ur] = 1;
            for (const int32_t x : refs_to[ur]) inl_x[static_cast<size_t>(x)] = inl[ur];
        }
        // A reference at its rule's end is at the end of the machine rule only where every copy of that rule sits at
        // an end too (json-keychar's escape is not, once json-keychar is copied into a loop: as a call there, every
        // token that goes on with the key would pop into its caller). A rule that itself calls on at its end (a link
        // of a chain: a counted lattice) is not copied at any reference at its rule's end, or the chain is copied out
        // link by link. Callers first.
        std::vector<std::vector<int32_t>> refs_in(nrules);   // the reference expressions inside each reachable rule
        std::vector<uint8_t> etail(ast.exprs.size(), 0), xreach(ast.exprs.size(), 0), chain(nrules, 0);
        for (const int32_t r : order) {
            const size_t ur = static_cast<size_t>(r);
            const size_t end = ur + 1 < nrules ? static_cast<size_t>(s0[ur + 1]) : nfa.st.size();
            for (size_t s = static_cast<size_t>(s0[ur]); s < end; ++s)
                for (const NEdge& e : nfa.st[s].out) {
                    if (e.kind != kERef) continue;
                    if (tpos[static_cast<size_t>(e.src)]) chain[ur] = 1;
                    if (!xreach[static_cast<size_t>(e.src)]) xreach[static_cast<size_t>(e.src)] = 1, refs_in[ur].push_back(e.src);
                }
        }
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            const size_t ur = static_cast<size_t>(*it);
            bool at_end = true;   // every copy of this rule's body ends where its caller's machine rule ends
            for (const int32_t y : refs_to[ur])
                if (xreach[static_cast<size_t>(y)] && inl_x[static_cast<size_t>(y)] && !etail[static_cast<size_t>(y)]) at_end = false;
            for (const int32_t x : refs_in[ur]) {
                const size_t ux = static_cast<size_t>(x), uc = static_cast<size_t>(ast.exprs[ux].a);
                etail[ux] = at_end && tpos[ux];
                if (uses[uc] > 1 && (etail[ux] || (tpos[ux] && chain[uc]))) inl_x[ux] = 0;
            }
        }
    }

    // 4. The rules that remain calls, each one NFA with its inlined callees, and the bodies of the counted loops (built
    //    inside their rule's, a machine rule each: mrules -1).
    std::vector<int32_t> mrule(nrules, -1), mrules;
    std::vector<int32_t> ms, mf, mloop;   // per machine rule: NFA start and end, the round (NLoops::bodies) it is
    std::vector<std::string> mname;
    NLoops nl;
    std::vector<int32_t> loop_rule;       // per round body: its machine rule
    {
        Builder b{ast, nfa, &inl_x, &dead, &tail};
        b.loop_from = opt.loop_from;
        b.loops = &nl;
        b.nullable_rule = &nullable;
        b.productive_rule = &productive;
        b.states = &srules;
        b.reached = &reached;
        mrule[root] = 0;
        mrules.push_back(ast.root);
        mloop.push_back(-1);
        mname.push_back(ast.rules[root].name);
        for (size_t k = 0; k < mrules.size(); ++k) {
            if (mrules[k] < 0) {   // a round's body, built with its rule
                const NBody& l = nl.bodies[static_cast<size_t>(mloop[k])];
                ms.push_back(l.start), mf.push_back(l.fin);
                continue;
            }
            const size_t r = static_cast<size_t>(mrules[k]);
            const int32_t first = static_cast<int32_t>(nfa.st.size());
            const size_t loops_before = nl.bodies.size();
            const int32_t s = nfa.make();
            b.active.assign(1, {static_cast<int32_t>(r), s});
            const int32_t f = b.build(ast.rules[r].expr, s);
            if (nfa.overflow) return too_large();
            ms.push_back(s), mf.push_back(f);
            for (size_t q = static_cast<size_t>(first); q < nfa.st.size(); ++q)
                for (const NEdge& e : nfa.st[q].out)
                    if (e.kind == kERef && mrule[static_cast<size_t>(e.arg)] < 0) {
                        mrule[static_cast<size_t>(e.arg)] = static_cast<int32_t>(mrules.size());
                        mrules.push_back(e.arg);
                        mloop.push_back(-1);
                        mname.push_back(ast.rules[static_cast<size_t>(e.arg)].name);
                    }
            for (size_t j = loops_before; j < nl.bodies.size(); ++j) {
                loop_rule.push_back(static_cast<int32_t>(mrules.size()));
                mrules.push_back(-1);
                mloop.push_back(static_cast<int32_t>(j));
                mname.push_back(ast.rules[r].name + "-loop");
            }
        }
    }
    // loop frames number (slot, count) pairs below kTailCall
    {
        int64_t most = 0;
        for (const NGroup& g : nl.groups) most = std::max<int64_t>(most, g.max >= 0 ? g.max : g.min);
        if (!nl.slot_group.empty() && (most + 1) * static_cast<int64_t>(nl.slot_group.size()) > (int64_t{1} << 30))
            return too_large();
    }
    stamp.assign(nfa.st.size() + 1, 0);

    // 5. Byte classes: bytes no edge tells apart share a class.
    {
        bool boundary[257] = {};
        // the machine rules' states are everything from ms[0] on
        for (size_t q = static_cast<size_t>(ms[0]); q < nfa.st.size(); ++q)
            for (const NEdge& e : nfa.st[q].out)
                if (e.kind == kEByte) boundary[e.lo] = true, boundary[static_cast<size_t>(e.hi) + 1] = true;
        int c = 0;
        for (int b = 0; b < 256; ++b) {
            if (b > 0 && boundary[b]) ++c;
            m.cls[b] = static_cast<uint8_t>(c);
        }
        m.ncls = c + 1;
    }

    // 6. Subset construction per rule.
    std::vector<DNode> dn;
    std::vector<int32_t> dstart(mrules.size()), drule;
    size_t total = 0;
    for (size_t k = 0; k < mrules.size(); ++k) {
        std::unordered_map<std::vector<int32_t>, int32_t, VecHash> ids;
        std::vector<std::vector<int32_t>> sets;
        const int32_t base = static_cast<int32_t>(dn.size());
        std::vector<int32_t> todo;
        auto closure = [&](std::vector<int32_t>& v) {
            ++gen;
            todo.assign(v.begin(), v.end());
            v.clear();
            for (const int32_t s : todo) stamp[static_cast<size_t>(s)] = gen;
            while (!todo.empty()) {
                const int32_t s = todo.back();
                todo.pop_back();
                ++visits;
                v.push_back(s);
                for (const int32_t t : nfa.st[static_cast<size_t>(s)].eps)
                    if (stamp[static_cast<size_t>(t)] != gen) stamp[static_cast<size_t>(t)] = gen, todo.push_back(t);
            }
            // Only states with edges (and the final one) decide the future: sets that differ in states that merely pass
            // on by eps are one node (else every string copy had a content node per way into its loop).
            std::erase_if(v, [&](int32_t s) { return nfa.st[static_cast<size_t>(s)].out.empty() && s != mf[k]; });
            std::sort(v.begin(), v.end());
        };
        auto intern = [&](std::vector<int32_t>& v) {
            closure(v);
            const auto it = ids.find(v);
            if (it != ids.end()) return it->second;
            const int32_t id = base + static_cast<int32_t>(sets.size());
            ids.emplace(v, id);
            sets.push_back(v);
            dn.emplace_back();
            drule.push_back(static_cast<int32_t>(k));
            return id;
        };
        std::vector<int32_t> seed{ms[k]};
        dstart[k] = intern(seed);
        std::vector<std::pair<int32_t, int32_t>> bp, rp, sp, lp;
        std::vector<int32_t> group;
        for (size_t i = 0; i < sets.size(); ++i) {
            if (++total > opt.max_dfa_nodes) {
                err = "grammar too large: over " + std::to_string(opt.max_dfa_nodes) + " automaton nodes";
                return false;
            }
            if (spent()) return too_costly();
            bp.clear(), rp.clear(), sp.clear(), lp.clear();
            bool fin = false;
            for (const int32_t s : sets[i]) {
                if (s == mf[k]) fin = true;
                for (const NEdge& e : nfa.st[static_cast<size_t>(s)].out) {
                    if (e.kind == kEByte) {
                        for (int c = m.cls[e.lo]; c <= m.cls[e.hi]; ++c) bp.emplace_back(c, e.to);
                    } else if (e.kind == kERef) {
                        rp.emplace_back(mrule[static_cast<size_t>(e.arg)], e.to);
                    } else if (e.kind == kELoop) {
                        lp.emplace_back(e.arg, e.to);
                    } else {
                        sp.emplace_back(e.arg, e.to);
                    }
                }
            }
            const size_t me = static_cast<size_t>(base) + i;
            dn[me].fin = fin;
            auto groups = [&](std::vector<std::pair<int32_t, int32_t>>& pairs, int which) {
                std::sort(pairs.begin(), pairs.end());
                for (size_t a = 0; a < pairs.size();) {
                    size_t z = a;
                    group.clear();
                    while (z < pairs.size() && pairs[z].first == pairs[a].first) group.push_back(pairs[z++].second);
                    const int32_t t = intern(group);
                    auto& out = which == 0 ? dn[me].bytes : which == 1 ? dn[me].refs : which == 2 ? dn[me].specs : dn[me].loops;
                    out.emplace_back(pairs[a].first, t);
                    a = z;
                }
            };
            groups(bp, 0);
            groups(rp, 1);
            groups(sp, 2);
            groups(lp, 3);
            visits += bp.size() + rp.size() + sp.size() + lp.size();
        }
    }

    // 7. Trim: keep the nodes from which their rule can still end (a call counts when the callee can end), then the
    //    nodes the root reaches through those.
    const size_t nd = dn.size();
    std::vector<uint8_t> alive(nd, 0);
    {
        struct Rev {
            int32_t from, rule;   // rule < 0: a byte or special edge
        };
        std::vector<std::vector<Rev>> rev(nd);
        std::vector<std::vector<std::pair<int32_t, int32_t>>> callers(mrules.size());   // (from, to) per callee
        for (size_t n = 0; n < nd; ++n) {
            for (const auto& [c, t] : dn[n].bytes) rev[static_cast<size_t>(t)].push_back({static_cast<int32_t>(n), -1});
            for (const auto& [c, t] : dn[n].specs) rev[static_cast<size_t>(t)].push_back({static_cast<int32_t>(n), -1});
            for (const auto& [r, t] : dn[n].refs) {
                rev[static_cast<size_t>(t)].push_back({static_cast<int32_t>(n), r});
                callers[static_cast<size_t>(r)].emplace_back(static_cast<int32_t>(n), t);
            }
            for (const auto& [j, t] : dn[n].loops) {   // a loop ends like a call of a round (taken at least once)
                const int32_t r = loop_rule[static_cast<size_t>(nl.slot_moves[static_cast<size_t>(j)][0].body)];
                rev[static_cast<size_t>(t)].push_back({static_cast<int32_t>(n), r});
                callers[static_cast<size_t>(r)].emplace_back(static_cast<int32_t>(n), t);
            }
        }
        std::vector<int32_t> work;
        auto mark = [&](int32_t n) {
            if (!alive[static_cast<size_t>(n)]) alive[static_cast<size_t>(n)] = 1, work.push_back(n);
        };
        for (size_t n = 0; n < nd; ++n)
            if (dn[n].fin) mark(static_cast<int32_t>(n));
        std::vector<int32_t> start_of(nd, -1);
        for (size_t k = 0; k < mrules.size(); ++k) start_of[static_cast<size_t>(dstart[k])] = static_cast<int32_t>(k);
        while (!work.empty()) {
            const int32_t t = work.back();
            work.pop_back();
            for (const Rev& r : rev[static_cast<size_t>(t)])
                if (r.rule < 0 || alive[static_cast<size_t>(dstart[static_cast<size_t>(r.rule)])]) mark(r.from);
            const int32_t k = start_of[static_cast<size_t>(t)];
            if (k >= 0)
                for (const auto& [from, to] : callers[static_cast<size_t>(k)])
                    if (alive[static_cast<size_t>(to)]) mark(from);
        }
    }
    if (!alive[static_cast<size_t>(dstart[0])]) {
        err = where(text, ast.rules[root].pos) + ": rule 'root' matches no text";
        return false;
    }
    auto edge_ok = [&](int32_t t) { return alive[static_cast<size_t>(t)] != 0; };
    // A loop is kept when every slot can end and has a round left; a state loop with some slots that cannot is an
    // error (the checks of step 0 rule it out for what can be seen in the text).
    std::vector<int8_t> loop_ok(nl.groups.size(), -1);
    for (size_t n = 0; n < nd; ++n) {
        if (!alive[n]) continue;
        for (const auto& [j0, t0] : dn[n].loops) {
            const auto g = static_cast<size_t>(nl.slot_group[static_cast<size_t>(j0)]);
            if (loop_ok[g] >= 0) continue;
            int32_t good = 0, bad_slot = -1;
            for (const auto& [j, t] : dn[n].loops) {
                if (static_cast<size_t>(nl.slot_group[static_cast<size_t>(j)]) != g) continue;
                bool round = false;
                for (const NMove& mv : nl.slot_moves[static_cast<size_t>(j)])
                    round = round || edge_ok(dstart[static_cast<size_t>(loop_rule[static_cast<size_t>(mv.body)])]);
                if (round && edge_ok(t)) ++good;
                else bad_slot = j;
            }
            if (good > 0 && bad_slot >= 0) {
                const int32_t sr = nl.slot_rule[static_cast<size_t>(bad_slot)];
                err = where(text, ast.rules[static_cast<size_t>(sr)].pos) + ": state rule '" +
                      ast.rules[static_cast<size_t>(sr)].name + "' cannot go on and end in its loop";
                return false;
            }
            loop_ok[g] = good > 0 ? 1 : 0;
        }
    }
    std::vector<int32_t> newid(nd, -1), keep;
    std::vector<int32_t> rnew(mrules.size(), -1), rkeep;
    {
        std::vector<int32_t> work{dstart[0]};
        newid[static_cast<size_t>(dstart[0])] = 0;
        keep.push_back(dstart[0]);
        rnew[0] = 0;
        rkeep.push_back(0);
        auto visit = [&](int32_t t) {
            if (newid[static_cast<size_t>(t)] < 0) {
                newid[static_cast<size_t>(t)] = static_cast<int32_t>(keep.size());
                keep.push_back(t);
                work.push_back(t);
            }
        };
        while (!work.empty()) {
            const int32_t n = work.back();
            work.pop_back();
            for (const auto& [c, t] : dn[static_cast<size_t>(n)].bytes)
                if (edge_ok(t)) visit(t);
            for (const auto& [c, t] : dn[static_cast<size_t>(n)].specs)
                if (edge_ok(t)) visit(t);
            auto call = [&](int32_t r, int32_t t) {
                if (!edge_ok(t) || !edge_ok(dstart[static_cast<size_t>(r)])) return;
                visit(t);
                if (rnew[static_cast<size_t>(r)] < 0) {
                    rnew[static_cast<size_t>(r)] = static_cast<int32_t>(rkeep.size());
                    rkeep.push_back(r);
                }
                visit(dstart[static_cast<size_t>(r)]);
            };
            for (const auto& [r, t] : dn[static_cast<size_t>(n)].refs) call(r, t);
            for (const auto& [j, t] : dn[static_cast<size_t>(n)].loops) {
                if (loop_ok[static_cast<size_t>(nl.slot_group[static_cast<size_t>(j)])] != 1) continue;
                visit(t);
                for (const NMove& mv : nl.slot_moves[static_cast<size_t>(j)]) {
                    const int32_t r = loop_rule[static_cast<size_t>(mv.body)];
                    if (!edge_ok(dstart[static_cast<size_t>(r)])) continue;
                    if (rnew[static_cast<size_t>(r)] < 0) {
                        rnew[static_cast<size_t>(r)] = static_cast<int32_t>(rkeep.size());
                        rkeep.push_back(r);
                    }
                    visit(dstart[static_cast<size_t>(r)]);
                }
            }
        }
    }

    // 8. The Machine, numbered afresh.
    m.nodes = static_cast<int32_t>(keep.size());
    m.rules = static_cast<int32_t>(rkeep.size());
    m.root = 0;
    if (m.nodes >= 0xFFFF) {   // only with a larger max_dfa_nodes: past what the 16-bit next table can number
        err = "grammar too large: over 65534 automaton nodes";
        return false;
    }
    m.next.assign(static_cast<size_t>(m.nodes) * static_cast<size_t>(m.ncls), 0);
    m.flags.assign(static_cast<size_t>(m.nodes), 0);
    m.rule_of.assign(static_cast<size_t>(m.nodes), 0);
    m.ref_at.assign(static_cast<size_t>(m.nodes) + 1, 0);
    m.spec_at.assign(static_cast<size_t>(m.nodes) + 1, 0);
    m.refs.clear(), m.specs.clear();
    std::vector<std::vector<int32_t>> rets(static_cast<size_t>(m.rules));
    // a node that can only end its rule: a call returning there is a tail call
    auto only_final = [&](int32_t t) {
        const DNode& d = dn[static_cast<size_t>(t)];
        if (!d.fin) return false;
        for (const auto& [c, u] : d.bytes)
            if (edge_ok(u)) return false;
        for (const auto& [r, u] : d.refs)
            if (edge_ok(u) && edge_ok(dstart[static_cast<size_t>(r)])) return false;
        for (const auto& [id, u] : d.specs)
            if (edge_ok(u)) return false;
        for (const auto& [j, u] : d.loops)
            if (loop_ok[static_cast<size_t>(nl.slot_group[static_cast<size_t>(j)])] == 1) return false;
        return true;
    };
    m.loops.assign(nl.slot_group.size(), Loop{});
    std::vector<std::pair<int32_t, int32_t>> tails;   // (caller, callee) of the tail calls, machine rules
    for (size_t i = 0; i < keep.size(); ++i) {
        const DNode& d = dn[static_cast<size_t>(keep[i])];
        uint8_t f = d.fin ? kNodeFinal : 0;
        for (const auto& [c, t] : d.bytes) {
            if (!edge_ok(t)) continue;
            m.next[i * static_cast<size_t>(m.ncls) + static_cast<size_t>(c)] =
                static_cast<uint16_t>(newid[static_cast<size_t>(t)] + 1);
            f |= kNodeBytes;
        }
        for (const auto& [r, t] : d.refs) {
            if (!edge_ok(t) || !edge_ok(dstart[static_cast<size_t>(r)])) continue;
            const int32_t nr = rnew[static_cast<size_t>(r)];
            if (only_final(t)) {
                m.refs.push_back(Edge{nr, kTailCall});
                tails.emplace_back(rnew[static_cast<size_t>(drule[static_cast<size_t>(keep[i])])], nr);
            } else {
                m.refs.push_back(Edge{nr, newid[static_cast<size_t>(t)]});
                rets[static_cast<size_t>(nr)].push_back(newid[static_cast<size_t>(t)]);
            }
            f |= kNodeRefs;
        }
        for (const auto& [j, t] : d.loops) {
            const int32_t g = nl.slot_group[static_cast<size_t>(j)];
            if (loop_ok[static_cast<size_t>(g)] != 1) continue;
            m.loops[static_cast<size_t>(j)].exit = newid[static_cast<size_t>(t)];
            if (j != nl.groups[static_cast<size_t>(g)].first) continue;   // the first slot's rounds enter the loop
            for (const NMove& mv : nl.slot_moves[static_cast<size_t>(j)]) {
                const int32_t r = loop_rule[static_cast<size_t>(mv.body)];
                if (!edge_ok(dstart[static_cast<size_t>(r)])) continue;
                m.refs.push_back(Edge{rnew[static_cast<size_t>(r)], kLoopEdge - mv.to});
                f |= kNodeRefs;
            }
        }
        for (const auto& [id, t] : d.specs) {
            if (!edge_ok(t)) continue;
            m.specs.push_back(Edge{id, newid[static_cast<size_t>(t)]});
            f |= kNodeSpecials;
        }
        m.flags[i] = f;
        m.rule_of[i] = rnew[static_cast<size_t>(drule[static_cast<size_t>(keep[i])])];
        m.ref_at[i + 1] = static_cast<uint32_t>(m.refs.size());
        m.spec_at[i + 1] = static_cast<uint32_t>(m.specs.size());
    }
    // the slots: bounds, the rounds that may follow; for context-free masks a round's end returns to the rounds and the
    // way out of the slot it leads to
    m.moves.clear();
    for (size_t j = 0; j < m.loops.size(); ++j) {
        const auto g = static_cast<size_t>(nl.slot_group[j]);
        Loop& l = m.loops[j];
        l.min = nl.groups[g].min, l.max = nl.groups[g].max, l.first = nl.groups[g].first, l.size = nl.groups[g].count;
        l.move_at = static_cast<uint32_t>(m.moves.size());
        if (loop_ok[g] == 1)
            for (const NMove& mv : nl.slot_moves[j]) {
                const int32_t r = loop_rule[static_cast<size_t>(mv.body)];
                if (edge_ok(dstart[static_cast<size_t>(r)])) m.moves.push_back(Move{rnew[static_cast<size_t>(r)], mv.to});
            }
        l.move_end = static_cast<uint32_t>(m.moves.size());
    }
    for (const Loop& l : m.loops)
        for (uint32_t k = l.move_at; k < l.move_end; ++k) {
            const Move& mv = m.moves[k];
            const Loop& to = m.loops[static_cast<size_t>(mv.to)];
            std::vector<int32_t>& rt = rets[static_cast<size_t>(mv.body)];
            if (to.exit >= 0) rt.push_back(to.exit);
            for (uint32_t q = to.move_at; q < to.move_end; ++q)
                rt.push_back(newid[static_cast<size_t>(dstart[static_cast<size_t>(rkeep[static_cast<size_t>(m.moves[q].body)])])]);
        }
    m.rule_start.assign(static_cast<size_t>(m.rules), 0);
    m.rule_name.assign(static_cast<size_t>(m.rules), {});
    m.ends_text.assign(static_cast<size_t>(m.rules), 0);
    m.ends_text[0] = 1;   // the root
    for (auto& v : rets) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    }
    // A tail-called rule ends where its caller would: its caller's returns (and the text's end) are its own too.
    {
        std::sort(tails.begin(), tails.end());
        tails.erase(std::unique(tails.begin(), tails.end()), tails.end());
        std::vector<uint32_t> at(static_cast<size_t>(m.rules) + 1, 0);
        for (const auto& [a, b] : tails) ++at[static_cast<size_t>(a) + 1];
        for (size_t r = 0; r < static_cast<size_t>(m.rules); ++r) at[r + 1] += at[r];
        std::vector<int32_t> work, u;
        std::vector<uint8_t> queued(static_cast<size_t>(m.rules), 0);
        for (const auto& [a, b] : tails)
            if (!queued[static_cast<size_t>(a)]) queued[static_cast<size_t>(a)] = 1, work.push_back(a);
        while (!work.empty()) {
            const auto a = static_cast<size_t>(work.back());
            work.pop_back();
            queued[a] = 0;
            for (uint32_t k = at[a]; k < at[a + 1]; ++k) {
                const auto b = static_cast<size_t>(tails[k].second);
                u.clear();
                std::set_union(rets[b].begin(), rets[b].end(), rets[a].begin(), rets[a].end(), std::back_inserter(u));
                bool changed = u.size() != rets[b].size();
                if (changed) rets[b].swap(u);
                if (m.ends_text[a] && !m.ends_text[b]) m.ends_text[b] = 1, changed = true;
                if (changed && !queued[b]) queued[b] = 1, work.push_back(static_cast<int32_t>(b));
            }
        }
    }
    m.ret_at.assign(static_cast<size_t>(m.rules) + 1, 0);
    m.rets.clear();
    m.loop_of_rule.assign(static_cast<size_t>(m.rules), -1);
    for (size_t r = 0; r < rkeep.size(); ++r) {
        const size_t old = static_cast<size_t>(rkeep[r]);
        m.rule_start[r] = newid[static_cast<size_t>(dstart[old])];
        m.rule_name[r] = mname[old];
        m.loop_of_rule[r] = mloop[old] >= 0 ? nl.bodies[static_cast<size_t>(mloop[old])].to : -1;
        m.rets.insert(m.rets.end(), rets[r].begin(), rets[r].end());
        m.ret_at[r + 1] = static_cast<uint32_t>(m.rets.size());
    }
    return true;
}

}  // namespace fp4::grammar::gbnf
