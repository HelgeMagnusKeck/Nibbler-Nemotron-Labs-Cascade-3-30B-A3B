// schema_guard.cpp - the strings of a pattern with no call tag inside (schema_guard.h): each node of the pattern is
// written once per tag state it can be entered in, with a continuation for what follows it; a counted repetition
// whose body can begin a tag is a state loop (a rule per tag state, the count kept by the matcher), a short one or
// one whose body cannot a rule per copy and state, a loop a rule per state. A part with no '<' entered with no tag
// begun is written as the plain pattern (it cannot begin a tag), so patterns without '<' come out as before.
#include "src/grammar/schema_guard.h"

#include <algorithm>
#include <deque>
#include <map>
#include <optional>
#include <tuple>
#include <unordered_set>

namespace fp4::grammar::guard {

namespace {

using gw::CharSet;
using gw::Ex;
using Mask = uint32_t;   // a set of states (the call tags have 20)
using Cont = std::function<Ex(int)>;

bool holds_lt(const rx::Node& n) {
    if (n.k == rx::Node::set) return n.chars.has('<');
    for (const rx::Node& k : n.kids)
        if (holds_lt(k)) return true;
    return false;
}

bool nullable(const rx::Node& n) {
    switch (n.k) {
        case rx::Node::set: return false;
        case rx::Node::seq:
            for (const rx::Node& k : n.kids)
                if (!nullable(k)) return false;
            return true;
        case rx::Node::alt:
            for (const rx::Node& k : n.kids)
                if (nullable(k)) return true;
            return false;
        case rx::Node::rep: return n.min == 0 || n.max == 0 || nullable(n.kids[0]);
        default: return true;
    }
}

// From this many counted copies on, a repetition whose body can begin a tag is written as a state loop (README.md):
// a rule per tag state the loop can be in, the count kept by the matcher, where the lattice has a rule per copy and
// state. A body that cannot begin one stays a lattice: from state 0 it is the plain repetition, and from a tag begun
// it is back in state 0 after at most a tag's length of copies.
constexpr int64_t kStateLoopFrom = 2;
// The most copies a state loop's ways out may take on before they can end (a tag begun on the last copy that what
// follows would complete); beyond it the lattice.
constexpr int kMaxPeel = 7;

// The product rules of a node per tag state (an upper bound): continuations of a sequence, rules per copy.
double estimate(const rx::Node& n, double mult) {
    if (!holds_lt(n)) return 0;
    double e = 0;
    switch (n.k) {
        case rx::Node::seq:
            for (const rx::Node& k : n.kids) e += estimate(k, mult);
            return e + static_cast<double>(n.kids.size()) * mult;
        case rx::Node::alt:
            for (const rx::Node& k : n.kids) e += estimate(k, mult);
            return e;
        case rx::Node::rep: {
            const int64_t counted = n.max >= 0 ? n.max : n.min;
            if (counted >= kStateLoopFrom && holds_lt(n.kids[0]))   // a state loop: its states, a body per round
                return mult + estimate(n.kids[0], mult * 2);
            const double copies = static_cast<double>(n.max >= 0 ? n.max : n.min + 1) + 1;
            return copies * mult + estimate(n.kids[0], mult * copies);
        }
        default: return 0;
    }
}

Mask bit(int s) { return Mask{1} << s; }

struct Emitter {
    gw::Rules& R;
    const Tags& T;
    const Units& U;
    std::map<const rx::Node*, bool> lt_, null_;
    std::map<std::pair<const rx::Node*, int>, std::vector<std::pair<int, Ex>>> units_;
    std::map<std::tuple<const rx::Node*, int, bool>, Mask> targets_;
    std::map<const rx::Node*, Ex> plain_;
    struct Memo {
        Cont f;
        std::vector<std::optional<Ex>> v;
    };
    std::deque<Memo> memos_;
    std::deque<rx::Node> made_;   // the peeled tails of state loops (the caches above are keyed by address)
    std::unordered_set<const rx::Node*> tails_;   // ... always lattices

    Emitter(gw::Rules& r, const Tags& t, const Units& u) : R(r), T(t), U(u) {}

    int S() const { return T.states(); }

    // The node can move the automaton off state 0 (holds '<' and '<' begins a tag).
    bool lt(const rx::Node& n) {
        auto [it, fresh] = lt_.try_emplace(&n, false);
        if (fresh) it->second = S() > 1 && holds_lt(n);
        return it->second;
    }
    bool null(const rx::Node& n) {
        auto [it, fresh] = null_.try_emplace(&n, false);
        if (fresh) it->second = nullable(n);
        return it->second;
    }
    const std::vector<std::pair<int, Ex>>& units(const rx::Node& n, int s) {
        auto [it, fresh] = units_.try_emplace({&n, s});
        if (fresh) U(s, n.chars, it->second);
        return it->second;
    }
    // A node with no '<' from state 0: every character leads back to state 0.
    Ex plain(const rx::Node& n) {
        if (auto it = plain_.find(&n); it != plain_.end()) return it->second;
        const Ex e = rx::emit(n, [&](const CharSet& c) {
            std::vector<std::pair<int, Ex>> out;
            U(0, c, out);
            std::vector<Ex> alts;
            for (const auto& [t, x] : out)
                if (t == 0) alts.push_back(x);
            return gw::alt(alts);
        });
        plain_.emplace(&n, e);
        return e;
    }

    // ---- the states a node can end in ----

    Mask after(const rx::Node& n, Mask from, bool ne) {
        Mask m = 0;
        for (int t = 0; t < S(); ++t)
            if (from & bit(t)) m |= targets(n, t, ne);
        return m;
    }
    Mask fold(const rx::Node& seq, size_t from, Mask cur) {
        for (size_t i = from; i < seq.kids.size() && cur; ++i) cur = after(seq.kids[i], cur, false);
        return cur;
    }
    // Where the strings of n (non-empty ones with `ne`) entered in state s end.
    Mask targets(const rx::Node& n, int s, bool ne) {
        const auto key = std::make_tuple(&n, s, ne);
        if (auto it = targets_.find(key); it != targets_.end()) return it->second;
        Mask m = 0;
        switch (n.k) {
            case rx::Node::set:
                for (const auto& [t, x] : units(n, s)) m |= bit(t);
                break;
            case rx::Node::seq:
                if (!ne) {
                    m = fold(n, 0, bit(s));
                    break;
                }
                for (size_t i = 0; i < n.kids.size(); ++i) {
                    m |= fold(n, i + 1, targets(n.kids[i], s, true));
                    if (!null(n.kids[i])) break;
                }
                break;
            case rx::Node::alt:
                for (const rx::Node& k : n.kids) m |= targets(k, s, ne);
                break;
            case rx::Node::rep: m = rep_targets(n, s, ne); break;
            default: m = ne ? 0 : bit(s);
        }
        targets_.emplace(key, m);
        return m;
    }
    Mask rep_targets(const rx::Node& n, int s, bool ne) {
        const rx::Node& K = n.kids[0];
        if (n.max == 0) return ne ? 0 : bit(s);
        int64_t lo = null(K) ? 0 : n.min;
        if (ne) lo = std::max<int64_t>(lo, 1);
        Mask cur = bit(s), all = 0;
        std::vector<Mask> seen;   // the state sets met from copy lo on: they repeat from the first one met twice
        for (int64_t j = 0;; ++j) {
            if (j >= lo) {
                if (std::find(seen.begin(), seen.end(), cur) != seen.end()) break;
                seen.push_back(cur);
                all |= cur;
            }
            if (n.max >= 0 && j == n.max) break;
            cur = after(K, cur, true);
            if (!cur) break;
        }
        return all;
    }

    // ---- the text ----

    // A continuation that writes each state's text once (a rule when long).
    Cont memo(Cont f) {
        memos_.push_back({std::move(f), std::vector<std::optional<Ex>>(static_cast<size_t>(S()))});
        Memo* m = &memos_.back();
        return [this, m](int t) {
            std::optional<Ex>& v = m->v[static_cast<size_t>(t)];
            if (!v) v = R.rule("g", m->f(t));
            return *v;
        };
    }

    // The strings of n entered in state s, each followed by k(the state it ends in); non-empty ones with `ne`.
    Ex g(const rx::Node& n, int s, const Cont& k, bool ne) {
        if (s == 0 && !lt(n) && (!ne || !null(n))) return gw::seq({plain(n), k(0)});
        switch (n.k) {
            case rx::Node::set: {
                std::vector<Ex> alts;
                for (const auto& [t, x] : units(n, s)) alts.push_back(gw::seq({x, k(t)}));
                return gw::alt(alts);
            }
            case rx::Node::seq: return seq(n, s, k, ne);
            case rx::Node::alt: {
                std::vector<Ex> alts;
                for (const rx::Node& kid : n.kids) alts.push_back(g(kid, s, k, ne));
                return gw::alt(alts);
            }
            case rx::Node::rep: return rep(n, s, k, ne);
            default: return ne ? gw::never() : k(s);
        }
    }

    Ex seq(const rx::Node& n, int s, const Cont& k, bool ne) {
        const size_t z = n.kids.size();
        if (z == 0) return ne ? gw::never() : k(s);
        std::vector<Cont> c(z + 1);
        c[z] = k;
        for (size_t i = z; i-- > 1;) {
            const rx::Node* kid = &n.kids[i];
            Cont nx = c[i + 1];
            c[i] = memo([this, kid, nx](int t) { return g(*kid, t, nx, false); });
        }
        if (!ne) return g(n.kids[0], s, c[1], false);
        std::vector<Ex> alts;   // the first part that writes something, the parts before it empty
        for (size_t i = 0; i < z; ++i) {
            alts.push_back(g(n.kids[i], s, c[i + 1], true));
            if (!null(n.kids[i])) break;
        }
        return gw::alt(alts);
    }

    // Copies are written non-empty (a copy that can be empty only lowers the count needed): a rule per copy and
    // state up to the last counted copy, then the end or a loop.
    Ex rep(const rx::Node& n, int s, const Cont& k, bool ne) {
        const rx::Node& K = n.kids[0];
        if (n.max == 0) return ne ? gw::never() : k(s);
        const bool kn = null(K), inert = !lt(K);
        int64_t lo = kn ? 0 : n.min;
        if (ne) lo = std::max<int64_t>(lo, 1);
        const int64_t hi = n.max, counted = hi >= 0 ? hi : lo;
        if (!inert && counted >= kStateLoopFrom && !tails_.count(&n)) {
            Ex x;
            if (state_loop(K, s, lo, hi, k, x)) return x;
        }
        // From state 0 a body without '<' stays there: the copies left are the plain repetition.
        const auto plain_from = [&](int64_t i, int t) { return t == 0 && inert && !(i == 0 && ne && kn); };
        std::vector<Mask> reach{bit(s)};
        while (static_cast<int64_t>(reach.size()) <= counted) {
            const int64_t i = static_cast<int64_t>(reach.size()) - 1;
            Mask m = 0;
            for (int t = 0; t < S(); ++t)
                if ((reach.back() & bit(t)) && !plain_from(i, t)) m |= targets(K, t, true);
            if (!m) break;
            reach.push_back(m);
        }
        std::vector<Ex> next(static_cast<size_t>(S()), gw::never()), cur = next;
        const int64_t last = static_cast<int64_t>(reach.size()) - 1;
        int64_t i = last;
        if (last == counted) {   // every counted copy is reached: what follows the last one
            if (hi >= 0) {
                for (int t = 0; t < S(); ++t)
                    if (reach[static_cast<size_t>(last)] & bit(t)) next[static_cast<size_t>(t)] = k(t);
            } else {
                loops(K, reach[static_cast<size_t>(last)], k, next);
            }
            --i;
        }
        for (; i >= 0; --i) {
            const std::vector<Ex> nv = next;
            const Cont nx = [nv](int u) { return nv[static_cast<size_t>(u)]; };
            for (int t = 0; t < S(); ++t) {
                Ex& out = cur[static_cast<size_t>(t)];
                out = gw::never();
                if (!(reach[static_cast<size_t>(i)] & bit(t))) continue;
                if (plain_from(i, t)) {
                    const Ex r = gw::rep(plain(K), std::max<int64_t>(0, lo - i), hi >= 0 ? hi - i : -1);
                    out = R.rule("g", gw::seq({r, k(0)}));
                    continue;
                }
                std::vector<Ex> alts;
                if (hi >= 0 && i >= lo) alts.push_back(k(t));
                alts.push_back(g(K, t, nx, true));
                out = R.rule("g", gw::alt(alts));
            }
            std::swap(next, cur);
        }
        return next[static_cast<size_t>(s)];
    }

    // lo..hi non-empty copies of K entered in state s, then k, as a state loop "@{lo,hi} state": a rule per tag state
    // Z the loop can be in, whose rounds read one copy and go on in the state it ends in ("@t"), and whose way out is
    // what follows. The matcher counts the rounds, and it is exact when every state of Z has a round and a way out
    // (gbnf_fsm.h Loop). A state from which what follows cannot start (a tag it would complete) has as its way out
    // one to kMaxPeel more copies first: the last p copies are peeled off the count into the ways out. False when that
    // does not cover every state (or some state has no round): the caller writes the lattice.
    bool state_loop(const rx::Node& K, int s, int64_t lo, int64_t hi, const Cont& k, Ex& out) {
        Mask z = bit(s);
        for (bool grew = true; grew;) {
            grew = false;
            for (int t = 0; t < S(); ++t) {
                if (!(z & bit(t))) continue;
                const Mask m = targets(K, t, true);
                if (!m) return false;
                grew = grew || (z | m) != z;
                z |= m;
            }
        }
        std::vector<Ex> ex(static_cast<size_t>(S()), gw::never());
        std::vector<Mask> ok(1, 0);   // ok[j]: the states from which j more copies, then k, can end
        for (int t = 0; t < S(); ++t)
            if (z & bit(t)) {
                ex[static_cast<size_t>(t)] = k(t);
                if (!ex[static_cast<size_t>(t)].never) ok[0] |= bit(t);
            }
        int p = -1;
        int64_t a = 0;
        for (int q = 0; q <= kMaxPeel && (hi < 0 || q < hi); ++q) {
            if (q > 0) {
                Mask m = 0;
                for (int t = 0; t < S(); ++t)
                    if ((z & bit(t)) && (targets(K, t, true) & ok.back())) m |= bit(t);
                ok.push_back(m);
            }
            const int64_t aq = hi >= 0 ? std::max<int64_t>(0, q - (hi - lo)) : 0;
            Mask cover = 0;
            for (int64_t j = aq; j <= q; ++j) cover |= ok[static_cast<size_t>(j)];
            if ((cover & z) == z) {
                p = q;
                a = aq;
                break;
            }
        }
        if (p < 0) return false;
        if (p > 0) {   // ways out: a..p more copies, then k (a lattice)
            rx::Node& tail = made_.emplace_back();
            tail.k = rx::Node::rep;
            tail.kids = {K};
            tail.min = a;
            tail.max = p;
            tails_.insert(&tail);
            for (int t = 0; t < S(); ++t)
                if (z & bit(t)) ex[static_cast<size_t>(t)] = g(tail, t, k, false);
        }
        // rounds: for a character set, from state 0 (where the text mostly is) its units as they are, a broad body
        // and '<'; from a tag begun one body of what goes on with no tag in any state, shared by all, and the tags'
        // characters one by one (small bodies the matcher shares between states). A broad body of its own per state
        // would repeat the vocabulary walk of most tokens per state; the tags' characters in one body per state the
        // same for the many tokens that begin with one. Else a copy per state it ends in.
        struct Round {
            Ex x;
            int to;
        };
        std::vector<std::vector<Round>> rounds(static_cast<size_t>(S()));
        if (K.k == rx::Node::set) {
            CharSet tagc;
            for (int t = 0; t < S(); ++t)
                for (char ch : T.specials(t)) tagc.add(static_cast<uint8_t>(ch), static_cast<uint8_t>(ch));
            const CharSet broad = K.chars.minus(tagc), narrow = K.chars.inter(tagc);
            Ex bx = gw::never();
            if (!broad.empty()) {
                std::vector<std::pair<int, Ex>> o;
                U(0, broad, o);
                std::vector<Ex> alts;
                for (const auto& [t, x] : o) {
                    if (t != 0) return false;   // cannot be: it holds no tag's character
                    alts.push_back(x);
                }
                bx = gw::alt(alts);
            }
            for (int t = 0; t < S(); ++t) {
                if (!(z & bit(t))) continue;
                std::vector<Round>& rs = rounds[static_cast<size_t>(t)];
                if (t == 0) {
                    for (const auto& [u, x] : units(K, 0)) rs.push_back({x, u});
                    continue;
                }
                if (!bx.never) rs.push_back({bx, 0});
                for (const auto& [c0, c1] : narrow.ranges())
                    for (uint32_t c = c0; c <= c1; ++c) {
                        std::vector<std::pair<int, Ex>> o;
                        U(t, CharSet::one(c), o);
                        for (const auto& [u, x] : o) rs.push_back({x, u});
                    }
            }
        } else {
            for (int t = 0; t < S(); ++t) {
                if (!(z & bit(t))) continue;
                const Mask m = targets(K, t, true);
                for (int u = 0; u < S(); ++u) {
                    if (!(m & bit(u))) continue;
                    const Cont only = [u](int v) { return v == u ? gw::eps() : gw::never(); };
                    const Ex x = g(K, t, only, true);
                    if (!x.never) rounds[static_cast<size_t>(t)].push_back({x, u});
                }
            }
        }
        // every state goes on and ends (else the matcher could strand a count)
        std::vector<int> zs;
        for (int t = 0; t < S(); ++t) {
            if (!(z & bit(t))) continue;
            if (rounds[static_cast<size_t>(t)].empty() || ex[static_cast<size_t>(t)].never) return false;
            zs.push_back(t);
        }
        std::vector<int> index(static_cast<size_t>(S()), -1);
        for (size_t i = 0; i < zs.size(); ++i) index[static_cast<size_t>(zs[i])] = static_cast<int>(i);
        // the rules, shared with an equal loop written before (the key: the bodies with the states as numbers)
        std::string key;
        for (const int t : zs) {
            for (const Round& r : rounds[static_cast<size_t>(t)])
                key += r.x.t + "\x01" + std::to_string(index[static_cast<size_t>(r.to)]) + "\x02";
            key += ex[static_cast<size_t>(t)].t + "\x03";
        }
        bool fresh = false;
        const std::vector<std::string>& names = R.group("st", key, zs.size(), fresh);
        if (fresh)   // written by hand: gw::alt would fold an empty way out into "( ... )?", hiding the markers
            for (size_t i = 0; i < zs.size(); ++i) {
                const auto t = static_cast<size_t>(zs[i]);
                std::string body;
                std::unordered_set<std::string> seen;
                const auto add = [&](const std::string& x) {
                    if (!seen.insert(x).second) return;
                    if (!body.empty()) body += " | ";
                    body += x;
                };
                for (const Round& r : rounds[t]) {
                    const Ex mark{"@" + names[static_cast<size_t>(index[static_cast<size_t>(r.to)])], 2, false, false};
                    add(gw::seq({r.x, mark}).t);
                }
                add(ex[t].is_eps() ? std::string("\"\"") : ex[t].t);
                R.define(names[i], Ex{body, 0, false, false});
            }
        std::string loop = "@{" + std::to_string(lo - a) + ",";
        if (hi >= 0) loop += std::to_string(hi - p);
        loop += "} " + names[static_cast<size_t>(index[static_cast<size_t>(s)])];
        out = Ex{loop, 2, false, true};
        return true;
    }

    // The unbounded rest of a repetition from the states in `from`: a rule per state the loop can be in.
    void loops(const rx::Node& K, Mask from, const Cont& k, std::vector<Ex>& out) {
        const bool inert = !lt(K);
        const auto own = [&](int t) { return !(t == 0 && inert); };   // state 0 of a body without '<': plain
        Mask z = from;
        for (bool grew = true; grew;) {
            grew = false;
            for (int t = 0; t < S(); ++t) {
                if (!(z & bit(t)) || !own(t)) continue;
                const Mask m = z | targets(K, t, true);
                grew = grew || m != z;
                z = m;
            }
        }
        // live: from there the loop can end (what follows starts there, or after more copies)
        std::vector<Ex> kt(static_cast<size_t>(S()), gw::never());
        Mask live = 0;
        for (int t = 0; t < S(); ++t) {
            if (!(z & bit(t))) continue;
            kt[static_cast<size_t>(t)] = k(t);
            if (!kt[static_cast<size_t>(t)].never) live |= bit(t);
        }
        for (bool grew = true; grew;) {
            grew = false;
            for (int t = 0; t < S(); ++t)
                if ((z & bit(t)) && !(live & bit(t)) && own(t) && (targets(K, t, true) & live)) {
                    live |= bit(t);
                    grew = true;
                }
        }
        std::vector<Ex> L(static_cast<size_t>(S()), gw::never());
        std::vector<std::string> names(static_cast<size_t>(S()));
        for (int t = 0; t < S(); ++t) {
            const auto u = static_cast<size_t>(t);
            if (!(live & bit(t))) continue;
            if (!own(t)) {
                L[u] = R.rule("g", gw::seq({gw::star(plain(K)), kt[u]}));
            } else if (targets(K, t, true) & live) {
                names[u] = R.fresh("loop");
                L[u] = gw::ref(names[u]);
            } else {
                L[u] = kt[u];
            }
        }
        const std::vector<Ex> lv = L;
        const Cont back = [lv](int u) { return lv[static_cast<size_t>(u)]; };
        for (int t = 0; t < S(); ++t)
            if (!names[static_cast<size_t>(t)].empty())
                R.define(names[static_cast<size_t>(t)], gw::alt({kt[static_cast<size_t>(t)], g(K, t, back, true)}));
        out = L;
    }
};

}  // namespace

Tags::Tags(std::span<const std::string_view> tags, int cut) : cut_(cut) {
    for (std::string_view t : tags)
        tags_.emplace_back(t.substr(0, std::min(t.size(), static_cast<size_t>(std::max(cut, 1)))));
    nodes_.emplace_back();
    for (const std::string& t : tags_)
        for (size_t k = 1; k < t.size(); ++k)
            if (find(std::string_view(t).substr(0, k)) < 0) nodes_.push_back(t.substr(0, k));
    for (int s = 0; s < states(); ++s) {
        std::string sp;
        for (uint32_t c = 0; c < 128; ++c)
            if (step(s, c) != 0) sp += static_cast<char>(c);
        specials_.push_back(std::move(sp));
    }
}

int Tags::find(std::string_view prefix) const {
    for (size_t i = 0; i < nodes_.size(); ++i)
        if (nodes_[i] == prefix) return static_cast<int>(i);
    return -1;
}

int Tags::step(int s, uint32_t c) const {
    if (c >= 128) return 0;
    std::string x = nodes_[static_cast<size_t>(s)];
    x += static_cast<char>(c);
    for (const std::string& t : tags_)
        if (x == t) return -1;
    if (const int i = find(x); i >= 0) return i;
    // no tag goes on: a '<' begins one again (the tags hold '<' only first), anything else none
    if (c != '<') return 0;
    for (const std::string& t : tags_)
        if (t == "<") return -1;
    return find("<");
}

int full_cut(std::span<const std::string_view> tags) {
    size_t n = 1;
    for (std::string_view t : tags) n = std::max(n, t.size());
    return static_cast<int>(n);
}

int choose_cut(std::span<const std::string_view> tags, std::span<const rx::Node> branches, double budget,
               double& cost) {
    double e = 0;
    for (const rx::Node& b : branches) e += estimate(b, 1);
    for (int cut = full_cut(tags); cut > 1; --cut) {
        cost = e * Tags(tags, cut).states();
        if (cost <= budget) return cut;
    }
    cost = 0;
    return 1;
}

gw::Ex strings(gw::Rules& rules, const Tags& tags, std::span<const rx::Node> branches, const Units& units) {
    Emitter e(rules, tags, units);
    const Cont end = [](int) { return gw::eps(); };
    std::vector<Ex> alts;
    for (const rx::Node& b : branches) alts.push_back(e.g(b, 0, end, false));
    return gw::alt(alts);
}

}  // namespace fp4::grammar::guard
