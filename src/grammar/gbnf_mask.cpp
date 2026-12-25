// gbnf_mask.cpp - the per-node masks (gbnf_mask.h). One walk of the vocabulary trie per node, starting with the node
// alone on an unknown stack: a token read to its end without leaving the node's rule (or ending exactly as the rule
// ends) is allowed in every context; one that only survives by popping into the rule's callers - all of them, any
// context - is stack-dependent; the rest can never be allowed there.
#include "src/grammar/gbnf_mask.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstring>
#include <thread>
#include <unordered_map>

#include "src/grammar/constraint.h"
#include "src/grammar/gbnf_expand.h"

namespace fp4::grammar::gbnf {

namespace {

// Markers under a walk's stacks. In a loop's round (the count below unknown, c rounds done before the one the walk
// starts in): an iteration marker (d, k), d >= 1, is the d-th round after it, leading to the loop's slot k (allowed while
// c + d < max: "need" d); an exit marker d is the loop's caller going on after c + d rounds (need d - 1, and c + d >=
// min). Walker::iter_marker and exit_marker number them by the loop's slots.
constexpr int32_t kBase = 0;      // the stack below the walk's start node: some caller of its rule
constexpr int32_t kGeneric = 1;   // after the start rule ended: any caller of the rule ending (an over-approximation)
constexpr uint8_t kNoNeed = 255;

enum : uint8_t { kHasBase = 1, kHasCtx = 2, kBaseDone = 4, kCtxDone = 8 };

// What lets a token through: a way that needs nothing (kHasBase / kBaseDone), one that needs `need` more iterations
// of the start's loop, one that needs that (`lneed`) and a count of at least something besides, or the stack below
// (kHasCtx / kCtxDone).
struct Sum {
    uint8_t fl = 0, need = kNoNeed, lneed = kNoNeed;
    void add(const Sum& o) {
        fl |= o.fl, need = std::min(need, o.need), lneed = std::min(lneed, o.lneed);
    }
};

struct Result {
    NodeMask::Kind kind = NodeMask::kAccept;   // everything allowed whatever the count (with up: as many as allow all)
    uint32_t count = 0;
    std::vector<uint32_t> data;
    std::vector<int32_t> unc;
    std::vector<uint32_t> up;                  // need << 24 | id, ascending
    NodeMask::Kind cf_kind = NodeMask::kAccept;   // with up: the tokens allowed whatever the count
    uint32_t cf_count = 0;
    std::vector<uint32_t> cf_data;
    uint64_t hash = 0;
    uint64_t steps = 0, expands = 0;   // trie nodes stepped, closures computed
    double us = 0;
};

class Walker {
public:
    Walker(const Machine& m, const VocabTrie& t, Budget& b)
        : m_(m), t_(t), budget_(b), maxd_(static_cast<int32_t>(t.max_len) + 2), lv_(t.max_len + 2), lh_(t.max_len + 2) {}

    // False when the budget ran out (r is then incomplete).
    bool run(int32_t start, Result& r) {
        const int32_t start_rule = m_.rule_of[static_cast<size_t>(start)];
        loop_ = m_.loop_of_rule[static_cast<size_t>(start_rule)];
        first_ = loop_ >= 0 ? m_.loops[static_cast<size_t>(loop_)].first : 0;
        slots_ = loop_ >= 0 ? m_.loops[static_cast<size_t>(loop_)].size : 1;
        fr_.reset(exit_marker(maxd_ + 1) + 1);
        acc_.clear();
        up_.clear();
        r.unc.clear();
        lv_[0].assign(1, Cfg{start, kBase});
        lh_[0] = Sum{kHasBase};
        Sum ev;   // what the rule ends met in this step allow
        auto generic = [&](int32_t rule, std::vector<Cfg>& work) {
            if (m_.ends_text[static_cast<size_t>(rule)]) ev.fl |= kCtxDone;   // the root's end may be the end of the text
            for (uint32_t k = m_.ret_at[static_cast<size_t>(rule)]; k < m_.ret_at[static_cast<size_t>(rule) + 1]; ++k)
                work.push_back(Cfg{m_.rets[k], kGeneric});
        };
        // after c + k rounds of the start's loop, ending in slot j: the rounds that may follow, or on after the loop
        auto next = [&](int32_t k, int32_t j, std::vector<Cfg>& work) {
            const Loop& l = m_.loops[static_cast<size_t>(j)];
            if ((l.max < 0 || k <= l.max - 1) && k <= maxd_)
                for (uint32_t q = l.move_at; q < l.move_end; ++q) {
                    const Move& mv = m_.moves[q];
                    work.push_back(Cfg{m_.rule_start[static_cast<size_t>(mv.body)], iter_marker(k, mv.to - first_)});
                }
            if ((l.max < 0 || k - 1 <= l.max - 1) && k <= maxd_ && l.exit >= 0) work.push_back(Cfg{l.exit, exit_marker(k)});
        };
        auto bottom = [&](int32_t marker, int32_t rule, std::vector<Cfg>& work) {
            if (marker == kBase) {
                ev.fl |= kBaseDone;
                if (loop_ >= 0) return next(1, loop_, work);
                return generic(start_rule, work);   // the start rule's own end (also through its tail calls)
            }
            if (marker == kGeneric) return generic(rule, work);
            int32_t d, k;
            const bool exit = decode(marker, d, k);
            ev.add(cond(marker));
            if (exit) return generic(rule, work);   // the loop's caller ended
            next(d + 1, first_ + k, work);
        };
        const uint32_t n = static_cast<uint32_t>(t_.byte.size());
        const uint8_t* tb = t_.byte.data();
        const uint8_t* td = t_.depth.data();
        const uint32_t* te = t_.end.data();
        const int32_t* ti = t_.id.data();
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t steps = 0, expands = 0, work = 0, charged = 0;   // work: trie steps and closure steps
        for (uint32_t i = 0; i < n;) {
            ++steps;
            if (++work - charged >= 0x10000) {
                if (!budget_.charge(work - charged)) return false;
                charged = work;
            }
            const uint32_t d = td[i];
            const std::vector<Cfg>& src = lv_[d - 1];
            std::vector<Cfg>& dst = lv_[d];
            dst.clear();
            ev = Sum{};
            Sum s;
            if (src.size() == 1) {
                const Cfg c = src[0];
                const int32_t t = m_.step(c.node, tb[i]);
                if (t < 0) {
                    i = te[i];
                    continue;
                }
                if ((m_.flags[static_cast<size_t>(t)] & (kNodeRefs | kNodeFinal)) == 0) {
                    dst.push_back(Cfg{t, c.below});
                    s = lh_[d - 1];
                } else {
                    vis_.clear();
                    ++expands;
                    expand(m_, Cfg{t, c.below}, fr_, vis_, work_, dst, bottom, &work);
                    s = has(dst);
                }
            } else {
                vis_.clear();
                for (const Cfg c : src) {
                    const int32_t t = m_.step(c.node, tb[i]);
                    if (t >= 0) ++expands, expand(m_, Cfg{t, c.below}, fr_, vis_, work_, dst, bottom, &work);
                }
                s = has(dst);
            }
            if (dst.empty()) {
                if (ti[i] >= 0) classify(ti[i], ev, r);
                i = te[i];
                continue;
            }
            lh_[d] = s;
            if (ti[i] >= 0) {
                s.add(ev);
                classify(ti[i], s, r);
            }
            ++i;
        }
        if (!budget_.charge(work - charged)) return false;
        finish(r);
        r.steps = steps, r.expands = expands;
        r.us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

private:
    int32_t exit_marker(int32_t d) const { return 2 + d * (slots_ + 1); }
    int32_t iter_marker(int32_t d, int32_t k) const { return 2 + d * (slots_ + 1) + 1 + k; }
    // A loop marker's rounds d and slot k; true for an exit marker.
    bool decode(int32_t marker, int32_t& d, int32_t& k) const {
        const int32_t v = marker - 2;
        d = v / (slots_ + 1);
        k = v % (slots_ + 1) - 1;
        return k < 0;
    }
    // What a way on the marker's stack needs (loop markers only).
    Sum cond(int32_t marker) const {
        const Loop& l = m_.loops[static_cast<size_t>(loop_)];
        int32_t d, k;
        const bool exit = decode(marker, d, k);
        const int32_t need = exit ? d - 1 : d;
        Sum s;
        if (exit && d < l.min) s.lneed = static_cast<uint8_t>(std::min(need, 254));
        else if (need == 0 || l.max < 0) s.fl = kHasBase;
        else s.need = static_cast<uint8_t>(std::min(need, 254));
        return s;
    }
    Sum has(const std::vector<Cfg>& v) const {
        Sum s;
        for (const Cfg c : v) {
            const int32_t b = fr_.bottom(c.below);
            if (b == kBase) s.fl |= kHasBase;
            else if (b == kGeneric) s.fl |= kHasCtx;
            else s.add(cond(b));
        }
        return s;
    }

    // A way with a lower bound that needs no fewer iterations than another without one adds nothing to it.
    void classify(int32_t id, const Sum& s, Result& r) {
        const bool ctx = (s.fl & (kHasCtx | kCtxDone)) != 0;
        if (s.fl & (kHasBase | kBaseDone)) acc_.push_back(id);
        else if (s.need != kNoNeed && s.lneed >= s.need && !ctx)
            up_.push_back(static_cast<uint32_t>(s.need) << 24 | static_cast<uint32_t>(id));
        else if (s.need != kNoNeed || s.lneed != kNoNeed || ctx) r.unc.push_back(id);
    }

    // The smallest of the three forms; ids ascending (sorts ids).
    void form(std::vector<int32_t>& ids, NodeMask::Kind& kind, uint32_t& count, std::vector<uint32_t>& data) {
        const uint32_t lo = static_cast<uint32_t>(t_.first_byte), hi = static_cast<uint32_t>(t_.vocab);
        count = static_cast<uint32_t>(ids.size());
        data.clear();
        if (ids.size() <= static_cast<size_t>(kMaskWords)) {
            std::sort(ids.begin(), ids.end());
            kind = NodeMask::kAccept;
            data.assign(ids.begin(), ids.end());
        } else {
            bits_.assign(static_cast<size_t>(kMaskWords), 0u);
            for (const int32_t id : ids) bits_[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
            if (hi - lo - count <= static_cast<uint32_t>(kMaskWords)) {
                kind = NodeMask::kReject;
                for (uint32_t id = lo; id < hi; ++id)
                    if (!(bits_[id >> 5] >> (id & 31) & 1u)) data.push_back(id);
            } else {
                kind = NodeMask::kBits;
                data = bits_;
            }
        }
    }
    void finish(Result& r) {
        r.up.assign(up_.begin(), up_.end());
        std::sort(r.up.begin(), r.up.end());
        r.cf_data.clear();
        if (!r.up.empty()) {
            form(acc_, r.cf_kind, r.cf_count, r.cf_data);
            for (const uint32_t u : r.up) acc_.push_back(static_cast<int32_t>(u & 0xFFFFFFu));
        }
        form(acc_, r.kind, r.count, r.data);
        uint64_t h = 1469598103934665603ull ^ r.kind ^ static_cast<uint64_t>(r.count) << 8;
        for (const uint32_t x : r.data) h = (h ^ x) * 1099511628211ull;
        h = (h ^ 0xFFFFu) * 1099511628211ull;
        for (const int32_t x : r.unc) h = (h ^ static_cast<uint32_t>(x)) * 1099511628211ull;
        h = (h ^ 0xFFFEu) * 1099511628211ull;
        for (const uint32_t x : r.up) h = (h ^ x) * 1099511628211ull;
        r.hash = h;
    }

    const Machine& m_;
    const VocabTrie& t_;
    Budget& budget_;
    const int32_t maxd_;   // iterations one token can pass through at most (each takes a byte)
    int32_t loop_ = -1;    // the slot the round the walk starts in leads to, -1 outside a loop
    int32_t first_ = 0, slots_ = 1;   // that loop's slots
    Frames fr_;
    Visited vis_;
    std::vector<Cfg> work_;
    std::vector<std::vector<Cfg>> lv_;
    std::vector<Sum> lh_;   // per depth: what the configurations there allow (rule ends met on the way not counted)
    std::vector<int32_t> acc_;
    std::vector<uint32_t> up_;
    std::vector<uint32_t> bits_;
};


// Nodes whose walks must give the same mask get the same group. A walk reads at most `depth` bytes, so nodes that
// agree on every string of up to that many bytes - the same byte steps, calls, returns and rule ends after each - agree
// on every token: a {0,1000} of a large class has 1000 positions but only about 130 different masks. Moore's
// refinement for `depth` rounds at most (or until nothing splits), each round looking only at the nodes whose
// successors changed group in the round before. A call into a rule that can end without a byte would make its return
// node count at full depth; such callers keep a group of their own.
std::vector<int32_t> walk_groups(const Machine& m, int depth, Budget& budget) {
    const size_t n = static_cast<size_t>(m.nodes), nc = static_cast<size_t>(m.ncls);
    std::vector<uint8_t> empty_node(n, 0), empty_rule(static_cast<size_t>(m.rules), 0);
    for (bool more = true; more;) {
        more = false;
        for (size_t x = 0; x < n; ++x) {
            if (empty_node[x]) continue;
            bool z = (m.flags[x] & kNodeFinal) != 0;
            for (uint32_t e = m.ref_at[x]; !z && e < m.ref_at[x + 1]; ++e) {
                const Edge& r = m.refs[e];
                const int32_t a = m.after(r);
                z = empty_rule[static_cast<size_t>(r.arg)] && (a < 0 || empty_node[static_cast<size_t>(a)]);
            }
            if (z) empty_node[x] = 1, more = true;
        }
        for (size_t r = 0; r < empty_rule.size(); ++r)
            if (!empty_rule[r] && empty_node[static_cast<size_t>(m.rule_start[r])]) empty_rule[r] = 1, more = true;
    }
    // round 0: the rule (where an end returns to) and whether it may end here
    std::vector<int32_t> blk(n);
    std::vector<std::vector<int32_t>> members;
    {
        std::unordered_map<uint64_t, int32_t> first;
        for (size_t x = 0; x < n; ++x) {
            bool alone = false;
            for (uint32_t e = m.ref_at[x]; e < m.ref_at[x + 1]; ++e)
                alone |= empty_rule[static_cast<size_t>(m.refs[e].arg)] != 0;
            const uint64_t key = static_cast<uint64_t>(m.rule_of[x]) << 1 | ((m.flags[x] & kNodeFinal) ? 1u : 0u);
            int32_t b = alone ? -1 : (first.contains(key) ? first[key] : -1);
            if (b < 0) {
                b = static_cast<int32_t>(members.size());
                members.emplace_back();
                if (!alone) first[key] = b;
            }
            blk[x] = b;
            members[static_cast<size_t>(b)].push_back(static_cast<int32_t>(x));
        }
    }
    // predecessors: by a byte, and the callers of a return node
    std::vector<uint32_t> pred_at(n + 1, 0);
    std::vector<int32_t> pred;
    {
        for (size_t x = 0; x < n; ++x) {
            for (size_t c = 0; c < nc; ++c)
                if (const int32_t t = m.next_at(x * nc + c); t >= 0) ++pred_at[static_cast<size_t>(t) + 1];
            for (uint32_t e = m.ref_at[x]; e < m.ref_at[x + 1]; ++e)
                if (const int32_t a = m.after(m.refs[e]); a >= 0) ++pred_at[static_cast<size_t>(a) + 1];
        }
        for (size_t x = 0; x < n; ++x) pred_at[x + 1] += pred_at[x];
        pred.resize(pred_at[n]);
        std::vector<uint32_t> fill(pred_at.begin(), pred_at.end() - 1);
        for (size_t x = 0; x < n; ++x) {
            for (size_t c = 0; c < nc; ++c)
                if (const int32_t t = m.next_at(x * nc + c); t >= 0)
                    pred[fill[static_cast<size_t>(t)]++] = static_cast<int32_t>(x);
            for (uint32_t e = m.ref_at[x]; e < m.ref_at[x + 1]; ++e)
                if (const int32_t a = m.after(m.refs[e]); a >= 0) pred[fill[static_cast<size_t>(a)]++] = static_cast<int32_t>(x);
        }
    }
    struct Entry {
        int32_t node, block;
        bool bystander;   // not a candidate: its signature is the one the block had, the one stay-ers match
        uint32_t off, len;
    };
    std::vector<int32_t> cand, moved, sig;
    std::vector<int64_t> calls;
    std::vector<Entry> ent;
    std::vector<uint32_t> stamp(n, 0);
    uint32_t gen = 0;
    auto group = [&](int32_t x) { return blk[static_cast<size_t>(x)]; };
    for (int round = 0; round < depth; ++round) {
        ++gen;
        cand.clear();
        if (round == 0) {
            for (size_t x = 0; x < n; ++x) cand.push_back(static_cast<int32_t>(x));
        } else {
            for (const int32_t x : moved)
                for (uint32_t k = pred_at[static_cast<size_t>(x)]; k < pred_at[static_cast<size_t>(x) + 1]; ++k) {
                    const auto q = static_cast<size_t>(pred[k]);
                    if (stamp[q] != gen) stamp[q] = gen, cand.push_back(pred[k]);
                }
        }
        if (cand.empty() || !budget.charge(cand.size() * (nc + 4))) break;
        for (const int32_t x : cand) stamp[static_cast<size_t>(x)] = gen;
        std::sort(cand.begin(), cand.end(),
                  [&](int32_t a, int32_t b) { return group(a) != group(b) ? group(a) < group(b) : a < b; });
        ent.clear();
        sig.clear();
        auto add = [&](int32_t x, bool by) {
            Entry e{x, group(x), by, static_cast<uint32_t>(sig.size()), 0};
            const size_t at = static_cast<size_t>(x) * nc;
            for (size_t c = 0; c < nc; ++c) {
                const int32_t t = m.next_at(at + c);
                sig.push_back(t < 0 ? -1 : group(t));
            }
            calls.clear();
            for (uint32_t k = m.ref_at[static_cast<size_t>(x)]; k < m.ref_at[static_cast<size_t>(x) + 1]; ++k) {
                const Edge& r = m.refs[k];
                const int32_t a = m.after(r);   // a loop's body is its own: the rule tells the loop
                const int32_t g = a < 0 ? -1 : group(a);
                calls.push_back(static_cast<int64_t>(r.arg) << 32 | static_cast<uint32_t>(g));
            }
            std::sort(calls.begin(), calls.end());
            for (const int64_t c : calls) {
                sig.push_back(static_cast<int32_t>(c >> 32));
                sig.push_back(static_cast<int32_t>(c));
            }
            e.len = static_cast<uint32_t>(sig.size()) - e.off;
            ent.push_back(e);
        };
        for (size_t i = 0; i < cand.size();) {
            const int32_t b = group(cand[i]);
            size_t j = i;
            while (j < cand.size() && group(cand[j]) == b) ++j;
            if (j - i < members[static_cast<size_t>(b)].size())
                for (const int32_t x : members[static_cast<size_t>(b)])
                    if (stamp[static_cast<size_t>(x)] != gen) {
                        add(x, true);
                        break;
                    }
            for (size_t k = i; k < j; ++k) add(cand[k], false);
            i = j;
        }
        // every signature is taken before any group changes: round r's groups only from round r-1's
        auto less = [&](const Entry& a, const Entry& b) {
            if (a.block != b.block) return a.block < b.block;
            return std::lexicographical_compare(sig.begin() + a.off, sig.begin() + a.off + a.len, sig.begin() + b.off,
                                                sig.begin() + b.off + b.len);
        };
        auto same = [&](const Entry& a, const Entry& b) {
            return a.len == b.len && std::equal(sig.begin() + a.off, sig.begin() + a.off + a.len, sig.begin() + b.off);
        };
        std::sort(ent.begin(), ent.end(), less);
        moved.clear();
        for (size_t i = 0; i < ent.size();) {
            const int32_t b = ent[i].block;
            size_t j = i;
            while (j < ent.size() && ent[j].block == b) ++j;
            // the runs of equal signatures; the one with the bystander (else the largest) keeps the group
            size_t keep = i, keep_len = 0;
            bool keep_by = false;
            for (size_t r = i; r < j;) {
                size_t q = r;
                bool by = false;
                while (q < j && same(ent[r], ent[q])) by |= ent[q].bystander, ++q;
                if (by || (!keep_by && q - r > keep_len)) keep = r, keep_len = q - r, keep_by = by;
                r = q;
            }
            if (keep_len < j - i) {
                for (size_t r = i; r < j;) {
                    size_t q = r;
                    while (q < j && same(ent[r], ent[q])) ++q;
                    if (r != keep) {
                        const int32_t nb = static_cast<int32_t>(members.size());
                        members.emplace_back();
                        for (size_t k = r; k < q; ++k) {
                            blk[static_cast<size_t>(ent[k].node)] = nb;
                            members.back().push_back(ent[k].node);
                            moved.push_back(ent[k].node);
                        }
                    }
                    r = q;
                }
                std::vector<int32_t>& mb = members[static_cast<size_t>(b)];
                std::erase_if(mb, [&](int32_t x) { return group(x) != b; });
            }
            i = j;
        }
        if (moved.empty()) break;
    }
    return blk;
}

// Masks stored large (bits, long complement lists) that differ from another in few ids become kDelta: the masks taken
// in order of their counts, each held against the last few kept whole before it.
void near_copies(Masks& out, int32_t lo, int32_t hi) {   // [lo, hi): the byte tokens
    constexpr size_t kLarge = 1024;   // ids (or words) stored: smaller masks stay as they are
    constexpr int kTry = 4;           // masks kept whole to compare with
    std::vector<int32_t> cand;
    for (size_t i = 0; i < out.masks.size(); ++i) {
        const NodeMask& x = out.masks[i];
        if ((x.kind == NodeMask::kBits || x.kind == NodeMask::kReject) && x.len >= kLarge) cand.push_back(static_cast<int32_t>(i));
    }
    if (cand.size() < 2) return;
    std::sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) {
        const NodeMask &x = out.masks[static_cast<size_t>(a)], &y = out.masks[static_cast<size_t>(b)];
        return x.count != y.count ? x.count < y.count : a < b;
    });
    const size_t W = static_cast<size_t>(kMaskWords);
    std::vector<uint32_t> bits(cand.size() * W, 0u);
    for (size_t k = 0; k < cand.size(); ++k) {
        const NodeMask& x = out.masks[static_cast<size_t>(cand[k])];
        uint32_t* b = bits.data() + k * W;
        const uint32_t* d = out.pool.data() + x.off;
        if (x.kind == NodeMask::kBits) {
            std::memcpy(b, d, W * sizeof(uint32_t));
        } else {
            for (int32_t id = lo; id < hi; ++id) b[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
            for (uint32_t i = 0; i < x.len; ++i) b[d[i] >> 5] &= ~(1u << (d[i] & 31));
        }
    }
    std::vector<int32_t> whole, base(cand.size(), -1);
    for (size_t k = 0; k < cand.size(); ++k) {
        const NodeMask& x = out.masks[static_cast<size_t>(cand[k])];
        const uint32_t* b = bits.data() + k * W;
        size_t best_n = x.len / 4;   // worth it when the list is a quarter of the mask at most
        int32_t best = -1;
        for (size_t t = whole.size(); t-- > 0 && whole.size() - t <= static_cast<size_t>(kTry);) {
            const uint32_t* o = bits.data() + static_cast<size_t>(whole[t]) * W;
            size_t n = 0;
            for (size_t i = 0; i < W && n < best_n; i += 256) {
                const size_t e = std::min(W, i + 256);
                for (size_t j = i; j < e; ++j) n += static_cast<size_t>(std::popcount(b[j] ^ o[j]));
            }
            if (n < best_n) best_n = n, best = whole[t];
        }
        if (best >= 0) base[k] = best;
        else whole.push_back(static_cast<int32_t>(k));
    }
    // the pool afresh: every mask's data, the near-copies as their lists of differing ids
    std::vector<int32_t> delta_of(out.masks.size(), -1);
    for (size_t k = 0; k < cand.size(); ++k)
        if (base[k] >= 0) delta_of[static_cast<size_t>(cand[k])] = static_cast<int32_t>(k);
    std::vector<uint32_t> pool;
    pool.reserve(out.pool.size() / 2);
    for (size_t i = 0; i < out.masks.size(); ++i) {
        NodeMask& x = out.masks[i];
        const uint32_t off = static_cast<uint32_t>(pool.size());
        if (const int32_t k = delta_of[i]; k >= 0) {
            const uint32_t* b = bits.data() + static_cast<size_t>(k) * W;
            const uint32_t* o = bits.data() + static_cast<size_t>(base[static_cast<size_t>(k)]) * W;
            for (size_t j = 0; j < W; ++j)
                for (uint32_t v = b[j] ^ o[j]; v; v &= v - 1)
                    pool.push_back(static_cast<uint32_t>(j * 32 + static_cast<size_t>(std::countr_zero(v))));
            x.kind = NodeMask::kDelta;
            x.base = cand[static_cast<size_t>(base[static_cast<size_t>(k)])];
        } else {
            pool.insert(pool.end(), out.pool.begin() + x.off, out.pool.begin() + x.off + x.len);
        }
        x.len = static_cast<uint32_t>(pool.size()) - off;
        x.off = off;
    }
    out.pool.swap(pool);
}

}  // namespace

bool build_masks(const Machine& m, const VocabTrie& trie, int threads, uint64_t max_cost, Masks& out, std::string& err,
                 uint64_t group_from, Budget* given) {
    Budget own(max_cost, std::chrono::steady_clock::time_point::max());
    Budget& budget = given ? *given : own;
    const auto too_costly = [&] {
        err = budget.out_of_time() ? "grammar too expensive: compiling it took too long (many places that read most characters?)"
                                   : "grammar too expensive: its masks take over " + std::to_string(max_cost / 1000000) +
                                         "M steps over the vocabulary (many places that read most characters, each with different text after it?)";
        return false;
    };
    std::vector<int32_t> nodes;
    for (int32_t n = 0; n < m.nodes; ++n)
        if (m.flags[static_cast<size_t>(n)] & kNodeBytes) nodes.push_back(n);
    // A walk costs at most the trie nodes under the first bytes its node reads (a JSON string's characters: most of
    // the 590K; a key's next letter: a few hundred).
    std::vector<uint64_t> node_cost(nodes.size(), 0);
    uint64_t cost = 0;
    for (size_t k = 0; k < nodes.size(); ++k) {
        for (int b = 0; b < 256; ++b)
            node_cost[k] += m.step(nodes[k], static_cast<uint8_t>(b)) >= 0 ? trie.first_nodes[b] : 1;
        cost += node_cost[k];
    }
    // Where walking is costly, one walk per group of nodes that must give the same mask (walk_groups).
    std::vector<size_t> walk_of(nodes.size());   // the index in `nodes` whose walk gives the node's mask
    std::vector<size_t> todo;
    if (cost > group_from) {
        const std::vector<int32_t> g = walk_groups(m, static_cast<int>(trie.max_len), budget);
        if (budget.over()) return too_costly();
        std::unordered_map<int32_t, size_t> first;
        cost = 0;
        for (size_t k = 0; k < nodes.size(); ++k) {
            const auto [it, fresh] = first.try_emplace(g[static_cast<size_t>(nodes[k])], k);
            walk_of[k] = it->second;
            if (fresh) todo.push_back(k), cost += node_cost[k];
        }
    } else {
        for (size_t k = 0; k < nodes.size(); ++k) walk_of[k] = k, todo.push_back(k);
    }
    // Threads by the work: a thread is worth a few milliseconds of it.
    constexpr uint64_t kPerThread = 1u << 20;
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw <= 0) hw = 1;
    int nt = threads > 0 ? threads
                         : static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(hw), 1 + cost / kPerThread));
    nt = std::max(1, std::min(nt, static_cast<int>(todo.size())));
    std::vector<Result> res(nodes.size());
    std::atomic<size_t> next{0};
    auto work = [&] {
        Walker w(m, trie, budget);
        for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < todo.size();)
            if (!w.run(nodes[todo[i]], res[todo[i]])) break;
    };
    if (nt == 1) {
        work();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(nt - 1));
        for (int i = 1; i < nt; ++i) pool.emplace_back(work);
        work();
        for (std::thread& t : pool) t.join();
    }
    if (budget.over()) return too_costly();

    out = Masks{};
    out.walks = static_cast<int>(todo.size());
    out.threads = nt;
    out.cost = cost;
    out.of.assign(static_cast<size_t>(m.nodes), -1);
    std::unordered_map<uint64_t, std::vector<int32_t>> seen;   // hash -> masks with it
    std::unordered_map<uint64_t, std::vector<uint32_t>> up_seen;   // hash -> offsets of up lists with it
    static const std::vector<int32_t> none;
    static const std::vector<uint32_t> no_up;
    // the mask of (kind, count, data, unc, up), stored once
    std::vector<uint32_t> had;
    auto store = [&](NodeMask::Kind kind, uint32_t count, const std::vector<uint32_t>& data, const std::vector<int32_t>& unc,
                     const std::vector<uint32_t>& up, uint64_t hash) {
        for (const int32_t c : seen[hash]) {
            const NodeMask& x = out.masks[static_cast<size_t>(c)];
            if (x.kind != kind || x.count != count || x.len != data.size() || x.unc_len != unc.size() ||
                x.up_len != up.size() || !std::equal(data.begin(), data.end(), out.pool.begin() + x.off) ||
                !std::equal(unc.begin(), unc.end(), out.unc.begin() + x.unc_off))
                continue;
            had.clear();
            for (uint32_t g = 1; g <= x.up_max; ++g) out.up_ids(x, g, [&](int32_t id) { had.push_back(g << 24 | static_cast<uint32_t>(id)); });
            if (had == up) return c;
        }
        NodeMask x;
        x.kind = kind;
        x.count = count;
        x.off = static_cast<uint32_t>(out.pool.size());
        x.len = static_cast<uint32_t>(data.size());
        x.unc_off = static_cast<uint32_t>(out.unc.size());
        x.unc_len = static_cast<uint32_t>(unc.size());
        x.up_len = static_cast<uint32_t>(up.size());
        x.up_max = up.empty() ? 0 : up.back() >> 24;
        out.pool.insert(out.pool.end(), data.begin(), data.end());
        out.unc.insert(out.unc.end(), unc.begin(), unc.end());
        if (!up.empty()) {
            // per need: where its ids start (byte, index), then the gaps between them
            std::vector<uint8_t> bytes;
            std::vector<uint32_t> tab;
            size_t i = 0;
            for (uint32_t g = 1;; ++g) {
                tab.push_back(static_cast<uint32_t>(bytes.size()));
                tab.push_back(static_cast<uint32_t>(i));
                if (g > x.up_max) break;
                uint32_t prev = 0;
                for (; i < up.size() && (up[i] >> 24) == g; ++i) {
                    const uint32_t id = up[i] & 0xFFFFFFu;
                    for (uint32_t gap = id - prev; ; gap >>= 7) {
                        if (gap < 0x80) {
                            bytes.push_back(static_cast<uint8_t>(gap));
                            break;
                        }
                        bytes.push_back(static_cast<uint8_t>((gap & 0x7F) | 0x80));
                    }
                    prev = id;
                }
            }
            // the same list of a loop's tokens serves many masks (they differ in what the stack decides)
            uint64_t uh = 1469598103934665603ull;
            for (const uint8_t b : bytes) uh = (uh ^ b) * 1099511628211ull;
            for (const uint32_t t : tab) uh = (uh ^ t) * 1099511628211ull;
            bool shared = false;
            for (const uint32_t o : up_seen[uh]) {
                const uint32_t b0 = out.up_at[o];
                bool eq = out.up_at[o + tab.size() - 2] - b0 == bytes.size() &&
                          std::equal(bytes.begin(), bytes.end(), out.up.begin() + b0);
                for (size_t t = 0; eq && t < tab.size(); t += 2)
                    eq = out.up_at[o + t] - b0 == tab[t] && out.up_at[o + t + 1] == tab[t + 1];
                if (eq) {
                    x.up_off = o, shared = true;
                    break;
                }
            }
            if (!shared) {
                x.up_off = static_cast<uint32_t>(out.up_at.size());
                const uint32_t b0 = static_cast<uint32_t>(out.up.size());
                for (size_t t = 0; t < tab.size(); t += 2) out.up_at.push_back(tab[t] + b0), out.up_at.push_back(tab[t + 1]);
                out.up.insert(out.up.end(), bytes.begin(), bytes.end());
                up_seen[uh].push_back(x.up_off);
            }
        }
        out.unc_max = std::max(out.unc_max, unc.size());
        const int32_t id = static_cast<int32_t>(out.masks.size());
        out.masks.push_back(x);
        seen[hash].push_back(id);
        return id;
    };
    for (const size_t k : todo) {
        const Result& r = res[k];
        const int32_t found = store(r.kind, r.count, r.data, r.unc, r.up, r.hash);
        if (!r.up.empty() && out.masks[static_cast<size_t>(found)].cf < 0) {
            uint64_t h = 7809847782465536322ull ^ r.cf_kind ^ static_cast<uint64_t>(r.cf_count) << 8;
            for (const uint32_t x : r.cf_data) h = (h ^ x) * 1099511628211ull;
            const int32_t cf = store(r.cf_kind, r.cf_count, r.cf_data, none, no_up, h);
            out.masks[static_cast<size_t>(found)].cf = cf;
        }
        out.of[static_cast<size_t>(nodes[k])] = found;
        out.steps += r.steps, out.expands += r.expands, out.walk_us += r.us;
        if (r.us > out.walk_us_max) out.walk_us_max = r.us, out.slowest = nodes[k];
    }
    for (size_t k = 0; k < nodes.size(); ++k)
        out.of[static_cast<size_t>(nodes[k])] = out.of[static_cast<size_t>(nodes[walk_of[k]])];
    near_copies(out, trie.first_byte, trie.vocab);
    out.pool.shrink_to_fit();
    out.unc.shrink_to_fit();
    out.up.shrink_to_fit();
    out.up_at.shrink_to_fit();
    return true;
}

}  // namespace fp4::grammar::gbnf
