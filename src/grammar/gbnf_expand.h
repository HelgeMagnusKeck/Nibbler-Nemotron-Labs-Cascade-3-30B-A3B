// gbnf_expand.h - how the matcher moves through a Machine (gbnf_fsm.h), shared by the mask precomputation
// (gbnf_mask.cpp) and the per-request State (gbnf_state.cpp): a configuration is a node plus the stack below it; stacks
// are interned frames, so equal stacks are equal ids, rollback is free and a set of configurations dedups exactly.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "src/grammar/gbnf_fsm.h"

namespace fp4::grammar::gbnf {

// A place in the grammar: a node of the Machine and the frame below it (where the node's rule returns to).
struct Cfg {
    int32_t node, below;
};
inline bool operator==(Cfg a, Cfg b) { return a.node == b.node && a.below == b.below; }
inline bool operator<(Cfg a, Cfg b) { return a.node != b.node ? a.node < b.node : a.below < b.below; }

inline uint32_t mix(uint32_t a, uint32_t b) {
    uint64_t h = (static_cast<uint64_t>(a) << 32 | b) * 0x9E3779B97F4A7C15ull;
    return static_cast<uint32_t>(h >> 32);
}

// The frames of the stacks: (node to return to, frame below), interned. Ids below reserved() are markers for what lies
// under a stack (the State: 0 = nothing, the root's own end; the precomputation: 0 = an unknown caller of the node's
// rule, 1 = any caller of any rule met after that).
class Frames {
public:
    void reset(int32_t reserved) {
        reserved_ = reserved;
        f_.clear();
        if (slots_.size() != 1024) slots_.assign(1024, -1);
        else std::fill(slots_.begin(), slots_.end(), -1);
    }
    int32_t reserved() const { return reserved_; }
    int32_t node(int32_t f) const { return f_[static_cast<size_t>(f - reserved_)].node; }
    int32_t below(int32_t f) const { return f_[static_cast<size_t>(f - reserved_)].below; }
    // The marker at the bottom of frame f's stack.
    int32_t bottom(int32_t f) const { return f < reserved_ ? f : f_[static_cast<size_t>(f - reserved_)].bottom; }
    size_t size() const { return f_.size(); }
    size_t bytes() const { return f_.capacity() * sizeof(F) + slots_.capacity() * sizeof(int32_t); }

    int32_t intern(int32_t node, int32_t below) {
        uint32_t mask = static_cast<uint32_t>(slots_.size() - 1);
        uint32_t h = mix(static_cast<uint32_t>(node), static_cast<uint32_t>(below)) & mask;
        for (;; h = (h + 1) & mask) {
            const int32_t s = slots_[h];
            if (s < 0) break;
            const F& x = f_[static_cast<size_t>(s)];
            if (x.node == node && x.below == below) return s + reserved_;
        }
        if ((f_.size() + 1) * 2 > slots_.size()) {
            grow();
            mask = static_cast<uint32_t>(slots_.size() - 1);
            h = mix(static_cast<uint32_t>(node), static_cast<uint32_t>(below)) & mask;
            while (slots_[h] >= 0) h = (h + 1) & mask;
        }
        const int32_t id = static_cast<int32_t>(f_.size());
        f_.push_back(F{node, below, bottom(below)});
        slots_[h] = id;
        return id + reserved_;
    }

private:
    struct F {
        int32_t node, below, bottom;
    };
    void grow() {
        slots_.assign(slots_.size() * 2, -1);
        const uint32_t mask = static_cast<uint32_t>(slots_.size() - 1);
        for (size_t i = 0; i < f_.size(); ++i) {
            uint32_t h = mix(static_cast<uint32_t>(f_[i].node), static_cast<uint32_t>(f_[i].below)) & mask;
            while (slots_[h] >= 0) h = (h + 1) & mask;
            slots_[h] = static_cast<int32_t>(i);
        }
    }
    int32_t reserved_ = 1;
    std::vector<F> f_;
    std::vector<int32_t> slots_ = std::vector<int32_t>(1024, -1);
};

// The configurations met in one step: each is expanded once (and nullable loops end).
class Visited {
public:
    void clear() {
        if (++gen_ == 0) {
            std::fill(stamp_.begin(), stamp_.end(), 0u);
            gen_ = 1;
        }
        count_ = 0;
    }
    bool insert(Cfg c) {
        if ((count_ + 1) * 2 > stamp_.size()) grow();
        const uint32_t mask = static_cast<uint32_t>(stamp_.size() - 1);
        for (uint32_t h = mix(static_cast<uint32_t>(c.node), static_cast<uint32_t>(c.below)) & mask;; h = (h + 1) & mask) {
            if (stamp_[h] != gen_) {
                stamp_[h] = gen_;
                key_[h] = c;
                ++count_;
                return true;
            }
            if (key_[h] == c) return false;
        }
    }

private:
    void grow() {
        std::vector<Cfg> old;
        for (size_t i = 0; i < stamp_.size(); ++i)
            if (stamp_[i] == gen_) old.push_back(key_[i]);
        const size_t n = stamp_.empty() ? 64 : stamp_.size() * 2;
        stamp_.assign(n, 0u);
        key_.assign(n, Cfg{0, 0});
        gen_ = 1;
        count_ = 0;
        for (const Cfg c : old) insert(c);
    }
    std::vector<uint32_t> stamp_;
    std::vector<Cfg> key_;
    uint32_t gen_ = 1;
    size_t count_ = 0;
};

// The nodes a configuration list keeps: they take a byte or a special token next.
inline constexpr uint8_t kNodeTerm = kNodeBytes | kNodeSpecials;

// Closes `seed` under calls (push) and rule ends (pop), appending the configurations that wait for input to `out`.
// A rule ending on a marker frame calls bottom(marker, rule, work), which may push more configurations. `steps`, if
// given, counts the configurations looked at (the mask walks charge them to the compile's budget).
template <class Bottom>
inline void expand(const Machine& m, Cfg seed, Frames& fr, Visited& vis, std::vector<Cfg>& work, std::vector<Cfg>& out,
                   Bottom&& bottom, uint64_t* steps = nullptr) {
    work.clear();
    work.push_back(seed);
    while (!work.empty()) {
        const Cfg c = work.back();
        work.pop_back();
        if (steps) ++*steps;
        if (!vis.insert(c)) continue;
        const size_t n = static_cast<size_t>(c.node);
        const uint8_t f = m.flags[n];
        if (f & kNodeTerm) out.push_back(c);
        if (f & kNodeRefs) {
            for (uint32_t e = m.ref_at[n]; e < m.ref_at[n + 1]; ++e) {
                const Edge& r = m.refs[e];
                const int32_t below = r.node >= 0          ? fr.intern(r.node, c.below)
                                      : r.node == kTailCall ? c.below
                                                            : fr.intern(m.loop_frame(kLoopEdge - r.node, 0), c.below);
                work.push_back(Cfg{m.rule_start[static_cast<size_t>(r.arg)], below});
            }
        }
        if (f & kNodeFinal) {
            if (c.below < fr.reserved()) {
                bottom(c.below, m.rule_of[n], work);
            } else if (const int32_t to = fr.node(c.below); to >= 0) {
                work.push_back(Cfg{to, fr.below(c.below)});
            } else {   // a round of a loop ends in slot j: the rounds that may follow, or on after the loop
                int32_t j, count;
                m.loop_of_frame(to, j, count);
                const Loop& l = m.loops[static_cast<size_t>(j)];
                const int32_t done = count + 1, under = fr.below(c.below);
                if (l.max < 0 || done < l.max) {
                    const int32_t next = l.max < 0 ? std::min(done, l.min) : done;
                    for (uint32_t k = l.move_at; k < l.move_end; ++k) {
                        const Move& mv = m.moves[k];
                        work.push_back(Cfg{m.rule_start[static_cast<size_t>(mv.body)], fr.intern(m.loop_frame(mv.to, next), under)});
                    }
                }
                if (done >= l.min && l.exit >= 0) work.push_back(Cfg{l.exit, under});
            }
        }
    }
}

}  // namespace fp4::grammar::gbnf
