// gbnf_mask.h - the token masks precomputed per grammar node (the heart of a fast fill): for every node that takes
// bytes, which byte tokens are allowed whatever the stack below (stored as a list, the complement list or a bitset,
// whichever is smallest) and the few that depend on the stack (checked at fill time against the real one). Identical
// masks are stored once.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "src/grammar/gbnf_fsm.h"
#include "src/grammar/gbnf_vocab.h"

namespace fp4::grammar::gbnf {

// In a counted loop's body a token may need more iterations than are left (gbnf_fsm.h Loop): those tokens are listed
// with what they need, and the mask itself is what holds while enough are left (iterations left >= up_max).
struct NodeMask {
    // ids allowed / byte tokens' ids not allowed / one bit per id / the ids in which it differs from mask `base` (a near-copy:
    // a counted string's places near its bound differ by the few long tokens that no longer fit)
    enum Kind : uint8_t { kAccept, kReject, kBits, kDelta };
    Kind kind = kAccept;
    uint32_t count = 0;              // tokens allowed whatever the stack below
    uint32_t off = 0, len = 0;       // into Masks::pool: ids (kAccept, kReject, kDelta, ascending) or kMaskWords words
    int32_t base = -1;               // kDelta: the mask it differs from (never a kDelta itself)
    uint32_t unc_off = 0, unc_len = 0;   // into Masks::unc: the tokens that depend on the stack, in byte order
    // The tokens allowed only while `need` iterations are left, need 1..up_max: into Masks::up_at, per need the start
    // of its ids in Masks::up (byte offset, then index), and one more pair for the end. The ids of one need are
    // ascending, stored as the gaps between them (7 bits a byte, the high bit for "more").
    uint32_t up_off = 0, up_len = 0, up_max = 0;
    int32_t cf = -1;                     // with up: the mask of the tokens that need nothing
};

struct Masks {
    std::vector<int32_t> of;         // per node: its mask, -1 for a node that takes no bytes
    std::vector<NodeMask> masks;
    std::vector<uint32_t> pool;
    std::vector<int32_t> unc;
    std::vector<uint8_t> up;
    std::vector<uint32_t> up_at;
    int walks = 0;                   // nodes walked (one per group of nodes that must give the same mask)
    uint64_t cost = 0;               // the walks' trie steps by estimate (an upper bound, often far above)
    int threads = 0;
    size_t unc_max = 0;              // the most stack-dependent tokens of one node
    uint64_t steps = 0, expands = 0; // trie nodes stepped and closures computed over all walks
    double walk_us = 0, walk_us_max = 0;   // walk time summed over threads, the slowest walk
    int32_t slowest = -1;
    size_t bytes() const {
        return of.capacity() * 4 + masks.capacity() * sizeof(NodeMask) + pool.capacity() * 4 + unc.capacity() * 4 +
               up.capacity() + up_at.capacity() * 4;
    }
    // Calls f(id) for the tokens of mask x that need `need` iterations.
    template <class F>
    void up_ids(const NodeMask& x, uint32_t need, F&& f) const {
        const uint32_t* at = up_at.data() + x.up_off + 2 * (need - 1);
        const uint8_t* p = up.data() + at[0];
        const uint8_t* e = up.data() + at[2];
        uint32_t id = 0;
        while (p < e) {
            uint32_t gap = 0;
            for (int sh = 0;; sh += 7) {
                const uint8_t b = *p++;
                gap |= static_cast<uint32_t>(b & 0x7F) << sh;
                if (!(b & 0x80)) break;
            }
            id += gap;
            f(static_cast<int32_t>(id));
        }
    }
    // The tokens that need 1..n (n <= up_max).
    uint32_t up_count(const NodeMask& x, uint32_t n) const {
        const uint32_t* at = up_at.data() + x.up_off;
        return at[2 * n + 1] - at[1];
    }
};

// Walks the vocabulary trie from every byte-taking node of `m` on up to `threads` threads (0: as many as pay); where
// that is costly (estimated over `group_from` trie steps), from one node of each group that must give the same mask.
// False and `err` set when the walks take more than `max_cost` trie and closure steps together, or spend `budget`
// (if given, it replaces max_cost) or pass its deadline; they stop there.
constexpr uint64_t kGroupFrom = uint64_t{8} << 20;   // about 80 ms of walking on one core
bool build_masks(const Machine& m, const VocabTrie& trie, int threads, uint64_t max_cost, Masks& out, std::string& err,
                 uint64_t group_from = kGroupFrom, Budget* budget = nullptr);

}  // namespace fp4::grammar::gbnf
