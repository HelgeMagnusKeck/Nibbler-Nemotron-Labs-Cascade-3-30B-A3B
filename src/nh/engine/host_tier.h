// host_tier.h - the books of --host-cache-gib: which conversations' K and V lie in the pinned blocks of system RAM.
// The GPU holds one conversation's cache; when another one takes its place, the engine copies it here first, and back
// when its next turn comes, instead of reading it again. A block holds kBlock positions of all attention layers; a
// conversation that grows adds blocks and rewrites only its last one. Plain C++, no copies: the engine makes them.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace fp4::nh {

// How many leading ids are the same.
inline size_t common_prefix(std::span<const int32_t> a, std::span<const int32_t> b) {
    const size_t n = std::min(a.size(), b.size());
    return static_cast<size_t>(std::mismatch(a.begin(), a.begin() + static_cast<ptrdiff_t>(n), b.begin()).first - a.begin());
}

class HostTier {
public:
    static constexpr int kBlock = 2048;   // positions: 6.5 MB with the 8-bit cache

    struct Conv {
        std::string salt;                 // the request's cache_salt: never shared across salts
        std::vector<int32_t> ids;         // whose K and V are stored, positions 0 ..
        std::vector<int> blocks;
        uint64_t used = 0;
        // The positions of block i in its layout: what it was saved with, and what it must be read back with.
        std::pair<int, int> range(int i) const {
            return {i * kBlock, std::min((i + 1) * kBlock, static_cast<int>(ids.size()))};
        }
    };

    void init(int blocks) {
        convs_.clear();
        free_.clear();
        blocks_ = blocks;
        for (int b = blocks; b-- > 0;) free_.push_back(b);
    }
    int blocks() const { return blocks_; }
    int conversations() const { return static_cast<int>(convs_.size()); }
    int64_t evictions() const { return evictions_; }
    int64_t tokens() const {
        int64_t n = 0;
        for (const Conv& c : convs_) n += static_cast<int64_t>(c.ids.size());
        return n;
    }
    const std::vector<Conv>& all() const { return convs_; }

    // The stored conversation that shares the most leading ids with `ids`, and how many; null: none shares any.
    Conv* find(std::string_view salt, std::span<const int32_t> ids, size_t* common) {
        Conv* best = nullptr;
        size_t n = 0;
        for (Conv& c : convs_) {
            if (c.salt != salt) continue;
            const size_t k = common_prefix(c.ids, ids);
            if (k > n) n = k, best = &c;
        }
        *common = n;
        return best;
    }

    // Makes room for `ids` and enters them: the caller then copies the blocks from *first_block on. A stored
    // conversation that `ids` continue grows in place. The conversations used longest ago go for room, but never
    // `keep` (what the caller is about to read back; compared by address, updated when entries move). Null: nothing to
    // copy (all of it is stored already) or no room.
    Conv* store(std::string_view salt, std::span<const int32_t> ids, uint64_t clock, Conv** keep, int* first_block) {
        size_t common = 0;
        const int need = (static_cast<int>(ids.size()) + kBlock - 1) / kBlock;
        if (need == 0 || need > blocks_) return nullptr;
        Conv* c = find(salt, ids, &common);
        if (c && common == ids.size()) {
            c->used = clock;
            return nullptr;
        }
        const bool grow = c && common == c->ids.size() && c != *keep;
        size_t at = grow ? static_cast<size_t>(c - convs_.data()) : convs_.size();
        size_t keep_at = *keep ? static_cast<size_t>(*keep - convs_.data()) : convs_.size() + 1;
        const int more = need - (grow ? static_cast<int>(c->blocks.size()) : 0);
        size_t room = free_.size();
        for (size_t i = 0; i < convs_.size(); ++i)
            if (i != at && i != keep_at) room += convs_[i].blocks.size();
        if (room < static_cast<size_t>(more)) return nullptr;
        while (free_.size() < static_cast<size_t>(more)) {
            size_t old = convs_.size();
            for (size_t i = 0; i < convs_.size(); ++i)
                if (i != at && i != keep_at && (old == convs_.size() || convs_[i].used < convs_[old].used)) old = i;
            free_.insert(free_.end(), convs_[old].blocks.begin(), convs_[old].blocks.end());
            convs_.erase(convs_.begin() + static_cast<ptrdiff_t>(old));
            ++evictions_;
            if (at > old) --at;
            if (keep_at > old) --keep_at;
        }
        *first_block = 0;
        if (!grow) {
            at = convs_.size();
            convs_.push_back(Conv{std::string(salt), {}, {}, 0});
        }
        Conv& n = convs_[at];
        if (grow) *first_block = static_cast<int>(n.ids.size()) / kBlock;   // the last block grows: written again
        n.ids.assign(ids.begin(), ids.end());
        for (int i = 0; i < more; ++i) n.blocks.push_back(free_.back()), free_.pop_back();
        n.used = clock;
        if (*keep) *keep = &convs_[keep_at];
        return &n;
    }

    // Forgets a conversation whose copy failed.
    void drop(Conv* c) {
        free_.insert(free_.end(), c->blocks.begin(), c->blocks.end());
        convs_.erase(convs_.begin() + (c - convs_.data()));
    }

private:
    std::vector<Conv> convs_;
    std::vector<int> free_;
    int blocks_ = 0;
    int64_t evictions_ = 0;
};

}  // namespace fp4::nh
