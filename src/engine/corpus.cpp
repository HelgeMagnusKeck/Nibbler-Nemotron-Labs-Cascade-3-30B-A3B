// corpus.cpp - the cross-request copy corpus: a token ring with a chained index of 6-token keys (corpus.h).
#include "src/engine/corpus.h"

#include <algorithm>

namespace fp4::engine {

CopyCorpus::CopyCorpus(int64_t bytes) {
    int bits = 12;
    while (bits < 28 && (int64_t{1} << (bits + 1)) * kBytesPerToken <= bytes) ++bits;
    const uint32_t cap = 1u << bits;
    mask_ = cap - 1;
    bucket_mask_ = 2 * cap - 1;
    ring_.assign(cap, -1);
    chain_.assign(cap, 0);
    head_.assign(static_cast<size_t>(cap) * 2, 0);
    // positions start past the capacity, so the zeros of head_ and chain_ name dead positions
    total_ = cap + kKey;
}

int64_t CopyCorpus::memory() const {
    return static_cast<int64_t>((ring_.size() + chain_.size() + head_.size()) * sizeof(uint32_t));
}

uint32_t CopyCorpus::key(const int32_t* t) const {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < kKey; ++i) {
        h = (h ^ static_cast<uint32_t>(t[i])) * 0xFF51AFD7ED558CCDull;
        h ^= h >> 31;
    }
    return static_cast<uint32_t>(h >> 32) & bucket_mask_;
}

void CopyCorpus::add(std::span<const int32_t> tokens) {
    // a piece larger than half the ring would overwrite its own start: its tail is what a later request copies next
    const size_t half = (static_cast<size_t>(mask_) + 1) / 2;
    if (tokens.size() > half) tokens = tokens.last(half);
    if (tokens.empty()) return;
    ring_[total_ & mask_] = -1;   // the piece's start: never equal to a token, so no match or proposal crosses it
    ++total_;
    for (size_t i = 0; i < tokens.size(); ++i) {
        const uint32_t p = total_++;
        ring_[p & mask_] = tokens[i];
        if (i + 1 >= static_cast<size_t>(kKey)) {   // keys only inside the piece
            const uint32_t b = key(tokens.data() + i + 1 - kKey);
            chain_[p & mask_] = head_[b];
            head_[b] = p;
        }
    }
    added_ += static_cast<int64_t>(tokens.size());
}

int CopyCorpus::find(std::span<const int32_t> seq, int max, std::vector<int32_t>* out) const {
    out->clear();
    const int n = static_cast<int>(seq.size());
    if (n < kKey || max <= 0) return 0;
    const int32_t* s = seq.data();
    uint32_t p = head_[key(s + n - kKey)];
    int best = 0;
    uint32_t best_p = 0, last_age = 0;
    for (int t = 0; t < kTries && live(p); ++t) {
        const uint32_t age = total_ - p;   // 1 .. capacity
        if (age <= last_age) break;        // a chain runs from newer to older places; anything else is a stale slot
        last_age = age;
        int len = 0;   // backwards from p while the places are live (the key's bucket may hold other keys: compared)
        while (len < kMaxMatch && len < n && age + static_cast<uint32_t>(len) <= mask_ + 1u &&
               ring_[(p - static_cast<uint32_t>(len)) & mask_] == s[n - 1 - len])
            ++len;
        // a match must propose something: a next token inside the piece
        if (len >= kKey && len > best && age >= 2 && ring_[(p + 1) & mask_] >= 0) {
            best = len, best_p = p;
            if (len == kMaxMatch) break;
        }
        p = chain_[p & mask_];
    }
    if (best == 0) return 0;
    for (uint32_t q = best_p + 1; q != total_ && static_cast<int>(out->size()) < max; ++q) {
        const int32_t t = ring_[q & mask_];
        if (t < 0) break;
        out->push_back(t);
    }
    return best;
}

}  // namespace fp4::engine
