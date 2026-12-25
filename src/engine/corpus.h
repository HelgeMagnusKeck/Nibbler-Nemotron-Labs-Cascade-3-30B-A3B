// corpus.h - the cross-request copy corpus (docs/LEVERS.md lever 12, src/engine/README.md "Copy corpus"; an option,
// off by default: --copy-corpus <MiB>): a ring of the tokens earlier requests read new (the prompt past the cached
// part) and wrote, with an index of 6-token keys, from which a later request's lookup drafts copy what an earlier one
// wrote: a retry, a file a subagent wrote, a file written again in a new conversation. A request whose text matches
// another's is faster, so it is a timing side channel between users; requests with a cache_salt neither add to nor
// read from it. One thread (the batch's) adds and reads.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace fp4::engine {

class CopyCorpus {
public:
    static constexpr int kKey = 6;          // tokens per key: a match is at least this long (shorter keys find the
                                            // corpus's common code n-grams, whose continuations are rarely the text)
    static constexpr int kTries = 16;       // places looked at per lookup, newest first
    static constexpr int kMaxMatch = 64;    // match lengths are counted up to this (as PromptLookup's)
    static constexpr int kBytesPerToken = 16;   // ring 4, chain 4, two key slots of 4

    // bytes: memory for the ring and its index together (16 bytes a token); the ring holds the largest power of two of
    // tokens that fits, at least 2^12, at most 2^28.
    explicit CopyCorpus(int64_t bytes);
    int64_t capacity() const { return static_cast<int64_t>(mask_) + 1; }
    int64_t memory() const;
    // One piece (a request's new prompt tokens and reply): a match or a proposal never runs across a piece's ends. The
    // oldest pieces are overwritten.
    void add(std::span<const int32_t> tokens);
    // The longest suffix of seq (kKey .. kMaxMatch tokens) that ends at a place in the corpus (the newest on ties, among
    // the newest kTries places with its key), and up to max tokens that followed it there (to the piece's end) in *out
    // (replaced). Returns the match length, 0 when none (out is then empty). Allocates nothing once out has room.
    int find(std::span<const int32_t> seq, int max, std::vector<int32_t>* out) const;
    int64_t added() const { return added_; }   // tokens added since the start

private:
    uint32_t key(const int32_t* t) const;   // the bucket of the kKey tokens t[0 .. kKey)
    bool live(uint32_t p) const { return total_ - p - 1u <= mask_; }   // position p is still in the ring

    uint32_t mask_ = 0;          // capacity - 1
    uint32_t bucket_mask_ = 0;   // buckets - 1 (2 x capacity)
    uint32_t total_ = 0;         // the next position (positions count modulo 2^32; the ring slot is p & mask_)
    std::vector<int32_t> ring_;
    std::vector<uint32_t> chain_;   // per slot: the previous position whose key fell into the same bucket
    std::vector<uint32_t> head_;    // per bucket: the newest position whose key ends there
    int64_t added_ = 0;
};

}  // namespace fp4::engine
