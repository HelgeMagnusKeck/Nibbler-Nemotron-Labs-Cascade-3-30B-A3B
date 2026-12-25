// gbnf_vocab.cpp - the vocabulary trie (gbnf_vocab.h) and its process-wide cache, keyed by a fingerprint of the
// sorted vocabulary rather than an address, so that a TokenIndex rebuilt elsewhere finds the same trie.
#include "src/grammar/gbnf_vocab.h"

#include <algorithm>
#include <mutex>
#include <string_view>
#include <utility>

namespace fp4::grammar::gbnf {

namespace {

uint64_t fingerprint(const chat::TokenIndex& index) {
    uint64_t h = 1469598103934665603ull ^ static_cast<uint64_t>(index.size());
    for (int i = 0; i < index.size(); ++i) {
        const std::string_view b = index.bytes(i);
        uint64_t x = static_cast<uint32_t>(index.id(i)) | static_cast<uint64_t>(b.size()) << 32;
        if (!b.empty()) x ^= static_cast<uint64_t>(static_cast<uint8_t>(b.front())) << 48 ^ static_cast<uint64_t>(static_cast<uint8_t>(b.back())) << 56;
        h = (h ^ x) * 1099511628211ull;
    }
    return h ^ static_cast<uint64_t>(index.tokenizer().vocab_size()) << 40;
}

std::shared_ptr<const VocabTrie> build(const chat::TokenIndex& index) {
    auto t = std::make_shared<VocabTrie>();
    t->base_tokens = index.tokenizer().vocab_size();   // Cascade fork: only reached without added tokens (gbnf.cpp)
    t->vocab = index.tokenizer().vocab_size();
    const size_t guess = 650000;
    t->byte.reserve(guess), t->depth.reserve(guess), t->end.reserve(guess), t->id.reserve(guess);
    std::vector<uint32_t> open;   // the nodes on the path to the current one, by depth
    std::string_view prev;
    for (int i = 0; i < index.size(); ++i) {
        const std::string_view b = index.bytes(i);
        if (b.empty() || b.size() > 255) continue;   // depth is a byte; Qwen4's longest token has 128
        size_t l = 0;
        const size_t lim = std::min(b.size(), prev.size());
        while (l < lim && b[l] == prev[l]) ++l;
        if (l == b.size()) continue;   // the same bytes twice (tiktoken has none): the first id stands for them
        while (open.size() > l) {
            t->end[open.back()] = static_cast<uint32_t>(t->byte.size());
            open.pop_back();
        }
        for (size_t d = l; d < b.size(); ++d) {
            open.push_back(static_cast<uint32_t>(t->byte.size()));
            t->byte.push_back(static_cast<uint8_t>(b[d]));
            t->depth.push_back(static_cast<uint8_t>(d + 1));
            t->end.push_back(0);
            t->id.push_back(d + 1 == b.size() ? index.id(i) : -1);
        }
        ++t->tokens;
        t->max_len = std::max(t->max_len, b.size());
        prev = b;
    }
    while (!open.empty()) {
        t->end[open.back()] = static_cast<uint32_t>(t->byte.size());
        open.pop_back();
    }
    for (uint32_t i = 0; i < t->byte.size(); i = t->end[i]) t->first_nodes[t->byte[i]] = t->end[i] - i;
    return t;
}

}  // namespace

std::shared_ptr<const VocabTrie> vocab_trie(const chat::TokenIndex& index) {
    static std::mutex mu;
    static std::vector<std::pair<uint64_t, std::shared_ptr<const VocabTrie>>> cache;
    const uint64_t key = fingerprint(index);
    std::lock_guard<std::mutex> lock(mu);
    for (const auto& [k, t] : cache)
        if (k == key) return t;
    cache.emplace_back(key, build(index));
    return cache.back().second;
}

}  // namespace fp4::grammar::gbnf
