// gbnf_vocab.h - the vocabulary's byte tokens as a trie in depth-first order (from chat::TokenIndex's sorted order):
// the mask precomputation walks it once per grammar node, steps each shared prefix once and skips a whole subtree as
// soon as its prefix is dead. Built once per vocabulary and shared by every Program (about 4 MB for Cascade-3's).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "src/chat/call_names.h"

namespace fp4::grammar::gbnf {

struct VocabTrie {
    // Node i: a prefix of depth[i] bytes whose last byte is byte[i]; its subtree ends before node end[i]; id[i] is the
    // token whose bytes are exactly this prefix, or -1.
    std::vector<uint8_t> byte, depth;
    std::vector<uint32_t> end;
    std::vector<int32_t> id;
    int32_t first_byte = 0, vocab = 0;   // the byte tokens are the ids [first_byte, vocab), the added ones come before
    int32_t tokens = 0;      // tokens in the trie
    size_t max_len = 0;
    uint32_t first_nodes[256] = {};   // trie nodes under each first byte: what a walk costs at most when it reads it
    size_t bytes() const { return byte.capacity() * 2 + end.capacity() * 4 + id.capacity() * 4 + sizeof(*this); }
};

// The trie of `index`'s vocabulary: built on first use (about 20 ms), then the same object for any TokenIndex of the
// same vocabulary, from any thread.
std::shared_ptr<const VocabTrie> vocab_trie(const chat::TokenIndex& index);

}  // namespace fp4::grammar::gbnf
