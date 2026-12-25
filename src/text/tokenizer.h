// The Cascade-3 tokenizer: byte-level BPE exactly as the Hugging Face tokenizers library runs the checkpoint's
// tokenizer.json (its Split pattern, ignore_merges, 1,000 added tokens). Load once; then encode and decode from any
// number of threads. Interface and design: src/text/README.md.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace fp4::text {

using TokenId = std::int32_t;

class Tokenizer {
public:
    // Reads <model_dir>/tokenizer.json. False, with the reason in *error, if the file is missing or not as expected
    // (another model type, pattern or pre-tokenizer; merges that do not follow the token ids; a missing byte).
    bool load(std::string_view model_dir, std::string* error);

    // Appends the token ids of `text`. The text of an added token ("<think>", "<|im_end|>") is ordinary text here.
    // Invalid UTF-8: each maximal invalid subpart is read as U+FFFD, as Python's bytes.decode("utf-8", "replace")
    // does. Any byte sequence is accepted.
    void encode(std::string_view text, std::vector<TokenId>& out) const;

    // As encode(), but every occurrence of an added token's text becomes that token (leftmost first, as the
    // reference splits them out before anything else); the text between two of them is encoded as a whole text.
    // This is the reference's encode(text, add_special_tokens=False).
    void encode_with_special(std::string_view text, std::vector<TokenId>& out) const;

    // The leftmost occurrence of an added token's text in text[from..]: its offset, length and id; pos = text.size()
    // and id = -1 when there is none. encode_with_special cuts the text at these.
    struct SpecialMatch {
        std::size_t pos = 0, len = 0;
        TokenId id = -1;
    };
    SpecialMatch find_special(std::string_view text, std::size_t from = 0) const;

    // The id of an added token by its text ("<|im_end|>"), or -1.
    TokenId special_id(std::string_view name) const;
    // Added tokens are ids 0 .. special_count() - 1; all other ids are byte strings.
    bool is_special(TokenId id) const { return id >= 0 && id < special_count_; }

    // The bytes of a base token (not always valid UTF-8 on their own) or the text of an added token. Empty for an id
    // outside the vocabulary.
    std::string_view token_bytes(TokenId id) const {
        if (static_cast<std::uint32_t>(id) >= static_cast<std::uint32_t>(vocab_size_)) return {};
        return {blob_.data() + offset_[id], offset_[id + 1] - offset_[id]};
    }

    // Appends the bytes of all ids (added tokens as their text). False if an id was outside the vocabulary (it adds
    // nothing). The result may be invalid UTF-8 where the ids split a character; Utf8Stream makes text of it.
    bool decode(std::span<const TokenId> ids, std::string& out) const;

    TokenId special_count() const { return special_count_; }   // 1000: ids 0 .. 999 are added tokens
    TokenId vocab_size() const { return vocab_size_; }         // 131072: ids 1000 .. 131071 are byte strings
    std::size_t max_token_bytes() const { return max_len_; }   // longest byte string of a base token

private:
    struct Slot {
        std::uint32_t tag;   // low 32 bits of the hash
        std::uint32_t info;  // id | length << 24; 0 = empty
    };

    TokenId lookup(const std::uint8_t* p, std::size_t n) const;   // base token of exactly these bytes, or -1
    TokenId lookup_hashed(const std::uint8_t* p, std::size_t n, std::uint64_t hash) const;
    void encode_valid(const std::uint8_t* s, std::size_t n, std::vector<TokenId>& out) const;
    void encode_piece(const std::uint8_t* p, std::size_t n, std::vector<TokenId>& out) const;
    void merge_short(const std::uint8_t* p, std::size_t n, std::vector<TokenId>& out) const;
    void merge_long(const std::uint8_t* p, std::size_t n, std::vector<TokenId>& out) const;
    void encode_specials(const std::uint8_t* s, std::size_t n, std::vector<TokenId>& out) const;
    SpecialMatch find_special_raw(const std::uint8_t* s, std::size_t n, std::size_t from) const;

    std::vector<char> blob_;               // bytes of every token, by id (added tokens: their text)
    std::vector<std::uint32_t> offset_;    // vocab_size_ + 1 offsets into blob_
    std::vector<Slot> slots_;              // bytes -> base token, open addressing
    std::uint32_t slot_mask_ = 0;
    std::vector<TokenId> special_slots_;   // text -> added token, open addressing, -1 = empty
    std::uint32_t special_mask_ = 0;
    // second_[o][b]: some added token opens with o ('<' = 0, '[' = 1) followed by byte b; a cheap filter for the scan
    std::uint64_t second_[2][4] = {};
    TokenId byte_rank_[256] = {};
    TokenId special_count_ = 0, vocab_size_ = 0;
    std::size_t max_len_ = 0;              // longest base token in bytes
    std::size_t special_min_ = 0, special_max_ = 0;  // shortest and longest added-token text
};

// Turns a stream of token ids into UTF-8 text pieces: holds back the bytes of a character that is not complete yet,
// and writes U+FFFD for bytes that cannot become a valid character (the same replacements as Python's
// bytes.decode("utf-8", "replace") of all the bytes at once). Everything it appends is valid UTF-8.
class Utf8Stream {
public:
    explicit Utf8Stream(const Tokenizer& tokenizer) : tok_(&tokenizer) {}
    // Appends what token `id` completes (added tokens as their text; an id outside the vocabulary adds nothing).
    void push(TokenId id, std::string& out) { push_bytes(tok_->token_bytes(id), out); }
    void push_bytes(std::string_view bytes, std::string& out);
    // End of the stream: an unfinished character becomes U+FFFD.
    void finish(std::string& out);
    std::size_t pending() const { return pending_len_; }   // bytes held back (0 to 3)

private:
    const Tokenizer* tok_;
    std::uint8_t pending_[4] = {};
    std::size_t pending_len_ = 0;
};

}  // namespace fp4::text
