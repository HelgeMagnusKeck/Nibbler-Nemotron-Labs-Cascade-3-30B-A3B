// Loading Cascade-3's tokenizer.json (vocabulary, added tokens, and the checks that the rank-based merge in bpe.cpp
// gives what its merges list gives), the encode variants with and without added tokens, decoding and the UTF-8
// stream. The pre-split scanner is split.h, the merging bpe.cpp.
#include "src/text/tokenizer.h"

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <utility>

#include "src/text/hash.h"
#include "src/text/split.h"
#include "src/text/utf8.h"

namespace fp4::text {

namespace {

// The only pre-split pattern split.h implements; another tokenizer.json is refused rather than misread.
constexpr std::string_view kPattern =
    R"re([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|)re"
    R"re([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|)re"
    R"re(\s*[\r\n]+|\s+(?!\S)|\s+)re";

// bpe.cpp packs (rank, left id, offset) into one 64-bit heap key: ids must fit in 17 bits.
constexpr TokenId kMaxVocab = TokenId{1} << 17;

#ifdef _WIN32
bool read_file(const std::string& path, std::vector<char>& out, std::string* error) {
    const int wn = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.data(), static_cast<int>(path.size()), nullptr, 0);
    std::wstring wpath(static_cast<std::size_t>(wn > 0 ? wn : 0), L'\0');
    if (wn <= 0 || MultiByteToWideChar(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), wpath.data(), wn) != wn) {
        *error = "bad path " + path;
        return false;
    }
    HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        *error = "cannot open " + path;
        return false;
    }
    LARGE_INTEGER size{};
    bool ok = GetFileSizeEx(h, &size) && size.QuadPart >= 0 && size.QuadPart < (1ll << 30);
    if (ok) {
        out.resize(static_cast<std::size_t>(size.QuadPart));
        DWORD got = 0;
        ok = ReadFile(h, out.data(), static_cast<DWORD>(out.size()), &got, nullptr) && got == out.size();
    }
    CloseHandle(h);
    if (!ok) *error = "cannot read " + path;
    return ok;
}
#else
// Linux: the path is bytes as they are (no "bad path"); open, the size from fstat, read until all of it is there.
bool read_file(const std::string& path, std::vector<char>& out, std::string* error) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        *error = "cannot open " + path;
        return false;
    }
    struct stat st{};
    bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0 && st.st_size < (1ll << 30);
    if (ok) {
        out.resize(static_cast<std::size_t>(st.st_size));
        std::size_t got = 0;
        while (got < out.size()) {  // read may return less than asked for, or stop for a signal
            const ssize_t n = read(fd, out.data() + got, out.size() - got);
            if (n > 0) got += static_cast<std::size_t>(n);
            else if (n == 0 || errno != EINTR) break;
        }
        ok = got == out.size();
    }
    close(fd);
    if (!ok) *error = "cannot read " + path;
    return ok;
}
#endif

// A small JSON value for the parts of tokenizer.json that are checked field by field (pre-tokenizer, added tokens,
// the model's settings). The vocabulary and the merges are streamed instead: they are most of the file.
struct Node {
    enum class Kind : std::uint8_t { null, boolean, number, string, array, object };
    Kind kind = Kind::null;
    bool b = false;
    std::string s;   // a string's text, or a number's text
    std::vector<Node> items;
    std::vector<std::pair<std::string, Node>> members;

    const Node& operator[](std::string_view key) const {
        for (auto it = members.rbegin(); it != members.rend(); ++it)   // a repeated key: the last one counts
            if (it->first == key) return it->second;
        return null_node();
    }
    const Node& operator[](std::size_t i) const { return i < items.size() ? items[i] : null_node(); }
    bool is_null() const { return kind == Kind::null; }
    bool truthy_bool() const { return kind == Kind::boolean && b; }
    std::string_view str() const { return kind == Kind::string ? std::string_view(s) : std::string_view(); }
    bool int64(std::int64_t& v) const {   // an integer number without fraction or exponent
        if (kind != Kind::number || s.empty() || s.size() > 18) return false;
        std::size_t i = s[0] == '-';
        if (i == s.size()) return false;
        v = 0;
        for (; i < s.size(); ++i) {
            if (s[i] < '0' || s[i] > '9') return false;
            v = v * 10 + (s[i] - '0');
        }
        if (s[0] == '-') v = -v;
        return true;
    }
    static const Node& null_node() {
        static const Node n;
        return n;
    }
};

// Strict enough JSON for a machine-written file: strings with all escapes, numbers kept as text, depth bounded.
class Reader {
public:
    Reader(const char* p, const char* end) : p_(p), end_(end) {}

    void ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }
    bool eat(char c) {
        ws();
        if (p_ < end_ && *p_ == c) {
            ++p_;
            return true;
        }
        return false;
    }
    bool peek(char c) {
        ws();
        return p_ < end_ && *p_ == c;
    }
    std::size_t offset(const char* base) const { return static_cast<std::size_t>(p_ - base); }

    bool string(std::string& out) {
        out.clear();
        if (!eat('"')) return false;
        for (;;) {
            const char* run = p_;
            while (p_ < end_ && *p_ != '"' && *p_ != '\\' && static_cast<unsigned char>(*p_) >= 0x20) ++p_;
            out.append(run, static_cast<std::size_t>(p_ - run));
            if (p_ >= end_ || static_cast<unsigned char>(*p_) < 0x20) return false;
            if (*p_++ == '"') return true;
            if (p_ >= end_) return false;
            const char e = *p_++;
            switch (e) {
                case '"': case '\\': case '/': out.push_back(e); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    std::uint32_t cp;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp < 0xDC00) {
                        std::uint32_t lo;
                        if (end_ - p_ < 2 || p_[0] != '\\' || p_[1] != 'u') return false;
                        p_ += 2;
                        if (!hex4(lo) || lo < 0xDC00 || lo > 0xDFFF) return false;
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp < 0xE000) {
                        return false;
                    }
                    append_utf8(cp, out);
                    break;
                }
                default: return false;
            }
        }
    }

    bool integer(std::int64_t& v) {
        ws();
        const bool neg = p_ < end_ && *p_ == '-';
        if (neg) ++p_;
        const char* d = p_;
        v = 0;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9' && p_ - d < 18) v = v * 10 + (*p_++ - '0');
        if (p_ == d || (p_ < end_ && (*p_ == '.' || *p_ == 'e' || *p_ == 'E' || (*p_ >= '0' && *p_ <= '9'))))
            return false;
        if (neg) v = -v;
        return true;
    }

    bool value(Node& out, int depth) {
        if (depth > 64) return false;
        ws();
        if (p_ >= end_) return false;
        out = Node();
        switch (*p_) {
            case '"':
                out.kind = Node::Kind::string;
                return string(out.s);
            case '{': {
                ++p_;
                out.kind = Node::Kind::object;
                if (eat('}')) return true;
                std::string key;
                do {
                    if (!string(key) || !eat(':')) return false;
                    out.members.emplace_back(std::move(key), Node());
                    if (!value(out.members.back().second, depth + 1)) return false;
                } while (eat(','));
                return eat('}');
            }
            case '[':
                ++p_;
                out.kind = Node::Kind::array;
                if (eat(']')) return true;
                do {
                    out.items.emplace_back();
                    if (!value(out.items.back(), depth + 1)) return false;
                } while (eat(','));
                return eat(']');
            case 't': return literal("true", out, Node::Kind::boolean, true);
            case 'f': return literal("false", out, Node::Kind::boolean, false);
            case 'n': return literal("null", out, Node::Kind::null, false);
            default: {
                const char* s = p_;
                while (p_ < end_ && std::strchr("+-.0123456789eE", *p_) != nullptr && *p_ != '\0') ++p_;
                if (p_ == s) return false;
                out.kind = Node::Kind::number;
                out.s.assign(s, static_cast<std::size_t>(p_ - s));
                return true;
            }
        }
    }

private:
    bool literal(std::string_view word, Node& out, Node::Kind kind, bool b) {
        if (static_cast<std::size_t>(end_ - p_) < word.size() || std::string_view(p_, word.size()) != word) return false;
        p_ += word.size();
        out.kind = kind;
        out.b = b;
        return true;
    }
    bool hex4(std::uint32_t& v) {
        if (end_ - p_ < 4) return false;
        v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<std::uint32_t>(c - 'A' + 10);
            else return false;
        }
        return true;
    }
    static void append_utf8(std::uint32_t cp, std::string& out) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | cp >> 6));
            out.push_back(static_cast<char>(0x80 | (cp & 63)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | cp >> 12));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 63)));
            out.push_back(static_cast<char>(0x80 | (cp & 63)));
        } else {
            out.push_back(static_cast<char>(0xF0 | cp >> 18));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 63)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 63)));
            out.push_back(static_cast<char>(0x80 | (cp & 63)));
        }
    }

    const char* p_;
    const char* end_;
};

// GPT-2's byte-level alphabet: the vocabulary writes byte b as one character, b itself for the printable bytes
// ! .. ~, U+00A1 .. U+00AC, U+00AE .. U+00FF, and U+0100 + k for the k-th of the other 68 bytes in byte order.
// byte_of maps such a character (below U+0144) back to its byte, -1 for none.
struct ByteLevel {
    std::int16_t byte_of[0x144];
};
constexpr ByteLevel make_byte_level() {
    ByteLevel t{};
    for (int c = 0; c < 0x144; ++c) t.byte_of[c] = -1;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        t.byte_of[printable ? b : 0x100 + extra++] = static_cast<std::int16_t>(b);
    }
    return t;
}
constexpr ByteLevel kByteLevel = make_byte_level();

// A vocabulary string in the byte-level alphabet to its bytes; false if a character is not in the alphabet.
bool level_bytes(std::string_view s, std::string& out) {
    out.clear();
    const auto* p = reinterpret_cast<const std::uint8_t*>(s.data());
    for (std::size_t i = 0; i < s.size();) {
        std::uint32_t cp;
        if (p[i] < 0x80) {
            cp = p[i++];
        } else if ((p[i] & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = (p[i] & 0x1Fu) << 6 | (p[i + 1] & 0x3Fu);
            i += 2;
        } else {
            return false;   // every character of the alphabet is below U+0800
        }
        if (cp >= 0x144 || kByteLevel.byte_of[cp] < 0) return false;
        out.push_back(static_cast<char>(kByteLevel.byte_of[cp]));
    }
    return true;
}

bool fail(std::string* error, std::string why) {
    *error = "tokenizer.json: " + std::move(why);
    return false;
}

// What load() reads from tokenizer.json: the vocabulary and the merges as text in two arenas, the rest as nodes.
struct Parsed {
    Node added, normalizer, pre, model;          // model: its members other than vocab and merges
    std::string vocab_text;                      // every vocabulary key, one after another
    std::vector<std::pair<std::uint32_t, std::uint32_t>> vocab_at;   // by id: (offset, length) in vocab_text
    std::vector<bool> vocab_seen;
    std::size_t vocab_count = 0;
    bool vocab_bad = false;
    std::string merge_text;                      // both strings of every merge
    std::vector<std::uint32_t> merge_at;         // per merge: start of a, start of b, end of b (3 per merge)
};

bool parse_model(Reader& r, Parsed& out) {
    if (!r.eat('{')) return false;
    out.model.kind = Node::Kind::object;
    if (r.eat('}')) return true;
    std::string key, a, b;
    do {
        if (!r.string(key) || !r.eat(':')) return false;
        if (key == "vocab") {   // {"token": id, ...}
            if (!r.eat('{')) return false;
            if (r.eat('}')) continue;
            do {
                std::int64_t id;
                if (!r.string(a) || !r.eat(':') || !r.integer(id)) return false;
                if (id < 0 || id >= kMaxVocab) {
                    out.vocab_bad = true;
                    continue;
                }
                if (out.vocab_at.size() <= static_cast<std::size_t>(id)) {
                    out.vocab_at.resize(static_cast<std::size_t>(id) + 1, {0, 0});
                    out.vocab_seen.resize(static_cast<std::size_t>(id) + 1, false);
                }
                if (out.vocab_seen[static_cast<std::size_t>(id)]) out.vocab_bad = true;
                out.vocab_seen[static_cast<std::size_t>(id)] = true;
                out.vocab_at[static_cast<std::size_t>(id)] = {static_cast<std::uint32_t>(out.vocab_text.size()),
                                                              static_cast<std::uint32_t>(a.size())};
                out.vocab_text += a;
                ++out.vocab_count;
            } while (r.eat(','));
            if (!r.eat('}')) return false;
        } else if (key == "merges") {   // [["a", "b"], ...] or ["a b", ...]
            if (!r.eat('[')) return false;
            if (r.eat(']')) continue;
            do {
                if (r.eat('[')) {
                    if (!r.string(a) || !r.eat(',') || !r.string(b) || !r.eat(']')) return false;
                } else {
                    if (!r.string(a)) return false;
                    const std::size_t sp = a.find(' ');
                    if (sp == std::string::npos) return false;
                    b.assign(a, sp + 1);
                    a.resize(sp);
                }
                out.merge_at.push_back(static_cast<std::uint32_t>(out.merge_text.size()));
                out.merge_text += a;
                out.merge_at.push_back(static_cast<std::uint32_t>(out.merge_text.size()));
                out.merge_text += b;
                out.merge_at.push_back(static_cast<std::uint32_t>(out.merge_text.size()));
            } while (r.eat(','));
            if (!r.eat(']')) return false;
        } else {
            out.model.members.emplace_back(key, Node());
            if (!r.value(out.model.members.back().second, 1)) return false;
        }
    } while (r.eat(','));
    return r.eat('}');
}

bool parse_file(const std::vector<char>& file, Parsed& out, std::string* error) {
    Reader r(file.data(), file.data() + file.size());
    std::string key;
    Node skipped;
    bool ok = r.eat('{');
    if (ok && !r.eat('}')) {
        do {
            ok = r.string(key) && r.eat(':');
            if (!ok) break;
            if (key == "added_tokens") ok = r.value(out.added, 0);
            else if (key == "normalizer") ok = r.value(out.normalizer, 0);
            else if (key == "pre_tokenizer") ok = r.value(out.pre, 0);
            else if (key == "model") ok = parse_model(r, out);
            else ok = r.value(skipped, 0);
        } while (ok && r.eat(','));
        ok = ok && r.eat('}');
    }
    r.ws();
    if (!ok) return fail(error, "bad JSON near byte " + std::to_string(r.offset(file.data())));
    return true;
}

}  // namespace

bool Tokenizer::load(std::string_view model_dir, std::string* error) {
    std::string dummy;
    if (error == nullptr) error = &dummy;
    std::string dir(model_dir);
    if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir.push_back('/');

    std::vector<char> file;
    if (!read_file(dir + "tokenizer.json", file, error)) return false;
    Parsed j;
    if (!parse_file(file, j, error)) return false;
    file = {};

    // What split.h and bpe.cpp implement, and nothing else: a byte-level BPE with ignore_merges, no normalizer, the
    // one pattern, ByteLevel without prefix space and without its own regex.
    const Node& model = j.model;
    if (model["type"].str() != "BPE") return fail(error, "model.type is not BPE");
    if (!model["ignore_merges"].truthy_bool()) return fail(error, "model.ignore_merges is not true");
    if (model["byte_fallback"].truthy_bool() || !model["dropout"].is_null() ||
        !model["continuing_subword_prefix"].str().empty() || !model["end_of_word_suffix"].str().empty())
        return fail(error, "the model has byte_fallback, dropout, a subword prefix or a word suffix");
    if (!j.normalizer.is_null()) return fail(error, "a normalizer is set");
    const Node& split = j.pre["pretokenizers"][0];
    const Node& level = j.pre["pretokenizers"][1];
    if (j.pre["type"].str() != "Sequence" || j.pre["pretokenizers"].items.size() != 2 ||
        split["type"].str() != "Split" || split["pattern"]["Regex"].str() != kPattern ||
        split["behavior"].str() != "Isolated" || split["invert"].truthy_bool() || level["type"].str() != "ByteLevel" ||
        level["add_prefix_space"].truthy_bool() || level["use_regex"].truthy_bool())
        return fail(error, "the pre-tokenizer is not Split(Cascade-3's pattern) + ByteLevel(no prefix space, no regex)");

    // vocabulary: every id 0 .. V-1 once
    const auto V = static_cast<TokenId>(j.vocab_at.size());
    if (j.vocab_bad || V == 0 || static_cast<std::size_t>(V) != j.vocab_count)
        return fail(error, "vocabulary ids are not 0 .. N-1 each once (at most 131072)");
    const auto name = [&](TokenId id) {
        const auto [at, len] = j.vocab_at[static_cast<std::size_t>(id)];
        return std::string_view(j.vocab_text).substr(at, len);
    };

    // added tokens: ids 0 .. K-1, matched as they are (no word boundary, no stripping)
    const auto K = static_cast<TokenId>(j.added.items.size());
    std::vector<bool> is_added(static_cast<std::size_t>(V), false);
    for (const Node& a : j.added.items) {
        std::int64_t id = -1;
        if (!a["id"].int64(id) || id < 0 || id >= K || id >= V || is_added[static_cast<std::size_t>(id)])
            return fail(error, "added tokens are not ids 0 .. " + std::to_string(K - 1));
        is_added[static_cast<std::size_t>(id)] = true;
        if (a["content"].str() != name(static_cast<TokenId>(id)))
            return fail(error, "added token " + std::to_string(id) + " differs from its vocabulary entry");
        if (a["single_word"].truthy_bool() || a["lstrip"].truthy_bool() || a["rstrip"].truthy_bool())
            return fail(error, "added token " + std::to_string(id) + " is single_word, lstrip or rstrip");
    }

    // bytes of every token by id: added tokens as their text, the others through the byte-level alphabet
    std::vector<char> blob;
    blob.reserve(j.vocab_text.size());
    std::vector<std::uint32_t> offset;
    offset.reserve(static_cast<std::size_t>(V) + 1);
    offset.push_back(0);
    std::string bytes;
    std::size_t max_len = 0;
    for (TokenId id = 0; id < V; ++id) {
        const std::string_view s = name(id);
        if (id < K) {
            blob.insert(blob.end(), s.begin(), s.end());
        } else {
            if (!level_bytes(s, bytes) || bytes.empty() || bytes.size() > 255)
                return fail(error, "token " + std::to_string(id) + " is not a byte-level string");
            blob.insert(blob.end(), bytes.begin(), bytes.end());
            max_len = std::max(max_len, bytes.size());
        }
        offset.push_back(static_cast<std::uint32_t>(blob.size()));
    }

    // bytes -> base token: open addressing at load factor below one half; the slot of a later token is prefetched
    // (the table is larger than the caches)
    std::uint32_t size = 1;
    while (size < 2u * static_cast<std::uint32_t>(V)) size <<= 1;
    std::vector<Slot> slots(size, Slot{0, 0});
    const std::uint32_t mask = size - 1;
    std::vector<std::uint64_t> hashes(static_cast<std::size_t>(V));
    for (TokenId id = K; id < V; ++id)
        hashes[id] = detail::hash_bytes(reinterpret_cast<const std::uint8_t*>(blob.data() + offset[id]),
                                        offset[id + 1] - offset[id]);
    constexpr TokenId kAhead = 16;
    for (TokenId id = K; id < V; ++id) {
#if defined(_M_ARM64)
        if (id + kAhead < V) __prefetch(&slots[static_cast<std::uint32_t>(hashes[id + kAhead] >> 32) & mask]);
#elif defined(_MSC_VER)
        if (id + kAhead < V)
            _mm_prefetch(reinterpret_cast<const char*>(&slots[static_cast<std::uint32_t>(hashes[id + kAhead] >> 32) & mask]),
                         _MM_HINT_T0);
#else
        if (id + kAhead < V) __builtin_prefetch(&slots[static_cast<std::uint32_t>(hashes[id + kAhead] >> 32) & mask]);
#endif
        const auto* b = reinterpret_cast<const std::uint8_t*>(blob.data() + offset[id]);
        const std::size_t n = offset[id + 1] - offset[id];
        const std::uint64_t h = hashes[id];
        const auto tag = static_cast<std::uint32_t>(h);
        for (std::uint32_t i = static_cast<std::uint32_t>(h >> 32) & mask;; i = (i + 1) & mask) {
            Slot& s = slots[i];
            if (s.info == 0) {
                s = {tag, static_cast<std::uint32_t>(id) | static_cast<std::uint32_t>(n) << 24};
                break;
            }
            if (s.tag == tag && (s.info >> 24) == n &&
                std::memcmp(blob.data() + offset[s.info & 0xFFFFFF], b, n) == 0)
                return fail(error, "token " + std::to_string(id) + " repeats token " + std::to_string(s.info & 0xFFFFFF));
        }
    }

    vocab_size_ = 0;   // not usable until everything below holds
    blob_ = std::move(blob);
    offset_ = std::move(offset);
    slots_ = std::move(slots);
    slot_mask_ = mask;
    max_len_ = max_len;
    for (int b = 0; b < 256; ++b) {
        const auto byte = static_cast<std::uint8_t>(b);
        byte_rank_[b] = lookup(&byte, 1);
        if (byte_rank_[b] < 0) return fail(error, "byte " + std::to_string(b) + " is not a token");
    }

    // bpe.cpp joins two parts when their joined bytes are a base token: the token with the lowest id first, ties by
    // the lower id of the left part, then the leftmost. That is the reference's merge exactly when the merges list
    // holds every split of every token into two tokens, ordered by (result, left, right) id. Checked here.
    std::string left, right;
    std::uint64_t last = 0;
    const std::size_t listed = j.merge_at.size() / 3;
    for (std::size_t m = 0; m < listed; ++m) {
        const std::string_view all(j.merge_text);
        const std::uint32_t a = j.merge_at[3 * m], b = j.merge_at[3 * m + 1], e = j.merge_at[3 * m + 2];
        if (!level_bytes(all.substr(a, b - a), left) || !level_bytes(all.substr(b, e - b), right) || left.empty() ||
            right.empty())
            return fail(error, "merge " + std::to_string(m) + " is not two byte-level strings");
        const TokenId l = lookup(reinterpret_cast<const std::uint8_t*>(left.data()), left.size());
        const TokenId r = lookup(reinterpret_cast<const std::uint8_t*>(right.data()), right.size());
        left += right;
        const TokenId t = left.size() <= max_len ? lookup(reinterpret_cast<const std::uint8_t*>(left.data()), left.size()) : -1;
        if (l < 0 || r < 0 || t < 0) return fail(error, "merge " + std::to_string(m) + " joins or makes no token");
        const std::uint64_t key = static_cast<std::uint64_t>(t) << 40 | static_cast<std::uint64_t>(l) << 20 |
                                  static_cast<std::uint64_t>(r);
        if (key <= last) return fail(error, "merge " + std::to_string(m) + " is out of (result, left, right) id order");
        last = key;
    }
    std::size_t splits = 0;
    for (TokenId id = K; id < V; ++id) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(blob_.data() + offset_[id]);
        const std::size_t n = offset_[id + 1] - offset_[id];
        for (std::size_t k = 1; k < n; ++k) splits += lookup(p, k) >= 0 && lookup(p + k, n - k) >= 0;
    }
    if (splits != listed)
        return fail(error, std::to_string(listed) + " merges, but " + std::to_string(splits) +
                               " splits of tokens into two tokens");

    // added tokens: each is '<' ... '>' or '[' ... ']' with that closing character only at its end, so at any place
    // at most one can start (the text up to the first closing character): leftmost-longest is leftmost-first
    std::uint32_t ssize = 1;
    while (ssize < 4u * static_cast<std::uint32_t>(std::max<TokenId>(K, 1))) ssize <<= 1;
    std::vector<TokenId> special_slots(ssize, -1);
    std::size_t smin = SIZE_MAX, smax = 0;
    std::uint64_t second[2][4] = {};
    for (TokenId k = 0; k < K; ++k) {
        const std::string_view s(blob_.data() + offset_[k], offset_[k + 1] - offset_[k]);
        const char close = !s.empty() && s.front() == '<' ? '>' : !s.empty() && s.front() == '[' ? ']' : 0;
        if (close == 0 || s.size() < 3 || s.size() > 64 || s.find(close) != s.size() - 1)
            return fail(error, "added token " + std::to_string(k) + " is not <...> or [...] with one closing character");
        const int o = s.front() == '[';
        const auto b1 = static_cast<std::uint8_t>(s[1]);
        second[o][b1 >> 6] |= std::uint64_t{1} << (b1 & 63);
        smin = std::min(smin, s.size());
        smax = std::max(smax, s.size());
        const std::uint64_t h = detail::hash_bytes(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
        for (std::uint32_t i = static_cast<std::uint32_t>(h) & (ssize - 1);; i = (i + 1) & (ssize - 1)) {
            if (special_slots[i] < 0) {
                special_slots[i] = k;
                break;
            }
            const TokenId o2 = special_slots[i];
            if (std::string_view(blob_.data() + offset_[o2], offset_[o2 + 1] - offset_[o2]) == s)
                return fail(error, "two added tokens are " + std::string(s));
        }
    }
    special_slots_ = std::move(special_slots);
    special_mask_ = ssize - 1;
    std::memcpy(second_, second, sizeof second_);
    special_min_ = K > 0 ? smin : 0;
    special_max_ = smax;
    special_count_ = K;
    vocab_size_ = V;
    return true;
}

TokenId Tokenizer::special_id(std::string_view name) const {
    if (special_slots_.empty() || name.size() < special_min_ || name.size() > special_max_) return -1;
    const std::uint64_t h = detail::hash_bytes(reinterpret_cast<const std::uint8_t*>(name.data()), name.size());
    for (std::uint32_t i = static_cast<std::uint32_t>(h) & special_mask_;; i = (i + 1) & special_mask_) {
        const TokenId id = special_slots_[i];
        if (id < 0) return -1;
        if (token_bytes(id) == name) return id;
    }
}

void Tokenizer::encode(std::string_view text, std::vector<TokenId>& out) const {
    if (vocab_size_ == 0) return;
    if (utf8_valid(text)) {
        encode_valid(reinterpret_cast<const std::uint8_t*>(text.data()), text.size(), out);
        return;
    }
    std::string clean;
    clean.reserve(text.size() + text.size() / 2);
    utf8_sanitize(text, clean);
    encode_valid(reinterpret_cast<const std::uint8_t*>(clean.data()), clean.size(), out);
}

void Tokenizer::encode_with_special(std::string_view text, std::vector<TokenId>& out) const {
    if (vocab_size_ == 0) return;
    if (utf8_valid(text)) {
        encode_specials(reinterpret_cast<const std::uint8_t*>(text.data()), text.size(), out);
        return;
    }
    // the replacement touches only bytes >= 0x80, so it cannot make or break the (ASCII) text of an added token
    std::string clean;
    clean.reserve(text.size() + text.size() / 2);
    utf8_sanitize(text, clean);
    encode_specials(reinterpret_cast<const std::uint8_t*>(clean.data()), clean.size(), out);
}

Tokenizer::SpecialMatch Tokenizer::find_special(std::string_view text, std::size_t from) const {
    if (vocab_size_ == 0 || from >= text.size()) return {text.size(), 0, -1};
    return find_special_raw(reinterpret_cast<const std::uint8_t*>(text.data()), text.size(), from);
}

// The next '<' and the next '[' are followed apart (two memchr streams); a candidate costs a bit test of its second
// byte, a memchr for the closing character within the longest name, and one hash lookup.
Tokenizer::SpecialMatch Tokenizer::find_special_raw(const std::uint8_t* s, std::size_t n, std::size_t from) const {
    const auto next = [&](std::uint8_t c, std::size_t at) -> std::size_t {
        if (at >= n) return n;
        const void* f = std::memchr(s + at, c, n - at);
        return f == nullptr ? n : static_cast<std::size_t>(static_cast<const std::uint8_t*>(f) - s);
    };
    std::size_t lt = next('<', from), br = next('[', from);
    while (lt < n || br < n) {
        const bool angle = lt < br;
        const std::size_t j = angle ? lt : br;
        const int o = angle ? 0 : 1;
        if (j + 1 < n && (second_[o][s[j + 1] >> 6] >> (s[j + 1] & 63) & 1u)) {
            const std::size_t limit = std::min(n, j + special_max_);
            const void* c = std::memchr(s + j + 1, angle ? '>' : ']', limit - j - 1);
            if (c != nullptr) {
                const std::size_t len = static_cast<std::size_t>(static_cast<const std::uint8_t*>(c) - s) + 1 - j;
                if (len >= special_min_) {
                    const TokenId id = special_id({reinterpret_cast<const char*>(s + j), len});
                    if (id >= 0) return {j, len, id};
                }
            }
        }
        if (angle) lt = next('<', j + 1);
        else br = next('[', j + 1);
    }
    return {n, 0, -1};
}

void Tokenizer::encode_specials(const std::uint8_t* s, std::size_t n, std::vector<TokenId>& out) const {
    std::size_t seg = 0;
    for (;;) {
        const SpecialMatch m = seg < n ? find_special_raw(s, n, seg) : SpecialMatch{n, 0, -1};
        encode_valid(s + seg, m.pos - seg, out);
        if (m.id < 0) return;
        out.push_back(m.id);
        seg = m.pos + m.len;
    }
}

bool Tokenizer::decode(std::span<const TokenId> ids, std::string& out) const {
    bool ok = true;
    for (const TokenId id : ids) {
        if (static_cast<std::uint32_t>(id) >= static_cast<std::uint32_t>(vocab_size_)) {
            ok = false;
            continue;
        }
        out.append(blob_.data() + offset_[id], offset_[id + 1] - offset_[id]);
    }
    return ok;
}

void Utf8Stream::push_bytes(std::string_view bytes, std::string& out) {
    const auto* s = reinterpret_cast<const std::uint8_t*>(bytes.data());
    const std::size_t n = bytes.size();
    std::size_t i = 0;
    // finish the held-back character first: the held bytes are a valid start, so the sequence covers all of them
    while (pending_len_ > 0 && i < n) {
        std::uint8_t tmp[4];
        std::memcpy(tmp, pending_, pending_len_);
        const std::size_t take = std::min<std::size_t>(4 - pending_len_, n - i);
        std::memcpy(tmp + pending_len_, s + i, take);
        std::size_t len;
        const detail::Seq k = detail::utf8_sequence(tmp, pending_len_ + take, &len);
        if (k == detail::Seq::kIncomplete) {
            std::memcpy(pending_ + pending_len_, s + i, take);
            pending_len_ += take;
            return;
        }
        if (k == detail::Seq::kChar) out.append(reinterpret_cast<const char*>(tmp), len);
        else out.append("\xEF\xBF\xBD", 3);
        i += len - pending_len_;
        pending_len_ = 0;
    }
    std::size_t run = i;  // start of bytes that are valid so far and not yet appended
    while (i < n) {
        if (s[i] < 0x80) {
            ++i;
            continue;
        }
        std::size_t len;
        const detail::Seq k = detail::utf8_sequence(s + i, n - i, &len);
        if (k == detail::Seq::kChar) {
            i += len;
            continue;
        }
        out.append(bytes.data() + run, i - run);
        if (k == detail::Seq::kIncomplete) {
            std::memcpy(pending_, s + i, n - i);
            pending_len_ = n - i;
            return;
        }
        out.append("\xEF\xBF\xBD", 3);
        i += len;
        run = i;
    }
    out.append(bytes.data() + run, n - run);
}

void Utf8Stream::finish(std::string& out) {
    if (pending_len_ > 0) out.append("\xEF\xBF\xBD", 3);
    pending_len_ = 0;
}

}  // namespace fp4::text
