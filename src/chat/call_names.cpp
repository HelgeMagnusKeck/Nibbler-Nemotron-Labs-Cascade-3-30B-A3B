// call_names.cpp - CallNames and TokenIndex of call_names.h: a byte trie of the texts "=" + name + ">", and per state
// of it the tokens found by walking the trie and the sorted vocabulary together (a token is allowed when its bytes
// stay on the trie, or reach a name's ">" and go on with anything).
#include "src/chat/call_names.h"

#include <algorithm>
#include <utility>

namespace fp4::chat {

TokenIndex::TokenIndex(const text::Tokenizer& tok) : tok_(&tok) {
    // Cascade-3's vocabulary: the added tokens come first (ids below special_count(); token_bytes gives their text,
    // which a name must never be spelled with), the byte strings after them
    const int32_t first = tok.special_count(), n = tok.vocab_size();
    order_.reserve(static_cast<size_t>(n - first));
    for (int32_t id = first; id < n; ++id)
        if (!tok.token_bytes(id).empty()) order_.push_back(id);
    // char_traits<char> compares as unsigned char, a prefix before its extensions: the order narrow() relies on
    std::sort(order_.begin(), order_.end(), [&](int32_t a, int32_t b) {
        const std::string_view x = tok.token_bytes(a), y = tok.token_bytes(b);
        const int c = x.compare(y);
        return c < 0 || (c == 0 && a < b);
    });
}

void TokenIndex::narrow(int& lo, int& hi, size_t d, uint8_t c) const {
    // inside the range the tokens are ordered by byte d, the one of exactly d bytes (if any) first
    auto key = [&](int i) {
        const std::string_view b = bytes(i);
        return b.size() <= d ? -1 : static_cast<int>(static_cast<uint8_t>(b[d]));
    };
    int a = lo, z = hi;
    while (a < z) {   // first with key >= c
        const int m = a + (z - a) / 2;
        if (key(m) < c) a = m + 1;
        else z = m;
    }
    const int nlo = a;
    z = hi;
    while (a < z) {   // first with key > c
        const int m = a + (z - a) / 2;
        if (key(m) <= c) a = m + 1;
        else z = m;
    }
    lo = nlo, hi = a;
}

namespace {

struct Trie {
    struct Node {
        std::vector<std::pair<uint8_t, int>> kids;   // ascending byte
        bool end = false;                            // a whole text "=" + name + ">" ends here (a leaf: no name has '>')
    };
    std::vector<Node> nodes{Node{}};

    void add(std::string_view s) {
        int q = 0;
        for (const char ch : s) {
            const auto c = static_cast<uint8_t>(ch);
            auto& k = nodes[static_cast<size_t>(q)].kids;
            auto it = std::lower_bound(k.begin(), k.end(), c, [](const auto& p, uint8_t v) { return p.first < v; });
            if (it == k.end() || it->first != c) {
                const int nq = static_cast<int>(nodes.size());
                it = k.insert(it, {c, nq});
                nodes.emplace_back();   // invalidates k: q's node is looked up again below
                q = nq;
            } else {
                q = it->second;
            }
        }
        nodes[static_cast<size_t>(q)].end = true;
    }
};

struct Pick {
    int32_t id, next;
    int rank;   // the cap's order: 0 inside the names, 1 ending at a name's ">", 2 + length past it
};

// The tokens allowed at trie node `q` reached `d` bytes below the state's node, whose bytes so far are the prefix of
// every token in index order [lo, hi).
void walk(const Trie& t, const TokenIndex& index, const std::vector<int>& state_of, int q, size_t d, int lo, int hi,
          std::vector<Pick>& out) {
    for (const auto& [c, q2] : t.nodes[static_cast<size_t>(q)].kids) {
        int a = lo, z = hi;
        index.narrow(a, z, d, c);
        if (a == z) continue;   // no token goes on with these bytes: nor with any longer ones
        const size_t d2 = d + 1;
        const bool end = t.nodes[static_cast<size_t>(q2)].end;
        int from = a;
        if (index.bytes(a).size() == d2) {   // a token of exactly these bytes
            out.push_back({index.id(a), end ? CallNames::kDone : state_of[static_cast<size_t>(q2)], end ? 1 : 0});
            from = a + 1;
        }
        if (end) {   // the name is complete: every token that goes on past its ">" is allowed too
            for (int i = from; i < z; ++i)
                out.push_back({index.id(i), CallNames::kDone, 2 + static_cast<int>(index.bytes(i).size() - d2)});
        } else {
            walk(t, index, state_of, q2, d2, a, z, out);
        }
    }
}

}  // namespace

bool CallNames::build(const TokenIndex& index, std::span<const std::string_view> names) {
    first_.clear(), ids_.clear(), next_.clear(), names_.clear();
    largest_ = 0;
    Trie trie;
    for (const std::string_view n : names) {
        if (n.empty() || n.find_first_of(">\r\n") != std::string_view::npos) continue;
        if (std::find(names_.begin(), names_.end(), n) != names_.end()) continue;
        names_.emplace_back(n);
        trie.add("=" + std::string(n) + ">");
    }
    if (names_.empty()) return false;
    // the states: every trie node that does not end a name, in creation order (the root, nothing written, is 0)
    std::vector<int> state_of(trie.nodes.size(), kDead);
    int states = 0;
    for (size_t q = 0; q < trie.nodes.size(); ++q)
        if (!trie.nodes[q].end) state_of[q] = states++;
    first_.reserve(static_cast<size_t>(states) + 1);
    std::vector<Pick> picks;
    for (size_t q = 0; q < trie.nodes.size(); ++q) {
        if (trie.nodes[q].end) continue;
        picks.clear();
        walk(trie, index, state_of, static_cast<int>(q), 0, 0, index.size(), picks);
        largest_ = std::max(largest_, picks.size());
        if (picks.size() > static_cast<size_t>(kMaxIds)) {   // rare: keep the names reachable, drop long run-on tokens
            std::stable_sort(picks.begin(), picks.end(), [](const Pick& a, const Pick& b) { return a.rank < b.rank; });
            picks.resize(static_cast<size_t>(kMaxIds));
        }
        std::sort(picks.begin(), picks.end(), [](const Pick& a, const Pick& b) { return a.id < b.id; });
        first_.push_back(static_cast<int32_t>(ids_.size()));
        for (const Pick& p : picks) ids_.push_back(p.id), next_.push_back(p.next);
    }
    first_.push_back(static_cast<int32_t>(ids_.size()));
    return true;
}

int32_t CallNames::next(int state, int32_t id) const {
    if (state < 0 || state >= states()) return kDead;
    const auto b = ids_.begin() + first_[static_cast<size_t>(state)], e = ids_.begin() + first_[static_cast<size_t>(state) + 1];
    const auto it = std::lower_bound(b, e, id);
    return it != e && *it == id ? next_[static_cast<size_t>(it - ids_.begin())] : kDead;
}

}  // namespace fp4::chat
