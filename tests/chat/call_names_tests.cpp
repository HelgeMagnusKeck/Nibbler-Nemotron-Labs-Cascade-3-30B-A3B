// call_names_tests.cpp - CallNames (src/chat/call_names.h), the name constraint of a forced tool call, on the real
// vocabulary: every state's allowed ids against a brute-force scan of all base tokens (sound and complete), the
// tokenizer's own spelling of each name walks through, random walks over the allowed ids always end in an offered
// name, names left out (empty, '>'), names that begin other names, non-ASCII names, and the build time of a large
// tool list.
#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "src/chat/call_names.h"
#include "tests/chat/check.h"

namespace fp4::chat::test {

namespace {

// The text a state stands for: every state is reached from state 0 by the single-byte tokens of its text.
std::vector<std::string> state_texts(const CallNames& cn, const text::Tokenizer& tok) {
    std::vector<std::string> text(static_cast<size_t>(cn.states()));
    std::vector<bool> seen(text.size(), false);
    std::vector<int> todo{0};
    seen[0] = true;
    while (!todo.empty()) {
        const int s = todo.back();
        todo.pop_back();
        for (const int32_t id : cn.allowed(s)) {
            const int32_t nx = cn.next(s, id);
            if (nx < 0 || seen[static_cast<size_t>(nx)]) continue;
            seen[static_cast<size_t>(nx)] = true;
            text[static_cast<size_t>(nx)] = text[static_cast<size_t>(s)] + std::string(tok.token_bytes(id));
            todo.push_back(nx);
        }
    }
    for (size_t s = 1; s < text.size(); ++s)
        if (!seen[s]) text[s] = "\x01unreached";
    return text;
}

// The rule itself: what `t` after `text` comes to (a state's text, kDone, or kDead) for the texts W.
int rule(const std::vector<std::string>& W, const std::string& text, std::string_view t, std::string* after) {
    const std::string s = text + std::string(t);
    bool prefix = false;
    for (const std::string& w : W) {
        if (s.size() >= w.size() && s.compare(0, w.size(), w) == 0 && text.size() < w.size()) return CallNames::kDone;
        if (s.size() < w.size() && w.compare(0, s.size(), s) == 0) prefix = true;
    }
    if (prefix) *after = s;
    return prefix ? 0 : CallNames::kDead;
}

}  // namespace

void test_call_names(const text::Tokenizer& tok) {
    const long long c0 = g_tally.checks, f0 = g_tally.fails;
    double t0 = now_s();
    const TokenIndex index(tok);
    const double index_ms = (now_s() - t0) * 1000;
    const int32_t base0 = tok.special_count(), base_n = tok.vocab_size() - base0;   // Cascade-3: added tokens first
    expect(index.size() > 130000 && index.size() <= base_n, "index holds %d tokens", index.size());

    const std::vector<std::string_view> names = {"zq_lookup_city_weather", "xx_fetch", "read_file", "read", "run_command",
                                                 "gr\xc3\xb6\xc3\x9f" "e_\xc3\xa4", "bad>name", "", "xx_fetch"};
    CallNames cn;
    t0 = now_s();
    const bool built = cn.build(index, names);
    const double build_ms = (now_s() - t0) * 1000;
    expect(built && !cn.empty(), "build");
    expect(cn.names().size() == 6 && cn.names()[0] == "zq_lookup_city_weather" && cn.names()[5] == names[5],
           "names left out: empty, '>', the repeat (%zu kept)", cn.names().size());
    std::vector<std::string> W;
    for (const std::string& n : cn.names()) W.push_back("=" + n + ">");

    // 1. Every state against the rule over the whole vocabulary: the allowed ids are exactly the tokens the rule takes
    // (sound and complete), each with the right next state.
    const std::vector<std::string> text = state_texts(cn, tok);
    long long wrong = 0, missing = 0, total = 0;
    for (int s = 0; s < cn.states(); ++s) {
        const std::span<const int32_t> al = cn.allowed(s);
        expect(std::is_sorted(al.begin(), al.end()) && std::adjacent_find(al.begin(), al.end()) == al.end(),
               "state %d: ids ascending and distinct", s);
        for (int32_t id = base0; id < tok.vocab_size(); ++id) {
            const std::string_view b = tok.token_bytes(id);
            if (b.empty()) continue;
            std::string after;
            const int want = rule(W, text[static_cast<size_t>(s)], b, &after);
            const int32_t got = cn.next(s, id);
            if (want == CallNames::kDead) {
                wrong += got != CallNames::kDead;
                continue;
            }
            ++total;
            if (got == CallNames::kDead) {
                ++missing;
                continue;
            }
            if (want == CallNames::kDone) wrong += got != CallNames::kDone;
            else wrong += got < 0 || text[static_cast<size_t>(got)] != after;
        }
        for (int32_t id = 0; id < base0; ++id) wrong += cn.next(s, id) != CallNames::kDead;   // added tokens never
    }
    expect(wrong == 0 && missing == 0, "%d states against all %d base tokens: %lld allowed, %lld wrong, %lld missing",
           cn.states(), base_n, total, wrong, missing);
    std::printf("  names: %d states, %lld allowed ids, the largest state %zu, state 0 allows %zu\n", cn.states(), total,
                cn.largest(), cn.allowed(0).size());

    // 2. The tokenizer's own spelling of each name (as the model writes it after "<function") walks through and ends
    // exactly at the token that completes ">".
    for (const std::string& n : cn.names()) {
        std::vector<TokenId> ids;
        tok.encode("=" + n + ">\n<parameter=path>", ids);
        int s = 0;
        std::string seen;
        bool ok = true, done = false;
        for (const TokenId id : ids) {
            const int32_t nx = cn.next(s, id);
            seen += std::string(tok.token_bytes(id));
            if (nx == CallNames::kDead) {
                ok = false;
                break;
            }
            if (nx == CallNames::kDone) {
                done = seen.size() >= n.size() + 2 && seen.compare(0, n.size() + 2, "=" + n + ">") == 0;
                break;
            }
            s = nx;
        }
        expect(ok && done, "the tokenizer's spelling of '%s' walks to its end (%zu tokens)", n.c_str(), ids.size());
    }

    // 3. Random walks: any choice among the allowed ids ends in one of the names.
    std::mt19937 rng(20261222);
    int bad_walks = 0;
    std::vector<int> hits(cn.names().size(), 0);
    for (int w = 0; w < 4000; ++w) {
        int s = 0;
        std::string t;
        for (int step = 0; step < 200; ++step) {
            const std::span<const int32_t> al = cn.allowed(s);
            if (al.empty()) {
                ++bad_walks;
                break;
            }
            const int32_t id = al[std::uniform_int_distribution<size_t>(0, al.size() - 1)(rng)];
            t += std::string(tok.token_bytes(id));
            const int32_t nx = cn.next(s, id);
            if (nx == CallNames::kDone) {
                const size_t gt = t.find('>');
                const std::string name = gt == std::string::npos || t.empty() || t[0] != '=' ? "" : t.substr(1, gt - 1);
                const auto it = std::find(cn.names().begin(), cn.names().end(), name);
                if (it == cn.names().end()) ++bad_walks;
                else ++hits[static_cast<size_t>(it - cn.names().begin())];
                break;
            }
            if (nx < 0) {
                ++bad_walks;
                break;
            }
            s = nx;
        }
    }
    bool every = true;
    for (int h : hits) every = every && h > 0;
    expect(bad_walks == 0 && every, "4000 random walks over the allowed ids: %d ended outside the names; every name reached",
           bad_walks);

    // 4. Names that begin other names: after "=read" both ">" (read) and "_" (read_file) may follow; "=x" leads only on
    // to xx_fetch; an end token or a name that was not offered is refused at once.
    {
        std::vector<TokenId> ids;
        tok.encode("=read", ids);
        int s = 0;
        for (const TokenId id : ids) s = s >= 0 ? cn.next(s, id) : s;
        std::vector<TokenId> gt, us;
        tok.encode(">", gt);
        tok.encode("_", us);
        expect(s >= 0 && gt.size() == 1 && us.size() == 1 && cn.next(s, gt[0]) == CallNames::kDone && cn.next(s, us[0]) >= 0,
               "'=read' goes on with '>' (done) and '_' (read_file)");
        std::vector<TokenId> other;
        tok.encode("=write_file>", other);
        expect(cn.next(0, other[0]) == CallNames::kDead || (other.size() > 1 && cn.next(cn.next(0, other[0]), other[1]) == CallNames::kDead),
               "'=write_file' is refused");
        const TokenId im_end = tok.special_id("<|im_end|>"), eos = tok.special_id("</s>");
        expect(im_end >= 0 && eos >= 0 && cn.next(0, im_end) == CallNames::kDead && cn.next(0, eos) == CallNames::kDead,
               "end tokens are refused");
    }

    // 5. A large tool list: 128 names of about 40 bytes sharing prefixes; build time and the largest state.
    {
        std::vector<std::string> many;
        for (int i = 0; i < 128; ++i)
            many.push_back("mcp__workspace_server__" + std::string(i % 2 ? "read_" : "write_") + "resource_" + std::to_string(i));
        std::vector<std::string_view> views(many.begin(), many.end());
        CallNames big;
        t0 = now_s();
        const bool ok = big.build(index, views);
        const double ms = (now_s() - t0) * 1000;
        size_t most = 0;
        for (int s = 0; s < big.states(); ++s) most = std::max(most, big.allowed(s).size());
        expect(ok && big.names().size() == 128 && most <= static_cast<size_t>(CallNames::kMaxIds),
               "128 names: built in %.1f ms, %d states, the largest state %zu ids", ms, big.states(), most);
        std::printf("  names: index %.1f ms (once per server), 6 names %.2f ms, 128 names %.1f ms (%d states, the largest "
                    "%zu ids)\n", index_ms, build_ms, ms, big.states(), most);
    }
    std::printf("names: %lld checks, %lld failed\n", g_tally.checks - c0, g_tally.fails - f0);
}

}  // namespace fp4::chat::test
