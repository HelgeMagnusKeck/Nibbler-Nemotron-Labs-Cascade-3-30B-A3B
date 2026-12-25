// The reference cases (cases.json, from gen_cases.py: chat_template.jinja rendered by jinja2, tokenized by the
// Hugging Face tokenizers library): each request must give exactly that text and those ids; the segments must cover
// the prompt, each one's ids its text tokenized alone; the turns must cover it in order; a second encode (texts now
// from the cache) must give the same ids. Invalid requests must be refused with a sentence.
#include <atomic>
#include <cstdio>
#include <thread>
#include <string>
#include <vector>

#include "tests/chat/check.h"

namespace fp4::chat::test {

namespace {

// Where two id lists part, as a few ids around it, for a failure line.
std::string around(const std::vector<TokenId>& got, const json::Value& want, size_t& at) {
    at = 0;
    while (at < got.size() && at < want.size() && got[at] == want[at].as_int64()) ++at;
    std::string s = "ours";
    for (size_t i = at; i < got.size() && i < at + 6; ++i) s += " " + std::to_string(got[i]);
    s += " | reference";
    for (size_t i = at; i < want.size() && i < at + 6; ++i) s += " " + std::to_string(want[i].as_int64());
    return s;
}

}  // namespace

void test_cases(const text::Tokenizer& tok, const std::string& repo) {
    const double t0 = now_s();
    JsonFile f;
    if (!expect(f.load(repo + "/tests/chat/cases.json"), "cannot read tests/chat/cases.json (run gen_cases.py)")) return;
    EncoderOptions o;
    o.cache_min_bytes = 16;   // most texts go through the cache
    Encoder normal(tok, o);
    const TokenId im_start = tok.special_id("<|im_start|>"), tool_response = tok.special_id("<tool_response>");
    int valid = 0, valid_ok = 0, invalid = 0, invalid_ok = 0, orders = 0;
    size_t tokens = 0, segments = 0, turns_total = 0;
    Prompt p, again;
    std::vector<TokenId> ids;
    for (const json::Value& c : f.root().items()) {
        const std::string_view name = c["name"].as_string();
        const int nl = static_cast<int>(name.size());
        std::string error;
        EncodeOptions eo;
        eo.want_text = true;
        eo.add_generation_prompt = c["generation"].as_bool();
        const Encoder& enc = normal;
        const bool ok = enc.encode(c["request"], p, &error, eo);
        if (c["error"].as_bool()) {
            ++invalid;
            const bool good = !ok && !error.empty();
            invalid_ok += good;
            expect(good, "%.*s: accepted", nl, name.data());
            continue;
        }
        ++valid;
        if (!expect(ok, "%.*s: refused: %s", nl, name.data(), error.c_str())) continue;
        bool same = true;
        // the text, then the ids
        const std::string_view want_text = c["text"].as_string();
        if (p.text != want_text) {
            size_t at = 0;
            while (at < p.text.size() && at < want_text.size() && p.text[at] == want_text[at]) ++at;
            const size_t from = at > 40 ? at - 40 : 0;
            expect(false, "%.*s: text differs at byte %zu: ours [%s] reference [%s]", nl, name.data(), at,
                   p.text.substr(from, 100).c_str(), std::string(want_text.substr(from, 100)).c_str());
            same = false;
        }
        const json::Value& want = c["ids"];
        bool id_same = p.ids.size() == want.size();
        for (size_t i = 0; id_same && i < want.size(); ++i) id_same = p.ids[i] == want[i].as_int64();
        if (!id_same && same) {
            size_t at;
            const std::string s = around(p.ids, want, at);
            expect(false, "%.*s: ids differ at %zu of %zu/%zu: %s", nl, name.data(), at, p.ids.size(), want.size(),
                   s.c_str());
        }
        same = same && id_same;
        tokens += p.ids.size();
        // segments: in order, covering text and ids, each the tokenization of its own text
        uint32_t text_at = 0, token_at = 0;
        bool segs = true, cacheable = false;
        for (const Segment& s : p.segments) {
            const std::string_view t = std::string_view(p.text).substr(s.text_begin, s.text_end - s.text_begin);
            ids.clear();
            if (s.special) ids.push_back(tok.special_id(t));
            else tok.encode(t, ids);
            segs = segs && s.text_begin == text_at && s.token_begin == token_at && s.text_end > s.text_begin &&
                   ids.size() == s.token_end - s.token_begin &&
                   std::equal(ids.begin(), ids.end(), p.ids.begin() + s.token_begin);
            text_at = s.text_end;
            token_at = s.token_end;
            cacheable = cacheable || (!s.special && t.size() >= o.cache_min_bytes);
        }
        segs = segs && text_at == p.text.size() && token_at == p.ids.size();
        segments += p.segments.size();
        same = same && expect(segs, "%.*s: segments", nl, name.data());
        // turns: from the first token to the last, each opening with <|im_start|> (or <tool_response> for a result
        // that shares a turn or opens the conversation)
        bool turns = !p.turns.empty() && p.turns[0].token_begin == 0 && p.turns.back().token_end == p.ids.size();
        for (size_t i = 0; turns && i < p.turns.size(); ++i) {
            const Turn& t = p.turns[i];
            turns = t.token_begin < t.token_end && (i == 0 || t.token_begin == p.turns[i - 1].token_end) &&
                    (p.ids[t.token_begin] == im_start ||
                     (t.role == Role::tool && p.ids[t.token_begin] == tool_response));
        }
        turns = turns && (p.turns[0].message == kServerTurn || p.turns[0].message == 0) &&
                (!eo.add_generation_prompt || p.turns.back().message == kGenerationPrompt);
        turns_total += p.turns.size();
        same = same && expect(turns, "%.*s: turns", nl, name.data());
        // the same request again: texts come from the cache now
        const bool ok2 = enc.encode(c["request"], again, &error, eo);
        same = same && expect(ok2 && again.ids == p.ids && again.text == p.text && (again.cached_bytes > 0 || !cacheable),
                              "%.*s: second encode differs", nl, name.data());
        orders += c.find("tool_results") != nullptr;
        valid_ok += same;
    }
    const CacheStats cs = normal.cache_stats();
    std::printf("cases: %d/%d requests give the reference's prompt exactly (%zu tokens; %d tool-order cases), "
                "segments (%zu) and turns (%zu) consistent; %d/%d invalid ones refused; cache %llu hits, %llu misses; "
                "%.2f s\n",
                valid_ok, valid, tokens, orders, segments, turns_total, invalid_ok, invalid,
                static_cast<unsigned long long>(cs.hits), static_cast<unsigned long long>(cs.misses), now_s() - t0);

    // One encoder shared by 8 threads, with a cache so small that it evicts all the time: every prompt must still
    // be the one an encoder without a cache makes.
    const double t1 = now_s();
    EncoderOptions none;
    none.cache_bytes = 0;
    Encoder plain(tok, none);
    std::vector<const json::Value*> requests;
    std::vector<std::vector<TokenId>> want;
    for (const json::Value& c : f.root().items()) {
        if (c["error"].as_bool()) continue;
        if (!plain.encode(c["request"], p, nullptr)) continue;
        requests.push_back(&c["request"]);
        want.push_back(p.ids);
    }
    EncoderOptions tiny;
    tiny.cache_bytes = 64 << 10;
    tiny.cache_min_bytes = 1;
    Encoder shared(tok, tiny);
    std::atomic<int> wrong{0}, done{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t)
        threads.emplace_back([&, t] {
            Prompt mine;
            for (int round = 0; round < 3; ++round)
                for (size_t i = static_cast<size_t>(t); i < requests.size(); i += 3) {   // overlapping shares
                    if (!shared.encode(*requests[i], mine, nullptr) || mine.ids != want[i]) ++wrong;
                    ++done;
                }
        });
    for (std::thread& th : threads) th.join();
    const CacheStats ts = shared.cache_stats();
    expect(wrong == 0 && ts.evictions > 0, "shared encoder: %d of %d prompts wrong, %llu evictions", wrong.load(),
           done.load(), static_cast<unsigned long long>(ts.evictions));
    expect(ts.bytes <= tiny.cache_bytes, "the cache stays within its budget");
    std::printf("cases: 8 threads, one encoder, 64 KB cache: %d prompts, %d wrong; %llu hits, %llu evictions, "
                "%.1f KB held; %.2f s\n",
                done.load(), wrong.load(), static_cast<unsigned long long>(ts.hits),
                static_cast<unsigned long long>(ts.evictions), ts.bytes / 1024.0, now_s() - t1);
}

}  // namespace fp4::chat::test
