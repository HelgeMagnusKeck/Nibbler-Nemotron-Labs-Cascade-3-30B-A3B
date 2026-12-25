// grammar_tests.cpp - structured output's masks in the engine (src/engine/README "Grammar masks", docs/LEVERS.md 45)
// with toy grammars of its own behind src/grammar/constraint.h: list masks (digits and spaces, then an end token after
// N tokens), bitmask rows (any base token without the letter e) and parts behind a trigger (two digits after it).
//   engine_grammar_tests [cpu] [single] [batch] [rsdist] [ultra]   (none: cpu, single and batch)
//   cpu: the toys against a brute-force scan of their own rule (they are the oracles of the GPU part). No GPU.
//   single (loads the model; run through tools\gpu.ps1): Generator::round on one slot - every emitted token allowed and
//     the request done where the toy is, the text keeps the toy's rule, drafts still kept (tokens per round printed),
//     greedy, sampled by the rs rule and by the match rule, logprobs of masked rows (over the allowed ids only), an end
//     token that is no stop token, after_think with ThinkControl and without, on_trigger parts (and a trigger inside
//     the thinking, which starts nothing: the grammar arms where the answer starts), a call names request
//     (README "Call names") with no grammar; the host time the generator spends on masks per round, and the cost of one
//     bitmask row's copy into mapped memory (Core::fill).
//   batch (loads the model): engine::Batch with two slots, one constrained and one free: the free one's tokens equal
//     its run alone, greedy and sampled (match rule).
//   ... ultra: the core with the server's --ultra acceptance (U1 / U2 lossy acceptance, k 3, alpha 0.1;
//     block verification): every check of single still holds but "greedy emits the best" (U1 may keep a draft that
//     is not the argmax); batch is not run under it (lossy acceptance makes a slot's tokens depend on its drafts)
//   rsdist (loads the model; a measurement, no checks): the sampled tokens' mean log-probability under the masked
//     distribution (logprobs on), rs against the match rule, with and without the no-e grammar, 8 seeds each: both
//     rules draw from the same distribution, so the means should agree within the seeds' spread.
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "src/chat/call_names.h"
#include "src/engine/batch.h"
#include "src/engine/core.h"
#include "src/engine/generate.h"
#include "src/grammar/constraint.h"
#include "src/model/devdirs.h"
#include "src/text/tokenizer.h"
#include "tests/forward/common.h"

using namespace fp4;
using namespace fp4::ftest;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int32_t kThinkEnd = 248069;   // </think>
bool g_ultra = false;                   // the core runs Ultra's lossy acceptance and block verification
constexpr std::string_view kWrapUp = "\n\nI have thought about this long enough; time to give my answer.</think>";

double secs(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// ---------------------------------------------------------------------------------------------- the toy grammars
// One allowed set: ids ascending, or (bits not empty) a bitmask.
struct Set {
    std::vector<int32_t> ids;
    std::vector<uint32_t> bits;
    bool has(int32_t id) const {
        if (id < 0 || id >= grammar::kVocab) return false;
        if (!bits.empty()) return (bits[static_cast<size_t>(id) >> 5] >> (id & 31)) & 1u;
        return std::binary_search(ids.begin(), ids.end(), id);
    }
};

// A grammar whose allowed set depends on the position and the last token only: step(t, last) is the set index at
// position t (-1: done). It also counts the engine's calls and any rollback the contract does not allow.
class Toy final : public grammar::Program {
public:
    std::vector<Set> sets;
    std::function<int(int t, int32_t last)> step;
    mutable long long accepts = 0, refusals = 0, rollbacks = 0, fills = 0, bad_rollbacks = 0;
    std::unique_ptr<grammar::State> start() const override;
};

class ToyState final : public grammar::State {
public:
    explicit ToyState(const Toy& t) : toy_(t) {}
    bool accept(int32_t id) override {
        const int s = cur();
        if (s < 0 || !toy_.sets[static_cast<size_t>(s)].has(id)) {
            ++toy_.refusals;
            return false;
        }
        ++toy_.accepts;
        hist_.push_back(id);
        return true;
    }
    void rollback(int n) override {
        ++toy_.rollbacks;
        if (n < 0 || n > grammar::kMaxRollback || static_cast<size_t>(n) > hist_.size()) {
            ++toy_.bad_rollbacks;
            n = std::clamp(n, 0, static_cast<int>(hist_.size()));
        }
        hist_.resize(hist_.size() - static_cast<size_t>(n));
    }
    int fill(std::span<uint32_t> bits, std::vector<int32_t>& list, int list_cap) override {
        ++toy_.fills;
        const int s = cur();
        if (s < 0) {
            list.clear();
            return 0;
        }
        const Set& st = toy_.sets[static_cast<size_t>(s)];
        if (st.bits.empty() && static_cast<int>(st.ids.size()) <= list_cap) {
            list.assign(st.ids.begin(), st.ids.end());
            return static_cast<int>(list.size());
        }
        if (!st.bits.empty()) {
            std::memcpy(bits.data(), st.bits.data(), static_cast<size_t>(grammar::kMaskWords) * 4);
        } else {
            std::fill(bits.begin(), bits.end(), 0u);
            for (int32_t id : st.ids) bits[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
        }
        return -1;
    }
    bool done() const override { return cur() < 0; }

private:
    int cur() const { return toy_.step(static_cast<int>(hist_.size()), hist_.empty() ? -1 : hist_.back()); }
    const Toy& toy_;
    std::vector<int32_t> hist_;
};

std::unique_ptr<grammar::State> Toy::start() const { return std::make_unique<ToyState>(*this); }

struct Alphabet {
    std::vector<int32_t> digits_spaces, digits;   // base tokens of only [0-9 ] (not empty); the 10 one-digit tokens
    std::vector<uint32_t> no_e;                   // base tokens without 'e' or 'E'
    int no_e_count = 0;
};

Alphabet alphabet(const text::Tokenizer& tok) {
    Alphabet a;
    a.no_e.assign(static_cast<size_t>(grammar::kMaskWords), 0u);
    for (int32_t id = 0; id < tok.base_tokens(); ++id) {
        const std::string_view b = tok.token_bytes(id);
        if (b.empty()) continue;
        bool ds = true;
        for (char c : b) ds = ds && ((c >= '0' && c <= '9') || c == ' ');
        if (ds) a.digits_spaces.push_back(id);
        if (b.size() == 1 && b[0] >= '0' && b[0] <= '9') a.digits.push_back(id);
        if (b.find('e') == std::string_view::npos && b.find('E') == std::string_view::npos) {
            a.no_e[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
            ++a.no_e_count;
        }
    }
    return a;
}

// n tokens of `ids`, then `end` (list masks)
std::shared_ptr<Toy> list_toy(const std::vector<int32_t>& ids, int n, int32_t end) {
    auto t = std::make_shared<Toy>();
    t->sets = {Set{ids, {}}, Set{{end}, {}}};
    t->step = [n](int p, int32_t) { return p < n ? 0 : p == n ? 1 : -1; };
    return t;
}

// any token without e; the end allowed from m tokens on, required at n (bitmask rows, then a list of one)
std::shared_ptr<Toy> bits_toy(const std::vector<uint32_t>& no_e, int m, int n, int32_t end) {
    auto t = std::make_shared<Toy>();
    Set with_end{{}, no_e};
    with_end.bits[static_cast<size_t>(end) >> 5] |= 1u << (end & 31);
    t->sets = {Set{{}, no_e}, with_end, Set{{end}, {}}};
    t->step = [m, n, end](int p, int32_t last) {
        if (p > 0 && last == end) return -1;
        return p < m ? 0 : p < n ? 1 : 2;
    };
    return t;
}

// exactly two digits (the part behind a trigger; done without an end token)
std::shared_ptr<Toy> digit_toy(const std::vector<int32_t>& digits, int n) {
    auto t = std::make_shared<Toy>();
    t->sets = {Set{digits, {}}};
    t->step = [n](int p, int32_t) { return p < n ? 0 : -1; };
    return t;
}

// The tokens walk through a fresh State; with want_done it is done after the last one.
bool walk(const Toy& toy, std::span<const int32_t> toks, bool want_done, std::string* why) {
    const long long a = toy.accepts, r = toy.refusals, f = toy.fills, rb = toy.rollbacks, bad = toy.bad_rollbacks;
    auto st = toy.start();
    bool ok = true;
    for (size_t i = 0; i < toks.size() && ok; ++i)
        if (st->done() || !st->accept(toks[i])) *why = std::format("token {} ({}) not allowed", i, toks[i]), ok = false;
    if (ok && want_done && !st->done()) *why = "not done after the last token", ok = false;
    toy.accepts = a, toy.refusals = r, toy.fills = f, toy.rollbacks = rb, toy.bad_rollbacks = bad;   // the engine's counts only
    return ok;
}

std::string shown(const text::Tokenizer& tok, std::span<const int32_t> ids, size_t cap = 160) {
    std::string s, o;
    tok.decode(ids, s);
    for (char c : s) {
        if (o.size() >= cap) return o + "...";
        if (c == '\n') o += "\\n";
        else o += c;
    }
    return o;
}

// ---------------------------------------------------------------------------------------------- cpu
void test_cpu(const text::Tokenizer& tok, const Alphabet& al, Checks& ck) {
    std::printf("cpu: the toys against a brute-force scan (digits+spaces %zu ids, digits %zu, without e %d of %d base tokens)\n",
                al.digits_spaces.size(), al.digits.size(), al.no_e_count, tok.base_tokens());
    const int32_t end = engine::kEndOfTurn;
    const std::shared_ptr<Toy> toys[3] = {list_toy(al.digits_spaces, 3, end), bits_toy(al.no_e, 1, 3, end), digit_toy(al.digits, 2)};
    const char* names[3] = {"list", "bits", "digits"};
    std::vector<uint32_t> bits(static_cast<size_t>(grammar::kMaskWords));
    std::vector<int32_t> list;
    for (int q = 0; q < 3; ++q) {
        const Toy& t = *toys[q];
        auto st = t.start();
        int steps = 0, bad = 0, lists = 0, masks = 0;
        std::vector<int32_t> path;
        while (!st->done() && steps < 6) {
            const int n = st->fill(bits, list, 2048);
            n > 0 ? ++lists : ++masks;
            std::vector<int32_t> allowed;
            for (int32_t id = 0; id < grammar::kVocab; ++id)
                if (st->accept(id)) allowed.push_back(id), st->rollback(1);
            if (n > 0) {
                bad += std::vector<int32_t>(list.begin(), list.begin() + n) != allowed;
            } else {
                std::vector<int32_t> from_bits;
                for (int32_t id = 0; id < grammar::kVocab; ++id)
                    if ((bits[static_cast<size_t>(id) >> 5] >> (id & 31)) & 1u) from_bits.push_back(id);
                bad += n != -1 || from_bits != allowed;
            }
            if (allowed.empty()) break;
            // the walk takes the last allowed id (the end where there is one), checks rollback(2) gives the same fill
            const int32_t pick = allowed.back();
            path.push_back(pick);
            st->accept(pick);
            ++steps;
            if (steps >= 2) {
                const int32_t b1 = path[path.size() - 2], b2 = path.back();
                st->rollback(2);
                st->accept(b1);
                bad += !st->accept(b2);
            }
        }
        const int last = st->fill(bits, list, 2048);
        ck.expect(bad == 0 && st->done() && last == 0 && t.bad_rollbacks == 0,
                  "cpu %s toy: %d mismatches against the brute-force scan over %d steps, done %d, fill %d", names[q], bad, steps,
                  st->done() ? 1 : 0, last);
        std::printf("  %-6s toy: %d steps (%d list fills, %d bitmask fills), every fill == the ids accept() takes, done at the "
                    "end, rollback restores\n", names[q], steps, lists, masks);
    }
    // the contract's sizes are the engine's
    ck.expect(grammar::kMaskWords == engine::kMaskWords && grammar::kVocab == engine::kVocab &&
                  engine::kMaxMaskIds == chat::CallNames::kMaxIds,
              "contract sizes: kMaskWords %d / %d, kVocab %d / %d", grammar::kMaskWords, engine::kMaskWords, grammar::kVocab,
              engine::kVocab);
}

// ---------------------------------------------------------------------------------------------- single
struct Out {
    std::vector<int32_t> tokens;
    std::vector<uint8_t> forced;
    std::vector<engine::StepResult> info;
    std::vector<int> masked_at;   // per token: masked rows of its round
    int finish = 0, rounds = 0, masked = 0, max_rows = 0, max_masked_rows = 0;
    int64_t drafts = 0, kept = 0, grows = 0, gbits = 0;
    double gram_us = 0, ms = 0;
    bool ok = false;
};

Out run1(engine::Core& core, const std::vector<int32_t>& prompt, const engine::GenConfig& cfg, bool want_info) {
    Out o;
    engine::Generator gen(core, 0);
    std::string err;
    if (!gen.start(prompt, cfg, nullptr, &err)) return std::printf("ERROR: %s\n", err.c_str()), o;
    engine::Round rd;
    const auto t = Clock::now();
    for (;;) {
        if (!gen.round(want_info, &rd, &err)) return std::printf("ERROR: %s\n", err.c_str()), o;
        o.tokens.insert(o.tokens.end(), rd.tokens.begin(), rd.tokens.end());
        for (size_t i = 0; i < rd.tokens.size(); ++i) {
            o.forced.push_back(rd.forced.empty() ? 0 : rd.forced[i]);
            o.masked_at.push_back(rd.masked);
        }
        if (want_info) o.info.insert(o.info.end(), rd.info.begin(), rd.info.end());
        ++o.rounds;
        o.masked += rd.masked;
        o.max_rows = std::max(o.max_rows, rd.rows);
        if (rd.masked) o.max_masked_rows = std::max(o.max_masked_rows, rd.rows);
        if (rd.finish != engine::kFinishNone) {
            o.finish = rd.finish;
            break;
        }
    }
    o.ms = secs(t) * 1000.0;
    o.drafts = gen.drafts_offered(), o.kept = gen.drafts_accepted();
    o.gram_us = gen.grammar_us(), o.grows = gen.grammar_rows(), o.gbits = gen.grammar_bit_rows();
    o.ok = true;
    return o;
}

engine::GenConfig gen_config(int max_tokens, float temperature, uint64_t seed, int spec) {
    engine::GenConfig c;
    c.max_tokens = max_tokens;
    c.sampling.temperature = temperature;
    c.sampling.top_k = 20, c.sampling.top_p = 0.95f, c.sampling.seed = seed;
    c.spec = spec;
    return c;
}

void report(const char* name, const text::Tokenizer& tok, const Out& o, size_t from = 0) {
    const double n = static_cast<double>(o.tokens.size());
    std::printf("  %-34s %3zu tokens, %3d rounds (%.2f tokens/round), drafts kept %lld of %lld, masked rows %lld (%lld bitmask), "
                "grammar %.1f us/round, finish %d\n    text: \"%s\"\n",
                name, o.tokens.size(), o.rounds, o.rounds ? n / o.rounds : 0.0, static_cast<long long>(o.kept),
                static_cast<long long>(o.drafts), static_cast<long long>(o.grows), static_cast<long long>(o.gbits),
                o.rounds ? o.gram_us / o.rounds : 0.0, o.finish,
                shown(tok, std::span(o.tokens).subspan(std::min(from, o.tokens.size()))).c_str());
}

// logprob rows of masked tokens: every top id with a finite log-probability allowed where it was chosen; the sum of
// their probabilities at most 1 (exactly 1 when the row allows at most kTopK ids); greedy: the emitted id is the best.
void check_info(const char* name, const Toy& toy, const Out& o, size_t from, bool greedy, bool small_sets, Checks& ck) {
    auto st = toy.start();
    int rows = 0, bad = 0, worst_id = -1;
    double worst = 0;
    for (size_t i = from; i < o.tokens.size() && i < o.info.size() && !st->done(); ++i) {
        if (o.forced[i]) {
            st->accept(o.tokens[i]);
            continue;
        }
        const engine::StepResult& r = o.info[i];
        double sum = 0;
        for (int k = 0; k < engine::kTopK; ++k) {
            if (!std::isfinite(r.top_logprob[k])) continue;
            const int32_t id = r.top_id[k];
            if (!st->accept(id)) {
                ++bad, worst_id = id;
                continue;
            }
            st->rollback(1);
            sum += std::exp(static_cast<double>(r.top_logprob[k]));
        }
        bad += greedy && !g_ultra && r.top_id[0] != o.tokens[i];
        worst = std::max(worst, small_sets ? std::fabs(sum - 1.0) : std::max(0.0, sum - 1.0));
        ++rows;
        if (!st->accept(o.tokens[i])) ++bad;
    }
    ck.expect(bad == 0 && worst < 1e-3 && rows > 0,
              "%s: logprobs of %d masked rows: %d bad (an id outside the mask, e.g. %d, or greedy not the best), probability "
              "sum off by %.2g", name, rows, bad, worst_id, worst);
    std::printf("    logprobs: %d masked rows, top ids all allowed, probabilities %s (worst %.2g)%s\n", rows,
                small_sets ? "sum to 1 over the allowed ids" : "sum to at most 1", worst, greedy ? ", greedy emits the best" : "");
}

bool all_of_text(const text::Tokenizer& tok, std::span<const int32_t> ids, const std::function<bool(char)>& ok) {
    std::string s;
    tok.decode(ids, s);
    return std::all_of(s.begin(), s.end(), ok);
}

void test_single(engine::Core& core, const text::Tokenizer& tok, const Alphabet& al, Checks& ck) {
    std::printf("single: Generator::round on one slot (%s)\n", core.masks() ? "masked rows available" : "NO MASKS");
    auto enc = [&](const std::string& s) {
        std::vector<int32_t> v;
        tok.encode_with_special(s, v);
        return v;
    };
    const auto chat = [&](const std::string& user) {
        return enc("<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    };
    const std::vector<int32_t> primes = chat("List the first 40 prime numbers, separated by spaces.");
    const std::vector<int32_t> sea = chat("Write a short paragraph about the sea.");
    const int32_t end = engine::kEndOfTurn;
    auto digits_spaces = [](char c) { return (c >= '0' && c <= '9') || c == ' '; };
    double us_list = 0, us_bits = 0;
    int64_t rows_list = 0, rows_bits = 0;

    // ---- now: list masks, greedy / rs / match
    {
        const auto toy = list_toy(al.digits_spaces, 40, end);
        const struct {
            const char* name;
            float T;
            int spec;
        } cs[3] = {{"list, greedy", 0, 0}, {"list, T 1 rs", 1.0f, 1}, {"list, T 1 match", 1.0f, 0}};
        for (const auto& c : cs) {
            engine::GenConfig cfg = gen_config(200, c.T, 7, c.spec);
            cfg.grammar = toy;
            const Out o = run1(core, primes, cfg, false);
            if (!o.ok) return void(ck.expect(false, "%s: the request failed", c.name));
            report(c.name, tok, o);
            std::string why;
            const bool w = walk(*toy, o.tokens, true, &why);
            ck.expect(w && o.finish == engine::kFinishStop && o.tokens.size() == 41 && o.tokens.back() == end,
                      "%s: %s, finish %d, %zu tokens", c.name, w ? "allowed" : why.c_str(), o.finish, o.tokens.size());
            ck.expect(all_of_text(tok, std::span(o.tokens).first(o.tokens.size() - 1), digits_spaces),
                      "%s: the text has more than digits and spaces", c.name);
            ck.expect(o.max_masked_rows <= engine::kMaxWindow + engine::kMaxLeaves && o.grows > 0, "%s: %d rows in a masked round",
                      c.name, o.max_masked_rows);
            us_list += o.gram_us, rows_list += o.rounds;
        }
        ck.expect(toy->bad_rollbacks == 0, "list toy: %lld rollbacks outside the contract", toy->bad_rollbacks);
    }
    // ---- now: bitmask rows, greedy / rs / match
    {
        const auto toy = bits_toy(al.no_e, 16, 120, end);
        const struct {
            const char* name;
            float T;
            int spec;
        } cs[3] = {{"no e, greedy", 0, 0}, {"no e, T 1 rs", 1.0f, 1}, {"no e, T 1 match", 1.0f, 0}};
        for (const auto& c : cs) {
            engine::GenConfig cfg = gen_config(300, c.T, 11, c.spec);
            cfg.grammar = toy;
            const Out o = run1(core, sea, cfg, false);
            if (!o.ok) return void(ck.expect(false, "%s: the request failed", c.name));
            report(c.name, tok, o);
            std::string why;
            const bool w = walk(*toy, o.tokens, true, &why);
            ck.expect(w && o.finish == engine::kFinishStop && o.tokens.back() == end && o.tokens.size() <= 121,
                      "%s: %s, finish %d, %zu tokens", c.name, w ? "allowed" : why.c_str(), o.finish, o.tokens.size());
            ck.expect(all_of_text(tok, std::span(o.tokens).first(o.tokens.size() - 1), [](char ch) { return ch != 'e' && ch != 'E'; }),
                      "%s: the text has an e", c.name);
            ck.expect(o.gbits > 0, "%s: no bitmask rows", c.name);
            us_bits += o.gram_us, rows_bits += o.rounds;
        }
        ck.expect(toy->bad_rollbacks == 0, "bits toy: %lld rollbacks outside the contract", toy->bad_rollbacks);
    }
    // ---- the free text: the same prompt without a grammar (tokens per round to compare)
    {
        const Out o = run1(core, sea, gen_config(120, 0, 0, 0), false);
        if (o.ok) report("free, greedy (no grammar)", tok, o);
        ck.expect(o.ok && o.grows == 0 && o.gram_us == 0, "free request: %lld masked rows, %.1f us in the grammar",
                  static_cast<long long>(o.grows), o.gram_us);
    }
    // ---- an end token that is no stop token: done() ends the request
    {
        std::vector<int32_t> dot;
        tok.encode(".", dot);
        const auto toy = list_toy(al.digits_spaces, 20, dot.at(0));
        engine::GenConfig cfg = gen_config(200, 0, 0, 0);
        cfg.grammar = toy;
        const Out o = run1(core, primes, cfg, false);
        if (o.ok) report("list ending with '.', greedy", tok, o);
        std::string why;
        ck.expect(o.ok && walk(*toy, o.tokens, true, &why) && o.finish == engine::kFinishStop && o.tokens.size() == 21 &&
                      o.tokens.back() == dot[0],
                  "end without a stop token: %s, finish %d, %zu tokens", why.c_str(), o.finish, o.tokens.size());
    }
    // ---- logprobs of masked rows: bitmask rows (the full pass over the allowed ids) and list rows of 10 digits
    {
        const auto tb = bits_toy(al.no_e, 8, 40, end);
        engine::GenConfig cfg = gen_config(100, 0, 0, 0);
        cfg.grammar = tb;
        const Out o = run1(core, sea, cfg, true);
        if (o.ok) report("no e, greedy, logprobs", tok, o);
        std::string why;
        ck.expect(o.ok && walk(*tb, o.tokens, true, &why), "no e with logprobs: %s", why.c_str());
        if (o.ok) check_info("no e, greedy, logprobs", *tb, o, 0, true, false, ck);
        const auto td = list_toy(al.digits, 12, end);
        for (int s = 0; s < 2; ++s) {
            engine::GenConfig c2 = gen_config(100, s ? 1.0f : 0.0f, 5, 1);
            c2.grammar = td;
            const Out o2 = run1(core, primes, c2, true);
            const char* nm = s ? "digits, T 1 rs, logprobs" : "digits, greedy, logprobs";
            if (o2.ok) report(nm, tok, o2);
            ck.expect(o2.ok && walk(*td, o2.tokens, true, &why), "%s: %s", nm, why.c_str());
            if (o2.ok) check_info(nm, *td, o2, 0, s == 0, true, ck);
        }
    }
    // ---- after_think with ThinkControl: the thinking cut at 24 tokens by the wrap-up, "\n\n" after it, then the toy
    {
        const std::vector<int32_t> p = enc("<|im_start|>user\nWhat is 12 times 13?<|im_end|>\n<|im_start|>assistant\n<think>\n");
        const auto toy = list_toy(al.digits_spaces, 6, end);
        for (int s = 0; s < 2; ++s) {
            engine::GenConfig cfg = gen_config(200, s ? 1.0f : 0.0f, 3, 1);
            cfg.think.thinking = true, cfg.think.budget = 24;
            cfg.think.wrap = enc(std::string(kWrapUp));
            cfg.think.close = {kThinkEnd};
            tok.encode("\n\n", cfg.think.after);
            cfg.grammar = toy, cfg.grammar_start = engine::GrammarStart::after_think, cfg.grammar_think = true;
            const Out o = run1(core, p, cfg, false);
            const char* nm = s ? "after_think + ThinkControl, T 1 rs" : "after_think + ThinkControl, greedy";
            if (!o.ok) {
                ck.expect(false, "%s: the request failed", nm);
                continue;
            }
            const auto te = std::find(o.tokens.begin(), o.tokens.end(), kThinkEnd);
            const size_t at = static_cast<size_t>(te - o.tokens.begin()) + 1, a = cfg.think.after.size();
            report(nm, tok, o);
            std::string why = "no </think>";
            bool ok = te != o.tokens.end() && o.tokens.size() >= at + a &&
                      std::equal(cfg.think.after.begin(), cfg.think.after.end(), o.tokens.begin() + static_cast<ptrdiff_t>(at));
            ok = ok && walk(*toy, std::span(o.tokens).subspan(at + a), true, &why);
            bool free_before = true;   // the model's own thinking (up to the first forced token) in rounds without masks
            for (size_t i = 0; i < o.tokens.size() && !o.forced[i]; ++i) free_before = free_before && o.masked_at[i] == 0;
            ck.expect(ok && o.finish == engine::kFinishStop && free_before,
                      "%s: answer after </think> + after: %s, finish %d", nm, ok ? "allowed" : why.c_str(), o.finish);
            std::printf("    answer: \"%s\"\n", shown(tok, std::span(o.tokens).subspan(std::min(at + a, o.tokens.size()))).c_str());
        }
    }
    // ---- after_think without ThinkControl: the model ends its thinking itself
    {
        const std::vector<int32_t> p = enc("<|im_start|>user\nReply with the number 7 and nothing else.<|im_end|>\n"
                                           "<|im_start|>assistant\n<think>\n");
        const auto toy = list_toy(al.digits_spaces, 4, end);
        engine::GenConfig cfg = gen_config(1200, 0, 0, 0);
        cfg.grammar = toy, cfg.grammar_start = engine::GrammarStart::after_think, cfg.grammar_think = true;
        const Out o = run1(core, p, cfg, false);
        if (o.ok) {
            const auto te = std::find(o.tokens.begin(), o.tokens.end(), kThinkEnd);
            const size_t at = static_cast<size_t>(te - o.tokens.begin()) + 1;
            report("after_think, no ThinkControl, greedy", tok, o, at > 40 ? at - 40 : 0);
            std::string why = "the thinking did not end within 1,200 tokens";
            const bool ok = te != o.tokens.end() && walk(*toy, std::span(o.tokens).subspan(at), true, &why);
            ck.expect(ok && o.finish == engine::kFinishStop, "after_think without ThinkControl: %s, finish %d", ok ? "ok" : why.c_str(),
                      o.finish);
        } else {
            ck.expect(false, "after_think without ThinkControl: the request failed");
        }
    }
    // ---- on_trigger: two digits after every "\n" the model writes
    {
        std::vector<int32_t> nl;
        tok.encode("\n", nl);
        const auto toy = digit_toy(al.digits, 2);
        const std::vector<int32_t> p = chat("Name six fruits, one per line, each line numbered like \"1. Apple\".");
        for (int s = 0; s < 2; ++s) {
            engine::GenConfig cfg = gen_config(160, s ? 1.0f : 0.0f, 9, 1);
            cfg.grammar = toy, cfg.grammar_start = engine::GrammarStart::on_trigger, cfg.grammar_trigger = nl.at(0);
            const Out o = run1(core, p, cfg, false);
            const char* nm = s ? "on_trigger \"\\n\", T 1 rs" : "on_trigger \"\\n\", greedy";
            if (!o.ok) {
                ck.expect(false, "%s: the request failed", nm);
                continue;
            }
            report(nm, tok, o);
            int parts = 0, bad = 0;
            for (size_t i = 0; i < o.tokens.size(); ++i)
                if (o.tokens[i] == nl[0] && !o.forced[i]) {
                    ++parts;
                    for (size_t k = i + 1; k <= i + 2 && k < o.tokens.size(); ++k)
                        bad += !std::binary_search(al.digits.begin(), al.digits.end(), o.tokens[k]);
                }
            ck.expect(parts > 0 && bad == 0 && toy->bad_rollbacks == 0, "%s: %d parts, %d tokens after a trigger not a digit", nm,
                      parts, bad);
            std::printf("    %d parts behind a trigger, each two digits\n", parts);
        }
    }
    // ---- on_trigger with thinking: a trigger inside the thinking is text and starts nothing (the reply parser reads it
    // so); the grammar arms where the answer starts. Trigger ",": the thinking has commas for sure.
    {
        std::vector<int32_t> comma;
        tok.encode(",", comma);
        const auto toy = digit_toy(al.digits, 2);
        const std::vector<int32_t> p = enc("<|im_start|>user\nList six fruits in one line, separated by commas.<|im_end|>\n"
                                           "<|im_start|>assistant\n<think>\n");
        int inside_all = 0;
        for (int s = 0; s < 2; ++s) {
            engine::GenConfig cfg = gen_config(s ? 1500 : 200, 0, 0, 1);
            if (s == 0) {   // ThinkControl: the wrap-up after 40 thinking tokens, "\n\n" after it
                cfg.think.thinking = true, cfg.think.budget = 40;
                cfg.think.wrap = enc(std::string(kWrapUp));
                cfg.think.close = {kThinkEnd};
                tok.encode("\n\n", cfg.think.after);
            }
            cfg.grammar = toy, cfg.grammar_start = engine::GrammarStart::on_trigger, cfg.grammar_trigger = comma.at(0);
            cfg.grammar_think = true;
            const Out o = run1(core, p, cfg, false);
            const char* nm = s ? "on_trigger \",\" in thinking, no ThinkControl" : "on_trigger \",\" in thinking + ThinkControl";
            if (!o.ok) {
                ck.expect(false, "%s: the request failed", nm);
                continue;
            }
            const auto te = std::find(o.tokens.begin(), o.tokens.end(), kThinkEnd);
            const size_t at = static_cast<size_t>(te - o.tokens.begin());
            report(nm, tok, o, at > 60 ? at - 60 : 0);
            int inside = 0, parts = 0, bad = 0, masked_inside = 0;
            for (size_t i = 0; i < o.tokens.size(); ++i) {
                if (i <= at) {
                    inside += o.tokens[i] == comma[0];
                    masked_inside += o.masked_at[i] != 0;
                    continue;
                }
                if (o.tokens[i] != comma[0] || o.forced[i]) continue;
                ++parts;
                for (size_t k = i + 1; k <= i + 2 && k < o.tokens.size(); ++k)
                    bad += !std::binary_search(al.digits.begin(), al.digits.end(), o.tokens[k]);
            }
            inside_all += inside;
            ck.expect(te != o.tokens.end() && masked_inside == 0 && bad == 0,
                      "%s: </think> %s, %d commas inside the thinking, %d of its tokens in masked rounds (want 0), %d parts after "
                      "it, %d tokens after a trigger not a digit", nm, te != o.tokens.end() ? "written" : "MISSING", inside,
                      masked_inside, parts, bad);
            std::printf("    %d commas inside the thinking started nothing; %d parts after it, each two digits\n", inside, parts);
        }
        ck.expect(inside_all > 0, "on_trigger in thinking: no comma inside either thinking (nothing tested)");
    }
    // ---- a forced call's name (README "Call names", #16): the names path beside the grammar's
    {
        const chat::TokenIndex index(tok);
        auto names = std::make_shared<chat::CallNames>();
        const std::string_view nv[2] = {"zq_lookup_city_weather", "xx_fetch"};
        names->build(index, nv);
        const std::vector<int32_t> p = enc("<|im_start|>user\nWhat is the weather in Paris?<|im_end|>\n<|im_start|>assistant\n"
                                           "<think>\n\n</think>\n\n<tool_call>\n<function");
        for (int s = 0; s < 2; ++s) {
            engine::GenConfig cfg = gen_config(24, s ? 1.0f : 0.0f, 4, 1);
            cfg.names = names, cfg.names_now = true;
            const Out o = run1(core, p, cfg, false);
            const char* nm = s ? "call names, T 1 rs" : "call names, greedy";
            if (!o.ok) {
                ck.expect(false, "%s: the request failed", nm);
                continue;
            }
            report(nm, tok, o);
            std::string text;
            tok.decode(o.tokens, text);
            const bool ok = text.starts_with("=zq_lookup_city_weather>") || text.starts_with("=xx_fetch>");
            ck.expect(ok && o.grows == 0, "%s: the call's name is not an offered one: \"%s\"", nm, text.substr(0, 40).c_str());
        }
    }
    // ---- costs: the generator's host time per round, one bitmask row's copy into mapped memory
    {
        std::printf("  host time in the grammar per round: list masks %.1f us (%lld rounds), bitmask rows %.1f us (%lld rounds)\n",
                    rows_list ? us_list / static_cast<double>(rows_list) : 0.0, static_cast<long long>(rows_list),
                    rows_bits ? us_bits / static_cast<double>(rows_bits) : 0.0, static_cast<long long>(rows_bits));
        void* hp = nullptr;
        if (cudaHostAlloc(&hp, static_cast<size_t>(engine::kMaxWindow) * engine::kMaskWords * 4, cudaHostAllocMapped) == cudaSuccess) {
            std::vector<uint32_t> src(static_cast<size_t>(engine::kMaxWindow) * engine::kMaskWords, 0x5a5a5a5au);
            const int reps = 2000;
            const auto t = Clock::now();
            for (int r = 0; r < reps; ++r)
                std::memcpy(static_cast<uint32_t*>(hp) + static_cast<size_t>(r % engine::kMaxWindow) * engine::kMaskWords,
                            src.data() + static_cast<size_t>((r * 7) % engine::kMaxWindow) * engine::kMaskWords,
                            static_cast<size_t>(engine::kMaskWords) * 4);
            std::printf("  one bitmask row into mapped memory (Core::fill): %.2f us (31,040 B, mean of %d)\n", secs(t) * 1e6 / reps, reps);
            cudaFreeHost(hp);
        }
    }
}

// ---------------------------------------------------------------------------------------------- rsdist
void test_rsdist(engine::Core& core, const text::Tokenizer& tok, const Alphabet& al) {
    std::printf("rsdist: mean log-probability of the sampled tokens under the (masked) target, T 1, 80 tokens, 8 seeds\n");
    std::vector<int32_t> sea;
    tok.encode_with_special("<|im_start|>user\nWrite a short paragraph about the sea.<|im_end|>\n<|im_start|>assistant\n"
                            "<think>\n\n</think>\n\n", sea);
    const auto toy = bits_toy(al.no_e, 200, 400, engine::kEndOfTurn);   // no end inside 80 tokens
    for (int g = 0; g < 2; ++g)
        for (int spec = 1; spec >= 0; --spec) {
            double sum = 0, sq = 0;
            int n = 0, missing = 0, letters = 0, total = 0;
            std::vector<double> per;
            for (uint64_t seed = 1; seed <= 8; ++seed) {
                engine::GenConfig cfg = gen_config(80, 1.0f, seed, spec);
                if (g) cfg.grammar = toy;
                const Out o = run1(core, sea, cfg, true);
                if (!o.ok) continue;
                double s1 = 0;
                int n1 = 0;
                for (size_t i = 0; i < o.tokens.size() && i < o.info.size(); ++i) {
                    const engine::StepResult& r = o.info[i];
                    int k = 0;
                    while (k < engine::kTopK && r.top_id[k] != o.tokens[i]) ++k;
                    if (k == engine::kTopK) {
                        ++missing;
                        continue;
                    }
                    s1 += r.top_logprob[k], ++n1;
                    const std::string_view b = tok.token_bytes(o.tokens[i]);
                    const size_t lead = !b.empty() && b[0] == ' ' ? 1 : 0;
                    letters += b.size() == lead + 1 && std::isalpha(static_cast<unsigned char>(b[lead]));
                    ++total;
                }
                if (n1) per.push_back(s1 / n1), sum += s1 / n1, sq += (s1 / n1) * (s1 / n1), ++n;
            }
            const double m = n ? sum / n : 0, sd = n > 1 ? std::sqrt(std::max(0.0, (sq - n * m * m) / (n - 1))) : 0;
            std::printf("  %-8s %-5s mean log-prob per token %.3f (sd over seeds %.3f, %d seeds), one-letter tokens %.1f %%, "
                        "outside the top-20 %d\n", g ? "no e" : "free", spec ? "rs" : "match", m, sd, n,
                        total ? 100.0 * letters / total : 0.0, missing);
        }
}

// ---------------------------------------------------------------------------------------------- batch
struct BOut {
    std::vector<int32_t> tokens;
    int finish = -100, masked = 0;
};

bool run_batch(engine::Core& core, std::vector<std::pair<std::vector<int32_t>, engine::GenConfig>> reqs, std::vector<BOut>& out) {
    engine::BatchConfig bc;
    engine::Batch b(core, nullptr, bc);
    out.assign(reqs.size(), BOut{});
    for (size_t i = 0; i < reqs.size(); ++i) {
        engine::BatchRequest r;
        r.prompt = reqs[i].first;
        r.cfg = reqs[i].second;
        r.cache = false;
        BOut* o = &out[i];
        r.tokens = [o](const engine::Round& rd) {
            o->tokens.insert(o->tokens.end(), rd.tokens.begin(), rd.tokens.end());
            o->masked += rd.masked;
        };
        r.done = [o](const engine::BatchDone& d) {
            o->finish = d.finish;
            if (d.finish == engine::kDoneError) std::printf("ERROR: %s\n", d.error.c_str());
        };
        b.add(std::move(r));
    }
    const auto t = Clock::now();
    for (;;) {
        bool all = true;
        for (const BOut& o : out) all = all && o.finish != -100;
        if (all) break;
        std::string err;
        if (!b.step(&err)) return std::printf("ERROR: batch: %s\n", err.c_str()), false;
        if (secs(t) > 60) return std::printf("ERROR: batch: no end after 60 s\n"), false;
    }
    for (const BOut& o : out)
        if (o.finish == engine::kDoneError) return false;
    return true;
}

void test_batch(engine::Core& core, const text::Tokenizer& tok, const Alphabet& al, Checks& ck) {
    std::printf("batch: two slots, one constrained (no e, bitmask rows) and one free\n");
    std::vector<int32_t> sea;
    tok.encode_with_special("<|im_start|>user\nWrite a short paragraph about the sea.<|im_end|>\n<|im_start|>assistant\n"
                            "<think>\n\n</think>\n\n", sea);
    Golden gd;
    if (!load_golden("copy/03_code_python", gd)) return void(ck.expect(false, "cannot read golden copy/03_code_python"));
    const auto toy = bits_toy(al.no_e, 16, 100, engine::kEndOfTurn);
    for (int s = 0; s < 2; ++s) {
        engine::GenConfig free_cfg = gen_config(200, s ? 1.0f : 0.0f, 42, 0);
        engine::GenConfig con_cfg = gen_config(200, s ? 1.0f : 0.0f, 13, s ? 1 : 0);
        con_cfg.grammar = toy;
        std::vector<BOut> alone, both;
        const bool a = run_batch(core, {{gd.prompt, free_cfg}}, alone);
        const bool b = run_batch(core, {{sea, con_cfg}, {gd.prompt, free_cfg}}, both);
        const char* nm = s ? "sampled (free: match rule, T 1; constrained: rs)" : "greedy";
        if (!a || !b) {
            ck.expect(false, "batch %s: a request failed", nm);
            continue;
        }
        size_t same = 0;
        while (same < alone[0].tokens.size() && same < both[1].tokens.size() && alone[0].tokens[same] == both[1].tokens[same]) ++same;
        std::string why;
        const bool w = walk(*toy, both[0].tokens, true, &why);
        std::printf("  %s: free alone %zu tokens, beside the constrained %zu (%s); constrained %zu tokens, %d masked rows: \"%s\"\n", nm,
                    alone[0].tokens.size(), both[1].tokens.size(),
                    alone[0].tokens == both[1].tokens ? "the same tokens" : std::format("differ at {}", same).c_str(), both[0].tokens.size(),
                    both[0].masked, shown(tok, both[0].tokens, 100).c_str());
        ck.expect(alone[0].tokens == both[1].tokens && alone[0].finish == both[1].finish && both[1].masked == 0,
                  "batch %s: the free slot's tokens beside a constrained one differ from its run alone (at token %zu)", nm, same);
        ck.expect(w && both[0].finish == engine::kFinishStop && both[0].masked > 0, "batch %s: constrained slot: %s, finish %d", nm,
                  w ? "allowed" : why.c_str(), both[0].finish);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> groups(argv + 1, argv + argc);
    if (const auto u = std::find(groups.begin(), groups.end(), "ultra"); u != groups.end()) {
        g_ultra = true;
        groups.erase(u);
        if (groups.empty()) groups = {"single"};
    }
    if (groups.empty()) groups = {"cpu", "single", "batch"};
    for (const std::string& g : groups)
        if (g != "cpu" && g != "single" && g != "batch" && g != "rsdist")
            return std::printf("unknown group %s (cpu, single, batch, rsdist)\n", g.c_str()), 2;
    const auto t0 = Clock::now();
    text::Tokenizer tok;
    std::string err;
    const std::string model = model::dev_model_dir();
    if (!tok.load(model, &err)) return std::printf("ERROR: tokenizer (%s): %s\n", model.c_str(), err.c_str()), 1;
    const Alphabet al = alphabet(tok);
    Checks ck;
    const bool gpu = std::find_if(groups.begin(), groups.end(), [](const std::string& g) { return g != "cpu"; }) != groups.end();
    if (std::find(groups.begin(), groups.end(), "cpu") != groups.end()) test_cpu(tok, al, ck);
    if (gpu) {
        engine::CoreOptions o;
        o.slots = 2;
        o.max_context = 4096;
        o.kv_gib = 0.5;
        o.wide = 128;
        o.multi_draft = true;   // the batch group's two drafted slots
        if (g_ultra) {          // the server's --ultra (engine.cpp kUltraAccept*); block verification is always on
            o.ultra_accept_k = 3, o.ultra_accept_alpha = 0.1;
            o.ultra_accept_sampled_k = 3, o.ultra_accept_sampled_alpha = 0.1;
        }
        o.verbose = false;
        engine::Core::pin_launch_thread();
        const auto t = Clock::now();
        auto core = engine::Core::open(o, &err);
        if (!core) return std::printf("ERROR: %s\n", err.c_str()), 1;
        std::printf("engine ready in %.1f s (%s, approximate head unless NIBBLER_HEAD_APPROX=0, wide rounds %d%s)\n", secs(t),
                    engine::stage_name(core->stage2()).c_str(), core->wide_rows(),
                    g_ultra ? ", Ultra's lossy acceptance and block verification" : "");
        if (g_ultra && std::find(groups.begin(), groups.end(), "batch") != groups.end())
            return std::printf("ERROR: batch is not run with ultra\n"), 2;
        if (!core->masks()) return std::printf("ERROR: the core has no masked rows (stage-2 head off)\n"), 1;
        if (std::find(groups.begin(), groups.end(), "single") != groups.end()) test_single(*core, tok, al, ck);
        if (std::find(groups.begin(), groups.end(), "batch") != groups.end()) test_batch(*core, tok, al, ck);
        if (std::find(groups.begin(), groups.end(), "rsdist") != groups.end()) test_rsdist(*core, tok, al);
    }
    std::printf("%d checks passed, %d failed (%.1f s)\nRESULT %s\n", ck.passed, ck.failed, secs(t0), ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}
