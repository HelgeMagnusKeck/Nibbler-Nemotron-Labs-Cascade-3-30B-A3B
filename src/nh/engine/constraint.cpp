// constraint.cpp - see constraint.h: the walk through a request's rules and the CPU side of the sampler.
#include "src/nh/engine/constraint.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <utility>

namespace fp4::nh {

bool ends_in_thinking(std::span<const int32_t> ids) {
    for (size_t i = ids.size(); i-- > 0;) {
        if (ids[i] == kThinkId) return true;
        if (ids[i] == kThinkEndId) return false;
    }
    return false;
}

void Constraint::start(const RequestSpec::GrammarSpec& grammar, std::shared_ptr<const chat::CallNames> names, bool thinking) {
    using Start = RequestSpec::GrammarSpec::Start;
    names_ = names && !names->empty() ? std::move(names) : nullptr;
    name_state_ = 0;
    program_ = grammar.program;
    state_.reset();
    when_ = grammar.start;
    trigger_ = grammar.trigger;
    finished_ = false;
    gram_ = Gram::off;
    if (!program_) return;
    if (when_ != Start::now && thinking) {
        gram_ = Gram::wait;
    } else if (when_ == Start::on_trigger) {
        gram_ = Gram::idle;
    } else {
        state_ = program_->start();
        gram_ = Gram::bound;
    }
}

void Constraint::grammar_step(int32_t id) {   // the states that refuse nothing
    using Start = RequestSpec::GrammarSpec::Start;
    if (gram_ == Gram::wait && id == kThinkEndId) {
        if (when_ == Start::on_trigger) {
            gram_ = Gram::idle;
        } else {
            state_ = program_->start();
            gram_ = Gram::bound;
        }
    } else if (gram_ == Gram::idle && id == trigger_) {
        state_ = program_->start();
        gram_ = Gram::bound;
    }
}

bool Constraint::take(int32_t id) {
    if (names_) {
        const int32_t n = names_->next(name_state_, id);
        if (n == chat::CallNames::kDead) return false;
        if (n == chat::CallNames::kDone) names_ = nullptr;
        else name_state_ = n;
        return true;
    }
    if (finished_) return true;   // what follows the end in the same round is dropped by the caller
    if (gram_ != Gram::bound) {
        grammar_step(id);
        return true;
    }
    if (!state_->accept(id)) return false;
    if (state_->done()) {
        state_.reset();
        if (when_ == RequestSpec::GrammarSpec::Start::on_trigger) {
            gram_ = Gram::idle;
        } else {
            gram_ = Gram::off;
            finished_ = true;
        }
    }
    return true;
}

int Constraint::admit(std::span<const int32_t> drafts) {
    const int n = static_cast<int>(drafts.size());
    int i = 0;
    if (names_) {
        for (int s = name_state_; i < n; ++i) {
            const int32_t t = names_->next(s, drafts[static_cast<size_t>(i)]);
            if (t == chat::CallNames::kDead) return i;
            if (t == chat::CallNames::kDone) return i + 1;
            s = t;
        }
        return i;
    }
    switch (gram_) {
    case Gram::off: return n;
    case Gram::wait:
    case Gram::idle: {
        const int32_t turn = gram_ == Gram::wait ? kThinkEndId : trigger_;
        for (; i < n; ++i)
            if (drafts[static_cast<size_t>(i)] == turn) return i + 1;
        return n;
    }
    case Gram::bound: break;
    }
    const int cap = std::min(n, grammar::kMaxRollback);
    while (i < cap && state_->accept(drafts[static_cast<size_t>(i)])) {
        ++i;
        if (state_->done()) break;
    }
    state_->rollback(i);
    return i;
}

std::span<const int32_t> Constraint::allowed() {
    if (names_) return names_->allowed(name_state_);
    if (gram_ != Gram::bound) return {};
    if (bits_.empty()) bits_.resize(static_cast<size_t>(grammar::kMaskWords));
    if (state_->fill(bits_, list_, 1024) < 0) {
        list_.clear();
        for (size_t w = 0; w < bits_.size(); ++w)
            for (uint32_t b = bits_[w]; b; b &= b - 1) list_.push_back(static_cast<int32_t>(w * 32) + std::countr_zero(b));
    }
    return list_;
}

namespace {

// Philox4x32-10, first word of counter (n, 1, 0, 0): the GPU sampler's generator (sample.cu) on a counter it never uses.
uint32_t philox(uint64_t seed, uint32_t n) {
    uint32_t c0 = n, c1 = 1, c2 = 0, c3 = 0;
    uint32_t k0 = static_cast<uint32_t>(seed), k1 = static_cast<uint32_t>(seed >> 32);
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = 0xD2511F53ull * c0, p1 = 0xCD9E8D57ull * c2;
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32), hi1 = static_cast<uint32_t>(p1 >> 32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = static_cast<uint32_t>(p1);
        c2 = hi0 ^ c3 ^ k1;
        c3 = static_cast<uint32_t>(p0);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c0;
}

struct Cand {
    float v;
    int32_t id;
};
bool better(const Cand& a, const Cand& b) { return a.v > b.v || (a.v == b.v && a.id < b.id); }

}  // namespace

int32_t resample(std::span<const float> logits, std::span<const int32_t> allowed, const SampleParams& p,
                 std::span<const int32_t> window, uint32_t n) {
    std::vector<Cand> c;
    c.reserve(allowed.size());
    for (const int32_t id : allowed) {
        const float v = id >= 0 && static_cast<size_t>(id) < logits.size() ? logits[static_cast<size_t>(id)] : -INFINITY;
        if (v > -INFINITY) c.push_back({v, id});   // NaN: never
    }
    if (c.empty()) return -1;
    const size_t nc = std::min(c.size(), static_cast<size_t>(kSampleCandidates));
    std::partial_sort(c.begin(), c.begin() + static_cast<ptrdiff_t>(nc), c.end(), better);
    c.resize(nc);
    if (p.last_n != 0 && (p.repetition != 1.0f || p.frequency != 0.0f || p.presence != 0.0f)) {
        const size_t w = p.last_n < 0 ? window.size() : std::min(window.size(), static_cast<size_t>(p.last_n));
        const std::span<const int32_t> last = window.subspan(window.size() - w);
        for (Cand& x : c) {
            const auto k = std::count(last.begin(), last.end(), x.id);
            if (k == 0) continue;
            x.v = x.v <= 0.0f ? x.v * p.repetition : x.v / p.repetition;
            x.v -= static_cast<float>(k) * p.frequency + p.presence;
        }
        std::sort(c.begin(), c.end(), better);
    }
    if (!(p.temperature > 0.0f)) return c[0].id;
    size_t keep = p.top_k <= 0 ? nc : std::min(nc, static_cast<size_t>(p.top_k));
    std::vector<float> e(keep);
    float sum = 0.0f;
    for (size_t i = 0; i < keep; ++i) sum += e[i] = std::exp((c[i].v - c[0].v) / p.temperature);
    if (p.top_p < 1.0f) {
        float acc = 0.0f;
        size_t i = 0;
        while (i + 1 < keep && (acc += e[i]) < p.top_p * sum) ++i;
        keep = i + 1;
    }
    if (p.min_p > 0.0f)
        while (keep > 1 && e[keep - 1] < p.min_p) --keep;
    float mass = 0.0f;
    for (size_t i = 0; i < keep; ++i) mass += e[i];
    const float target = static_cast<float>(philox(p.seed, n) >> 8) * (1.0f / 16777216.0f) * mass;
    float acc = 0.0f;
    for (size_t i = 0; i < keep; ++i)
        if ((acc += e[i]) > target) return c[i].id;
    return c[keep - 1].id;
}

float logprob_of(std::span<const float> logits, int32_t id) {
    float m = -INFINITY;
    for (const float v : logits) m = v > m ? v : m;
    double s = 0;
    for (const float v : logits)
        if (v > -INFINITY) s += std::exp(static_cast<double>(v) - m);
    return logits[static_cast<size_t>(id)] - m - static_cast<float>(std::log(s));
}

}  // namespace fp4::nh
