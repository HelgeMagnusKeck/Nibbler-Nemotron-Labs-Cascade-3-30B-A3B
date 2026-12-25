// dflash_tests.cpp - nh_dflash_tests: the DFlash 2 drafter (src/nh/dflash) without the target. golden.bin holds 40
// positions of a real reply (ids, hidden states) and the numpy forward's drafts (tools/ref/dflash2_golden.py); the test
// feeds them row by row, all at once, after going back, across the end of the ring, through the prompt path and for
// several sequences in one pass. Needs the drafter's folder and the checkpoint (src/model/devdirs.h), for its embedding
// and head; about 10 s. NIBBLER_DFLASH_STAGES=1: also where the time of a pass goes, by stage.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <vector>

#include "src/model/devdirs.h"
#include "src/model/model.h"
#include "src/nh/dflash/dflash.h"
#include "src/nh/kernels.h"
#include "src/nh/machine.h"
#include "src/nh/quant.h"

using namespace fp4;
using namespace fp4::nh;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));        \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

namespace {

int failed = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failed += ok ? 0 : 1;
}
template <class T>
T must(Result<T> r) {
    if (!r) {
        std::printf("FAIL  %s\n", r.error().message.c_str());
        std::exit(1);
    }
    return std::move(*r);
}
void must(Result<void> r) {
    if (!r) {
        std::printf("FAIL  %s\n", r.error().message.c_str());
        std::exit(1);
    }
}

std::vector<uint16_t> read_tensor(const model::TensorIndex& ix, const char* name) {
    const auto* t = ix.find(name);
    if (!t) return {};
    std::vector<uint16_t> v(t->bytes / 2);
    std::ifstream f(ix.files()[t->file], std::ios::binary);
    f.seekg(static_cast<std::streamoff>(t->offset));
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(t->bytes));
    return v;
}
template <class T>
std::vector<T> read(std::ifstream& f, size_t n) {
    std::vector<T> v(n);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
    return v;
}
float half_value(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp(static_cast<float>(m), -24) : std::ldexp(static_cast<float>(1024 + m), e - 25);
    return (h & 0x8000) ? -v : v;
}
// RMS of a - b over the RMS of b.
double off(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    double d = 0, s = 0;
    for (size_t i = 0; i < b.size(); ++i) {
        const double x = half_value(a[i]), y = half_value(b[i]);
        d += (x - y) * (x - y), s += y * y;
    }
    return std::sqrt(d / s);
}

struct Block {
    df::Out o;
    std::vector<uint16_t> h;   // the final hidden states [8][kHidden]
};
int equal(const Block& a, const Block& b) {
    int n = 0;
    while (n < df::kDDrafts && a.o.token[n] == b.o.token[n]) ++n;
    return n;
}

struct Bench {
    int n = 0, first = 0;
    std::vector<int32_t> ids, lids;
    std::vector<float> taps;    // [n][6][kHidden]
    int *dids = nullptr, *dpos = nullptr;
    float* x = nullptr;
    cudaStream_t s = nullptr;
    DFlash* d = nullptr;

    void ids_at(int base) const { CK(cudaMemcpy(dids + base, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice)); }
    void feed(int base, int p) const {   // what a decode step at position p leaves behind
        set_pos(dpos, base + p, s);
        for (int k = 0; k < df::kDTaps; ++k) {
            CK(cudaMemcpyAsync(x, taps.data() + (static_cast<size_t>(p) * df::kDTaps + k) * kHidden, kHidden * 4, cudaMemcpyHostToDevice, s));
            d->tap(lids[static_cast<size_t>(k)], x, 1, s);
            CK(cudaStreamSynchronize(s));
        }
        must(d->keep_up(base + p + 1));
        set_pos(dpos, base + p + 1, s);
    }
    Block draft(int base, int p) const {
        Block b;
        b.o = *must(d->draft(base + p));
        b.h.resize(static_cast<size_t>(df::kDBlock) * kHidden);
        CK(cudaMemcpy(b.h.data(), d->hidden(), b.h.size() * 2, cudaMemcpyDeviceToHost));
        return b;
    }
};

}  // namespace

int main() {
    const std::string drafter = model::dev_drafter_dir();
    if (!std::filesystem::exists(std::filesystem::path(drafter) / "config.json")) {
        std::printf("FAIL  no drafter in %s, set NIBBLER_DRAFTER_DIR\n", drafter.c_str());
        return 1;
    }
    Bench b;
    CK(cudaStreamCreateWithFlags(&b.s, cudaStreamNonBlocking));
    std::string path = __FILE__;
    path = path.substr(0, path.find_last_of("/\\") + 1) + "golden.bin";
    std::ifstream f(path, std::ios::binary);
    const auto hdr = read<int32_t>(f, 3);
    if (!f || hdr[1] != df::kDTaps) { std::printf("FAIL  cannot read %s\n", path.c_str()); return 1; }
    b.n = hdr[0], b.first = hdr[2];
    const size_t n = static_cast<size_t>(b.n), anchors = static_cast<size_t>(b.n - b.first + 1);
    b.lids = read<int32_t>(f, df::kDTaps);
    b.ids = read<int32_t>(f, n + 1);
    const auto scale = read<float>(f, n * df::kDTaps);
    const auto q = read<int8_t>(f, n * df::kDTaps * kHidden);
    const auto want_tok = read<int32_t>(f, anchors * df::kDDrafts);
    const auto want_p = read<float>(f, anchors * df::kDDrafts);
    const auto want_h = read<uint16_t>(f, static_cast<size_t>(df::kDBlock) * kHidden);
    if (!f) { std::printf("FAIL  %s is cut short\n", path.c_str()); return 1; }
    b.taps.resize(q.size());
    for (size_t i = 0; i < q.size(); ++i) b.taps[i] = q[i] * scale[i / kHidden];

    // the target's part: embedding and head
    auto ix = model::TensorIndex::open(model::dev_model_dir());
    if (!ix) { std::printf("FAIL  %s\n", ix.error().message.c_str()); return 1; }
    const std::vector<uint16_t> emb = read_tensor(*ix, "backbone.embeddings.weight"), head = read_tensor(*ix, "lm_head.weight");
    if (emb.empty() || head.empty()) { std::printf("FAIL  no embedding or head in the checkpoint\n"); return 1; }
    uint16_t* demb;
    CK(cudaMalloc(&demb, emb.size() * 2));
    CK(cudaMemcpy(demb, emb.data(), emb.size() * 2, cudaMemcpyHostToDevice));
    R8 lm{nullptr, nullptr, nvfp4_gscale(bf16_absmax(head.data(), static_cast<int64_t>(head.size()))), kVocab, kHidden};
    std::vector<uint8_t> hq(r8_bytes(kVocab, kHidden));
    quant_bf16_r8(head.data(), kVocab, kHidden, lm.gscale, 0, kVocab, hq.data(), hq.data() + r8_nib_bytes(kVocab, kHidden));
    uint8_t* dh;
    CK(cudaMalloc(&dh, hq.size()));
    CK(cudaMemcpy(dh, hq.data(), hq.size(), cudaMemcpyHostToDevice));
    lm.nib = dh, lm.scl = dh + r8_nib_bytes(kVocab, kHidden);
    constexpr int kSlots = nh::kRowSteps ? 8 : 1;
    constexpr size_t kStride = 2 * df::kDRing;   // of the ids, slot by slot
    CK(cudaMalloc(&b.dids, kSlots * kStride * 4));
    CK(cudaMalloc(&b.dpos, 4));
    CK(cudaMalloc(&b.x, n * kHidden * 4));

    must(DFlash::check(drafter));
    auto d = must(DFlash::load(drafter, b.s, kSlots));
    b.d = d.get();
    must(d->bind({demb, lm, b.dids, b.dpos, kStride}));

    // row by row, a pass after every row from `first` on
    std::vector<Block> ref(n + 1);
    b.ids_at(0);
    int same = 0, first_same = 0, agree = 0;
    double dp = 0;
    for (int p = 0; p < b.n; ++p) {
        b.feed(0, p);
        if (p + 1 < b.first) continue;
        const Block& r = ref[static_cast<size_t>(p) + 1] = b.draft(0, p + 1);
        const size_t at = static_cast<size_t>(p + 1 - b.first) * df::kDDrafts;
        bool path_same = true;
        for (size_t j = 0; j < df::kDDrafts; ++j) {
            const bool eq = r.o.token[j] == want_tok[at + j];
            same += eq, first_same += j == 0 && eq;
            path_same &= eq;
            if (path_same) dp += std::fabs(r.o.p[j] - want_p[at + j]), ++agree;
        }
    }
    const double tokens = static_cast<double>(same) / static_cast<double>(want_tok.size());
    const double firsts = static_cast<double>(first_same) / static_cast<double>(anchors);
    const Block& last = ref[n];
    // The engine rounds the weights with a matrix scale of its own, so near-ties fall differently: against the BF16
    // drafter numpy's own 4-bit form keeps 0.84 of the tokens and 0.98 of the first drafts.
    check(off(last.h, want_h) < 0.10, std::format("final hidden states against numpy: {:.1f} % off (limit 10)", 100 * off(last.h, want_h)));
    check(tokens > 0.75 && firsts > 0.85, std::format("drafts against numpy over {} positions: {:.2f} of the tokens equal (0.75), "
                                                      "{:.2f} of the first ones (0.85)", anchors, tokens, firsts));
    check(dp / agree < 0.05, std::format("confidences of equal drafts: {:.3f} apart in the mean (limit 0.05)", dp / agree));

    // all rows waiting, then one pass
    d->reset();
    for (int p = 0; p < b.n; ++p) b.feed(0, p);
    const Block once = b.draft(0, b.n);
    check(equal(once, last) == df::kDDrafts && once.h == last.h, "40 waiting rows taken in at once: the same block to the bit");

    // going back: the rows before stay, those after are written again
    d->restore(b.first + 5);
    set_pos(b.dpos, b.first + 5, b.s);
    const Block back = b.draft(0, b.first + 5);
    check(back.h == ref[static_cast<size_t>(b.first) + 5].h, "after going back: that position's block to the bit");
    for (int p = b.first + 5; p < b.n; ++p) b.feed(0, p);
    check(b.draft(0, b.n).h == last.h, "and forward again: the last block to the bit");

    // the same rows across the end of the ring
    const int base = df::kDRing - 17;
    b.ids_at(base);
    d->reset();
    d->forget(base);
    for (int p = 0; p < b.n; ++p) b.feed(base, p);
    const Block wrap = b.draft(base, b.n);
    check(off(wrap.h, last.h) < 0.01, std::format("across the ring's end: {:.2f} % off the same rows at 0 (limit 1)", 100 * off(wrap.h, last.h)));

    // the prompt path: 25 rows as a prompt, in one call and in two, the rest as decode steps
    constexpr int kPrompt = 25;
    std::vector<float> rows(static_cast<size_t>(kPrompt) * kHidden);
    auto read = [&](int p0, int end, int more) {
        must(d->prompt_begin(p0, end, more));
        for (size_t k = 0; k < df::kDTaps; ++k) {
            for (int p = p0; p < end; ++p)
                std::copy_n(b.taps.data() + (static_cast<size_t>(p) * df::kDTaps + k) * kHidden, kHidden, rows.data() + static_cast<size_t>(p - p0) * kHidden);
            CK(cudaMemcpyAsync(b.x, rows.data(), static_cast<size_t>(end - p0) * kHidden * 4, cudaMemcpyHostToDevice, b.s));
            d->prompt_tap(b.lids[k], b.x, p0, end - p0);
            CK(cudaStreamSynchronize(b.s));
        }
        d->prompt_end();
    };
    d->reset();
    b.ids_at(0);
    read(0, kPrompt, 0);
    for (int p = kPrompt; p < b.n; ++p) b.feed(0, p);
    const Block prompt = b.draft(0, b.n);
    check(off(prompt.h, last.h) < 0.02, std::format("rows through the prompt path: {:.2f} % off the decode path's (limit 2)", 100 * off(prompt.h, last.h)));
    d->reset();
    read(0, 15, kPrompt - 15);
    read(15, kPrompt, 0);
    for (int p = kPrompt; p < b.n; ++p) b.feed(0, p);
    const Block parts = b.draft(0, b.n);
    check(off(parts.h, prompt.h) < 0.001, std::format("the prompt in two calls: {:.3f} % off one (limit 0.1)", 100 * off(parts.h, prompt.h)));

    // other ids brought back below position 20: nothing of the rings may count, only the rows after it do
    d->forget(20);
    for (int p = 20; p < b.n; ++p) b.feed(0, p);
    const Block cut = b.draft(0, b.n);
    d->reset();
    must(d->prompt_begin(0, 20, 0));   // other rows below it
    CK(cudaMemsetAsync(b.x, 0, 20ull * kHidden * 4, b.s));
    for (const int l : b.lids) d->prompt_tap(l, b.x, 0, 20);
    d->prompt_end();
    d->forget(20);
    for (int p = 20; p < b.n; ++p) b.feed(0, p);
    check(b.draft(0, b.n).h == cut.h && cut.h != last.h, "after forgetting what lies before a position: the later rows alone");
    d->forget(b.n);
    const Block none = b.draft(0, b.n);
    check(std::all_of(none.o.p, none.o.p + df::kDDrafts, [](float p) { return p >= 0.0f && p <= 1.0f; }), "a pass without any context: confidences are numbers");

    if constexpr (nh::kRowSteps) {   // several slots at once, each at a place of its own: to the bit what each gets alone
        int* const ids0 = b.dids;
        const auto ends = [&](int s) { return b.n - 3 * s; };
        std::vector<Block> alone(kSlots);
        const auto fill = [&](int s) {
            d->use(s);
            b.dids = ids0 + static_cast<size_t>(s) * kStride;
            b.ids_at(0);
            d->reset();
            if (s == 3) d->forget(9);   // one that knows less than the others
            for (int p = s == 3 ? 9 : 0; p < ends(s); ++p) b.feed(0, p);
        };
        for (int s = 0; s < kSlots; ++s) fill(s), alone[static_cast<size_t>(s)] = b.draft(0, ends(s));
        for (const int many : {1, 2, 3, 5, 8}) {
            std::vector<DFlash::Ask> asks;
            std::vector<df::Out> out(static_cast<size_t>(many));
            for (int i = 0; i < many; ++i) {
                const int s = (3 * i + many) % kSlots;
                if (i % 2 == 0) fill(s);   // its last rows still wait; the others' were taken in
                asks.push_back({s, ends(s), b.ids[static_cast<size_t>(ends(s))]});
            }
            must(d->draft_many(asks, out));
            int ok = 0;
            for (size_t i = 0; i < asks.size(); ++i) ok += std::memcmp(&out[i], &alone[static_cast<size_t>(asks[i].slot)].o, sizeof out[i]) == 0;
            check(ok == many, std::format("a pass for {} slots: {} of them draft as alone, to the bit", many, ok));
        }
        std::vector<DFlash::Ask> asks;
        std::vector<df::Out> out(kSlots);
        for (int s = 0; s < kSlots; ++s) {
            asks.push_back({s, ends(s), 0});
            const auto a = std::chrono::steady_clock::now();
            for (int i = 0; i < 100; ++i) must(d->draft_many(asks, out));
            std::printf("a pass for %d slots: %.2f ms\n", s + 1, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / 100);
        }
        d->use(0);
        b.dids = ids0;
        b.ids_at(0);
    }

    {   // what a long prompt pays for the drafter: its last kDWindow rows
        float* x = nullptr;
        CK(cudaMalloc(&x, static_cast<size_t>(df::kDWindow) * kHidden * 4));
        CK(cudaMemset(x, 0, static_cast<size_t>(df::kDWindow) * kHidden * 4));
        double ms[3];
        for (double& t : ms) {
            d->reset();
            const auto a = std::chrono::steady_clock::now();
            must(d->prompt_begin(0, df::kDWindow, 0));
            for (int l = 0; l < kLayers; ++l) d->prompt_tap(l, x, 0, df::kDWindow);
            d->prompt_end();
            CK(cudaStreamSynchronize(b.s));
            t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
        }
        std::sort(ms, ms + 3);
        std::printf("a prompt's last %d rows: %.1f ms\n", df::kDWindow, ms[1]);
        CK(cudaFree(x));
        d->reset();
        for (int p = 0; p < b.n; ++p) b.feed(0, p);
    }

    std::printf("memory: %.0f MB on the GPU, %.0f MB pinned\n", static_cast<double>(d->gpu_bytes(kSlots)) / 1e6, static_cast<double>(d->host_bytes()) / 1e6);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 200; ++i) must(d->draft(b.n));
    std::printf("a pass: %.2f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 200);
    if (std::getenv("NIBBLER_DFLASH_STAGES") != nullptr) {
        std::printf("%s", must(d->profile(b.n, 200)).c_str());
        set_pos(b.dpos, df::kDWindow + 100, b.s);
        d->forget(0);   // the window full: the rings hold anything, which is no matter for the time
        must(d->draft(df::kDWindow + 100));
        std::printf("with a full window, %s", must(d->profile(df::kDWindow + 100, 200)).c_str());
        for (int blocks = 2; blocks <= kSlots; blocks *= 2)
            std::printf("for %d slots, windows full, %s", blocks, must(d->profile(df::kDWindow + 100, 200, blocks)).c_str());
    }
    std::printf("%s (%d failed)\n", failed == 0 ? "PASS" : "FAIL", failed);
    return failed == 0 ? 0 : 1;
}
