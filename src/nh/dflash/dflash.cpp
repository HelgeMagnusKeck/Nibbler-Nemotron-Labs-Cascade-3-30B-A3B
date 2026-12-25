// dflash.cpp - loading the DFlash 2 drafter and running it (dflash.h): BF16 matrices to R8 (4 bits, the target's own
// form; in numpy the drafts kept stay the same: 1.72 / 2.44 of 7 against 1.73 / 2.44 in BF16), one CUDA graph per
// pass, and the bookkeeping of which positions the rings hold.
#include "src/nh/dflash/dflash.h"

#ifdef _WIN32
#include <windows.h>
#else
#include "src/sys/linux.h"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "src/json/json.h"
#include "src/model/model.h"
#include "src/nh/gemm/gemm.h"
#include "src/nh/machine.h"
#include "src/nh/quant.h"

namespace fp4::nh {

using namespace df;

namespace {

Result<void> ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) return fail("the drafter, {}: {}", what, cudaGetErrorString(e));
    return {};
}
#define CK(x) FP4_TRY(ck((x), #x))

constexpr int kPiece = 512;   // rows of a prompt per product
constexpr int64_t kBook = static_cast<int64_t>(kVocab) * kDRank;   // of one of the selector's tables

void parallel(int n, const std::function<void(int)>& fn) {
    std::atomic<int> next{0};
    std::vector<std::thread> th;
    for (int t = 0; t < std::min(n, 16); ++t)
        th.emplace_back([&] {
            for (int i; (i = next.fetch_add(1)) < n;) fn(i);
        });
    for (auto& t : th) t.join();
}

#ifdef _WIN32
struct MappedFile {
    HANDLE file = INVALID_HANDLE_VALUE, map = nullptr;
    const uint8_t* base = nullptr;
    ~MappedFile() {
        if (base) UnmapViewOfFile(base);
        if (map) CloseHandle(map);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    }
    bool open(const std::filesystem::path& p) {
        file = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (map) base = static_cast<const uint8_t*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
        return base != nullptr;
    }
};
#else
using sys::MappedFile;
#endif

}  // namespace

Result<void> DFlash::check(const std::filesystem::path& dir) {
    std::ifstream f(dir / "config.json", std::ios::binary);
    if (std::error_code ec; f && !std::filesystem::exists(dir / "model.safetensors", ec)) return fail("no model.safetensors in {}", dir.string());
    if (!f) return fail("no config.json in {}", dir.string());
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    json::Document doc;
    if (!doc.parse(text, {.max_depth = 16, .max_nodes = 1u << 14})) return fail("{}: config.json is not JSON", dir.string());
    const json::Value& c = doc.root();
    const json::Value& d = c["dflash_config"];
    auto is = [](const json::Value& v, int want) { return v.as_double() == want; };
    bool ok = is(c["hidden_size"], kHidden) && is(c["num_hidden_layers"], kDLayers) && is(c["intermediate_size"], kDInter) &&
              is(c["num_attention_heads"], kQHeads) && is(c["num_key_value_heads"], kKVHeads) && is(c["head_dim"], kHeadDim) &&
              is(c["block_size"], kDBlock) && is(c["vocab_size"], kVocab) && is(c["sliding_window"], kDWindow) &&
              is(c["rope_theta"], 10000000) && is(d["mask_token_id"], kDMask) && is(d["selector_top_k"], kDTop) &&
              is(d["selector_rank"], kDRank) && is(d["conv_kernel_size"], 2) && is(d["conv_group_size"], 16) &&
              d["target_layer_ids"].size() == kDTaps;
    for (int k = 0; ok && k < kDTaps; ++k) ok = is(d["target_layer_ids"][static_cast<size_t>(k)], kDTapLayer[k]);
    if (!ok)
        return fail("{} is not the drafter this server knows (latencylabs Nemotron-Labs-Cascade-3-30B-A3B-DFlash2: 5 layers, "
                    "MLP 4096, taps 1 5 19 29 41 51)", dir.string());
    return {};
}

DFlash::~DFlash() {
    for (const Slot& q : slot_) {
        if (q.pass) cudaGraphExecDestroy(q.pass);
        if (q.commit) cudaGraphExecDestroy(q.commit);
    }
    for (cudaGraphExec_t g : many_)
        if (g) cudaGraphExecDestroy(g);
    if (mem_) cudaFree(mem_);
    if (books_) cudaFreeHost(books_);
    if (in_) cudaFreeHost(in_);
    if (out_) cudaFreeHost(out_);
    if (many_in_) cudaFreeHost(many_in_);
}

// One block of memory, laid out twice: first to count (mem_ still null), then to place.
uint64_t DFlash::lay() {
    uint64_t used = 0;
    auto take = [&](auto*& p, uint64_t count) {
        using T = std::remove_reference_t<decltype(*p)>;
        if (mem_) p = reinterpret_cast<std::remove_const_t<T>*>(mem_ + used);
        used += (count * sizeof(T) + 255) & ~uint64_t(255);
    };
    auto take_r8 = [&](Prod& m, int n, int k) {
        m.n = n;
        take(m.nib, r8_nib_bytes(n, k));
        take(m.scl, r8_scl_bytes(n, k));
    };
    for (Layer& l : l_) {
        take_r8(l.kpa, kDDyn, kHidden);
        take_r8(l.q, kQDim, kHidden);
        take_r8(l.o, kHidden, kQDim);
        take_r8(l.kpm, kDDyn, kHidden);
        take_r8(l.gu, 2 * kDInter, kHidden);
        take_r8(l.down, kHidden, kDInter);
        take(l.norm_in, kHidden);
        take(l.norm_post, kHidden);
        take(l.qn, kHeadDim);
        take(l.base_a, 4 * kHidden);
        take(l.base_m, 4 * kHidden);
    }
    // fc: one matrix per tap, side by side, so a prompt can take them one at a time
    fc_.n = kHidden;
    take(fc_.nib, kDTaps * r8_nib_bytes(kHidden, kHidden));
    take(fc_.scl, kDTaps * r8_scl_bytes(kHidden, kHidden));
    take_r8(kv_all_, kDLayers * kDKv, kHidden);
    take_r8(hproj_, kDRank, kHidden);
    take(norm_ctx_, kHidden);
    take(norm_, kHidden);
    take(kn_, kDLayers * kHeadDim);
    take(freq_, kHeadDim / 2);
    take(ctl_, 1);
    take(taps_, slot_.size() * kDTapHalves);
    take(rings_, slot_.size() * kDLayers * kDRingHalves);
    // what a pass works in: 8 rows a block
    const uint64_t blocks = slot_.size() > 1 ? static_cast<uint64_t>(many_blocks(static_cast<int>(slot_.size()))) : 1;
    const uint64_t rows = blocks * kDBlock, drafts = blocks > 1 ? rows : kDDrafts;
    take(tab_, 1);
    take(resid_, rows * kHidden);
    take(dyn_, kDSplitsDyn * rows * kDDyn);
    take(qf_, rows * kQDim);
    take(kvf_, rows * kDKv);
    take(o_, kDSplitsOut * rows * kHidden);
    take(part_, static_cast<uint64_t>(kDSplits) * kKVHeads * rows * kDPart);
    take(logits_, drafts * kDHead);
    take(g_, drafts * kDRank);
    take(cv_, drafts * kDChunks * kDTop);
    take(ci_, drafts * kDChunks * kDTop);
    take(val_, drafts * kDTop);
    take(cid_, drafts * kDTop);
    take(ctx_, kDTaps * rows * kHidden);
    take(ckv_, rows * kDLayers * kDKv);
    take(x_, rows * kHidden);
    take(y_, rows * kHidden);
    take(cx_, rows * kHidden);
    take(qh_, rows * kQDim);
    take(att_, rows * kQDim);
    take(act_, rows * kDInter);
    static_assert(kDCommit == kDBlock);
    take(acc_, static_cast<uint64_t>(kDWindow) * kHidden);
    take(pkv_, static_cast<uint64_t>(kPiece) * kDLayers * kDKv);
    take(ph_, static_cast<uint64_t>(kPiece) * kHidden);
    return used;
}

uint64_t DFlash::gpu_bytes(int slots) { return DFlash(slots).lay(); }
uint64_t DFlash::host_bytes() { return 2 * kBook * 2; }

Result<std::unique_ptr<DFlash>> DFlash::load(const std::filesystem::path& dir, cudaStream_t s, int slots) {
    FP4_TRY(check(dir));
    auto idx = model::TensorIndex::open(dir);
    if (!idx) return std::unexpected(idx.error());
    std::vector<MappedFile> files(idx->files().size());
    for (size_t i = 0; i < files.size(); ++i)
        if (!files[i].open(idx->files()[i])) return fail("cannot read {}", idx->files()[i].string());
    std::string missing;
    auto tensor = [&](const std::string& name, int64_t count) -> const uint16_t* {
        const auto* t = idx->find(name);
        if (t && t->dtype == model::DType::bf16 && t->elements() == count) return reinterpret_cast<const uint16_t*>(files[t->file].base + t->offset);
        if (missing.empty()) missing = name;
        return nullptr;
    };

    std::unique_ptr<DFlash> d(new DFlash(slots));
    d->s_ = s;
    const uint64_t bytes = d->lay();
    CK(cudaMalloc(&d->mem_, bytes));
    CK(cudaMemset(d->mem_, 0, bytes));
    d->lay();

    std::vector<uint8_t> tmp;
    std::vector<uint8_t> out;
    // rows of BF16 [n][k] parts -> one R8 matrix; `turns`: the parts' groups of 8 rows in turn instead of one after
    // the other
    struct PartIn { const uint16_t* w; int n; };
    auto put = [&](Prod& m, const std::vector<PartIn>& parts, int k, bool turns) -> Result<void> {
        for (const PartIn& p : parts)
            if (!p.w) return fail("the drafter's tensor {} is missing or not BF16 of the expected size", missing);
        float amax = 0;
        for (const PartIn& p : parts) {
            std::vector<float> mx(16);
            parallel(16, [&](int i) {
                const int64_t total = static_cast<int64_t>(p.n) * k, a = total * i / 16, b = total * (i + 1) / 16;
                mx[static_cast<size_t>(i)] = bf16_absmax(p.w + a, b - a);
            });
            amax = std::max(amax, *std::max_element(mx.begin(), mx.end()));
        }
        m.gscale = nvfp4_gscale(amax);
        const size_t gn = static_cast<size_t>(k / 16) * kR8Block, gs = static_cast<size_t>(k / 16) * kR8Scales;
        out.resize(r8_bytes(m.n, k));
        uint8_t *on = out.data(), *os = on + r8_nib_bytes(m.n, k);
        int base = 0;   // groups before this part
        for (size_t pi = 0; pi < parts.size(); ++pi) {
            const PartIn& p = parts[pi];
            tmp.resize(r8_bytes(p.n, k));
            uint8_t *tn = tmp.data(), *ts = tn + r8_nib_bytes(p.n, k);
            parallel(p.n / 8, [&](int g) {
                quant_bf16_r8(p.w, p.n, k, m.gscale, 8 * g, 8 * g + 8, tn, ts);
                const size_t to = turns ? g * parts.size() + pi : static_cast<size_t>(base + g);
                std::memcpy(on + to * gn, tn + g * gn, gn);
                std::memcpy(os + to * gs, ts + g * gs, gs);
            });
            base += p.n / 8;
        }
        CK(cudaMemcpy(const_cast<uint8_t*>(m.nib), on, r8_nib_bytes(m.n, k), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(const_cast<uint8_t*>(m.scl), os, r8_scl_bytes(m.n, k), cudaMemcpyHostToDevice));
        return {};
    };
    auto put_f32 = [&](const float* dst, const std::string& name, int count) -> Result<void> {
        const uint16_t* w = tensor(name, count);
        if (!w) return fail("the drafter's tensor {} is missing or not BF16 of the expected size", missing);
        std::vector<float> h(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) h[static_cast<size_t>(i)] = bf16_to_f32(w[i]);
        CK(cudaMemcpy(const_cast<float*>(dst), h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        return {};
    };

    std::vector<PartIn> kv;
    for (int i = 0; i < kDLayers; ++i) {
        Layer& l = d->l_[i];
        const std::string p = "layers." + std::to_string(i) + ".";
        auto w = [&](const char* rest, int n, int k) { return PartIn{tensor(p + rest, static_cast<int64_t>(n) * k), n}; };
        FP4_TRY(put(l.kpa, {w("attention_conv.kernel_projection.weight", kDDyn, kHidden)}, kHidden, false));
        FP4_TRY(put(l.q, {w("self_attn.q_proj.weight", kQDim, kHidden)}, kHidden, false));
        FP4_TRY(put(l.o, {w("self_attn.o_proj.weight", kHidden, kQDim)}, kQDim, false));
        FP4_TRY(put(l.kpm, {w("mlp_conv.kernel_projection.weight", kDDyn, kHidden)}, kHidden, false));
        FP4_TRY(put(l.gu, {w("mlp.gate_proj.weight", kDInter, kHidden), w("mlp.up_proj.weight", kDInter, kHidden)}, kHidden, true));
        FP4_TRY(put(l.down, {w("mlp.down_proj.weight", kHidden, kDInter)}, kDInter, false));
        FP4_TRY(put_f32(l.norm_in, p + "input_layernorm.weight", kHidden));
        FP4_TRY(put_f32(l.norm_post, p + "post_attention_layernorm.weight", kHidden));
        FP4_TRY(put_f32(l.qn, p + "self_attn.q_norm.weight", kHeadDim));
        FP4_TRY(put_f32(d->kn_ + i * kHeadDim, p + "self_attn.k_norm.weight", kHeadDim));
        FP4_TRY(put_f32(l.base_a, p + "attention_conv.base_kernel", 4 * kHidden));
        FP4_TRY(put_f32(l.base_m, p + "mlp_conv.base_kernel", 4 * kHidden));
        kv.push_back(w("self_attn.k_proj.weight", kKVDim, kHidden));
        kv.push_back(w("self_attn.v_proj.weight", kKVDim, kHidden));
    }
    FP4_TRY(put(d->kv_all_, kv, kHidden, false));
    for (int i = 0; i < kDLayers; ++i) {   // the block's own keys and values: the layer's rows of kv_all
        Prod& m = d->l_[i].kv;
        m = d->kv_all_;
        m.n = kDKv;
        m.nib += r8_nib_bytes(i * kDKv, kHidden);
        m.scl += r8_scl_bytes(i * kDKv, kHidden);
    }
    FP4_TRY(put(d->hproj_, {{tensor("candidate_selector.hidden_projection.weight", static_cast<int64_t>(kDRank) * kHidden), kDRank}}, kHidden, false));
    FP4_TRY(put_f32(d->norm_ctx_, "hidden_norm.weight", kHidden));
    FP4_TRY(put_f32(d->norm_, "norm.weight", kHidden));
    {
        double f[kHeadDim / 2];
        for (int i = 0; i < kHeadDim / 2; ++i) f[i] = std::pow(1e7, -2.0 * i / kHeadDim);
        CK(cudaMemcpy(const_cast<double*>(d->freq_), f, sizeof f, cudaMemcpyHostToDevice));
    }
    {   // fc [kHidden][kDTaps * kHidden]: columns of one tap at a time, one scale for all
        const uint16_t* w = tensor("fc.weight", static_cast<int64_t>(kHidden) * kDTaps * kHidden);
        if (!w) return fail("the drafter's tensor fc.weight is missing or not BF16 of the expected size");
        d->fc_.gscale = nvfp4_gscale(bf16_absmax(w, static_cast<int64_t>(kHidden) * kDTaps * kHidden));
        std::vector<uint16_t> col(static_cast<size_t>(kHidden) * kHidden);
        const uint64_t nb = r8_nib_bytes(kHidden, kHidden), sb = r8_scl_bytes(kHidden, kHidden);
        out.resize(nb + sb);
        for (int k = 0; k < kDTaps; ++k) {
            parallel(kHidden / 8, [&](int g) {
                for (int r = 8 * g; r < 8 * g + 8; ++r)
                    std::memcpy(col.data() + static_cast<size_t>(r) * kHidden, w + (static_cast<size_t>(r) * kDTaps + k) * kHidden, kHidden * 2);
                quant_bf16_r8(col.data(), kHidden, kHidden, d->fc_.gscale, 8 * g, 8 * g + 8, out.data(), out.data() + nb);
            });
            CK(cudaMemcpy(const_cast<uint8_t*>(d->fc_.nib) + k * nb, out.data(), nb, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(const_cast<uint8_t*>(d->fc_.scl) + k * sb, out.data() + nb, sb, cudaMemcpyHostToDevice));
        }
    }
    // The selector's tables stay in system memory: a pass reads 7 x 17 rows of 512 bytes of their 134 MB.
    CK(cudaHostAlloc(reinterpret_cast<void**>(&d->books_), host_bytes(), cudaHostAllocMapped | cudaHostAllocPortable));
    for (int k = 0; k < 2; ++k) {
        const uint16_t* w = tensor(k ? "candidate_selector.successor_codebook" : "candidate_selector.predecessor_codebook", kBook);
        if (!w) return fail("the drafter's tensor {} is missing or not BF16 of the expected size", missing);
        parallel(16, [&](int i) {
            const int64_t a = kBook * i / 16, b = kBook * (i + 1) / 16;
            std::memcpy(d->books_ + k * kBook + a, w + a, static_cast<size_t>(b - a) * 2);
        });
    }
    CK(cudaHostAlloc(reinterpret_cast<void**>(&d->in_), sizeof(In), cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(reinterpret_cast<void**>(&d->out_), kDMany * sizeof(Out), cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(reinterpret_cast<void**>(&d->many_in_), sizeof(ManyIn), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(d->in_, 0, sizeof(In));
    std::memset(d->out_, 0, kDMany * sizeof(Out));
    std::memset(d->many_in_, 0, sizeof(ManyIn));
    return d;
}

namespace {
template <class T> T* dev(T* p) {
    T* d = nullptr;
    cudaHostGetDevicePointer(reinterpret_cast<void**>(&d), p, 0);
    return d;
}
}  // namespace

// Behind a stage's launches, when profile() captures.
void DFlash::mark(const char* what, cudaStream_t s) {
    if (!stamps_) return;
    stamp(stamps_ + stages_.size(), s);
    stages_.push_back(what);
}

// The waiting taps' rows into every layer's ring.
void DFlash::enqueue_commit(cudaStream_t s) {
    Prod m = fc_;
    m.y = ctx_, m.ldy = kHidden;
    prod8_taps(m, taps(), ctl_, s);
    mark("commit fc", s);
    norm_rows(ctx_, norm_ctx_, kDCommit, cx_, s, kDTaps);
    mark("commit norm", s);
    m = kv_all_;
    m.y = ckv_, m.ldy = kDLayers * kDKv;
    prod8(m, nullptr, kHidden, cx_, kHidden, kDCommit, s);
    mark("commit kv", s);
    Heads h;
    h.kv = ckv_, h.ldkv = kDLayers * kDKv, h.kn = kn_, h.ring = rings(), h.layers = kDLayers, h.ctl = ctl_, h.freq = freq_;
    heads_context(h, kDCommit, s);
    mark("commit heads", s);
}

void DFlash::enqueue_pass(cudaStream_t s) {
    begin(dev(in_), ids(), t_.pos, t_.emb, l_[0].norm_in, ctl_, resid_, x_, s);
    mark("begin", s);
    enqueue_commit(s);
    auto to = [](Prod m, float* y, int ldy, int splits = 1) {
        m.y = y, m.ldy = ldy, m.splits = splits;
        return m;
    };
    for (int i = 0; i < kDLayers; ++i) {
        const Layer& l = l_[i];
        uint16_t* ring = rings() + i * kDRingHalves;
        prod8(to(l.kpa, dyn_, kDDyn, kDSplitsDyn), nullptr, kHidden, x_, kHidden, kDBlock, s);
        mark("conv kernels", s);
        conv_in(x_, dyn_, l.base_a, y_, s);
        mark("conv in", s);
        const Prod kv = to(l.kv, kvf_, kDKv);
        prod8(to(l.q, qf_, kQDim), &kv, kHidden, y_, kHidden, kDBlock, s);
        mark("qkv", s);
        Heads h;
        h.q = qf_, h.kv = kvf_, h.ldkv = kDKv, h.qn = l.qn, h.kn = kn_ + i * kHeadDim, h.qo = qh_, h.ring = ring, h.ctl = ctl_, h.freq = freq_;
        heads_block(h, s);
        mark("heads", s);
        attend(qh_, ring, ctl_, part_, s);
        mark("attention", s);
        attend_merge(part_, ctl_, att_, s);
        mark("attention merge", s);
        prod8(to(l.o, o_, kHidden, kDSplitsOut), nullptr, kQDim, att_, kQDim, kDBlock, s);
        mark("o", s);
        conv_out(o_, dyn_, l.base_a, l.norm_post, resid_, x_, s);
        mark("conv out + norm", s);
        prod8(to(l.kpm, dyn_, kDDyn, kDSplitsDyn), nullptr, kHidden, x_, kHidden, kDBlock, s);
        mark("conv kernels", s);
        conv_in(x_, dyn_, l.base_m, y_, s);
        mark("conv in", s);
        prod8_gate(l.gu, kHidden, y_, kHidden, act_, kDInter, s);
        mark("gate up", s);
        prod8(to(l.down, o_, kHidden, kDSplitsOut), nullptr, kDInter, act_, kDInter, kDBlock, s);
        mark("down", s);
        conv_out(o_, dyn_, l.base_m, i + 1 < kDLayers ? l_[i + 1].norm_in : norm_, resid_, x_, s);
        mark("conv out + norm", s);
    }
    Prod head;
    head.nib = t_.lm_head.nib, head.scl = t_.lm_head.scl, head.gscale = t_.lm_head.gscale, head.n = kDHead;
    const Prod g = to(hproj_, g_, kDRank);
    prod8(to(head, logits_, kDHead), &g, kHidden, x_ + kHidden, kHidden, kDDrafts, s);
    mark("head", s);
    top_chunks(logits_, cv_, ci_, s);
    mark("top 16 of chunks", s);
    top_merge(cv_, ci_, val_, cid_, s);
    mark("top 16", s);
    const uint16_t* books = dev(books_);
    walk(val_, cid_, g_, books, books + static_cast<size_t>(kVocab) * kDRank, ids(), t_.pos, dev(out_), s);
    mark("walk", s);
}

// enqueue_pass for `blocks` slots, by the table instead of the slot in use.
void DFlash::enqueue_many(int n, cudaStream_t s) {
    if constexpr (kRowSteps) {
        many_begin(dev(many_in_), t_.emb, l_[0].norm_in, tab_, resid_, x_, n, s);
        mark("begin", s);
        auto to = [](Prod m, float* y, int ldy, int splits = 1) {
            m.y = y, m.ldy = ldy, m.splits = splits;
            return m;
        };
        many_prod_taps(to(fc_, ctx_, kHidden), taps_, tab_, n, s);
        mark("commit fc", s);
        norm_rows(ctx_, norm_ctx_, n * kDCommit, cx_, s, kDTaps);
        mark("commit norm", s);
        many_prod(to(kv_all_, ckv_, kDLayers * kDKv), nullptr, kHidden, cx_, kHidden, n, s);
        mark("commit kv", s);
        Heads h;
        h.kv = ckv_, h.ldkv = kDLayers * kDKv, h.kn = kn_, h.ring = rings_, h.layers = kDLayers, h.freq = freq_;
        many_heads_context(h, tab_, n, s);
        mark("commit heads", s);
        for (int i = 0; i < kDLayers; ++i) {
            const Layer& l = l_[i];
            uint16_t* ring = rings_ + i * kDRingHalves;
            many_prod(to(l.kpa, dyn_, kDDyn, kDSplitsDyn), nullptr, kHidden, x_, kHidden, n, s);
            mark("conv kernels", s);
            many_conv_in(x_, dyn_, l.base_a, y_, n, s);
            mark("conv in", s);
            const Prod kv = to(l.kv, kvf_, kDKv);
            many_prod(to(l.q, qf_, kQDim), &kv, kHidden, y_, kHidden, n, s);
            mark("qkv", s);
            h = {};
            h.q = qf_, h.kv = kvf_, h.ldkv = kDKv, h.qn = l.qn, h.kn = kn_ + i * kHeadDim, h.qo = qh_, h.ring = ring, h.freq = freq_;
            many_heads_block(h, tab_, n, s);
            mark("heads", s);
            many_attend(qh_, ring, tab_, part_, n, s);
            mark("attention", s);
            many_attend_merge(part_, tab_, att_, n, s);
            mark("attention merge", s);
            many_prod(to(l.o, o_, kHidden, kDSplitsOut), nullptr, kQDim, att_, kQDim, n, s);
            mark("o", s);
            many_conv_out(o_, dyn_, l.base_a, l.norm_post, resid_, x_, n, s);
            mark("conv out + norm", s);
            many_prod(to(l.kpm, dyn_, kDDyn, kDSplitsDyn), nullptr, kHidden, x_, kHidden, n, s);
            mark("conv kernels", s);
            many_conv_in(x_, dyn_, l.base_m, y_, n, s);
            mark("conv in", s);
            many_prod_gate(l.gu, kHidden, y_, kHidden, act_, kDInter, n, s);
            mark("gate up", s);
            many_prod(to(l.down, o_, kHidden, kDSplitsOut), nullptr, kDInter, act_, kDInter, n, s);
            mark("down", s);
            many_conv_out(o_, dyn_, l.base_m, i + 1 < kDLayers ? l_[i + 1].norm_in : norm_, resid_, x_, n, s);
            mark("conv out + norm", s);
        }
        Prod head;
        head.nib = t_.lm_head.nib, head.scl = t_.lm_head.scl, head.gscale = t_.lm_head.gscale, head.n = kDHead;
        const Prod g = to(hproj_, g_, kDRank);
        many_prod(to(head, logits_, kDHead), &g, kHidden, x_, kHidden, n, s);
        mark("head", s);
        top_chunks(logits_, cv_, ci_, s, n * kDBlock);
        mark("top 16 of chunks", s);
        top_merge(cv_, ci_, val_, cid_, s, n * kDBlock);
        mark("top 16", s);
        const uint16_t* books = dev(books_);
        many_walk(val_, cid_, g_, books, books + static_cast<size_t>(kVocab) * kDRank, dev(many_in_), dev(out_), n, s);
        mark("walk", s);
    } else {
        (void)n, (void)s;
    }
}

Result<void> DFlash::capture(cudaGraphExec_t* to, const std::function<void()>& launches) {
    cudaGraph_t g = nullptr;
    CK(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal));
    launches();
    CK(cudaStreamEndCapture(s_, &g));
    const cudaError_t e = cudaGraphInstantiate(to, g, 0);
    cudaGraphDestroy(g);
    CK(e);
    return {};
}

Result<void> DFlash::bind(const Target& t) {
    t_ = t;
    for (cur_ = 0; Slot& q : slot_) {   // a slot's addresses are in its graphs: about 1 ms and little memory for the two
        FP4_TRY(capture(&q.pass, [&] { enqueue_pass(s_); }));
        FP4_TRY(capture(&q.commit, [&] {
            begin_commit(dev(in_), ctl_, s_);
            enqueue_commit(s_);
        }));
        ++cur_;
    }
    cur_ = 0;
    if (slot_.size() > 1)
        for (int n = 2; n <= many_blocks(static_cast<int>(slot_.size())); n *= 2) FP4_TRY(capture(&many_[n], [&] { enqueue_many(n, s_); }));
    return {};
}

Result<std::string> DFlash::profile(int position, int passes, int blocks) {
    CK(cudaMalloc(&stamps_, 256 * 8));
    stages_.clear();
    cudaGraphExec_t ge = nullptr;
    FP4_TRY(capture(&ge, [&] {
        mark("start", s_);
        blocks > 1 ? enqueue_many(blocks, s_) : enqueue_pass(s_);
    }));
    for (int i = 0; i < kDMany; ++i) many_in_->seq[i] = {i < blocks ? i : -1, position, 0, position, position, std::max(0, position + kDBlock - kDRing)};
    std::vector<std::pair<std::string, double>> sum;
    std::vector<uint64_t> t(stages_.size());
    double total = 0;
    for (int i = 0; i < passes; ++i) {
        *in_ = In{now().hi, position, now().lo, 0};
        CK(cudaGraphLaunch(ge, s_));
        CK(cudaStreamSynchronize(s_));
        CK(cudaMemcpy(t.data(), stamps_, t.size() * 8, cudaMemcpyDeviceToHost));
        for (size_t k = 1; k < t.size(); ++k) {
            const double us = static_cast<double>(t[k] - t[k - 1]) * 1e-3 / passes;
            auto it = std::find_if(sum.begin(), sum.end(), [&](const auto& e) { return e.first == stages_[k]; });
            if (it == sum.end()) sum.push_back({stages_[k], us});
            else it->second += us;
            total += us;
        }
    }
    cudaGraphExecDestroy(ge);
    cudaFree(stamps_);
    stamps_ = nullptr;
    std::string r = std::format("a pass with clock stamps: {:.0f} us\n", total);
    for (const auto& [what, us] : sum) r += std::format("  {:<18} {:7.1f} us\n", what, us);
    return r;
}

void DFlash::tap(int l, const float* x, int rows, cudaStream_t s, bool chain) const {
    if (const int k = tap_index(l); k >= 0) tap_rows(x, t_.pos, rows, k, taps(), s, chain);
}

void DFlash::reset() { forget(0); }

void DFlash::restore(int s) {
    Slot& q = now();
    if (s < q.lo || s > q.hi + kDTapCells) q.lo = q.hi = s;
    q.hi = std::min(q.hi, s);
}

Result<void> DFlash::copy_from(int slot, int n) {
    const int to = cur_;
    cur_ = slot;
    const auto taken = commit_waiting(n);
    const uint16_t* src = rings();
    const int lo = std::max(now().lo, n - kDWindow);
    cur_ = to;
    FP4_TRY(taken);
    now().lo = std::min(lo, n), now().hi = n;
    uint16_t* dst = rings();
    for (int a = lo; a < n;) {   // the positions lie in the ring in one piece or two
        const int cell = a & (kDRing - 1), m = std::min(n - a, kDRing - cell);
        const size_t at = static_cast<size_t>(cell) * kKVDim, bytes = static_cast<size_t>(m) * kKVDim * 2;
        for (int part = 0; part < 2 * kDLayers; ++part)
            CK(cudaMemcpyAsync(dst + part * (kDRingHalves / 2) + at, src + part * (kDRingHalves / 2) + at, bytes, cudaMemcpyDeviceToDevice, s_));
        a += m;
    }
    return {};
}

// Waiting taps in passes of kDCommit rows until at most kDCommit wait (a draft pass takes those itself), or all.
Result<void> DFlash::commit_waiting(int position) {
    Slot& q = now();
    while (q.hi < position) {
        const int end = std::min(position, q.hi + kDCommit);
        CK(cudaStreamSynchronize(s_));   // in_ is read when the graph runs
        *in_ = In{q.hi, end, q.lo, 0};
        CK(cudaGraphLaunch(q.commit, s_));
        q.hi = end;
        q.lo = std::max(q.lo, q.hi + kDBlock - kDRing);
    }
    return {};
}

Result<void> DFlash::keep_up(int position) {
    if (position - now().hi <= kDTapCells / 2) return {};
    return commit_waiting(position);
}

Result<const Out*> DFlash::draft(int position) {
    Slot& q = now();
    if (position - q.hi > kDCommit) FP4_TRY(commit_waiting(position - kDCommit));
    CK(cudaStreamSynchronize(s_));
    q.lo = std::max(q.lo, position + kDBlock - kDRing);
    *in_ = In{q.hi, position, q.lo, 0};
    CK(cudaGraphLaunch(q.pass, s_));
    CK(cudaStreamSynchronize(s_));
    q.hi = position;
    return static_cast<const Out*>(out_);
}

Result<void> DFlash::draft_many(std::span<const Ask> asks, std::span<Out> out) {
    const int blocks = many_blocks(static_cast<int>(asks.size()));
    if (asks.empty() || asks.size() > slot_.size() || out.size() < asks.size() || !many_[blocks]) return fail("a drafter's pass for {} slots", asks.size());
    const int was = cur_;
    for (const Ask& a : asks) {
        cur_ = a.slot;
        if (a.position - now().hi > kDCommit) FP4_TRY(commit_waiting(a.position - kDCommit));
    }
    cur_ = was;
    CK(cudaStreamSynchronize(s_));
    for (int i = 0; i < blocks; ++i) {
        ManyIn::Seq& to = many_in_->seq[i];
        if (i >= static_cast<int>(asks.size())) { to.slot = -1; continue; }
        const Ask& a = asks[static_cast<size_t>(i)];
        Slot& q = slot_[static_cast<size_t>(a.slot)];
        q.lo = std::max(q.lo, a.position + kDBlock - kDRing);
        to = {a.slot, a.position, a.token, q.hi, a.position, q.lo};
        q.hi = a.position;
    }
    CK(cudaGraphLaunch(many_[blocks], s_));
    CK(cudaStreamSynchronize(s_));
    std::copy_n(out_, asks.size(), out.begin());
    return {};
}

Result<void> DFlash::prompt_begin(int p0, int end, int more) {
    FP4_TRY(commit_waiting(p0));
    p_from_ = std::min(end, std::max(p0, end + more - kDWindow));
    p_end_ = end;
    if (p_from_ > p0) now().lo = p_from_;   // the rows between are not taken in
    return {};
}

void DFlash::prompt_tap(int l, const float* x, int c0, int m) {
    const int k = tap_index(l);
    if (k < 0) return;
    R8 w;
    w.nib = fc_.nib + k * r8_nib_bytes(kHidden, kHidden);
    w.scl = fc_.scl + k * r8_scl_bytes(kHidden, kHidden);
    w.gscale = fc_.gscale;
    w.n = w.k = kHidden;
    for (int a = std::max(p_from_, c0); a < c0 + m; a += kPiece) {
        const int r = std::min(kPiece, c0 + m - a);
        float* sum = acc_ + static_cast<size_t>(a - p_from_) * kHidden;
        to_half(x + static_cast<size_t>(a - c0) * kHidden, r, ph_, s_);
        gemm_r8(w, reinterpret_cast<const __half*>(ph_), kHidden, r, sum, kHidden, k == 0 ? GemmEpi::store_f32 : GemmEpi::add_f32, s_);
        if (k < kDTaps - 1) continue;
        norm_rows(sum, norm_ctx_, r, ph_, s_);
        R8 kv;
        kv.nib = kv_all_.nib, kv.scl = kv_all_.scl, kv.gscale = kv_all_.gscale, kv.n = kv_all_.n, kv.k = kHidden;
        gemm_r8(kv, reinterpret_cast<const __half*>(ph_), kHidden, r, pkv_, kDLayers * kDKv, GemmEpi::store_f32, s_);
        Heads h;
        h.kv = pkv_, h.ldkv = kDLayers * kDKv, h.kn = kn_, h.ring = rings(), h.layers = kDLayers, h.ctl = ctl_, h.freq = freq_, h.base = a;
        heads_context(h, r, s_);
    }
}

void DFlash::prompt_end() {
    now().hi = p_end_;
    now().lo = std::max(now().lo, p_end_ + kDBlock - kDRing);
}

}  // namespace fp4::nh
