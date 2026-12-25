// rows.cu - the kernels of rows.h. As in step.cu a product is a warp per group of 8 weight rows, its first weights asked for
// before the kernel waits, and every number is computed in the order of kernels.cu's step. What differs with several rows: a
// weight is decoded once and multiplied with every row's inputs, which the first blocks of a product's kernel normalise and
// scale and the others read through the L1. The weights come by bulk copies into shared memory, not by loads: the SM's load
// unit answers in order, so that weights on their way from memory would hold up every load of an input behind them.
#include "src/nh/rows.h"

#include "src/nh/step.cuh"

namespace fp4::nh {
namespace {

constexpr int kRW = 4, kRT = 32 * kRW;   // warps (row groups) and threads of a block of a dense product

// ------------------------------------------------------------------------------------------------ waits
// A layer's words (RowSync): four counts, the marks "one of these inputs is tiny" (step.cuh kTiny), the experts' dealt groups.
enum : int { kNormed = 0, kPart = 1, kChosen = 2, kListed = 3, kTinyIn = 4, kTinyShared = 5, kTinyExpert = 6, kDealt = 7 };
enum : int { kInner = 2, kTinyInner = 5 };   // Mamba and attention: of the second product's inputs
constexpr uint32_t kStepCount = 1024;   // what a step adds to a count, however many blocks share it

__device__ __forceinline__ uint32_t load_now(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
// Block b of the `blocks` that finish a part. Every thread of the block takes part, as in the wait.
__device__ __forceinline__ void add_done(uint32_t* count, int b, int blocks) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(count, b == 0 ? kStepCount - (blocks - 1) : 1u);
    }
}
__device__ __forceinline__ void wait_done(const uint32_t* count, uint32_t now) {
    if (threadIdx.x == 0) {
        // An acquiring load empties the L1, where the kernel in front has its inputs: one, once the count is there.
        while (load_now(count) != now * kStepCount) {}
        [[maybe_unused]] uint32_t v;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(count) : "memory");
    }
    __syncthreads();
}

// ------------------------------------------------------------------------------------------------ products
template <int Q, bool Plain, int T>
__device__ __forceinline__ void word_rows(uint32_t v, const uint2& sb, const float4 (&x)[T], float (&acc)[T][8]) {
    float a, b, c, d;
    two<0>(v, a, c);
    two<8>(v, b, d);
    if (Plain) a *= 0x1p126f, b *= 0x1p126f, c *= 0x1p126f, d *= 0x1p126f;
    float sc = scale<Q>(sb.x);
#pragma unroll
    for (int t = 0; t < T; ++t)
        acc[t][Q] = fmaf(fmaf(d, x[t].w, fmaf(c, x[t].z, fmaf(b, x[t].y, a * x[t].x))), sc, acc[t][Q]);
    two<4>(v, a, c);
    two<12>(v, b, d);
    if (Plain) a *= 0x1p126f, b *= 0x1p126f, c *= 0x1p126f, d *= 0x1p126f;
    sc = scale<Q>(sb.y);
#pragma unroll
    for (int t = 0; t < T; ++t)
        acc[t][Q + 4] = fmaf(fmaf(d, x[t].w, fmaf(c, x[t].z, fmaf(b, x[t].y, a * x[t].x))), sc, acc[t][Q + 4]);
}
template <bool Plain, int T>
__device__ __forceinline__ void piece_rows(const uint4& w, const uint2& sb, float4 (&x)[T], float (&acc)[T][8]) {
    if (Plain)
#pragma unroll
        for (int t = 0; t < T; ++t) x[t].x *= 0x1p-96f, x[t].y *= 0x1p-96f, x[t].z *= 0x1p-96f, x[t].w *= 0x1p-96f;
    word_rows<0, Plain>(w.x, sb, x, acc);
    word_rows<1, Plain>(w.y, sb, x, acc);
    word_rows<2, Plain>(w.z, sb, x, acc);
    word_rows<3, Plain>(w.w, sb, x, acc);
}

// A warp's weights on their way: two units of four steps (a step: a piece of 4 inputs a lane) in shared memory, an mbarrier
// each for the copies' arrival.
constexpr int kSlots = 2, kFS = 4, kFed = 32 * kFS, kUnitNib = 16 * kFed, kUnitScl = 2 * kFed;
struct WarpRing {
    alignas(16) uint8_t unit[kSlots][kUnitNib + kUnitScl];
    uint64_t full[kSlots];
};
__device__ __forceinline__ uint32_t smem_at(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void expect(uint64_t* full, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_at(full)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* full) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_at(dst)),
                 "l"(src), "r"(bytes), "r"(smem_at(full)) : "memory");
}

// step.cu's Feed for several rows: a warp's row groups of K inputs one after another, seg(0), seg(1), ... while seg.has(i);
// seg.arrive(i) comes once before the first question about group i.
template <int K, class Seg>
struct RowFeed {
    static constexpr int kPieces = K / 4, kUnits = (kPieces + kFed - 1) / kFed;
    Seg& seg;
    int lane;
    WarpRing& r;
    int ask_seg = 0, ask_unit = 0, ask_slot = 0, slot = 0, phase = 0;

    __device__ __forceinline__ RowFeed(Seg& sg, int ln, WarpRing& ring) : seg(sg), lane(ln), r(ring) {}
    __device__ __forceinline__ void start() {
        if (lane == 0) {
#pragma unroll
            for (int b = 0; b < kSlots; ++b)
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_at(&r.full[b])) : "memory");
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncwarp();
#pragma unroll
        for (int b = 0; b < kSlots; ++b) ask();
    }
    // The next group's products with T rows (0: as many as out has) before the global scale: out[t] one of the 8 weight
    // rows' per 4 lanes. x(t, c): row t's inputs 4c .. 4c + 3, times kUp.
    template <int Rows = 0, int U, class X>
    __device__ __forceinline__ void run(const X& x, bool tiny, float (&out)[U]) {
        constexpr int T = Rows ? Rows : U;
        float acc[T][8];
        if (tiny) sums<true, T>(x, acc);
        else sums<false, T>(x, acc);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            out[t] = warp_sum8(acc[t], lane);
            if (!tiny) out[t] *= kDown;
        }
    }

private:
    __device__ __forceinline__ void ask() {
        if (seg.has(ask_seg)) {
            if (lane == 0) {
                const Group g = seg(ask_seg);
                const int n = min(kFed, kPieces - kFed * ask_unit), nib = 16 * n, scl = 2 * n;
                uint64_t* full = &r.full[ask_slot];
                expect(full, nib + scl);
                bulk_copy(r.unit[ask_slot], g.n + kFed * ask_unit, nib, full);
                bulk_copy(r.unit[ask_slot] + kUnitNib, g.c + kFed / 4 * ask_unit, scl, full);
            }
            if (++ask_unit == kUnits) ask_unit = 0, seg.arrive(++ask_seg);
        }
        if (++ask_slot == kSlots) ask_slot = 0;
    }
    __device__ __forceinline__ void wait() const {
        asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                     " @!p bra WAIT_%=;\n}" ::"r"(smem_at(&r.full[slot])), "r"(phase) : "memory");
    }
    template <bool Plain, int T, class X>
    __device__ __forceinline__ void sums(const X& x, float (&acc)[T][8]) {
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int q = 0; q < 8; ++q) acc[t][q] = 0.0f;
#pragma unroll 1
        for (int u = 0; u < kUnits; ++u) {
            wait();
            const uint4* w = reinterpret_cast<const uint4*>(r.unit[slot]) + lane;
            const uint2* s = reinterpret_cast<const uint2*>(r.unit[slot] + kUnitNib) + (lane >> 2);
#pragma unroll (T <= 4 ? kFS : 1)
            for (int i = 0; i < kFS; ++i) {
                const int c = kFed * u + 32 * i + lane;
                if (c < kPieces) {
                    float4 xv[T];
#pragma unroll
                    for (int t = 0; t < T; ++t) xv[t] = x(t, c);
                    piece_rows<Plain, T>(w[32 * i], s[8 * i], xv, acc);
                }
            }
            __threadfence_block();   // the unit is read before its place is filled again
            if (++slot == kSlots) slot = 0, phase ^= 1;
            ask();
        }
    }
};
// One row group.
struct OneGroup {
    Group g;
    __device__ __forceinline__ bool has(int i) const { return i == 0; }
    __device__ __forceinline__ void arrive(int) const {}
    __device__ __forceinline__ Group operator()(int) const { return g; }
};
// Rows of K inputs one after another.
template <int K, int T>
struct RowsAt {
    const float4* x;
    __device__ __forceinline__ explicit RowsAt(const float* p) : x(reinterpret_cast<const float4*>(p)) {}
    __device__ __forceinline__ float4 operator()(int t, int c) const { return __ldg(x + c + static_cast<size_t>(t) * (K / 4)); }
};

// The same for a whole block whose warps multiply the same inputs: S units of kUS steps, W row groups' nibbles and scales and
// R rows of inputs, these by bulk copies too.
constexpr int kUS = 2, kUnit = 32 * kUS;
template <int W, int R, int S>
struct Ring {
    struct Slot {
        alignas(16) uint4 nib[W][kUnit];
        uint2 scl[W][kUnit / 4];
        float4 x[R][kUnit];
    } slot[S];
    uint64_t full[S];   // two arrivals a round, the weights' and the inputs'
    int done[S];        // warps through with it
};

// step.cu's Feed for several rows and a whole block: `job.passes` times W row groups of K inputs, a warp each, all with
// the same rows of x: job.group(pass, warp), job.rows(pass) and job.row(pass, j). The warp that is the last through with
// a unit asks for the next one in its place.
template <int K, class Job, int W, int R, int S>
struct Stream {
    static constexpr int kPieces = K / 4, kUnits = (kPieces + kUnit - 1) / kUnit;
    static_assert(S <= kUnits && S <= W && 2 * W <= 32);
    const Job& job;
    Ring<W, R, S>& r;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int slot = 0, phase = 0;

    __device__ __forceinline__ Stream(const Job& j, Ring<W, R, S>& ring) : job(j), r(ring) {}
    // The first units' weights (holds a barrier), then, once x is there, their inputs.
    __device__ __forceinline__ void start() {
        if (threadIdx.x == 0) {
#pragma unroll
            for (int b = 0; b < S; ++b) {
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;" ::"r"(smem_at(&r.full[b])) : "memory");
                r.done[b] = 0;
            }
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncthreads();
        if (warp < S) ask_weights(warp, 0, warp);
    }
    __device__ __forceinline__ void start_x() {
        if (warp < S) ask_x(warp, 0, warp);
    }
    // The warp's products with T rows of a pass before the global scale: out[t] one of the 8 weight rows' per 4 lanes.
    template <int T, int U>
    __device__ __forceinline__ void run(int pass, bool tiny, float (&out)[U]) {
        float acc[T][8];
        if (tiny) sums<true, T>(pass, acc);
        else sums<false, T>(pass, acc);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            out[t] = warp_sum8(acc[t], lane);
            if (!tiny) out[t] *= kDown;
        }
    }

private:
    __device__ __forceinline__ static int pieces(int u) { return min(kUnit, kPieces - kUnit * u); }
    __device__ __forceinline__ void ask_weights(int at, int pass, int u) {
        if (pass >= job.passes) return;
        const int n = pieces(u);
        if (lane == 0) expect(&r.full[at], W * 18 * n);
        __syncwarp();
        if (lane < 2 * W) {
            const Group g = job.group(pass, lane >> 1);
            const bool scl = lane & 1;
            bulk_copy(scl ? static_cast<void*>(r.slot[at].scl[lane >> 1]) : r.slot[at].nib[lane >> 1],
                      scl ? static_cast<const void*>(g.c + kUnit / 4 * u) : g.n + kUnit * u, scl ? 2 * n : 16 * n, &r.full[at]);
        }
    }
    __device__ __forceinline__ void ask_x(int at, int pass, int u) {
        if (pass >= job.passes) return;
        const int n = pieces(u), rows = job.rows(pass);
        if (lane == 0) expect(&r.full[at], rows * 16 * n);
        __syncwarp();
        if (lane < rows) bulk_copy(r.slot[at].x[lane], job.row(pass, lane) + kUnit * u, 16 * n, &r.full[at]);
    }
    template <bool Plain, int T>
    __device__ __forceinline__ void sums(int pass, float (&acc)[T][8]) {
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int q = 0; q < 8; ++q) acc[t][q] = 0.0f;
#pragma unroll 1
        for (int u = 0; u < kUnits; ++u) {
            asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                         " @!p bra WAIT_%=;\n}" ::"r"(smem_at(&r.full[slot])), "r"(phase) : "memory");
            const auto& sl = r.slot[slot];
#pragma unroll (T <= 4 ? kUS : 1)
            for (int i = 0; i < kUS; ++i) {
                const int c = 32 * i + lane;
                if (kPieces % 32 == 0 ? kUnit * u + 32 * i < kPieces : kUnit * u + c < kPieces) {
                    float4 xv[T];
#pragma unroll
                    for (int t = 0; t < T; ++t) xv[t] = sl.x[t][c];
                    piece_rows<Plain, T>(sl.nib[warp][c], sl.scl[warp][c >> 2], xv, acc);
                }
            }
            release(pass, u);
            if (++slot == S) slot = 0, phase ^= 1;
        }
    }
    __device__ __forceinline__ void release(int pass, int u) {
        __threadfence_block();   // the unit is read before its place is filled again
        int last = 0;
        if (lane == 0) last = atomicAdd(&r.done[slot], 1) == W - 1;
        if (__shfl_sync(0xffffffffu, last, 0)) {
            if (lane == 0) r.done[slot] = 0;
            __threadfence_block();
            u += S;
            if (u >= kUnits) u -= kUnits, ++pass;
            ask_weights(slot, pass, u);
            ask_x(slot, pass, u);
        }
    }
};

// ------------------------------------------------------------------------------------------------ a product's inputs
__device__ __forceinline__ void mark_tiny(bool tiny, uint32_t* mark, uint32_t now) {
    if (tiny) *mark = now;
}

// Block b of T: hidden row b normalised (rmsnorm_kernel's sums: 896 threads of 3 values, 28 warps, then the warps) and
// times kUp.
__device__ __forceinline__ void norm_row(const float* x, const float* norm, float* xs, uint32_t* sy, uint32_t now, int b, int T) {
    __shared__ float red[28];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    auto at = [=](int j) { return 32 * (warp + kRW * (j % 7)) + lane + 896 * (j / 7); };
    float w[21], v[21], p[8];
#pragma unroll
    for (int j = 0; j < 21; ++j) w[j] = norm[at(j)];
    pdl_wait();
    x += static_cast<size_t>(b) * kHidden;
    xs += static_cast<size_t>(b) * kHidden;
#pragma unroll
    for (int j = 0; j < 21; ++j) v[j] = x[at(j)];
#pragma unroll
    for (int m = 0; m < 7; ++m) p[m] = (v[m] * v[m] + v[m + 7] * v[m + 7]) + v[m + 14] * v[m + 14];
    p[7] = 0.0f;
    const float q = warp_sum8(p, lane);
    if ((lane & 3) == 0 && lane < 28) red[warp + kRW * (lane >> 2)] = q;
    __syncthreads();
    const float inv = rsqrtf(warp_sum(lane < 28 ? red[lane] : 0.0f) / kHidden + kEps);
    bool tiny = false;
#pragma unroll
    for (int j = 0; j < 21; ++j) {
        const float o = v[j] * inv * w[j];
        tiny |= is_tiny(o);
        xs[at(j)] = o * kUp;
    }
    mark_tiny(tiny, sy + kTinyIn, now);
    add_done(sy + kNormed, b, T);
}

// Block b of 2 T: half of row b / 2 of a product's 4096 inputs, times kUp. Gated: y silu(z) through the group norm
// (gated_norm_kernel's sums: a group is 16 warps of 32 values), a group a warp; else the attention's output.
template <bool Gated>
__device__ __forceinline__ void inner_row(const float* in, const float* gate, const float* norm_w, float* xs, uint32_t* sy,
                                          uint32_t now, int b, int T) {
    static_assert(2 * kRW == kMGroups);
    __shared__ float red[kRW][16];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, at = kMNormGroup * (kRW * (b & 1) + warp) + lane;
    const size_t row = static_cast<size_t>(b >> 1) * kMInner;
    float w[16], v[16];
    if constexpr (Gated)
#pragma unroll
        for (int j = 0; j < 16; ++j) w[j] = norm_w[at + 32 * j];
    pdl_wait();
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = in[row + at + 32 * j];
    float inv = 1.0f;
    if constexpr (Gated) {
        float g[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) g[j] = gate[row + at + 32 * j];
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] *= g[j];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) q[i] = v[8 * h + i] * v[8 * h + i];
            const float r = warp_sum8(q, lane);
            if ((lane & 3) == 0) red[warp][8 * h + (lane >> 2)] = r;
        }
        __syncthreads();
        inv = rsqrtf(warp_sum(lane < 16 ? red[warp][lane] : 0.0f) / kMNormGroup + kEps);
    }
    bool tiny = false;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float o = Gated ? v[j] * inv * w[j] : v[j];
        tiny |= is_tiny(o);
        xs[row + at + 32 * j] = o * kUp;
    }
    mark_tiny(tiny, sy + kTinyInner, now);
    add_done(sy + kInner, b, 2 * T);
}

// ------------------------------------------------------------------------------------------------ the stages
__global__ void __launch_bounds__(kRT, 3) rows_embed_kernel(const uint16_t* table, const VerifyIn* in, int* ids, const int* pos,
                                                         int* prompt_end, float* x) {
    pdl_trigger();
    pdl_wait();
    const int t = threadIdx.x, r = blockIdx.x, k = in->k, p = *pos;
    if (r == 0) {
        if (t < k) ids[p + 1 + t] = in->drafts[t];
        if (t == 0 && k > 0) *prompt_end = p + k + 1;
    }
    const uint16_t* row = table + static_cast<size_t>(k > 0 && r > 0 ? in->drafts[r - 1] : ids[p + r]) * kHidden;
    float4* xr = reinterpret_cast<float4*>(x + static_cast<size_t>(r) * kHidden);
#pragma unroll
    for (int c = t; c < kHidden / 4; c += kRT) {
        const uint2 v = ldw8(row + 4 * c);
        xr[c] = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16),
                            __uint_as_float(v.y & 0xffff0000u));
    }
}

// Where in_proj's rows go in the Mamba layer: Of<T> is what a thread keeps of it. begin() before the wait, with the conv's
// window in front of the rows if the thread has a channel of it (ch >= 0); to(t): row t in its log; conv(): all rows of a
// channel through the conv, the state before this step stored.
struct OneSeq {   // the rows of one sequence (StepIn)
    const StepIn* in;
    float *state, *raw, *log;
    template <int T>
    struct Of {
        const OneSeq& q;
        int at;
        float s[3];
        __device__ __forceinline__ void begin(int ch) {
            at = q.in->first + q.in->pend;
            if (ch >= 0) conv_window(q.state + static_cast<size_t>(ch) * 3, q.raw + ch, q.in->raw, s);
        }
        __device__ __forceinline__ float* to(int t) const { return const_cast<float*>(log_row(q.log, at + t)); }
        __device__ __forceinline__ void conv(int ch, const float4& w, float b, const float (&v)[T]) {
            float* st = q.state + static_cast<size_t>(ch) * 3;
            st[0] = s[0], st[1] = s[1], st[2] = s[2];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float o = b + w.x * s[0] + w.y * s[1] + w.z * s[2] + w.w * v[t];
                s[0] = s[1], s[1] = s[2], s[2] = v[t];
                to(t)[ch] = silu(o);
                q.raw[static_cast<size_t>(t) * kMConv + ch] = v[t];
            }
        }
    };
};
struct ManySeqs {   // the rows of several (BatchTab)
    SlotMamba m;
    const BatchTab* tab;
    template <int T>
    struct Of {
        const ManySeqs& q;
        int place[T];   // of the log's rows
        uint32_t lead;  // bit t: row t is its sequence's first
        float s[T][3];
        __device__ __forceinline__ void begin(int ch) {
            lead = 0;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int r = q.tab->row[t].run;
                const SlotRun& run = q.tab->run[r];
                const int j = t - run.row0, slot = run.slot;
                place[t] = slot * kStepLog + ((run.place + j) & (kStepLog - 1));
                if (j != 0) continue;
                lead |= 1u << t;
                if (ch >= 0) {
                    const bool log = run.in_log;
                    const float* in = log ? q.m.raw + static_cast<size_t>(slot) * kMaxRows * kMConv
                                          : q.m.zk + (static_cast<size_t>(q.tab->ctl.cur ^ 1) * kVerifyRows + run.pend0) * kMInProj + kMInner;
                    conv_window(q.m.conv + slot * q.m.conv_stride + static_cast<size_t>(ch) * 3, in + ch, run.raw, s[t],
                                log ? kMConv : kMInProj);
                }
            }
        }
        __device__ __forceinline__ float* to(int t) const { return q.m.log + static_cast<size_t>(place[t]) * kStepLogRow; }
        __device__ __forceinline__ void conv(int ch, const float4& w, float b, const float (&v)[T]) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            float* raw = nullptr;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (lead >> t & 1) {
                    const int slot = place[t] / kStepLog;
                    float* st = q.m.conv + slot * q.m.conv_stride + static_cast<size_t>(ch) * 3;
                    st[0] = s0 = s[t][0], st[1] = s1 = s[t][1], st[2] = s2 = s[t][2];
                    raw = q.m.raw + static_cast<size_t>(slot) * kMaxRows * kMConv + ch;
                }
                const float o = b + w.x * s0 + w.y * s1 + w.z * s2 + w.w * v[t];
                s0 = s1, s1 = s2, s2 = v[t];
                to(t)[ch] = silu(o);
                *raw = v[t];
                raw += kMConv;
            }
        }
    };
};

// The rows the state step needs first (xBC through the conv, dt), with their count, then z, stored as silu(z).
constexpr int kZBlocks = kMInner / 8 / kRW, kInBlocks = kMInProj / 8 / kRW, kXBlocks = kInBlocks - kZBlocks;   // 128, 322, 194
template <int T, class Seqs>
__global__ void __launch_bounds__(kRT, 3) rows_in_proj_kernel(R8Dev w, const float* norm, MambaW m, const float* x, float* xs,
                                                           float* zs, Seqs seqs, const uint32_t* tick, uint32_t* sy) {
    __shared__ WarpRing ring[kRW];
    pdl_trigger();
    const uint32_t now = load_now(tick) + 1;
    int b = blockIdx.x;
    if (b < T) {
        norm_row(x, norm, xs, sy, now, b, T);
        return;
    }
    b -= T;
    const bool front = b < kXBlocks;
    const int lane = threadIdx.x & 31, group = (front ? b + kZBlocks : b - kXBlocks) * kRW + (threadIdx.x >> 5);
    const int row = 8 * group + (lane >> 2), ch = row - kMInner;
    const bool holds = (lane & 3) == 0, conv = holds && ch >= 0 && ch < kMConv;
    OneGroup one{group_at<kHidden>(w.nib, w.scl, group)};
    RowFeed<kHidden, OneGroup> f(one, lane, ring[threadIdx.x >> 5]);
    f.start();
    typename Seqs::template Of<T> to{seqs};
    float4 cw{};
    float cb = 0.0f;
    if (conv) {
        cw = reinterpret_cast<const float4*>(m.conv_w)[ch];
        cb = m.conv_b[ch];
    }
    if (front) to.begin(conv ? ch : -1);
    wait_done(sy + kNormed, now);
    float v[T];
    f.run(RowsAt<kHidden, T>(xs), load_now(sy + kTinyIn) == now, v);
#pragma unroll
    for (int t = 0; t < T; ++t) v[t] *= w.gscale;
    if (conv) {
        to.conv(ch, cw, cb, v);
    } else if (holds) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (front) to.to(t)[ch] = v[t];   // dt
            else zs[static_cast<size_t>(t) * kMInner + row] = silu(v[t]);
        }
    }
    if (front) add_done(sy + kPart, b, kXBlocks);
}

// mamba_ssm_kernel over the rows, a block per head: the state as last stored, brought up to the last token by the waiting
// ones before the wait (and then stored if the host asks), then row after row in registers only.
template <int T>
struct NewRows {
    float4 x[T][kMHeadDim / 4], b[T][kMState / 4], c[T][kMState / 4];
    float dt[T], da[T];
};
// The head's n <= T new rows, row(j) in the log, from the state s on: their outputs to y.
template <int T, class Row>
__device__ __forceinline__ void state_rows(const Row& row, int n, const MambaW& m, int h, float4 (&s)[8], NewRows<T>& nr, float* y) {
    const int t = threadIdx.x, g = h / (kMHeads / kMGroups), warp = t >> 5, lane = t & 31;
    const float a = m.a[h], d = m.d[h], bias = m.dt_bias[h];
    constexpr int kX = kMHeadDim / 4, kB = kMState / 4, kP = kX + 2 * kB;
#pragma unroll
    for (int p = t; p < T * kP; p += 256) {
        const int j = p / kP, q = p % kP;
        if (j >= n) break;
        const float4* r = reinterpret_cast<const float4*>(row(j));
        if (q < kX) nr.x[j][q] = r[h * kX + q];
        else if (q < kX + kB) nr.b[j][q - kX] = r[(kMInner + g * kMState) / 4 + q - kX];
        else nr.c[j][q - kX - kB] = r[(kMInner + kMGroups * kMState + g * kMState) / 4 + q - kX - kB];
    }
    if (t < n) {
        nr.dt[t] = softplus(row(t)[kMConv + h] + bias);
        nr.da[t] = expf(nr.dt[t] * a);
    }
    __syncthreads();
    for (int j = 0; j < n; ++j) {
        const float4 b4 = nr.b[j][lane], c4 = nr.c[j][lane], x0 = nr.x[j][2 * warp], x1 = nr.x[j][2 * warp + 1];
        const float dt = nr.dt[j], da = nr.da[j];
        const float xp[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        float q[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i] = advance(s[i], da, dt * xp[i], b4);
            q[i] = fmaf(s[i].w, c4.w, fmaf(s[i].z, c4.z, fmaf(s[i].y, c4.y, s[i].x * c4.x)));
        }
        const float yp = warp_sum8(q, lane);
        const float x = reinterpret_cast<const float*>(nr.x[j])[8 * warp + (lane >> 2)];
        if ((lane & 3) == 0) y[static_cast<size_t>(j) * kMInner + h * kMHeadDim + 8 * warp + (lane >> 2)] = yp + d * x;
    }
}
template <int T>
__global__ void __launch_bounds__(256) rows_ssm_kernel(MambaW m, const float* log, const StepIn* in, float* ssm, float* y,
                                                       const uint32_t* tick, const uint32_t* sy) {
    pdl_trigger();
    __shared__ Waiting wt;
    __shared__ NewRows<T> nr;
    const uint32_t now = load_now(tick) + 1;
    const int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float4* st = reinterpret_cast<float4*>(ssm + static_cast<size_t>(h) * kMHeadDim * kMState) + warp * 8 * (kMState / 4) + lane;
    float4 s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = st[i * (kMState / 4)];
    const int n = in->pend, at = in->first + n;
    if (n) {
        stage_waiting(log, in->first, n, h, m.dt_bias[h], m.a[h], wt);
        replay(wt, n, warp, lane, s);
        if (in->store)
#pragma unroll
            for (int i = 0; i < 8; ++i) st[i * (kMState / 4)] = s[i];
    }
    wait_done(sy + kPart, now);
    state_rows<T>([=](int j) { return log_row(log, at + j); }, T, m, h, s, nr, y);
    if (h == 0) pdl_wait();   // done only when all of in_proj is
}

// The same for rows of several sequences, a block per head and sequence.
template <int T>
__global__ void __launch_bounds__(256) rows_ssm_slots_kernel(MambaW m, SlotMamba q, const BatchTab* tab, float* y,
                                                            const uint32_t* tick, const uint32_t* sy) {
    pdl_trigger();
    if (static_cast<int>(blockIdx.y) >= tab->runs) return;
    __shared__ Waiting wt;
    __shared__ NewRows<T> nr;
    const uint32_t now = load_now(tick) + 1;
    const SlotRun run = tab->run[blockIdx.y];
    const int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* log = q.log + static_cast<size_t>(run.slot) * kStepLog * kStepLogRow;
    float4* st = reinterpret_cast<float4*>(q.ssm + run.slot * q.ssm_stride + static_cast<size_t>(h) * kMHeadDim * kMState) +
                 warp * 8 * (kMState / 4) + lane;
    float4 s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = st[i * (kMState / 4)];
    if (run.pend) {
        const float a = m.a[h], bias = m.dt_bias[h];
        if (run.in_log) {
            stage_waiting(log, run.pend0, run.pend, h, bias, a, wt);
            replay(wt, run.pend, warp, lane, s);
        } else {   // a wide step's, up to kVerifyRows
            const size_t row0 = static_cast<size_t>(tab->ctl.cur ^ 1) * kVerifyRows + run.pend0;
            for (int i = 0; i < run.pend; i += kStepWait) {
                const int n = min(kStepWait, run.pend - i);
                const float *xbc = q.bk + (row0 + i) * kMConv, *z = q.zk + (row0 + i) * kMInProj;
                stage_waiting([=](int j) { return xbc + static_cast<size_t>(j) * kMConv; },
                              [=](int j) { return z[static_cast<size_t>(j) * kMInProj + kMInner + kMConv + h]; }, n, h, bias, a, wt);
                replay(wt, n, warp, lane, s);
                __syncthreads();   // read before the next ones come
            }
        }
        if (run.store)
#pragma unroll
            for (int i = 0; i < 8; ++i) st[i * (kMState / 4)] = s[i];
    }
    wait_done(sy + kPart, now);
    state_rows<T>([=](int j) { return log_row(log, run.place + j); }, min(run.n, T), m, h, s, nr, y + static_cast<size_t>(run.row0) * kMInner);
    if (h == 0 && blockIdx.y == 0) pdl_wait();   // done only when all of in_proj is
}

// x += W in for 4096 inputs a row.
constexpr int kOutBlocks = kHidden / 8 / kRW;   // 84
template <int T, bool Gated>
__global__ void __launch_bounds__(kRT, 3) rows_out_kernel(R8Dev w, const float* in, const float* gate, const float* norm_w,
                                                       float* xs, float* x, const uint32_t* tick, uint32_t* sy) {
    __shared__ WarpRing ring[kRW];
    pdl_trigger();
    const uint32_t now = load_now(tick) + 1;
    const int b = blockIdx.x;
    if (b < 2 * T) {
        inner_row<Gated>(in, gate, norm_w, xs, sy, now, b, T);
        return;
    }
    const int lane = threadIdx.x & 31, group = (b - 2 * T) * kRW + (threadIdx.x >> 5);
    const bool holds = (lane & 3) == 0;
    OneGroup one{group_at<kMInner>(w.nib, w.scl, group)};
    RowFeed<kMInner, OneGroup> f(one, lane, ring[threadIdx.x >> 5]);
    f.start();
    wait_done(sy + kInner, now);
    float* dst = x + 8 * group + (lane >> 2);
    float v[T], old[T];
    if (holds)
#pragma unroll
        for (int t = 0; t < T; ++t) old[t] = dst[static_cast<size_t>(t) * kHidden];
    f.run(RowsAt<kMInner, T>(xs), load_now(sy + kTinyInner) == now, v);
    if (holds)
#pragma unroll
        for (int t = 0; t < T; ++t) dst[static_cast<size_t>(t) * kHidden] = v[t] * w.gscale + old[t];
}

// W norm(x) for the attention's q, k, v and the head.
template <int T>
__global__ void __launch_bounds__(kRT, 3) rows_hidden_kernel(R8Dev w, const float* norm, const float* x, float* xs, float* y,
                                                          int ldy, const uint32_t* tick, uint32_t* sy) {
    __shared__ WarpRing ring[kRW];
    pdl_trigger();
    const uint32_t now = load_now(tick) + 1;
    const int b = blockIdx.x;
    if (b < T) {
        norm_row(x, norm, xs, sy, now, b, T);
        return;
    }
    const int lane = threadIdx.x & 31, group = (b - T) * kRW + (threadIdx.x >> 5);
    OneGroup one{group_at<kHidden>(w.nib, w.scl, group)};
    RowFeed<kHidden, OneGroup> f(one, lane, ring[threadIdx.x >> 5]);
    f.start();
    wait_done(sy + kNormed, now);
    float v[T];
    f.run(RowsAt<kHidden, T>(xs), load_now(sy + kTinyIn) == now, v);
    if ((lane & 3) == 0)
#pragma unroll
        for (int t = 0; t < T; ++t) y[static_cast<size_t>(t) * ldy + 8 * group + (lane >> 2)] = v[t] * w.gscale;
}

constexpr int kRouterIt = kHidden / 4 / 32, kRouterBlocks = kExperts / kRW;                      // 21, 32
constexpr int kShUpBlocks = kSharedInter / 8 / kRW, kShDownBlocks = kHidden / 8 / kRW;           // 116, 84
constexpr size_t kExNib = r8_nib_bytes(kInter, kHidden);   // an expert product's scales follow its nibbles

// The rows' norms, the router with its count, the shared expert's up.
template <int T>
__global__ void __launch_bounds__(kRT, 3) rows_moe_start_kernel(const uint16_t* rw, R8Dev su, const float* norm, const float* x,
                                                             float* xs, float* rlog, float* shh, const uint32_t* tick,
                                                             uint32_t* sy) {
    __shared__ WarpRing ring[kRW];
    pdl_trigger();
    const uint32_t now = load_now(tick) + 1;
    int b = blockIdx.x;
    if (b < T) {
        norm_row(x, norm, xs, sy, now, b, T);
        return;
    }
    b -= T;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const RowsAt<kHidden, T> at(xs);
    if (b < kRouterBlocks) {
        const int e = b * kRW + warp;
        const uint2* wr = reinterpret_cast<const uint2*>(rw + static_cast<size_t>(e) * kHidden) + lane;
        uint2 wv[kRouterIt];
#pragma unroll
        for (int j = 0; j < kRouterIt; ++j) wv[j] = ldw8(wr + 32 * j);
        wait_done(sy + kNormed, now);
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < kRouterIt; ++j) {
                const float4 v = at(t, lane + 32 * j);   // scaled back: exact
                acc = fmaf(__uint_as_float(wv[j].x << 16), v.x * 0x1p-96f, acc);
                acc = fmaf(__uint_as_float(wv[j].x & 0xffff0000u), v.y * 0x1p-96f, acc);
                acc = fmaf(__uint_as_float(wv[j].y << 16), v.z * 0x1p-96f, acc);
                acc = fmaf(__uint_as_float(wv[j].y & 0xffff0000u), v.w * 0x1p-96f, acc);
            }
            acc = warp_sum(acc);
            if (lane == 0) rlog[t * kExperts + e] = acc;
        }
        add_done(sy + kPart, b, kRouterBlocks);
        return;
    }
    const int group = (b - kRouterBlocks) * kRW + warp;
    OneGroup one{group_at<kHidden>(su.nib, su.scl, group)};
    RowFeed<kHidden, OneGroup> f(one, lane, ring[threadIdx.x >> 5]);
    f.start();
    wait_done(sy + kNormed, now);
    float v[T];
    f.run(at, load_now(sy + kTinyIn) == now, v);
    if ((lane & 3) == 0) {
        bool tiny = false;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float r = fmaxf(v[t] * su.gscale, 0.0f), o = r * r;
            tiny |= is_tiny(o);
            shh[static_cast<size_t>(t) * kSharedInter + 8 * group + (lane >> 2)] = o * kUp;
        }
        mark_tiny(tiny, sy + kTinyShared, now);
    }
}

// Block b of T: row b's experts and their weights (moe_select_kernel's: the 6 largest of sigmoid + bias, ties to the lower
// index). Then block 0 sorts all rows' choices into units.
__device__ __forceinline__ void choose(const float* rlog, const float* bias, const int16_t* gpu_slot, const RowSel& sel,
                                       uint32_t* sy, uint32_t now, int b, int T) {
    static_assert(kRT == kExperts);
    __shared__ alignas(16) float sc[kExperts];
    __shared__ float sg[kExperts];
    __shared__ int chosen[kTopK];
    const int t = threadIdx.x;
    const bool in = t < kExperts;
    const float bi = in ? bias[t] : 0.0f;
    wait_done(sy + kPart, now);
    float c = 0.0f;
    if (in) {
        const float s = 1.0f / (1.0f + expf(-rlog[b * kExperts + t]));
        c = s + bi;
        sg[t] = s;
        sc[t] = c;
    }
    __syncthreads();
    int rank = 0;
#pragma unroll 8
    for (int j = 0; j < kExperts; j += 4) {
        const float4 o = *reinterpret_cast<const float4*>(sc + j);
        rank += (o.x > c || (o.x == c && j < t)) + (o.y > c || (o.y == c && j + 1 < t)) +
                (o.z > c || (o.z == c && j + 2 < t)) + (o.w > c || (o.w == c && j + 3 < t));
    }
    if (in && rank < kTopK) chosen[rank] = t;
    __syncthreads();
    if (t == 0) {
        float sum = 0.0f;
        for (int i = 0; i < kTopK; ++i) sum += sg[chosen[i]];
        const float norm = kRoutedScale / (sum + 1e-20f);
        for (int i = 0; i < kTopK; ++i) {
            sel.ids[b * kTopK + i] = chosen[i];
            sel.wts[b * kTopK + i] = sg[chosen[i]] * norm;
        }
    }
    add_done(sy + kChosen, b, T);
    if (b != 0) return;
    // choice c's unit: experts in the order of their first choice, an expert's rows kUnitRows at a time
    static_assert(kMaxRows * kTopK <= 64);
    __shared__ int ex[kMaxRows * kTopK], key[kMaxRows * kTopK];
    wait_done(sy + kChosen, now);
    const int n = T * kTopK;
    int e = -1;
    if (t < n) ex[t] = e = sel.ids[t];
    __syncthreads();
    int first = t, nth = 0;
    if (t < n) {
        for (int i = t - 1; i >= 0; --i)
            if (ex[i] == e) first = i, ++nth;
        key[t] = first * kMaxRows + nth;
    }
    __syncthreads();
    static_assert(kMaxRows % kUnitRows == 0);
    const bool leads_one = t < n && nth % kUnitRows == 0;
    if (leads_one) {
        const int k = first * kMaxRows + nth;
        int place = 0;
        RowUnit u{gpu_slot[e], 1, {t, t, t, t}};
        for (int i = 0; i < n; ++i) {   // ascending, as an expert's rows lie
            place += key[i] % kUnitRows == 0 && key[i] < k;
            if (key[i] > k && key[i] < k + kUnitRows) {
                for (int j = u.n; j < kUnitRows; ++j) u.at[j] = i;
                ++u.n;
            }
        }
        sel.units[place] = u;
    }
    int leads = leads_one;
    for (int o = 16; o > 0; o >>= 1) leads += __shfl_xor_sync(0xffffffffu, leads, o);
    __syncthreads();   // the keys are read above
    if ((t & 31) == 0) key[t >> 5] = leads;
    __syncthreads();
    if (t == 0) *sel.n_units = key[0] + key[1];   // the first 48 threads have the choices
    if (t == 0) sy[kDealt] = 0;
    add_done(sy + kListed, 0, 1);
}

// The units in shared memory with their global scales (ends with a barrier); returns their number.
__device__ __forceinline__ int stage_units(const RowSel& sel, const R8Dev* table, RowUnit* un, float* gs) {
    const int n = *sel.n_units, t = threadIdx.x;
    if (t < n) {
        const RowUnit u = sel.units[t];
        un[t] = u;
        gs[t] = table[u.slot].gscale;
    }
    __syncthreads();
    return n;
}
// The products of a pass's unit: its rows' number rounded up to 1, 2 or 4.
__device__ __forceinline__ int run_rows(int n) { return n == 3 ? 4 : n; }
template <class Feed, class X>
__device__ __forceinline__ void run_unit(Feed& f, const X& x, int n, bool tiny, float (&v)[kUnitRows]) {
    if (n == 1) f.template run<1>(x, tiny, v);
    else if (n == 2) f.template run<2>(x, tiny, v);
    else f.template run<4>(x, tiny, v);
}

// The units' row groups, dealt out to whatever warps are there, one at a time: a warp draws its next one as it starts on
// the one before.
constexpr int kUpGroups = kInter / 8;
constexpr int kUpBlocks = 96;   // two an SM: more of them leave less L1 for the inputs
struct Deal {
    ExpertPool ex;
    const RowUnit* un;
    uint32_t* count;
    int total, drawn = 0, even = 0, odd = 0;   // (an array would lie in local memory)
    __device__ __forceinline__ void draw() {
        if ((threadIdx.x & 31) == 0) drawn = static_cast<int>(atomicAdd(count, 1u));
    }
    __device__ __forceinline__ void arrive(int i) { (i & 1 ? odd : even) = __shfl_sync(0xffffffffu, drawn, 0); }
    __device__ __forceinline__ int item(int i) const { return i & 1 ? odd : even; }
    __device__ __forceinline__ bool has(int i) const { return item(i) < total; }
    __device__ __forceinline__ Group operator()(int i) const {
        const uint8_t* e = ex.base + static_cast<size_t>(un[item(i) / kUpGroups].slot) * ex.stride;
        return group_at<kHidden>(e, e + kExNib, item(i) % kUpGroups);
    }
};
struct UnitRows {
    const float4* row[kUnitRows];
    __device__ __forceinline__ float4 operator()(int t, int c) const { return __ldg(row[t] + c); }
};

// Blocks 0 .. T-1 the choice, then blocks for the chosen experts' up, then the shared expert's down, behind all of the
// start.
template <int T>
__global__ void __launch_bounds__(kRT, 3) rows_moe_up_kernel(const float* rlog, const float* bias, const int16_t* gpu_slot,
                                                               ExpertPool ex, const float* xs, R8Dev sd, const float* shh,
                                                               float* hh, float* sho, RowSel sel, const uint32_t* tick,
                                                               uint32_t* sy) {
    __shared__ WarpRing ring[kRW];
    pdl_trigger();
    const uint32_t now = load_now(tick) + 1;
    int b = blockIdx.x;
    if (b < T) {
        choose(rlog, bias, gpu_slot, sel, sy, now, b, T);
        return;
    }
    b -= T;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const bool holds = (lane & 3) == 0;
    if (b >= kUpBlocks) {
        const int group = (b - kUpBlocks) * kRW + warp;
        OneGroup one{group_at<kSharedInter>(sd.nib, sd.scl, group)};
        RowFeed<kSharedInter, OneGroup> f(one, lane, ring[warp]);
        f.start();
        pdl_wait();
        float v[T];
        f.run(RowsAt<kSharedInter, T>(shh), load_now(sy + kTinyShared) == now, v);
        if (holds)
#pragma unroll
            for (int t = 0; t < T; ++t) sho[static_cast<size_t>(t) * kHidden + 8 * group + (lane >> 2)] = v[t] * sd.gscale;
        return;
    }
    __shared__ RowUnit un[T * kTopK];
    __shared__ float gs[T * kTopK];
    wait_done(sy + kListed, now);
    Deal deal{ex, un, sy + kDealt, 0};
    deal.draw();
    deal.total = stage_units(sel, ex.up, un, gs) * kUpGroups;
    deal.arrive(0);
    if (!deal.has(0)) return;   // (a warp for itself)
    RowFeed<kHidden, Deal> f(deal, lane, ring[warp]);
    deal.draw();
    f.start();
    const bool tiny = load_now(sy + kTinyIn) == now;   // of the start's norms, done before the router
    const float4* x4 = reinterpret_cast<const float4*>(xs);
    bool ty = false;
#pragma unroll 1
    for (int i = 0; deal.has(i); ++i) {
        const int item = deal.item(i), k = item / kUpGroups, row = 8 * (item % kUpGroups) + (lane >> 2);
        if (i) deal.draw();
        const RowUnit q = un[k];
        UnitRows xr;
#pragma unroll
        for (int j = 0; j < kUnitRows; ++j) xr.row[j] = x4 + static_cast<size_t>(q.at[j] / kTopK) * (kHidden / 4);
        float v[kUnitRows];
        run_unit(f, xr, q.n, tiny, v);
        if (holds)
#pragma unroll
            for (int t = 0; t < kUnitRows; ++t)
                if (t < q.n) {
                    const float u = fmaxf(v[t] * gs[k], 0.0f), o = u * u;
                    ty |= is_tiny(o);
                    hh[static_cast<size_t>(q.at[t]) * kInter + row] = o * kUp;
                }
    }
    mark_tiny(ty, sy + kTinyExpert, now);
}

// The experts' down and moe_combine_kernel's sum: a warp computes its 8 output rows of every unit one after another, then
// adds each token row's shared + weighted experts to its hidden state.
constexpr int kDownW = 7;   // 48 blocks, one for each SM: the inputs are other ones for every unit, too many for the L1
struct DownJob {
    ExpertPool ex;
    const RowUnit* un;
    const float4* h;
    int first, passes;
    __device__ __forceinline__ Group group(int pass, int warp) const {
        const uint8_t* e = ex.base + static_cast<size_t>(un[pass].slot) * ex.stride + kExpertUpBytes;
        return group_at<kInter>(e, e + kExNib, first + warp);
    }
    __device__ __forceinline__ int rows(int pass) const { return run_rows(un[pass].n); }
    __device__ __forceinline__ const float4* row(int pass, int j) const {
        return h + static_cast<size_t>(un[pass].at[j]) * (kInter / 4);
    }
};
template <int T>
__global__ void __launch_bounds__(32 * kDownW, 1) rows_moe_down_kernel(ExpertPool ex, const float* hh, const float* sho, RowSel sel,
                                                                          float* x, const uint32_t* tick, const uint32_t* sy) {
    pdl_trigger();
    __shared__ Ring<kDownW, kUnitRows, 3> ring;
    __shared__ RowUnit un[T * kTopK];
    __shared__ float gs[T * kTopK], gw[T * kTopK], ye[T * kTopK][8 * kDownW];
    const uint32_t now = load_now(tick) + 1;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, group = blockIdx.x * kDownW + warp, mine = 8 * warp + (lane >> 2);
    const bool holds = (lane & 3) == 0;
    wait_done(sy + kListed, now);
    if (t < T * kTopK) gw[t] = sel.wts[t];
    const int units = stage_units(sel, ex.down, un, gs);
    const DownJob job{ex, un, reinterpret_cast<const float4*>(hh), static_cast<int>(blockIdx.x) * kDownW, units};
    Stream<kInter, DownJob, kDownW, kUnitRows, 3> f(job, ring);
    f.start();
    pdl_wait();
    f.start_x();
    const bool tiny = load_now(sy + kTinyExpert) == now;
#pragma unroll 1
    for (int i = 0; i < units; ++i) {
        const RowUnit q = un[i];
        float v[kUnitRows];
        run_unit(f, i, q.n, tiny, v);
        if (holds)
#pragma unroll
            for (int j = 0; j < kUnitRows; ++j)
                if (j < q.n) ye[q.at[j]][mine] = v[j] * gs[i];
    }
    if (holds)
#pragma unroll
        for (int r = 0; r < T; ++r) {
            const size_t at = static_cast<size_t>(r) * kHidden + 8 * group + (lane >> 2);
            float sum = sho[at] + 0.0f;
#pragma unroll
            for (int k = 0; k < kTopK; ++k) sum += gw[r * kTopK + k] * ye[r * kTopK + k][mine];
            x[at] = x[at] + sum;
        }
}

R8Dev dev(const R8& w) { return {w.nib, w.scl, w.gscale}; }

// f(integral_constant<rows>) for 2 to 8 rows.
template <class F>
void with_rows(int rows, const F& f) {
    switch (rows) {
    case 2: return f(std::integral_constant<int, 2>{});
    case 3: return f(std::integral_constant<int, 3>{});
    case 4: return f(std::integral_constant<int, 4>{});
    case 5: return f(std::integral_constant<int, 5>{});
    case 6: return f(std::integral_constant<int, 6>{});
    case 7: return f(std::integral_constant<int, 7>{});
    case 8: return f(std::integral_constant<int, 8>{});
    }
}

}  // namespace

void rows_embed(const uint16_t* table, const VerifyIn* in, int* ids, const int* pos, int* prompt_end, int rows, float* x,
                cudaStream_t s) {
    launch_pdl(rows_embed_kernel, dim3(rows), kRT, 0, s, table, in, ids, pos, prompt_end, x);
}
void rows_in_proj(const R8& w, const float* norm, const MambaW& m, int rows, const float* x, float* xs, float* conv_state,
                  float* raw, float* zs, float* log, const StepIn* in, const RowSync& sync, int layer, cudaStream_t s) {
    with_rows(rows, [&](auto t) {
        launch_pdl(rows_in_proj_kernel<t(), OneSeq>, dim3(rows + kInBlocks), kRT, 0, s, dev(w), norm, m, x, xs, zs,
                   OneSeq{in, conv_state, raw, log}, sync.tick(), sync.layer(layer));
    });
}
void rows_in_proj(const R8& w, const float* norm, const MambaW& m, int rows, const float* x, float* xs, float* zs,
                  const SlotMamba& at, const BatchTab* tab, const RowSync& sync, int layer, cudaStream_t s) {
    with_rows(rows, [&](auto t) {
        launch_pdl(rows_in_proj_kernel<t(), ManySeqs>, dim3(rows + kInBlocks), kRT, 0, s, dev(w), norm, m, x, xs, zs,
                   ManySeqs{at, tab}, sync.tick(), sync.layer(layer));
    });
}
void rows_ssm(const MambaW& m, int rows, const SlotMamba& at, const BatchTab* tab, float* y, const RowSync& sync, int layer,
              cudaStream_t s) {
    with_rows(rows, [&](auto t) {
        launch_pdl(rows_ssm_slots_kernel<t()>, dim3(kMHeads, rows), 256, 0, s, m, at, tab, y, sync.tick(), sync.layer(layer));
    });
}
void rows_ssm(const MambaW& m, int rows, const float* log, const StepIn* in, float* ssm_state, float* y, const RowSync& sync,
              int layer, cudaStream_t s) {
    with_rows(rows, [&](auto t) {
        launch_pdl(rows_ssm_kernel<t()>, dim3(kMHeads), 256, 0, s, m, log, in, ssm_state, y, sync.tick(), sync.layer(layer));
    });
}
void rows_out_proj(const R8& w, const MambaW& m, int rows, const float* y, const float* zs, float* xs, float* x,
                   const RowSync& sync, int layer, cudaStream_t s) {
    with_rows(rows, [&](auto t) {
        launch_pdl(rows_out_kernel<t(), true>, dim3(2 * rows + kOutBlocks), kRT, 0, s, dev(w), y, zs, m.norm_w, xs, x, sync.tick(),
                   sync.layer(layer));
    });
}
void rows_qkv(const R8& w, const float* norm, int rows, const float* x, float* xs, float* qkv, const RowSync& sync, int layer,
              cudaStream_t s) {
    with_rows(rows, [&](auto t) {
        launch_pdl(rows_hidden_kernel<t()>, dim3(rows + kQKV / 8 / kRW), kRT, 0, s, dev(w), norm, x, xs, qkv, kQKV, sync.tick(),
                   sync.layer(layer));
    });
}
void rows_o_proj(const R8& w, int rows, const float* in, float* xs, float* x, const RowSync& sync, int layer, cudaStream_t s) {
    with_rows(rows, [&](auto t) {
        launch_pdl(rows_out_kernel<t(), false>, dim3(2 * rows + kOutBlocks), kRT, 0, s, dev(w), in, nullptr, nullptr, xs, x,
                   sync.tick(), sync.layer(layer));
    });
}
void rows_moe_start(const uint16_t* router, const R8& sh_up, const float* norm, int rows, const float* x, float* xs,
                    float* rlog, float* shh, const RowSync& sync, int layer, cudaStream_t s) {
    with_rows(rows, [&](auto t) {
        launch_pdl(rows_moe_start_kernel<t()>, dim3(rows + kRouterBlocks + kShUpBlocks), kRT, 0, s, router, dev(sh_up), norm, x, xs,
                   rlog, shh, sync.tick(), sync.layer(layer));
    });
}
void rows_moe_up(const float* rlog, const float* bias, const int16_t* gpu_slot, const ExpertPool& ex, int rows, const float* xs,
                 const R8& sh_down, const float* shh, float* hh, float* sho, const RowSel& sel, const RowSync& sync, int layer,
                 cudaStream_t s) {
    with_rows(rows, [&](auto t) {
        launch_pdl(rows_moe_up_kernel<t()>, dim3(rows + kUpBlocks + kShDownBlocks), kRT, 0, s, rlog, bias, gpu_slot, ex, xs,
                   dev(sh_down), shh, hh, sho, sel, sync.tick(), sync.layer(layer));
    });
}
void rows_moe_down(const ExpertPool& ex, int rows, const float* hh, const float* sho, const RowSel& sel, float* x,
                   const RowSync& sync, int layer, cudaStream_t s) {
    with_rows(rows, [&](auto t) {
        launch_pdl(rows_moe_down_kernel<t()>, dim3(kHidden / 8 / kDownW), 32 * kDownW, 0, s, ex, hh, sho, sel, x, sync.tick(),
                   sync.layer(layer));
    });
}
void rows_head(const R8& w, const float* norm, int rows, const float* x, float* xs, float* logits, const RowSync& sync,
               cudaStream_t s) {
    with_rows(rows, [&](auto t) {
        launch_pdl(rows_hidden_kernel<t()>, dim3(rows + kVocab / 8 / kRW), kRT, 0, s, dev(w), norm, x, xs, logits, kVocab,
                   sync.tick(), sync.layer(kLayers));
    });
}

}  // namespace fp4::nh
