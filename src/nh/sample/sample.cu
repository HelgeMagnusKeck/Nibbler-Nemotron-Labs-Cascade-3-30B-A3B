// sample.cu - the next-token sampler (sample.h): three kernels of 128 blocks over the logits (statistics and a radix
// histogram; a second radix level, skipped when the first leaves few keys; gathering the candidates). The last block
// of each finishes its level; the third's ranks the candidates, applies the chain and writes token and logprobs.
#include "src/nh/sample/sample.h"

#include "src/nh/pdl.cuh"

#include <cfloat>
#include <climits>
#include <cstdint>

namespace fp4::nh {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kPerThread = 4;
constexpr int kPerBlock = kThreads * kPerThread;          // logits per block: 128 blocks for 131072
constexpr int kMaxBlocks = kSampleMaxVocab / kPerBlock;
constexpr int kNC = kSampleCandidates;
static_assert(kNC == kThreads, "the last stage holds one candidate per thread");
constexpr int kCap = 1024;            // gathered keys the last block ranks directly (each against all: n^2 / 256)
constexpr int kDigit = 12;
constexpr int kBins = 1 << kDigit;
constexpr int kIdBits = 17;
constexpr uint32_t kIdMask = (1u << kIdBits) - 1;
constexpr int kD1Shift = 32 + kIdBits - kDigit;           // key bits 48..37: sign, exponent, 3 mantissa bits
constexpr int kD2Shift = kD1Shift - kDigit;               // key bits 36..25
constexpr unsigned kFull = 0xffffffffu;
static_assert(kSampleMaxVocab == 1 << kIdBits);

// Scratch shared by the three kernels of one call. The histograms, counters and window counts are left zeroed by
// the last block that reads them, so a call needs no memset (and static storage starts zeroed).
struct State {
    alignas(16) uint32_t hist1[kBins];
    alignas(16) uint32_t hist2[kBins];
    float part_m[kMaxBlocks], part_s[kMaxBlocks], part_v[kMaxBlocks];
    int part_i[kMaxBlocks];
    uint32_t part_f[kMaxBlocks];   // logits above -inf
    uint32_t ticket[3];
    uint32_t n_buf;
    float lse;
    int argmax;
    int nc;
    // the gather threshold: g logits have key >> shift >= prefix, of them above have key >> shift > prefix
    int shift;
    uint32_t prefix, above, g;
    uint32_t g1;      // g after the first level (for sample_stats)
    int refine;       // g > kCap after the first level: the second runs
    int fallback;     // g > kCap after the second: the last block finishes alone
    unsigned long long buf[kCap];
    // window counts per token id; only gathered ids are ever counted, and the last block zeroes those
    uint32_t wcount[kSampleMaxVocab];
};
#ifdef FP4_SAMPLE_ROWS   // sample_rows.cu: the same kernels, a token row for each blockIdx.y
__device__ State g_rows[FP4_SAMPLE_ROWS];
__device__ uint32_t g_rows_done;
#define g_st g_rows[blockIdx.y]
#define FP4_ROW static_cast<int>(blockIdx.y)
#define FP4_OWN , int own   // 1: every row has parameters and a position of its own, 0: they share row 0's
#else
__device__ State g_st;
#define FP4_ROW 0
#define FP4_OWN
#endif

// NaN ranks as -inf, -0 as +0 (so equal logits tie by id, as argmax_next's comparison has it).
__device__ __forceinline__ float clean(float v) {
    if (v != v) return -INFINITY;
    return v == 0.0f ? 0.0f : v;
}

// A total order on (logit desc, id asc) as one integer: the float's bits made monotone, then the id reversed.
__device__ __forceinline__ unsigned long long key_of(float v, int id) {
    const uint32_t u = __float_as_uint(v);
    const uint32_t f = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return (static_cast<unsigned long long>(f) << kIdBits) | (kIdMask - static_cast<uint32_t>(id));
}
__device__ __forceinline__ float key_value(unsigned long long k) {
    const uint32_t f = static_cast<uint32_t>(k >> kIdBits);
    return __uint_as_float((f & 0x80000000u) ? (f & 0x7fffffffu) : ~f);
}
__device__ __forceinline__ int key_id(unsigned long long k) {
    return static_cast<int>(kIdMask - static_cast<uint32_t>(k & kIdMask));
}

// Running max, sum of exp relative to it, and argmax (ties to the lower id).
struct Acc {
    float m, s, bv;
    int bi;
};
__device__ __forceinline__ void merge(Acc& a, const Acc& b) {
    const float m = fmaxf(a.m, b.m);
    a.s = m == -INFINITY ? 0.0f : a.s * expf(a.m - m) + b.s * expf(b.m - m);
    a.m = m;
    if (b.bv > a.bv || (b.bv == a.bv && b.bi < a.bi)) {
        a.bv = b.bv;
        a.bi = b.bi;
    }
}
// The block's Acc in thread 0. merge is commutative bit for bit, so the butterfly leaves every lane the same value
// and the result does not depend on timing.
__device__ Acc block_acc(Acc a, Acc* sh) {
    for (int o = 16; o > 0; o >>= 1) {
        Acc b;
        b.m = __shfl_xor_sync(kFull, a.m, o);
        b.s = __shfl_xor_sync(kFull, a.s, o);
        b.bv = __shfl_xor_sync(kFull, a.bv, o);
        b.bi = __shfl_xor_sync(kFull, a.bi, o);
        merge(a, b);
    }
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x == 0)
        for (int w = 1; w < kWarps; ++w) merge(a, sh[w]);
    return a;
}

// Inclusive scan over the block's threads in thread order, *total the sum of all; sh holds kWarps values.
template <class T>
__device__ T block_scan(T v, T* sh, T* total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int o = 1; o < 32; o <<= 1) {
        const T n = __shfl_up_sync(kFull, v, o);
        if (lane >= o) v += n;
    }
    if (lane == 31) sh[w] = v;
    __syncthreads();
    T base = 0, all = 0;
    for (int i = 0; i < kWarps; ++i) {
        const T x = sh[i];
        if (i < w) base += x;
        all += x;
    }
    __syncthreads();
    *total = all;
    return v + base;
}

// True in every thread of the block that finished last; the others may return. The fence publishes the block's
// global writes before its ticket is counted.
__device__ bool last_block(uint32_t* ticket, int* s_flag) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) *s_flag = atomicAdd(ticket, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!*s_flag) return false;
    __threadfence();
    return true;
}

// A radix level's histogram of kBins: thread t owns bins 16t .. 16t + 15, loaded (and cleared) as four 16-byte loads
// issued together: one L2 round trip, not sixteen.
constexpr int kPerBin = kBins / kThreads;
static_assert(kPerBin == 16);
__device__ void load_bins(uint32_t* hist, uint4 q[4]) {
    uint4* h4 = reinterpret_cast<uint4*>(hist) + threadIdx.x * 4;
    for (int i = 0; i < 4; ++i) q[i] = __ldcg(h4 + i);
    for (int i = 0; i < 4; ++i) h4[i] = make_uint4(0, 0, 0, 0);
}

// The bin b where the count from the top reaches need; *above = count in the bins above b, *in_b = count in b (> 0
// only in the one thread that found it).
__device__ void find_bin(const uint4 q[4], uint32_t need, uint32_t* sh, uint32_t* b, uint32_t* above, uint32_t* in_b) {
    constexpr int kPer = kPerBin;
    uint32_t h[kPer], sum = 0;
    for (int i = 0; i < 4; ++i) {
        h[4 * i] = q[i].x;
        h[4 * i + 1] = q[i].y;
        h[4 * i + 2] = q[i].z;
        h[4 * i + 3] = q[i].w;
    }
    for (int k = 0; k < kPer; ++k) sum += h[k];
    uint32_t total;
    const uint32_t incl = block_scan(sum, sh, &total);
    uint32_t acc = total - incl;   // in the bins of higher threads
    *in_b = 0;
    if (acc < need && acc + sum >= need) {
        for (int k = kPer - 1; k >= 0; --k) {
            if (acc + h[k] >= need) {
                *b = threadIdx.x * kPer + k;
                *above = acc;
                *in_b = h[k];
                break;
            }
            acc += h[k];
        }
    }
}

// Philox4x32-10 (Salmon et al., SC 2011): ten rounds of two 32x32->64 products, the key bumped by the Weyl
// constants each round. First output word of counter (step, 0, 0, 0).
__device__ uint32_t philox(uint64_t seed, uint32_t step) {
    uint32_t c0 = step, c1 = 0, c2 = 0, c3 = 0;
    uint32_t k0 = static_cast<uint32_t>(seed), k1 = static_cast<uint32_t>(seed >> 32);
    for (int r = 0; r < 10; ++r) {
        const uint32_t lo0 = 0xD2511F53u * c0, hi0 = __umulhi(0xD2511F53u, c0);
        const uint32_t lo1 = 0xCD9E8D57u * c2, hi1 = __umulhi(0xCD9E8D57u, c2);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c0;
}

// ---------------------------------------------------------------------------------------------- kernel 1
// Per block: max, sum of exp, argmax, the count of logits above -inf and a 12-bit histogram of the keys. Last block:
// the log-sum-exp, the argmax and the first radix level (the bin holding the nc-th largest key). nc stops at the
// count above -inf: a masked token can never be drawn, and a mask leaving fewer than 256 would otherwise tie
// a hundred thousand -inf keys at the threshold (the slow near-tie path).
__global__ void __launch_bounds__(kThreads) stats_kernel(const float* __restrict__ logits, int vocab) {
    pdl_trigger();
    pdl_wait();
    logits += static_cast<size_t>(FP4_ROW) * vocab;
    __shared__ uint32_t hist[kBins];
    __shared__ Acc sacc[kWarps];
    __shared__ uint32_t sscan[kWarps];
    __shared__ int flag;
    const int t = threadIdx.x;
    for (int i = t; i < kBins; i += kThreads) hist[i] = 0;
    __syncthreads();
    float v[kPerThread];
    Acc a{-INFINITY, 0.0f, -INFINITY, INT_MAX};
    uint32_t finite = 0;
    for (int j = 0; j < kPerThread; ++j) {
        const int idx = blockIdx.x * kPerBlock + j * kThreads + t;
        v[j] = idx < vocab ? clean(logits[idx]) : -INFINITY;
        if (idx < vocab) {
            a.m = fmaxf(a.m, v[j]);
            if (v[j] > a.bv || (v[j] == a.bv && idx < a.bi)) {
                a.bv = v[j];
                a.bi = idx;
            }
            finite += v[j] > -INFINITY;
            atomicAdd(&hist[key_of(v[j], idx) >> kD1Shift], 1u);
        }
    }
    if (a.m != -INFINITY)
        for (int j = 0; j < kPerThread; ++j) a.s += expf(v[j] - a.m);
    for (int o = 16; o > 0; o >>= 1) finite += __shfl_xor_sync(kFull, finite, o);
    if ((t & 31) == 0) sscan[t >> 5] = finite;
    a = block_acc(a, sacc);   // its barrier also publishes sscan
    if (t == 0) {
        for (int w = 1; w < kWarps; ++w) finite += sscan[w];
        g_st.part_m[blockIdx.x] = a.m;
        g_st.part_s[blockIdx.x] = a.s;
        g_st.part_v[blockIdx.x] = a.bv;
        g_st.part_i[blockIdx.x] = a.bi;
        g_st.part_f[blockIdx.x] = finite;
    }
    __syncthreads();
    for (int i = t; i < kBins; i += kThreads)
        if (hist[i]) atomicAdd(&g_st.hist1[i], hist[i]);
    if (!last_block(&g_st.ticket[0], &flag)) return;

    Acc b{-INFINITY, 0.0f, -INFINITY, INT_MAX};
    uint32_t f = 0;
    if (t < static_cast<int>(gridDim.x)) {
        b.m = __ldcg(&g_st.part_m[t]);
        b.s = __ldcg(&g_st.part_s[t]);
        b.bv = __ldcg(&g_st.part_v[t]);
        b.bi = __ldcg(&g_st.part_i[t]);
        f = __ldcg(&g_st.part_f[t]);
    }
    uint4 q[4];
    load_bins(g_st.hist1, q);
    uint32_t total_f;
    block_scan(f, sscan, &total_f);
    int nc = vocab < kNC ? vocab : kNC;
    if (total_f > 0 && total_f < static_cast<uint32_t>(nc)) nc = static_cast<int>(total_f);
    uint32_t bin = 0, above = 0, in_b = 0;
    find_bin(q, static_cast<uint32_t>(nc), sscan, &bin, &above, &in_b);
    if (in_b) {
        const uint32_t g = above + in_b;
        g_st.shift = kD1Shift;
        g_st.prefix = bin;
        g_st.above = above;
        g_st.g = g;
        g_st.g1 = g;
        g_st.refine = g > static_cast<uint32_t>(kCap);
        g_st.fallback = 0;
    }
    b = block_acc(b, sacc);
    if (t == 0) {
        g_st.lse = b.s > 0.0f ? b.m + logf(b.s) : -INFINITY;
        g_st.argmax = b.bi == INT_MAX ? 0 : b.bi;
        g_st.nc = nc;
        g_st.ticket[0] = 0;
    }
}

// ---------------------------------------------------------------------------------------------- kernel 2
// Only when the first level left more than kCap keys: a histogram of the next 12 key bits over the logits in the
// first level's bin; last block: the second level.
__global__ void __launch_bounds__(kThreads) refine_kernel(const float* __restrict__ logits, int vocab) {
    pdl_trigger();
    pdl_wait();
    __shared__ uint32_t sscan[kWarps];
    __shared__ int flag;
    if (!g_st.refine) return;
    logits += static_cast<size_t>(FP4_ROW) * vocab;
    const int t = threadIdx.x, lane = t & 31;
    const uint32_t b1 = g_st.prefix;
    for (int j = 0; j < kPerThread; ++j) {
        const int idx = blockIdx.x * kPerBlock + j * kThreads + t;
        unsigned long long k = 0;
        if (idx < vocab) k = key_of(clean(logits[idx]), idx);
        const bool in = idx < vocab && static_cast<uint32_t>(k >> kD1Shift) == b1;
        const unsigned act = __ballot_sync(kFull, in);
        if (in) {
            // near-ties put a whole warp into one bin: one atomic per distinct digit
            const uint32_t d = static_cast<uint32_t>(k >> kD2Shift) & (kBins - 1);
            const unsigned peers = __match_any_sync(act, d);
            if (lane == __ffs(peers) - 1) atomicAdd(&g_st.hist2[d], static_cast<uint32_t>(__popc(peers)));
        }
    }
    if (!last_block(&g_st.ticket[1], &flag)) return;

    const uint32_t above1 = g_st.above;
    uint4 q[4];
    load_bins(g_st.hist2, q);
    uint32_t bin = 0, above = 0, in_b = 0;
    find_bin(q, static_cast<uint32_t>(g_st.nc) - above1, sscan, &bin, &above, &in_b);
    if (in_b) {
        const uint32_t g = above1 + above + in_b;
        g_st.shift = kD2Shift;
        g_st.prefix = (b1 << kDigit) | bin;
        g_st.above = above1 + above;
        g_st.g = g;
        g_st.fallback = g > static_cast<uint32_t>(kCap);
    }
    if (t == 0) g_st.ticket[1] = 0;
}

// ---------------------------------------------------------------------------------------------- kernel 3
// The last block's shared memory.
struct Pick {
    unsigned long long keys[kCap];   // the gathered keys
    unsigned long long raw[kNC];     // the candidates by raw logit, best first
    unsigned long long pen[kNC];     // by penalized logit
    unsigned long long sort[kThreads];   // sort_desc's exchange
    uint32_t bins[kThreads];
    uint32_t uscan[kWarps];
    float fscan[kWarps];
    int n, keep_p, keep_m, sel, last, digit;
    uint32_t above, g;
    float ck;
};

__device__ __forceinline__ int window_start(int last_n, int at) {
    return last_n > 0 && at + 1 - last_n > 0 ? at + 1 - last_n : 0;
}

// wcount[tok] += 1 for the window's tokens j = first, first + stride, ... <= at whose key >> r >= prefix, i.e. the
// gathered ones: a token is a candidate exactly when its logit passes the gather's threshold, so no lookup is needed.
__device__ void count_window(const float* __restrict__ logits, int vocab, const int* ids, int first, int stride, int at,
                             int r, unsigned long long prefix) {
    for (int j = first; j <= at; j += stride) {
        const int tok = ids[j];
        if (tok >= 0 && tok < vocab && (key_of(clean(logits[tok]), tok) >> r) >= prefix)
            atomicAdd(&g_st.wcount[tok], 1u);
    }
}

// The radix select's state in the last block: the keys with key >> r >= prefix, g of them, above of them with
// key >> r > prefix, contain the nc largest.
struct Sel {
    int r;
    unsigned long long prefix;
    uint32_t above, g;
};

// Narrows s with 8-bit digits until g <= target (or the whole key is fixed: then g == nc, the keys being distinct).
// for_each(f) calls f(key) for every key of the set this thread owns. A set of near-ties is mostly one digit, so
// counts go to shared memory in runs, one atomic per change of digit.
template <class ForEach>
__device__ void narrow(ForEach for_each, uint32_t target, Sel& s, Pick& p) {
    const int t = threadIdx.x;
    const uint32_t nc = static_cast<uint32_t>(g_st.nc);
    while (s.g > target && s.r > 0) {
        const int w = s.r < 8 ? s.r : 8, sh = s.r - w;
        const uint32_t mask = (1u << w) - 1;
        p.bins[t] = 0;
        __syncthreads();
        int run_d = -1;
        uint32_t run_n = 0;
        for_each([&](unsigned long long k) {
            if ((k >> s.r) != s.prefix) return;
            const int d = static_cast<int>((k >> sh) & mask);
            if (d != run_d) {
                if (run_n) atomicAdd(&p.bins[run_d], run_n);
                run_d = d;
                run_n = 0;
            }
            ++run_n;
        });
        if (run_n) atomicAdd(&p.bins[run_d], run_n);
        __syncthreads();
        const uint32_t h = t <= static_cast<int>(mask) ? p.bins[t] : 0;
        uint32_t total;
        const uint32_t incl = block_scan(h, p.uscan, &total);
        const uint32_t up = total - incl, need = nc - s.above;
        if (t <= static_cast<int>(mask) && up < need && up + h >= need) {
            p.digit = t;
            p.above = s.above + up;
            p.g = s.above + up + h;
        }
        __syncthreads();
        s.prefix = (s.prefix << w) | static_cast<unsigned long long>(p.digit);
        s.above = p.above;
        s.g = p.g;
        s.r = sh;
        __syncthreads();
    }
}

// More than kCap keys share the second level's 24-bit prefix (near-ties): narrow over the whole vocabulary in this
// block, then gather (and count the window, which the grid could not: the threshold was not known). Slow (each
// digit reads every logit) but only for such rows.
__device__ int fallback_gather(const float* __restrict__ logits, int vocab, const int* ids, int w0, int at,
                               bool penalize, Sel& s, Pick& p) {
    const int t = threadIdx.x;
    narrow(
        [&](auto&& f) {
            for (int idx = t; idx < vocab; idx += kThreads) f(key_of(clean(logits[idx]), idx));
        },
        static_cast<uint32_t>(kCap), s, p);
    if (t == 0) p.n = 0;
    __syncthreads();
    for (int idx = t; idx < vocab; idx += kThreads) {
        const unsigned long long k = key_of(clean(logits[idx]), idx);
        if ((k >> s.r) >= s.prefix) p.keys[atomicAdd(&p.n, 1)] = k;
    }
    if (penalize) count_window(logits, vocab, ids, w0 + t, kThreads, at, s.r, s.prefix);
    __syncthreads();
    return p.n;
}

// Sorts one key per thread over the block, largest at thread 0: bitonic, partners closer than a warp by shuffles,
// the rest (6 of the 36 steps) through shared memory.
__device__ unsigned long long sort_desc(unsigned long long x, unsigned long long* sh) {
    const int t = threadIdx.x;
    for (int k = 2; k <= kThreads; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            unsigned long long y;
            if (j >= 32) {
                sh[t] = x;
                __syncthreads();
                y = sh[t ^ j];
                __syncthreads();
            } else {
                y = __shfl_xor_sync(kFull, x, j);
            }
            const bool keep_max = ((t & k) == 0) == ((t & j) == 0);
            x = keep_max ? (x > y ? x : y) : (x < y ? x : y);
        }
    }
    return x;
}

// The nc largest of p.keys[0 .. n) (all distinct, s describing them), sorted into dst, best first; 0 pads past nc.
__device__ void top_sorted(int n, Sel& s, Pick& p, unsigned long long* dst) {
    const int t = threadIdx.x;
    narrow(
        [&](auto&& f) {
            for (int i = t; i < n; i += kThreads) f(p.keys[i]);
        },
        static_cast<uint32_t>(g_st.nc), s, p);
    if (t == 0) p.n = 0;
    __syncthreads();
    for (int i = t; i < n; i += kThreads) {
        const unsigned long long k = p.keys[i];
        if ((k >> s.r) >= s.prefix) dst[atomicAdd(&p.n, 1)] = k;
    }
    __syncthreads();
    const unsigned long long x = t < p.n ? dst[t] : 0;
    __syncthreads();
    dst[t] = sort_desc(x, p.sort);
    __syncthreads();
}

__global__ void __launch_bounds__(kThreads) pick_kernel(const float* __restrict__ logits, int vocab, SampleParams* prm,
                                                         int* ids, int* pos, const int* prompt_end, SampleOut* out FP4_OWN) {
    pdl_trigger();
    pdl_wait();
    __shared__ Pick p;
    __shared__ int flag;
    const int t = threadIdx.x, lane = t & 31;
    const bool fallback = g_st.fallback != 0;
    logits += static_cast<size_t>(FP4_ROW) * vocab;
    out += FP4_ROW;
#ifdef FP4_SAMPLE_ROWS
    prm += own * FP4_ROW, pos += own * FP4_ROW;
    const int ahead = own ? 0 : FP4_ROW;
#else
    constexpr int ahead = 0;
#endif
    // every block reads these before the last one changes step and pos
    const SampleParams P = *prm;
    const int at = *pos + ahead;
    const bool penalize = P.last_n != 0 && (P.repetition != 1.0f || P.frequency != 0.0f || P.presence != 0.0f);
    const int w0 = window_start(P.last_n, at);
    if (!fallback) {
        const int shift = g_st.shift;
        const uint32_t prefix = g_st.prefix;
        if (penalize)
            count_window(logits, vocab, ids, w0 + blockIdx.x * kThreads + t, gridDim.x * kThreads, at, shift, prefix);
        for (int j = 0; j < kPerThread; ++j) {
            const int idx = blockIdx.x * kPerBlock + j * kThreads + t;
            unsigned long long k = 0;
            if (idx < vocab) k = key_of(clean(logits[idx]), idx);
            const bool in = idx < vocab && static_cast<uint32_t>(k >> shift) >= prefix;
            const unsigned act = __ballot_sync(kFull, in);
            if (act) {
                const int leader = __ffs(act) - 1;
                uint32_t base = 0;
                if (lane == leader) base = atomicAdd(&g_st.n_buf, static_cast<uint32_t>(__popc(act)));
                base = __shfl_sync(kFull, base, leader);
                if (in) g_st.buf[base + __popc(act & ((1u << lane) - 1))] = k;
            }
        }
    }
    if (!last_block(&g_st.ticket[2], &flag)) return;

    // ---- the candidates, best first
    Sel s{g_st.shift, g_st.prefix, g_st.above, g_st.g};
    int n;
    if (!fallback) {
        n = static_cast<int>(s.g);
        for (int i = t; i < n; i += kThreads) p.keys[i] = __ldcg(&g_st.buf[i]);
        __syncthreads();
    } else {
        n = fallback_gather(logits, vocab, ids, w0, at, penalize, s, p);
    }
    const int nc = g_st.nc;
    const float lse = g_st.lse;
    top_sorted(n, s, p, p.raw);

    const unsigned long long kraw = t < nc ? p.raw[t] : 0;
    const int id = key_id(kraw);
    const unsigned long long* order = p.raw;
    if (penalize) {
        const int c = t < nc ? static_cast<int>(__ldcg(&g_st.wcount[id])) : 0;
        __syncthreads();
        for (int i = t; i < n; i += kThreads) g_st.wcount[key_id(p.keys[i])] = 0;   // every id that can count
        float l = key_value(kraw);
        if (c > 0) {
            if (l <= 0.0f) l *= P.repetition;
            else l /= P.repetition;
            l -= static_cast<float>(c) * P.frequency + static_cast<float>(c > 0) * P.presence;
        }
        p.pen[t] = sort_desc(t < nc ? key_of(clean(l), id) : 0, p.sort);
        __syncthreads();
        order = p.pen;
    }

    // ---- the choice
    int chosen;
    const float T = P.temperature;
    if (!(T > 0.0f)) {
        chosen = penalize ? key_id(order[0]) : g_st.argmax;
    } else {
        const int kk = P.top_k <= 0 || P.top_k > nc ? nc : P.top_k;
        const float l0 = key_value(order[0]);
        const float e = t < kk ? expf((key_value(order[t]) - l0) / T) : 0.0f;   // p / p_max
        float sum;
        const float c = block_scan(e, p.fscan, &sum);
        if (t == 0) {
            p.keep_p = kk - 1;
            p.keep_m = P.min_p > 0.0f ? 0 : kk - 1;
            p.sel = INT_MAX;
            p.last = INT_MAX;
        }
        __syncthreads();
        if (P.top_p < 1.0f && t < kk && c >= P.top_p * sum) atomicMin(&p.keep_p, t);
        if (P.min_p > 0.0f && t < kk && e >= P.min_p) atomicMax(&p.keep_m, t);
        __syncthreads();
        const int keep = p.keep_p < p.keep_m ? p.keep_p : p.keep_m;
        if (t == keep) p.ck = c;
        __syncthreads();
        const float ck = p.ck;
        const float u = static_cast<float>(philox(P.seed, P.step + ahead) >> 8) * (1.0f / 16777216.0f);
        const float target = u * ck;
        if (t <= keep && c > target) atomicMin(&p.sel, t);
        if (t <= keep && c >= ck) atomicMin(&p.last, t);   // u * ck rounded up to ck: the last token with mass
        __syncthreads();
        chosen = key_id(order[p.sel != INT_MAX ? p.sel : p.last]);
    }

    // ---- outputs
    int n_top = P.top_logprobs < 0 ? 0 : P.top_logprobs;
    if (n_top > kSampleMaxTop) n_top = kSampleMaxTop;
    if (n_top > nc) n_top = nc;
    if (t < n_top) {
        out->top_ids[t] = id;
        out->top_logprobs[t] = key_value(kraw) - lse;
    }
    if (t == 0) {
        if (at + 1 >= *prompt_end) ids[at + 1] = chosen;   // inside the prompt the next id is the prompt's own
        out->token = chosen;
        out->logprob = clean(logits[chosen]) - lse;
        out->n_top = n_top;
    }
    if (t == 0 || t < n_top) __threadfence_system();
    __syncthreads();
    if (t == 0) {
#ifdef FP4_SAMPLE_ROWS
        g_st.n_buf = 0;
        g_st.ticket[2] = 0;
        if (own) return;   // the caller moves them
        __threadfence();
        if (atomicAdd(&g_rows_done, 1u) != gridDim.y - 1) return;   // the last row to end moves step and position
        __threadfence_system();
        g_rows_done = 0;
        prm->step = P.step + gridDim.y;
        *pos = at - ahead + static_cast<int>(gridDim.y);
#else
        prm->step = P.step + 1;
        g_st.n_buf = 0;
        g_st.ticket[2] = 0;
        *pos = at + 1;
#endif
    }
}

}  // namespace

#ifdef FP4_SAMPLE_ROWS
void sample_rows(const float* logits, int vocab, int rows, SampleParams* params, int* ids, int* pos, const int* prompt_end,
                 SampleOut* out, cudaStream_t s, bool own) {
    if (vocab < 1 || vocab > kSampleMaxVocab || rows < 1 || rows > FP4_SAMPLE_ROWS) return;
    const dim3 grid((vocab + kPerBlock - 1) / kPerBlock, rows);
    launch_pdl(stats_kernel, grid, kThreads, 0, s, logits, vocab);
    launch_pdl(refine_kernel, grid, kThreads, 0, s, logits, vocab);
    launch_pdl(pick_kernel, grid, kThreads, 0, s, logits, vocab, params, ids, pos, prompt_end, out, own);
}
#else
void sample_next(const float* logits, int vocab, SampleParams* params, int* ids, int* pos, const int* prompt_end,
                 SampleOut* out, cudaStream_t s) {
    if (vocab < 1 || vocab > kSampleMaxVocab) return;
    const int blocks = (vocab + kPerBlock - 1) / kPerBlock;
    launch_pdl(stats_kernel, dim3(blocks), kThreads, 0, s, logits, vocab);
    launch_pdl(refine_kernel, dim3(blocks), kThreads, 0, s, logits, vocab);
    launch_pdl(pick_kernel, dim3(blocks), kThreads, 0, s, logits, vocab, params, ids, pos, prompt_end, out);
}

cudaError_t sample_stats(SampleStats* st) {
    State* d = nullptr;
    cudaError_t e = cudaGetSymbolAddress(reinterpret_cast<void**>(&d), g_st);
    if (e != cudaSuccess) return e;
    uint32_t g1 = 0, g = 0;
    int fb = 0;
    if ((e = cudaMemcpy(&g1, &d->g1, 4, cudaMemcpyDeviceToHost)) != cudaSuccess) return e;
    if ((e = cudaMemcpy(&g, &d->g, 4, cudaMemcpyDeviceToHost)) != cudaSuccess) return e;
    if ((e = cudaMemcpy(&fb, &d->fallback, 4, cudaMemcpyDeviceToHost)) != cudaSuccess) return e;
    st->g1 = static_cast<int>(g1);
    st->g2 = static_cast<int>(g);
    st->fallback = fb;
    return cudaSuccess;
}

#endif

}  // namespace fp4::nh
