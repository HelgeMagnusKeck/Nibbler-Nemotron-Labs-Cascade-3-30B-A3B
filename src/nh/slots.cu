// slots.cu - the kernels of slots.h. Mamba and attention are verify.cu's and kernels.cu's arithmetic, operation for
// operation: what differs is where a row finds its states, its cache and its position.
#include "src/nh/slots.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>

#include "src/nh/dflash/dflash_k.h"
#include "src/nh/kv8.cuh"
#include "src/nh/pdl.cuh"

namespace fp4::nh {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// The warp sums of 8 values, v[i] returned on the lanes with lane >> 2 == i. The same pairs are added as in warp_sum, so
// the same bits, with 9 shuffles instead of 40: a lane passes on the half its partner keeps.
__device__ __forceinline__ float warp_sum8(const float (&v)[8], int lane) {
    float a[4], b[2];
    const bool h2 = lane & 16, h1 = lane & 8, h0 = lane & 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) a[j] = (h2 ? v[j + 4] : v[j]) + __shfl_xor_sync(0xffffffffu, h2 ? v[j] : v[j + 4], 16);
#pragma unroll
    for (int j = 0; j < 2; ++j) b[j] = (h1 ? a[j + 2] : a[j]) + __shfl_xor_sync(0xffffffffu, h1 ? a[j] : a[j + 2], 8);
    float c = (h0 ? b[1] : b[0]) + __shfl_xor_sync(0xffffffffu, h0 ? b[0] : b[1], 4);
    c += __shfl_xor_sync(0xffffffffu, c, 2);
    c += __shfl_xor_sync(0xffffffffu, c, 1);
    return c;
}
__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float softplus(float v) { return v > 20.0f ? v : log1pf(expf(v)); }

__device__ __forceinline__ void mma4(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t half2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint32_t word_of(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// ------------------------------------------------------------------------------------------------ begin, embedding
static_assert(sizeof(BatchTab) % 4 == 0);
constexpr int kTabWords = sizeof(BatchTab) / 4;
__global__ void __launch_bounds__(1024) batch_begin_kernel(const BatchTab* __restrict__ in, BatchTab* __restrict__ tab,
                                                           int* __restrict__ ids, uint32_t* tick) {
    if (tick && threadIdx.x == 0) ++*tick;
    for (int i = threadIdx.x; i < kTabWords; i += 1024)
        reinterpret_cast<uint32_t*>(tab)[i] = reinterpret_cast<const uint32_t*>(in)[i];
    if (threadIdx.x < in->rows) {
        const BatchRow r = in->row[threadIdx.x];
        ids[static_cast<size_t>(r.slot) * in->id_stride + r.pos] = r.token;
    }
}

__global__ void batch_embed_kernel(const uint16_t* __restrict__ table, const BatchTab* __restrict__ tab, float* __restrict__ x) {
    const uint16_t* row = table + static_cast<size_t>(tab->row[blockIdx.x].token) * kHidden;
    float* xr = x + static_cast<size_t>(blockIdx.x) * kHidden;
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) xr[i] = __uint_as_float(static_cast<uint32_t>(row[i]) << 16);
}

// (In a chain the kernel in front may still run: what it writes is read without __restrict__, behind the wait. The table is
// there since before the chain.)
__global__ void batch_tap_kernel(const float* x, const BatchTab* __restrict__ tab, int k, uint16_t* cells) {
    pdl_trigger();
    pdl_wait();
    const BatchRow r = tab->row[blockIdx.x];
    uint16_t* d = cells + r.slot * df::kDTapHalves + (static_cast<size_t>(r.pos & (df::kDTapCells - 1)) * df::kDTaps + k) * kHidden;
    const float* s = x + static_cast<size_t>(blockIdx.x) * kHidden;
    for (int i = 2 * threadIdx.x; i < kHidden; i += 2 * blockDim.x)
        *reinterpret_cast<__half2*>(d + i) = __floats2half2_rn(s[i], s[i + 1]);
}

// ------------------------------------------------------------------------------------------------ Mamba-2
// verify_conv_kernel with a run of rows per slot: a thread per 4 channels goes through all rows of its run.
constexpr int kConvThreads = 128;
__global__ void __launch_bounds__(kConvThreads) batch_conv_kernel(const float* __restrict__ conv_w,
                                                                  const float* __restrict__ conv_b, SlotMamba m,
                                                                  const BatchTab* __restrict__ tab) {
    if (static_cast<int>(blockIdx.y) >= tab->runs) return;
    const SlotRun run = tab->run[blockIdx.y];
    float* const state = m.conv + run.slot * m.conv_stride;
    const int ch = 4 * (blockIdx.x * kConvThreads + threadIdx.x), cur = tab->ctl.cur, pend = run.raw;
    auto in = [&](int half, int t) {
        return *reinterpret_cast<const float4*>(m.zk + (static_cast<size_t>(half) * kVerifyRows + t) * kMInProj + kMInner + ch);
    };
    float win[3][4];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int t = pend - 3 + j;
        float4 v;
        if (t >= 0) {
            v = run.in_log ? *reinterpret_cast<const float4*>(m.raw + (static_cast<size_t>(run.slot) * kMaxRows + t) * kMConv + ch)
                           : in(cur ^ 1, run.pend0 + t);
        } else {
            const float* st = state + static_cast<size_t>(ch) * 3 + (t + 3);
            v = make_float4(st[0], st[3], st[6], st[9]);
        }
        win[j][0] = v.x, win[j][1] = v.y, win[j][2] = v.z, win[j][3] = v.w;
    }
    if (pend > 0) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float* st = state + static_cast<size_t>(ch + c) * 3;
            st[0] = win[0][c], st[1] = win[1][c], st[2] = win[2][c];
        }
    }
    if (run.n == 0) return;
    float w[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 v = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch + c) * 4);
        w[c][0] = v.x, w[c][1] = v.y, w[c][2] = v.z, w[c][3] = v.w;
    }
    const float4 bv = *reinterpret_cast<const float4*>(conv_b + ch);
    const float b[4] = {bv.x, bv.y, bv.z, bv.w};
    for (int t = run.row0; t < run.row0 + run.n; ++t) {
        const float4 v = in(cur, t);
        const float now[4] = {v.x, v.y, v.z, v.w};
        float o[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float s0 = win[0][c], s1 = win[1][c], s2 = win[2][c];
            const float y = b[c] + w[c][0] * s0 + w[c][1] * s1 + w[c][2] * s2 + w[c][3] * now[c];
            o[c] = silu(y);
            win[0][c] = s1, win[1][c] = s2, win[2][c] = now[c];
        }
        *reinterpret_cast<float4*>(m.bk + (static_cast<size_t>(cur) * kVerifyRows + t) * kMConv + ch) =
            make_float4(o[0], o[1], o[2], o[3]);
    }
}

// verify_scan_kernel, a block per Mamba head and slot.
__global__ void __launch_bounds__(256) batch_scan_kernel(const float* __restrict__ a, const float* __restrict__ d,
                                                         const float* __restrict__ dt_bias, SlotMamba m,
                                                         float* __restrict__ y, const BatchTab* __restrict__ tab) {
    if (static_cast<int>(blockIdx.y) >= tab->runs) return;
    const SlotRun run = tab->run[blockIdx.y];
    const int h = blockIdx.x, g = h / (kMHeads / kMGroups), p0 = h * kMHeadDim + (threadIdx.x >> 5) * 8;
    const int lane = threadIdx.x & 31, cur = tab->ctl.cur, pend = run.pend, n = run.n;
    float4* st = reinterpret_cast<float4*>(m.ssm + run.slot * m.ssm_stride + static_cast<size_t>(p0) * kMState);
    float4 s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = st[i * (kMState / 4) + lane];
    const float ah = a[h], db = dt_bias[h];
    struct In {
        float4 b, x0, x1, c;
        float dt;
    };
    auto from = [&](const float* xbc, const float* dt) {
        const float4* xr = reinterpret_cast<const float4*>(xbc);
        In v;
        v.dt = dt[h];
        v.b = xr[(kMInner + g * kMState) / 4 + lane];
        v.c = xr[(kMInner + kMGroups * kMState + g * kMState) / 4 + lane];
        v.x0 = xr[p0 / 4], v.x1 = xr[p0 / 4 + 1];
        return v;
    };
    auto load = [&](int half, int t) {
        const size_t row = static_cast<size_t>(half) * kVerifyRows + t;
        return from(m.bk + row * kMConv, m.zk + row * kMInProj + kMInner + kMConv);
    };
    auto waiting = [&](int t) {
        if (!run.in_log) return load(cur ^ 1, run.pend0 + t);
        const float* row = m.log + (static_cast<size_t>(run.slot) * kStepLog + ((run.pend0 + t) & (kStepLog - 1))) * kStepLogRow;
        return from(row, row + kMConv);
    };
    auto advance = [&](const In& v) {
        const float dt = softplus(v.dt + db), da = expf(dt * ah);
        const float xp[8] = {v.x0.x, v.x0.y, v.x0.z, v.x0.w, v.x1.x, v.x1.y, v.x1.z, v.x1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float dx = dt * xp[i];
            s[i].x = fmaf(s[i].x, da, dx * v.b.x);
            s[i].y = fmaf(s[i].y, da, dx * v.b.y);
            s[i].z = fmaf(s[i].z, da, dx * v.b.z);
            s[i].w = fmaf(s[i].w, da, dx * v.b.w);
        }
    };
    // four rows' inputs at a time: they take longer to arrive than a row's sums
    constexpr int kAhead = 4;
    if (pend > 0) {
        for (int t0 = 0; t0 < pend; t0 += kAhead) {
            In v[kAhead];
#pragma unroll
            for (int j = 0; j < kAhead; ++j) v[j] = waiting(min(t0 + j, pend - 1));
#pragma unroll
            for (int j = 0; j < kAhead; ++j)
                if (t0 + j < pend) advance(v[j]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) st[i * (kMState / 4) + lane] = s[i];
    }
    const float dh = d[h];
    for (int t0 = 0; t0 < n; t0 += kAhead) {
        In v[kAhead];
#pragma unroll
        for (int j = 0; j < kAhead; ++j) v[j] = load(cur, run.row0 + min(t0 + j, n - 1));
#pragma unroll
        for (int j = 0; j < kAhead; ++j) {
            if (t0 + j >= n) break;
            advance(v[j]);
            const float xp[8] = {v[j].x0.x, v[j].x0.y, v[j].x0.z, v[j].x0.w, v[j].x1.x, v[j].x1.y, v[j].x1.z, v[j].x1.w};
            const float4 c4 = v[j].c;
            float yp[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) yp[i] = fmaf(s[i].w, c4.w, fmaf(s[i].z, c4.z, fmaf(s[i].y, c4.y, s[i].x * c4.x)));
            float x = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (lane >> 2 == i) x = xp[i];
            const float sum = warp_sum8(yp, lane);
            if ((lane & 3) == 0) y[static_cast<size_t>(run.row0 + t0 + j) * kMInner + p0 + (lane >> 2)] = sum + dh * x;
        }
    }
}

// ------------------------------------------------------------------------------------------------ K and V
// Where position 0 of a row's slot lies in a layer's cache.
__device__ __forceinline__ size_t kv_base(const BatchTab* tab, int slot) { return static_cast<size_t>(slot) * tab->kv_stride; }

// A block a row (kernels.cu kv_append_kernel, kv8_append_kernel).
__global__ void batch_kv_kernel(const float* qkv, uint16_t* kc, uint16_t* vc, const BatchTab* __restrict__ tab) {
    pdl_trigger();
    pdl_wait();
    const BatchRow r = tab->row[blockIdx.x];
    const int i = threadIdx.x;
    const size_t at = (kv_base(tab, r.slot) + r.pos) * kKVDim + i;
    qkv += static_cast<size_t>(blockIdx.x) * kQKV;
    kc[at] = __half_as_ushort(__float2half_rn(qkv[kQDim + i]));
    vc[at] = __half_as_ushort(__float2half_rn(qkv[kQDim + kKVDim + i]));
}
__global__ void batch_kv8_kernel(const float* qkv, uint8_t* k8, uint8_t* v8, uint16_t* ks, uint16_t* vs,
                                 const BatchTab* __restrict__ tab) {
    pdl_trigger();
    pdl_wait();
    const BatchRow r = tab->row[blockIdx.x];
    const size_t p = kv_base(tab, r.slot) + r.pos;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, isv = w >> 2, g = w & 3;
    const float2 x = *reinterpret_cast<const float2*>(qkv + static_cast<size_t>(blockIdx.x) * kQKV + kQDim + isv * kKVDim +
                                                      g * 64 + 2 * lane);
    uint16_t scale;
    const uint32_t codes = kv8_quant_pair(x.x, x.y, scale);
    *reinterpret_cast<uint16_t*>((isv ? v8 : k8) + p * kKVDim + g * 64 + 2 * lane) = static_cast<uint16_t>(codes);
    if (lane == 0) (isv ? vs : ks)[p * 4 + g] = scale;
}

// ------------------------------------------------------------------------------------------------ attention, up to 8 rows
// kernels.cu attn_mma_kernel's arithmetic, unit by unit, so that a row's numbers are the plain step's.
constexpr int kGqa = kQHeads / kKVHeads, kPart = kHeadDim + 2;
constexpr float kAttnLog2 = 1.4426950408889634f * 0.08838834764831845f;   // log2(e) / sqrt(128)
constexpr int kMmaWarps = 4;
constexpr int kMmaSplit = 256;                         // keys per CTA
constexpr int kMmaWarpKeys = kMmaSplit / kMmaWarps;    // 64 keys per warp

// A fixed number of blocks, as many as run at once, goes through the units (slot, 256 keys, row, KV head) in turn: the
// rows of a slot over the same keys lie side by side, and no launch has to be sized for the longest context.
constexpr int kMmaBlocks = 3 * kSMs;
template <bool kKv8>
__global__ void __launch_bounds__(kMmaWarps * 32, 2)
batch_mma_kernel(const float* qkv, const uint16_t* kc, const uint16_t* vc, const uint8_t* k8, const uint8_t* v8, const uint32_t* ks,
                 const uint32_t* vs, const BatchTab* __restrict__ tab, int max_splits, float* part) {
    pdl_trigger();
    pdl_wait();
    __shared__ float so[kMmaWarps - 1][kGqa][kHeadDim];
    __shared__ float sm[kMmaWarps][kGqa], sl[kMmaWarps][kGqa];
    __shared__ uint4 sqlo[8][32];   // Q - fp16(Q) as A fragments per k-step and lane (the same for the 4 warps)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gr = lane >> 2, c = lane & 3;
    const float neg_inf = __int_as_float(0xff800000);
    int at = 0;   // the run unit u belongs to
    for (int u = blockIdx.x; u < tab->units[tab->runs]; u += gridDim.x) {
        while (u >= tab->units[at + 1]) ++at;
        const int n = tab->run[at].n, v = u - tab->units[at], row = tab->run[at].row0 + v % (2 * n) / 2;
        const int kvh = v % 2, split = v / (2 * n);
        const int len = tab->row[row].pos + 1, p0 = split * kMmaSplit;
        if (p0 >= len) continue;
        const size_t base = kv_base(tab, tab->run[at].slot);
        const int w0 = p0 + warp * kMmaWarpKeys, w1 = min(w0 + kMmaWarpKeys, len);

        // Q as A fragments. k-step 2j + s: logical k 2c, 2c+1 = dims 32j + 8c + 4s + {0, 1}; k 2c+8, 2c+9 = + {2, 3}.
        uint32_t qa[8][4];
        {
            const float* q = qkv + static_cast<size_t>(row) * kQKV + static_cast<size_t>(kvh) * kGqa * kHeadDim;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int d = 32 * (kk >> 1) + 8 * c + 4 * (kk & 1);
                const float4 x0 = *reinterpret_cast<const float4*>(q + gr * kHeadDim + d);
                const float4 x1 = *reinterpret_cast<const float4*>(q + (gr + 8) * kHeadDim + d);
                qa[kk][0] = half2(x0.x, x0.y);
                qa[kk][1] = half2(x1.x, x1.y);
                qa[kk][2] = half2(x0.z, x0.w);
                qa[kk][3] = half2(x1.z, x1.w);
                if (warp == 0) {   // the rest of Q in a second fp16 product: Q to ~22 bits, as the FP32 Q of before
                    auto lo = [](float x) { return x - __half2float(__float2half_rn(x)); };
                    sqlo[kk][lane] = make_uint4(half2(lo(x0.x), lo(x0.y)), half2(lo(x1.x), lo(x1.y)),
                                                half2(lo(x0.z), lo(x0.w)), half2(lo(x1.z), lo(x1.w)));
                }
            }
        }
        __syncthreads();

        float o[16][4];
#pragma unroll
        for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
        float m0 = neg_inf, m1 = neg_inf, l0 = 0.0f, l1 = 0.0f;   // heads gr and gr + 8
        const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
        const uint2 zero8 = make_uint2(0x80808080u, 0x80808080u);   // kv8 codes of 0
        // kv8: a step's codes and scales are loaded one step ahead (half the bytes of FP16 per thread left the loads
        // short of the bandwidth: 181 against 209 GB/s in-graph at 43.5K)
        struct Raw8 {
            uint2 k[2][4], v[4][2];
            uint32_t ks[2], vs[4];
        };
        auto load8 = [&](int kb) {
            Raw8 r;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int key = kb + 8 * t + gr;
                const size_t kh = (base + key) * kKVHeads + kvh;
                const bool ok = key < len;
                const uint2* src = reinterpret_cast<const uint2*>(k8 + kh * kHeadDim + 8 * c);
                r.ks[t] = ok ? ks[kh] : 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) r.k[t][j] = ok ? src[4 * j] : zero8;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int key = kb + 8 * (i >> 1) + 2 * c + (i & 1);
                const size_t kh = (base + key) * kKVHeads + kvh;
                const bool ok = key < len;
                const uint2* src = reinterpret_cast<const uint2*>(v8 + kh * kHeadDim + 8 * gr);
                r.vs[i] = ok ? vs[kh] : 0u;
                r.v[i][0] = ok ? src[0] : zero8;
                r.v[i][1] = ok ? src[8] : zero8;
            }
            return r;
        };
        Raw8 nx{};
        if constexpr (kKv8)
            if (w0 < w1) nx = load8(w0);

        for (int kb = w0; kb < w1; kb += 16) {
            Raw8 cu{};
            if constexpr (kKv8) {
                cu = nx;
                if (kb + 16 < w1) nx = load8(kb + 16);
            }
            // K of keys kb + 8t + gr (n-tile t), the 16 bytes at dims 32j + 8c: B of k-steps 2j, 2j + 1
            uint4 kr[2][4];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int key = kb + 8 * t + gr;
                const size_t kh = (base + key) * kKVHeads + kvh;
                if constexpr (kKv8) {   // 8 codes per 16 bytes of FP16; dims 0..63 and 64..127 have a scale each
#pragma unroll
                    for (int j = 0; j < 4; ++j) kr[t][j] = kv8_decode8(cu.k[t][j], kv8_dup(cu.ks[t], j >> 1));
                } else {
                    const uint4* src = reinterpret_cast<const uint4*>(kc + kh * kHeadDim + 8 * c);
#pragma unroll
                    for (int j = 0; j < 4; ++j) kr[t][j] = key < len ? src[4 * j] : zero;
                }
            }
            // V of keys kb + 2c, + 1, kb + 8 + 2c, + 1 at dims 8gr .. 8gr + 7 and 64 + 8gr .. (unwritten rows read as 0:
            // a NaN there would survive p = 0; kv8's zero codes with a zero scale decode to 0)
            uint4 vr[4][2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int key = kb + 8 * (i >> 1) + 2 * c + (i & 1);
                const size_t kh = (base + key) * kKVHeads + kvh;
                if constexpr (kKv8) {
                    vr[i][0] = kv8_decode8(cu.v[i][0], kv8_dup(cu.vs[i], 0));
                    vr[i][1] = kv8_decode8(cu.v[i][1], kv8_dup(cu.vs[i], 1));
                } else {
                    const uint4* src = reinterpret_cast<const uint4*>(vc + kh * kHeadDim + 8 * gr);
                    vr[i][0] = key < len ? src[0] : zero;
                    vr[i][1] = key < len ? src[8] : zero;
                }
            }

            float s[2][4];
#pragma unroll
            for (int t = 0; t < 2; ++t) s[t][0] = s[t][1] = s[t][2] = s[t][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const uint4 ql = sqlo[kk][lane];
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const uint32_t bk0 = (kk & 1) ? kr[t][kk >> 1].z : kr[t][kk >> 1].x;
                    const uint32_t bk1 = (kk & 1) ? kr[t][kk >> 1].w : kr[t][kk >> 1].y;
                    mma4(s[t], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], bk0, bk1);
                    mma4(s[t], ql.x, ql.y, ql.z, ql.w, bk0, bk1);
                }
            }
            if (kb + 16 > len) {
#pragma unroll
                for (int t = 0; t < 2; ++t)
#pragma unroll
                    for (int e = 0; e < 2; ++e)
                        if (kb + 8 * t + 2 * c + e >= len) s[t][e] = s[t][2 + e] = neg_inf;
            }

            // online softmax in exp2 units (fattn's form); a head with no key yet exponentiates against 0
            float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
            float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
            const float mn0 = fmaxf(m0, mx0 * kAttnLog2), mn1 = fmaxf(m1, mx1 * kAttnLog2);
            const float b0 = mn0 == neg_inf ? 0.0f : mn0, b1 = mn1 == neg_inf ? 0.0f : mn1;
            const float al0 = ex2(m0 - b0), al1 = ex2(m1 - b1);
            m0 = mn0;
            m1 = mn1;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                s[t][0] = ex2(__fmaf_rn(s[t][0], kAttnLog2, -b0));
                s[t][1] = ex2(__fmaf_rn(s[t][1], kAttnLog2, -b0));
                s[t][2] = ex2(__fmaf_rn(s[t][2], kAttnLog2, -b1));
                s[t][3] = ex2(__fmaf_rn(s[t][3], kAttnLog2, -b1));
            }
            l0 = __fmaf_rn(l0, al0, (s[0][0] + s[0][1]) + (s[1][0] + s[1][1]));
            l1 = __fmaf_rn(l1, al1, (s[0][2] + s[0][3]) + (s[1][2] + s[1][3]));
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                o[j][0] *= al0;
                o[j][1] *= al0;
                o[j][2] *= al1;
                o[j][3] *= al1;
            }
            const uint32_t a0 = half2(s[0][0], s[0][1]), a1 = half2(s[0][2], s[0][3]);
            const uint32_t a2 = half2(s[1][0], s[1][1]), a3 = half2(s[1][2], s[1][3]);
            // O n-tile 8h + e: B column gr = dim 64h + 8gr + e, so this thread's O holds dims 64h + 16c + e, + 8
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const uint32_t sel = (e & 1) ? 0x7632u : 0x5410u;
                    const uint32_t bb0 = __byte_perm(word_of(vr[0][h], e >> 1), word_of(vr[1][h], e >> 1), sel);
                    const uint32_t bb1 = __byte_perm(word_of(vr[2][h], e >> 1), word_of(vr[3][h], e >> 1), sel);
                    mma4(o[8 * h + e], a0, a1, a2, a3, bb0, bb1);
                }
        }

        l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
        l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
        // warps 1..3 park their sums; warp 0 merges them into its own in its fragment layout (24 KB of shared memory
        // instead of 32: three CTAs fit an SM)
        if (warp > 0) {
            if (c == 0) {
                sm[warp][gr] = m0;
                sm[warp][gr + 8] = m1;
                sl[warp][gr] = l0;
                sl[warp][gr + 8] = l1;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int d = 64 * h + 16 * c + e;
                    so[warp - 1][gr][d] = o[8 * h + e][0];
                    so[warp - 1][gr][d + 8] = o[8 * h + e][1];
                    so[warp - 1][gr + 8][d] = o[8 * h + e][2];
                    so[warp - 1][gr + 8][d + 8] = o[8 * h + e][3];
                }
        }
        __syncthreads();
        if (warp == 0) {
            float mm0 = m0, mm1 = m1;   // warp 0 always has a key: finite
#pragma unroll
            for (int w = 1; w < kMmaWarps; ++w) {
                mm0 = fmaxf(mm0, sm[w][gr]);
                mm1 = fmaxf(mm1, sm[w][gr + 8]);
            }
            float f0[kMmaWarps], f1[kMmaWarps];
            f0[0] = ex2(m0 - mm0);
            f1[0] = ex2(m1 - mm1);
            float ll0 = l0 * f0[0], ll1 = l1 * f1[0];
#pragma unroll
            for (int w = 1; w < kMmaWarps; ++w) {
                f0[w] = ex2(sm[w][gr] - mm0);
                f1[w] = ex2(sm[w][gr + 8] - mm1);
                ll0 = __fmaf_rn(sl[w][gr], f0[w], ll0);
                ll1 = __fmaf_rn(sl[w][gr + 8], f1[w], ll1);
            }
            float* pb = part + ((static_cast<size_t>(row) * kKVHeads + kvh) * max_splits + split) * kGqa * kPart;
            float* p0r = pb + gr * kPart;
            float* p1r = pb + (gr + 8) * kPart;
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int d = 64 * h + 16 * c + e;
                    float v[4] = {o[8 * h + e][0] * f0[0], o[8 * h + e][1] * f0[0], o[8 * h + e][2] * f1[0],
                                  o[8 * h + e][3] * f1[0]};
#pragma unroll
                    for (int w = 1; w < kMmaWarps; ++w) {
                        v[0] = __fmaf_rn(so[w - 1][gr][d], f0[w], v[0]);
                        v[1] = __fmaf_rn(so[w - 1][gr][d + 8], f0[w], v[1]);
                        v[2] = __fmaf_rn(so[w - 1][gr + 8][d], f1[w], v[2]);
                        v[3] = __fmaf_rn(so[w - 1][gr + 8][d + 8], f1[w], v[3]);
                    }
                    p0r[d] = v[0];
                    p0r[d + 8] = v[1];
                    p1r[d] = v[2];
                    p1r[d + 8] = v[3];
                }
            if (c == 0) {
                p0r[kHeadDim] = mm0;
                p0r[kHeadDim + 1] = ll0;
                p1r[kHeadDim] = mm1;
                p1r[kHeadDim + 1] = ll1;
            }
        }
        __syncthreads();   // the shared sums are free for the next unit
    }
}

// kernels.cu attn_mma_combine_kernel: block (head, row), thread = dim.
__global__ void __launch_bounds__(kHeadDim) batch_mma_combine_kernel(const float* part, const BatchTab* __restrict__ tab,
                                                                    int max_splits, float* out) {
    pdl_trigger();
    pdl_wait();
    extern __shared__ float sf[];   // [ns] the ranges' weights
    __shared__ float red[2][kHeadDim / 32];
    const int h = blockIdx.x, row = blockIdx.y, kvh = h / kGqa, hl = h % kGqa, dd = threadIdx.x;
    const int lane = dd & 31, wid = dd >> 5;
    const int ns = (tab->row[row].pos + 1 + kMmaSplit - 1) / kMmaSplit;
    constexpr size_t kStride = static_cast<size_t>(kGqa) * kPart;
    const float* p = part + (static_cast<size_t>(row) * kKVHeads + kvh) * max_splits * kStride + hl * kPart;
    float mx = __int_as_float(0xff800000);
    for (int s = dd; s < ns; s += kHeadDim) mx = fmaxf(mx, p[s * kStride + kHeadDim]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[0][wid] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(red[0][0], red[0][1]), fmaxf(red[0][2], red[0][3]));
    float l = 0.0f;
    for (int s = dd; s < ns; s += kHeadDim) {
        const float f = ex2(p[s * kStride + kHeadDim] - mx);
        sf[s] = f;
        l = __fmaf_rn(p[s * kStride + kHeadDim + 1], f, l);
    }
    l = warp_sum(l);
    if (lane == 0) red[1][wid] = l;
    __syncthreads();
    l = (red[1][0] + red[1][1]) + (red[1][2] + red[1][3]);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int s = 0;
    for (; s + 4 <= ns; s += 4) {
        a0 = __fmaf_rn(p[s * kStride + dd], sf[s], a0);
        a1 = __fmaf_rn(p[(s + 1) * kStride + dd], sf[s + 1], a1);
        a2 = __fmaf_rn(p[(s + 2) * kStride + dd], sf[s + 2], a2);
        a3 = __fmaf_rn(p[(s + 3) * kStride + dd], sf[s + 3], a3);
    }
    for (; s < ns; ++s) a0 = __fmaf_rn(p[s * kStride + dd], sf[s], a0);
    out[static_cast<size_t>(row) * kQDim + h * kHeadDim + dd] = ((a0 + a1) + (a2 + a3)) / l;
}

// ------------------------------------------------------------------------------------------------ attention, more rows
// verify.cu attn_rows_kernel with blocks of rows by slot: the 96 ranges of keys are shared out by how much each block of
// rows has to read (batch.cpp), so neither the launch nor the scratch grows with the context.
constexpr int kAttnRows = 8, kAttnThreads = kAttnRows * 32, kTile = 64;
constexpr int kTileBytes = kTile * kHeadDim * 2;
constexpr int kAttnSmem = 2 * kTileBytes + kAttnRows * 8 * 32 * 16;   // K, V and the queries' second halves

template <bool kKv8>
__global__ void __launch_bounds__(kAttnThreads, 1)
batch_rows_kernel(const float* __restrict__ qkv, const void* __restrict__ kc, const void* __restrict__ vc,
                  const uint32_t* __restrict__ ks, const uint32_t* __restrict__ vs, const BatchTab* __restrict__ tab,
                  float* __restrict__ part) {
    extern __shared__ __align__(128) uint8_t smem[];
    uint4* const kt = reinterpret_cast<uint4*>(smem);                       // [64 keys][16 pieces of 8 dims]
    uint4* const vt = reinterpret_cast<uint4*>(smem + kTileBytes);
    uint4* const qlo = reinterpret_cast<uint4*>(smem + 2 * kTileBytes);     // [row][k step][lane]
    const int kvh = blockIdx.x, unit = blockIdx.y;
    if (tab->unit_block[unit] < 0) return;
    const RowBlock rb = tab->block[tab->unit_block[unit]];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, c = lane & 3;
    const int row = rb.row0 + min(warp, rb.n - 1);
    const int per = tab->range_tiles * kTile, k0 = (unit - rb.unit0) * per, k1 = min(k0 + per, rb.keys);
    const int len = warp < rb.n ? tab->row[row].pos + 1 : 0;                // keys this row sees
    const size_t base = kv_base(tab, rb.slot);
    const float neg_inf = __int_as_float(0xff800000);

    // Q as A fragments (kernels.cu attn_mma_kernel): k step 2 j + s, this lane's dims 32 j + 8 c + 4 s + 0 .. 3
    uint32_t qa[8][4];
    {
        const float* q = qkv + static_cast<size_t>(row) * kQKV + static_cast<size_t>(kvh) * kGqa * kHeadDim;
        auto lo = [](float x) { return x - __half2float(__float2half_rn(x)); };
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int d = 32 * (kk >> 1) + 8 * c + 4 * (kk & 1);
            const float4 x0 = *reinterpret_cast<const float4*>(q + gr * kHeadDim + d);
            const float4 x1 = *reinterpret_cast<const float4*>(q + (gr + 8) * kHeadDim + d);
            qa[kk][0] = half2(x0.x, x0.y), qa[kk][1] = half2(x1.x, x1.y);
            qa[kk][2] = half2(x0.z, x0.w), qa[kk][3] = half2(x1.z, x1.w);
            qlo[(warp * 8 + kk) * 32 + lane] = make_uint4(half2(lo(x0.x), lo(x0.y)), half2(lo(x1.x), lo(x1.y)),
                                                          half2(lo(x0.z), lo(x0.w)), half2(lo(x1.z), lo(x1.w)));
        }
    }
    // A thread's 4 pieces of 8 dims of K and of V in a tile. In shared memory a key's pieces are swapped by halves on odd
    // keys: K is read as 64 bytes each of 8 keys at a time.
    struct Tile { uint4 k[4], v[4]; };
    auto fetch = [&](int kb) {
        Tile t;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int at = tid + i * kAttnThreads, key = kb + (at >> 4), piece = at & 15;
            const bool ok = key < k1;
            const size_t kh = (base + (ok ? key : 0)) * kKVHeads + kvh;
            if constexpr (kKv8) {
                const uint2 a = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(kc) + kh * kHeadDim)[piece];
                const uint2 b = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(vc) + kh * kHeadDim)[piece];
                t.k[i] = make_uint4(a.x, a.y, ok ? ks[kh] : 0u, 0u);
                t.v[i] = make_uint4(b.x, b.y, ok ? vs[kh] : 0u, 0u);
            } else {
                const uint4 a = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(kc) + kh * kHeadDim)[piece];
                const uint4 b = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(vc) + kh * kHeadDim)[piece];
                const uint4 zero = make_uint4(0u, 0u, 0u, 0u);   // keys past the end: a NaN there would survive p = 0
                t.k[i] = ok ? a : zero, t.v[i] = ok ? b : zero;
            }
        }
        return t;
    };
    auto place = [](int key, int piece) { return key * 16 + (piece ^ ((key & 1) << 2)); };
    auto stage = [&](const Tile& t) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int at = tid + i * kAttnThreads, key = at >> 4, piece = at & 15;
            if constexpr (kKv8) {
                kt[place(key, piece)] = kv8_decode8(make_uint2(t.k[i].x, t.k[i].y), kv8_dup(t.k[i].z, piece >> 3));
                vt[place(key, piece)] = kv8_decode8(make_uint2(t.v[i].x, t.v[i].y), kv8_dup(t.v[i].z, piece >> 3));
            } else {
                kt[place(key, piece)] = t.k[i], vt[place(key, piece)] = t.v[i];
            }
        }
    };

    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float m0 = neg_inf, m1 = neg_inf, l0 = 0.0f, l1 = 0.0f;   // heads gr and gr + 8
    Tile next = fetch(k0);
    for (int kb = k0; kb < k1; kb += kTile) {
        __syncthreads();   // every warp is done with the tile before
        stage(next);
        __syncthreads();
        if (kb + kTile < k1) next = fetch(kb + kTile);
        for (int u = 0; u < kTile && kb + u < len; u += 16) {
            uint4 kr[2][4], vr[4][2];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) kr[t][j] = kt[place(u + 8 * t + gr, 4 * j + c)];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int key = u + 8 * (i >> 1) + 2 * c + (i & 1);
                vr[i][0] = vt[place(key, gr)], vr[i][1] = vt[place(key, 8 + gr)];
            }
            float s[2][4] = {};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const uint4 ql = qlo[(warp * 8 + kk) * 32 + lane];
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const uint4 kv = kr[t][kk >> 1];
                    const uint32_t b0 = (kk & 1) ? kv.z : kv.x, b1 = (kk & 1) ? kv.w : kv.y;
                    mma4(s[t], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
                    mma4(s[t], ql.x, ql.y, ql.z, ql.w, b0, b1);
                }
            }
            if (kb + u + 16 > len) {
#pragma unroll
                for (int t = 0; t < 2; ++t)
#pragma unroll
                    for (int e = 0; e < 2; ++e)
                        if (kb + u + 8 * t + 2 * c + e >= len) s[t][e] = s[t][2 + e] = neg_inf;
            }
            // online softmax in exp2 units; a head with no key yet exponentiates against 0
            float x0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
            float x1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1)), x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2)), x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
            const float n0 = fmaxf(m0, x0 * kAttnLog2), n1 = fmaxf(m1, x1 * kAttnLog2);
            const float b0 = n0 == neg_inf ? 0.0f : n0, b1 = n1 == neg_inf ? 0.0f : n1;
            const float a0 = ex2(m0 - b0), a1 = ex2(m1 - b1);
            m0 = n0, m1 = n1;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                s[t][0] = ex2(__fmaf_rn(s[t][0], kAttnLog2, -b0)), s[t][1] = ex2(__fmaf_rn(s[t][1], kAttnLog2, -b0));
                s[t][2] = ex2(__fmaf_rn(s[t][2], kAttnLog2, -b1)), s[t][3] = ex2(__fmaf_rn(s[t][3], kAttnLog2, -b1));
            }
            l0 = __fmaf_rn(l0, a0, (s[0][0] + s[0][1]) + (s[1][0] + s[1][1]));
            l1 = __fmaf_rn(l1, a1, (s[0][2] + s[0][3]) + (s[1][2] + s[1][3]));
#pragma unroll
            for (int j = 0; j < 16; ++j) o[j][0] *= a0, o[j][1] *= a0, o[j][2] *= a1, o[j][3] *= a1;
            const uint32_t p0 = half2(s[0][0], s[0][1]), p1 = half2(s[0][2], s[0][3]);
            const uint32_t p2 = half2(s[1][0], s[1][1]), p3 = half2(s[1][2], s[1][3]);
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    auto word = [&](const uint4& v) { return e < 2 ? v.x : e < 4 ? v.y : e < 6 ? v.z : v.w; };
                    const uint32_t sel = (e & 1) ? 0x7632u : 0x5410u;
                    mma4(o[8 * h + e], p0, p1, p2, p3, __byte_perm(word(vr[0][h]), word(vr[1][h]), sel),
                         __byte_perm(word(vr[2][h]), word(vr[3][h]), sel));
                }
        }
    }
    if (warp >= rb.n) return;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1), l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2), l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    float* const out = part + ((static_cast<size_t>(warp) * kKVHeads + kvh) * kRangeUnits + unit) * kGqa * kPart;
    float *r0 = out + gr * kPart, *r1 = out + (gr + 8) * kPart;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = 64 * h + 16 * c + e;
            r0[d] = o[8 * h + e][0], r0[d + 8] = o[8 * h + e][1];
            r1[d] = o[8 * h + e][2], r1[d + 8] = o[8 * h + e][3];
        }
    if (c == 0) r0[kHeadDim] = m0, r0[kHeadDim + 1] = l0, r1[kHeadDim] = m1, r1[kHeadDim + 1] = l1;
}

// The ranges of a query vector together: block (head, row), thread = dim.
__global__ void __launch_bounds__(kHeadDim) batch_rows_combine_kernel(const float* __restrict__ part,
                                                                      const BatchTab* __restrict__ tab,
                                                                      float* __restrict__ out) {
    const int h = blockIdx.x, row = blockIdx.y, d = threadIdx.x;
    const RowBlock rb = tab->block[tab->row[row].block];
    const int keys = tab->range_tiles * kTile, used = min(rb.units, (tab->row[row].pos + keys) / keys);
    constexpr size_t kStride = static_cast<size_t>(kGqa) * kPart;
    const float* p = part + ((static_cast<size_t>(row - rb.row0) * kKVHeads + h / kGqa) * kRangeUnits + rb.unit0) * kStride + h % kGqa * kPart;
    float m = __int_as_float(0xff800000), l = 0.0f, a = 0.0f;
    for (int i = 0; i < used; ++i) m = fmaxf(m, p[i * kStride + kHeadDim]);
    for (int i = 0; i < used; ++i) {
        const float f = ex2(p[i * kStride + kHeadDim] - m);
        l = __fmaf_rn(p[i * kStride + kHeadDim + 1], f, l);
        a = __fmaf_rn(p[i * kStride + d], f, a);
    }
    out[static_cast<size_t>(row) * kQDim + h * kHeadDim + d] = a / l;
}

}  // namespace

void batch_begin(const BatchTab* in, BatchTab* tab, int* ids, uint32_t* tick, cudaStream_t s) {
    batch_begin_kernel<<<1, 1024, 0, s>>>(in, tab, ids, tick);
}
void batch_embed(const uint16_t* table, const BatchTab* tab, float* x, int rows, cudaStream_t s) {
    batch_embed_kernel<<<rows, 256, 0, s>>>(table, tab, x);
}
void batch_tap(const float* x, const BatchTab* tab, int rows, int k, uint16_t* cells, cudaStream_t s) {
    launch_pdl(batch_tap_kernel, dim3(rows), 448, 0, s, x, tab, k, cells);
}
void batch_conv(const MambaW& w, const SlotMamba& m, const BatchTab* tab, cudaStream_t s) {
    batch_conv_kernel<<<dim3(kMConv / 4 / kConvThreads, kMaxSlots), kConvThreads, 0, s>>>(w.conv_w, w.conv_b, m, tab);
}
void batch_scan(const MambaW& w, const SlotMamba& m, float* y, const BatchTab* tab, cudaStream_t s) {
    batch_scan_kernel<<<dim3(kMHeads, kMaxSlots), 256, 0, s>>>(w.a, w.d, w.dt_bias, m, y, tab);
}
void batch_attn(const float* qkv, const KvLayer& kv, const BatchTab* tab, int rows, int max_ctx, float* part,
                float* v_part, float* out, cudaStream_t s) {
    static const bool once = [] {
        cudaFuncSetAttribute(batch_rows_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSmem);
        cudaFuncSetAttribute(batch_rows_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSmem);
        return true;
    }();
    (void)once;
    const auto* ks = reinterpret_cast<const uint32_t*>(kv.ks);
    const auto* vs = reinterpret_cast<const uint32_t*>(kv.vs);
    if (kv.k8) launch_pdl(batch_kv8_kernel, dim3(rows), 256, 0, s, qkv, kv.k8, kv.v8, kv.ks, kv.vs, tab);
    else launch_pdl(batch_kv_kernel, dim3(rows), kKVDim, 0, s, qkv, kv.k, kv.v, tab);
    if (rows <= kMaxRows) {
        const int ms = attn_max_splits(max_ctx);
        launch_pdl(kv.k8 ? batch_mma_kernel<true> : batch_mma_kernel<false>, dim3(kMmaBlocks), kMmaWarps * 32, 0, s, qkv, kv.k, kv.v,
                   kv.k8, kv.v8, ks, vs, tab, ms, part);
        launch_pdl(batch_mma_combine_kernel, dim3(kQHeads, rows), kHeadDim, ms * sizeof(float), s, part, tab, ms, out);
        return;
    }
    const dim3 grid(kKVHeads, kRangeUnits);
    if (kv.k8) batch_rows_kernel<true><<<grid, kAttnThreads, kAttnSmem, s>>>(qkv, kv.k8, kv.v8, ks, vs, tab, v_part);
    else batch_rows_kernel<false><<<grid, kAttnThreads, kAttnSmem, s>>>(qkv, kv.k, kv.v, nullptr, nullptr, tab, v_part);
    batch_rows_combine_kernel<<<dim3(kQHeads, rows), kHeadDim, 0, s>>>(v_part, tab, out);
}

}  // namespace fp4::nh
