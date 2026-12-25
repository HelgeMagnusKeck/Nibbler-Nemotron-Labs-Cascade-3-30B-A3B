// fattn.cu - the prompt path's causal attention (fattn.h) on the RTX 4070 Laptop GPU (sm_89): flash attention with
// FP16 mma.sync m16n8k16, FP32 sums and an online softmax in FP32. A CTA takes 8 prompt rows of one KV head and a
// warp one row with its 16 query heads (the mma's 16 rows): every K/V tile in shared memory serves 128 query vectors,
// and a warp's causal edge is a single key column. A short chunk over a long context splits its keys and combines.
// It runs at the tensor pipe's FP32-sum rate (fattn_bench prints both); attn_prefill_pv16 sums P V in FP16 instead.
// attn_prefill_k8 reads K as kv8 codes and sums Q K in int32 (s8 mma m16n8k32, Q split into two int8 parts).
#include "src/nh/fattn/fattn.h"

#include <algorithm>
#include <cstdint>

#include "src/nh/kv8.cuh"
#include "src/nh/machine.h"
#include "src/nh/nh.h"

namespace fp4::nh {

namespace {

constexpr int kGqa = kQHeads / kKVHeads;          // 16 query heads per KV head: one mma tile of rows
constexpr int kWarps = 8;                         // prompt rows per CTA, one per warp
constexpr int kThreads = kWarps * 32;
constexpr int kBc = 64;                           // keys per tile
constexpr int kRowBytes = kHeadDim * 2;           // 256: one key's K (or V) of one head
constexpr int kTileBytes = kBc * kRowBytes;       // 16 KB
constexpr int kStages = 2;
constexpr int kSmem = kStages * 2 * kTileBytes;   // 64 KB: K and V tiles, double buffered
// Key split: a chunk that makes fewer than kSplitBelow CTAs (4 per SM) cuts each row block's keys into ranges so
// that about kSplitTarget CTAs run, none shorter than kMinSplitTiles tiles.
constexpr int kSplitBelow = 4 * kSMs;
constexpr int kSplitTarget = 8 * kSMs;
constexpr int kMinSplitTiles = 8;
constexpr int kSlotFloats = kWarps * kGqa * kHeadDim;   // a split CTA's unnormalised O
constexpr int kSlotMl = kWarps * kGqa;                  // and its (max, sum) per query vector
// log2(e) / sqrt(128): scores go straight into exp2
constexpr float kScaleLog2 = static_cast<float>(1.4426950408889634 * 0.08838834764831845);

struct Plan {
    int nrb = 0;          // row blocks (CTAs per KV head and key range)
    int splits = 1;       // key ranges per row block
    int split_tiles = 0;  // tiles per key range
};

int split_count(int nrb, int tiles) {
    const int items = kKVHeads * nrb;
    if (items >= kSplitBelow) return 1;
    const int want = (kSplitTarget + items - 1) / items;
    return std::max(1, std::min(want, tiles / kMinSplitTiles));
}

Plan make_plan(int n, int p0) {
    Plan p;
    p.nrb = (n + kWarps - 1) / kWarps;
    const int tiles = (p0 + n - 1) / kBc + 1;   // of the row block that sees the most keys
    const int s = split_count(p.nrb, tiles);
    p.split_tiles = (tiles + s - 1) / s;
    p.splits = (tiles + p.split_tiles - 1) / p.split_tiles;
    return p;
}

struct Args {
    const __half* qkv;
    const __half* kc;
    const uint8_t* k8;    // kK8: K as kv8 codes [position][256] and their scales [position][4]
    const uint16_t* ks;
    const __half* vc;
    __half* out;
    float* part;    // [slot][8 warps][16 heads][128]
    float2* ml;     // [slot][8 warps][16 heads]: (max in exp2 units, sum)
    int ldq, ldo, p0, n;
    int nrb, splits, split_tiles;
};

__device__ __forceinline__ float neg_inf() { return __int_as_float(0xff800000); }

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
// 16 bytes global -> shared, zero-filled when !valid (keys past the range: never NaN from an unwritten cache row)
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(valid ? 4 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void mma16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16h(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8i(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_s8(int a, int b, int c, int d) {
    return (static_cast<uint32_t>(a) & 0xffu) | (static_cast<uint32_t>(b) & 0xffu) << 8 |
           (static_cast<uint32_t>(c) & 0xffu) << 16 | static_cast<uint32_t>(d) << 24;
}
__device__ __forceinline__ float2 h2_float2(uint32_t u) {
    return __half22float2(*reinterpret_cast<const __half2*>(&u));
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__global__ void kv_append_kernel(const __half* __restrict__ qkv, int ldq, int n, int p0, __half* __restrict__ kc,
                                 __half* __restrict__ vc) {
    // one thread per 16 bytes: per row 32 of k, then 32 of v
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * 64) return;
    const int t = i >> 6, c = i & 31;
    const bool isv = (i & 32) != 0;
    const uint4 x = *reinterpret_cast<const uint4*>(qkv + static_cast<size_t>(t) * ldq + kQDim + (isv ? kKVDim : 0) + c * 8);
    *reinterpret_cast<uint4*>((isv ? vc : kc) + static_cast<size_t>(p0 + t) * kKVDim + c * 8) = x;
}

// kv8: a block per row, a warp per group of 64 values (warps 0..3: K of head 0 dims 0..63, 64..127, head 1 ...; 4..7
// V); the codes and scales to the cache, the decoded pair to tk, tv.
__global__ void kv8_append_kernel(const __half* __restrict__ qkv, int ldq, int p0, uint8_t* __restrict__ k8,
                                  uint8_t* __restrict__ v8, uint16_t* __restrict__ ks, uint16_t* __restrict__ vs,
                                  __half* __restrict__ tk, __half* __restrict__ tv) {
    const int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31, isv = w >> 2, g = w & 3;
    const float2 x = __half22float2(*reinterpret_cast<const __half2*>(qkv + static_cast<size_t>(t) * ldq + kQDim +
                                                                      isv * kKVDim + g * 64 + 2 * lane));
    uint16_t scale;
    const uint32_t codes = kv8_quant_pair(x.x, x.y, scale);
    const size_t at = static_cast<size_t>(p0 + t) * kKVDim + g * 64 + 2 * lane;
    *reinterpret_cast<uint16_t*>((isv ? v8 : k8) + at) = static_cast<uint16_t>(codes);
    if (isv || tk)
        *reinterpret_cast<uint32_t*>((isv ? tv : tk) + at) = kv8_h2(codes, 0x4140u, scale | static_cast<uint32_t>(scale) << 16);
    if (lane == 0) (isv ? vs : ks)[static_cast<size_t>(p0 + t) * 4 + g] = scale;
}
__global__ void kv8_decode_kernel(const uint8_t* __restrict__ k8, const uint8_t* __restrict__ v8,
                                  const uint16_t* __restrict__ ks, const uint16_t* __restrict__ vs, int p0,
                                  __half* __restrict__ tk, __half* __restrict__ tv) {
    const int p = p0 + blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31, isv = w >> 2, g = w & 3;
    if (!isv && !tk) return;
    const size_t at = static_cast<size_t>(p) * kKVDim + g * 64 + 2 * lane;
    const uint32_t codes = *reinterpret_cast<const uint16_t*>((isv ? v8 : k8) + at);
    const uint32_t scale = (isv ? vs : ks)[static_cast<size_t>(p) * 4 + g];
    *reinterpret_cast<uint32_t*>((isv ? tv : tk) + at) = kv8_h2(codes, 0x4140u, scale | scale << 16);
}

// grid: x = (row block, KV head) with the row blocks that see the most keys first, y = key range.
// kPv16: P V summed in FP16 per tile of 64 keys, then added into the FP32 O (attn_prefill_pv16).
// kK8: the K tile is kv8 codes (8 KB, their 64 x 2 scales after them in the K slot); each query vector's 64-dim
// group as s (hi + lo / 254), hi and lo int8, s = max |q| / 127 (error <= s / 508, below FP16's rounding of q), so a
// score is sum over the 2 groups of s 2^e (254 H + L) / 254 with H, L exact int32 sums of the codes.
template <bool kPv16, bool kK8>
__global__ void __launch_bounds__(kThreads, 1) fattn_kernel(const Args a) {
    extern __shared__ __align__(128) uint8_t smem[];
    const int g = blockIdx.x & 1;
    const int rb = a.nrb - 1 - static_cast<int>(blockIdx.x >> 1);
    const int split = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = rb * kWarps;
    const int rows = min(kWarps, a.n - r0);
    const int last = a.p0 + r0 + rows - 1;   // the last key any row of the block sees
    const int t_beg = split * a.split_tiles;
    const int t_end = min(last / kBc + 1, t_beg + a.split_tiles);
    const int kend = min(last + 1, t_end * kBc);
    const size_t slot = (static_cast<size_t>(g) * a.splits + split) * a.nrb + rb;
    if (t_beg >= t_end) {   // a key range past this block's last key
        if (threadIdx.x < kSlotMl) a.ml[slot * kSlotMl + threadIdx.x] = make_float2(neg_inf(), 0.0f);
        return;
    }

    // warps past the chunk's last row compute that row again and write nothing
    const int t = r0 + min(warp, rows - 1);
    const int pos = a.p0 + t;
    const int gr = lane >> 2, c2 = (lane & 3) * 2;

    // Tiles in shared memory: key rows of 256 bytes, 16-byte chunk c of row r stored at c ^ (r & 7), so the 8 rows
    // one ldmatrix reads fall in 8 different bank groups.
    const uint32_t sbase = smem_u32(smem);
    auto load_tile = [&](int ti, int st) {
        const uint32_t sk = sbase + st * 2 * kTileBytes, sv = sk + kTileBytes;
        const int kb = ti * kBc;
        if constexpr (kK8) {
            // codes: key rows of 128 bytes, chunk c of row r at c ^ (r & 7); then 4 bytes of scales per key
#pragma unroll
            for (int i = 0; i < kBc * 8 / kThreads; ++i) {
                const int id = threadIdx.x + i * kThreads;
                const int r = id >> 3, ch = id & 7;
                const int key = kb + r;
                const bool ok = key < kend;
                cp_async16(sk + r * 128 + ((ch ^ (r & 7)) << 4),
                           a.k8 + static_cast<size_t>(ok ? key : 0) * (kKVHeads * kHeadDim) + g * kHeadDim + ch * 16, ok);
            }
            if (threadIdx.x < kBc) {
                const int key = kb + threadIdx.x;
                const bool ok = key < kend;
                cp_async4(sk + kBc * 128 + threadIdx.x * 4, a.ks + static_cast<size_t>(ok ? key : 0) * 4 + 2 * g, ok);
            }
#pragma unroll
            for (int i = 0; i < kTileBytes / 16 / kThreads; ++i) {
                const int id = threadIdx.x + i * kThreads;
                const int r = id >> 4, ch = id & 15;
                const int key = kb + r;
                const bool ok = key < kend;
                const size_t off = (static_cast<size_t>(ok ? key : 0) * kKVHeads + g) * kHeadDim + ch * 8;
                cp_async16(sv + r * kRowBytes + ((ch ^ (r & 7)) << 4), a.vc + off, ok);
            }
        } else {
#pragma unroll
            for (int i = 0; i < kTileBytes / 16 / kThreads; ++i) {
                const int id = threadIdx.x + i * kThreads;
                const int r = id >> 4, ch = id & 15;
                const int key = kb + r;
                const bool ok = key < kend;
                const size_t off = (static_cast<size_t>(ok ? key : 0) * kKVHeads + g) * kHeadDim + ch * 8;
                const uint32_t dst = r * kRowBytes + ((ch ^ (r & 7)) << 4);
                cp_async16(sk + dst, a.kc + off, ok);
                cp_async16(sv + dst, a.vc + off, ok);
            }
        }
    };

    // ldmatrix lanes: lane l addresses row l & 7 of matrix l >> 3.
    const int mi = lane >> 3, r8 = lane & 7;
    // K (B of S = Q K^T, keys = n): matrices (keys +0, dims +0), (keys +0, dims +8), (keys +8, dims +0), (+8, +8)
    const uint32_t k_off = ((mi >> 1) * 8 + r8) * kRowBytes, xk = (mi & 1) ^ r8;
    // V (B of O = P V, keys = k, read transposed): (keys +0, dims +0), (keys +8, dims +0), (keys +0, dims +8), ...
    const uint32_t v_off = ((mi & 1) * 8 + r8) * kRowBytes, xv = (mi >> 1) ^ r8;

    load_tile(t_beg, 0);
    cp_commit();

    // kK8: Q as int8 A fragments of m16n8k32 (k-step kd: dims 32 kd ..), hi and lo, and per (row, group) s / 254
    uint32_t qh[kK8 ? 4 : 1][4], ql[kK8 ? 4 : 1][4];
    float qs[2][2];   // [row gr / gr + 8][group]
    if constexpr (kK8) {
        const __half* q = a.qkv + static_cast<size_t>(t) * a.ldq + g * kGqa * kHeadDim;
        const int t4 = (lane & 3) * 4;
#pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            float v[2][2][2][4];   // [row][k-step of the group][half of the 32: dims +0 / +16][4]
#pragma unroll
            for (int rr = 0; rr < 2; ++rr)
#pragma unroll
                for (int k2 = 0; k2 < 2; ++k2)
#pragma unroll
                    for (int hf = 0; hf < 2; ++hf) {
                        const uint2 w = *reinterpret_cast<const uint2*>(q + (gr + 8 * rr) * kHeadDim +
                                                                        32 * (2 * gg + k2) + 16 * hf + t4);
                        const float2 x0 = h2_float2(w.x), x1 = h2_float2(w.y);
                        v[rr][k2][hf][0] = x0.x, v[rr][k2][hf][1] = x0.y, v[rr][k2][hf][2] = x1.x, v[rr][k2][hf][3] = x1.y;
                    }
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                float mx = 0.0f;
#pragma unroll
                for (int k2 = 0; k2 < 2; ++k2)
#pragma unroll
                    for (int hf = 0; hf < 2; ++hf)
#pragma unroll
                        for (int e = 0; e < 4; ++e) mx = fmaxf(mx, fabsf(v[rr][k2][hf][e]));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
                qs[rr][gg] = mx / (127.0f * 254.0f);
#pragma unroll
                for (int k2 = 0; k2 < 2; ++k2)
#pragma unroll
                    for (int hf = 0; hf < 2; ++hf) {
                        int hi[4], lo[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float y = v[rr][k2][hf][e] * inv;
                            hi[e] = __float2int_rn(y);
                            lo[e] = __float2int_rn((y - static_cast<float>(hi[e])) * 254.0f);
                        }
                        // a0 row gr dims +0, a1 row gr+8 dims +0, a2 row gr dims +16, a3 row gr+8 dims +16
                        qh[2 * gg + k2][rr + 2 * hf] = pack_s8(hi[0], hi[1], hi[2], hi[3]);
                        ql[2 * gg + k2][rr + 2 * hf] = pack_s8(lo[0], lo[1], lo[2], lo[3]);
                    }
            }
        }
    }

    // Q of the row's 16 heads as A fragments (rows = heads, k = head dims), read while the first tile is copied
    uint32_t qa[kK8 ? 1 : 8][4];
    if constexpr (!kK8) {
        const __half* q = a.qkv + static_cast<size_t>(t) * a.ldq + g * kGqa * kHeadDim;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            qa[kk][0] = *reinterpret_cast<const uint32_t*>(q + gr * kHeadDim + 16 * kk + c2);
            qa[kk][1] = *reinterpret_cast<const uint32_t*>(q + (gr + 8) * kHeadDim + 16 * kk + c2);
            qa[kk][2] = *reinterpret_cast<const uint32_t*>(q + gr * kHeadDim + 16 * kk + 8 + c2);
            qa[kk][3] = *reinterpret_cast<const uint32_t*>(q + (gr + 8) * kHeadDim + 16 * kk + 8 + c2);
        }
    }

    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float m0 = neg_inf(), m1 = neg_inf(), l0 = 0.0f, l1 = 0.0f;   // rows gr and gr + 8 (heads)

    for (int ti = t_beg; ti < t_end; ++ti) {
        const int st = (ti - t_beg) & 1;
        if (ti + 1 < t_end) load_tile(ti + 1, st ^ 1);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        const uint32_t sk = sbase + st * 2 * kTileBytes, sv = sk + kTileBytes;

        float s[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
        if constexpr (kK8) {
            // ldmatrix of int8 rows: lane (gr, t) gets key gr, bytes 4t..4t+3 of a 16-byte chunk = one B register
            const uint32_t k8_off = ((mi >> 1) * 8 + r8) * 128;
            const uint8_t* ksc = smem + st * 2 * kTileBytes + kBc * 128;
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                // the two keys of this lane in each of the pair's tiles: scales of both groups
                const uint32_t sc0 = *reinterpret_cast<const uint32_t*>(ksc + (16 * np + c2) * 4);
                const uint32_t sc1 = *reinterpret_cast<const uint32_t*>(ksc + (16 * np + c2 + 1) * 4);
                const uint32_t sc2 = *reinterpret_cast<const uint32_t*>(ksc + (16 * np + 8 + c2) * 4);
                const uint32_t sc3 = *reinterpret_cast<const uint32_t*>(ksc + (16 * np + 8 + c2 + 1) * 4);
#pragma unroll
                for (int gg = 0; gg < 2; ++gg) {
                    int ha[4] = {0, 0, 0, 0}, la[4] = {0, 0, 0, 0}, hb[4] = {0, 0, 0, 0}, lb[4] = {0, 0, 0, 0};
#pragma unroll
                    for (int k2 = 0; k2 < 2; ++k2) {
                        const int kd = 2 * gg + k2;
                        uint32_t b0, b1, b2, b3;
                        ldsm_x4(b0, b1, b2, b3, sk + k8_off + np * 16 * 128 + (((2 * kd + (mi & 1)) ^ r8) << 4));
                        b0 ^= 0x80808080u, b1 ^= 0x80808080u, b2 ^= 0x80808080u, b3 ^= 0x80808080u;
                        mma8i(ha, qh[kd], b0, b1);
                        mma8i(la, ql[kd], b0, b1);
                        mma8i(hb, qh[kd], b2, b3);
                        mma8i(lb, ql[kd], b2, b3);
                    }
                    const int sh = 16 * gg;
                    const float e0 = __half2float(__ushort_as_half(static_cast<unsigned short>(sc0 >> sh)));
                    const float e1 = __half2float(__ushort_as_half(static_cast<unsigned short>(sc1 >> sh)));
                    const float e2 = __half2float(__ushort_as_half(static_cast<unsigned short>(sc2 >> sh)));
                    const float e3 = __half2float(__ushort_as_half(static_cast<unsigned short>(sc3 >> sh)));
                    const float r0 = qs[0][gg], r1 = qs[1][gg];
                    s[2 * np][0] = __fmaf_rn(r0 * e0, static_cast<float>(254 * ha[0] + la[0]), s[2 * np][0]);
                    s[2 * np][1] = __fmaf_rn(r0 * e1, static_cast<float>(254 * ha[1] + la[1]), s[2 * np][1]);
                    s[2 * np][2] = __fmaf_rn(r1 * e0, static_cast<float>(254 * ha[2] + la[2]), s[2 * np][2]);
                    s[2 * np][3] = __fmaf_rn(r1 * e1, static_cast<float>(254 * ha[3] + la[3]), s[2 * np][3]);
                    s[2 * np + 1][0] = __fmaf_rn(r0 * e2, static_cast<float>(254 * hb[0] + lb[0]), s[2 * np + 1][0]);
                    s[2 * np + 1][1] = __fmaf_rn(r0 * e3, static_cast<float>(254 * hb[1] + lb[1]), s[2 * np + 1][1]);
                    s[2 * np + 1][2] = __fmaf_rn(r1 * e2, static_cast<float>(254 * hb[2] + lb[2]), s[2 * np + 1][2]);
                    s[2 * np + 1][3] = __fmaf_rn(r1 * e3, static_cast<float>(254 * hb[3] + lb[3]), s[2 * np + 1][3]);
                }
            }
        } else {
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const uint32_t ck = ((2 * kk) ^ xk) << 4;
#pragma unroll
                for (int np = 0; np < 4; ++np) {
                    uint32_t b0, b1, b2, b3;
                    ldsm_x4(b0, b1, b2, b3, sk + k_off + np * 16 * kRowBytes + ck);
                    mma16(s[2 * np], qa[kk], b0, b1);
                    mma16(s[2 * np + 1], qa[kk], b2, b3);
                }
            }
        }

        const int kb = ti * kBc;
        if (kb + kBc - 1 > pos) {   // the causal edge: keys after the row's own position
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e)
                    if (kb + 8 * j + c2 + e > pos) s[j][e] = s[j][2 + e] = neg_inf();
        }

        // online softmax in exp2 units; a row with no key yet keeps max -inf and exponentiates against 0
        float mx0 = neg_inf(), mx1 = neg_inf();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            mx0 = fmaxf(mx0, fmaxf(s[j][0], s[j][1]));
            mx1 = fmaxf(mx1, fmaxf(s[j][2], s[j][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mn0 = fmaxf(m0, mx0 * kScaleLog2), mn1 = fmaxf(m1, mx1 * kScaleLog2);
        const float b0 = mn0 == neg_inf() ? 0.0f : mn0, b1 = mn1 == neg_inf() ? 0.0f : mn1;
        const float al0 = ex2(m0 - b0), al1 = ex2(m1 - b1);
        m0 = mn0;
        m1 = mn1;
        float rs0 = 0.0f, rs1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s[j][0] = ex2(__fmaf_rn(s[j][0], kScaleLog2, -b0));
            s[j][1] = ex2(__fmaf_rn(s[j][1], kScaleLog2, -b0));
            s[j][2] = ex2(__fmaf_rn(s[j][2], kScaleLog2, -b1));
            s[j][3] = ex2(__fmaf_rn(s[j][3], kScaleLog2, -b1));
            rs0 += s[j][0] + s[j][1];
            rs1 += s[j][2] + s[j][3];
        }
        l0 = __fmaf_rn(l0, al0, rs0);
        l1 = __fmaf_rn(l1, al1, rs1);
        if constexpr (kPv16) {
            // per d tile: 4 chained FP16 k-steps over the tile's 64 keys, then one rescale-and-add into the FP32 O
            uint32_t pa[4][4];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                pa[kk][0] = pack_h2(s[2 * kk][0], s[2 * kk][1]);
                pa[kk][1] = pack_h2(s[2 * kk][2], s[2 * kk][3]);
                pa[kk][2] = pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
                pa[kk][3] = pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
            }
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                uint32_t h0[2] = {0u, 0u}, h1[2] = {0u, 0u};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t v0, v1, v2, v3;
                    ldsm_x4_t(v0, v1, v2, v3, sv + v_off + kk * 16 * kRowBytes + (((2 * dp) ^ xv) << 4));
                    mma16h(h0, pa[kk], v0, v1);
                    mma16h(h1, pa[kk], v2, v3);
                }
                const float2 x0 = h2_float2(h0[0]), x1 = h2_float2(h0[1]);
                const float2 y0 = h2_float2(h1[0]), y1 = h2_float2(h1[1]);
                o[2 * dp][0] = __fmaf_rn(o[2 * dp][0], al0, x0.x);
                o[2 * dp][1] = __fmaf_rn(o[2 * dp][1], al0, x0.y);
                o[2 * dp][2] = __fmaf_rn(o[2 * dp][2], al1, x1.x);
                o[2 * dp][3] = __fmaf_rn(o[2 * dp][3], al1, x1.y);
                o[2 * dp + 1][0] = __fmaf_rn(o[2 * dp + 1][0], al0, y0.x);
                o[2 * dp + 1][1] = __fmaf_rn(o[2 * dp + 1][1], al0, y0.y);
                o[2 * dp + 1][2] = __fmaf_rn(o[2 * dp + 1][2], al1, y1.x);
                o[2 * dp + 1][3] = __fmaf_rn(o[2 * dp + 1][3], al1, y1.y);
            }
            __syncthreads();
            continue;
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            o[j][0] *= al0;
            o[j][1] *= al0;
            o[j][2] *= al1;
            o[j][3] *= al1;
        }

        // O += P V: the S accumulators of two key tiles of 8 are the A fragment of one k-step of 16 keys
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const uint32_t pa[4] = {pack_h2(s[2 * kk][0], s[2 * kk][1]), pack_h2(s[2 * kk][2], s[2 * kk][3]),
                                    pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                                    pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                uint32_t v0, v1, v2, v3;
                ldsm_x4_t(v0, v1, v2, v3, sv + v_off + kk * 16 * kRowBytes + (((2 * dp) ^ xv) << 4));
                mma16(o[2 * dp], pa, v0, v1);
                mma16(o[2 * dp + 1], pa, v2, v3);
            }
        }
        __syncthreads();   // the next iteration's load overwrites this stage
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    if (warp >= rows) return;
    if (a.splits == 1) {
        const float i0 = 1.0f / l0, i1 = 1.0f / l1;
        __half* out = a.out + static_cast<size_t>(t) * a.ldo + (g * kGqa + gr) * kHeadDim + c2;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            *reinterpret_cast<__half2*>(out + 8 * j) = __floats2half2_rn(o[j][0] * i0, o[j][1] * i0);
            *reinterpret_cast<__half2*>(out + 8 * kHeadDim + 8 * j) = __floats2half2_rn(o[j][2] * i1, o[j][3] * i1);
        }
    } else {
        float* p = a.part + (slot * kWarps + warp) * kGqa * kHeadDim + gr * kHeadDim + c2;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            *reinterpret_cast<float2*>(p + 8 * j) = make_float2(o[j][0], o[j][1]);
            *reinterpret_cast<float2*>(p + 8 * kHeadDim + 8 * j) = make_float2(o[j][2], o[j][3]);
        }
        if ((lane & 3) == 0) {
            float2* ml = a.ml + (slot * kWarps + warp) * kGqa + gr;
            ml[0] = make_float2(m0, l0);
            ml[8] = make_float2(m1, l1);
        }
    }
}

// One warp per (row, head): merges the key ranges' partial sums, 4 dims per lane.
__global__ void __launch_bounds__(256) combine_kernel(const Args a) {
    const int w = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31;
    if (w >= a.n * kQHeads) return;
    const int t = w / kQHeads, h = w % kQHeads, g = h / kGqa, i = h % kGqa;
    const int rb = t / kWarps, wr = t % kWarps;
    float mx = neg_inf();
    for (int s = 0; s < a.splits; ++s) {
        const size_t slot = (static_cast<size_t>(g) * a.splits + s) * a.nrb + rb;
        mx = fmaxf(mx, a.ml[(slot * kWarps + wr) * kGqa + i].x);
    }
    float l = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < a.splits; ++s) {
        const size_t slot = (static_cast<size_t>(g) * a.splits + s) * a.nrb + rb;
        const float2 ml = a.ml[(slot * kWarps + wr) * kGqa + i];
        if (ml.y == 0.0f) continue;   // no key of this range for this row (its O was not written)
        const float f = ex2(ml.x - mx);
        l = __fmaf_rn(ml.y, f, l);
        const float4 v = *reinterpret_cast<const float4*>(a.part + ((slot * kWarps + wr) * kGqa + i) * kHeadDim + lane * 4);
        acc.x = __fmaf_rn(v.x, f, acc.x);
        acc.y = __fmaf_rn(v.y, f, acc.y);
        acc.z = __fmaf_rn(v.z, f, acc.z);
        acc.w = __fmaf_rn(v.w, f, acc.w);
    }
    const float inv = 1.0f / l;
    __half2* out = reinterpret_cast<__half2*>(a.out + static_cast<size_t>(t) * a.ldo + h * kHeadDim + lane * 4);
    out[0] = __floats2half2_rn(acc.x * inv, acc.y * inv);
    out[1] = __floats2half2_rn(acc.z * inv, acc.w * inv);
}

size_t slot_bytes() { return static_cast<size_t>(kSlotFloats) * sizeof(float) + static_cast<size_t>(kSlotMl) * sizeof(float2); }

void launch(const __half* qkv, int ldq, const __half* kc, const uint8_t* k8, const uint16_t* ks, const __half* vc,
            int p0, int n, __half* out, int ldo, void* scratch, bool pv16, cudaStream_t s) {
    if (n <= 0) return;
    static const bool smem_set = [] {
        cudaFuncSetAttribute(fattn_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        cudaFuncSetAttribute(fattn_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        cudaFuncSetAttribute(fattn_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        return true;
    }();
    (void)smem_set;
    const Plan pl = make_plan(n, p0);
    const size_t slots = pl.splits > 1 ? static_cast<size_t>(kKVHeads) * pl.splits * pl.nrb : 0;
    Args a{};
    a.qkv = qkv;
    a.kc = kc;
    a.k8 = k8;
    a.ks = ks;
    a.vc = vc;
    a.out = out;
    a.part = static_cast<float*>(scratch);
    a.ml = slots ? reinterpret_cast<float2*>(a.part + slots * kSlotFloats) : nullptr;
    a.ldq = ldq;
    a.ldo = ldo;
    a.p0 = p0;
    a.n = n;
    a.nrb = pl.nrb;
    a.splits = pl.splits;
    a.split_tiles = pl.split_tiles;
    const dim3 grid(pl.nrb * kKVHeads, pl.splits);
    if (k8)
        fattn_kernel<true, true><<<grid, kThreads, kSmem, s>>>(a);
    else if (pv16)
        fattn_kernel<true, false><<<grid, kThreads, kSmem, s>>>(a);
    else
        fattn_kernel<false, false><<<grid, kThreads, kSmem, s>>>(a);
    if (slots) combine_kernel<<<(n * kQHeads * 32 + 255) / 256, 256, 0, s>>>(a);
}

}  // namespace

void kv_append_rows(const __half* qkv, int ldq, int n, int p0, __half* kc, __half* vc, cudaStream_t s) {
    if (n <= 0) return;
    const int threads = n * 64;
    kv_append_kernel<<<(threads + 255) / 256, 256, 0, s>>>(qkv, ldq, n, p0, kc, vc);
}

void kv8_append_rows(const __half* qkv, int ldq, int n, int p0, uint8_t* k8, uint8_t* v8, uint16_t* ks, uint16_t* vs,
                     __half* tk, __half* tv, cudaStream_t s) {
    if (n > 0) kv8_append_kernel<<<n, 256, 0, s>>>(qkv, ldq, p0, k8, v8, ks, vs, tk, tv);
}

void kv8_decode_rows(const uint8_t* k8, const uint8_t* v8, const uint16_t* ks, const uint16_t* vs, int p0, int p1,
                     __half* tk, __half* tv, cudaStream_t s) {
    if (p1 > p0) kv8_decode_kernel<<<p1 - p0, 256, 0, s>>>(k8, v8, ks, vs, p0, tk, tv);
}

void attn_prefill(const __half* qkv, int ldq, const __half* kc, const __half* vc, int p0, int n, __half* out,
                  int ldo, void* scratch, cudaStream_t s) {
    launch(qkv, ldq, kc, nullptr, nullptr, vc, p0, n, out, ldo, scratch, false, s);
}

void attn_prefill_pv16(const __half* qkv, int ldq, const __half* kc, const __half* vc, int p0, int n, __half* out,
                       int ldo, void* scratch, cudaStream_t s) {
    launch(qkv, ldq, kc, nullptr, nullptr, vc, p0, n, out, ldo, scratch, true, s);
}

void attn_prefill_k8(const __half* qkv, int ldq, const uint8_t* k8, const uint16_t* ks, const __half* vc, int p0, int n,
                     __half* out, int ldo, void* scratch, cudaStream_t s) {
    launch(qkv, ldq, nullptr, k8, ks, vc, p0, n, out, ldo, scratch, true, s);
}

size_t attn_prefill_scratch(int max_n, int max_ctx) {
    // The most splits for n rows come with the longest context (p0 = max_ctx - n); a chunk with fewer keys never
    // splits more (split_count grows with the tiles).
    size_t most = 0;
    const int tiles = (max_ctx - 1) / kBc + 1;
    for (int n = 1; n <= max_n && n <= max_ctx; ++n) {
        const int nrb = (n + kWarps - 1) / kWarps;
        if (kKVHeads * nrb >= kSplitBelow) break;
        const int sp = split_count(nrb, tiles);
        if (sp > 1) most = std::max(most, static_cast<size_t>(kKVHeads) * sp * nrb * slot_bytes());
    }
    return most;
}

}  // namespace fp4::nh
