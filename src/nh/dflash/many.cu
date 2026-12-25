// many.cu - the kernels of many_k.h: dflash.cu's with a block of 8 rows for each of several sequences.
#include "src/nh/dflash/many_k.h"

#include <algorithm>
#include <cmath>

#include "src/nh/dflash/dflash.cuh"

namespace fp4::nh::df {

namespace {

constexpr uint64_t kSlotRings = kDLayers * kDRingHalves;        // from one slot's rings to the next one's
constexpr size_t kBlockPart = static_cast<size_t>(kDSplits) * kKVHeads * kDBlock * kDPart;

// ------------------------------------------------------------------------------------------------ the product
// prod8_kernel with S blocks of 8 token rows: a chunk of weights, decoded once, is multiplied with each of them.
enum class To { f32, gate };
struct M8 {
    Prod a, b;
    int na = 0;                  // blocks of the first matrix
    int k = 0;
    size_t npart = 0, spart = 0; // the fc product: split i is a matrix of its own, this far behind the first
    const uint16_t* x = nullptr;
    int ldx = 0;
    const ManyTab* tab = nullptr;   // the tap cells of the commits instead of rows 0 ..
    uint16_t* x2 = nullptr;
};

template <To kTo, int S>
__global__ void __launch_bounds__(256) many_prod_kernel(const M8 p) {
    __shared__ float part[8][32][16];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const bool second = static_cast<int>(blockIdx.x) >= p.na;
    const Prod m = second ? p.b : p.a;
    const int group0 = (blockIdx.x - (second ? p.na : 0)) * 8, group = group0 + g;
    const int kb = p.k / 16, ng = m.n / 8, split = blockIdx.y;
    const bool ok = group < ng;
    if (split >= m.splits) return;
    const uint2* px[S];
#pragma unroll
    for (int i = 0; i < S; ++i) {
        size_t at = static_cast<size_t>(8 * i + g) * p.ldx;
        if (p.tab) {
            const int cell = (p.tab->ctl[i].first + g) & (kDTapCells - 1);   // rows before the first position are never read further on
            at = max(p.tab->slot[i], 0) * kDTapHalves + static_cast<size_t>(cell) * p.ldx + static_cast<size_t>(split) * p.k;
        }
        px[i] = reinterpret_cast<const uint2*>(p.x + at) + c;
    }
    float acc[S][4][4];
#pragma unroll
    for (int i = 0; i < S; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    const uint4* pn = reinterpret_cast<const uint4*>(m.nib + split * p.npart + static_cast<size_t>(ok ? group : 0) * kb * kR8Block) + c;
    const uint2* ps = reinterpret_cast<const uint2*>(m.scl + split * p.spart + static_cast<size_t>(ok ? group : 0) * kb * kR8Scales);
    const int b0 = w + (p.tab ? 0 : 8 * split), db = p.tab ? 8 : 8 * m.splits;
#pragma unroll 2
    for (int b = b0; b < kb; b += db) {
        const uint4 v = ok ? __ldg(pn + 4 * b) : make_uint4(0u, 0u, 0u, 0u);
        const uint2 s = ok ? __ldg(ps + b) : make_uint2(0u, 0u);
        uint2 xv[S];
#pragma unroll
        for (int i = 0; i < S; ++i) xv[i] = __ldg(px[i] + 4 * b);
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {   // the weights as prod8_kernel makes them
            const uint32_t sel = 0x4040u + j * 0x0101u;
            const uint32_t slo = hmul2(prmt(s.x, 0, sel) << 7, 0x74007400u), shi = hmul2(prmt(s.y, 0, sel) << 7, 0x74007400u);
            const uint32_t t0 = prmt(words[j], 0, 0x4140), t1 = prmt(words[j], 0, 0x4342);
            const uint32_t l0 = hmul2(((t0 << 12) & 0x80008000u) | ((t0 << 9) & 0x0E000E00u), slo);
            const uint32_t l1 = hmul2(((t1 << 12) & 0x80008000u) | ((t1 << 9) & 0x0E000E00u), slo);
            const uint32_t h0 = hmul2(((t0 << 8) & 0x80008000u) | ((t0 << 5) & 0x0E000E00u), shi);
            const uint32_t h1 = hmul2(((t1 << 8) & 0x80008000u) | ((t1 << 5) & 0x0E000E00u), shi);
#pragma unroll
            for (int i = 0; i < S; ++i) mma(acc[i][j], l0, h0, l1, h1, xv[i].x, xv[i].y);
        }
    }
    const float gs = m.gscale * 256.0f;
    // entry [lane (g, c)][4 j + 2 h + e]: output 8 g + j + 4 h, row 2 c + e
    auto sum = [&](int gg, int r, int j, int h) {
        const int l = 4 * gg + (r >> 1), e = 4 * j + 2 * h + (r & 1);
        float v = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) v += part[i][l][e];
        return v * gs;
    };
#pragma unroll
    for (int i = 0; i < S; ++i) {   // one block's sums after the other, in the same shared memory
        if (i > 0) __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) part[w][lane][4 * j + q] = acc[i][j][q];
        __syncthreads();
        if constexpr (kTo == To::f32) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int v = 256 * u + tid, o = v & 63, r = v >> 6;
                if (group0 + (o >> 3) < ng)
                    m.y[static_cast<size_t>((split * S + i) * 8 + r) * m.ldy + group0 * 8 + o] = sum(o >> 3, r, o & 3, (o >> 2) & 1);
            }
        } else {
            const int o = lane, r = w;   // 32 pairs a row: groups 2i (gate) and 2i + 1 (up)
            const float gv = sum(2 * (o >> 3), r, o & 3, (o >> 2) & 1), uv = sum(2 * (o >> 3) + 1, r, o & 3, (o >> 2) & 1);
            p.x2[static_cast<size_t>(8 * i + r) * m.ldy + group0 * 4 + o] = half_bits(gv / (1.0f + expf(-gv)) * uv);
        }
    }
}
template <To kTo>
void launch(const M8& p, dim3 grid, int blocks, cudaStream_t s) {
    if (blocks == 2) many_prod_kernel<kTo, 2><<<grid, 256, 0, s>>>(p);
    else if (blocks == 4) many_prod_kernel<kTo, 4><<<grid, 256, 0, s>>>(p);
    else many_prod_kernel<kTo, 8><<<grid, 256, 0, s>>>(p);
}
int blocks8(const Prod& m) { return (m.n + 63) / 64; }

// ------------------------------------------------------------------------------------------------ rows
__global__ void __launch_bounds__(kRowThreads) many_begin_kernel(const ManyIn* __restrict__ in, const uint16_t* __restrict__ emb,
                                                                 const float* __restrict__ w, ManyTab* __restrict__ tab,
                                                                 float* __restrict__ resid, uint16_t* __restrict__ x) {
    __shared__ float red[32];
    const int r = blockIdx.x;
    const ManyIn::Seq q = in->seq[r >> 3];
    if ((r & 7) == 0 && threadIdx.x == 0) {
        tab->ctl[r >> 3] = Ctl{q.p, q.end - kDCommit, q.from, q.lo};
        tab->slot[r >> 3] = q.slot;
    }
    const uint16_t* e = emb + static_cast<size_t>((r & 7) == 0 && q.slot >= 0 ? q.token : kDMask) * kHidden;
    float v[kHidden / kRowThreads], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < kHidden / kRowThreads; ++i) {
        v[i] = bf(e[threadIdx.x + i * kRowThreads]);
        ss += v[i] * v[i];
    }
    const float inv = rsqrtf(row_sum(ss, red) / kHidden + kDEps);
#pragma unroll
    for (int i = 0; i < kHidden / kRowThreads; ++i) {
        const int c = threadIdx.x + i * kRowThreads;
        resid[r * kHidden + c] = v[i];
        x[r * kHidden + c] = half_bits(v[i] * inv * w[c]);
    }
}

// conv_at with the splits `rows` rows apart; a block's first row has none before it
template <class X>
__device__ __forceinline__ float conv_at(X x, const float* __restrict__ d, int rows, const float* __restrict__ base, int r, int c) {
    float k0 = base[c], k1 = base[kHidden + c];
#pragma unroll
    for (int s = 0; s < kDSplitsDyn; ++s) {
        k0 += d[s * rows * kDDyn + (c >> 4)];
        k1 += d[s * rows * kDDyn + kDGroups + (c >> 4)];
    }
    float v = k0 * x(r, c);
    if ((r & 7) > 0) v = fmaf(k1, x(r - 1, c), v);
    return v;
}
__global__ void __launch_bounds__(kRowThreads) many_conv_in_kernel(const uint16_t* __restrict__ x, const float* __restrict__ dyn,
                                                                   const float* __restrict__ base, uint16_t* __restrict__ y) {
    const int r = blockIdx.x;
    const float* d = dyn + r * kDDyn;
    auto at = [&](int rr, int c) { return half_f(x[rr * kHidden + c]); };
#pragma unroll
    for (int c = threadIdx.x; c < kHidden; c += kRowThreads) y[r * kHidden + c] = half_bits(conv_at(at, d, gridDim.x, base, r, c));
}
__global__ void __launch_bounds__(kRowThreads) many_conv_out_kernel(const float* __restrict__ o, const float* __restrict__ dyn,
                                                                    const float* __restrict__ base, const float* __restrict__ w,
                                                                    float* __restrict__ resid, uint16_t* __restrict__ x) {
    __shared__ float red[32];
    const int r = blockIdx.x, rows = gridDim.x;
    const float* d = dyn + r * kDDyn + 2 * kDGroups;
    static_assert(kDSplitsOut == 2);
    auto at = [&](int rr, int c) { return o[rr * kHidden + c] + o[(rows + rr) * kHidden + c]; };
    float v[kHidden / kRowThreads], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < kHidden / kRowThreads; ++i) {
        const int c = threadIdx.x + i * kRowThreads;
        v[i] = resid[r * kHidden + c] + conv_at(at, d, rows, base + 2 * kHidden, r, c);
        resid[r * kHidden + c] = v[i];
        ss += v[i] * v[i];
    }
    const float inv = rsqrtf(row_sum(ss, red) / kHidden + kDEps);
#pragma unroll
    for (int i = 0; i < kHidden / kRowThreads; ++i) {
        const int c = threadIdx.x + i * kRowThreads;
        x[r * kHidden + c] = half_bits(v[i] * inv * w[c]);
    }
}

// ------------------------------------------------------------------------------------------------ heads and attention
// The keys and values of row r of h.kv, KV head kvh of layer l, into the ring at position pos.
__device__ __forceinline__ void to_ring(const Heads& h, const float* s, const float* kn, int pos, int kvh, float* nrm, uint16_t* ring) {
    const size_t at = (static_cast<size_t>(pos & (kDRing - 1)) * kKVHeads + kvh) * kHeadDim;
    head_out(s + kvh * kHeadDim, kn, pos, h.freq, nrm, ring + at);
    uint16_t* v = ring + kDRingHalves / 2 + at;
#pragma unroll
    for (int d = threadIdx.x; d < kHeadDim; d += 32) v[d] = half_bits(s[kKVDim + kvh * kHeadDim + d]);
}
// grid (rows, 32 query heads + 2)
__global__ void __launch_bounds__(32) many_heads_block_kernel(const Heads h, const ManyTab* __restrict__ tab) {
    __shared__ float nrm[kHeadDim];
    const int r = blockIdx.x, u = blockIdx.y, slot = tab->slot[r >> 3], pos = tab->ctl[r >> 3].p + (r & 7);
    if (slot < 0) return;
    if (u < kQHeads) head_out(h.q + r * kQDim + u * kHeadDim, h.qn, pos, h.freq, nrm, h.qo + r * kQDim + u * kHeadDim);
    else to_ring(h, h.kv + static_cast<size_t>(r) * h.ldkv, h.kn, pos, u - kQHeads, nrm, h.ring + slot * kSlotRings);
}
// grid (rows, layers * 2)
__global__ void __launch_bounds__(32) many_heads_context_kernel(const Heads h, const ManyTab* __restrict__ tab) {
    __shared__ float nrm[kHeadDim];
    const int r = blockIdx.x, l = blockIdx.y >> 1, slot = tab->slot[r >> 3];
    const Ctl& c = tab->ctl[r >> 3];
    const int pos = c.first + (r & 7);
    if (slot < 0 || pos < 0 || pos < c.from) return;   // idle, or committed before
    to_ring(h, h.kv + static_cast<size_t>(r) * h.ldkv + l * kDKv, h.kn + l * kHeadDim, pos, blockIdx.y & 1, nrm,
            h.ring + slot * kSlotRings + l * kDRingHalves);
}
// grid (ranges, KV heads, blocks)
__global__ void __launch_bounds__(kDBlock * 32) many_attend_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ ring,
                                                                   const ManyTab* __restrict__ tab, float* __restrict__ part) {
    const int b = blockIdx.z, slot = tab->slot[b];
    if (slot < 0) return;
    attend_body(q + static_cast<size_t>(b) * kDBlock * kQDim, ring + slot * kSlotRings, tab->ctl + b, part + b * kBlockPart, blockIdx.x, blockIdx.y);
}
// grid (32 heads, rows), a thread per dim
__global__ void __launch_bounds__(kHeadDim) many_attend_merge_kernel(const float* __restrict__ part, const ManyTab* __restrict__ tab,
                                                                     uint16_t* __restrict__ out) {
    const int b = blockIdx.y >> 3;
    if (tab->slot[b] < 0) return;
    merge_body(part + b * kBlockPart, tab->ctl + b, out + static_cast<size_t>(b) * kDBlock * kQDim, blockIdx.x, blockIdx.y & 7);
}
__global__ void __launch_bounds__(128) many_walk_kernel(const float* __restrict__ val, const int* __restrict__ id, const float* __restrict__ g,
                                                        const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
                                                        const ManyIn* __restrict__ in, Out* __restrict__ out) {
    const int b = blockIdx.x, row = 8 * b + 1;
    if (in->seq[b].slot < 0) return;
    walk_body(val + row * kDTop, id + row * kDTop, g + row * kDRank, A, B, [&] { return in->seq[b].token; }, out + b);
}

}  // namespace

void many_begin(const ManyIn* in, const uint16_t* emb, const float* w, ManyTab* tab, float* resid, uint16_t* x, int blocks,
                cudaStream_t s) {
    many_begin_kernel<<<8 * blocks, kRowThreads, 0, s>>>(in, emb, w, tab, resid, x);
}
void many_prod(const Prod& a, const Prod* b, int k, const uint16_t* x, int ldx, int blocks, cudaStream_t s) {
    M8 p;
    p.a = a;
    p.na = blocks8(a);
    if (b) p.b = *b;
    p.k = k, p.x = x, p.ldx = ldx;
    launch<To::f32>(p, dim3(p.na + (b ? blocks8(*b) : 0), a.splits), blocks, s);
}
void many_prod_taps(const Prod& a, const uint16_t* cells, const ManyTab* tab, int blocks, cudaStream_t s) {
    M8 p;
    p.a = a;
    p.na = blocks8(a);
    p.a.splits = kDTaps;
    p.k = kHidden, p.npart = r8_nib_bytes(a.n, kHidden), p.spart = r8_scl_bytes(a.n, kHidden);
    p.x = cells, p.ldx = kDTaps * kHidden, p.tab = tab;
    launch<To::f32>(p, dim3(p.na, kDTaps), blocks, s);
}
void many_prod_gate(const Prod& a, int k, const uint16_t* x, int ldx, uint16_t* x2, int ldy, int blocks, cudaStream_t s) {
    M8 p;
    p.a = a;
    p.a.ldy = ldy;
    p.na = blocks8(a);
    p.k = k, p.x = x, p.ldx = ldx, p.x2 = x2;
    launch<To::gate>(p, dim3(p.na), blocks, s);
}
void many_conv_in(const uint16_t* x, const float* dyn, const float* base, uint16_t* y, int blocks, cudaStream_t s) {
    many_conv_in_kernel<<<8 * blocks, kRowThreads, 0, s>>>(x, dyn, base, y);
}
void many_conv_out(const float* o, const float* dyn, const float* base, const float* w, float* resid, uint16_t* x, int blocks,
                   cudaStream_t s) {
    many_conv_out_kernel<<<8 * blocks, kRowThreads, 0, s>>>(o, dyn, base, w, resid, x);
}
void many_heads_block(const Heads& h, const ManyTab* tab, int blocks, cudaStream_t s) {
    many_heads_block_kernel<<<dim3(8 * blocks, kQHeads + kKVHeads), 32, 0, s>>>(h, tab);
}
void many_heads_context(const Heads& h, const ManyTab* tab, int blocks, cudaStream_t s) {
    many_heads_context_kernel<<<dim3(8 * blocks, h.layers * kKVHeads), 32, 0, s>>>(h, tab);
}
void many_attend(const uint16_t* q, const uint16_t* ring, const ManyTab* tab, float* part, int blocks, cudaStream_t s) {
    many_attend_kernel<<<dim3(kDSplits, kKVHeads, blocks), kDBlock * 32, 0, s>>>(q, ring, tab, part);
}
void many_attend_merge(const float* part, const ManyTab* tab, uint16_t* out, int blocks, cudaStream_t s) {
    many_attend_merge_kernel<<<dim3(kQHeads, 8 * blocks), kHeadDim, 0, s>>>(part, tab, out);
}
void many_walk(const float* val, const int* id, const float* g, const uint16_t* A, const uint16_t* B, const ManyIn* in,
               Out* out, int blocks, cudaStream_t s) {
    many_walk_kernel<<<blocks, 128, 0, s>>>(val, id, g, A, B, in, out);
}

}  // namespace fp4::nh::df
