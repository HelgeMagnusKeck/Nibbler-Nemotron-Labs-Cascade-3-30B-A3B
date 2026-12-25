// dflash.cu - the drafter's kernels (dflash_k.h). The matrix product reads each weight once for the block's 8 rows and
// multiplies on the tensor cores straight from registers, so a pass costs about what its bytes take to read; the rest
// is small and written for few launches.
#include "src/nh/dflash/dflash_k.h"

#include <algorithm>
#include <cmath>

#include "src/nh/dflash/dflash.cuh"
#include "src/nh/pdl.cuh"

namespace fp4::nh::df {

namespace {

// ------------------------------------------------------------------------------------------------ the product
// A block: 64 outputs (8 R8 groups) over all inputs, 8 warps with every 8th block of 16 inputs each. A lane (g, c)
// loads one 16-byte R8 chunk a step (group g's 8 rows, inputs 4c .. 4c + 3) and uses all of it: four products of 16
// outputs, product j with rows j and j + 4 of each group. Its share of x is row g's same four inputs, so the inputs
// of a step sit in the fragments in one permutation for both operands and no byte passes through shared memory.
enum class To { f32, gate };
struct P8 {
    Prod a, b;
    int na = 0;                  // blocks of the first matrix
    int k = 0;
    size_t npart = 0, spart = 0; // the fc product: split i is a matrix of its own, this far behind the first
    const uint16_t* x = nullptr;
    int ldx = 0, rows = 0;
    const Ctl* ctl = nullptr;    // the tap cells of the commit instead of rows 0 ..
    uint16_t* x2 = nullptr;
};

template <To kTo>
__global__ void __launch_bounds__(256) prod8_kernel(const P8 p) {
    __shared__ float part[8][32][16];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const bool second = static_cast<int>(blockIdx.x) >= p.na;
    const Prod m = second ? p.b : p.a;
    const int group0 = ((blockIdx.x - (second ? p.na : 0)) * 8), group = group0 + g;
    const int kb = p.k / 16, ng = m.n / 8;
    const bool ok = group < ng, has = g < p.rows;
    int row = g;
    if (p.ctl) {
        const int at = p.ctl->first + g;
        row = at & (kDTapCells - 1);   // rows before the first position are never read further on
    }
    const int split = blockIdx.y;
    if (split >= m.splits) return;
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    {
        const uint4* pn = reinterpret_cast<const uint4*>(m.nib + split * p.npart + static_cast<size_t>(ok ? group : 0) * kb * kR8Block) + c;
        const uint2* ps = reinterpret_cast<const uint2*>(m.scl + split * p.spart + static_cast<size_t>(ok ? group : 0) * kb * kR8Scales);
        const uint2* px = reinterpret_cast<const uint2*>(p.x + static_cast<size_t>(row) * p.ldx + (p.ctl ? static_cast<size_t>(split) * p.k : 0)) + c;
        const int b0 = w + (p.ctl ? 0 : 8 * split), db = p.ctl ? 8 : 8 * m.splits;
#pragma unroll 2
        for (int b = b0; b < kb; b += db) {
            const uint4 v = ok ? __ldg(pn + 4 * b) : make_uint4(0u, 0u, 0u, 0u);
            const uint2 s = ok ? __ldg(ps + b) : make_uint2(0u, 0u);
            const uint2 xv = has ? __ldg(px + 4 * b) : make_uint2(0u, 0u);
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                // an E2M1 code with its sign at bit 15 and the rest at bits 11..9 is code * 2^-14 in fp16; the scale's
                // byte at bit 7 is s * 2^-8, times 2^14: the product is the weight / gscale * 2^-8, exact
                const uint32_t sel = 0x4040u + j * 0x0101u;
                const uint32_t slo = hmul2(prmt(s.x, 0, sel) << 7, 0x74007400u), shi = hmul2(prmt(s.y, 0, sel) << 7, 0x74007400u);
                const uint32_t t0 = prmt(words[j], 0, 0x4140), t1 = prmt(words[j], 0, 0x4342);
                const uint32_t l0 = hmul2(((t0 << 12) & 0x80008000u) | ((t0 << 9) & 0x0E000E00u), slo);
                const uint32_t l1 = hmul2(((t1 << 12) & 0x80008000u) | ((t1 << 9) & 0x0E000E00u), slo);
                const uint32_t h0 = hmul2(((t0 << 8) & 0x80008000u) | ((t0 << 5) & 0x0E000E00u), shi);
                const uint32_t h1 = hmul2(((t1 << 8) & 0x80008000u) | ((t1 << 5) & 0x0E000E00u), shi);
                mma(acc[j], l0, h0, l1, h1, xv.x, xv.y);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) part[w][lane][4 * j + q] = acc[j][q];
    __syncthreads();
    const float gs = m.gscale * 256.0f;
    // entry [lane (g, c)][4 j + 2 h + e]: output 8 g + j + 4 h, row 2 c + e
    auto sum = [&](int gg, int r, int j, int h) {
        const int l = 4 * gg + (r >> 1), e = 4 * j + 2 * h + (r & 1);
        float v = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) v += part[i][l][e];
        return v * gs;
    };
    if constexpr (kTo == To::f32) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int v = 256 * i + tid, o = v & 63, r = v >> 6;
            if (r < p.rows && group0 + (o >> 3) < ng)
                m.y[static_cast<size_t>(split * p.rows + r) * m.ldy + group0 * 8 + o] = sum(o >> 3, r, o & 3, (o >> 2) & 1);
        }
    } else {
        const int o = lane, r = w;   // 32 pairs a row: groups 2i (gate) and 2i + 1 (up)
        const float gv = sum(2 * (o >> 3), r, o & 3, (o >> 2) & 1), uv = sum(2 * (o >> 3) + 1, r, o & 3, (o >> 2) & 1);
        if (r < p.rows) p.x2[static_cast<size_t>(r) * m.ldy + group0 * 4 + o] = half_bits(gv / (1.0f + expf(-gv)) * uv);
    }
}

// ------------------------------------------------------------------------------------------------ rows
// In step.cu's chain it starts while the kernel that writes x still runs (pdl.cuh): x without __restrict__, so its loads
// stay plain ones. Elsewhere the two pdl calls do nothing.
__global__ void tap_kernel(const float* x, const int* pos, int tap, uint16_t* cells) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x, cell = (*pos + r) & (kDTapCells - 1);
    uint16_t* d = cells + (static_cast<size_t>(cell) * kDTaps + tap) * kHidden;
    const float* s = x + static_cast<size_t>(r) * kHidden;
    for (int i = 2 * threadIdx.x; i < kHidden; i += 2 * blockDim.x)
        *reinterpret_cast<__half2*>(d + i) = __floats2half2_rn(s[i], s[i + 1]);
}

__global__ void to_half_kernel(const float* __restrict__ x, uint16_t* __restrict__ y) {
    const size_t r = static_cast<size_t>(blockIdx.x) * kHidden;
    for (int i = 2 * threadIdx.x; i < kHidden; i += 2 * blockDim.x)
        *reinterpret_cast<__half2*>(y + r + i) = __floats2half2_rn(x[r + i], x[r + i + 1]);
}

__device__ void make_ctl(const In* __restrict__ in, int p, Ctl* __restrict__ ctl) {
    const int end = in->end;
    *ctl = Ctl{p, end - kDCommit, in->from, in->lo};
}

__global__ void __launch_bounds__(kRowThreads) begin_kernel(const In* __restrict__ in, const int* __restrict__ ids,
                                                            const int* __restrict__ pos, const uint16_t* __restrict__ emb,
                                                            const float* __restrict__ w, Ctl* __restrict__ ctl,
                                                            float* __restrict__ resid, uint16_t* __restrict__ x) {
    __shared__ float red[32];
    const int r = blockIdx.x, p = *pos;
    if (r == 0 && threadIdx.x == 0) make_ctl(in, p, ctl);
    const uint16_t* e = emb + static_cast<size_t>(r == 0 ? ids[p] : kDMask) * kHidden;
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
__global__ void begin_commit_kernel(const In* __restrict__ in, Ctl* __restrict__ ctl) { make_ctl(in, 0, ctl); }

__global__ void __launch_bounds__(kRowThreads) norm_kernel(const float* __restrict__ x, int splits, const float* __restrict__ w,
                                                           uint16_t* __restrict__ out) {
    __shared__ float red[32];
    const size_t r = static_cast<size_t>(blockIdx.x) * kHidden;
    float v[kHidden / kRowThreads], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < kHidden / kRowThreads; ++i) {
        v[i] = 0.0f;
        for (int s = 0; s < splits; ++s) v[i] += x[static_cast<size_t>(s) * gridDim.x * kHidden + r + threadIdx.x + i * kRowThreads];
        ss += v[i] * v[i];
    }
    const float inv = rsqrtf(row_sum(ss, red) / kHidden + kDEps);
#pragma unroll
    for (int i = 0; i < kHidden / kRowThreads; ++i) {
        const int c = threadIdx.x + i * kRowThreads;
        out[r + c] = half_bits(v[i] * inv * w[c]);
    }
}

// the convolution's value at (row r, channel c); x a reader of (row, channel)
template <class X>
__device__ __forceinline__ float conv_at(X x, const float* __restrict__ d, const float* __restrict__ base, int r, int c) {
    float k0 = base[c], k1 = base[kHidden + c];
#pragma unroll
    for (int s = 0; s < kDSplitsDyn; ++s) {
        k0 += d[s * kDBlock * kDDyn + (c >> 4)];
        k1 += d[s * kDBlock * kDDyn + kDGroups + (c >> 4)];
    }
    float v = k0 * x(r, c);
    if (r > 0) v = fmaf(k1, x(r - 1, c), v);
    return v;
}

__global__ void __launch_bounds__(kRowThreads) conv_in_kernel(const uint16_t* __restrict__ x, const float* __restrict__ dyn,
                                                              const float* __restrict__ base, uint16_t* __restrict__ y) {
    const int r = blockIdx.x;
    const float* d = dyn + r * kDDyn;
    auto at = [&](int rr, int c) { return half_f(x[rr * kHidden + c]); };
#pragma unroll
    for (int c = threadIdx.x; c < kHidden; c += kRowThreads) y[r * kHidden + c] = half_bits(conv_at(at, d, base, r, c));
}

__global__ void __launch_bounds__(kRowThreads) conv_out_kernel(const float* __restrict__ o, const float* __restrict__ dyn,
                                                               const float* __restrict__ base, const float* __restrict__ w,
                                                               float* __restrict__ resid, uint16_t* __restrict__ x) {
    __shared__ float red[32];
    const int r = blockIdx.x;
    const float* d = dyn + r * kDDyn + 2 * kDGroups;
    static_assert(kDSplitsOut == 2);
    auto at = [&](int rr, int c) { return o[rr * kHidden + c] + o[(kDBlock + rr) * kHidden + c]; };
    float v[kHidden / kRowThreads], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < kHidden / kRowThreads; ++i) {
        const int c = threadIdx.x + i * kRowThreads;
        v[i] = resid[r * kHidden + c] + conv_at(at, d, base + 2 * kHidden, r, c);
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

// grid (rows, 32 query heads + 2)
__global__ void __launch_bounds__(32) heads_block_kernel(const Heads h) {
    __shared__ float nrm[kHeadDim];
    const int r = blockIdx.x, u = blockIdx.y, pos = h.ctl->p + r;
    if (u < kQHeads) {
        head_out(h.q + r * kQDim + u * kHeadDim, h.qn, pos, h.freq, nrm, h.qo + r * kQDim + u * kHeadDim);
        return;
    }
    const int kvh = u - kQHeads;
    const size_t at = (static_cast<size_t>(pos & (kDRing - 1)) * kKVHeads + kvh) * kHeadDim;
    const float* s = h.kv + static_cast<size_t>(r) * h.ldkv;
    head_out(s + kvh * kHeadDim, h.kn, pos, h.freq, nrm, h.ring + at);
    uint16_t* v = h.ring + kDRingHalves / 2 + at;
#pragma unroll
    for (int d = threadIdx.x; d < kHeadDim; d += 32) v[d] = half_bits(s[kKVDim + kvh * kHeadDim + d]);
}

// grid (rows, layers * 2)
__global__ void __launch_bounds__(32) heads_context_kernel(const Heads h) {
    __shared__ float nrm[kHeadDim];
    const int r = blockIdx.x, l = blockIdx.y >> 1, kvh = blockIdx.y & 1;
    const int pos = h.base >= 0 ? h.base + r : h.ctl->first + r;
    if (pos < 0 || (h.base < 0 && pos < h.ctl->from)) return;   // committed before
    const size_t at = (static_cast<size_t>(pos & (kDRing - 1)) * kKVHeads + kvh) * kHeadDim;
    const float* s = h.kv + static_cast<size_t>(r) * h.ldkv + l * kDKv;
    uint16_t* ring = h.ring + l * kDRingHalves;
    head_out(s + kvh * kHeadDim, h.kn + l * kHeadDim, pos, h.freq, nrm, ring + at);
    uint16_t* v = ring + kDRingHalves / 2 + at;
#pragma unroll
    for (int d = threadIdx.x; d < kHeadDim; d += 32) v[d] = half_bits(s[kKVDim + kvh * kHeadDim + d]);
}

// ------------------------------------------------------------------------------------------------ attention
__global__ void __launch_bounds__(kDBlock * 32) attend_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ ring,
                                                              const Ctl* __restrict__ ctl, float* __restrict__ part) {
    attend_body(q, ring, ctl, part, blockIdx.x, blockIdx.y);
}
// grid (32 heads, 8 rows), a thread per dim
__global__ void __launch_bounds__(kHeadDim) attend_merge_kernel(const float* __restrict__ part, const Ctl* __restrict__ ctl,
                                                                uint16_t* __restrict__ out) {
    merge_body(part, ctl, out, blockIdx.x, blockIdx.y);
}

// ------------------------------------------------------------------------------------------------ candidates
__device__ __forceinline__ bool before(float v, int i, float w, int j) { return v > w || (v == w && i < j); }

// The kDTop best (ties to the lower id) of the values the block's threads hold, kPer each, id = i0 + tid + i * threads.
template <int kThreads, int kPer>
__device__ void block_top(float (&v)[kPer], const int (&id)[kPer], float* sv, int* si, float* ov, int* oi) {
    const int tid = threadIdx.x, warp = tid >> 5;
    float bv = -INFINITY;
    int bi = 0x7fffffff, at = 0;
    auto scan = [&] {
        bv = -INFINITY, bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < kPer; ++i)
            if (before(v[i], id[i], bv, bi)) bv = v[i], bi = id[i], at = i;
    };
    scan();
    for (int k = 0; k < kDTop; ++k) {
        float wv = bv;
        int wi = bi;
        for (int o = 16; o > 0; o >>= 1) {
            const float x = __shfl_xor_sync(0xffffffffu, wv, o);
            const int j = __shfl_xor_sync(0xffffffffu, wi, o);
            if (before(x, j, wv, wi)) wv = x, wi = j;
        }
        if ((tid & 31) == 0) sv[warp] = wv, si[warp] = wi;
        __syncthreads();
        wv = sv[0], wi = si[0];
#pragma unroll
        for (int w = 1; w < kThreads / 32; ++w)
            if (before(sv[w], si[w], wv, wi)) wv = sv[w], wi = si[w];
        if (tid == 0) ov[k] = wv, oi[k] = wi;
        if (wi == bi) {
            v[at] = -INFINITY;
            scan();
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) top_chunk_kernel(const float* __restrict__ logits, float* __restrict__ cv, int* __restrict__ ci) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int ch = blockIdx.x, r = blockIdx.y;
    constexpr int kPer = kDChunk / 256;
    float v[kPer];
    int id[kPer];
    const float* l = logits + static_cast<size_t>(r) * kDHead;
#pragma unroll
    for (int i = 0; i < kPer; ++i) id[i] = ch * kDChunk + i * 256 + threadIdx.x, v[i] = l[id[i]];
    block_top<256, kPer>(v, id, sv, si, cv + (r * kDChunks + ch) * kDTop, ci + (r * kDChunks + ch) * kDTop);
}
__global__ void __launch_bounds__(256) top_merge_kernel(const float* __restrict__ cv, const int* __restrict__ ci,
                                                        float* __restrict__ val, int* __restrict__ idx) {
    __shared__ float sv[8];
    __shared__ int si[8];
    static_assert(kDChunks * kDTop % 256 == 0);
    constexpr int kPer = kDChunks * kDTop / 256;
    const int r = blockIdx.x;
    float v[kPer];
    int id[kPer];
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int at = r * kDChunks * kDTop + i * 256 + threadIdx.x;
        v[i] = cv[at], id[i] = ci[at];
    }
    block_top<256, kPer>(v, id, sv, si, val + r * kDTop, idx + r * kDTop);
}

// 128 threads: 8 per candidate, 32 of the 256 ranks each
__global__ void __launch_bounds__(128) walk_kernel(const float* __restrict__ val, const int* __restrict__ id,
                                                   const float* __restrict__ g, const uint16_t* __restrict__ A,
                                                   const uint16_t* __restrict__ B, const int* __restrict__ ids,
                                                   const int* __restrict__ pos, Out* __restrict__ out) {
    walk_body(val, id, g, A, B, [&] { return ids[*pos]; }, out);
}

__global__ void stamp_kernel(uint64_t* at) {
    uint64_t t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    *at = t;
}

}  // namespace

void stamp(uint64_t* at, cudaStream_t s) { stamp_kernel<<<1, 1, 0, s>>>(at); }
void tap_rows(const float* x, const int* pos, int rows, int tap, uint16_t* cells, cudaStream_t s, bool chain) {
    if (chain) launch_pdl(tap_kernel, dim3(rows), 448, 0, s, x, pos, tap, cells);
    else tap_kernel<<<rows, 448, 0, s>>>(x, pos, tap, cells);
}
void to_half(const float* x, int rows, uint16_t* y, cudaStream_t s) { to_half_kernel<<<rows, 448, 0, s>>>(x, y); }
void begin(const In* in, const int* ids, const int* pos, const uint16_t* emb, const float* w, Ctl* ctl, float* resid,
           uint16_t* x, cudaStream_t s) {
    begin_kernel<<<kDBlock, kRowThreads, 0, s>>>(in, ids, pos, emb, w, ctl, resid, x);
}
void begin_commit(const In* in, Ctl* ctl, cudaStream_t s) { begin_commit_kernel<<<1, 1, 0, s>>>(in, ctl); }

static int blocks8(const Prod& m) { return (m.n + 63) / 64; }
void prod8(const Prod& a, const Prod* b, int k, const uint16_t* x, int ldx, int rows, cudaStream_t s) {
    P8 p;
    p.a = a;
    p.na = blocks8(a);
    if (b) p.b = *b;
    p.k = k, p.x = x, p.ldx = ldx, p.rows = rows;
    prod8_kernel<To::f32><<<dim3(p.na + (b ? blocks8(*b) : 0), a.splits), 256, 0, s>>>(p);
}
void prod8_taps(const Prod& a, const uint16_t* cells, const Ctl* ctl, cudaStream_t s) {
    P8 p;
    p.a = a;
    p.na = (a.n + 63) / 64;
    p.a.splits = kDTaps;
    p.k = kHidden, p.npart = r8_nib_bytes(a.n, kHidden), p.spart = r8_scl_bytes(a.n, kHidden);
    p.x = cells, p.ldx = kDTaps * kHidden, p.rows = kDCommit, p.ctl = ctl;
    prod8_kernel<To::f32><<<dim3(p.na, kDTaps), 256, 0, s>>>(p);
}
void prod8_gate(const Prod& a, int k, const uint16_t* x, int ldx, uint16_t* x2, int ldy, cudaStream_t s) {
    P8 p;
    p.a = a;
    p.a.ldy = ldy;
    p.na = blocks8(a);
    p.k = k, p.x = x, p.ldx = ldx, p.rows = kDBlock, p.x2 = x2;
    prod8_kernel<To::gate><<<p.na, 256, 0, s>>>(p);
}

void norm_rows(const float* x, const float* w, int rows, uint16_t* out, cudaStream_t s, int splits) {
    norm_kernel<<<rows, kRowThreads, 0, s>>>(x, splits, w, out);
}
void conv_in(const uint16_t* x, const float* dyn, const float* base, uint16_t* y, cudaStream_t s) {
    conv_in_kernel<<<kDBlock, kRowThreads, 0, s>>>(x, dyn, base, y);
}
void conv_out(const float* o, const float* dyn, const float* base, const float* w, float* resid, uint16_t* x, cudaStream_t s) {
    conv_out_kernel<<<kDBlock, kRowThreads, 0, s>>>(o, dyn, base, w, resid, x);
}
void heads_block(const Heads& h, cudaStream_t s) { heads_block_kernel<<<dim3(kDBlock, kQHeads + kKVHeads), 32, 0, s>>>(h); }
void heads_context(const Heads& h, int rows, cudaStream_t s) {
    heads_context_kernel<<<dim3(rows, h.layers * kKVHeads), 32, 0, s>>>(h);
}
void attend(const uint16_t* q, const uint16_t* ring, const Ctl* ctl, float* part, cudaStream_t s) {
    attend_kernel<<<dim3(kDSplits, kKVHeads), kDBlock * 32, 0, s>>>(q, ring, ctl, part);
}
void attend_merge(const float* part, const Ctl* ctl, uint16_t* out, cudaStream_t s) {
    attend_merge_kernel<<<dim3(kQHeads, kDBlock), kHeadDim, 0, s>>>(part, ctl, out);
}
void top_chunks(const float* logits, float* cv, int* ci, cudaStream_t s, int rows) {
    top_chunk_kernel<<<dim3(kDChunks, rows), 256, 0, s>>>(logits, cv, ci);
}
void top_merge(const float* cv, const int* ci, float* val, int* id, cudaStream_t s, int rows) {
    top_merge_kernel<<<rows, 256, 0, s>>>(cv, ci, val, id);
}
void walk(const float* val, const int* id, const float* g, const uint16_t* A, const uint16_t* B, const int* ids,
          const int* pos, Out* out, cudaStream_t s) {
    walk_kernel<<<1, 128, 0, s>>>(val, id, g, A, B, ids, pos, out);
}

}  // namespace fp4::nh::df
