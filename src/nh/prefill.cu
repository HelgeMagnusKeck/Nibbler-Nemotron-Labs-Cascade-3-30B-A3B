// prefill.cu - the prompt path's kernels besides products and attention (prefill.h). The Mamba scan keeps the decode
// kernel's state update (the same fmaf chain) with its inputs staged in shared memory a tile ahead, so the row-by-row
// recurrence never waits on memory; the convolution is an FIR filter, parallel over rows. Router and top-6 follow moe_select's rules (ties to the lower index, weights normalised times 2.5).
#include "src/nh/prefill.h"

#include <cuda_bf16.h>

#include <cfloat>
#include <cmath>

namespace fp4::nh {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float softplus(float v) { return v > 20.0f ? v : log1pf(expf(v)); }
// zx (the in_proj output) is fp32, or fp16 in the FP8 form (half the bytes for conv, scan and gated norm)
__device__ __forceinline__ float ldf(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ float ldf(const __half* p, size_t i) { return __half2float(p[i]); }

// The table is mapped host memory, read over PCIe: 16 bytes a thread (8 values, 336 threads a row). With 2 bytes a
// thread a 16K read spent 45 ms here (~2 GB/s against PCIe's 11.8).
constexpr int kEmbedThreads = kHidden / 8;
__global__ void __launch_bounds__(kEmbedThreads) embed_rows_kernel(const uint16_t* __restrict__ table,
                                                                   const int* __restrict__ ids, int p0,
                                                                   float* __restrict__ x) {
    const int id = ids[p0 + blockIdx.x];
    const uint4 v = reinterpret_cast<const uint4*>(table + static_cast<size_t>(id) * kHidden)[threadIdx.x];
    float4* xr = reinterpret_cast<float4*>(x + static_cast<size_t>(blockIdx.x) * kHidden) + 2 * threadIdx.x;
    xr[0] = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16),
                        __uint_as_float(v.y & 0xffff0000u));
    xr[1] = make_float4(__uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u), __uint_as_float(v.w << 16),
                        __uint_as_float(v.w & 0xffff0000u));
}

__global__ void rmsnorm_rows_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y32,
                                    __half* __restrict__ y16) {
    const float* xr = x + static_cast<size_t>(blockIdx.x) * kHidden;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) ss += xr[i] * xr[i];
    __shared__ float red[32];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) red[0] = rsqrtf(v / kHidden + kEps);
    }
    __syncthreads();
    const float inv = red[0];
    const size_t o = static_cast<size_t>(blockIdx.x) * kHidden;
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
        const float v = xr[i] * inv * w[i];
        if (y32) y32[o + i] = v;
        y16[o + i] = __float2half_rn(v);
    }
}

// rmsnorm_rows_kernel's sum in its order (896 threads, so inv is the same bits), then a warp per group of 128 inputs
// rounds its values to fp16 as rmsnorm_rows writes them and quantises those as gemm_quant_x8 does (|x| < 2^e ->
// e4m3(x * 2^(5-e)), scale 2^(e-5)): the same q and sx bytes, without writing and reading the fp16 rows.
__device__ __forceinline__ uint16_t f8x2(float lo, float hi) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}
__global__ void __launch_bounds__(896) rmsnorm_rows_q8_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                              float* __restrict__ y32, __half* __restrict__ y16,
                                                              uint8_t* __restrict__ q, float* __restrict__ sx) {
    constexpr int kGroups = kHidden / 128;
    static_assert(kGroups * 128 == kHidden && kGroups * 32 <= 896);
    const float* xr = x + static_cast<size_t>(blockIdx.x) * kHidden;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) ss += xr[i] * xr[i];
    __shared__ float red[32];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) red[0] = rsqrtf(v / kHidden + kEps);
    }
    __syncthreads();
    const float inv = red[0];
    const size_t o = static_cast<size_t>(blockIdx.x) * kHidden;
    if (y32 || y16)
        for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
            const float v = xr[i] * inv * w[i];
            if (y32) y32[o + i] = v;
            if (y16) y16[o + i] = __float2half_rn(v);
        }
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (wp >= kGroups) return;
    const int c = wp * 128 + 4 * lane;
    const float4 xv = *reinterpret_cast<const float4*>(xr + c);
    const float4 wv = *reinterpret_cast<const float4*>(w + c);
    const float f0 = __half2float(__float2half_rn(xv.x * inv * wv.x));
    const float f1 = __half2float(__float2half_rn(xv.y * inv * wv.y));
    const float f2 = __half2float(__float2half_rn(xv.z * inv * wv.z));
    const float f3 = __half2float(__float2half_rn(xv.w * inv * wv.w));
    float m = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    int e = 0;
    if (m > 0.0f) frexpf(m, &e);
    const float up = ldexpf(1.0f, 5 - e);
    if (lane == 0) sx[static_cast<size_t>(blockIdx.x) * kGroups + wp] = m > 0.0f ? ldexpf(1.0f, e - 5) : 0.0f;
    *reinterpret_cast<uint32_t*>(q + o + c) = f8x2(f0 * up, f1 * up) | (static_cast<uint32_t>(f8x2(f2 * up, f3 * up)) << 16);
}

// A warp per row (8 rows a block): rmsnorm_rows_q8_kernel's 896-thread block per row left one row in flight per SM
// (Ada holds 1,536 threads an SM), ~91 GB/s on a 1024-row sub-chunk. Lane l holds float4 l + 32 j of the row, so j is
// the 128-input group whose e4m3 bytes and scale it writes; the values and their rounding are rmsnorm_rows_q8's for
// the same inv.
constexpr int kNormWarps = 8;
__global__ void __launch_bounds__(kNormWarps * 32) rmsnorm_q8w_kernel(const float* __restrict__ x,
                                                                    const float* __restrict__ w, int n,
                                                                    uint8_t* __restrict__ q, float* __restrict__ sx,
                                                                    float* __restrict__ inv_out) {
    constexpr int kJ = kHidden / 128;
    const int row = blockIdx.x * kNormWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n) return;
    const float4* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * kHidden);
    float4 v[kJ];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < kJ; ++j) {
        v[j] = xr[j * 32 + lane];
        ss += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
    }
    ss = warp_sum(ss);
    const float inv = rsqrtf(ss / kHidden + kEps);
    if (inv_out && lane == 0) inv_out[row] = inv;
    const float4* wr = reinterpret_cast<const float4*>(w);
    uint8_t* qr = q + static_cast<size_t>(row) * kHidden;
#pragma unroll
    for (int j = 0; j < kJ; ++j) {
        const float4 wv = wr[j * 32 + lane];
        const float f0 = __half2float(__float2half_rn(v[j].x * inv * wv.x));
        const float f1 = __half2float(__float2half_rn(v[j].y * inv * wv.y));
        const float f2 = __half2float(__float2half_rn(v[j].z * inv * wv.z));
        const float f3 = __half2float(__float2half_rn(v[j].w * inv * wv.w));
        float m = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
        int e = 0;
        if (m > 0.0f) frexpf(m, &e);
        const float up = ldexpf(1.0f, 5 - e);
        if (lane == 0) sx[static_cast<size_t>(row) * kJ + j] = m > 0.0f ? ldexpf(1.0f, e - 5) : 0.0f;
        *reinterpret_cast<uint32_t*>(qr + j * 128 + 4 * lane) =
            f8x2(f0 * up, f1 * up) | (static_cast<uint32_t>(f8x2(f2 * up, f3 * up)) << 16);
    }
}

// thread per (4 channels, kConvRun rows): the weights are read once and each input row once (a sliding window), with
// 8- or 16-byte loads and float4 stores (2026-12-22: against a thread per (channel, row), the conv of two 16K reads
// 168 / 139 -> 145 / 125 ms, the same outputs bit for bit).
constexpr int kConvRun = 16, kConvThreads = 128;
__device__ __forceinline__ float4 ld4(const float* p, size_t i) { return *reinterpret_cast<const float4*>(p + i); }
__device__ __forceinline__ float4 ld4(const __half* p, size_t i) {
    const uint2 u = *reinterpret_cast<const uint2*>(p + i);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void st4(float* p, size_t i, const float (&o)[4]) {
    *reinterpret_cast<float4*>(p + i) = make_float4(o[0], o[1], o[2], o[3]);
}
__device__ __forceinline__ void st4(__half* p, size_t i, const float (&o)[4]) {
    const __half2 a = __floats2half2_rn(o[0], o[1]), b = __floats2half2_rn(o[2], o[3]);
    *reinterpret_cast<uint2*>(p + i) = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}
// O: the output, fp32 or fp16 (the chunked scan's input, which it would round to fp16 itself)
template <class T, class O>
__global__ void __launch_bounds__(kConvThreads) conv_run_kernel(const float* __restrict__ conv_w, const float* __restrict__ conv_b,
                                                                const T* __restrict__ zx, const float* __restrict__ state,
                                                                O* __restrict__ xbc, int n) {
    const int ch = 4 * (blockIdx.x * kConvThreads + threadIdx.x), t0 = blockIdx.y * kConvRun, t1 = min(t0 + kConvRun, n);
    if (ch >= kMConv) return;
    float w[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 v = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch + c) * 4);
        w[c][0] = v.x, w[c][1] = v.y, w[c][2] = v.z, w[c][3] = v.w;
    }
    const float4 bv = *reinterpret_cast<const float4*>(conv_b + ch);
    const float b[4] = {bv.x, bv.y, bv.z, bv.w};
    float win[3][4];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int tt = t0 - 3 + j;
        if (tt >= 0) {
            const float4 v = ld4(zx, static_cast<size_t>(tt) * kMInProj + kMInner + ch);
            win[j][0] = v.x, win[j][1] = v.y, win[j][2] = v.z, win[j][3] = v.w;
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) win[j][c] = state[static_cast<size_t>(ch + c) * 3 + (tt + 3)];
        }
    }
#pragma unroll 4
    for (int t = t0; t < t1; ++t) {
        const float4 v = ld4(zx, static_cast<size_t>(t) * kMInProj + kMInner + ch);
        const float cur[4] = {v.x, v.y, v.z, v.w};
        float o[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float s0 = win[0][c], s1 = win[1][c], s2 = win[2][c];
            const float y = b[c] + w[c][0] * s0 + w[c][1] * s1 + w[c][2] * s2 + w[c][3] * cur[c];
            o[c] = silu(y);
            win[0][c] = s1, win[1][c] = s2, win[2][c] = cur[c];
        }
        st4(xbc, static_cast<size_t>(t) * kMConv + ch, o);
    }
}

template <class T>
__global__ void conv_state_kernel(const T* __restrict__ zx, int n, float* __restrict__ state) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= kMConv) return;
    float* st = state + static_cast<size_t>(ch) * 3;
    const float old[3] = {st[0], st[1], st[2]};
    float nw[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int tt = n - 3 + j;
        nw[j] = tt >= 0 ? ldf(zx, static_cast<size_t>(tt) * kMInProj + kMInner + ch) : old[tt + 3];
    }
    st[0] = nw[0]; st[1] = nw[1]; st[2] = nw[2];
}

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp4(void* dst, const void* src) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(d), "l"(src));
}

// The scan: a block per head (128 threads); thread (dim tid / 2, half q = tid % 2) holds the 64 states 4 (q + 2k) + c,
// k < 16, c < 4, so the two threads of a dim read neighbouring float4s of a row's B and C and the warp's lanes read
// two addresses (broadcasts). B, C, the head's x and dt are staged in shared memory 16 rows at a time with cp.async,
// one tile ahead: the recurrence then never waits on a global load (lab/hw/scan.cu, 2026-12-22: 0.44 us a row
// against 1.47 for a warp per head and 8 dims with a warp sum per dim; 1-8 rows no slower). The state update is the
// decode kernel's fmaf chain, bit for bit; y sums the states in another order.
// dt: row t's 64 values at dt + t * ldt (fp32 also when z and xBC are fp16: its rounding moves every decay).
constexpr int kScanRows = 16, kScanThreads = 128;
__global__ void __launch_bounds__(kScanThreads) scan_rows_kernel(const float* __restrict__ a, const float* __restrict__ d,
                                                                 const float* __restrict__ dt_bias,
                                                                 const float* __restrict__ dtp, int ldt, float* __restrict__ xbc,
                                                                 int n, float* __restrict__ ssm) {
    constexpr int T = kScanRows, K = 16;
    __shared__ __align__(16) float sB[2][T][kMState];
    __shared__ __align__(16) float sC[2][T][kMState];
    __shared__ __align__(16) float sX[2][T][kMHeadDim];
    __shared__ float sDt[2][T], sDa[2][T];
    const int h = blockIdx.x, g = h / (kMHeads / kMGroups);
    const int tid = threadIdx.x, dim = tid >> 1, q = tid & 1;
    const float ah = a[h], dh = d[h], db = dt_bias[h];
    float4* sp = reinterpret_cast<float4*>(ssm + (static_cast<size_t>(h) * kMHeadDim + dim) * kMState);
    float4 s[K];
#pragma unroll
    for (int k = 0; k < K; ++k) s[k] = sp[q + 2 * k];
    const int ntiles = (n + T - 1) / T;
    auto stage = [&](int tile) {
        const int b = tile & 1, t0 = tile * T, rows = min(T, n - t0);
        constexpr int per = 32 + 32 + kMHeadDim / 4;   // 16-byte pieces a row: B, C, x
        for (int i = tid; i < rows * per; i += kScanThreads) {
            const int r = i / per, j = i % per;
            const float* xr = xbc + static_cast<size_t>(t0 + r) * kMConv;
            if (j < 32) cp16(&sB[b][r][4 * j], xr + kMInner + g * kMState + 4 * j);
            else if (j < 64) cp16(&sC[b][r][4 * (j - 32)], xr + kMInner + kMGroups * kMState + g * kMState + 4 * (j - 32));
            else cp16(&sX[b][r][4 * (j - 64)], xr + h * kMHeadDim + 4 * (j - 64));
        }
        if (tid < rows) cp4(&sDt[b][tid], dtp + static_cast<size_t>(t0 + tid) * ldt + h);
    };
    if (ntiles > 0) stage(0);
    asm volatile("cp.async.commit_group;");
    for (int tile = 0; tile < ntiles; ++tile) {
        if (tile + 1 < ntiles) stage(tile + 1);
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();
        const int b = tile & 1, t0 = tile * T, rows = min(T, n - t0);
        if (tid < rows) {
            const float dt = softplus(sDt[b][tid] + db);
            sDt[b][tid] = dt;
            sDa[b][tid] = expf(dt * ah);
        }
        __syncthreads();
#pragma unroll 4
        for (int r = 0; r < rows; ++r) {
            const float dt = sDt[b][r], da = sDa[b][r], x = sX[b][r][dim], dx = dt * x;
            const float4* B4 = reinterpret_cast<const float4*>(sB[b][r]);
            const float4* C4 = reinterpret_cast<const float4*>(sC[b][r]);
            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const float4 b4 = B4[q + 2 * k], c4 = C4[q + 2 * k];
                s[k].x = fmaf(s[k].x, da, dx * b4.x);
                s[k].y = fmaf(s[k].y, da, dx * b4.y);
                s[k].z = fmaf(s[k].z, da, dx * b4.z);
                s[k].w = fmaf(s[k].w, da, dx * b4.w);
                y0 = fmaf(s[k].x, c4.x, y0);
                y1 = fmaf(s[k].y, c4.y, y1);
                y2 = fmaf(s[k].z, c4.z, y2);
                y3 = fmaf(s[k].w, c4.w, y3);
            }
            float y = (y0 + y1) + (y2 + y3);
            y += __shfl_xor_sync(0xffffffffu, y, 1);
            if (q == 0) xbc[static_cast<size_t>(t0 + r) * kMConv + h * kMHeadDim + dim] = y + dh * x;
        }
        __syncthreads();   // the next stage overwrites this tile's buffer
    }
#pragma unroll
    for (int k = 0; k < K; ++k) sp[q + 2 * k] = s[k];
}

// The chunked scan (SSD) for prompt chunks: a block per head (4 warps, warp w the dims 16w..16w+15), 32 rows a chunk.
// Inside a chunk, with a_r = dt_r A and acum_t the sum of a_r from the chunk's start through row t:
//   y_t = sum_{s<=t} e^(acum_t - acum_s) dt_s (C_t . B_s) x_s  +  e^(acum_t) C_t . S  +  D x_t
//   S  <- e^(acum_end) S + sum_s e^(acum_end - acum_s) dt_s x_s B_s^T
// as tensor-core products (mma.sync m16n8k16, FP16 operands, FP32 sums): C B^T (shared by the warps, masked and
// decayed into G), G x, C S^T and the state update. The state S [64 dims][128] stays in the warps' FP32 accumulators;
// C S^T takes it from there as FP16 (times 2^-6 against FP16's range; a low part as well changed the outputs' RMS
// error by 2 %, 3.31 -> 3.37e-4, and cost 70 of 290 us). B, C and x enter as FP16, staged from the FP32 conv output,
// the next chunk's loads in flight while one computes (345 -> 296 us). nh_ssd_tests, 1024 rows: 222 us against 475
// for the row scan. Not bit-equal to the row scan: verify steps' rollback keeps that one. On fp16 xbc (the conv's
// fp16 output) the pieces go to the tiles as they are and y goes back in fp16: 221 against 259 us.
constexpr int kSsdT = 32, kSsdThreads = 128;
constexpr int kSsdRB = kMState + 8, kSsdRX = kMHeadDim + 8, kSsdRG = kSsdT + 8;   // FP16 row strides (+16 bytes)
__device__ __forceinline__ uint32_t ssd_smem(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void ssd_ldsm(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ssd_ldsm_t(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ssd_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ssd_h2(float lo, float hi) {
    const __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ float2 ssd_ld2(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ float2 ssd_ld2(const __half* p) { return __half22float2(*reinterpret_cast<const __half2*>(p)); }
__device__ __forceinline__ void ssd_st2(float* p, float2 v) { *reinterpret_cast<float2*>(p) = v; }
__device__ __forceinline__ void ssd_st2(__half* p, float2 v) { *reinterpret_cast<__half2*>(p) = __float22half2_rn(v); }
__device__ __forceinline__ uint32_t ssd_scale2(uint32_t u, float f) {
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&u));
    return ssd_h2(v.x * f, v.y * f);
}

// T: xbc's type, fp32 (staged as fp16 here) or fp16 (from the conv as it is; y written back in fp16)
template <class T>
__global__ void __launch_bounds__(kSsdThreads, 2) ssd_rows_kernel(const float* __restrict__ a, const float* __restrict__ d,
                                                                   const float* __restrict__ dt_bias,
                                                                   const float* __restrict__ dtp, int ldt,
                                                                   T* __restrict__ xbc, int n, float* __restrict__ ssm) {
    __shared__ __align__(16) __half sC[kSsdT][kSsdRB];
    __shared__ __align__(16) __half sB[kSsdT][kSsdRB];
    __shared__ __align__(16) __half sX[kSsdT][kSsdRX];    // x
    __shared__ __align__(16) __half sXp[kSsdT][kSsdRX];   // x dt e^(acum_end - acum_s)
    __shared__ __align__(16) __half sG[kSsdT][kSsdRG];
    __shared__ float sDt[2][kSsdT], sAc[2][kSsdT];        // by chunk parity: the next chunk's are made early
    const int h = blockIdx.x, g = h / (kMHeads / kMGroups);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, t4 = lane & 3;
    const int mi = lane >> 3, r8 = lane & 7;   // ldmatrix: lane l addresses row l & 7 of matrix l >> 3
    const float ah = a[h], dh = d[h], db = dt_bias[h];
    constexpr float kSs = 0x1p-6f, kSsInv = 0x1p6f;
    constexpr int kE = 16 / static_cast<int>(sizeof(T));   // values in a 16-byte piece
    constexpr int kPB = kMState / kE, kPR = 2 * kPB + kMHeadDim / kE;   // pieces of a row: B, C, x
    constexpr int kPer = kSsdT * kPR / kSsdThreads;   // pieces a thread stages per chunk
    static_assert(kPer * kSsdThreads == kSsdT * kPR);
    // S[j]: states 8j + 2 t4 (+1) of dims 16 warp + gr (c0, c1) and + 8 (c2, c3)
    float S[16][4];
    float* sp = ssm + static_cast<size_t>(h) * kMHeadDim * kMState;
    const int p0 = 16 * warp + gr;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float2 u = *reinterpret_cast<const float2*>(sp + p0 * kMState + 8 * j + 2 * t4);
        const float2 v = *reinterpret_cast<const float2*>(sp + (p0 + 8) * kMState + 8 * j + 2 * t4);
        S[j][0] = u.x, S[j][1] = u.y, S[j][2] = v.x, S[j][3] = v.y;
    }
    // dt and the decays' running sum of the chunk at row c0 (rows past n: dt 0, no decay), by warp 0
    auto decays = [&](int c0, int b) {
        const int rows = min(kSsdT, n - c0);
        float dt = 0.0f;
        if (lane < rows) dt = softplus(dtp[static_cast<size_t>(c0 + lane) * ldt + h] + db);
        float ac = dt * ah;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const float v = __shfl_up_sync(0xffffffffu, ac, o);
            if (lane >= o) ac += v;
        }
        sDt[b][lane] = dt;
        sAc[b][lane] = ac;
    };
    // B, C, x of the chunk at row c0 into registers, 16 bytes a piece
    uint4 pf[kPer];
    auto fetch = [&](int c0) {
        const int rows = min(kSsdT, n - c0);
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const int i = tid + k * kSsdThreads, r = i / kPR, j = i % kPR;
            const T* xr = xbc + static_cast<size_t>(c0 + r) * kMConv;
            const T* src = j < kPB ? xr + kMInner + g * kMState + kE * j
                         : j < 2 * kPB ? xr + kMInner + kMGroups * kMState + g * kMState + kE * (j - kPB)
                                       : xr + h * kMHeadDim + kE * (j - 2 * kPB);
            pf[k] = r < rows ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    // ... as FP16 into the tiles, with x' from the chunk's decays
    auto stage = [&](int b) {
        const float aend = sAc[b][kSsdT - 1];
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const int i = tid + k * kSsdThreads, r = i / kPR, j = i % kPR;
            const int jx = j - 2 * kPB;
            if constexpr (sizeof(T) == 4) {
                const float4 v = *reinterpret_cast<const float4*>(&pf[k]);
                const uint2 hv = make_uint2(ssd_h2(v.x, v.y), ssd_h2(v.z, v.w));
                if (j < kPB) *reinterpret_cast<uint2*>(&sB[r][kE * j]) = hv;
                else if (j < 2 * kPB) *reinterpret_cast<uint2*>(&sC[r][kE * (j - kPB)]) = hv;
                else {
                    *reinterpret_cast<uint2*>(&sX[r][kE * jx]) = hv;
                    const float f = sDt[b][r] * expf(aend - sAc[b][r]);
                    *reinterpret_cast<uint2*>(&sXp[r][kE * jx]) = make_uint2(ssd_h2(v.x * f, v.y * f), ssd_h2(v.z * f, v.w * f));
                }
            } else {
                const uint4 v = pf[k];
                if (j < kPB) *reinterpret_cast<uint4*>(&sB[r][kE * j]) = v;
                else if (j < 2 * kPB) *reinterpret_cast<uint4*>(&sC[r][kE * (j - kPB)]) = v;
                else {
                    *reinterpret_cast<uint4*>(&sX[r][kE * jx]) = v;
                    const float f = sDt[b][r] * expf(aend - sAc[b][r]);
                    *reinterpret_cast<uint4*>(&sXp[r][kE * jx]) =
                        make_uint4(ssd_scale2(v.x, f), ssd_scale2(v.y, f), ssd_scale2(v.z, f), ssd_scale2(v.w, f));
                }
            }
        }
    };
    if (n > 0) {
        if (warp == 0) decays(0, 0);
        fetch(0);
        __syncthreads();
        stage(0);
        __syncthreads();
    }
    for (int t0 = 0, cb = 0; t0 < n; t0 += kSsdT, cb ^= 1) {
        const int rows = min(kSsdT, n - t0);
        const bool more = t0 + kSsdT < n;
        if (more) {   // the next chunk's loads fly while this one computes
            fetch(t0 + kSsdT);
            if (warp == 0) decays(t0 + kSsdT, cb ^ 1);
        }
        const float* dts = sDt[cb];
        const float* acs = sAc[cb];
        const float aend = acs[kSsdT - 1];
        // G = (C B^T) masked to s <= t, times e^(acum_t - acum_s) dt_s: warp w the rows 16 (w >> 1).., cols 16 (w & 1)..
        {
            const int mt = warp >> 1, nb = 16 * (warp & 1);
            float cbm[2][4] = {};
#pragma unroll
            for (int kk = 0; kk < kMState / 16; ++kk) {
                uint32_t af[4], bf[4];
                ssd_ldsm(af, ssd_smem(&sC[16 * mt + (mi & 1) * 8 + r8][16 * kk + (mi >> 1) * 8]));
                ssd_ldsm(bf, ssd_smem(&sB[nb + (mi >> 1) * 8 + r8][16 * kk + (mi & 1) * 8]));
                ssd_mma(cbm[0], af, bf[0], bf[1]);
                ssd_mma(cbm[1], af, bf[2], bf[3]);
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                    const int t = 16 * mt + gr + 8 * hr, s = nb + 8 * nt + 2 * t4;
                    const float g0 = s <= t ? cbm[nt][2 * hr] * expf(acs[t] - acs[s]) * dts[s] : 0.0f;
                    const float g1 = s + 1 <= t ? cbm[nt][2 * hr + 1] * expf(acs[t] - acs[s + 1]) * dts[s + 1] : 0.0f;
                    *reinterpret_cast<uint32_t*>(&sG[t][s]) = ssd_h2(g0, g1);
                }
        }
        __syncthreads();
        // y for the warp's dims: G x (K = 32 rows) and C S^T (K = 128 states, S from the accumulators)
        float yi[2][2][4] = {}, ye[2][2][4] = {};
#pragma unroll
        for (int kk = 0; kk < kSsdT / 16; ++kk) {
            uint32_t bf[4];
            ssd_ldsm_t(bf, ssd_smem(&sX[16 * kk + (mi & 1) * 8 + r8][16 * warp + (mi >> 1) * 8]));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                uint32_t af[4];
                ssd_ldsm(af, ssd_smem(&sG[16 * mt + (mi & 1) * 8 + r8][16 * kk + (mi >> 1) * 8]));
                ssd_mma(yi[mt][0], af, bf[0], bf[1]);
                ssd_mma(yi[mt][1], af, bf[2], bf[3]);
            }
        }
#pragma unroll
        for (int kk = 0; kk < kMState / 16; ++kk) {
            uint32_t bh[2][2];   // [dim tile][b0 / b1]
#pragma unroll
            for (int pt = 0; pt < 2; ++pt)
#pragma unroll
                for (int q = 0; q < 2; ++q)
                    bh[pt][q] = ssd_h2(S[2 * kk + q][2 * pt] * kSs, S[2 * kk + q][2 * pt + 1] * kSs);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                uint32_t af[4];
                ssd_ldsm(af, ssd_smem(&sC[16 * mt + (mi & 1) * 8 + r8][16 * kk + (mi >> 1) * 8]));
#pragma unroll
                for (int pt = 0; pt < 2; ++pt) ssd_mma(ye[mt][pt], af, bh[pt][0], bh[pt][1]);
            }
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int t = 16 * mt + gr + 8 * hr;
                if (t >= rows) continue;
                const float et = expf(acs[t]) * kSsInv;
                T* yr = xbc + static_cast<size_t>(t0 + t) * kMConv + h * kMHeadDim;
#pragma unroll
                for (int pt = 0; pt < 2; ++pt) {
                    const int p = 16 * warp + 8 * pt + 2 * t4;
                    const float2 xv = ssd_ld2(yr + p);
                    float2 o;
                    o.x = yi[mt][pt][2 * hr] + et * ye[mt][pt][2 * hr] + dh * xv.x;
                    o.y = yi[mt][pt][2 * hr + 1] + et * ye[mt][pt][2 * hr + 1] + dh * xv.y;
                    ssd_st2(yr + p, o);
                }
            }
        // S <- e^(acum_end) S + x'^T B (M = the warp's 16 dims, N = 128 states, K = 32 rows)
        const float ee = expf(aend);
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) S[j][e] *= ee;
#pragma unroll
        for (int kk = 0; kk < kSsdT / 16; ++kk) {
            uint32_t af[4];
            ssd_ldsm_t(af, ssd_smem(&sXp[16 * kk + (mi >> 1) * 8 + r8][16 * warp + (mi & 1) * 8]));
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                uint32_t bf[4];
                ssd_ldsm_t(bf, ssd_smem(&sB[16 * kk + (mi & 1) * 8 + r8][16 * jj + (mi >> 1) * 8]));
                ssd_mma(S[2 * jj], af, bf[0], bf[1]);
                ssd_mma(S[2 * jj + 1], af, bf[2], bf[3]);
            }
        }
        __syncthreads();   // this chunk's tiles are read
        if (more) {
            stage(cb ^ 1);
            __syncthreads();
        }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        *reinterpret_cast<float2*>(sp + p0 * kMState + 8 * j + 2 * t4) = make_float2(S[j][0], S[j][1]);
        *reinterpret_cast<float2*>(sp + (p0 + 8) * kMState + 8 * j + 2 * t4) = make_float2(S[j][2], S[j][3]);
    }
}

// Verify steps (a few rows): the decode kernel's arithmetic (kernels.cu mamba_ssm_kernel: warp w the dims 8w..8w+7,
// lane the states 4 lane.., y a lane's fmaf chain and then a warp sum) row after row, the state in registers between
// rows. y then equals plain decode's bit for bit; the row scan above sums it in another order, which let a verify step
// choose other than plain decode at a near-tie (nh_spec_tests after the chunked scan moved the trajectory, 2026-12-22).
__global__ void __launch_bounds__(256) scan_rows_exact_kernel(const float* __restrict__ a, const float* __restrict__ d,
                                                              const float* __restrict__ dt_bias, const float* __restrict__ zx,
                                                              float* __restrict__ xbc, int n, float* __restrict__ ssm) {
    const int h = blockIdx.x, g = h / (kMHeads / kMGroups);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float4* st = reinterpret_cast<float4*>(ssm + static_cast<size_t>(h) * kMHeadDim * kMState);
    float4 s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = st[(warp * 8 + i) * (kMState / 4) + lane];
    for (int t = 0; t < n; ++t) {
        const float* zr = zx + static_cast<size_t>(t) * kMInProj;
        float* xr = xbc + static_cast<size_t>(t) * kMConv;
        const float dt = softplus(zr[kMInner + kMConv + h] + dt_bias[h]);
        const float da = expf(dt * a[h]);
        const float4 b4 = reinterpret_cast<const float4*>(xr + kMInner + g * kMState)[lane];
        const float4 c4 = reinterpret_cast<const float4*>(xr + kMInner + kMGroups * kMState + g * kMState)[lane];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int p = warp * 8 + i;
            const float xp = xr[h * kMHeadDim + p];
            const float dx = dt * xp;
            s[i].x = fmaf(s[i].x, da, dx * b4.x);
            s[i].y = fmaf(s[i].y, da, dx * b4.y);
            s[i].z = fmaf(s[i].z, da, dx * b4.z);
            s[i].w = fmaf(s[i].w, da, dx * b4.w);
            const float yp = warp_sum(fmaf(s[i].w, c4.w, fmaf(s[i].z, c4.z, fmaf(s[i].y, c4.y, s[i].x * c4.x))));
            if (lane == 0) xr[h * kMHeadDim + p] = yp + d[h] * xp;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) st[(warp * 8 + i) * (kMState / 4) + lane] = s[i];
}

// block per (norm group, row), 512 threads
template <class Out>
__global__ void __launch_bounds__(512) gated_norm_rows_kernel(const float* __restrict__ zx, const float* __restrict__ xbc,
                                                              const float* __restrict__ w, Out* __restrict__ out) {
    const int t = blockIdx.y, i = blockIdx.x * kMNormGroup + threadIdx.x;
    const float v = xbc[static_cast<size_t>(t) * kMConv + i] * silu(zx[static_cast<size_t>(t) * kMInProj + i]);
    __shared__ float red[16];
    float ss = warp_sum(v * v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float r = threadIdx.x < 16 ? red[threadIdx.x] : 0.0f;
        r = warp_sum(r);
        if (threadIdx.x == 0) red[0] = rsqrtf(r / kMNormGroup + kEps);
    }
    __syncthreads();
    if constexpr (std::is_same_v<Out, __half>) out[static_cast<size_t>(t) * kMInner + i] = __float2half_rn(v * red[0] * w[i]);
    else out[static_cast<size_t>(t) * kMInner + i] = v * red[0] * w[i];
}

// gated_norm_rows_kernel's value and sum in its order, each output rounded to fp16 as it writes them, then quantised
// as gemm_quant_x8 quantises those: a group of 128 inputs is 4 warps of the block (their maxima through shared
// memory), each lane converts its value and lanes 4j collect four bytes.
template <class T, class Y>
__global__ void __launch_bounds__(512) gated_norm_rows_q8_kernel(const T* __restrict__ zx, const Y* __restrict__ xbc,
                                                                 const float* __restrict__ w, uint8_t* __restrict__ q,
                                                                 float* __restrict__ sx) {
    constexpr int kG = kMInner / 128;
    static_assert(kMNormGroup == 512 && kMInner % 128 == 0);
    const int t = blockIdx.y, i = blockIdx.x * kMNormGroup + threadIdx.x, lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const float v = ldf(xbc, static_cast<size_t>(t) * kMConv + i) * silu(ldf(zx, static_cast<size_t>(t) * kMInProj + i));
    __shared__ float red[16];
    __shared__ float gm[16];
    float ss = warp_sum(v * v);
    if (lane == 0) red[wp] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float r = threadIdx.x < 16 ? red[threadIdx.x] : 0.0f;
        r = warp_sum(r);
        if (threadIdx.x == 0) red[0] = rsqrtf(r / kMNormGroup + kEps);
    }
    __syncthreads();
    const float o = __half2float(__float2half_rn(v * red[0] * w[i]));
    float m = fabsf(o);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    if (lane == 0) gm[wp] = m;
    __syncthreads();
    const int g4 = (wp >> 2) << 2;
    m = fmaxf(fmaxf(gm[g4], gm[g4 + 1]), fmaxf(gm[g4 + 2], gm[g4 + 3]));
    int e = 0;
    if (m > 0.0f) frexpf(m, &e);
    const float up = ldexpf(1.0f, 5 - e);
    if ((threadIdx.x & 127) == 0) sx[static_cast<size_t>(t) * kG + (i >> 7)] = m > 0.0f ? ldexpf(1.0f, e - 5) : 0.0f;
    const uint32_t b = f8x2(o * up, 0.0f) & 0xffu;
    const uint32_t b1 = __shfl_down_sync(0xffffffffu, b, 1), b2 = __shfl_down_sync(0xffffffffu, b, 2),
                   b3 = __shfl_down_sync(0xffffffffu, b, 3);
    if ((lane & 3) == 0)
        *reinterpret_cast<uint32_t*>(q + static_cast<size_t>(t) * kMInner + i) = b | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// two floats as a bf16 pair and what rounding left of them as a second pair: x to 16 significant bits (a third
// pair, all 24, changed nothing: the 43.5K rewrite's logits differ as much from the SIMT kernel's either way, KL mean
// 2.6e-4, top-1 100 %; that is the sums' order deciding near ties between experts)
__device__ __forceinline__ void split_bf16(float2 v, uint32_t& hi, uint32_t& lo) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(v.x, v.y);
    const float2 hf = __bfloat1622float2(h);
    const __nv_bfloat162 l = __floats2bfloat162_rn(v.x - hf.x, v.y - hf.y);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}

// The router on the tensor pipe: 64 rows x 128 experts per CTA, a warp 16 rows (the mma's rows) x 16 tiles of 8
// experts; xn split into bf16 high and low parts against the bf16 weights as stored, FP32 sums. With the FP32 SIMT
// kernel below (~1.7 TFLOPS) norm+router took 145 ms of a 16K read, with this 103 (2026-12-22).
// kX: xn computed from the residual x, 1 / rms per row (inv) and the norm weight wn as rmsnorm_rows writes y32.
template <bool kX>
__device__ __forceinline__ float2 router_x2(const float* p, int k, float inv, const float* wn) {
    const float2 v = *reinterpret_cast<const float2*>(p + k);
    if constexpr (!kX) return v;
    const float2 g = *reinterpret_cast<const float2*>(wn + k);
    return make_float2(v.x * inv * g.x, v.y * inv * g.y);
}
template <bool kX>
__global__ void __launch_bounds__(128) router_rows_mma_kernel(const uint16_t* __restrict__ w, const float* __restrict__ xn,
                                                              const float* __restrict__ inv, const float* __restrict__ wn,
                                                              int n, float* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gr = lane >> 2, c = lane & 3;
    const int ra = blockIdx.x * 64 + warp * 16 + gr, rb = ra + 8;
    const float* xa = xn + static_cast<size_t>(min(ra, n - 1)) * kHidden + 2 * c;
    const float* xb = xn + static_cast<size_t>(min(rb, n - 1)) * kHidden + 2 * c;
    const float ia = kX ? inv[min(ra, n - 1)] : 1.0f, ib = kX ? inv[min(rb, n - 1)] : 1.0f;
    const float* wc = kX ? wn + 2 * c : nullptr;
    const uint16_t* wr = w + static_cast<size_t>(gr) * kHidden + 2 * c;
    float acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    for (int k0 = 0; k0 < kHidden; k0 += 16) {
        uint32_t ah[4], al[4];
        split_bf16(router_x2<kX>(xa, k0, ia, wc), ah[0], al[0]);
        split_bf16(router_x2<kX>(xb, k0, ib, wc), ah[1], al[1]);
        split_bf16(router_x2<kX>(xa, k0 + 8, ia, wc), ah[2], al[2]);
        split_bf16(router_x2<kX>(xb, k0 + 8, ib, wc), ah[3], al[3]);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint16_t* we = wr + static_cast<size_t>(8 * j) * kHidden + k0;
            const uint32_t b0 = __ldg(reinterpret_cast<const unsigned int*>(we));
            const uint32_t b1 = __ldg(reinterpret_cast<const unsigned int*>(we + 8));
            mma_bf16(acc[j], ah, b0, b1);
            mma_bf16(acc[j], al, b0, b1);
        }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int e = 8 * j + 2 * c;
        if (ra < n) *reinterpret_cast<float2*>(out + static_cast<size_t>(ra) * kExperts + e) = make_float2(acc[j][0], acc[j][1]);
        if (rb < n) *reinterpret_cast<float2*>(out + static_cast<size_t>(rb) * kExperts + e) = make_float2(acc[j][2], acc[j][3]);
    }
}

// 64 rows x 128 experts per block, 256 threads of 4 rows x 8 experts, K in steps of 32
__global__ void __launch_bounds__(256) router_rows_kernel(const uint16_t* __restrict__ w, const float* __restrict__ xn, int n,
                                                          float* __restrict__ out) {
    __shared__ float xs[32][65];
    __shared__ float ws[32][129];
    const int t0 = blockIdx.x * 64, tid = threadIdx.x, ty = tid / 16, tx = tid % 16;
    float acc[4][8] = {};
    for (int k0 = 0; k0 < kHidden; k0 += 32) {
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * 256, tt = idx / 32, kk = idx % 32;
            xs[kk][tt] = t0 + tt < n ? xn[static_cast<size_t>(t0 + tt) * kHidden + k0 + kk] : 0.0f;
        }
        for (int i = 0; i < 16; ++i) {
            const int idx = tid + i * 256, e = idx / 32, kk = idx % 32;
            ws[kk][e] = __uint_as_float(static_cast<uint32_t>(w[static_cast<size_t>(e) * kHidden + k0 + kk]) << 16);
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < 32; ++kk) {
            float xv[4], wv[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) xv[i] = xs[kk][ty * 4 + i];
#pragma unroll
            for (int j = 0; j < 8; ++j) wv[j] = ws[kk][tx * 8 + j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(xv[i], wv[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i) {
        const int t = t0 + ty * 4 + i;
        if (t < n)
            for (int j = 0; j < 8; ++j) out[static_cast<size_t>(t) * kExperts + tx * 8 + j] = acc[i][j];
    }
}

// warp per row
__global__ void __launch_bounds__(128) topk_rows_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                                        int n, int* __restrict__ ids, float* __restrict__ wts,
                                                        int* __restrict__ counts) {
    const int t = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= n) return;
    float sg[4], c[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = lane + 32 * j;
        sg[j] = 1.0f / (1.0f + expf(-logits[static_cast<size_t>(t) * kExperts + e]));
        c[j] = sg[j] + bias[e];
    }
    int chosen[kTopK];
    float csig[kTopK];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float bv = -FLT_MAX;
        int bi = 1 << 30;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = lane + 32 * j;
            if (c[j] > bv || (c[j] == bv && e < bi)) { bv = c[j]; bi = e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        chosen[k] = bi;
        float mine = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (lane + 32 * j == bi) { mine = sg[j]; c[j] = -FLT_MAX; }
        csig[k] = __shfl_sync(0xffffffffu, mine, bi & 31);
    }
    if (lane == 0) {
        float sum = 0.0f;
        for (int k = 0; k < kTopK; ++k) sum += csig[k];
        const float norm = kRoutedScale / (sum + 1e-20f);
        for (int k = 0; k < kTopK; ++k) {
            ids[t * kTopK + k] = chosen[k];
            wts[t * kTopK + k] = csig[k] * norm;
            atomicAdd(&counts[chosen[k]], 1);
        }
    }
}

// Block per expert: walks the entries (t, k) in order, 512 at a time, and ranks its matches by a block-wide count, so
// an expert's rows are in token order whatever the timing. (Ranks taken by atomics made the result differ run to run:
// an expert split over two batches sent different tokens to each, and combine's per-batch sums rounded differently.)
constexpr int kAssignThreads = 512;
__global__ void __launch_bounds__(kAssignThreads) assign_rows_kernel(const int* __restrict__ ids, int n,
                                                                     const int* __restrict__ offsets,
                                                                     int* __restrict__ gather, int* __restrict__ inv) {
    constexpr int kWarps = kAssignThreads / 32;
    __shared__ int wc[kWarps];
    const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, total = n * kTopK;
    int base = offsets[e];
    for (int i0 = 0; i0 < total; i0 += kAssignThreads) {
        const int i = i0 + tid;
        const bool hit = i < total && ids[i] == e;
        const unsigned b = __ballot_sync(0xffffffffu, hit);
        if (lane == 0) wc[w] = __popc(b);
        __syncthreads();
        int before = 0, all = 0;
#pragma unroll
        for (int j = 0; j < kWarps; ++j) {
            const int v = wc[j];
            before += j < w ? v : 0;
            all += v;
        }
        if (hit) {
            const int c = base + before + __popc(b & ((1u << lane) - 1u));
            gather[c] = i / kTopK;
            inv[i] = c;
        }
        base += all;
        __syncthreads();
    }
}

// A CTA per token row, 4 values a thread; rows with no expert row in [c0, c1) leave at once. (A thread per value and
// 11 CTAs per row before: 180K CTAs per batch for a 16K chunk, most of them empty.) Same sums in the same order: the
// logits stay the same bit for bit. A 16K read: 329 -> 305 ms (2026-12-22); what is left is memory traffic, ~227 GB/s,
// as every batch reads and writes x again for each row it touches.
__device__ __forceinline__ float4 load4(const float* p, int i) { return reinterpret_cast<const float4*>(p)[i]; }
__device__ __forceinline__ float4 load4(const __half* p, int i) {
    const uint2 v = reinterpret_cast<const uint2*>(p)[i];
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
template <class T>
__global__ void __launch_bounds__(224) combine_rows_kernel(float* __restrict__ x, const int* __restrict__ inv,
                                                           const float* __restrict__ wts, const T* __restrict__ out,
                                                           int c0, int c1) {
    const int t = blockIdx.x;
    int cs[kTopK];
    float ws[kTopK];
    bool any = false;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const int c = inv[t * kTopK + k];
        const bool in = c >= c0 && c < c1;
        cs[k] = in ? c - c0 : -1;
        ws[k] = wts[t * kTopK + k];
        any |= in;
    }
    if (!any) return;
    float4* xr = reinterpret_cast<float4*>(x + static_cast<size_t>(t) * kHidden);
    for (int i = threadIdx.x; i < kHidden / 4; i += blockDim.x) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int k = 0; k < kTopK; ++k)
            if (cs[k] >= 0) {
                const float4 o = load4(out + static_cast<size_t>(cs[k]) * kHidden, i);
                acc.x = fmaf(ws[k], o.x, acc.x);
                acc.y = fmaf(ws[k], o.y, acc.y);
                acc.z = fmaf(ws[k], o.z, acc.z);
                acc.w = fmaf(ws[k], o.w, acc.w);
            }
        float4 v = xr[i];
        v.x += acc.x;
        v.y += acc.y;
        v.z += acc.z;
        v.w += acc.w;
        xr[i] = v;
    }
}

__global__ void __launch_bounds__(256) moe_job_rows_kernel(const int* __restrict__ ids, const float* __restrict__ wts,
                                                           int n, const int16_t* __restrict__ gpu_slot,
                                                           const float* __restrict__ xn, int layer, uint32_t* counter,
                                                           MoeJob* job) {
    constexpr int kBlocks = kHidden / 16;
    // 16-byte stores per array: byte stores into mapped memory are one PCIe write each (kernels.cu moe_select)
    for (int i = threadIdx.x; i < n * kBlocks; i += blockDim.x) {
        const int r = i / kBlocks, b = i % kBlocks;
        float v[16];
        const float4* src = reinterpret_cast<const float4*>(xn + static_cast<size_t>(r) * kHidden + 16 * b);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 f = src[q];
            v[4 * q] = f.x; v[4 * q + 1] = f.y; v[4 * q + 2] = f.z; v[4 * q + 3] = f.w;
        }
        float mx = 0.0f;
#pragma unroll
        for (int q = 0; q < 16; ++q) mx = fmaxf(mx, fabsf(v[q]));
        const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
        job->xs[r][b] = mx / 127.0f;
        uint32_t qq[4] = {};
        int sum = 0;
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            const int x = __float2int_rn(v[q] * inv);
            qq[q / 4] |= (static_cast<uint32_t>(x) & 0xFFu) << (8 * (q % 4));
            sum += x;
        }
        *reinterpret_cast<uint4*>(&job->xq[r][16 * b]) = make_uint4(qq[0], qq[1], qq[2], qq[3]);
        job->xc[r][b] = -12 * sum;
    }
    if (threadIdx.x < n) {
        const int r = threadIdx.x;
        int nc = 0;
        for (int k = 0; k < kTopK; ++k) {
            const int e = ids[r * kTopK + k];
            if (gpu_slot[e] < 0) {
                job->ids[r][nc] = e;
                job->w[r][nc] = wts[r * kTopK + k];
                ++nc;
            }
        }
        job->n[r] = nc;
    }
    if (threadIdx.x == 0) {
        job->layer = static_cast<uint32_t>(layer);
        job->rows = static_cast<uint32_t>(n);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t seq = *counter + 1;
        *counter = seq;
        __threadfence_system();
        job->seq = seq;
        __threadfence_system();
    }
}

// One 16-value block per thread: int8 with one scale per 16 as quant_s8 (cpu_moe.cpp) and moe_job_rows write it.
__global__ void quant_rows_mapped_kernel(const __half* __restrict__ xh, int8_t* q, int32_t* c, float* sc) {
    constexpr int kBlocks = kHidden / 16;
    const int t = blockIdx.x, b = threadIdx.x;
    if (b >= kBlocks) return;
    const uint4* src = reinterpret_cast<const uint4*>(xh + static_cast<size_t>(t) * kHidden + 16 * b);
    const uint4 h0 = src[0], h1 = src[1];
    const __half* hv0 = reinterpret_cast<const __half*>(&h0);
    const __half* hv1 = reinterpret_cast<const __half*>(&h1);
    float v[16];
    for (int i = 0; i < 8; ++i) {
        v[i] = __half2float(hv0[i]);
        v[8 + i] = __half2float(hv1[i]);
    }
    float mx = 0.0f;
    for (int i = 0; i < 16; ++i) mx = fmaxf(mx, fabsf(v[i]));
    const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    uint32_t qq[4] = {};
    int sum = 0;
    for (int i = 0; i < 16; ++i) {
        const int x = __float2int_rn(v[i] * inv);
        qq[i / 4] |= (static_cast<uint32_t>(x) & 0xFFu) << (8 * (i % 4));
        sum += x;
    }
    const size_t o = static_cast<size_t>(t) * kHidden + 16 * b;
    *reinterpret_cast<uint4*>(q + o) = make_uint4(qq[0], qq[1], qq[2], qq[3]);
    c[static_cast<size_t>(t) * kBlocks + b] = -12 * sum;
    sc[static_cast<size_t>(t) * kBlocks + b] = mx / 127.0f;
}

__global__ void mask_inv_kernel(int* __restrict__ inv, const int* __restrict__ cmap, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && cmap[i] != 0) inv[i] = -1;
}

__global__ void wait_word_kernel(const uint32_t* word, uint32_t want) {
    const volatile uint32_t* w = word;
    while (*w != want) __nanosleep(256);
    __threadfence_system();
}

__global__ void add_cpu_rows_kernel(float* __restrict__ x, const float* y, const int* __restrict__ cmap) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    bool any = false;
    for (int k = 0; k < kTopK; ++k) any |= cmap[t * kTopK + k] != 0;
    if (any && i < kHidden) x[static_cast<size_t>(t) * kHidden + i] += __ldcv(y + static_cast<size_t>(t) * kHidden + i);
}

__global__ void add_done_rows_kernel(float* __restrict__ x, const MoeDone* done) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kHidden) x[static_cast<size_t>(t) * kHidden + i] += __ldcv(&done->y[t][i]);
}

}  // namespace

void moe_job_rows(const int* ids, const float* wts, int n, const int16_t* gpu_slot, const float* xn, int layer,
                  uint32_t* counter, MoeJob* job, cudaStream_t s) {
    moe_job_rows_kernel<<<1, 256, 0, s>>>(ids, wts, n, gpu_slot, xn, layer, counter, job);
}

void quant_rows_mapped(const __half* xh, int n, int8_t* q, int32_t* c, float* sc, cudaStream_t s) {
    if (n > 0) quant_rows_mapped_kernel<<<n, 192, 0, s>>>(xh, q, c, sc);
}

void mask_inv(int* inv, const int* cmap, int n, cudaStream_t s) {
    if (n > 0) mask_inv_kernel<<<(n * kTopK + 255) / 256, 256, 0, s>>>(inv, cmap, n * kTopK);
}

void wait_word(const uint32_t* word, uint32_t want, cudaStream_t s) { wait_word_kernel<<<1, 1, 0, s>>>(word, want); }

void add_cpu_rows(float* x, const float* y, const int* cmap, int n, cudaStream_t s) {
    if (n > 0) add_cpu_rows_kernel<<<dim3((kHidden + 255) / 256, n), 256, 0, s>>>(x, y, cmap);
}

void add_done_rows(float* x, const MoeDone* done, int n, cudaStream_t s) {
    if (n > 0) add_done_rows_kernel<<<dim3((kHidden + 255) / 256, n), 256, 0, s>>>(x, done);
}

void rmsnorm_rows_q8(const float* x, const float* w, int n, float* y32, __half* y16, uint8_t* q, float* sx,
                     cudaStream_t s) {
    if (n > 0) rmsnorm_rows_q8_kernel<<<n, 896, 0, s>>>(x, w, y32, y16, q, sx);
}

void embed_rows(const uint16_t* table, const int* ids, int p0, int n, float* x, cudaStream_t s) {
    if (n > 0) embed_rows_kernel<<<n, kEmbedThreads, 0, s>>>(table, ids, p0, x);
}

void rmsnorm_rows(const float* x, const float* w, int n, float* y32, __half* y16, cudaStream_t s) {
    if (n > 0) rmsnorm_rows_kernel<<<n, 896, 0, s>>>(x, w, y32, y16);
}

template <class T, class O>
void conv_rows(const MambaW& w, const T* zx, int n, float* conv_state, O* xbc, cudaStream_t s) {
    if (n <= 0) return;
    conv_run_kernel<T, O><<<dim3(kMConv / 4 / kConvThreads, (n + kConvRun - 1) / kConvRun), kConvThreads, 0, s>>>(
        w.conv_w, w.conv_b, zx, conv_state, xbc, n);
    conv_state_kernel<T><<<kMConv / 256, 256, 0, s>>>(zx, n, conv_state);
}
void mamba_conv_rows(const MambaW& w, const float* zx, int n, float* conv_state, float* xbc, cudaStream_t s) {
    conv_rows(w, zx, n, conv_state, xbc, s);
}
void mamba_conv_rows(const MambaW& w, const __half* zx, int n, float* conv_state, float* xbc, cudaStream_t s) {
    conv_rows(w, zx, n, conv_state, xbc, s);
}
void mamba_conv_rows(const MambaW& w, const __half* zx, int n, float* conv_state, __half* xbc, cudaStream_t s) {
    conv_rows(w, zx, n, conv_state, xbc, s);
}

void mamba_scan_rows_dt(const MambaW& w, const float* dt, int ldt, float* xbc, int n, float* ssm_state, cudaStream_t s) {
    if (n > 0) scan_rows_kernel<<<kMHeads, kScanThreads, 0, s>>>(w.a, w.d, w.dt_bias, dt, ldt, xbc, n, ssm_state);
}
void mamba_ssd_rows(const MambaW& w, const float* dt, int ldt, float* xbc, int n, float* ssm_state, cudaStream_t s) {
    if (n > 0) ssd_rows_kernel<float><<<kMHeads, kSsdThreads, 0, s>>>(w.a, w.d, w.dt_bias, dt, ldt, xbc, n, ssm_state);
}
void mamba_ssd_rows(const MambaW& w, const float* dt, int ldt, __half* xbc, int n, float* ssm_state, cudaStream_t s) {
    if (n > 0) ssd_rows_kernel<__half><<<kMHeads, kSsdThreads, 0, s>>>(w.a, w.d, w.dt_bias, dt, ldt, xbc, n, ssm_state);
}
void mamba_scan_rows_exact(const MambaW& w, const float* zx, float* xbc, int n, float* ssm_state, cudaStream_t s) {
    if (n > 0) scan_rows_exact_kernel<<<kMHeads, 256, 0, s>>>(w.a, w.d, w.dt_bias, zx, xbc, n, ssm_state);
}
void mamba_scan_rows(const MambaW& w, const float* zx, float* xbc, int n, float* ssm_state, cudaStream_t s) {
    mamba_scan_rows_dt(w, zx + kMInner + kMConv, kMInProj, xbc, n, ssm_state, s);
}

void gated_norm_rows(const MambaW& w, const float* zx, const float* xbc, int n, __half* y16, cudaStream_t s) {
    if (n > 0) gated_norm_rows_kernel<__half><<<dim3(kMGroups, n), kMNormGroup, 0, s>>>(zx, xbc, w.norm_w, y16);
}

void gated_norm_rows_q8(const MambaW& w, const float* zx, const float* xbc, int n, uint8_t* q, float* sx, cudaStream_t s) {
    if (n > 0) gated_norm_rows_q8_kernel<float, float><<<dim3(kMGroups, n), kMNormGroup, 0, s>>>(zx, xbc, w.norm_w, q, sx);
}
void gated_norm_rows_q8(const MambaW& w, const __half* zx, const float* xbc, int n, uint8_t* q, float* sx, cudaStream_t s) {
    if (n > 0) gated_norm_rows_q8_kernel<__half, float><<<dim3(kMGroups, n), kMNormGroup, 0, s>>>(zx, xbc, w.norm_w, q, sx);
}
void gated_norm_rows_q8(const MambaW& w, const __half* zx, const __half* xbc, int n, uint8_t* q, float* sx, cudaStream_t s) {
    if (n > 0) gated_norm_rows_q8_kernel<__half, __half><<<dim3(kMGroups, n), kMNormGroup, 0, s>>>(zx, xbc, w.norm_w, q, sx);
}
void gated_norm_rows_f32(const MambaW& w, const float* zx, const float* xbc, int n, float* y32, cudaStream_t s) {
    if (n > 0) gated_norm_rows_kernel<float><<<dim3(kMGroups, n), kMNormGroup, 0, s>>>(zx, xbc, w.norm_w, y32);
}

void router_rows(const uint16_t* w, const float* xn, int n, float* logits, cudaStream_t s) {
#ifndef ROUTER_MMA
#define ROUTER_MMA 1
#endif
    if (n > 0 && ROUTER_MMA) router_rows_mma_kernel<false><<<(n + 63) / 64, 128, 0, s>>>(w, xn, nullptr, nullptr, n, logits);
    else if (n > 0) router_rows_kernel<<<(n + 63) / 64, 256, 0, s>>>(w, xn, n, logits);
}

void router_rows_x(const uint16_t* w, const float* x, const float* inv, const float* wn, int n, float* logits,
                   cudaStream_t s) {
    if (n > 0) router_rows_mma_kernel<true><<<(n + 63) / 64, 128, 0, s>>>(w, x, inv, wn, n, logits);
}

void rmsnorm_rows_q8w(const float* x, const float* w, int n, uint8_t* q, float* sx, float* inv, cudaStream_t s) {
    if (n > 0) rmsnorm_q8w_kernel<<<(n + kNormWarps - 1) / kNormWarps, kNormWarps * 32, 0, s>>>(x, w, n, q, sx, inv);
}

void topk_rows(const float* logits, const float* bias, int n, int* ids, float* wts, int* counts, cudaStream_t s) {
    if (n > 0) topk_rows_kernel<<<(n + 3) / 4, 128, 0, s>>>(logits, bias, n, ids, wts, counts);
}

void assign_rows(const int* ids, int n, const int* offsets, int* gather, int* inv, cudaStream_t s) {
    if (n > 0) assign_rows_kernel<<<kExperts, kAssignThreads, 0, s>>>(ids, n, offsets, gather, inv);
}

void combine_rows(float* x, const int* inv, const float* wts, int n, const float* out, int c0, int c1, cudaStream_t s) {
    if (n > 0 && c1 > c0) combine_rows_kernel<float><<<n, 224, 0, s>>>(x, inv, wts, out, c0, c1);
}
void combine_rows(float* x, const int* inv, const float* wts, int n, const __half* out, int c0, int c1, cudaStream_t s) {
    if (n > 0 && c1 > c0) combine_rows_kernel<__half><<<n, 224, 0, s>>>(x, inv, wts, out, c0, c1);
}

}  // namespace fp4::nh
