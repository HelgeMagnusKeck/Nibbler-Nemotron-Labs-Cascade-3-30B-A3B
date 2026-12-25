// step.cu - the kernels of step.h: the one-token step on the RTX Spark N1X as one PDL chain. A product is a warp per
// group of 8 rows (R8, nh.h) that keeps its next weights in flight in registers; the first are asked for before the
// kernel waits for the one before, whose tail and the short stages behind it they fill. Where a stage needs only part of
// the kernel before it, it waits for that part (StepSync) while the rest still streams. Sums run in kernels.cu's order
// (r8_core, warp_sum, rmsnorm), so the outputs are the same bits. What it brought: README "On the N1X".
//
// Measured on the way: a kernel's registers decide how many of its blocks an SM holds, and blocks that wait for a second
// round make a long tail, so fewer weights in flight per warp beat more; code must stay small, an unrolled loop is
// fetched anew by every kernel; the memory stands still for 3-5 us at every full wait.
#include "src/nh/step.h"

#include "src/nh/step.cuh"

namespace fp4::nh {
namespace {

constexpr int kW = 8, kT = 32 * kW;   // warps (row groups) and threads of a block

// A warp's products with row groups of K inputs, `segs` of them one after another (`seg(i)`: the i-th one's Group). The
// weights come in units of 4 steps (a step: 32 lanes x 16 bytes of nibbles); B units per lane are in flight, a piece
// asked for as soon as the one it replaces is used. A unit's scales (8 bytes for 8 rows x 16 inputs, one per 4 lanes and
// step) come as one 256-byte read, 8 bytes a lane, and go to the lanes that need them by shuffles: reads of 64 bytes a
// step cost the memory more. `tail`: what a warp does as soon as its own last weights are asked for.
template <int K, int B, class Seg>
struct Feed {
    static constexpr int kPieces = K / 4, kSteps = (kPieces + 31) / 32, kUnits = (kSteps + 3) / 4, kChunks = K / 16;
    Seg seg;
    int segs, lane;
    uint4 w[B][4];
    uint2 s[B];

    __device__ __forceinline__ Feed(Seg sg, int n, int ln) : seg(sg), segs(n), lane(ln) {}
    __device__ __forceinline__ void start() {
        const Group g = seg(0);
#pragma unroll
        for (int b = 0; b < B; ++b) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (128 * b + 32 * i + lane < kPieces) w[b][i] = ldw16(g.n + 128 * b + 32 * i + lane);
            if (32 * b + lane < kChunks) s[b] = ldw8(g.c + 32 * b + lane);
        }
    }
    // The products of segment k's 8 rows before the global scale, one per 4 lanes; x: its K inputs, times kUp, in shared
    // memory; tiny: some of them are (kTiny).
    template <class Tail>
    __device__ __forceinline__ float run(int k, const float* x, bool tiny, const Tail& tail) {
        float acc[8];
        if (tiny) {
            sums<true>(k, x, acc, tail);
            return warp_sum8(acc, lane);
        }
        sums<false>(k, x, acc, tail);
        return warp_sum8(acc, lane) * kDown;
    }

private:
    template <bool Plain, class Tail>
    __device__ __forceinline__ void sums(int k, const float* x, float (&acc)[8], const Tail& tail) {
        const float4* x4 = reinterpret_cast<const float4*>(x) + lane;
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
        for (int u = 0; u < kUnits; ++u) {
            int v = u + B, kn = k;
            if (v >= kUnits) v -= kUnits, ++kn;
            const bool more = kn < segs;
            Group g{};
            uint2 sn{};
            int left = 0;
            if (more) {
                g = seg(kn);
                g.n += 128 * v + lane;
                left = kPieces - 128 * v - lane;
                if (32 * v + lane < kChunks) sn = ldw8(g.c + 32 * v + lane);
            } else if (v == 0) {
                tail();
            }
            const int here = kPieces - 128 * u - lane;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (128 * u + 32 * i < kPieces) {
                    const uint2 sc = make_uint2(__shfl_sync(0xffffffffu, s[0].x, 8 * i + (lane >> 2)),
                                                __shfl_sync(0xffffffffu, s[0].y, 8 * i + (lane >> 2)));
                    if (32 * i < here) piece<Plain>(w[0][i], sc, x4[128 * u + 32 * i], acc);
                }
#pragma unroll
                for (int b = 0; b + 1 < B; ++b) w[b][i] = w[b + 1][i];
                if (32 * i < left) w[B - 1][i] = ldw16(g.n + 32 * i);
            }
#pragma unroll
            for (int b = 0; b + 1 < B; ++b) s[b] = s[b + 1];
            s[B - 1] = sn;
        }
    }
};
template <int K, int B>
__device__ __forceinline__ auto feed(const Group& g, int lane) {
    auto one = [g](int) { return g; };
    return Feed<K, B, decltype(one)>(one, 1, lane);
}

// K floats of a buffer the step wrote, times kUp, into shared memory (after the wait; no barrier at the end). Returns
// whether one of this thread's is tiny.
template <int K, bool Up = true, int T = kT>
__device__ __forceinline__ bool stage(const float* x, float* sx) {
    constexpr int M = (K / 4 + T - 1) / T;
    float4 v[M];
    const int t = threadIdx.x;
#pragma unroll
    for (int m = 0; m < M; ++m)
        if (t + T * m < K / 4) v[m] = reinterpret_cast<const float4*>(x)[t + T * m];
#pragma unroll
    for (int m = 0; m < M; ++m)
        if (t + T * m < K / 4) reinterpret_cast<float4*>(sx)[t + T * m] = Up ? up(v[m]) : v[m];
    bool tiny = false;
    if (Up)
#pragma unroll
        for (int m = 0; m < M; ++m)
            if (t + T * m < K / 4) tiny |= any_tiny(v[m]);
    return tiny;
}

// The hidden state normalised (and times kUp for a product) in shared memory: rmsnorm_kernel's sums (896 threads of 3
// values, 28 warps, then the warps) by this block's threads. The norm's weights come before the wait. Ends with a barrier;
// returns whether one of the block's values is tiny.
constexpr int kNormPieces = 3;
struct NormW {
    float4 v[kNormPieces];
    __device__ __forceinline__ explicit NormW(const float* w) {
#pragma unroll
        for (int m = 0; m < kNormPieces; ++m)
            if (static_cast<int>(threadIdx.x) + kT * m < kHidden / 4) v[m] = ldf4(w + 4 * (threadIdx.x + kT * m));
    }
};
template <bool Up = true>
__device__ __forceinline__ bool stage_norm(const float* x, const NormW& nw, float* sx, float* red) {
    const int t = threadIdx.x, lane = t & 31;
    stage<kHidden, false>(x, sx);
    __syncthreads();
    if (t < 224) {
        float p[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int i = t + 224 * m;
            const float a = sx[i], b = sx[i + 896], c = sx[i + 1792];
            p[m] = (a * a + b * b) + c * c;
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) p[m] = warp_sum(p[m]);
        if (lane == 0)
#pragma unroll
            for (int m = 0; m < 4; ++m) red[(t >> 5) + 7 * m] = p[m];
    }
    __syncthreads();
    const float inv = rsqrtf(warp_sum(lane < 28 ? red[lane] : 0.0f) / kHidden + kEps);
    float4* s4 = reinterpret_cast<float4*>(sx);
    bool tiny = false;
#pragma unroll
    for (int m = 0; m < kNormPieces; ++m)
        if (t + kT * m < kHidden / 4) {
            const float4 v = s4[t + kT * m];
            const float4 o = make_float4(v.x * inv * nw.v[m].x, v.y * inv * nw.v[m].y, v.z * inv * nw.v[m].z,
                                         v.w * inv * nw.v[m].w);
            s4[t + kT * m] = Up ? up(o) : o;
            tiny |= any_tiny(o);
        }
    return __syncthreads_or(tiny);
}

__global__ void embed_kernel(const uint16_t* __restrict__ table, const int* ids, const int* pos, float* x) {
    pdl_trigger();
    pdl_wait();
    const uint16_t* row = table + static_cast<size_t>(ids[*pos]) * kHidden;
    const uint2 v = ldw8(row + 4 * threadIdx.x);   // 672 threads x 4 values
    reinterpret_cast<float4*>(x)[threadIdx.x] = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
                                                            __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
}

// The rows the state step needs (xBC through the conv, dt) come first, into the token's row of the log and with their
// part count; then z, stored as silu(z): 40 % of the weights, which stream while the state step runs.
constexpr int kZBlocks = kMInner / 8 / kW, kInBlocks = kMInProj / 8 / kW, kXBlocks = kInBlocks - kZBlocks;
__global__ void __launch_bounds__(kT) in_proj_kernel(R8Dev w, const float* norm, MambaW m, const float* x, float* conv_state,
                                                     const float* raw, float* zs, float* log, const StepIn* in, uint32_t* x_done,
                                                     Ahead ah) {
    pdl_trigger();
    __shared__ alignas(16) float sx[kHidden];
    __shared__ float red[28];
    const int lane = threadIdx.x & 31, first = blockIdx.x < kXBlocks;
    const int group = (first ? blockIdx.x + kZBlocks : blockIdx.x - kXBlocks) * kW + (threadIdx.x >> 5);
    const int row = 8 * group + (lane >> 2), ch = row - kMInner;
    const bool holds = (lane & 3) == 0, conv = holds && ch >= 0 && ch < kMConv;
    const NormW nw(norm);
    auto f = feed<kHidden, 1>(group_at<kHidden>(w.nib, w.scl, group), lane);
    f.start();
    float* xbc = const_cast<float*>(log_row(log, in->first + in->pend));
    float4 cw{};
    float cb = 0.0f, s[3] = {};
    float* st = conv_state + static_cast<size_t>(conv ? ch : 0) * 3;
    if (conv) {   // the state is the last token's: another launch of the graph wrote it
        cw = reinterpret_cast<const float4*>(m.conv_w)[ch];
        cb = m.conv_b[ch];
        conv_window(st, raw + ch, in->raw, s);
    }
    pdl_wait();
    const bool tiny = stage_norm(x, nw, sx, red);
    const float v = f.run(0, sx, tiny, Fetch{ah, static_cast<int>(threadIdx.x + kT * blockIdx.x) >> 5, kInBlocks * kW, lane}) * w.gscale;
    if (conv) {
        const float o = cb + cw.x * s[0] + cw.y * s[1] + cw.z * s[2] + cw.w * v;
        st[0] = s[1];
        st[1] = s[2];
        st[2] = v;
        xbc[ch] = silu(o);
    } else if (holds) {
        if (first) xbc[ch] = v;   // dt
        else zs[row] = silu(v);
    }
    if (first) part_done(x_done);
}

// mamba_ssm_kernel: a block per head, warp w the dims 8w .. 8w + 7, a lane 4 states. The state as last stored is loaded
// before the wait and brought up to the last token by the waiting ones.
__global__ void __launch_bounds__(256) ssm_kernel(MambaW m, const float* log, const StepIn* in, float* ssm, float* y,
                                                  const uint32_t* tick, const uint32_t* x_done) {
    pdl_trigger();
    __shared__ Waiting wt;
    const int h = blockIdx.x, g = h / (kMHeads / kMGroups);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float4* st = reinterpret_cast<float4*>(ssm + static_cast<size_t>(h) * kMHeadDim * kMState) + warp * 8 * (kMState / 4) + lane;
    float4 s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = st[i * (kMState / 4)];
    const float a = m.a[h], d = m.d[h], bias = m.dt_bias[h];
    const int n = in->pend;
    const bool store = in->store;
    if (n) {
        stage_waiting(log, in->first, n, h, bias, a, wt);
        replay(wt, n, warp, lane, s);
    }
    wait_part(x_done, tick, kXBlocks);
    const float* xbc = log_row(log, in->first + n);
    float xp[8];
    const float dti = xbc[kMConv + h];
    const float4 b4 = reinterpret_cast<const float4*>(xbc + kMInner + g * kMState)[lane];
    const float4 c4 = reinterpret_cast<const float4*>(xbc + kMInner + kMGroups * kMState + g * kMState)[lane];
    const float4 x0 = reinterpret_cast<const float4*>(xbc + h * kMHeadDim)[2 * warp];
    const float4 x1 = reinterpret_cast<const float4*>(xbc + h * kMHeadDim)[2 * warp + 1];
    xp[0] = x0.x, xp[1] = x0.y, xp[2] = x0.z, xp[3] = x0.w, xp[4] = x1.x, xp[5] = x1.y, xp[6] = x1.z, xp[7] = x1.w;
    const float dt = softplus(dti + bias), da = expf(dt * a);
    float q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 v = advance(s[i], da, dt * xp[i], b4);
        if (store) st[i * (kMState / 4)] = v;
        q[i] = fmaf(v.w, c4.w, fmaf(v.z, c4.z, fmaf(v.y, c4.y, v.x * c4.x)));
    }
    const float yp = warp_sum8(q, lane);
    if ((lane & 3) == 0) y[h * kMHeadDim + 8 * warp + (lane >> 2)] = yp + d * xp[lane >> 2];
    if (h == 0) pdl_wait();   // done only when all of in_proj is
}

// The waiting tokens into the stored states: a block per head and layer.
struct SettleW {
    const float *a[kMambaLayers], *dt_bias[kMambaLayers];
};
__global__ void __launch_bounds__(256) settle_kernel(SettleW m, const float* log, int first, int n, float* ssm) {
    __shared__ Waiting wt;
    const int h = blockIdx.x, l = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float4* st = reinterpret_cast<float4*>(ssm + (static_cast<size_t>(l) * kMHeads + h) * kMHeadDim * kMState) +
                 warp * 8 * (kMState / 4) + lane;
    float4 s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = st[i * (kMState / 4)];
    stage_waiting(log + static_cast<size_t>(l) * kStepLog * kStepLogRow, first, n, h, m.dt_bias[l][h], m.a[l][h], wt);
    replay(wt, n, warp, lane, s);
#pragma unroll
    for (int i = 0; i < 8; ++i) st[i * (kMState / 4)] = s[i];
}

__global__ void __launch_bounds__(256) settle_conv_kernel(const float* raw, int n, float* conv_state) {
    const int ch = blockIdx.x * 256 + threadIdx.x, l = blockIdx.y;
    float* st = conv_state + (static_cast<size_t>(l) * kMConv + ch) * 3;
    float s[3];
    conv_window(st, raw + static_cast<size_t>(l) * kMaxRows * kMConv + ch, n, s);
    st[0] = s[0], st[1] = s[1], st[2] = s[2];
}

// x += W in for 4096 inputs. Gated: in is y silu(z) through the group norm (gated_norm_kernel's sums: a group is 16 warps
// of 32 values), computed here by every block; else the attention's output.
template <bool Gated>
__global__ void __launch_bounds__(kT) out_kernel(R8Dev w, const float* in, const float* gate, const float* norm_w, float* x, Ahead ah) {
    static_assert(kW == kMGroups);
    pdl_trigger();
    __shared__ alignas(16) float sx[kMInner];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, group = blockIdx.x * kW + warp;
    const bool holds = (lane & 3) == 0;
    auto f = feed<kMInner, 2>(group_at<kMInner>(w.nib, w.scl, group), lane);
    f.start();
    float4 nw[4];
    if constexpr (Gated)
#pragma unroll
        for (int m = 0; m < 4; ++m) nw[m] = ldf4(norm_w + kMNormGroup * warp + 4 * (lane + 32 * m));
    pdl_wait();
    float* dst = x + 8 * group + (lane >> 2);
    float old = 0.0f;
    if (holds) old = *dst;
    bool tiny = false;
    if constexpr (Gated) {
        __shared__ float red[kMGroups][16];
        float4 a[4], b[4];
        float4* s4 = reinterpret_cast<float4*>(sx + kMNormGroup * warp) + lane;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            a[m] = reinterpret_cast<const float4*>(in + kMNormGroup * warp)[lane + 32 * m];
            b[m] = reinterpret_cast<const float4*>(gate + kMNormGroup * warp)[lane + 32 * m];
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            a[m] = make_float4(a[m].x * b[m].x, a[m].y * b[m].y, a[m].z * b[m].z, a[m].w * b[m].w);
            s4[32 * m] = a[m];
        }
        __syncthreads();
        float q[8];
#pragma unroll
        for (int h = 0; h < 2; ++h) {   // 16 sums, 8 at a time
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = sx[kMNormGroup * warp + 32 * (8 * h + i) + lane];
                q[i] = v * v;
            }
            const float v = warp_sum8(q, lane);
            if (holds) red[warp][8 * h + (lane >> 2)] = v;
        }
        __syncthreads();
        const float inv = rsqrtf(warp_sum(lane < 16 ? red[warp][lane] : 0.0f) / kMNormGroup + kEps);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float4 o = make_float4(a[m].x * inv * nw[m].x, a[m].y * inv * nw[m].y, a[m].z * inv * nw[m].z,
                                         a[m].w * inv * nw[m].w);
            s4[32 * m] = up(o);
            tiny |= any_tiny(o);
        }
    } else {
        tiny = stage<kMInner>(in, sx);
    }
    tiny = __syncthreads_or(tiny);
    const float v = f.run(0, sx, tiny, Fetch{ah, group, kHidden / 8, lane}) * w.gscale;
    if (holds) *dst = v + old;
}

// W norm(x) for the attention's q, k, v and the head, whose launch also ends the step for StepSync.
__global__ void __launch_bounds__(kT) hidden_kernel(R8Dev w, const float* norm, const float* x, float* y, uint32_t* tick) {
    pdl_trigger();
    __shared__ alignas(16) float sx[kHidden];
    __shared__ float red[28];
    const int lane = threadIdx.x & 31, group = blockIdx.x * kW + (threadIdx.x >> 5);
    const NormW nw(norm);
    auto f = feed<kHidden, 1>(group_at<kHidden>(w.nib, w.scl, group), lane);
    f.start();
    pdl_wait();
    if (tick && blockIdx.x == 0 && threadIdx.x == 0) *tick += 1;
    const bool tiny = stage_norm(x, nw, sx, red);
    const float v = f.run(0, sx, tiny, [] {}) * w.gscale;
    if ((lane & 3) == 0) y[8 * group + (lane >> 2)] = v;
}

constexpr int kRouterIt = kHidden / 4 / 32, kRouterBlocks = kExperts / kW;
constexpr int kShUpBlocks = kSharedInter / 8 / kW, kShDownBlocks = kHidden / 8 / kW;   // 58, 42
constexpr int kExUpBlocks = kInter / 8 / kW;                                          // 29 for each expert
constexpr size_t kExNib = r8_nib_bytes(kInter, kHidden);   // an expert product's scales follow its nibbles; up and down alike
static_assert(kExNib == r8_nib_bytes(kHidden, kInter));

// Blocks 0 .. 15 the router (all its weights in registers before the wait), with their part count: the choice of the
// experts and their products run while the other blocks stream the shared expert's up.
__global__ void __launch_bounds__(kT) moe_start_kernel(const uint16_t* rw, R8Dev su, const float* norm, const float* x,
                                                       float* xn, float* rlog, float* shh, uint32_t* r_done, Ahead ah) {
    pdl_trigger();
    __shared__ alignas(16) float sx[kHidden];
    __shared__ float red[28];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const NormW nw(norm);
    if (blockIdx.x < kRouterBlocks) {
        const int e = blockIdx.x * kW + warp;
        const uint2* wr = reinterpret_cast<const uint2*>(rw + static_cast<size_t>(e) * kHidden) + lane;
        uint2 wv[kRouterIt];
#pragma unroll
        for (int j = 0; j < kRouterIt; ++j) wv[j] = ldw8(wr + 32 * j);
        pdl_wait();
        stage_norm<false>(x, nw, sx, red);
        const float4* x4 = reinterpret_cast<const float4*>(sx);
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < kRouterIt; ++j) {
            const float4 b = x4[lane + 32 * j];
            acc = fmaf(__uint_as_float(wv[j].x << 16), b.x, acc);
            acc = fmaf(__uint_as_float(wv[j].x & 0xffff0000u), b.y, acc);
            acc = fmaf(__uint_as_float(wv[j].y << 16), b.z, acc);
            acc = fmaf(__uint_as_float(wv[j].y & 0xffff0000u), b.w, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) rlog[e] = acc;
        if (blockIdx.x == 0)
#pragma unroll
            for (int m = 0; m < kNormPieces; ++m)
                if (static_cast<int>(threadIdx.x) + kT * m < kHidden / 4)
                    reinterpret_cast<float4*>(xn)[threadIdx.x + kT * m] = x4[threadIdx.x + kT * m];
        part_done(r_done);
        return;
    }
    const int group = (blockIdx.x - kRouterBlocks) * kW + warp;
    auto f = feed<kHidden, 1>(group_at<kHidden>(su.nib, su.scl, group), lane);
    f.start();
    pdl_wait();
    const bool tiny = stage_norm(x, nw, sx, red);
    float v = f.run(0, sx, tiny, Fetch{ah, group, kSharedInter / 8, lane}) * su.gscale;
    v = fmaxf(v, 0.0f);
    if ((lane & 3) == 0) shh[8 * group + (lane >> 2)] = v * v;
}

// Blocks 0 .. 173 the chosen experts' up, 29 for each: every block makes the choice itself from the router's outputs
// (moe_select_kernel's: the 6 largest of sigmoid + bias, ties to the lower index, by rank instead of 6 rounds), block 0
// writes it down for the next kernel and the counters. The others: the shared expert's down, behind all of the start.
__global__ void __launch_bounds__(kT) moe_up_kernel(const float* rlog, const float* bias, const int16_t* gpu_slot,
                                                    ExpertPool ex, const float* xn, R8Dev sd, const float* shh, float* hh,
                                                    float* sho, int layer, MoeSel sel, const uint32_t* tick,
                                                    const uint32_t* r_done, uint32_t* l_done) {
    pdl_trigger();
    __shared__ alignas(16) float sx[kSharedInter];
    const int t = threadIdx.x, lane = t & 31, b = blockIdx.x, k = b / kExUpBlocks;
    if (k >= kTopK) {
        const int group = (b - kTopK * kExUpBlocks) * kW + (t >> 5);
        auto f = feed<kSharedInter, 1>(group_at<kSharedInter>(sd.nib, sd.scl, group), lane);
        f.start();
        pdl_wait();
        const bool tiny = __syncthreads_or(stage<kSharedInter>(shh, sx));
        const float v = f.run(0, sx, tiny, [] {}) * sd.gscale;
        if ((lane & 3) == 0) sho[8 * group + (lane >> 2)] = v;
        return;
    }
    __shared__ alignas(16) float sc[kExperts];
    __shared__ float sg[kExperts];
    __shared__ int ssl[kExperts], chosen[kTopK];
    const int group = (b % kExUpBlocks) * kW + (t >> 5);
    float bi = 0.0f;
    if (t < kExperts) {
        bi = bias[t];
        ssl[t] = gpu_slot[t];
    }
    wait_part(r_done, tick, kRouterBlocks);
    float c = 0.0f;
    if (t < kExperts) {
        const float s = 1.0f / (1.0f + expf(-rlog[t]));
        c = s + bi;
        sg[t] = s;
        sc[t] = c;
    }
    const bool tiny = __syncthreads_or(stage<kHidden>(xn, sx));
    if (t < kExperts) {
        int rank = 0;
#pragma unroll 8
        for (int j = 0; j < kExperts; j += 4) {
            const float4 o = *reinterpret_cast<const float4*>(sc + j);
            rank += (o.x > c || (o.x == c && j < t)) + (o.y > c || (o.y == c && j + 1 < t)) +
                    (o.z > c || (o.z == c && j + 2 < t)) + (o.w > c || (o.w == c && j + 3 < t));
        }
        if (rank < kTopK) chosen[rank] = t;
    }
    __syncthreads();
    const int slot = ssl[chosen[k]];
    const uint8_t* e = ex.base + static_cast<size_t>(slot) * ex.stride;
    auto f = feed<kHidden, 1>(group_at<kHidden>(e, e + kExNib, group), lane);
    f.start();
    const float gs = ex.up[slot].gscale;
    if (b == 0) {
        if (t == 0) {
            float sum = 0.0f;
            for (int i = 0; i < kTopK; ++i) sum += sg[chosen[i]];
            const float norm = kRoutedScale / (sum + 1e-20f);
            for (int i = 0; i < kTopK; ++i) {
                sel.gpu_list[i] = ssl[chosen[i]];
                sel.gpu_w[i] = sg[chosen[i]] * norm;
            }
            __threadfence();
            atomicAdd(l_done, 1u);
            *sel.gpu_n = kTopK;
            if (sel.gpu_n_hist) atomicAdd(sel.gpu_n_hist + kTopK, 1u);
        }
        if (t < kTopK) {
            if (sel.route_counts) atomicAdd(sel.route_counts + layer * kExperts + chosen[t], 1u);
            if (sel.route_last) sel.route_last[layer * kTopK + t] = static_cast<uint8_t>(chosen[t]);
            if (sel.route_trace)
                sel.route_trace[(static_cast<size_t>(*sel.pos % sel.trace_cap) * kMoeLayers + layer) * kTopK + t] =
                    static_cast<uint8_t>(chosen[t]);
        }
    }
    float v = f.run(0, sx, tiny, [] {}) * gs;
    v = fmaxf(v, 0.0f);
    if ((lane & 3) == 0) hh[k * kInter + 8 * group + (lane >> 2)] = v * v;
}

// The experts' down and moe_combine_kernel's sum: a warp computes its 8 rows of all 6 experts one after another (their
// first weights asked for as soon as the choice is made) and adds shared + weighted experts to the hidden state.
constexpr int kDownW = 7;   // 48 blocks: one for each SM
__global__ void __launch_bounds__(32 * kDownW) moe_down_kernel(ExpertPool ex, const int* list, const float* wt, const float* hh,
                                                               const float* sho, float* x, const uint32_t* tick,
                                                               const uint32_t* l_done, Ahead ah) {
    pdl_trigger();
    __shared__ alignas(16) float sx[kTopK * kInter];
    __shared__ int slot[kTopK];
    __shared__ float gw[kTopK], gs[kTopK];
    const int t = threadIdx.x, lane = t & 31, group = blockIdx.x * kDownW + (t >> 5);
    const bool holds = (lane & 3) == 0;
    wait_part(l_done, tick, 1);
    if (t < kTopK) {
        const int s = list[t];
        slot[t] = s;
        gw[t] = wt[t];
        gs[t] = ex.down[s].gscale;
    }
    __syncthreads();
    const int* sl = slot;
    auto at = [=](int k) {
        const uint8_t* e = ex.base + static_cast<size_t>(sl[k]) * ex.stride + kExpertUpBytes;
        return group_at<kInter>(e, e + kExNib, group);
    };
    Feed<kInter, 2, decltype(at)> f(at, kTopK, lane);
    f.start();
    pdl_wait();
    float* dst = x + 8 * group + (lane >> 2);
    float old = 0.0f, v = 0.0f;
    if (holds) {
        old = *dst;
        v = sho[8 * group + (lane >> 2)] + 0.0f;
    }
    const bool tiny = __syncthreads_or(stage<kTopK * kInter, true, 32 * kDownW>(hh, sx));
    for (int k = 0; k < kTopK; ++k) {
        const float e = f.run(k, sx + k * kInter, tiny, Fetch{ah, group, kHidden / 8, lane}) * gs[k];
        v += gw[k] * e;
    }
    if (holds) *dst = old + v;
}

R8Dev dev(const R8& w) { return {w.nib, w.scl, w.gscale}; }

}  // namespace

Ahead step_ahead(const R8& w) {
    const int unit = w.k == kMInner ? 2 : 1;   // out_kernel asks for two units itself
    // of in_proj and the head only the blocks that fit on the GPU at once
    return {w.nib, w.scl, w.k, unit, w.n / 8 > 1536 ? 1536 : w.n / 8};
}
void step_embed(const uint16_t* table, const int* ids, const int* pos, float* x, cudaStream_t s) {
    launch_pdl(embed_kernel, dim3(1), kHidden / 4, 0, s, table, ids, pos, x);
}
void step_in_proj(const R8& w, const float* norm, const MambaW& m, const float* x, float* conv_state, const float* raw,
                  float* zs, float* log, const StepIn* in, const StepSync& sync, int layer, const Ahead& next, cudaStream_t s) {
    launch_pdl(in_proj_kernel, dim3(kInBlocks), kT, 0, s, dev(w), norm, m, x, conv_state, raw, zs, log, in, sync.x_done + layer, next);
}
void step_ssm(const MambaW& m, const float* log, const StepIn* in, float* ssm_state, float* y, const StepSync& sync, int layer,
              cudaStream_t s) {
    launch_pdl(ssm_kernel, dim3(kMHeads), 256, 0, s, m, log, in, ssm_state, y, sync.tick, sync.x_done + layer);
}
void step_settle(const MambaW* m, const float* log, const float* raw, const StepIn& in, float* conv_state, float* ssm_state,
                 cudaStream_t s) {
    if (in.raw > 0) settle_conv_kernel<<<dim3(kMConv / 256, kMambaLayers), 256, 0, s>>>(raw, in.raw, conv_state);
    if (in.pend == 0) return;
    SettleW w;
    for (int l = 0; l < kMambaLayers; ++l) w.a[l] = m[l].a, w.dt_bias[l] = m[l].dt_bias;
    settle_kernel<<<dim3(kMHeads, kMambaLayers), 256, 0, s>>>(w, log, in.first, in.pend, ssm_state);
}
void step_out_proj(const R8& w, const MambaW& m, const float* y, const float* zs, float* x, const Ahead& next,
                   cudaStream_t s) {
    launch_pdl(out_kernel<true>, dim3(kHidden / 8 / kW), kT, 0, s, dev(w), y, zs, m.norm_w, x, next);
}
void step_qkv(const R8& w, const float* norm, const float* x, float* qkv, cudaStream_t s) {
    launch_pdl(hidden_kernel, dim3(kQKV / 8 / kW), kT, 0, s, dev(w), norm, x, qkv, nullptr);
}
void step_o_proj(const R8& w, const float* in, float* x, const Ahead& next, cudaStream_t s) {
    launch_pdl(out_kernel<false>, dim3(kHidden / 8 / kW), kT, 0, s, dev(w), in, nullptr, nullptr, x, next);
}
void step_moe_start(const uint16_t* router, const R8& sh_up, const float* norm, const float* x, float* xn, float* rlog,
                    float* shh, const StepSync& sync, int layer, const Ahead& next, cudaStream_t s) {
    launch_pdl(moe_start_kernel, dim3(kRouterBlocks + kShUpBlocks), kT, 0, s, router, dev(sh_up), norm, x, xn, rlog, shh,
               sync.r_done + layer, next);
}
void step_moe_up(const float* rlog, const float* bias, const int16_t* gpu_slot, const ExpertPool& ex, const float* xn,
                 const R8& sh_down, const float* shh, float* hh, float* sho, const MoeSel& sel, const StepSync& sync, int layer,
                 cudaStream_t s) {
    launch_pdl(moe_up_kernel, dim3(kTopK * kExUpBlocks + kShDownBlocks), kT, 0, s, rlog, bias, gpu_slot, ex, xn, dev(sh_down), shh,
               hh, sho, layer, sel, sync.tick, sync.r_done + layer, sync.l_done + layer);
}
void step_moe_down(const ExpertPool& ex, const float* hh, const float* sho, const MoeSel& sel, float* x, const StepSync& sync,
                   int layer, const Ahead& next, cudaStream_t s) {
    launch_pdl(moe_down_kernel, dim3(kHidden / 8 / kDownW), 32 * kDownW, 0, s, ex, sel.gpu_list, sel.gpu_w, hh, sho, x, sync.tick,
               sync.l_done + layer, next);
}
void step_head(const R8& w, const float* norm, const float* x, float* logits, const StepSync& sync, cudaStream_t s) {
    launch_pdl(hidden_kernel, dim3(kVocab / 8 / kW), kT, 0, s, dev(w), norm, x, logits, sync.tick);
}

}  // namespace fp4::nh
