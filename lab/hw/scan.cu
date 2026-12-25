// scan.cu - lab: how fast can the prompt path's Mamba-2 scan run? The kernel in src/nh/prefill.cu (one warp per head
// and 8 dims, 4 states a lane, a warp sum per dim and row) takes ~1.4 us a row; the recurrence is short, so the time
// goes to waiting on each row's loads. Variant: a block per (head, dims) stages B, C, x and dt for tiles of 16 rows in
// shared memory with cp.async (double-buffered), a thread holds 32 states of one dim (4 threads a dim, 2 shuffles a
// row). Checks the variant against the current kernel on random inputs of the model's shape and prints the times.
// scan_v2 gives a thread D dims x S states, so each B and C value read from shared memory serves D dims (2026-12-22,
// 16K rows): 4 x 16 5.63-6.18 ms, 8 x 16 5.97, against 6.08 for the kept form (64 dims, 64 states): the loads are not
// what bounds it; blocks of 32 dims or 256 threads are slower (6.8-8.6).
// Usage: lab_scan [rows = 1024]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

constexpr int kMHeads = 64, kMHeadDim = 64, kMState = 128, kMGroups = 8;
constexpr int kMInner = kMHeads * kMHeadDim;
constexpr int kMConv = kMInner + 2 * kMGroups * kMState;
constexpr int kMInProj = kMInner + kMConv + kMHeads;

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float softplus(float v) { return v > 20.0f ? v : log1pf(expf(v)); }

// The current kernel (src/nh/prefill.cu scan_rows_kernel), as the baseline.
__global__ void __launch_bounds__(32) scan_v0(const float* __restrict__ a, const float* __restrict__ d,
                                              const float* __restrict__ dt_bias, const float* __restrict__ zx,
                                              float* __restrict__ xbc, int n, float* __restrict__ ssm) {
    const int h = blockIdx.x, pw = blockIdx.y, g = h / (kMHeads / kMGroups), lane = threadIdx.x;
    float4* st = reinterpret_cast<float4*>(ssm + static_cast<size_t>(h) * kMHeadDim * kMState);
    float4 s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = st[(pw * 8 + i) * (kMState / 4) + lane];
    const float ah = a[h], dh = d[h], db = dt_bias[h];
    auto load = [&](int t, float& dtr, float4& b4, float4& c4, float (&xp)[8]) {
        const float* zr = zx + static_cast<size_t>(t) * kMInProj;
        const float* xr = xbc + static_cast<size_t>(t) * kMConv;
        dtr = zr[kMInner + kMConv + h];
        b4 = reinterpret_cast<const float4*>(xr + kMInner + g * kMState)[lane];
        c4 = reinterpret_cast<const float4*>(xr + kMInner + kMGroups * kMState + g * kMState)[lane];
#pragma unroll
        for (int i = 0; i < 8; ++i) xp[i] = xr[h * kMHeadDim + pw * 8 + i];
    };
    float ndtr = 0.0f, nxp[8];
    float4 nb4, nc4;
    if (n > 0) load(0, ndtr, nb4, nc4, nxp);
    for (int t = 0; t < n; ++t) {
        const float dtr = ndtr;
        const float4 b4 = nb4, c4 = nc4;
        float xp[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) xp[i] = nxp[i];
        if (t + 1 < n) load(t + 1, ndtr, nb4, nc4, nxp);
        const float dt = softplus(dtr + db);
        const float da = expf(dt * ah);
        float* yr = xbc + static_cast<size_t>(t) * kMConv + h * kMHeadDim + pw * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float dx = dt * xp[i];
            s[i].x = fmaf(s[i].x, da, dx * b4.x);
            s[i].y = fmaf(s[i].y, da, dx * b4.y);
            s[i].z = fmaf(s[i].z, da, dx * b4.z);
            s[i].w = fmaf(s[i].w, da, dx * b4.w);
            const float yp = warp_sum(fmaf(s[i].w, c4.w, fmaf(s[i].z, c4.z, fmaf(s[i].y, c4.y, s[i].x * c4.x))));
            if (lane == 0) yr[i] = yp + dh * xp[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) st[(pw * 8 + i) * (kMState / 4) + lane] = s[i];
}

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp4(void* dst, const void* src) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

// Block per (head, DPB dims); TPD = 128 / S threads a dim, thread (dim dl = tid / TPD, q = tid % TPD) holds the S
// states 4 (q + TPD k) + c, k < S / 4, c < 4: the threads of a dim read neighbouring float4s of a row's B and C, and
// with S = 128 every lane of a warp reads the same address (a broadcast).
template <int DPB, int T, int S, int U = 1>
__global__ void __launch_bounds__(DPB * (128 / S)) scan_v1(const float* __restrict__ a, const float* __restrict__ d,
                                                           const float* __restrict__ dt_bias, const float* __restrict__ zx,
                                                           float* __restrict__ xbc, int n, float* __restrict__ ssm) {
    constexpr int TPD = kMState / S, NT = DPB * TPD, K = S / 4;
    __shared__ __align__(16) float sB[2][T][kMState];
    __shared__ __align__(16) float sC[2][T][kMState];
    __shared__ __align__(16) float sX[2][T][DPB];
    __shared__ float sDt[2][T], sDa[2][T];
    const int h = blockIdx.x, part = blockIdx.y, g = h / (kMHeads / kMGroups);
    const int tid = threadIdx.x, dl = tid / TPD, q = tid % TPD, dim = part * DPB + dl;
    const float ah = a[h], dh = d[h], db = dt_bias[h];
    float* sp = ssm + (static_cast<size_t>(h) * kMHeadDim + dim) * kMState;
    float4 s[K];
#pragma unroll
    for (int k = 0; k < K; ++k) s[k] = reinterpret_cast<const float4*>(sp)[q + TPD * k];
    const int ntiles = (n + T - 1) / T;
    auto stage = [&](int tile) {
        const int b = tile & 1, t0 = tile * T, rows = min(T, n - t0);
        constexpr int per = 32 + 32 + DPB / 4;   // 16-byte pieces a row
        for (int i = tid; i < rows * per; i += NT) {
            const int r = i / per, j = i % per;
            const float* xr = xbc + static_cast<size_t>(t0 + r) * kMConv;
            if (j < 32) cp16(&sB[b][r][4 * j], xr + kMInner + g * kMState + 4 * j);
            else if (j < 64) cp16(&sC[b][r][4 * (j - 32)], xr + kMInner + kMGroups * kMState + g * kMState + 4 * (j - 32));
            else cp16(&sX[b][r][4 * (j - 64)], xr + h * kMHeadDim + part * DPB + 4 * (j - 64));
        }
        if (tid < rows) cp4(&sDt[b][tid], zx + static_cast<size_t>(t0 + tid) * kMInProj + kMInner + kMConv + h);
    };
    if (ntiles > 0) stage(0);
    cp_commit();
    for (int tile = 0; tile < ntiles; ++tile) {
        if (tile + 1 < ntiles) stage(tile + 1);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        const int b = tile & 1, t0 = tile * T, rows = min(T, n - t0);
        if (tid < rows) {
            const float dt = softplus(sDt[b][tid] + db);
            sDt[b][tid] = dt;
            sDa[b][tid] = expf(dt * ah);
        }
        __syncthreads();
#pragma unroll U
        for (int r = 0; r < rows; ++r) {
            const float dt = sDt[b][r], da = sDa[b][r], x = sX[b][r][dl], dx = dt * x;
            const float4* B4 = reinterpret_cast<const float4*>(sB[b][r]);
            const float4* C4 = reinterpret_cast<const float4*>(sC[b][r]);
            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const float4 b4 = B4[q + TPD * k], c4 = C4[q + TPD * k];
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
#pragma unroll
            for (int o = 1; o < TPD; o <<= 1) y += __shfl_xor_sync(0xffffffffu, y, o);
            if (q == 0) xbc[static_cast<size_t>(t0 + r) * kMConv + h * kMHeadDim + dim] = y + dh * x;
        }
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < K; ++k) reinterpret_cast<float4*>(sp)[q + TPD * k] = s[k];
}

// Block per head (64 dims, 128 threads); a thread holds D dims x S states (D S = 64), TPD = 128 / S threads a dim group:
// each B and C value read from shared memory serves D dims, against 1 in scan_v1. The D partial sums of a row are
// reduced over the TPD threads by halving: each step sends the half a lane does not keep.
template <int D, int S, int U = 4, int DPB = 64>
__global__ void __launch_bounds__(DPB / D * (kMState / S)) scan_v2(const float* __restrict__ a, const float* __restrict__ d,
                                               const float* __restrict__ dt_bias, const float* __restrict__ zx,
                                               float* __restrict__ xbc, int n, float* __restrict__ ssm) {
    constexpr int T = 16, TPD = kMState / S, K = S / 4, NT = DPB / D * TPD;
    static_assert(TPD >= D && TPD <= 32);
    __shared__ __align__(16) float sB[2][T][kMState];
    __shared__ __align__(16) float sC[2][T][kMState];
    __shared__ __align__(16) float sX[2][T][DPB];
    __shared__ float sDt[2][T], sDa[2][T];
    const int h = blockIdx.x, g = h / (kMHeads / kMGroups), part = blockIdx.y;
    const int tid = threadIdx.x, dg = tid / TPD, q = tid % TPD;
    const float ah = a[h], dh = d[h], db = dt_bias[h];
    float4 s[D][K];
#pragma unroll
    for (int j = 0; j < D; ++j)
#pragma unroll
        for (int k = 0; k < K; ++k)
            s[j][k] = reinterpret_cast<const float4*>(ssm + (static_cast<size_t>(h) * kMHeadDim + part * DPB + dg * D + j) * kMState)[q + TPD * k];
    // the dim this lane's reduced sum belongs to, and whether it stores it
    int jo = 0;
    {
        int m = D;
        for (int o = TPD / 2; o > 0 && m > 1; o >>= 1) {
            m >>= 1;
            if (q & o) jo += m;
        }
    }
    const bool store = (q & (TPD / D - 1)) == 0;
    const int ntiles = (n + T - 1) / T;
    auto stage = [&](int tile) {
        const int b = tile & 1, t0 = tile * T, rows = min(T, n - t0);
        constexpr int per = 32 + 32 + DPB / 4;
        for (int i = tid; i < rows * per; i += NT) {
            const int r = i / per, j = i % per;
            const float* xr = xbc + static_cast<size_t>(t0 + r) * kMConv;
            if (j < 32) cp16(&sB[b][r][4 * j], xr + kMInner + g * kMState + 4 * j);
            else if (j < 64) cp16(&sC[b][r][4 * (j - 32)], xr + kMInner + kMGroups * kMState + g * kMState + 4 * (j - 32));
            else cp16(&sX[b][r][4 * (j - 64)], xr + h * kMHeadDim + part * DPB + 4 * (j - 64));
        }
        if (tid < rows) cp4(&sDt[b][tid], zx + static_cast<size_t>(t0 + tid) * kMInProj + kMInner + kMConv + h);
    };
    if (ntiles > 0) stage(0);
    cp_commit();
    for (int tile = 0; tile < ntiles; ++tile) {
        if (tile + 1 < ntiles) stage(tile + 1);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        const int b = tile & 1, t0 = tile * T, rows = min(T, n - t0);
        if (tid < rows) {
            const float dt = softplus(sDt[b][tid] + db);
            sDt[b][tid] = dt;
            sDa[b][tid] = expf(dt * ah);
        }
        __syncthreads();
#pragma unroll U
        for (int r = 0; r < rows; ++r) {
            const float dt = sDt[b][r], da = sDa[b][r];
            float x[D], dx[D], y[D], y2[D];
#pragma unroll
            for (int j = 0; j < D; ++j) x[j] = sX[b][r][dg * D + j], dx[j] = dt * x[j], y[j] = 0.0f, y2[j] = 0.0f;
            const float4* B4 = reinterpret_cast<const float4*>(sB[b][r]);
            const float4* C4 = reinterpret_cast<const float4*>(sC[b][r]);
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const float4 b4 = B4[q + TPD * k], c4 = C4[q + TPD * k];
#pragma unroll
                for (int j = 0; j < D; ++j) {
                    s[j][k].x = fmaf(s[j][k].x, da, dx[j] * b4.x);
                    s[j][k].y = fmaf(s[j][k].y, da, dx[j] * b4.y);
                    s[j][k].z = fmaf(s[j][k].z, da, dx[j] * b4.z);
                    s[j][k].w = fmaf(s[j][k].w, da, dx[j] * b4.w);
                    y[j] = fmaf(s[j][k].z, c4.z, fmaf(s[j][k].x, c4.x, y[j]));
                    y2[j] = fmaf(s[j][k].w, c4.w, fmaf(s[j][k].y, c4.y, y2[j]));
                }
            }
#pragma unroll
            for (int j = 0; j < D; ++j) y[j] += y2[j];
            int m = D;
#pragma unroll
            for (int o = TPD / 2; o > 0; o >>= 1) {
                if (m > 1) {
                    m >>= 1;
                    const bool up = (q & o) != 0;
#pragma unroll
                    for (int i = 0; i < D / 2; ++i)
                        if (i < m) {
                            const float send = up ? y[i] : y[i + m], keep = up ? y[i + m] : y[i];
                            y[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
                        }
                } else {
                    y[0] += __shfl_xor_sync(0xffffffffu, y[0], o);
                }
            }
            float xo = x[0];
#pragma unroll
            for (int j = 1; j < D; ++j) if (jo == j) xo = x[j];
            if (store) xbc[static_cast<size_t>(t0 + r) * kMConv + h * kMHeadDim + part * DPB + dg * D + jo] = y[0] + dh * xo;
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < D; ++j)
#pragma unroll
        for (int k = 0; k < K; ++k)
            reinterpret_cast<float4*>(ssm + (static_cast<size_t>(h) * kMHeadDim + part * DPB + dg * D + j) * kMState)[q + TPD * k] = s[j][k];
}

struct Bufs {
    float *a, *d, *db, *zx, *xbc0, *xbc, *ssm0, *ssm;
};

template <class F>
float time_it(F launch, const Bufs& b, int n, cudaStream_t s) {
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    float best = 1e30f;
    for (int i = 0; i < 12; ++i) {
        CK(cudaMemcpyAsync(b.xbc, b.xbc0, static_cast<size_t>(n) * kMConv * 4, cudaMemcpyDeviceToDevice, s));
        CK(cudaMemcpyAsync(b.ssm, b.ssm0, static_cast<size_t>(kMInner) * kMState * 4, cudaMemcpyDeviceToDevice, s));
        CK(cudaEventRecord(e0, s));
        launch();
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        if (i >= 2 && ms < best) best = ms;
    }
    CK(cudaGetLastError());
    return best;
}

}  // namespace

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 1024;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> a(kMHeads), d(kMHeads), db(kMHeads);
    for (int h = 0; h < kMHeads; ++h) {
        a[h] = -std::exp(nd(rng) * 0.8f);   // -exp(A_log)
        d[h] = 1.0f + 0.3f * nd(rng);
        db[h] = -2.0f + nd(rng);
    }
    std::vector<float> zx(static_cast<size_t>(n) * kMInProj), xbc(static_cast<size_t>(n) * kMConv),
        ssm(static_cast<size_t>(kMInner) * kMState);
    for (auto& v : zx) v = nd(rng);
    for (int t = 0; t < n; ++t)
        for (int i = 0; i < kMConv; ++i) xbc[static_cast<size_t>(t) * kMConv + i] = nd(rng) * (i < kMInner ? 1.0f : 0.5f);
    for (auto& v : ssm) v = nd(rng) * 0.1f;

    Bufs b{};
    auto up = [](float** p, const std::vector<float>& v) {
        CK(cudaMalloc(p, v.size() * 4));
        CK(cudaMemcpy(*p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    };
    up(&b.a, a), up(&b.d, d), up(&b.db, db), up(&b.zx, zx), up(&b.xbc0, xbc), up(&b.xbc, xbc), up(&b.ssm0, ssm),
        up(&b.ssm, ssm);
    cudaStream_t s;
    CK(cudaStreamCreate(&s));

    auto v0 = [&] { scan_v0<<<dim3(kMHeads, kMHeadDim / 8), 32, 0, s>>>(b.a, b.d, b.db, b.zx, b.xbc, n, b.ssm); };
    const float t0 = time_it(v0, b, n, s);
    std::vector<float> y0(xbc.size()), s0(ssm.size());
    CK(cudaMemcpy(y0.data(), b.xbc, y0.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s0.data(), b.ssm, s0.size() * 4, cudaMemcpyDeviceToHost));
    std::printf("rows %d\ncurrent (warp per head x 8 dims)   %7.3f ms  %.2f us a row\n", n, t0, t0 * 1000 / n);

    bool ok = true;
    auto check = [&](const char* name, auto launch) {
        const float t = time_it(launch, b, n, s);
        std::vector<float> y(xbc.size()), st(ssm.size());
        CK(cudaMemcpy(y.data(), b.xbc, y.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(st.data(), b.ssm, st.size() * 4, cudaMemcpyDeviceToHost));
        double ey = 0, ry = 0, es = 0, rs = 0;
        for (int r = 0; r < n; ++r)
            for (int i = 0; i < kMInner; ++i) {
                const size_t k = static_cast<size_t>(r) * kMConv + i;
                ey = std::fmax(ey, std::fabs(y[k] - y0[k]));
                ry = std::fmax(ry, std::fabs(y0[k]));
            }
        for (size_t k = 0; k < st.size(); ++k) es = std::fmax(es, std::fabs(st[k] - s0[k])), rs = std::fmax(rs, std::fabs(s0[k]));
        const bool good = ey <= 1e-4 * ry && es <= 1e-4 * rs;
        ok = ok && good;
        std::printf("%-34s %7.3f ms  %.2f us a row  x%.2f   max |dy| %.2e of %.2e, |dstate| %.2e of %.2e  %s\n", name, t,
                    t * 1000 / n, t0 / t, ey, ry, es, rs, good ? "ok" : "DIFFERS");
    };
#define V(DPB, T, S, U) check("tiled " #DPB " dims, " #T " rows, " #S " states, unroll " #U, [&] { \
        scan_v1<DPB, T, S, U><<<dim3(kMHeads, 64 / DPB), DPB * (128 / S), 0, s>>>(b.a, b.d, b.db, b.zx, b.xbc, n, b.ssm); })
    V(64, 16, 64, 4);
    V(64, 16, 64, 8);
    V(64, 16, 64, 16);
    V(64, 16, 128, 4);
    V(64, 16, 128, 8);
    V(64, 16, 32, 4);
    V(32, 16, 64, 4);
    V(32, 16, 32, 4);
    V(16, 16, 64, 4);
    V(16, 16, 32, 4);
#undef V
#define W(D, S, U, DPB) check("block " #DPB " dims, " #D " dims x " #S " states, u" #U, [&] { \
        scan_v2<D, S, U, DPB><<<dim3(kMHeads, 64 / DPB), DPB / D * (kMState / S), 0, s>>>(b.a, b.d, b.db, b.zx, b.xbc, n, b.ssm); })
    W(4, 16, 4, 64);
    W(8, 8, 4, 64);
    W(4, 8, 4, 64);
    W(2, 16, 4, 64);
    W(2, 16, 4, 32);
    W(4, 16, 4, 32);
    W(4, 8, 4, 32);
    W(8, 16, 4, 64);
#undef W
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
