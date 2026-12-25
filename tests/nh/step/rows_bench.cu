// rows_bench.cu - nh_rows_bench: rows.cu's kernels alone on made-up weights from memory, one after another: us a launch
// and GB/s by rows. nh_rows_bench [rows,rows,..] [launches] [loose]; no model needed, a few seconds. `loose` launches
// them outside a graph, for ncu.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "src/nh/nh.h"
#include "src/nh/rows.h"

using namespace fp4::nh;

bool read_bound(size_t bytes, int runs, double& best, double& median);   // read_bound.cu

namespace {

__global__ void fill_kernel(uint32_t* p, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        p[i] = (static_cast<uint32_t>(i) * 2654435761u ^ static_cast<uint32_t>(i >> 7) * 40503u) & 0x7f7f7f7fu;
}
// The counts a kernel waits for and does not reach itself (bits of `have`) as if done, the others at zero.
__global__ void words_kernel(uint32_t* mem, uint32_t have) {
    for (int i = 0; i < kRowSyncWords; ++i) mem[i] = i >= kRowWords && (have >> (i % kRowWords) & 1) ? 1024u : 0u;
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("%s: %s\n", what, cudaGetErrorString(e)), std::exit(1);
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> rows;
    for (const char* p = argc > 1 ? argv[1] : "2,4,8"; *p; p += std::strcspn(p, ","), p += *p == ',') rows.push_back(std::atoi(p));
    const int launches = argc > 2 ? std::atoi(argv[2]) : 40;
    const bool loose = argc > 3 && std::strcmp(argv[3], "loose") == 0;
    const bool model = argc > 3 && std::strcmp(argv[3], "model") == 0;   // the experts as the model has them: 2944, a layer's anywhere among them
    constexpr size_t kStride = (kExpertBytes + 512 + 255) & ~255ull;
    const size_t kPool = model ? (2944 + 512) * kStride : 2400ull << 20;
    const int kSlots = static_cast<int>(kPool / kStride);
    uint8_t *pool = nullptr, *buf = nullptr;
    R8Dev* table = nullptr;
    StepIn* in = nullptr;
    cudaStream_t s;
    ck(cudaMalloc(&pool, kPool), "pool");
    ck(cudaMalloc(&buf, 256ull << 20), "buffers");
    ck(cudaMalloc(&table, kSlots * sizeof(R8Dev)), "table");
    ck(cudaHostAlloc(&in, sizeof(StepIn), cudaHostAllocMapped), "step in");
    ck(cudaStreamCreate(&s), "stream");
    *in = {0, 0, 0, 0};
    int smem = 0;
    cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0);
    std::printf("shared memory an SM: %d KB\n", smem >> 10);
    fill_kernel<<<256, 256, 0, s>>>(reinterpret_cast<uint32_t*>(pool), kPool / 4);
    ck(cudaMemset(buf, 0, 256ull << 20), "buffers");
    {
        std::vector<R8Dev> t(kSlots);
        for (int i = 0; i < kSlots; ++i) t[i] = {nullptr, nullptr, 1e-3f};
        ck(cudaMemcpy(table, t.data(), t.size() * sizeof(R8Dev), cudaMemcpyHostToDevice), "table");
    }
    size_t used = 0;
    auto take = [&](size_t floats) { float* p = reinterpret_cast<float*>(buf + used); used += (floats * 4 + 255) & ~255ull; return p; };
    const size_t r = kMaxRows;
    float *x = take(r * kHidden), *norm = take(kHidden), *xs = take(r * kMInner), *zs = take(r * kMInner), *y = take(r * kMInner);
    float *log = take(static_cast<size_t>(kStepLog) * kStepLogRow), *raw = take(r * kMConv), *conv = take(static_cast<size_t>(kMConv) * 3);
    float *cw = take(static_cast<size_t>(kMConv) * 4), *cb = take(kMConv), *small = take(4096), *normw = take(kMInner);
    float *rlog = take(r * kExperts), *shh = take(r * kSharedInter), *sho = take(r * kHidden), *hh = take(r * kTopK * kInter);
    float *bias = take(kExperts), *wts = take(r * kTopK), *ssm = take(static_cast<size_t>(kMInner) * kMState), *qkv = take(r * kQKV);
    int *ids = reinterpret_cast<int*>(take(r * kTopK)), *n_units = reinterpret_cast<int*>(take(64));
    RowUnit* units = reinterpret_cast<RowUnit*>(take(r * kTopK * sizeof(RowUnit) / 4));
    int16_t* slots = reinterpret_cast<int16_t*>(take(kExperts));
    uint32_t* words = reinterpret_cast<uint32_t*>(take(kRowSyncWords));
    float* rlogs = take(r * kExperts * 64);   // the router's outputs of 64 layers
    int16_t* slot_of = reinterpret_cast<int16_t*>(take(kExperts * 64));
    std::mt19937 rng(3);
    {
        std::normal_distribution<float> normal;
        std::vector<float> v(r * kMInner);
        for (float& a : v) a = normal(rng);
        for (float* p : {x, zs, y}) cudaMemcpy(p, v.data(), (p == x ? r * kHidden : v.size()) * 4, cudaMemcpyHostToDevice);
        for (float& a : v) a = 1.0f;
        cudaMemcpy(norm, v.data(), kHidden * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(normw, v.data(), kMInner * 4, cudaMemcpyHostToDevice);
    }
    std::vector<float> rl(r * kExperts * 64);
    std::vector<int16_t> so(kExperts * 64);
    for (int l = 0; l < 64; ++l) {   // rows that choose among 40 experts of a layer overlap as neighbouring tokens do
        for (size_t t = 0; t < r; ++t)
            for (int e = 0; e < kExperts; ++e)
                rl[(static_cast<size_t>(l) * r + t) * kExperts + e] = e % 3 == 0 && e < 120 ? static_cast<float>(rng() % 10000) * 1e-3f : -10.0f;
        for (int e = 0; e < kExperts; ++e) so[static_cast<size_t>(l) * kExperts + e] = static_cast<int16_t>((l * kExperts + e) % (kSlots - 1));
    }
    if (model) {
        std::vector<int16_t> all(2944);
        for (int i = 0; i < 2944; ++i) all[i] = static_cast<int16_t>(i);
        std::shuffle(all.begin(), all.end(), rng);
        for (size_t i = 0; i < so.size(); ++i) so[i] = all[i % all.size()];
    }
    cudaMemcpy(rlogs, rl.data(), rl.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(slot_of, so.data(), so.size() * 2, cudaMemcpyHostToDevice);
    MambaW mw{};
    mw.a = small, mw.d = small + 64, mw.dt_bias = small + 128, mw.norm_w = normw, mw.conv_w = cw, mw.conv_b = cb;
    const RowSync sync{words};
    const RowSel sel{ids, wts, units, n_units};
    auto r8 = [&](int i, int n, int k) {
        const size_t stride = (r8_bytes(n, k) + 4095) & ~4095ull;
        uint8_t* p = pool + static_cast<size_t>(i) * stride % (kPool / stride * stride);
        return R8{p, p + r8_nib_bytes(n, k), 1e-3f, n, k};
    };
    const ExpertPool ex{pool, kStride, table, table};
    enum : uint32_t { kNormed = 1, kPart = 2, kChosen = 4, kListed = 8 };

    auto time = [&](int n, const std::function<void(int)>& launch) {   // us a launch
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0), cudaEventCreate(&e1);
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        if (loose) {
            for (int i = 0; i < 3; ++i) launch(i);
            ck(cudaStreamSynchronize(s), "loose");
            return 0.0;
        }
        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), "capture");
        for (int i = 0; i < n; ++i) launch(i);
        ck(cudaStreamEndCapture(s, &g), "capture");
        ck(cudaGraphInstantiate(&ge, g, 0), "graph");
        std::vector<float> ms(9);
        for (float& m : ms) {
            cudaEventRecord(e0, s);
            cudaGraphLaunch(ge, s);
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&m, e0, e1);
        }
        ck(cudaGetLastError(), "run");
        std::sort(ms.begin(), ms.end());
        cudaGraphExecDestroy(ge), cudaGraphDestroy(g), cudaEventDestroy(e0), cudaEventDestroy(e1);
        return ms[4] * 1e3 / n;
    };
    double best = 0, median = 0;
    if (!loose && read_bound(1000ull * 1000 * 1000, 30, best, median)) std::printf("only reading: median %.0f GB/s, best %.0f\n", 1000 / median, 1000 / best);
    const double empty = time(launches, [&](int) { words_kernel<<<1, 1, 0, s>>>(words, 0); });
    std::printf("us a launch (GB/s), without the %.2f us of the kernel that sets the counts in front of each\n%-10s", empty, "rows");
    for (const char* what : {"in_proj", "ssm", "out_proj", "qkv", "moe start", "moe up", "moe down"}) std::printf("%18s", what);
    std::printf("\n");
    for (const int n : rows) {
        std::printf("%-10d", n);
        auto line = [&](uint32_t have, double bytes, const std::function<void(int)>& f) {
            const double us = time(launches, [&](int i) { words_kernel<<<1, 1, 0, s>>>(words, have); f(i); }) - empty;
            std::printf("   %7.2f (%5.1f)", us, bytes / us * 1e-3);
            std::fflush(stdout);
        };
        double distinct = 0, units_n = 0;
        for (int l = 0; l < launches; ++l) {
            std::vector<int> c(kExperts, 0);
            for (int t = 0; t < n; ++t) {
                const float* a = rl.data() + (static_cast<size_t>(l % 64) * r + t) * kExperts;
                std::vector<int> o(kExperts);
                for (int e = 0; e < kExperts; ++e) o[e] = e;
                std::partial_sort(o.begin(), o.begin() + kTopK, o.end(), [&](int p, int q) { return a[p] > a[q]; });
                for (int k = 0; k < kTopK; ++k) ++c[o[k]];
            }
            for (int e : c) distinct += e > 0, units_n += (e + kUnitRows - 1) / kUnitRows;
        }
        distinct /= launches, units_n /= launches;
        line(0, r8_bytes(kMInProj, kHidden), [&](int i) { rows_in_proj(r8(i, kMInProj, kHidden), norm, mw, n, x, xs, conv, raw, zs, log, in, sync, 0, s); });
        line(kPart, 4.0 * kMInner * kMState, [&](int) { rows_ssm(mw, n, log, in, ssm, y, sync, 0, s); });
        line(0, r8_bytes(kHidden, kMInner), [&](int i) { rows_out_proj(r8(i, kHidden, kMInner), mw, n, y, zs, xs, x, sync, 0, s); });
        line(0, r8_bytes(kQKV, kHidden), [&](int i) { rows_qkv(r8(i, kQKV, kHidden), norm, n, x, xs, qkv, sync, 0, s); });
        line(0, r8_bytes(kSharedInter, kHidden) + 2.0 * kExperts * kHidden, [&](int i) {
            rows_moe_start(reinterpret_cast<const uint16_t*>(norm), r8(i, kSharedInter, kHidden), norm, n, x, xs, rlog, shh, sync, 0, s); });
        line(kPart, distinct * kExpertUpBytes + r8_bytes(kHidden, kSharedInter), [&](int i) {
            rows_moe_up(rlogs + (i % 64) * r * kExperts, bias, slot_of + (i % 64) * kExperts, ex, n, xs, r8(i, kHidden, kSharedInter), shh, hh, sho, sel, sync, 0, s); });
        // the down's lists: made once by the up of layer 0, its slots then differ by the table's base
        time(1, [&](int) { words_kernel<<<1, 1, 0, s>>>(words, kPart); rows_moe_up(rlogs, bias, slot_of, ex, n, xs, r8(0, kHidden, kSharedInter), shh, hh, sho, sel, sync, 0, s); });
        cudaStreamSynchronize(s);
        double d0 = 0;
        {
            std::vector<RowUnit> u(r * kTopK);
            int m = 0;
            cudaMemcpy(&m, n_units, 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(u.data(), units, u.size() * sizeof(RowUnit), cudaMemcpyDeviceToHost);
            for (int i = 0; i < m; ++i) d0 += i == 0 || u[i].slot != u[i - 1].slot;
        }
        line(kListed, d0 * kExpertDownBytes, [&](int i) {
            ExpertPool e = ex;
            e.base += static_cast<size_t>(model ? i % 8 * 64 : i % (kSlots / 128) * 128) * kStride;
            rows_moe_down(e, n, hh, sho, sel, x, sync, 0, s); });
        std::printf("   %.1f experts (%.0f), %.1f units\n", distinct, d0, units_n);
    }
    return 0;
}
