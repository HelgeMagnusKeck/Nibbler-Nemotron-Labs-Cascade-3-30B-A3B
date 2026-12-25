// step_bench.cu - nh_step_bench: step.cu's kernels alone on made-up weights, as PDL chains in one graph: every launch
// with weights of its own (from memory) or all with the same (from the L2: what the kernel's arithmetic can do).
// nh_step_bench [launches]; no model needed, a few seconds.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

#include "src/nh/nh.h"
#include "src/nh/step.h"

using namespace fp4::nh;

bool read_bound(size_t bytes, int runs, double& best, double& median);   // read_bound.cu

namespace {

__global__ void fill_kernel(uint32_t* p, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        p[i] = (static_cast<uint32_t>(i) * 2654435761u ^ static_cast<uint32_t>(i >> 7) * 40503u) & 0x7f7f7f7fu;
}

__global__ void tick_kernel(uint32_t* tick) { *tick += 1; }
void tick_kernel_launch(uint32_t* tick, cudaStream_t s) { tick_kernel<<<1, 1, 0, s>>>(tick); }

double run(int launches, int runs, cudaStream_t s, const std::function<void(int)>& launch) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    for (int i = 0; i < launches; ++i) launch(i);
    if (cudaStreamEndCapture(s, &g) != cudaSuccess || cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) { std::printf("capture failed: %s\n", cudaGetErrorString(cudaGetLastError())); std::exit(1); }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    std::vector<float> ms(runs);
    for (float& m : ms) {
        cudaEventRecord(e0, s);
        cudaGraphLaunch(ge, s);
        cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        if (cudaEventElapsedTime(&m, e0, e1) != cudaSuccess) std::exit(1);
    }
    std::sort(ms.begin(), ms.end());
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return ms[runs / 2] * 1e3 / launches;
}

}  // namespace

int main(int argc, char** argv) {
    const int launches = argc > 1 ? std::max(1, std::atoi(argv[1])) : 40, runs = 15;
    const size_t pool_bytes = 1200ull << 20;
    uint8_t* pool = nullptr;
    float *buf = nullptr, *states = nullptr;
    int* list = nullptr;
    uint32_t* sy = nullptr;
    R8Dev* tab = nullptr;
    cudaStream_t s;
    if (cudaMalloc(&pool, pool_bytes) || cudaMalloc(&buf, 64ull << 20) || cudaMalloc(&states, 64ull << 20) || cudaMalloc(&list, 256) || cudaMalloc(&sy, 4096) || cudaMalloc(&tab, 4096 * sizeof(R8Dev))) return 1;
    cudaStreamCreate(&s);
    StepIn* step_in = nullptr;
    float* log = nullptr;
    if (cudaHostAlloc(&step_in, sizeof(StepIn), cudaHostAllocMapped) || cudaMalloc(&log, static_cast<size_t>(kMambaLayers) * kStepLog * kStepLogRow * 4)) return 1;
    *step_in = {0, 1, 0, 0};
    cudaMemset(log, 0, static_cast<size_t>(kMambaLayers) * kStepLog * kStepLogRow * 4);
    fill_kernel<<<256, 256, 0, s>>>(reinterpret_cast<uint32_t*>(pool), pool_bytes / 4);
    cudaMemset(buf, 0, 64ull << 20);
    cudaMemset(list, 0, 256);
    cudaMemset(states, 0, 64ull << 20);
    cudaMemset(tab, 0, 4096 * sizeof(R8Dev));
    {   // the expert choice of the layer pair (all router outputs equal): experts 0 .. 5 in blocks 0 .. 5
        std::vector<int16_t> id(kExperts);
        for (int i = 0; i < kExperts; ++i) id[i] = static_cast<int16_t>(i);
        cudaMemcpy(buf + 54 * 65536, id.data(), id.size() * 2, cudaMemcpyHostToDevice);
    }
    auto at = [&](int i, uint64_t bytes, bool same) {
        const size_t stride = (bytes + 4095) & ~4095ull;
        return pool + (same ? 0 : (static_cast<size_t>(i) * stride) % (pool_bytes / stride * stride));
    };
    auto r8 = [&](int i, int n, int k, bool same) {
        uint8_t* p = at(i, r8_bytes(n, k), same);
        return R8{p, p + r8_nib_bytes(n, k), 0.001f, n, k};
    };
    float *x = buf, *norm = buf + 65536, *y = buf + 2 * 65536, *z = buf + 3 * 65536, *q = buf + 4 * 65536, *v = buf + 5 * 65536;
    MambaW mw{};
    mw.a = buf + 60 * 65536, mw.d = mw.a + 64, mw.dt_bias = mw.a + 128, mw.norm_w = mw.a + 4096;
    mw.conv_w = buf + 8 * 65536;
    mw.conv_b = buf + 9 * 65536;
    float* logits = buf + 10 * 65536;
    float* conv = buf + 13 * 65536;
    std::printf("us a launch from memory (GB/s) | from the L2 (GB/s)\n");
    auto bound = [&] {
        double best = 0, median = 0;
        if (read_bound(1000ull * 1000 * 1000, 30, best, median)) std::printf("only reading: median %.0f GB/s, best %.0f\n", 1000 / median, 1000 / best);
    };
    bound();
    auto line = [&](const char* name, uint64_t bytes, int n, const std::function<void(int, bool)>& f) {
        const double a = run(n, runs, s, [&](int i) { f(i, false); });
        std::printf("%-22s %6.2f MB  %7.2f (%3.0f)", name, bytes * 1e-6, a, bytes / a * 1e-3);
        if (bytes < 16e6) {   // fits in the 24 MB L2 beside the rest
            const double b = run(n, runs, s, [&](int i) { f(i, true); });
            std::printf(" | %7.2f (%4.0f)", b, bytes / b * 1e-3);
        }
        std::printf("\n");
    };
    cudaMemset(sy, 0, 4096);
    const StepSync sync{sy, sy + 1, sy + 1 + 64, sy + 1 + 128};
    line("out_proj 2688 x 4096", r8_bytes(kHidden, kMInner), launches, [&](int i, bool same) { step_out_proj(r8(i, kHidden, kMInner, same), mw, z, q, y, step_ahead(r8(i + 1, kHidden, kMInner, same)), s); });
    line("qkv 4608 x 2688", r8_bytes(kQKV, kHidden), launches, [&](int i, bool same) { step_qkv(r8(i, kQKV, kHidden, same), norm, x, y, s); });
    const uint64_t moe = 6 * kExpertUpBytes, sh = r8_bytes(kSharedInter, kHidden);
    const size_t stride = (kExpertBytes + 512 + 255) & ~255ull;
    // the kernels of a Mamba and a MoE layer in turn, as in the step
    float *ssm = states, *ym = buf + 48 * 65536, *hh = buf + 50 * 65536;
    int16_t* slots = reinterpret_cast<int16_t*>(buf + 54 * 65536);
    float *rlog = buf + 55 * 65536, *shh = buf + 56 * 65536, *sho = buf + 57 * 65536, *xn = buf + 58 * 65536;
    MoeSel sel{};
    sel.gpu_list = list + 32;
    sel.gpu_w = buf + 59 * 65536;
    sel.gpu_n = list + 40;

    const uint64_t state = 4ull * kMInner * kMState;
    const uint64_t pair = r8_bytes(kMInProj, kHidden) + r8_bytes(kHidden, kMInner) + 2 * moe + 2 * sh + 2ull * kExperts * kHidden + state;
    constexpr int kPairs = 14;
    auto layers = [&](int i, bool same) {
        const uint8_t* p = at(i, 80ull << 20, same);
        auto take = [&](int n, int k) { const R8 w{p, p + r8_nib_bytes(n, k), 0.001f, n, k}; p += r8_bytes(n, k); return w; };
        const R8 in = take(kMInProj, kHidden), out = take(kHidden, kMInner), sup = take(kSharedInter, kHidden), sdn = take(kHidden, kSharedInter);
        const ExpertPool ex{p, stride, tab, tab};
        const uint8_t* p1 = at(i + 1, 80ull << 20, same);
        const R8 in1{p1, p1 + r8_nib_bytes(kMInProj, kHidden), 0.001f, kMInProj, kHidden};
        step_in_proj(in, norm, mw, x, conv, conv, y, log + i * kStepLog * kStepLogRow, step_in, sync, i, step_ahead(out), s);
        step_ssm(mw, log + i * kStepLog * kStepLogRow, step_in, ssm + (same ? 0 : i) * (kMInner * kMState), ym, sync, i, s);
        step_out_proj(out, mw, ym, y, x, step_ahead(sup), s);
        step_moe_start(reinterpret_cast<uint16_t*>(v), sup, norm, x, xn, rlog, shh, sync, i, step_ahead(sdn), s);
        step_moe_up(rlog, q, slots, ex, xn, sdn, shh, hh, sho, sel, sync, i, s);
        step_moe_down(ex, hh, sho, sel, x, sync, i, step_ahead(in1), s);
        if (i == kPairs - 1) step_qkv(r8(0, kQKV, kHidden, true), norm, x, y, s), tick_kernel_launch(sy, s);
    };
    line("layers, state stored", pair + state, kPairs, layers);
    *step_in = {4, 0, 0, 0};
    line("layers, 4 waiting", pair, kPairs, layers);
    *step_in = {0, 1, 0, 0};
    const std::vector<MambaW> all(kMambaLayers, mw);
    line("settle, all layers", 2 * kMambaLayers * state, 5, [&](int, bool) { step_settle(all.data(), log, conv, StepIn{4, 0, 0, 0}, conv, ssm, s); });
    bound();
    line("head", r8_bytes(kVocab, kHidden), 5, [&](int i, bool same) { step_head(r8(i, kVocab, kHidden, same), norm, x, logits, sync, s); });
    return 0;
}
