// lab/hw/gpubw - the GPU's numbers that decide the split between GPU and cores: its own memory read rate, PCIe
// copies both ways, reading pinned host memory in place, the round trip of a flag between a spinning kernel and a
// spinning core through mapped memory (the per-layer handoff of the routed experts), and launch costs.
#include <cuda_runtime.h>

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

__global__ void read_kernel(const int4* __restrict__ p, size_t n, int* sink) {
    int4 acc = {0, 0, 0, 0};
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int4 v = __ldcs(p + i);
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678) *sink = 1;
}

__global__ void empty_kernel() {}

// GPU side of the ping-pong: wait for the host's i, answer i.
__global__ void pong(volatile uint32_t* to_gpu, volatile uint32_t* to_cpu, int n) {
    for (int i = 1; i <= n; ++i) {
        while (*to_gpu != static_cast<uint32_t>(i)) {}
        __threadfence_system();
        *to_cpu = static_cast<uint32_t>(i);
        __threadfence_system();
    }
}

// One wait per launch: the stream-ordered form the engine would use (a kernel that spins until the cores are done).
__global__ void wait_value(volatile uint32_t* flag, uint32_t v) { while (*flag < v) {} }
__global__ void signal_value(volatile uint32_t* flag, uint32_t v) { __threadfence_system(); *flag = v; __threadfence_system(); }

template <class F> double best_ms(int reps, cudaStream_t s, F f) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(a, s)); f(); CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, static_cast<double>(ms));
    }
    return best;
}

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    size_t free_b, total_b;
    CK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("%s, sm_%d%d, %d SMs, L2 %d MB, free %.2f / %.2f GiB\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, prop.l2CacheSize >> 20, free_b / 1073741824.0, total_b / 1073741824.0);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    int* sink;
    CK(cudaMalloc(&sink, 4));

    // device memory read
    const size_t dev_bytes = size_t(2) << 30;
    int4* d;
    CK(cudaMalloc(&d, dev_bytes));
    CK(cudaMemset(d, 1, dev_bytes));
    const int grid = prop.multiProcessorCount * 8;
    const double ms_dev = best_ms(10, s, [&] { read_kernel<<<grid, 512, 0, s>>>(d, dev_bytes / 16, sink); });
    std::printf("RESULT gpubw device read          %7.1f GB/s\n", dev_bytes / ms_dev / 1e6);

    // pinned host <-> device copies
    const size_t host_bytes = size_t(1) << 30;
    void* h;
    CK(cudaHostAlloc(&h, host_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(h, 3, host_bytes);
    const double ms_h2d = best_ms(5, s, [&] { CK(cudaMemcpyAsync(d, h, host_bytes, cudaMemcpyHostToDevice, s)); });
    const double ms_d2h = best_ms(5, s, [&] { CK(cudaMemcpyAsync(h, d, host_bytes, cudaMemcpyDeviceToHost, s)); });
    std::printf("RESULT gpubw H2D pinned copy      %7.1f GB/s\n", host_bytes / ms_h2d / 1e6);
    std::printf("RESULT gpubw D2H pinned copy      %7.1f GB/s\n", host_bytes / ms_d2h / 1e6);
    // small copies (an expert matrix is 2.8 MB): the per-copy overhead
    const size_t expert = 2806272;
    const double ms_small = best_ms(5, s, [&] {
        for (int i = 0; i < 64; ++i) CK(cudaMemcpyAsync(reinterpret_cast<char*>(d) + i * expert, static_cast<char*>(h) + i * expert, expert, cudaMemcpyHostToDevice, s));
    });
    std::printf("RESULT gpubw H2D 64 x 2.8 MB      %7.1f GB/s\n", 64.0 * expert / ms_small / 1e6);

    // the GPU reading pinned host memory in place
    int4* hd;
    CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&hd), h, 0));
    const double ms_map = best_ms(5, s, [&] { read_kernel<<<grid, 512, 0, s>>>(hd, host_bytes / 16, sink); });
    std::printf("RESULT gpubw mapped host read     %7.1f GB/s\n", host_bytes / ms_map / 1e6);

    // launch costs
    CK(cudaStreamSynchronize(s));
    {
        auto t0 = std::chrono::steady_clock::now();
        const int n = 2000;
        for (int i = 0; i < n; ++i) { empty_kernel<<<1, 32, 0, s>>>(); CK(cudaStreamSynchronize(s)); }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
        std::printf("RESULT gpubw launch + sync        %7.2f us\n", us);
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) empty_kernel<<<1, 32, 0, s>>>();
        CK(cudaStreamSynchronize(s));
        std::printf("RESULT gpubw launch (queued)      %7.2f us each\n",
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n);
        // graph of 200 empty kernels
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < 200; ++i) empty_kernel<<<1, 32, 0, s>>>();
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s));
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        std::printf("RESULT gpubw graph kernel         %7.2f us each\n",
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (20 * 200));
    }

    // flag round trip through mapped memory: core <-> one spinning GPU thread
    uint32_t* flags;
    CK(cudaHostAlloc(reinterpret_cast<void**>(&flags), 4096, cudaHostAllocMapped | cudaHostAllocPortable));
    flags[0] = 0; flags[32] = 0;
    uint32_t* dflags;
    CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dflags), flags, 0));
    {
        const int n = 20000;
        pong<<<1, 1, 0, s>>>(dflags, dflags + 32, n);
        volatile uint32_t* to_gpu = flags;
        volatile uint32_t* to_cpu = flags + 32;
        // first round warms up
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 1; i <= n; ++i) {
            if (i == 1000) t0 = std::chrono::steady_clock::now();
            *to_gpu = static_cast<uint32_t>(i);
            while (*to_cpu != static_cast<uint32_t>(i)) _mm_pause();
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (n - 999);
        CK(cudaStreamSynchronize(s));
        std::printf("RESULT gpubw flag round trip      %7.2f us (core -> spinning kernel -> core)\n", us);
    }
    // stream-ordered handoff: per step, a kernel signals the cores, the cores answer, a wait kernel releases the stream
    {
        flags[64] = 0; flags[96] = 0;
        const int n = 2000;
        std::atomic<bool> stop{false};
        std::thread core([&] {
            volatile uint32_t* from_gpu = flags + 64;
            volatile uint32_t* to_gpu = flags + 96;
            uint32_t seen = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                const uint32_t v = *from_gpu;
                if (v != seen) { seen = v; *to_gpu = v; }
                else _mm_pause();
            }
        });
        cudaGraph_t g; cudaGraphExec_t ge;
        // a graph of 23 handoffs, as one token's MoE layers would have
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (int i = 1; i <= 23; ++i) { signal_value<<<1, 1, 0, s>>>(dflags + 64, i); wait_value<<<1, 1, 0, s>>>(dflags + 96, i); }
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        double best = 1e30;
        for (int r = 0; r < n / 23; ++r) {
            flags[64] = 0; flags[96] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            // the core thread may see 0 again; the graph starts from 1
            const auto t0 = std::chrono::steady_clock::now();
            CK(cudaGraphLaunch(ge, s));
            CK(cudaStreamSynchronize(s));
            best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        stop = true;
        core.join();
        std::printf("RESULT gpubw graph of 23 handoffs %7.1f us (%.2f us each, includes graph launch + sync)\n", best, best / 23);
    }
    return 0;
}
