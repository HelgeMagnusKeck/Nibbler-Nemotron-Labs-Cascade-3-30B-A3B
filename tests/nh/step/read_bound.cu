// read_bound.cu - the memory's ceiling for a decode step at this moment: a PDL chain in one graph that only reads as
// many bytes as a step does, in kernels of an expert product's size (16 bytes per lane, the L1 passed by).
#include <algorithm>
#include <cstdint>
#include <vector>

#include "src/nh/pdl.cuh"

namespace {

__global__ void read_kernel(const uint8_t* p, size_t bytes, unsigned* sink) {
    fp4::nh::pdl_trigger();
    const size_t units = bytes / 16 / 32, warp = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);   // a unit: 512 bytes
    const size_t warps = static_cast<size_t>(gridDim.x) * (blockDim.x / 32), n = units / warps;
    const uint4* a = reinterpret_cast<const uint4*>(p) + (warp * n * 32 + (threadIdx.x & 31));
    unsigned x = 0;
    auto ld = [&](size_t i) {
        uint4 r;
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(a + 32 * i));
        return r;
    };
    uint4 w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = ld(i);
    fp4::nh::pdl_wait();
    for (size_t i = 0; i < n; i += 4)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            x ^= w[k].x ^ w[k].y ^ w[k].z ^ w[k].w;
            if (i + 4 + k < n) w[k] = ld(i + 4 + k);
        }
    if (x == 0x12345678u) *sink = x;
}

}  // namespace

// ms to read `bytes` (best and median of `runs` launches of the graph).
bool read_bound(size_t bytes, int runs, double& best, double& median) {
    constexpr size_t kPiece = 19 << 20;
    uint8_t* p = nullptr;
    cudaStream_t s;
    cudaEvent_t e0, e1;
    const size_t all = bytes / kPiece * kPiece + 4096;
    if (cudaMalloc(&p, all) != cudaSuccess) return false;
    cudaMemset(p, 1, all);
    cudaStreamCreate(&s);
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaGraph_t g;
    cudaGraphExec_t ge;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    for (size_t i = 0; i < bytes / kPiece; ++i)
        fp4::nh::launch_pdl(read_kernel, dim3(192), 256, 0, s, p + i * kPiece, kPiece, reinterpret_cast<unsigned*>(p + all - 16));
    if (cudaStreamEndCapture(s, &g) != cudaSuccess || cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) return false;
    std::vector<float> ms(runs);
    for (float& m : ms) {
        cudaEventRecord(e0, s);
        cudaGraphLaunch(ge, s);
        cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        if (cudaEventElapsedTime(&m, e0, e1) != cudaSuccess) return false;
        m *= static_cast<float>(static_cast<double>(bytes) / (bytes / kPiece * kPiece));
    }
    std::sort(ms.begin(), ms.end());
    best = ms[0];
    median = ms[runs / 2];
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(s);
    cudaFree(p);
    return true;
}
