// probe.cuh - the device side of the bound probes (src/gpu/probe.h): one __constant__ mode word per translation unit,
// set by the setter its FP4_PROBE_FAMILY line registers. Without NIBBLER_PROBE (every build but a probe build)
// FP4_PROBE(...) is the constant false and FP4_PROBE_FAMILY expands to nothing.
#pragma once

#ifdef NIBBLER_PROBE
#include <cstdint>

#include "src/gpu/probe.h"

namespace fp4::gpu::probe {

// internal linkage: each translation unit has its own copy, written only by its own setter
static __constant__ unsigned c_bits;
static __constant__ int c_gmin, c_gmax;
static __constant__ const uint8_t* c_buf;

// The grid range selects kernels by their width (e.g. the routed products from the MoE start); kFreeze ignores it.
__device__ __forceinline__ bool on(unsigned b) {
    if (b == kFreeze) return (c_bits & b) != 0;
    return (c_bits & b) && static_cast<int>(gridDim.x) >= c_gmin && static_cast<int>(gridDim.x) <= c_gmax;
}
// The weight address the probe reads instead (kL2W): the same offset inside a 4 KiB page, the page hashed into the
// window (Fibonacci hashing of the page number). A plain address mask lets CTAs whose tiles are a power of two apart
// read the same lines at once, and one L2 slice then serves them all: slower than DRAM (measured, the head screen).
__device__ __forceinline__ const void* l2w(const void* p) {
    constexpr int kPageBits = 12, kWinBits = 10;
    static_assert((size_t{1} << (kPageBits + kWinBits)) == kBufBytes);
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t page = static_cast<uint32_t>(a >> kPageBits) * 0x9E3779B1u >> (32 - kWinBits);
    return c_buf + (static_cast<size_t>(page) << kPageBits) + (a & ((1u << kPageBits) - 1));
}

}  // namespace fp4::gpu::probe

#define FP4_PROBE(b) (::fp4::gpu::probe::on(b))
#define FP4_PROBE_FAMILY(NAME)                                                                                         \
    namespace {                                                                                                        \
    bool fp4_probe_set(unsigned bits, int gmin, int gmax, const void* buf) {                                           \
        using namespace ::fp4::gpu::probe;                                                                             \
        return cudaMemcpyToSymbol(c_bits, &bits, sizeof bits) == cudaSuccess &&                                        \
               cudaMemcpyToSymbol(c_gmin, &gmin, sizeof gmin) == cudaSuccess &&                                        \
               cudaMemcpyToSymbol(c_gmax, &gmax, sizeof gmax) == cudaSuccess &&                                        \
               cudaMemcpyToSymbol(c_buf, &buf, sizeof buf) == cudaSuccess;                                             \
    }                                                                                                                  \
    const bool fp4_probe_registered = (::fp4::gpu::probe::families().push_back({NAME, &fp4_probe_set}), true);       \
    }
#else
#define FP4_PROBE(b) false
#define FP4_PROBE_FAMILY(NAME)
#endif
