// warm.cu - lever 60's question for the hardware: does a bulk L2 prefetch (cp.async.bulk.prefetch.L2) issued by a
// few CTAs bring weight bytes into L2 so that a product reading them later runs from L2, how fast does it fill, and
// what does it cost a latency-bound kernel running beside it (the hc read that the warm stream would share DRAM with)?
// Every case starts from a cold L2 (a 96 MB read in between); times come from %globaltimer inside the kernels.
#include "lab/common/lab.h"

#include <cstdint>
#include <utility>

namespace {

__device__ __forceinline__ uint64_t gtime() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
    return t;
}

struct Span {
    unsigned long long t0, t1;
};

__global__ void reset_span(Span* s) { s->t0 = ~0ull, s->t1 = 0; }

// Reads `bytes` at p with every thread's 16-byte loads in flight `ilp` deep, records the kernel's first start and last
// end. 48 CTAs x 256 threads x ilp 4 streams near the DRAM bound; 48 x 64 x 1 is latency-bound (the hc read's shape).
template <int ILP>
__global__ void consume(const uint4* __restrict__ p, size_t n, Span* s, unsigned* sink) {
    const uint64_t t = gtime();
    if (threadIdx.x == 0) atomicMin(&s->t0, t);
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    unsigned acc = 0;
    for (; i + (ILP - 1) * stride < n; i += ILP * stride) {
        uint4 v[ILP];
#pragma unroll
        for (int u = 0; u < ILP; ++u) v[u] = __ldcg(p + i + u * stride);
#pragma unroll
        for (int u = 0; u < ILP; ++u) acc ^= v[u].x ^ v[u].w;
    }
    for (; i < n; i += stride) acc ^= __ldcg(p + i).x;
    if (acc == 0x9E3779B9u) sink[0] = acc;
    __syncthreads();
    if (threadIdx.x == 0) atomicMax(&s->t1, gtime());
}

// The engine's warm kernel (src/engine/kernels.cu): one thread per CTA, chunks round robin, CTA b's j-th chunk at its
// start + j * ns.
__global__ void warm(const char* p, uint32_t bytes, uint32_t chunk, uint32_t ns, Span* s) {
    if (threadIdx.x != 0) return;
    const uint64_t t0 = gtime();
    atomicMin(&s->t0, t0);
    uint32_t j = 0;
    for (uint32_t o = blockIdx.x * chunk; o < bytes; o += gridDim.x * chunk, ++j) {
        if (ns)
            while (gtime() < t0 + (uint64_t)j * ns) {}
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p + o), "r"(min(chunk, bytes - o)) : "memory");
    }
    atomicMax(&s->t1, gtime());
}

__global__ void spin(uint32_t ns) {
    const uint64_t t0 = gtime();
    while (gtime() < t0 + ns) {}
}

}  // namespace

int main() {
    constexpr size_t kBuf = 64ull << 20, kFlush = 96ull << 20;
    char *w, *other, *flush;
    unsigned* sink;
    Span* sp;
    CK(cudaMalloc(&w, kBuf));
    CK(cudaMalloc(&other, kBuf));
    CK(cudaMalloc(&flush, kFlush));
    CK(cudaMalloc(&sink, 64));
    CK(cudaMalloc(&sp, 4 * sizeof(Span)));
    CK(cudaMemset(w, 1, kBuf));
    CK(cudaMemset(other, 2, kBuf));
    CK(cudaMemset(flush, 3, kFlush));
    cudaStream_t s1, s2;
    CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    // a normal-policy read of 96 MB (lab::raw_read_kernel's streaming loads leave the lines already in L2 alone)
    auto cold = [&] {
        reset_span<<<1, 1, 0, s1>>>(sp + 3);
        consume<4><<<48 * 4, 256, 0, s1>>>((const uint4*)flush, kFlush / 16, sp + 3, sink);
    };
    auto span_us = [&](int k) {
        Span h;
        CK(cudaMemcpy(&h, sp + k, sizeof(Span), cudaMemcpyDeviceToHost));
        return (h.t1 - h.t0) / 1000.0;
    };
    constexpr int kReps = 9;
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    auto tm = [](std::vector<double> us) {   // best and median, in ms for lab::report
        std::sort(us.begin(), us.end());
        return lab::Timing{us.front() / 1e3, us[us.size() / 2] / 1e3};
    };
    {
        std::vector<double> r;
        for (int i = 0; i < 5; ++i) {
            const auto t = lab::time_gpu([&] { lab::raw_read_kernel<<<48 * 16, 512, 0, s1>>>((const uint4*)flush, kFlush / 16, sink); }, 3, s1);
            r.push_back(kFlush / t.best_ms / 1e6);
        }
        std::printf("raw read ceiling (96 MB): %.1f GB/s\n", med(r));
    }
    // One case: cold L2, then [warm on s1 | nothing], spin gap, consume B bytes of w. Returns the consume's times.
    auto fill = [&](size_t bytes, uint32_t chunk, int ctas, uint32_t ns, uint32_t gap_ns, bool pre, double* warm_us) {
        std::vector<double> c, wu;
        for (int r = 0; r < kReps; ++r) {
            cold();
            reset_span<<<1, 1, 0, s1>>>(sp + 0);
            reset_span<<<1, 1, 0, s1>>>(sp + 1);
            if (pre) warm<<<ctas, 32, 0, s1>>>(w, (uint32_t)bytes, chunk, ns, sp + 1);
            if (gap_ns) spin<<<1, 1, 0, s1>>>(gap_ns);
            consume<4><<<48, 256, 0, s1>>>((const uint4*)w, bytes / 16, sp + 0, sink);
            CK(cudaStreamSynchronize(s1));
            c.push_back(span_us(0));
            if (pre) wu.push_back(span_us(1));
        }
        if (warm_us) *warm_us = pre ? med(wu) : 0;
        return tm(c);
    };
    std::printf("\n1. Fill: 3 MB, 32 KB chunks, 8 CTAs, prefetch then a gap then a 48 x 256 read of the same 3 MB\n");
    std::printf("   gap us | read us cold | read us after prefetch | warm kernel us\n");
    for (uint32_t gap : {0u, 5000u, 10000u, 20000u, 40000u, 80000u}) {
        double wu = 0;
        const double a = fill(3 << 20, 32768, 8, 0, gap, false, nullptr).median_ms * 1e3,
                     b = fill(3 << 20, 32768, 8, 0, gap, true, &wu).median_ms * 1e3;
        std::printf("   %6.0f | %12.2f | %22.2f | %6.2f\n", gap / 1000.0, a, b, wu);
    }
    std::printf("\n2. Form: 3 MB, gap 40 us: read us after prefetch (cold: see 1)\n   chunk \\ CTAs |      1 |      8 |     48\n");
    for (uint32_t chunk : {4096u, 32768u, 262144u}) {
        std::printf("   %10u B |", chunk);
        for (int ctas : {1, 8, 48}) std::printf(" %6.2f |", fill(3 << 20, chunk, ctas, 0, 40000, true, nullptr).median_ms * 1e3);
        std::printf("\n");
    }
    std::printf("\n3. Size: 32 KB chunks, 8 CTAs, gap 100 us\n   MB | read us cold | after prefetch | GB/s cold | GB/s after\n");
    std::vector<std::pair<size_t, lab::Timing>> sizes[2];
    for (size_t mb : {1, 3, 6, 12, 20}) {
        const lab::Timing ta = fill(mb << 20, 32768, 8, 0, 100000, false, nullptr), tb = fill(mb << 20, 32768, 8, 0, 100000, true, nullptr);
        const double a = ta.median_ms * 1e3, b = tb.median_ms * 1e3;
        std::printf("   %2zu | %12.2f | %14.2f | %9.1f | %10.1f\n", mb, a, b, (mb << 20) / a / 1e3, (mb << 20) / b / 1e3);
        sizes[0].push_back({mb, ta}), sizes[1].push_back({mb, tb});
    }
    for (int k = 0; k < 2; ++k)
        for (const auto& [mb, t] : sizes[k]) {
            char name[64];
            std::snprintf(name, sizeof name, "read %zu MB %s", mb, k ? "after a prefetch (8 x 32 KB)" : "from a cold L2");
            lab::report(name, static_cast<double>(mb << 20), t);
        }
    // 4. A latency-bound reader (48 x 64 threads, one load in flight each: the hc read's kind of kernel) of 4 MB of
    // `other` alone, and with a prefetch of 3 MB of w on a second stream started just before it.
    std::printf("\n4. Interference: 48 x 64 reader of 4 MB (cold) with a 3 MB prefetch beside it\n");
    std::printf("   prefetch | reader us | warm us | read of the 3 MB afterwards us\n");
    struct P {
        const char* name;
        uint32_t chunk, ns;
        int ctas;
        bool on;
    } ps[] = {{"none", 0, 0, 0, false},           {"unpaced 32K x8", 32768, 0, 8, true},  {"unpaced 256K x1", 262144, 0, 1, true},
              {"paced 100 GB/s", 32768, 2600, 8, true}, {"paced 50 GB/s", 32768, 5200, 8, true}, {"paced 25 GB/s", 32768, 10400, 8, true}};
    for (const P& p : ps) {
        std::vector<double> rd, wu, after;
        for (int r = 0; r < kReps; ++r) {
            cold();
            CK(cudaStreamSynchronize(s1));
            for (int k = 0; k < 3; ++k) reset_span<<<1, 1, 0, s1>>>(sp + k);
            CK(cudaStreamSynchronize(s1));
            if (p.on) warm<<<p.ctas, 32, 0, s2>>>(w, 3u << 20, p.chunk, p.ns, sp + 1);
            consume<1><<<48, 64, 0, s1>>>((const uint4*)other, (4u << 20) / 16, sp + 0, sink);
            CK(cudaStreamSynchronize(s1));
            CK(cudaStreamSynchronize(s2));
            consume<4><<<48, 256, 0, s1>>>((const uint4*)w, (3u << 20) / 16, sp + 2, sink);
            CK(cudaStreamSynchronize(s1));
            rd.push_back(span_us(0));
            if (p.on) wu.push_back(span_us(1));
            after.push_back(span_us(2));
        }
        std::printf("   %-16s | %9.2f | %7.2f | %6.2f\n", p.name, med(rd), p.on ? med(wu) : 0.0, med(after));
        char name[64];
        std::snprintf(name, sizeof name, "latency-bound 4 MB read, prefetch %s", p.name);
        lab::report(name, 4.0 * (1 << 20), tm(rd));
    }
    std::printf("RESULT PASS\n");
    return 0;
}
