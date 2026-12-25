// ptx.cuh - the single instructions the product kernels are built from (sm_121a): tensor-core mma, the FP4/E4M3 ->
// f16 conversions, rounding f32 pairs to f16/bf16, the streaming weight load and the PDL controls. Layouts and
// semantics are the ones proven by lab/mma (fragment table) and lab/stream (loads, PDL pattern).
#pragma once
#include <cstdint>

#include "src/gpu/probe.cuh"

namespace fp4::kern::ptx {

// D = A(16x16) * B(16x8) + D, f32 accumulate. a: rows g / g+8, K 2t..2t+1 (a0, a1) and 8+2t..9+2t (a2, a3);
// b: column g, K 2t..2t+1 (b0) and 8+2t..9+2t (b1). The result is truncated (lab/mma), columns are independent.
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// One code byte (low byte of `codes`) to two f16, low nibble -> low half. Exact for all 16 codes (-0 for code 8).
__device__ __forceinline__ uint32_t e2m1x2_to_f16x2(uint32_t codes) {
    uint32_t d;
    asm("{ .reg .b8 lo, hi; .reg .b16 h; cvt.u16.u32 h, %1; mov.b16 {lo, hi}, h; cvt.rn.f16x2.e2m1x2 %0, lo; }"
        : "=r"(d)
        : "r"(codes));
    return d;
}
// Two E4M3 bytes (low 16 bits of `v`) to two f16, low byte -> low half. Exact, subnormals included.
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t v) {
    uint32_t d;
    asm("{ .reg .b16 h; cvt.u16.u32 h, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(d) : "r"(v));
    return d;
}
// f16x2 product, round to nearest. Code times scale is exact here (at most 6 significant bits, S05 4.2).
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
// Two f32 to one f16x2 / bf16x2 word, round to nearest even; `lo` goes to the low half (the lower K index).
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
    uint32_t d;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    uint32_t d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}

// Weight stream: 16 bytes read once, kept out of L1 so the activations stay there (lab/stream "Loads").
__device__ __forceinline__ uint4 ldw(const void* p) {
#ifdef NIBBLER_PROBE
    if (FP4_PROBE(::fp4::gpu::probe::kNoLoad)) {   // no memory access; values vary with the address (no ties)
        const uint32_t h = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p) >> 4) * 0x9E3779B1u;
        return make_uint4(h & 0x3F3F3F3Fu, (h ^ 0x2a13350bu) & 0x3F3F3F3Fu, (h * 3u) & 0x3F3F3F3Fu, (h ^ 0x21093a15u) & 0x3F3F3F3Fu);
    }
    if (FP4_PROBE(::fp4::gpu::probe::kL2W)) p = ::fp4::gpu::probe::l2w(p);
#endif
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

// PDL (lab/graph): trigger at the start, wait before the first read of the previous kernel's output. Both are
// no-ops when the kernel was launched without the programmatic-serialization attribute.
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// The staged products (prod.cu stg, k8.cu stg8): activation rows into shared memory by cp.async (16 bytes, L2 only),
// and the cluster barrier and remote loads their chain sums meet through. The partial sums are published with
// fence.acq_rel.cluster + a relaxed arrive: the release form of the arrive (barrier.cluster.arrive.release) was 3-10 %
// slower (kern_prod_tests occ; it seems to wait for the next group's weight loads in flight). The second phase (the
// peers have read the partial sums) needs no fence: every remote load's value is consumed before the arrive, and a
// value nobody uses may be stale.
__device__ __forceinline__ void cp_async16(void* smem, const void* g) {
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void cluster_arrive_publish() {
    asm volatile("fence.acq_rel.cluster;\n\tbarrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
// The f32 at the same shared-memory place as `local`, in CTA `rank` of the cluster.
__device__ __forceinline__ float ld_cluster(const void* local, int rank) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(local));
    unsigned r;
    float v;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
    asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r) : "memory");
    return v;
}

// Named barrier for `threads` threads (a group of warps inside a CTA); id 0 is __syncthreads'.
__device__ __forceinline__ void bar_sync(int id, int threads) {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}
// The same with a constant id. An id in a register makes ptxas reserve all 16 barriers (EIATTR_NUM_BARRIERS 16),
// which allows only one CTA per SM whatever its size; constant ids 1..R reserve R + 1.
template <int ID>
__device__ __forceinline__ void bar_sync_c(int threads) {
    asm volatile("bar.sync %0, %1;" ::"n"(ID), "r"(threads) : "memory");
}

}  // namespace fp4::kern::ptx
