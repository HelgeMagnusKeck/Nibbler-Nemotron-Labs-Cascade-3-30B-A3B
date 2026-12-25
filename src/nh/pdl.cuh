// pdl.cuh - programmatic dependent launch for the decode kernels (.cu files only): inside a captured graph a kernel
// launched with launch_pdl may start while the one before it still runs. The rule: pdl_trigger() first, then load
// what does not depend on the kernel before (weights, states of an earlier token), pdl_wait() before the first read
// of anything the step wrote. Every kernel of a chain waits in at least one block, so "the one before has finished"
// covers all earlier ones. Launched plainly, both are no-ops; the RTX 4070 (sm_89) has neither instruction.
//
// What a kernel of the same step writes must be read with plain loads after pdl_wait(): __ldg (ld.global.nc) may
// find an old line in the L1, which is only emptied when a kernel starts.
#pragma once

#include <cuda_runtime.h>

#include <utility>

namespace fp4::nh {

__device__ __forceinline__ void pdl_trigger() {
#ifdef NIBBLER_N1X
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_wait() {
#ifdef NIBBLER_N1X
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

template <class... P, class... A>
void launch_pdl(void (*kernel)(P...), dim3 grid, int threads, size_t smem, cudaStream_t s, A... args) {
#ifdef NIBBLER_N1X
    cudaLaunchAttribute at{};
    at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t c{};
    c.gridDim = grid;
    c.blockDim = dim3(threads);
    c.dynamicSmemBytes = smem;
    c.stream = s;
    c.attrs = &at;
    c.numAttrs = 1;
    cudaLaunchKernelEx(&c, kernel, static_cast<P>(args)...);
#else
    kernel<<<grid, threads, smem, s>>>(static_cast<P>(args)...);
#endif
}

}  // namespace fp4::nh
