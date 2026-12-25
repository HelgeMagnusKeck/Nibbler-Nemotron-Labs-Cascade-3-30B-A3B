# src/nh/gemm - the prompt path's (prefill) matrix product for 4-bit R8 weights: many token rows times one R8 matrix
# and the grouped form for the routed experts, FP16 activations on the tensor cores (gemm.h).
find_package(CUDAToolkit REQUIRED)
set(FP4_NH_GEMM gemm.h gemm.cu)
if(NIBBLER_MACHINE STREQUAL "n1x")   # the 4-bit tensor instruction with block scales
    list(APPEND FP4_NH_GEMM gemm_n4.h n4.cuh gemm_n4.cu)
endif()
add_library(fp4_nh_gemm STATIC ${FP4_NH_GEMM})
target_link_libraries(fp4_nh_gemm PUBLIC CUDA::cudart_static)
