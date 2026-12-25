# src/nh/gemm - the prompt path's (prefill) matrix product for 4-bit R8 weights: many token rows times one R8 matrix
# and the grouped form for the routed experts, FP16 activations on the tensor cores (gemm.h).
find_package(CUDAToolkit REQUIRED)
add_library(fp4_nh_gemm STATIC gemm.h gemm.cu)
target_link_libraries(fp4_nh_gemm PUBLIC CUDA::cudart_static)
