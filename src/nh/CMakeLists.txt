# src/nh - Nemotron-H (Cascade-3) on the laptop: R8 4-bit formats, the cores' expert products, the decode kernels,
# loading and the decode graph; nh-run reads a prompt of token ids and decodes greedily (speed and goldens).
find_package(CUDAToolkit REQUIRED)
# the cores' expert products are AVX-VNNI; the N1X holds every expert on the GPU (machine.h)
if(NIBBLER_MACHINE STREQUAL "n1x")
    set(FP4_NH_CORES cpu_moe_none.cpp)
else()
    set(FP4_NH_CORES cpu_moe.cpp)
endif()
add_library(fp4_nh STATIC
    nh.h
    machine.h
    quant.h
    quant.cpp
    cpu_moe.h
    ${FP4_NH_CORES}
    kernels.h
    kernels.cu
    prefill.h
    prefill.cu
    prefill_run.h
    prefill_run.cpp
    warm.h
    warm.cu
    draft.h
    routing_counts.h
    model.h
    model.cpp
)
target_link_libraries(fp4_nh PUBLIC fp4_model fp4_nh_gemm fp4_nh_fattn fp4_nh_sample CUDA::cudart_static)
target_compile_definitions(fp4_nh PRIVATE FP4_NH_PREFILL)

add_executable(nh-run run.cpp)
target_link_libraries(nh-run PRIVATE fp4_nh)
