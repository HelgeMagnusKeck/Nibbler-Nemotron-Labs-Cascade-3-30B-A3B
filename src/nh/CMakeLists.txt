# src/nh - Nemotron-H (Cascade-3) on the laptop: R8 4-bit formats, the cores' expert products, the decode kernels,
# loading and the decode graph; nh-run reads a prompt of token ids and decodes greedily (speed and goldens).
find_package(CUDAToolkit REQUIRED)
# the cores' expert products are AVX-VNNI; the N1X holds every expert on the GPU (machine.h)
if(NIBBLER_MACHINE STREQUAL "n1x")
    set(FP4_NH_CORES cpu_moe_none.cpp step.h step.cuh step.cu rows.h rows.cu)   # and the steps of 1 to 8 rows as PDL chains
    # machine.h kRowSteps; their blocks take 64 KB of shared memory, the laptop's GPU has 48
    set(FP4_NH_VERIFY verify.cu slots.h slots.cu batch.h batch.cpp dflash/many_k.h dflash/many.cu)
else()
    set(FP4_NH_CORES cpu_moe.cpp)
    if(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
        # MSVC takes these intrinsics as they are. -O3 unrolls and -fno-math-errno makes lrintf one instruction, as
        # /O2 does; neither changes a rounding.
        set_source_files_properties(cpu_moe.cpp PROPERTIES COMPILE_OPTIONS "-mavxvnni;-O3;-fno-math-errno")
    endif()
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
    pdl.cuh
    prefill.h
    prefill.cu
    prefill_run.h
    prefill_run.cpp
    verify.h
    ${FP4_NH_VERIFY}
    warm.h
    warm.cu
    draft.h
    dflash/dflash.h
    dflash/dflash.cpp
    dflash/dflash_k.h
    dflash/dflash.cuh
    dflash/dflash.cu
    dflash/share.h
    share_rows.h
    routing_counts.h
    model.h
    model.cpp
)
target_link_libraries(fp4_nh PUBLIC fp4_model fp4_nh_gemm fp4_nh_fattn fp4_nh_sample CUDA::cudart_static)
target_compile_definitions(fp4_nh PRIVATE FP4_NH_PREFILL)

add_executable(nh-run run.cpp)
target_link_libraries(nh-run PRIVATE fp4_nh)
