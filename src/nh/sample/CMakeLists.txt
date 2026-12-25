# src/nh/sample - the next-token sampler at the end of the decode graph (sample.h): penalties, top-k, temperature,
# top-p, min-p and a seeded draw over the 256 largest logits, logprobs from the full softmax; graph-capturable.
find_package(CUDAToolkit REQUIRED)
if(NIBBLER_MACHINE STREQUAL "n1x")
    set(FP4_SAMPLE_N1X sample_rows.cu)
endif()
add_library(fp4_nh_sample STATIC sample.h sample.cu ${FP4_SAMPLE_N1X})
target_link_libraries(fp4_nh_sample PUBLIC CUDA::cudart_static)
