# src/nh/sample - the next-token sampler at the end of the decode graph (sample.h): penalties, top-k, temperature,
# top-p, min-p and a seeded draw over the 256 largest logits, logprobs from the full softmax; graph-capturable.
find_package(CUDAToolkit REQUIRED)
add_library(fp4_nh_sample STATIC sample.h sample.cu)
target_link_libraries(fp4_nh_sample PUBLIC CUDA::cudart_static)
