# tests/nh/fattn: fattn_tests checks src/nh/fattn against a double reference (KV append, causal attention, key
# splits, both entry points); fattn_bench prints ms and TFLOPS per chunk size and context, A B B A for FP32 against
# FP16 sums of P V, with the GPU's mma peak for scale.
add_executable(fattn_tests fattn_tests.cpp)
target_link_libraries(fattn_tests PRIVATE fp4_nh_fattn)
add_executable(fattn_bench fattn_bench.cu)
target_link_libraries(fattn_bench PRIVATE fp4_nh_fattn)
# attn_dec_tests: the decode path's attention (src/nh attn_step) against a double reference; only where src/nh is built.
if(TARGET fp4_nh)
    add_executable(attn_dec_tests attn_dec_tests.cpp)
    target_link_libraries(attn_dec_tests PRIVATE fp4_nh)
endif()
