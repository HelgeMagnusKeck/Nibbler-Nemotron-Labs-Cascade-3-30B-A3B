# lab/moetma - lever 24: the k4x2 routed experts on a producer/consumer schedule (one producer warp, mbarrier ring,
# consumer warps that only compute, wide tiles) against the library's kK4 kernel on the same weights and routing.
# --fmad=false: the epilogue must round as the library's (bit-equal outputs are the correctness check).
add_executable(moetma moetma.cu)
target_link_libraries(moetma PRIVATE fp4_kern_moe)
target_compile_options(moetma PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
