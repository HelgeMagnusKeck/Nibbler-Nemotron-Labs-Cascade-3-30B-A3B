# tests/nh/gemm - fp4_nh_gemm: the correctness test against a CPU double sum (nh_gemm_tests), the speed per shape
# (nh_gemm_bench) and the tensor-core ceiling of this GPU (nh_mma_peak). Test data via fp4_nh's R8 conversions.
add_executable(nh_gemm_tests gemm_tests.cu)
target_link_libraries(nh_gemm_tests PRIVATE fp4_nh_gemm fp4_nh)
add_executable(nh_gemm_bench gemm_bench.cu)
target_link_libraries(nh_gemm_bench PRIVATE fp4_nh_gemm fp4_nh)
add_executable(nh_mma_peak mma_peak.cu)
if(NIBBLER_MACHINE STREQUAL "n1x")
    add_executable(nh_gemm_lab gemm_lab.cu)
    target_link_libraries(nh_gemm_lab PRIVATE fp4_nh_gemm)
endif()
