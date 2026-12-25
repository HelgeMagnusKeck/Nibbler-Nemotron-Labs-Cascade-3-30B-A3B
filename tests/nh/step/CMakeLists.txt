# tests/nh/step - nh_step_tests: the N1X's two forms of the plain decode step (step.cu's chain, kernels.cu's kernels one
# after another) against each other bit by bit, and their speeds in turn. Nothing for the RTX 4070, which has no step.cu.
if(NOT NIBBLER_MACHINE STREQUAL "n1x")
    return()
endif()
add_executable(nh_step_tests step_tests.cpp read_bound.cu)
target_link_libraries(nh_step_tests PRIVATE fp4_nh CUDA::cudart_static)
# nh_rows_tests: the steps of 2 to 8 rows (rows.cu) against the plain step, bit by bit
add_executable(nh_rows_tests rows_tests.cpp)
target_link_libraries(nh_rows_tests PRIVATE fp4_nh CUDA::cudart_static)
# nh_step_bench: step.cu's kernels alone, from memory and from the L2
add_executable(nh_step_bench step_bench.cu read_bound.cu)
target_link_libraries(nh_step_bench PRIVATE fp4_nh CUDA::cudart_static)
# nh_rows_bench: rows.cu's kernels alone, by rows
add_executable(nh_rows_bench rows_bench.cu read_bound.cu)
target_link_libraries(nh_rows_bench PRIVATE fp4_nh CUDA::cudart_static)
