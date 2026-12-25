# tests/nh/sample - nh_sample_tests: src/nh/sample against CPU references (greedy, draw frequencies, penalties,
# logprobs, the prompt rule, seeds), then microseconds per call inside a CUDA graph of 100 calls.
add_executable(nh_sample_tests sample_tests.cu)
target_link_libraries(nh_sample_tests PRIVATE fp4_nh_sample)
