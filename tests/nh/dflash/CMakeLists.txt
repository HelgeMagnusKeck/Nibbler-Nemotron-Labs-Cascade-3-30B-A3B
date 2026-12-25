# tests/nh/dflash - the DFlash 2 drafter (src/nh/dflash).
# nh_dflash_tests: alone, stored hidden states in, its drafts against the numpy reference (tools/ref/dflash2_golden.py).
# nh_dflash_spec_tests: with the model, its replies against plain decoding.
add_executable(nh_dflash_tests dflash_tests.cpp)
target_link_libraries(nh_dflash_tests PRIVATE fp4_nh)
add_executable(nh_dflash_spec_tests dflash_spec_tests.cpp)
target_link_libraries(nh_dflash_spec_tests PRIVATE fp4_nh)
