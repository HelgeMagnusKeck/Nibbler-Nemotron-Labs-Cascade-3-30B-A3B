# tests/nh/cores - nh_cores_tests: the laptop's cores (src/nh/cpu_moe.cpp) without a GPU: the 4-bit products against a
# double sum, the pool behind the job word against those products bit for bit, prompt chunks, read-ahead, parking.
# Paths from this file's folder: tools/check4070 includes it into trees that do not have it.
if(NOT CHECK4070_KIND STREQUAL "x64")
    add_executable(nh_cores_tests ${CMAKE_CURRENT_LIST_DIR}/cores_tests.cpp)
    target_link_libraries(nh_cores_tests PRIVATE fp4_nh)
else()
    # Under Windows' x64 emulation on Arm (tools/check4070.ps1): it runs AVX2 and FMA, but not AVX-VNNI. That one
    # instruction is written out in AVX2 (vnni_avx2.h); everything else is the laptop's own machine code.
    add_executable(nh_cores_tests ${CMAKE_CURRENT_LIST_DIR}/cores_tests.cpp ${CMAKE_SOURCE_DIR}/src/nh/cpu_moe.cpp)
    target_compile_options(nh_cores_tests PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/FI${CMAKE_CURRENT_LIST_DIR}/vnni_avx2.h>)
endif()
