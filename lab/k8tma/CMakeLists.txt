# lab/k8tma - lever 23 (docs/LEVERS.md; docs/research/basalt-0.8-hc-dense.md D2): the W8A8-groups prompt tiles
# rebuilt with a one-thread TMA producer, ldmatrix fragments and 64 x 64 warp tiles, against today's prod8g tiles.
add_executable(k8tma k8tma.cu)
target_link_libraries(k8tma PRIVATE fp4_kern_prod)
target_compile_options(k8tma PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

# k8tma_reads: the same tiles in the engine, reads A B B A with two engines open at once (loads the model twice).
add_executable(k8tma_reads k8tma_reads.cpp)
target_link_libraries(k8tma_reads PRIVATE fp4_engine fp4_json)
target_compile_definitions(k8tma_reads PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")
