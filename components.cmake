# Every component folder of the project, in the order they are added. A component is a folder with its own
# CMakeLists.txt. Only the orchestrator edits this list; a new component is built with
#   build.cmd <name> <its folder>[+<the folders it needs>]
# until it is listed here.
# The Cascade fork (Nemotron-Labs-Cascade-3 on an RTX 4070 Laptop, 8 GB, and on the RTX Spark N1X): the Qwen4 engine
# and its kernels
# (src/gpu, src/load, src/kern/*, src/vision, src/engine and their tests) are not built; src/nh is the model.
# src/grammar is built because the server links it, but it is Qwen4's: it compiles nothing for Cascade-3's
# vocabulary (structured output is refused, engine_api.h Engine::grammar), so tests/grammar is not built.
set(FP4_ALL_COMPONENTS
    src/json
    tests/json
    src/net
    tests/net
    src/text
    tests/text
    src/chat
    tests/chat
    src/grammar
    src/media
    tests/media
    src/server
    tests/server
    src/model
    src/nh/gemm
    tests/nh/gemm
    src/nh/fattn
    src/nh/sample
    tests/nh/sample
    tests/nh/spec
    tests/nh/ssd
    src/nh
    src/nh/engine
    tests/nh/fattn
)
# The laptop's lab: its cores, its PCIe link and its clocks (AVX-VNNI kernels).
if(NIBBLER_MACHINE STREQUAL "rtx4070")
    list(APPEND FP4_ALL_COMPONENTS lab/hw)
endif()
