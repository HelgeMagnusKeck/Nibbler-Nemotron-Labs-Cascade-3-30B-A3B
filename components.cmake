# Every component folder of the project, in the order they are added. A component is a folder with its own
# CMakeLists.txt. Only the orchestrator edits this list; a new component is built with
#   build.cmd <name> <its folder>[+<the folders it needs>]
# until it is listed here.
# The Cascade fork (Nemotron-Labs-Cascade-3 on an RTX 4070 Laptop, 8 GB, and on the RTX Spark N1X): the Qwen4 engine
# and its kernels
# (src/gpu, src/load, src/kern/*, src/vision, src/engine and their tests) are not built; src/nh is the model.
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
    tests/grammar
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
    tests/nh/dflash
    src/nh
    src/nh/engine
    tests/nh/engine
    tests/nh/step
    tests/nh/fattn
)
# The laptop's core pool and its lab: its cores, its PCIe link and its clocks (AVX-VNNI kernels). The lab is Windows only.
if(NIBBLER_MACHINE STREQUAL "rtx4070")
    list(APPEND FP4_ALL_COMPONENTS tests/nh/cores)
    if(WIN32)
        list(APPEND FP4_ALL_COMPONENTS lab/hw)
    endif()
endif()
