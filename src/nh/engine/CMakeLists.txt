# src/nh/engine - fp4::Engine (src/server/engine_api.h) on nh::Model: the request loop, the conversation cache, the
# requests' rules (grammar, call names) and the memory plan. The machine's memory figures come from src/gpu and
# src/engine, whose other files belong to the Qwen4 engine and are not built here.
if(WIN32)
    set(FP4_NH_MACHINE ${CMAKE_SOURCE_DIR}/src/gpu/device.cpp ${CMAKE_SOURCE_DIR}/src/gpu/counters.cpp)
else()
    set(FP4_NH_MACHINE ${CMAKE_SOURCE_DIR}/src/gpu/device.cpp ${CMAKE_SOURCE_DIR}/src/gpu/device_linux.cpp)
endif()
# The rules and the host tier's books: no CUDA calls, so tests/nh/engine links them alone.
add_library(fp4_nh_rules STATIC constraint.cpp constraint.h host_tier.h)
target_link_libraries(fp4_nh_rules PUBLIC fp4_grammar fp4_chat CUDA::cudart_static)

add_library(fp4_nh_engine STATIC engine.cpp plan.cpp setup.h ${FP4_NH_MACHINE} ${CMAKE_SOURCE_DIR}/src/engine/memplan.cpp)
target_link_libraries(fp4_nh_engine PUBLIC fp4_nh fp4_nh_rules fp4_json)
if(WIN32)
    target_link_libraries(fp4_nh_engine PUBLIC pdh dxgi powrprof advapi32 iphlpapi psapi)
endif()
