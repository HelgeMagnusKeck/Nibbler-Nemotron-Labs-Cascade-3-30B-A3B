# The server component: the HTTP API of S14 on fp4_net, fp4_chat and fp4_grammar (structured output), the engine
# interface (engine_api.h), the FakeEngine that stands in for src/engine, images and video (vision.cpp on fp4_media;
# http(s) URLs fetched with WinHTTP in fetch.cpp, on Linux with the system's libcurl in fetch_linux.cpp, from public
# addresses only unless --image-fetch-private (fetch_guard.cpp, both systems); the GPU tower
# in gpu_tower.cpp, nibbler.exe only), the dashboard page and nibbler.exe (Linux: nibbler).

# The dashboard page (GET /, /dashboard) is compiled in: embed.cmake writes its bytes into a generated header.
set(FP4_DASHBOARD_H "${CMAKE_CURRENT_BINARY_DIR}/generated/dashboard_html.h")
add_custom_command(
    OUTPUT "${FP4_DASHBOARD_H}"
    COMMAND "${CMAKE_COMMAND}" "-DIN=${CMAKE_CURRENT_SOURCE_DIR}/dashboard.html" "-DOUT=${FP4_DASHBOARD_H}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/embed.cmake"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/dashboard.html" "${CMAKE_CURRENT_SOURCE_DIR}/embed.cmake"
    COMMENT "Embedding the dashboard page"
    VERBATIM)

add_library(fp4_server STATIC
    server.cpp
    generate.cpp
    monitor.cpp
    agents.cpp
    fake_engine.cpp
    util.cpp
    dialects.cpp
    tool_order.cpp
    writers.cpp
    vision.cpp
    fetch.cpp
    fetch_guard.cpp
    tool_images.cpp
    structured.cpp
    options.cpp
    options.h
    vision.h
    fetch.h
    fetch_guard.h
    tool_images.h
    structured.h
    dialects.h
    tool_order.h
    writers.h
    server.h
    api.h
    job.h
    monitor.h
    agents.h
    util.h
    engine_api.h
    fake_engine.h
    dashboard.html
    "${FP4_DASHBOARD_H}"
)
target_include_directories(fp4_server PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
if(WIN32)
# iphlpapi: this machine's interface addresses (fetch_guard.cpp); normaliz: IdnToAscii for international host names
target_link_libraries(fp4_server PUBLIC fp4_net fp4_chat fp4_grammar fp4_json fp4_text fp4_media bcrypt synchronization winhttp
                                        iphlpapi normaliz)
else()
    # The download of fetch.cpp: libcurl as the system has it (libcurl4-openssl-dev to build), linked dynamically.
    find_package(CURL REQUIRED)
    target_sources(fp4_server PRIVATE fetch_linux.cpp fetch_linux.h)
    target_link_libraries(fp4_server PUBLIC fp4_net fp4_chat fp4_grammar fp4_json fp4_text fp4_media CURL::libcurl)
endif()

# The real engine and the GPU tower when src/engine and src/vision are part of the build (generator expressions:
# they are added after this folder).
add_executable(nibbler main.cpp $<$<TARGET_EXISTS:fp4_vision>:${CMAKE_CURRENT_SOURCE_DIR}/gpu_tower.cpp> gpu_tower.h)
# The Cascade fork: fp4_nh_engine (src/nh/engine, Nemotron-H with the experts in system RAM) is the engine.
target_link_libraries(nibbler PRIVATE fp4_server $<TARGET_NAME_IF_EXISTS:fp4_engine> $<TARGET_NAME_IF_EXISTS:fp4_nh_engine>
                                      $<TARGET_NAME_IF_EXISTS:fp4_vision>)
target_compile_definitions(nibbler PRIVATE $<$<OR:$<TARGET_EXISTS:fp4_engine>,$<TARGET_EXISTS:fp4_nh_engine>>:FP4_WITH_ENGINE>
                                           $<$<TARGET_EXISTS:fp4_nh_engine>:FP4_WITH_NH>
                                           $<$<TARGET_EXISTS:fp4_vision>:FP4_WITH_VISION>)
