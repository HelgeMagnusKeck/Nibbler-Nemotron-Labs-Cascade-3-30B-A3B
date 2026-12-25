# src/nh/engine - fp4::Engine (src/server/engine_api.h) on nh::Model: the request loop and the conversation cache.
add_library(fp4_nh_engine STATIC engine.cpp)
target_link_libraries(fp4_nh_engine PUBLIC fp4_nh)
