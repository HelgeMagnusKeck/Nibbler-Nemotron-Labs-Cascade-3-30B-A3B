# probe.cmake - a bound-probe build (src/gpu/probe.h, docs/LEVERS.md 62): deliberately broken kernel forms compiled
# in, switched at run time (batch_probe rounds probes=...). Never for serving. Use:
#   set NIBBLER_CMAKE_ARGS=-DCMAKE_PROJECT_INCLUDE=<tree>/src/gpu/probe.cmake
#   build.cmd <name> all
add_compile_definitions(NIBBLER_PROBE)
