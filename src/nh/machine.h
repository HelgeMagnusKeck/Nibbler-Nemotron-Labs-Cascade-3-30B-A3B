// machine.h - what differs between the two machines the engine is built for (CMakeLists.txt, NIBBLER_MACHINE): the
// RTX 4070 laptop (36 SMs, 8 GB: some experts run on the cores or are streamed) and the RTX Spark N1X (48 SMs, memory
// for all of them: nothing does). The engine itself asks only whether every expert found room on the GPU
// (model.cpp `cores`). Plain C++, includable by nvcc.
#pragma once

namespace fp4::nh {

#ifdef NIBBLER_N1X
inline constexpr int kSMs = 48;
inline constexpr bool kHasCorePool = false;   // cpu_moe.cpp is AVX-VNNI: not built, every expert must fit on the GPU
#else
inline constexpr int kSMs = 36;
inline constexpr bool kHasCorePool = true;
#endif

}  // namespace fp4::nh
