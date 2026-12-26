// machine.h - what differs between the two machines the engine is built for (CMakeLists.txt, NIBBLER_MACHINE): the
// RTX 4070 laptop (36 SMs, 8 GB: some experts run on the cores or are streamed) and the RTX Spark N1X (48 SMs, memory
// for all of them: nothing does). The engine itself asks only whether every expert found room on the GPU
// (model.cpp `cores`). Plain C++, includable by nvcc.
#pragma once

namespace fp4::nh {

#ifdef NIBBLER_N1X
inline constexpr int kSMs = 48;
inline constexpr bool kHasCorePool = false;   // cpu_moe.cpp is AVX-VNNI: not built, every expert must fit on the GPU
// Verify steps (Model::verify): the most token rows of one, the last token and its drafts; above 8 for long copies.
// 128: a row more costs 0.4 ms there, 1.4K context (nh-run --rows-bench, 2026-12-26: 60 ms for 64, 84 for 128).
// kRowSteps: from verify.h's kernels, which need every expert on the GPU and keep rows for the Mamba states instead of
// copying those.
inline constexpr int kVerifyRows = 128;
inline constexpr bool kRowSteps = true;
// The most rows of any verify step; the laptop's above kVerifyRows go through the prompt path (Model::verify).
inline constexpr int kCopyRows = kVerifyRows;
// The prompt path's sizes (prefill_run.h Sizes). Nothing is streamed, so a batch need not wait for copies and a
// layer's experts run in one or two batches; no staging slots but the one the arithmetic needs.
// Sweeps of 2026-12-25, tok/s: 8K (the FP8 form of before) with sub-chunks of 1024 / 4096 / 8192 rows 11,100 / 11,600 /
// 12,800, 32K with 4096 / 8192 / 16384 12,620 / 12,850 / 12,910; 32K with batches of 24576 / 49152 / 98304 rows 11,340 / 12,850 /
// 12,350; chunks of 32768 rows no faster than 16384. kPromptMin (shorter prompts: the verify graphs, 8 rows a launch):
// the verify graphs read 310-326 tok/s at any length, the prompt path 292 at 8 tokens, 366 at 12, 419 at 16, 645 at
// 32, 1,074 at 64.
inline constexpr int kPromptChunkRows = 16384, kPromptSubRows = 8192, kPromptBatchRows = 49152, kPromptSlots = 1,
                     kPromptCombine = 2, kPromptMin = 12;
inline constexpr bool kPromptF8 = true;   // the prompt path's products in the FP8 form (prefill_run.h Sizes::f8)
#else
inline constexpr int kSMs = 36;
inline constexpr bool kHasCorePool = true;
inline constexpr int kVerifyRows = 8;
inline constexpr bool kRowSteps = false;
inline constexpr int kCopyRows = 256;
inline constexpr int kPromptChunkRows = 16384, kPromptSubRows = 1024, kPromptBatchRows = 8192, kPromptSlots = 32,
                     kPromptCombine = 4, kPromptMin = 48;
// Exact here: after an FP8 read the replies that repeat a file drop lines and change words (LEVERS.md, "The laptop's levers, finished").
inline constexpr bool kPromptF8 = false;
#endif

}  // namespace fp4::nh
