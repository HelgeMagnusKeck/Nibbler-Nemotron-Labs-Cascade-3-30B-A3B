// model.h - Nemotron-H (Cascade-3) on this laptop: loads the NVFP4 checkpoint (dense matrices quantised to 4-bit
// R8 on the GPU, routed experts repacked to R8 - the hottest on the GPU, the rest in pinned system RAM for the
// cores), owns the states, and runs one decode step as a CUDA graph with the cores serving the cold experts.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/gpu/result.h"
#include "src/nh/sample/sample.h"

namespace fp4::nh {

struct ModelOptions {
    std::filesystem::path dir;             // the checkpoint folder (config.json, *.safetensors)
    int max_ctx = 32768;                   // KV cache positions
    std::filesystem::path routing_stats;   // routing_stats.json (tools/ref): which experts the GPU holds; empty: the counts compiled in (routing_counts.h)
    int64_t expert_budget_mib = -1;        // VRAM for routed experts; -1: what is free after everything else, less
                                           // reserve_mib
    bool route_trace = false;              // keep decode's expert choices per position (decode_trace): ~9 MB at 64K
    int64_t reserve_mib = 600;             // left free on the GPU (the desktop, the driver)
    int prefill_rows = 16384;              // prompt path: rows per chunk (0: prompts go token by token); each chunk
                                           // streams the cold experts once: 16384 against 8192 (2026-12-22, adaptive
                                           // set) 9.9K 5,045 / 3,941 tok/s, 16K 4,956 / 4,638, 32K 4,421 / 4,154,
                                           // decode the same with 25 fewer GPU experts; 32768: 32K 4,268, decode -1 %
    int prefill_slots = 32;                // prompt path: staging slots for streamed experts
    int prefill_batch_rows = 8192;         // prompt path: compact expert rows per batch (0: prefill_rows)
    int prefill_sub_rows = 0;              // prompt path: rows of Mamba / attention / shared sub-chunks (0: 1024)
    int prefill_cpu_rows = 4096;           // prompt path: chunks up to this many rows share cold experts with the cores
    float prefill_stream_frac = -1;        // prompt path: such chunks' streamed share of cold experts (<0: by size)
    bool prompt_f16_sums = true;           // prompt path: matrix products summed per 64 inputs in f16 (prefill_run.h)
    bool prompt_f8 = true;                 // prompt path: the products in the FP8 form (prefill_run.h Sizes::f8)
    bool prompt_pv16 = true;               // prompt path: attention sums P V in FP16 (prefill_run.h Sizes::pv16)
    bool prompt_k8 = true;                 // prompt path with kv8 and pv16: attention's Q K in int32 on the K codes
                                           // (prefill_run.h Sizes::k8)
    bool kv8 = true;                       // the KV cache as int8 codes times a power of two per 64 values (kv8.cuh):
                                           // 528 bytes a position instead of 1,024
    int prefill_min = 48;                  // shorter prompts: the verify graphs, 8 rows a launch (2026-12-22: 57 / 128
                                           // tokens 0.28 / 0.63 s against the prompt path's 0.23 / 0.27 s with the
                                           // cores' share; ~5 ms a row against a ~0.2 s floor; token by token without
                                           // the prompt path)
    bool verify_graph = true;              // verify steps as decode graphs of r rows (false: the prompt path's chunk)
    bool hint = true;                      // the cores read the next MoE layer's guessed cold experts ahead
    // The adaptive hot set (model.cpp swap_tick): during decode the GPU's experts follow what the text chooses. Each
    // step's choices raise a score per expert that halves every adapt_half_life tokens; when a cold expert's score
    // beats the weakest hot one's by adapt_margin, the two trade places (the cold one copied into a free VRAM block,
    // the hot one copied back into the RAM it left: one copy of each). adapt_spares VRAM blocks are kept free for
    // that (each costs one hot expert); 0: the hot set stays as loaded.
    int adapt_spares = 4;
    float adapt_half_life = 64.0f;
    float adapt_margin = 0.5f;
    // The lent tier (model.cpp lend_tick): between prompts the prompt path's idle memory (PrefillRunner::idle_ranges,
    // 578 MB, 103 experts at 16K rows) holds more routed experts, the best by the adaptive scores of those the GPU does
    // not hold. They are copies: their home stays in system RAM, so a prompt drops them for nothing. Needs the adaptive
    // set and the verify graphs. Server A B B A A B (2026-12-23): rewrite +3.2 %, edit +4.5 %, new code and prose
    // within noise, reads unchanged.
    bool lend = true;
                                           // (the next layer's router on the current hidden state, cpu_moe.cpp)
    bool verbose = true;
};

struct LoadReport {
    double seconds = 0;
    int hot_experts = 0, cold_experts = 0;
    double hot_share = 0;                  // of the calibration choices, the share the GPU's experts receive
    uint64_t swaps = 0;                    // adaptive hot set: trades done (Model::report() is read at the time)
    int lent_slots = 0;                    // the lent tier's blocks (ModelOptions::lend)
    uint64_t lends = 0;                    // experts copied into them so far
    uint64_t gpu_bytes = 0, pinned_bytes = 0, prefill_bytes = 0;
};

// The recurrent state of a sequence at one position (the Mamba conv and SSM states, 50 MB) in pinned host memory.
// The KV cache is not copied: it is valid for a restore as long as the cache still holds the same ids before
// `position` (the caller checks that against the ids it fed).
class StateSnapshot {
public:
    StateSnapshot() = default;
    ~StateSnapshot();
    StateSnapshot(StateSnapshot&& o) noexcept : position(o.position), host_(o.host_) { o.host_ = nullptr; o.position = -1; }
    StateSnapshot& operator=(StateSnapshot&& o) noexcept;
    StateSnapshot(const StateSnapshot&) = delete;
    StateSnapshot& operator=(const StateSnapshot&) = delete;
    int position = -1;              // -1: empty

private:
    friend class Model;
    uint8_t* host_ = nullptr;
};

class Model {
public:
    static Result<std::unique_ptr<Model>> load(const ModelOptions& opt);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const LoadReport& report() const;

    // Forgets the sequence: states zeroed, position 0.
    Result<void> reset();
    // Reads the prompt (the prompt path in chunks, or token by token through the decode graph when it is shorter than
    // prefill_min) and returns the next token, chosen by the sampling parameters.
    Result<int> prefill(std::span<const int32_t> ids);
    // One decode step after the last token; returns the next token.
    Result<int> step();
    // Speculation: one step of k + 1 rows (k = drafts.size(), 1 .. kMaxRows - 1) checks the drafts as the tokens
    // after the one returned last. Appends to `out` the leading drafts the sampler chose itself and then its own next
    // token (1 .. k + 1 tokens); the model is then where step() would have left it after returning each of them
    // (the Mamba states rolled back and advanced by the kept rows). Needs the prompt path (prefill_rows > 0).
    Result<void> verify(std::span<const int32_t> drafts, std::vector<int32_t>& out);
    // The sampler's answer for token i (0-based) of the last verify()'s `out`.
    const SampleOut& verify_sample(int i) const;
    // Verify steps so far: their count, host seconds in the prompt path's part, of them blocked on the GPU.
    void verify_stats(int& calls, double& run_s, double& wait_s) const;
    // The sampler's parameters for the next steps (src/nh/sample/sample.h; greedy after load). Synchronous.
    Result<void> set_sampling(const SampleParams& p);
    // The last chosen token with its logprob and the most likely tokens (as many as top_logprobs asked for).
    const SampleOut& last_sample() const;
    int position() const;
    // Copies the recurrent state at the current position into `s` (allocates its pinned buffer once).
    Result<void> save(StateSnapshot& s);
    // Continues from `s`: states copied back, position = s.position.
    Result<void> restore(const StateSnapshot& s);
    // The logits of the last step (131072 floats), copied to the host.
    Result<void> logits(std::vector<float>& out);
    // The next step reads `token` instead of the one the sampler chose (teacher forcing, for tests).
    Result<void> set_next(int token);
    // Decodes `tokens` more steps outside the graph with an event after every stage; returns a table of where the
    // GPU's time goes per token.
    Result<std::string> profile(int tokens);
    // From a fresh sequence: reads ids[0..at) token by token, then runs ids[at] and returns the residual stream after
    // each of the 52 layers at that position ([52][2688]); logits() then holds that position's logits.
    Result<void> trace(std::span<const int32_t> ids, int at, std::vector<float>& resid);
    // From a fresh sequence: runs ids token by token (the decode step) and keeps, per position, the residual stream
    // after each of the given layers ([n][layers][2688], a drafter's taps) and the token the model chose next.
    Result<void> taps(std::span<const int32_t> ids, std::span<const int> layers, std::vector<float>& out,
                      std::vector<int32_t>& choice);
    // Times: cores' busy seconds and jobs served so far.
    double cpu_busy_seconds() const;
    uint64_t cpu_jobs() const;
    // read-ahead aim: jobs with a hint, experts guessed, needed, guessed and needed
    void hint_stats(uint64_t& jobs, uint64_t& guessed, uint64_t& needed, uint64_t& hit) const;
    std::string cpu_report() const;   // the core pool's job timing (CpuMoe::report)
    std::string prompt_report() const;
    std::string cpu_rows_report() const;   // the cores' share of prompt chunks (CpuMoe::rows_report)
    // How often plain decode steps chose each expert since loading ([23][128], MoE layers in model order; verify
    // steps and prompts are not counted): calibration counts for the GPU's hot experts (routing_stats.json).
    std::vector<uint32_t> decode_routing() const;
    // Plain decode steps' MoE layers by how many of their 6 experts the GPU held (index 0..6), since loading.
    std::vector<uint32_t> gpu_experts_hist() const;
    // With ModelOptions::route_trace: the experts plain decode steps chose at positions [p0, p1), [n][23][6].
    std::vector<uint8_t> decode_trace(int p0, int p1) const;

private:
    Model();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace fp4::nh
