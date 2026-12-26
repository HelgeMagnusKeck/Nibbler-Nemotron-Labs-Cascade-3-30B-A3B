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
#include "src/nh/batch.h"
#include "src/nh/dflash/dflash_k.h"
#include "src/nh/machine.h"
#include "src/nh/nh.h"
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
    int prefill_rows = kPromptChunkRows;   // prompt path: rows per chunk (0: prompts go token by token); each chunk
                                           // streams the cold experts once: 16384 against 8192 (2026-12-22, adaptive
                                           // set) 9.9K 5,045 / 3,941 tok/s, 16K 4,956 / 4,638, 32K 4,421 / 4,154,
                                           // decode the same with 25 fewer GPU experts; 32768: 32K 4,268, decode -1 %
    int prefill_slots = kPromptSlots;      // prompt path: staging slots for streamed experts
    int prefill_batch_rows = kPromptBatchRows;   // prompt path: compact expert rows per batch (0: prefill_rows)
    int prefill_sub_rows = 0;              // prompt path: rows of Mamba / attention / shared sub-chunks (0: machine.h)
    int prefill_cpu_rows = 4096;           // prompt path: chunks up to this many rows share cold experts with the cores
    float prefill_stream_frac = -1;        // prompt path: such chunks' streamed share of cold experts (<0: by size)
    bool prompt_f16_sums = true;           // prompt path: matrix products summed per 64 inputs in f16 (prefill_run.h)
    bool prompt_f8 = kPromptF8;            // prompt path: the products in the FP8 form (prefill_run.h Sizes::f8)
    bool prompt_moe4 = false;              // prompt path, N1X: the MoE products' X as plain NVFP4 (Sizes::moe4)
    bool prompt_attn4 = false;             // prompt path, N1X with kv8: attention in 8 bits (Sizes::attn4)
    bool prompt_pv16 = true;               // prompt path: attention sums P V in FP16 (prefill_run.h Sizes::pv16)
    bool prompt_k8 = true;                 // prompt path with kv8 and pv16: attention's Q K in int32 on the K codes
                                           // (prefill_run.h Sizes::k8)
    bool kv8 = true;                       // the KV cache as int8 codes times a power of two per 64 values (kv8.cuh):
                                           // 528 bytes a position instead of 1,024
    int prefill_min = kPromptMin;          // shorter prompts: the verify graphs, 8 rows a launch (4070, 2026-12-22: 57 / 128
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
    std::filesystem::path draft_model;     // the DFlash 2 drafter's folder (dflash/dflash.h); empty: none
    int slots = 1;                         // sequences kept side by side (Model::use, Model::batch), up to kMaxSlots:
                                           // each has max_ctx positions of K and V and its Mamba states. kRowSteps only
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

// The memory a start takes, by part, in bytes: what Model::plan() computes from the options and what a loaded model
// holds (Model::memory()); both come out of the same lines of load(), so they cannot drift apart.
struct MemoryUse {
    // The GPU's one block, and the draft model's beside it; `device` is the sum of the parts.
    uint64_t dense = 0;                    // the matrices, vectors, routers and expert tables of all layers
    uint64_t experts = 0;                  // the routed experts' blocks (the adaptive set's spares counted in)
    uint64_t kv = 0;                       // K and V for max_ctx positions, of every slot
    uint64_t states = 0;                   // the live sequences' Mamba states
    uint64_t prompt = 0;                   // the prompt path's workspace
    uint64_t work = 0;                     // decode's work buffers, the ids by position
    uint64_t drafter = 0;                  // ModelOptions::draft_model: weights, K and V, work
    uint64_t device = 0;
    uint64_t reserve = 0;                  // left free on the GPU (ModelOptions::reserve_mib)
    uint64_t least = 0;                    // the smallest `device` these options start with (every expert on the GPU
                                           // where the build has no core pool)
    // Pinned system RAM.
    uint64_t embedding = 0;
    uint64_t cold_experts = 0;             // the routed experts the GPU does not hold
    uint64_t buffers = 0;                  // the prompt path's and the handoff's
    uint64_t drafter_pinned = 0;           // the draft model's selector tables
    uint64_t staging = 0;                  // held during the load only, not in `pinned`
    uint64_t pinned = 0;                   // embedding + cold_experts + buffers + drafter_pinned
    int gpu_experts = 0, ram_experts = 0;
    int kv_position = 0;                   // bytes of K and V a position takes, all attention layers together
    std::string error;                     // plan(): why load() would refuse; empty: it would load
};

// The recurrent state of a sequence at one position (the Mamba conv and SSM states, 50 MB) in pinned host memory, and
// the logits the token after it was chosen from, so that a prompt that ends there needs no reading at all.
// The KV cache is not copied: it is valid for a restore as long as the cache still holds the same ids before
// `position` (the caller checks that against the ids it fed).
class StateSnapshot {
public:
    StateSnapshot() = default;
    ~StateSnapshot();
    StateSnapshot(StateSnapshot&& o) noexcept : position(o.position), draw(o.draw), host_(o.host_) { o.host_ = nullptr; o.position = -1; }
    StateSnapshot& operator=(StateSnapshot&& o) noexcept;
    StateSnapshot(const StateSnapshot&) = delete;
    StateSnapshot& operator=(const StateSnapshot&) = delete;
    int position = -1;              // -1: empty
    uint32_t draw = 0;              // the draw (SampleParams::step) that chose the token after it
    static uint64_t bytes();        // of its pinned buffer, in whole pieces as the driver pins them
    bool allocated() const { return host_ != nullptr; }

private:
    friend class Model;
    uint8_t* host_ = nullptr;
};

class Model {
public:
    static Result<std::unique_ptr<Model>> load(const ModelOptions& opt);
    // What load() would take with `free_bytes` free on the GPU: the checkpoint's headers are read, nothing is
    // allocated and CUDA is not called.
    static Result<MemoryUse> plan(const ModelOptions& opt, uint64_t free_bytes);
    const MemoryUse& memory() const;       // as loaded
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const LoadReport& report() const;

    // Several sequences (ModelOptions::slots). Everything below but batch() is about the one use() chose last (after a
    // load: slot 0) and is what it is with one slot: the same graphs, the same numbers. batch() leaves none chosen.
    int slots() const;
    Result<void> use(int slot);
    // One step for several of them, each with drafts or without, together a row count of batch_graph()'s. Part p
    // then got its first p.kept drafts and one token more: token i with its logprob is batch_sample(p.row0 + i).
    // Up to kMaxRows rows in total the numbers are those of step(), bit for bit.
    Result<void> batch(std::span<BatchPart> parts);
    const SampleOut& batch_sample(int row) const;
    Result<void> batch_logits(int row, std::vector<float>& out);   // of the last batch(), as logits()
    Result<void> set_next(int slot, int token);                    // for any slot, chosen or not
    // The first n positions of another slot into the chosen one: K, V and ids. A snapshot at n then goes on from there.
    Result<void> copy_from(int slot, int n);

    // Forgets the sequence: states zeroed, position 0.
    Result<void> reset();
    // Reads the prompt (the prompt path in chunks, or token by token through the decode graph when it is shorter than
    // prefill_min) and returns the next token, chosen by the sampling parameters. more: how many ids of the prompt
    // follow in further calls (the draft model takes in the last 4,096 rows of the whole prompt only).
    Result<int> prefill(std::span<const int32_t> ids, int more = 0);
    // One decode step after the last token; returns the next token.
    Result<int> step();
    // Speculation: one step of k + 1 rows (k = drafts.size(), 1 .. max_draft_rows() - 1) checks the drafts as the tokens
    // after the one returned last. Appends to `out` the leading drafts the sampler chose itself and then its own next
    // token (1 .. k + 1 tokens); the model is then where step() would have left it after returning each of them
    // (the Mamba states rolled back and advanced by the kept rows). Needs the prompt path (prefill_rows > 0).
    Result<void> verify(std::span<const int32_t> drafts, std::vector<int32_t>& out);
    // The most rows of a verify step on this machine: the last token and its drafts.
    static constexpr int max_draft_rows() { return kCopyRows; }
    void prompt_exact_parts(int parts);   // PrefillRunner::exact_parts, for measurements
    int most_rows() const;   // the same with the prompt path's sizes this model was loaded with
    // With ModelOptions::draft_model: the drafter's 7 tokens after the one returned last, each with its confidence.
    // Valid until the next call.
    bool has_drafter() const;
    Result<const df::Out*> draft();
    // The same for several slots in one pass, before a batch(): out[i] for slots[i].
    Result<void> draft(std::span<const int> slots, std::span<df::Out> out);
    // The sampler's answer for token i (0-based) of the last verify()'s `out`.
    const SampleOut& verify_sample(int i) const;
    // Verify steps so far: their count, host seconds in the prompt path's part, of them blocked on the GPU.
    void verify_stats(int& calls, double& run_s, double& wait_s) const;
    // With `on`, the next verify steps run as graphs with a clock stamp after every stage (a few percent slower);
    // verify_profile() is the table of where their time went, by rows.
    void profile_verify(bool on);
    std::string verify_profile() const;
    // The sampler's parameters for the next steps (src/nh/sample/sample.h; greedy after load). Synchronous.
    Result<void> set_sampling(const SampleParams& p);
    // The last chosen token with its logprob and the most likely tokens (as many as top_logprobs asked for).
    const SampleOut& last_sample() const;
    int position() const;
    int position(int slot) const;
    // Copies the recurrent state at the current position into `s` (allocates its pinned buffer once).
    Result<void> save(StateSnapshot& s);
    // Continues from `s`: states copied back, position = s.position.
    Result<void> restore(const StateSnapshot& s);
    // Right after restore(s): the token after s, chosen again from its logits by `p` (whose step is s.draw's: the same
    // parameters and seed give the token prefill() gave), as prefill() returns one.
    Result<int> choose_again(const StateSnapshot& s, SampleParams p);
    // The ids of positions p0 .. as the sampler's penalties read them, for K and V that kv_load() brought back.
    Result<void> put_ids(int p0, std::span<const int32_t> ids);
    // The K and V entries of positions [p0, p1) copied to `host` (pinned, MemoryUse::kv_position bytes a position) or
    // back: position-independent blocks, so a block may be read back alone. `host` holds each layer's K and V apart;
    // both calls must name the same range. Synchronous unless `wait` is false (then wait_copies() before the memory is
    // used). Reading back does not move the position: restore() a snapshot after it.
    Result<void> kv_save(int p0, int p1, uint8_t* host, bool wait = true);
    Result<void> kv_load(int p0, int p1, const uint8_t* host, bool wait = true);
    Result<void> wait_copies();
    // The logits the last token was chosen from (131072 floats), copied to the host; row >= 0: those of that row of the
    // last verify step.
    Result<void> logits(std::vector<float>& out, int row = -1);
    // The next step reads `token` instead of the one the sampler chose (teacher forcing, for tests).
    Result<void> set_next(int token);
    // The N1X's plain step in one of its two forms: true (after load) step.cu's chain of overlapping kernels, false
    // kernels.cu's kernels one after another. The same output bit for bit; for tests and measurements.
    Result<void> use_chain(bool on);
    // Decodes `tokens` more steps with an event after every stage; returns a table of where the GPU's time goes per
    // token, beside the time the stage's bytes need at the N1X's 272 GB/s.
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
