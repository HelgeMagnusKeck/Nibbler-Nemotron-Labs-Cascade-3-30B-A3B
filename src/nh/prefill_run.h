// prefill_run.h - the prompt path: a prompt in chunks of up to max_rows rows (in sub-chunks of sub_rows where the
// whole chunk is not needed) through the 52 layers with matrix
// products (src/nh/gemm), attention (src/nh/fattn) and the row kernels (prefill.h). Routed experts: the GPU's own
// straight from VRAM, the others streamed from pinned system RAM over PCIe through a ring of staging slots on a copy
// stream, in one fixed order (MoE layer, expert) that runs ahead into the next MoE layer while Mamba and attention
// layers compute. The model (model.cpp) owns the weights and the states and hands them over in PrefillCtx.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/gpu/result.h"
#include "src/nh/kernels.h"
#include "src/nh/machine.h"
#include "src/nh/nh.h"

namespace fp4::nh {

class CpuMoe;
class DFlash;

// One layer's weights on the GPU (the fields of its kind are set).
struct LayerW {
    R8 in_proj, out_proj;          // mamba
    MambaW mw{};
    R8 qkv, o_proj;                // attention (q | k | v rows)
    const uint16_t* router = nullptr; // moe: BF16 [128][2688]
    const float* bias = nullptr;   // [128]
    R8 sh_up, sh_down;
    const float* norm = nullptr;   // [2688]
};

struct PrefillCtx {
    cudaStream_t stream = nullptr;
    const LayerW* layers = nullptr;           // [kLayers]
    const uint16_t* emb = nullptr;            // device address of the mapped BF16 embedding table
    const int* ids = nullptr;                 // device: the token ids by position
    float* conv = nullptr;                    // states, as the decode step keeps them
    float* ssm = nullptr;
    uint16_t* kc = nullptr;
    uint16_t* vc = nullptr;
    // kv8 (kernels.h KvLayer): codes and scales instead of kc, vc; per attention layer max_ctx positions each
    uint8_t* k8 = nullptr;
    uint8_t* v8 = nullptr;
    uint16_t* ks = nullptr;
    uint16_t* vs = nullptr;
    int max_ctx = 0;
    // routed experts, per (MoE layer * 128 + expert): the GPU's own (up, down) or the system RAM block
    const R8Dev* hot_up = nullptr;            // host copies of the GPU's tables, indexed by slot
    const R8Dev* hot_down = nullptr;
    const int16_t* slot = nullptr;            // [23 * 128]: GPU slot or -1
    const uint8_t* const* cold = nullptr;     // [23 * 128]: pinned block (up nib | up scl | down nib | down scl)
    const float* cold_gs_up = nullptr;        // [23 * 128]
    const float* cold_gs_down = nullptr;
    // chunks of at most kMaxRows rows (verify steps) hand the cold experts to the cores as the decode step does:
    // device addresses of the mapped job and answer, the handoff counter, the device copy of `slot`; null: never
    MoeJob* job = nullptr;
    const MoeDone* done = nullptr;
    uint32_t* counter = nullptr;
    const int16_t* slot_dev = nullptr;
    // chunks of at most Sizes::cpu_max_rows rows hand each layer's least chosen cold experts to the cores (expert by
    // expert, cpu_moe.h RowsJob) instead of streaming them: the pool, and each cold expert's rank among its layer's
    // cold experts by calibration count (0: chosen most; -1: the GPU's own). Null: everything streamed.
    CpuMoe* cpu = nullptr;
    const int16_t* cold_rank = nullptr;
    const double* calib = nullptr;            // [23 * 128] calibration choice counts (the share's prior; null: even)
    DFlash* drafter = nullptr;                // reads the hidden states after some layers (dflash/dflash.h); null: none
};

class PrefillRunner {
public:
    struct Sizes {
        int max_rows = 8192;     // rows per chunk: the MoE layers run over all of them (one pass over the cold experts)
        int sub_rows = kPromptSubRows;   // rows per sub-chunk of Mamba, attention, the norms, the router and the shared expert
        int max_batch_rows = 0;  // compact expert rows per batch (an expert's rows are split across batches); 0: max_rows
        int slots = 32;          // staging slots for streamed experts
        // The FP8 form: the fp16 outputs of batches with up to combine_batches * max_batch_rows rows (more where the
        // union region has room) are added to x in one pass: combine is bandwidth-bound, and a token's x row is read
        // and written once per group instead of once per batch. nh-run warm, A B B A A B (2026-12-22): 2 against 1
        // 16K / 32K +1.3 / +1.3 %, 4 against 2 +1.7 / +1.8 %, 8 against 4 +0.5 / +0.7 %; but each batch's 44 MB
        // is ~8 GPU experts fewer and decode loses ~0.03 % per expert (cb 2 against 8: 94.7 against 93.3 tok/s).
        int combine_batches = kPromptCombine;
        // the matrix products' sums per stage of 64 inputs in f16 (src/nh/gemm/gemm.h GemmAcc): A B on 2026-12-22,
        // warm runs, 8K / 16K prompts 3,976 / 3,797 tok/s with f32 sums against 4,408 / 4,192
        bool f16_sums = true;
        // The products in the FP8 form (gemm.h gemm_r8_f8: X and the weights as e4m3, 1.6-1.9x faster, ~3.6 % RMS
        // error per product) on every chunk but verify steps, the experts' outputs in fp16. Its buffers replace xh
        // and the f32 outputs: ~60 MB less at 16K rows (23 more GPU experts). The model's default (Options::prompt_f8).
        bool f8 = false;
        // The N1X's form of f8 takes X as two 4-bit terms (gemm_n4.h). true: the MoE layers' products (experts and
        // shared expert, up and down) take only the first one, half the tensor work: a plain NVFP4 X for them.
        bool moe4 = false;
        // The N1X, with kv8 and f8: attention in 8 bits (fattn.h attn_prefill_e4), 1.4-1.6 times as fast; verify
        // steps keep the exact form.
        bool attn4 = false;
        // Attention sums P V in FP16 per 64 keys (fattn.h attn_prefill_pv16: 1.22-1.29x faster attention).
        bool pv16 = false;
        // The KV cache in kv8 (PrefillCtx::k8): an attention layer's positions are decoded to FP16 for the flash
        // kernel in the union region (unused by attention but for ~18 MB of its ~75), max_ctx * 1 KB.
        bool kv8 = false;
        // With kv8 and pv16: attention reads K as the codes themselves and sums Q K in int32 (fattn.h
        // attn_prefill_k8); only V is decoded (max_ctx * 512 bytes).
        bool k8 = false;
        // Chunks of at most cpu_max_rows rows give part of each layer's cold experts to the cores, which read them
        // from RAM instead of over PCIe (12.5 GB/s) but take ~18 us per row and expert. stream_frac < 0: the share is
        // planned by rows (prefill_run.cpp plan_rows); else the first stream_frac of each layer's cold experts by
        // cold_rank are streamed (A B runs).
        int cpu_max_rows = 4096;
        float stream_frac = -1;
    };
    // GPU bytes for these sizes (allocated by the caller).
    static uint64_t bytes_needed(const Sizes& sz, int max_ctx);
    // Pinned system RAM create() takes for these sizes; `cores`: with the core pool (PrefillCtx::cpu).
    static uint64_t pinned_bytes(const Sizes& sz, bool cores);
    // The parts of that memory nothing reads or writes between run() calls, as (offset, bytes): verify steps and
    // rollback() use only the state copy, zx_keep and a verify step's rows of xbc. The model lends them to routed
    // experts between prompts (model.cpp, the lent tier); they must be free again before run().
    static std::vector<std::pair<uint64_t, uint64_t>> idle_ranges(const Sizes& sz, int max_ctx);
    static Result<std::unique_ptr<PrefillRunner>> create(const PrefillCtx& ctx, const Sizes& sz, uint8_t* gpu, uint64_t bytes);
    ~PrefillRunner();

    // The next runs read and write another sequence: its ids, states, K and V as in PrefillCtx (the rest of `at` is not
    // looked at).
    void point(const PrefillCtx& at);
    // Rows at positions [p0, p0 + n) (ids already in ctx.ids) through all layers; leaves the final hidden state of
    // the last row, before the final norm, in last_x (device fp32 [2688]). Synchronises the stream at the end.
    Result<void> run(int p0, int n, float* last_x);
    // A verify step: n <= kMaxRows rows at [p0, p0 + n) with the cold experts on the cores (ctx.job), no streaming;
    // first copies the Mamba states into the staging slots (unused without streaming) and keeps each Mamba layer's
    // in_proj output, for rollback(). Leaves the final hidden states (before the final norm) of all n rows at
    // hidden(). Does not synchronise.
    Result<void> run_small(int p0, int n);
    const float* hidden() const;   // [n][2688] fp32, device
    // A verify step of more rows (kMaxRows < n <= wide_rows()) as a prompt's chunk: cold experts streamed or shared with
    // the cores, but every product in the exact form, summed in f32. The Mamba states before it and what the scans read
    // are kept in memory such a chunk leaves unused, for rollback_wide(). The model takes the lent tier back first.
    // Does not synchronise.
    Result<void> run_wide(int p0, int n);
    void rollback_wide(int rows);   // rollback() after run_wide()
    void exact_parts(int parts);    // the FP8 form's parts to compute exactly (measurements): prefill_run.cpp `exact`
    int wide_rows() const;          // 0: the sizes leave no room for it
    // After run_wide(): the logits of its rows [r0, r0 + r), r <= head_rows(), in memory that the next call reuses.
    const float* head(const float* norm, const R8& lm_head, int r0, int r);
    int head_rows() const;
    // After a verify step of which only the first `rows` rows are kept: the Mamba states as they were before it,
    // advanced by those rows from their kept in_proj outputs. Attention needs nothing: later rows overwrite the
    // cache entries past the kept ones before anything reads them. Does not synchronise.
    void rollback(int rows);
    // For the model's own verify graph (model.cpp), which writes what rollback() reads: where the Mamba states are
    // copied before a verify step (null when the staging slots are too few for them), and the in_proj outputs
    // [Mamba layer][kMaxRows][10304] fp32.
    uint8_t* state_copy() const;
    float* zx_keep() const;

    struct Stats {
        double seconds = 0, copy_gb = 0;
        int chunks = 0, batches = 0;
        // verify steps: calls, host seconds inside run_small, of them blocked on the GPU (stream and counts syncs)
        int small = 0;
        double small_s = 0, small_wait_s = 0;
        int cpu_chunks = 0;            // chunks that shared cold experts with the cores
        double cpu_stream_frac = 0;    // the last such chunk's streamed share
    };
    const Stats& stats() const;
    // NIBBLER_PREFILL_PROF=1 at create(): the stream time of each phase over all chunks so far; else empty.
    std::string report() const;

private:
    PrefillRunner();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace fp4::nh
