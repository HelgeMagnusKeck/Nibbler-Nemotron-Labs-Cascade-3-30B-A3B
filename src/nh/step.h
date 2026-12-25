// step.h - the plain one-token step on the RTX Spark N1X (step.cu): the layers' kernels as one chain of programmatic
// dependent launches. Each product loads its first weights while the kernels before it still run, so the memory stays
// busy across the short, dependent stages between two products. The numbers are those of kernels.cu's step, bit for bit
// (every sum in the same order). Only where every expert is on the GPU; the RTX 4070 keeps kernels.cu's step.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "src/nh/kernels.h"
#include "src/nh/nh.h"

namespace fp4::nh {

// The experts' blocks lie one after another in GPU memory: slot s at base + s * stride (kExpertBytes of R8, up first);
// up and down are the tables that hold their global scales.
struct ExpertPool {
    const uint8_t* base;
    size_t stride;
    const R8Dev* up;
    const R8Dev* down;
};

// Waits for a part of the kernel before (step.cu part_done): counts in GPU memory, zero at first and never reset. Every
// step adds the same number to each, and the step's last kernel adds one to tick, so tick says what to wait for. All
// steps of a model go through the whole chain, one at a time.
struct StepSync {
    uint32_t* tick;     // steps done
    uint32_t* x_done;   // [kMambaLayers] in_proj's rows for the state step
    uint32_t* r_done;   // [kMoeLayers] the router
    uint32_t* l_done;   // [kMoeLayers] the choice of experts
};
inline constexpr int kStepSyncWords = 1 + kMambaLayers + 2 * kMoeLayers;

// The Mamba states (48 MB for the 23 layers) are read by every step but stored only by some. In between, the tokens'
// inputs to the state step wait in a log, and a step first brings the state it read up to the last token: the same
// operations on the same values as when each token stored it, so the same bits. The log is a ring that plain steps and
// steps of several rows (rows.h) share: a step writes its rows behind the waiting ones, and those of its rows that are
// not kept are simply not counted.
inline constexpr int kStepLog = 16;                     // tokens in a layer's ring: the waiting ones and the running step's
inline constexpr int kStepWait = 8;                     // so many wait at most when a step starts
inline constexpr int kStepLogRow = kMConv + kMHeads;    // floats a token: silu(conv) as mamba_step's xbc, then the dt rows
struct StepIn {      // in mapped host memory; the host writes it only while no step runs
    int32_t pend;    // tokens waiting in the log, 0 .. kStepWait
    int32_t store;   // this step stores the states: a plain step with its own token, one of several rows without its own
    int32_t first;   // the ring's place of the oldest waiting token
    int32_t raw;     // the last step's rows that the conv state lacks: the first `raw` of the layer's raw rows (0: none)
};

// Weights a kernel brings into the L2 for the next one (step.cu Fetch): of `groups` row groups the unit `unit` (2 KB of
// nibbles and their scales), the one behind those the next kernel asks for itself.
struct Ahead {
    const uint8_t* nib;
    const uint8_t* scl;
    int k;   // the matrix's inputs
    int unit, groups;
};
Ahead step_ahead(const R8& w);   // for w as the next kernel's product

void step_embed(const uint16_t* table, const int* ids, const int* pos, float* x, cudaStream_t s);
// Mamba: norm(x) -> in_proj, the conv on its xBC rows (state as mamba_step keeps it): silu(z) to zs [kMInner], the rest to
// the layer's log [kStepLog][kStepLogRow] behind the waiting tokens (raw [kMaxRows][kMConv]: rows.h's conv inputs, see
// StepIn); the state step to y; x += out_proj of y silu(z) through the group
// norm. `layer` counts the Mamba layers.
void step_in_proj(const R8& w, const float* norm, const MambaW& m, const float* x, float* conv_state, const float* raw,
                  float* zs, float* log, const StepIn* in, const StepSync& sync, int layer, const Ahead& next, cudaStream_t s);
void step_ssm(const MambaW& m, const float* log, const StepIn* in, float* ssm_state, float* y, const StepSync& sync, int layer,
              cudaStream_t s);
void step_out_proj(const R8& w, const MambaW& m, const float* y, const float* zs, float* x, const Ahead& next,
                   cudaStream_t s);
// The waiting tokens (`in` as the next step would find it) into the stored states of all layers, for whoever reads the
// states next: m [kMambaLayers], log [kMambaLayers][kStepLog][kStepLogRow], raw [kMambaLayers][kMaxRows][kMConv], the
// states [kMambaLayers][...]. About as long as reading and writing 48 MB.
void step_settle(const MambaW* m, const float* log, const float* raw, const StepIn& in, float* conv_state, float* ssm_state,
                 cudaStream_t s);
// Attention: norm(x) -> q, k, v; x += o_proj of the attention's output (between them attn_step with pdl)
void step_qkv(const R8& w, const float* norm, const float* x, float* qkv, cudaStream_t s);
void step_o_proj(const R8& w, const float* in, float* x, const Ahead& next, cudaStream_t s);
// MoE: norm(x) -> xn, the router and the shared expert's up; the choice, the chosen experts' up and the shared expert's
// down; the experts' down and x += shared + weighted experts. `layer` counts the MoE layers.
void step_moe_start(const uint16_t* router, const R8& sh_up, const float* norm, const float* x, float* xn, float* rlog,
                    float* shh, const StepSync& sync, int layer, const Ahead& next, cudaStream_t s);
void step_moe_up(const float* rlog, const float* bias, const int16_t* gpu_slot, const ExpertPool& ex, const float* xn,
                 const R8& sh_down, const float* shh, float* hh, float* sho, const MoeSel& sel, const StepSync& sync, int layer,
                 cudaStream_t s);
void step_moe_down(const ExpertPool& ex, const float* hh, const float* sho, const MoeSel& sel, float* x, const StepSync& sync,
                   int layer, const Ahead& next, cudaStream_t s);
void step_head(const R8& w, const float* norm, const float* x, float* logits, const StepSync& sync, cudaStream_t s);

}  // namespace fp4::nh
