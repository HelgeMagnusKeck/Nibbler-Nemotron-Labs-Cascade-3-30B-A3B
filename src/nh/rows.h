// rows.h - a step of 2 to 8 token rows (kMaxRows) on the RTX Spark N1X as one chain of programmatic dependent launches
// (rows.cu): what step.h does for one token, for the last token and its drafts. Every number is the plain step's, bit for
// bit. A weight is read once for all rows, an expert once for the rows that chose it.
//
// The Mamba states: the step does not know which of its rows will be kept, so it leaves the states before itself. Its rows
// lie in step.h's log behind the waiting ones, and in `raw` for the conv; the host counts the kept ones (StepIn), and the
// next step, of one row or several, takes them in as it reads the states.
//
// The rows can also be those of several sequences (batch.h). Only the kernels of a Mamba layer in front of out_proj then
// have to know whose row is whose (rows_in_proj, rows_ssm with a SlotMamba); slots.h has the embedding and the attention.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "src/nh/kernels.h"
#include "src/nh/nh.h"
#include "src/nh/slots.h"
#include "src/nh/step.h"
#include "src/nh/verify.h"

namespace fp4::nh {

// Counts of finished parts and marks in GPU memory, kRowWords for every layer and for the head. Zero at first and never
// reset: a step adds the same number to every count it uses, whatever its rows, and one to tick at its end.
inline constexpr int kRowWords = 8, kRowSyncWords = kRowWords * (kLayers + 2);
struct RowSync {
    uint32_t* mem;   // [kRowSyncWords], tick first
    uint32_t* tick() const { return mem; }
    uint32_t* layer(int l) const { return mem + kRowWords * (l + 1); }
};

// An expert and up to kUnitRows of the rows that chose it (choice c = row * kTopK + k); up to kMaxRows * kTopK of them.
inline constexpr int kUnitRows = 4;
struct RowUnit {
    int slot, n, at[kUnitRows];   // at: from n on the last one again
};
struct RowSel {
    int* ids;          // [rows * kTopK] the experts, best first
    float* wts;        // [rows * kTopK]
    RowUnit* units;    // an expert's units one after another
    int* n_units;
};

// Drafts into ids and *prompt_end behind them (verify_begin), the rows' embeddings.
void rows_embed(const uint16_t* table, const VerifyIn* in, int* ids, const int* pos, int* prompt_end, int rows, float* x,
                cudaStream_t s);
// The stages of step.h for `rows` rows; sy: the layer's words. xs [rows][w.k] holds a product's scaled inputs.
void rows_in_proj(const R8& w, const float* norm, const MambaW& m, int rows, const float* x, float* xs, float* conv_state,
                  float* raw, float* zs, float* log, const StepIn* in, const RowSync& sync, int layer, cudaStream_t s);
void rows_ssm(const MambaW& m, int rows, const float* log, const StepIn* in, float* ssm_state, float* y, const RowSync& sync,
              int layer, cudaStream_t s);
void rows_in_proj(const R8& w, const float* norm, const MambaW& m, int rows, const float* x, float* xs, float* zs,
                  const SlotMamba& at, const BatchTab* tab, const RowSync& sync, int layer, cudaStream_t s);
void rows_ssm(const MambaW& m, int rows, const SlotMamba& at, const BatchTab* tab, float* y, const RowSync& sync, int layer,
              cudaStream_t s);
void rows_out_proj(const R8& w, const MambaW& m, int rows, const float* y, const float* zs, float* xs, float* x,
                   const RowSync& sync, int layer, cudaStream_t s);
void rows_qkv(const R8& w, const float* norm, int rows, const float* x, float* xs, float* qkv, const RowSync& sync, int layer,
              cudaStream_t s);
void rows_o_proj(const R8& w, int rows, const float* in, float* xs, float* x, const RowSync& sync, int layer, cudaStream_t s);
void rows_moe_start(const uint16_t* router, const R8& sh_up, const float* norm, int rows, const float* x, float* xs,
                    float* rlog, float* shh, const RowSync& sync, int layer, cudaStream_t s);
void rows_moe_up(const float* rlog, const float* bias, const int16_t* gpu_slot, const ExpertPool& ex, int rows, const float* xs,
                 const R8& sh_down, const float* shh, float* hh, float* sho, const RowSel& sel, const RowSync& sync, int layer,
                 cudaStream_t s);
void rows_moe_down(const ExpertPool& ex, int rows, const float* hh, const float* sho, const RowSel& sel, float* x,
                   const RowSync& sync, int layer, cudaStream_t s);
void rows_head(const R8& w, const float* norm, int rows, const float* x, float* xs, float* logits, const RowSync& sync,
               cudaStream_t s);

}  // namespace fp4::nh
