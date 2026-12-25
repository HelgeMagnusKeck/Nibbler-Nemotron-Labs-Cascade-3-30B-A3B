// gemm.h - the prompt path's (prefill) matrix product for 4-bit R8 weights (src/nh/nh.h): many token rows times one
// R8 matrix, and the grouped form for the routed experts of one MoE layer. FP16 activations, tensor cores (mma.sync
// m16n8k16, f16 x f16 -> f32), the R8 bytes read as stored. Host launchers only; none allocates or synchronises.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "src/nh/nh.h"

namespace fp4::nh {

// What is done with r = gscale * sum_k W[n][k] * X[t][k]:
//   store_f32: Y = r (fp32); store_f16: Y = r (fp16); add_f32: Y += r (fp32);
//   relu2_f16: Y = max(r, 0)^2 as fp16, saturated at 65504 (a value past fp16's range is clamped, never inf).
enum class GemmEpi { store_f32, store_f16, add_f32, relu2_f16 };

// The sums: f32 accumulators throughout (error ~1e-7 of sum |w x|), or every 64 inputs summed in f16 (four roundings
// to f16, at most 2^-9 of their sum |w x|) and then added to f32. f16 runs the tensor cores at twice the rate: 45-52
// against 38-39 TFLOPS on the dense shapes of 8192 rows, 39.4 / 39.0 against 34.6 / 33.7 on the experts of 8192
// tokens; on grouped tiles it ties at 37 % filled (512 tokens: 19.1 / 18.3 against 18.5 / 17.7) and is 8-13 % faster
// from half filled (768 tokens: 26.1 / 24.4 against 23.0 / 22.6), nh_gemm_bench 2026-12-22. The weights enter the
// f16 sums as e2m1 * s * 2^-12 (s the E4M3 block scale): a sum overflows only if the sum over its 64 inputs of
// |x * e2m1 * s| passes 2^28.
enum class GemmAcc { f32, f16 };

// Y[t][n] = epi(gscale * sum_k W[n][k] * X[t][k]) for t < rows (any rows >= 1). W: w.n % 64 == 0, w.k % 64 == 0.
// X: fp16 [rows][ldx], ldx % 8 == 0, 16-byte aligned. Y: fp32 or fp16 [rows][ldy], ldy % 2 == 0, 8-byte aligned.
void gemm_r8(const R8& w, const __half* x, int ldx, int rows, void* y, int ldy, GemmEpi epi, cudaStream_t s,
             GemmAcc acc = GemmAcc::f32);

// Grouped (the routed experts of one MoE layer): compact rows [row0, row0 + rows) use matrix groups[g]; all matrices
// are n x k. The X row of compact row i is gather[i] (gather may be null: row i); Y rows are compact rows.
struct GemmGroup {
    const uint8_t* nib;
    const uint8_t* scl;
    float gscale;
    int row0;
    int rows;
};
// Tile height of the grouped product: a tile is at most this many compact rows of one group (the FP8 form's: F8).
inline constexpr int kGemmTileRows = 64, kGemmTileRowsF8 = 128;
// tiles_dev: ntiles tiles of three ints each, {group, first compact row, row count (0..kGemmTileRows)}; a tile with
// row count 0 is skipped, so a caller that builds the list on the GPU may launch with an upper bound
// (sum over groups of ceil(rows / kGemmTileRows) <= total rows / kGemmTileRows + groups) and pad with empty tiles.
void gemm_r8_grouped(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const __half* x,
                     int ldx, const int* gather_dev, void* y, int ldy, GemmEpi epi, cudaStream_t s,
                     GemmAcc acc = GemmAcc::f32);
// From host copies of the groups (only row0 and rows are read): the tile list in the format above, tiles of at most
// tile_rows rows; returns ntiles.
int gemm_grouped_tiles(const GemmGroup* groups_host, int ngroups, std::vector<int>& tiles_host,
                       int tile_rows = kGemmTileRows);

// The FP8 form (mma.sync m16n8k32 e4m3 -> f16 sums, 1.6-1.9x the f16 form's speed on the prompt path's dense shapes;
// error ~3.6 % RMS of the outputs, from X's e4m3, against ~4e-4): X as e4m3 with a power-of-two scale per row and
// 128 inputs, each weight e2m1 * s rounded to e4m3. k % 64 == 0, n % 8 == 0.
// gemm_quant_x8: X fp16 [rows][ldx] (k inputs, ldx % 4 == 0) -> q e4m3 [rows][k], sx [rows][ceil(k / 128)].
void gemm_quant_x8(const __half* x, int ldx, int rows, int k, uint8_t* q, float* sx, cudaStream_t s);
// Y[t][n] = epi(gscale * sum_k W[n][k] * X[t][k]) from gemm_quant_x8's q and sx.
void gemm_r8_f8(const R8& w, const uint8_t* q, const float* sx, int rows, void* y, int ldy, GemmEpi epi,
                cudaStream_t s);
// gemm_r8_f8 with relu2_f16 written straight in gemm_quant_x8's form (as gemm_r8_grouped_f8_q): q_out [rows][n],
// sx_out [rows][ceil(n / 128)]; n % 128 == 0, q_out 16-byte aligned.
void gemm_r8_f8_q(const R8& w, const uint8_t* q, const float* sx, int rows, uint8_t* q_out, float* sx_out,
                  cudaStream_t s);
// gemm_r8_f8 with two outputs: Y[t][n] for n < nsplit as fp16 into y [rows][ldy], for n >= nsplit as fp32 into
// y2[t][n - nsplit] (ldy2); nsplit % 128 == 0 (a block's 128 outputs go one way). The same sums as gemm_r8_f8.
void gemm_r8_f8_split(const R8& w, const uint8_t* q, const float* sx, int rows, __half* y, int ldy, int nsplit,
                      float* y2, int ldy2, cudaStream_t s);
// Grouped as gemm_r8_grouped, tiles of at most kGemmTileRowsF8 rows; gather maps compact rows to q / sx rows.
void gemm_r8_grouped_f8(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const uint8_t* q,
                        const float* sx, const int* gather_dev, void* y, int ldy, GemmEpi epi, cudaStream_t s);
// gemm_r8_grouped_f8 with relu2_f16 written straight in gemm_quant_x8's form, the next product's X: q_out [.][n] and
// sx_out [.][ceil(n / 128)] per compact row, the same bytes as relu2_f16 and then gemm_quant_x8; n % 16 == 0, q_out
// 16-byte aligned.
void gemm_r8_grouped_f8_q(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles,
                          const uint8_t* q, const float* sx, const int* gather_dev, uint8_t* q_out, float* sx_out,
                          cudaStream_t s);

}  // namespace fp4::nh
