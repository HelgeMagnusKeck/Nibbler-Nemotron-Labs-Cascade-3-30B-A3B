// gemm_n4.h - the N1X's form of the prompt path's matrix product (gemm.h): the 4-bit tensor instruction with block
// scales on both sides (mxf4nvf4, compute capability 12.1). The R8 weights go in as stored, X as two NVFP4 terms, the
// second one the residual of the first: the instruction count of the FP8 form, a sixth of its error (RMS 0.9 % of the
// outputs against 5 % on random operands), and no weight decode. Built for the n1x machine only.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "src/nh/gemm/gemm.h"

namespace fp4::nh {

// X in the N4 form: codes q [rows][k] and scale records s [rows][n4_scales(k)]: 8 bytes per 64 inputs, and the row's
// power of two in the last 4. Whole 32-byte sectors, so that the products' pieces do not straddle them. k % 64 == 0;
// q 16-byte and s 32-byte aligned.
__host__ __device__ constexpr int n4_scales(int k) { return (k / 8 + 4 + 31) / 32 * 32; }

// X fp16 [rows][ldx] -> the N4 form.
void n4_quant_rows(const __half* x, int ldx, int rows, int k, uint8_t* q, uint8_t* s, cudaStream_t st);
// terms: the terms of X the product takes; 1 is half the work, with the error of a plain NVFP4 X (RMS 10 % of the
// outputs on random operands).
// Y[t][n] = epi(gscale * sum_k W[n][k] * X[t][k]); store_f16, store_f32 or add_f32.
void gemm_r8_n4(const R8& w, const uint8_t* q, const uint8_t* s, int rows, void* y, int ldy, GemmEpi epi, cudaStream_t st,
                int terms = 2);
// relu2 written straight in the N4 form, the next product's X (w.n % 64 == 0), with as many terms as this one takes.
void gemm_r8_n4_q(const R8& w, const uint8_t* q, const uint8_t* s, int rows, uint8_t* q_out, uint8_t* s_out, cudaStream_t st,
                  int terms = 2);
// Plain outputs in the N4 form (two terms whatever `terms` says), scales as e5 bytes (n4.cuh e5_val) and no factor in
// the record: for readers that decode them, half the bytes of fp16.
void gemm_r8_n4_out(const R8& w, const uint8_t* q, const uint8_t* s, int rows, uint8_t* q_out, uint8_t* s_out, cudaStream_t st,
                    int terms = 2);
// Two outputs: n < nsplit as fp16 into y, n >= nsplit as fp32 into y2[t][n - nsplit]; nsplit % 64 == 0.
void gemm_r8_n4_split(const R8& w, const uint8_t* q, const uint8_t* s, int rows, __half* y, int ldy, int nsplit, float* y2,
                      int ldy2, cudaStream_t st, int terms = 2);
// Grouped (gemm_r8_grouped): tiles of at most kGemmTileRowsF8 rows; gather maps compact rows to X rows. rows: all
// compact rows (the _q form finishes their scale records). y fp16.
void gemm_r8_grouped_n4(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const uint8_t* q,
                        const uint8_t* s, const int* gather_dev, __half* y, int ldy, cudaStream_t st, int terms = 2);
void gemm_r8_grouped_n4_q(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const uint8_t* q,
                          const uint8_t* s, const int* gather_dev, int rows, uint8_t* q_out, uint8_t* s_out,
                          cudaStream_t st, int terms = 2);
// gemm_r8_grouped_n4 with its outputs as gemm_r8_n4_out writes them.
void gemm_r8_grouped_n4_out(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const uint8_t* q,
                            const uint8_t* s, const int* gather_dev, uint8_t* q_out, uint8_t* s_out, cudaStream_t st,
                            int terms = 2);

}  // namespace fp4::nh
