// quant.h - host-side number formats of the R8 layout (nh.h): E4M3 and E2M1 both ways, the repack of ModelOpt NVFP4
// matrices (row-major nibbles and scales) into R8, and the 4-bit quantisation of BF16 matrices into R8 at load
// (ModelOpt's recipe: a global scale from the matrix's largest value, an E4M3 scale per 16, nearest E2M1).
#pragma once

#include <cstdint>

#include "src/nh/nh.h"

namespace fp4::nh {

float e4m3_to_f32(uint8_t b);
uint8_t f32_to_e4m3(float v);          // round to nearest even, saturates at 448; v >= 0 expected
float e2m1_to_f32(uint8_t code);       // code 0..15
uint8_t f32_to_e2m1(float v);          // nearest of +-{0, 0.5, 1, 1.5, 2, 3, 4, 6}, ties to the even code
float bf16_to_f32(uint16_t b);

// ModelOpt NVFP4 (nib[n][k/2], low nibble = even input; scl[n][k/16]) -> R8 (out_nib, out_scl as nh.h lays them).
void repack_nvfp4_r8(const uint8_t* nib, const uint8_t* scl, int n, int k, uint8_t* out_nib, uint8_t* out_scl);

// BF16 [n][k] -> R8 with its global scale (returned). Rows [r0, r1) only, so threads can split a matrix; the global
// scale must then be computed first with bf16_absmax over the whole matrix and passed in.
float bf16_absmax(const uint16_t* w, int64_t count);
void quant_bf16_r8(const uint16_t* w, int n, int k, float gscale, int r0, int r1, uint8_t* out_nib, uint8_t* out_scl);
inline float nvfp4_gscale(float absmax) { return absmax > 0 ? absmax / (6.0f * 448.0f) : 1.0f; }

// One value of an R8 matrix (tests and the reference checks).
float r8_value(const uint8_t* nib, const uint8_t* scl, float gscale, int k, int row, int col);

}  // namespace fp4::nh
