// fattn.h - causal attention of the prompt path for Nemotron-H's 6 attention layers (32 query heads, 2 KV heads,
// head dim 128, no RoPE): the chunk's k and v appended to the FP16 caches, then flash attention of the chunk's rows
// over every position before them (fattn.cu). Host launchers only; nothing allocates, everything takes a stream.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fp4::nh {

// Appends the chunk's k and v (from the QKV product output qkv: [n][ldq] fp16, q at columns 0..4095, k at
// 4096..4351, v at 4352..4607) to the caches kc, vc ([position][2 KV heads][128] fp16) at positions p0..p0+n-1.
// ldq % 8 == 0, qkv 16-byte aligned.
void kv_append_rows(const __half* qkv, int ldq, int n, int p0, __half* kc, __half* vc, cudaStream_t s);

// kv8 (src/nh/kv8.cuh): appends the chunk's k and v as codes (k8, v8: [position][256] bytes) and scales (ks, vs:
// [position][4] FP16 bits), and writes the decoded values, the ones every path reads, to tk, tv ([position][256]
// FP16, the layout attn_prefill takes) at the same positions.
void kv8_append_rows(const __half* qkv, int ldq, int n, int p0, uint8_t* k8, uint8_t* v8, uint16_t* ks, uint16_t* vs,
                     __half* tk, __half* tv, cudaStream_t s);
// kv8: decodes positions p0 .. p1 - 1 of the codes into tk, tv. tk may be null here and in kv8_append_rows: K is
// then not decoded (attn_prefill_k8 reads the codes).
void kv8_decode_rows(const uint8_t* k8, const uint8_t* v8, const uint16_t* ks, const uint16_t* vs, int p0, int p1,
                     __half* tk, __half* tv, cudaStream_t s);

// out[t][h*128 + d] = sum_{j <= p0+t} softmax_j(q_t,h . k_j / sqrt(128)) v_j[d] for t < n, all 32 heads; reads q
// from qkv (fp16, columns 0..4095), k and v from the caches (already holding positions 0..p0+n-1). out: fp16
// [n][ldo]. ldq and ldo even. scratch: attn_prefill_scratch(max_n, max_ctx) bytes of device memory (may be null
// when that is 0), used when a short chunk over a long context splits its keys among CTAs (n + p0 <= max_ctx,
// n <= max_n). The scratch parameter is the one addition to the planned interface: the split needs somewhere to
// keep its partial sums, and the caller owns all memory.
void attn_prefill(const __half* qkv, int ldq, const __half* kc, const __half* vc, int p0, int n, __half* out,
                  int ldo, void* scratch, cudaStream_t s);

// attn_prefill with P V summed in FP16 per tile of 64 keys (then added into the FP32 O): attn_prefill runs at the
// tensor pipe's FP32-sum ceiling, and FP16 sums run at twice that rate. Measured 2026-12-22 (fattn_bench, A B B A in
// one process): 18-28 % faster; about twice the error (fattn_tests, q ~ N(0,36): max 3.7e-3 against 1.9e-3, outputs
// up to ~4), and a tile's sum of p * v (p <= 1) overflows FP16 once |v| reaches about 1024. Not the default: for a
// measurement of what it does to the model's output (KLD) to decide. Same scratch as attn_prefill.
void attn_prefill_pv16(const __half* qkv, int ldq, const __half* kc, const __half* vc, int p0, int n, __half* out,
                       int ldo, void* scratch, cudaStream_t s);

// attn_prefill_pv16 with K read as the kv8 codes and scales themselves (k8: [position][256] bytes, ks: [position][4]
// FP16 bits; src/nh/kv8.cuh) and Q K summed exactly in int32: s8 mma m16n8k32 at four times the FP32-sum rate, each
// query vector's 64-dim group split into two int8 parts (error <= max |q| / 64516, below its FP16 rounding). V from
// vc (decoded FP16) as before. Same scratch.
void attn_prefill_k8(const __half* qkv, int ldq, const uint8_t* k8, const uint16_t* ks, const __half* vc, int p0, int n,
                     __half* out, int ldo, void* scratch, cudaStream_t s);

// Scratch attn_prefill needs (bytes) for chunks of up to max_n rows in a context of up to max_ctx positions.
size_t attn_prefill_scratch(int max_n, int max_ctx);

}  // namespace fp4::nh
