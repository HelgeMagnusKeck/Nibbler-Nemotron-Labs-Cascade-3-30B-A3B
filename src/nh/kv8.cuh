// kv8.cuh - the 8-bit KV cache (ModelOptions::kv8): each K and V value an int8 code c in -127..127 times 2^e, one e
// per 64 values of a KV head (dims 0..63 and 64..127 of a position), codes stored as c + 128, the scale as the FP16
// bits of 2^e. c 2^e has at most 8 significant bits and e stays in -24..9, so a decoded value is an FP16 exactly:
// decode, verify and prompt rows all read the same numbers. Device helpers for kernels.cu and fattn.cu.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace fp4::nh {

// The smallest e with amax <= 127 2^e, in -24..9 (2^-24 is FP16's smallest step; 127 2^9 = 65024 < 65504).
__device__ __forceinline__ int kv8_exp(float amax) {
    if (!(amax > 0.0f)) return -24;
    int big;
    frexpf(amax, &big);   // amax = m 2^big, 0.5 <= m < 1
    int e = big - 7;
    if (amax > ldexpf(127.0f, e)) ++e;
    return e < -24 ? -24 : e > 9 ? 9 : e;
}
__device__ __forceinline__ uint32_t kv8_code(float x, int e) {
    const float c = fminf(fmaxf(rintf(ldexpf(x, -e)), -127.0f), 127.0f);
    return static_cast<uint32_t>(static_cast<int>(c) + 128);
}
__device__ __forceinline__ uint16_t kv8_scale_bits(int e) {
    return static_cast<uint16_t>(e >= -14 ? (e + 15) << 10 : 1 << (e + 24));
}

// A warp quantises one group of 64 values, two per lane (lane l: values 2l, 2l + 1): the two codes as the low 16 bits
// and the scale's bits.
__device__ __forceinline__ uint32_t kv8_quant_pair(float a, float b, uint16_t& scale) {
    float amax = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const int e = kv8_exp(amax);
    scale = kv8_scale_bits(e);
    return kv8_code(a, e) | kv8_code(b, e) << 8;
}

// Two codes of w (sel 0x4140: bytes 0, 1; 0x4342: bytes 2, 3) to an FP16 pair: 0x64 above a byte b is 1024 + b, less
// 1152 gives c, times the scale pair s2 gives c 2^e; every step exact.
__device__ __forceinline__ uint32_t kv8_h2(uint32_t w, uint32_t sel, uint32_t s2) {
    const uint32_t m = __byte_perm(w, 0x6464u, sel);
    const __half2 c = __hsub2(*reinterpret_cast<const __half2*>(&m), __half2half2(__ushort_as_half(0x6480)));
    const __half2 x = __hmul2(c, *reinterpret_cast<const __half2*>(&s2));
    return *reinterpret_cast<const uint32_t*>(&x);
}
// 8 codes (dims in order) to 8 FP16 values in the order a uint4 of FP16 holds them.
__device__ __forceinline__ uint4 kv8_decode8(uint2 w, uint32_t s2) {
    return make_uint4(kv8_h2(w.x, 0x4140u, s2), kv8_h2(w.x, 0x4342u, s2), kv8_h2(w.y, 0x4140u, s2),
                      kv8_h2(w.y, 0x4342u, s2));
}
// The pair (scale g, scale g) from a position's two scales of one head (g 0: dims 0..63, 1: 64..127).
__device__ __forceinline__ uint32_t kv8_dup(uint32_t scales, int g) {
    return __byte_perm(scales, 0u, g ? 0x3232u : 0x1010u);
}

}  // namespace fp4::nh
