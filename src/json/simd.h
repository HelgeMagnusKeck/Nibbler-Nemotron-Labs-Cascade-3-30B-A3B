// simd.h - internal to src/json: the NEON steps the reader and the escaper share. On x64 (this fork's laptop) the
// few NEON operations the reader, the escaper and the UTF-8 check use are given here in SSE with NEON's meaning, so
// their loops stay as written.
#pragma once

#include <cstdint>

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>

using uint8x16_t = __m128i;
using int8x16_t = __m128i;
inline uint8x16_t vld1q_u8(const uint8_t* p) noexcept { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }
inline void vst1q_u8(uint8_t* p, uint8x16_t v) noexcept { _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v); }
inline uint8x16_t vdupq_n_u8(uint8_t v) noexcept { return _mm_set1_epi8(static_cast<char>(v)); }
inline int8x16_t vdupq_n_s8(int8_t v) noexcept { return _mm_set1_epi8(v); }
inline uint8x16_t vorrq_u8(uint8x16_t a, uint8x16_t b) noexcept { return _mm_or_si128(a, b); }
inline uint8x16_t vandq_u8(uint8x16_t a, uint8x16_t b) noexcept { return _mm_and_si128(a, b); }
inline uint8x16_t veorq_u8(uint8x16_t a, uint8x16_t b) noexcept { return _mm_xor_si128(a, b); }
inline uint8x16_t vaddq_u8(uint8x16_t a, uint8x16_t b) noexcept { return _mm_add_epi8(a, b); }
inline uint8x16_t vqsubq_u8(uint8x16_t a, uint8x16_t b) noexcept { return _mm_subs_epu8(a, b); }
inline uint8x16_t vceqq_u8(uint8x16_t a, uint8x16_t b) noexcept { return _mm_cmpeq_epi8(a, b); }
inline uint8x16_t vcltq_s8(int8x16_t a, int8x16_t b) noexcept { return _mm_cmplt_epi8(a, b); }
inline uint8x16_t vcltq_u8(uint8x16_t a, uint8x16_t b) noexcept {
    const __m128i bias = _mm_set1_epi8(static_cast<char>(0x80));
    return _mm_cmplt_epi8(_mm_xor_si128(a, bias), _mm_xor_si128(b, bias));
}
inline int8x16_t vreinterpretq_s8_u8(uint8x16_t v) noexcept { return v; }
// Indices of 16 and above give 0, as NEON's table lookup does (the callers' indices are 0..15 or 0xFF).
inline uint8x16_t vqtbl1q_u8(uint8x16_t table, uint8x16_t index) noexcept { return _mm_shuffle_epi8(table, index); }
template <int n>
inline uint8x16_t vshrq_n_u8_(uint8x16_t v) noexcept {
    return _mm_and_si128(_mm_srli_epi16(v, n), _mm_set1_epi8(static_cast<char>(0xFF >> n)));
}
#define vshrq_n_u8(v, n) vshrq_n_u8_<n>(v)
// bytes n..15 of a, then bytes 0..n-1 of b
#define vextq_u8(a, b, n) _mm_alignr_epi8((b), (a), (n))
inline uint8_t vmaxvq_u8(uint8x16_t v) noexcept {
    v = _mm_max_epu8(v, _mm_srli_si128(v, 8));
    v = _mm_max_epu8(v, _mm_srli_si128(v, 4));
    v = _mm_max_epu8(v, _mm_srli_si128(v, 2));
    v = _mm_max_epu8(v, _mm_srli_si128(v, 1));
    return static_cast<uint8_t>(_mm_cvtsi128_si32(v));
}
#else
#include <arm_neon.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#endif

namespace fp4::json::detail {

// Turns a byte-wise comparison result into 64 bits, four per byte, lowest byte first. NEON has no movemask;
// this narrowing shift is its cheapest stand-in.
#if defined(_M_X64) || defined(__x86_64__)
// x64: the byte mask's 16 bits spread to one nibble each (pdep), filled to 0xF as NEON's narrowing gives them.
inline uint64_t nibbles(uint8x16_t mask) noexcept {
    return _pdep_u64(static_cast<uint32_t>(_mm_movemask_epi8(mask)), 0x1111'1111'1111'1111u) * 0xF;
}
#else
inline uint64_t nibbles(uint8x16_t mask) noexcept {
    return vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(mask), 4)), 0);
}
#endif

// The index of the first byte that nibbles() marked; `bits` must not be zero. std::countr_zero says the same,
// but this compiler's library computes it on Arm64 with a loop of six steps: measured, that loop was two thirds
// of what an escape cost. The intrinsic is the two instructions rbit and clz.
#if defined(_M_X64)
inline unsigned first_marked(uint64_t bits) noexcept { return static_cast<unsigned>(_tzcnt_u64(bits)) >> 2; }
#elif defined(_MSC_VER)
inline unsigned first_marked(uint64_t bits) noexcept { return _CountTrailingZeros64(bits) >> 2; }
#else
// GCC's builtin is the same two instructions.
inline unsigned first_marked(uint64_t bits) noexcept { return static_cast<unsigned>(__builtin_ctzll(bits)) >> 2; }
#endif

inline constexpr uint8_t kIndexFrom[32] = {0,    1,    2,    3,    4,    5,    6,    7,    8,    9,    10,
                                           11,   12,   13,   14,   15,   0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                                           0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

// The bytes of `block` from index `from` (0 to 16) on, moved to the front, zeros behind them. When a loop has
// shortened or lengthened what it wrote for the first bytes of a block, this is the rest for its new place:
// one table lookup instead of a second read of the text, which would reach beyond the block.
inline uint8x16_t rest_from(uint8x16_t block, unsigned from) noexcept {
    return vqtbl1q_u8(block, vld1q_u8(kIndexFrom + from));
}

}  // namespace fp4::json::detail
