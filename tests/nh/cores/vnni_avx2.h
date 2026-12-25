// vnni_avx2.h - vpdpbusd (AVX-VNNI) written with AVX2, for running the core pool where the CPU has only AVX2: Windows'
// x64 emulation on Arm (tests/nh/cores under tools/check4070.ps1). Exact: each half of the unsigned bytes times the
// signed bytes in 16 bits (255 x 128 fits), summed by fours in 32 bits. Never part of the laptop's own build.
#pragma once

#include <immintrin.h>

inline __m256i fp4_dpbusd_avx2(__m256i acc, __m256i u8, __m256i s8) {
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i ue = _mm256_and_si256(u8, _mm256_set1_epi16(0xff)), uo = _mm256_srli_epi16(u8, 8);
    const __m256i se = _mm256_srai_epi16(_mm256_slli_epi16(s8, 8), 8), so = _mm256_srai_epi16(s8, 8);
    const __m256i e = _mm256_madd_epi16(_mm256_mullo_epi16(ue, se), ones);
    const __m256i o = _mm256_madd_epi16(_mm256_mullo_epi16(uo, so), ones);
    return _mm256_add_epi32(acc, _mm256_add_epi32(e, o));
}
#define _mm256_dpbusd_avx_epi32 fp4_dpbusd_avx2
