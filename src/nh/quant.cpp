// quant.cpp - the R8 conversions of quant.h. Run once at load over ~19 GB (experts repacked, dense matrices
// quantised), split across threads by the caller; plain scalar code, written for exactness.
#include "src/nh/quant.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>

namespace fp4::nh {

float e4m3_to_f32(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
    if (e == 15 && m == 7) v = std::nanf("");
    return (b & 0x80) ? -v : v;
}

uint8_t f32_to_e4m3(float v) {
    if (!(v > 0)) return 0;
    if (v >= 448.0f) return 0x7e;
    // The positive codes 0..0x7e increase with their value: binary search, then the nearer neighbour, ties to the
    // even code. One call per 16 weights at load (137 M for the dense matrices).
    static const auto table = [] {
        std::array<float, 0x7f> t{};
        for (int c = 0; c < 0x7f; ++c) t[c] = e4m3_to_f32(static_cast<uint8_t>(c));
        return t;
    }();
    const auto it = std::lower_bound(table.begin(), table.end(), v);
    const int hi = static_cast<int>(it - table.begin());
    if (hi == 0) return 0;
    const int lo = hi - 1;
    const float dl = v - table[lo], dh = table[hi] - v;
    if (dl < dh) return static_cast<uint8_t>(lo);
    if (dh < dl) return static_cast<uint8_t>(hi);
    return static_cast<uint8_t>((lo & 1) == 0 ? lo : hi);
}

float e2m1_to_f32(uint8_t code) {
    static constexpr float kV[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kV[code & 7];
    return (code & 8) ? -v : v;
}

uint8_t f32_to_e2m1(float v) {
    const float a = std::fabs(v);
    // midpoints between 0, .5, 1, 1.5, 2, 3, 4, 6; at a tie the even code (0, 1, 2 -> codes 0,2,4,6 are even)
    uint8_t c;
    if (a < 0.25f) c = 0;
    else if (a == 0.25f) c = 0;
    else if (a < 0.75f) c = 1;
    else if (a == 0.75f) c = 2;
    else if (a < 1.25f) c = 2;
    else if (a == 1.25f) c = 2;
    else if (a < 1.75f) c = 3;
    else if (a == 1.75f) c = 4;
    else if (a < 2.5f) c = 4;
    else if (a == 2.5f) c = 4;
    else if (a < 3.5f) c = 5;
    else if (a == 3.5f) c = 6;
    else if (a < 5.0f) c = 6;
    else if (a == 5.0f) c = 6;
    else c = 7;
    if (v < 0 && c != 0) c |= 8;
    return c;
}

float bf16_to_f32(uint16_t b) { return std::bit_cast<float>(static_cast<uint32_t>(b) << 16); }

void repack_nvfp4_r8(const uint8_t* nib, const uint8_t* scl, int n, int k, uint8_t* out_nib, uint8_t* out_scl) {
    const int kb = k / 16, half = k / 2;
    for (int g = 0; g < n / 8; ++g) {
        const uint8_t* rows[8];
        for (int r = 0; r < 8; ++r) rows[r] = nib + static_cast<size_t>(8 * g + r) * half;
        for (int b = 0; b < kb; ++b) {
            uint8_t* o = out_nib + (static_cast<size_t>(g) * kb + b) * kR8Block;
            for (int c = 0; c < 4; ++c)
                for (int j = 0; j < 16; ++j) {
                    const int col = 16 * b + 4 * c + (j & 3);
                    const int lo_row = j >> 2, hi_row = 4 + (j >> 2);
                    const uint8_t blo = rows[lo_row][col >> 1], bhi = rows[hi_row][col >> 1];
                    const uint8_t lo = (col & 1) ? (blo >> 4) : (blo & 15);
                    const uint8_t hi = (col & 1) ? (bhi >> 4) : (bhi & 15);
                    o[16 * c + j] = static_cast<uint8_t>(lo | (hi << 4));
                }
            uint8_t* s = out_scl + (static_cast<size_t>(g) * kb + b) * kR8Scales;
            for (int r = 0; r < 8; ++r) s[r] = scl[static_cast<size_t>(8 * g + r) * kb + b];
        }
    }
}

float bf16_absmax(const uint16_t* w, int64_t count) {
    float m = 0;
    for (int64_t i = 0; i < count; ++i) m = std::max(m, std::fabs(bf16_to_f32(w[i])));
    return m;
}

void quant_bf16_r8(const uint16_t* w, int n, int k, float gscale, int r0, int r1, uint8_t* out_nib, uint8_t* out_scl) {
    (void)n;
    const int kb = k / 16;
    for (int g = r0 / 8; g < r1 / 8; ++g)
        for (int b = 0; b < kb; ++b) {
            uint8_t codes[8][16];
            uint8_t* s = out_scl + (static_cast<size_t>(g) * kb + b) * kR8Scales;
            for (int r = 0; r < 8; ++r) {
                const uint16_t* src = w + static_cast<size_t>(8 * g + r) * k + 16 * b;
                float amax = 0;
                for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(bf16_to_f32(src[i])));
                const uint8_t sc = f32_to_e4m3(amax / 6.0f / gscale);
                s[r] = sc;
                const float div = e4m3_to_f32(sc) * gscale;
                for (int i = 0; i < 16; ++i) codes[r][i] = div > 0 ? f32_to_e2m1(bf16_to_f32(src[i]) / div) : 0;
            }
            uint8_t* o = out_nib + (static_cast<size_t>(g) * kb + b) * kR8Block;
            for (int c = 0; c < 4; ++c)
                for (int j = 0; j < 16; ++j)
                    o[16 * c + j] = static_cast<uint8_t>(codes[j >> 2][4 * c + (j & 3)] | (codes[4 + (j >> 2)][4 * c + (j & 3)] << 4));
        }
}

float r8_value(const uint8_t* nib, const uint8_t* scl, float gscale, int k, int row, int col) {
    const int kb = k / 16, g = row / 8, r = row % 8, b = col / 16, c = (col % 16) / 4, t = col % 4;
    const uint8_t byte = nib[(static_cast<size_t>(g) * kb + b) * kR8Block + 16 * c + 4 * (r % 4) + t];
    const uint8_t code = r < 4 ? (byte & 15) : (byte >> 4);
    return e2m1_to_f32(code) * e4m3_to_f32(scl[(static_cast<size_t>(g) * kb + b) * kR8Scales + r]) * gscale;
}

}  // namespace fp4::nh
