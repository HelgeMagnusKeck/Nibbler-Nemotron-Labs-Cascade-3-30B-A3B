// sc5.h - lossless 5-bit codes for the E4M3 block scales of NVFP4 matrices in K3 order (docs/LEVERS.md 66; README
// "Scale codes (sc5)"): per 16-row tile a base byte per row and each scale as a 5-bit offset from its row's base, or,
// where a row's scales span more than 31 codes, the tile's K3 bytes as they were in a side table. Decoded scales are
// the stored bytes, so every product keeps its bits. Host and device; the routed experts use it (src/kern/moe).
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define SC5_HD __host__ __device__ __forceinline__
#else
#define SC5_HD inline
#endif

namespace fp4::kern::sc5 {

// One tile of a K-column matrix (K % 512 == 0), 16-byte aligned, tiles contiguous:
//   +0              header, u16 per lane group g (0..7): base of row g | base of row g + 8 << 8. An escaped tile has
//                   0x8000 | idx in all 8 (a real base is < 128): its K3 scale bytes are at ovf + idx * K.
//   +16 + 128 q     nibbles of quad q (steps 4q..4q+3), entry e = 2 g + lo at 8 e: word 0 = steps 4q, 4q+1, word 1 =
//                   steps 4q+2, 4q+3; byte b of a word = offset b of the K3 step word (low nibble: the even step).
//   +16 + 128 Q + 64 o   bit 4 of the offsets of oct o (steps 8o..8o+7), entry e at 4 e: byte b bit j = step 8o + j.
// Q = K / 256 quads. The K3 step word of lane (g, t), step s (README "NVFP4 fragment order"): bytes
// {row g blk 4s+lo, row g blk 4s+lo+2, row g+8 blk 4s+lo, row g+8 blk 4s+lo+2}, lo = t / 2, e = 2 g + lo.
inline constexpr uint32_t kEsc = 0x8000u;
SC5_HD constexpr int tile_bytes(int K) { return 16 + (K >> 8) * 128 + (K >> 9) * 64; }   // 1,296 at 2048, 336 at 512
SC5_HD constexpr int nib_off(int q, int e) { return 16 + 128 * q + 8 * e; }
SC5_HD constexpr int pl_off(int K, int q, int e) { return 16 + 128 * (K >> 8) + 64 * (q >> 1) + 4 * e; }

#if defined(__CUDACC__)
__device__ __forceinline__ uint2 ld8(const void* p) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}
__device__ __forceinline__ uint32_t ld4(const void* p) {
    uint32_t r;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ uint32_t ld2(const void* p) {
    uint16_t r;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(r) : "l"(p));
    return r;
}
// The coded quad of lane (g, t) as one uint4: {nibble words x, y; plane word shifted to this quad's 4 steps (bit j of
// each byte = step j); header u16 of g}. Loads that do not depend on the header (an escaped tile's are ignored).
__device__ __forceinline__ uint4 load(const uint8_t* tile, int K, int q, int g, int t) {
    const int e = 2 * g + (t >> 1);
    const uint2 n = ld8(tile + nib_off(q, e));
    const uint32_t p = ld4(tile + pl_off(K, q, e)) >> (4 * (q & 1));
    return make_uint4(n.x, n.y, p, ld2(tile + 2 * g));
}
__device__ __forceinline__ bool escaped(const uint4& c) { return (c.w & kEsc) != 0; }
// The tile's escape slot (raw K3 bytes of quad q for lane (g, t)) when escaped(c).
__device__ __forceinline__ const uint8_t* raw(const uint8_t* ovf, const uint4& c, int K, int q, int g, int t) {
    return ovf + static_cast<size_t>(c.w & 0x7fffu) * K + q * 256 + (2 * g + (t >> 1)) * 16;
}
// The 4 K3 step words of the quad (= the 16 raw bytes the lane would have loaded). Bytes do not carry: a decoded
// scale is the stored byte (< 256), base + offset.
__device__ __forceinline__ uint4 expand(const uint4& c, uint32_t B) {   // B = bases(header u16)
    return make_uint4(B + (c.x & 0x0F0F0F0Fu) + ((c.z << 4) & 0x10101010u),
                      B + ((c.x >> 4) & 0x0F0F0F0Fu) + ((c.z << 3) & 0x10101010u),
                      B + (c.y & 0x0F0F0F0Fu) + ((c.z << 2) & 0x10101010u),
                      B + ((c.y >> 4) & 0x0F0F0F0Fu) + ((c.z << 1) & 0x10101010u));
}
// The base byte of each word byte: {row g, row g, row g + 8, row g + 8} from the header u16 of g.
__device__ __forceinline__ uint32_t bases(uint32_t h) { return __byte_perm(h, 0, 0x1100); }
__device__ __forceinline__ uint4 expand(const uint4& c) { return expand(c, bases(c.w)); }
// The same from a 16-byte shared-memory entry {nibble x, y, plane word (unshifted), header word holding h[g & ~1],
// h[g | 1]} (the prompt tiles' copy plan): odd quads take the plane's high nibbles, odd g the header's high half.
__device__ __forceinline__ uint4 expand_entry(const uint4& v, int q, int g) {
    return expand(make_uint4(v.x, v.y, v.z >> (4 * (q & 1)), (g & 1) ? v.w >> 16 : v.w & 0xffffu));
}
#endif

// ---- host reference (tests; the engine encodes on the device with sc5_encode, prod.h) ----------------------------
// Encodes `tiles` tiles of raw K3 scale bytes (tile i at raw + i K) into out (tile i at out + i tile_bytes(K));
// escaped tiles get idx = idx0, idx0 + 1, ... in tile order and their bytes at ovf + idx K (ovf may be null to count).
// Returns the number of escaped tiles.
inline int encode_host(const uint8_t* raw, int K, int tiles, uint8_t* out, uint8_t* ovf, int idx0 = 0) {
    const int Q = K >> 8, TB = tile_bytes(K);
    int esc = 0;
    for (int ti = 0; ti < tiles; ++ti) {
        const uint8_t* R = raw + static_cast<size_t>(ti) * K;
        uint8_t* O = out + static_cast<size_t>(ti) * TB;
        auto at = [&](int q, int e, int j, int b) { return R[(q * 16 + e) * 16 + 4 * j + b]; };
        int lo[16], hi[16];
        for (int r = 0; r < 16; ++r) lo[r] = 255, hi[r] = 0;
        for (int q = 0; q < Q; ++q)
            for (int e = 0; e < 16; ++e)
                for (int j = 0; j < 4; ++j)
                    for (int b = 0; b < 4; ++b) {
                        const int r = (e >> 1) + 8 * (b >> 1), v = at(q, e, j, b);
                        lo[r] = v < lo[r] ? v : lo[r], hi[r] = v > hi[r] ? v : hi[r];
                    }
        bool x = false;
        for (int r = 0; r < 16; ++r) x = x || hi[r] - lo[r] > 31 || lo[r] >= 128;
        for (int i = 0; i < TB; ++i) O[i] = 0;
        if (x) {
            const int idx = idx0 + esc++;
            for (int g = 0; g < 8; ++g) O[2 * g] = static_cast<uint8_t>(idx & 0xff), O[2 * g + 1] = static_cast<uint8_t>(0x80 | idx >> 8);
            if (ovf)
                for (int i = 0; i < K; ++i) ovf[static_cast<size_t>(idx) * K + i] = R[i];
            continue;
        }
        for (int g = 0; g < 8; ++g) O[2 * g] = static_cast<uint8_t>(lo[g]), O[2 * g + 1] = static_cast<uint8_t>(lo[g + 8]);
        for (int q = 0; q < Q; ++q)
            for (int e = 0; e < 16; ++e)
                for (int j = 0; j < 4; ++j)
                    for (int b = 0; b < 4; ++b) {
                        const int d = at(q, e, j, b) - lo[(e >> 1) + 8 * (b >> 1)];
                        O[nib_off(q, e) + 4 * (j >> 1) + b] |= static_cast<uint8_t>((d & 15) << (4 * (j & 1)));
                        O[pl_off(K, q, e) + b] |= static_cast<uint8_t>(((d >> 4) & 1) << (4 * (q & 1) + j));
                    }
    }
    return esc;
}
// Decodes tile ti back to its K raw bytes (what the kernels see).
inline void decode_host(const uint8_t* coded, const uint8_t* ovf, int K, int ti, uint8_t* R) {
    const uint8_t* O = coded + static_cast<size_t>(ti) * tile_bytes(K);
    const int h0 = O[0] | O[1] << 8;
    if (h0 & kEsc) {
        for (int i = 0; i < K; ++i) R[i] = ovf[static_cast<size_t>(h0 & 0x7fff) * K + i];
        return;
    }
    for (int q = 0; q < (K >> 8); ++q)
        for (int e = 0; e < 16; ++e)
            for (int j = 0; j < 4; ++j)
                for (int b = 0; b < 4; ++b) {
                    const int g = e >> 1, base = O[2 * g + (b >> 1)];
                    const int d = (O[nib_off(q, e) + 4 * (j >> 1) + b] >> (4 * (j & 1)) & 15) |
                                  ((O[pl_off(K, q, e) + b] >> (4 * (q & 1) + j)) & 1) << 4;
                    R[(q * 16 + e) * 16 + 4 * j + b] = static_cast<uint8_t>(base + d);
                }
}

}  // namespace fp4::kern::sc5
