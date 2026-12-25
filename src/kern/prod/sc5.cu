// sc5.cu - the load-time side of the scale codes (sc5.h): encode a set of NVFP4 tiles' K3 scale bytes on the device
// (deterministic: escaped tiles numbered in tile order), and decode them back with the kernels' own device functions
// to prove every byte equal before anything runs on them.
#include "src/kern/prod/prod.h"
#include "src/kern/prod/sc5.h"

namespace fp4::kern {
namespace {

// One warp per tile; lane e < 16 = K3 entry (g, lo). Row bases into the header; flag[tile] = escaped.
__global__ void __launch_bounds__(256) sc5_bases_kernel(const uint8_t* raw, int K, int tiles, uint8_t* out, int* flag) {
    const int tile = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (tile >= tiles) return;
    const uint8_t* R = raw + static_cast<size_t>(tile) * K;
    uint32_t mn = 0xffffffffu, mx = 0u;
    if (lane < 16)
        for (int q = 0; q < (K >> 8); ++q) {
            const uint4 v = *reinterpret_cast<const uint4*>(R + (q * 16 + lane) * 16);
            mn = __vminu4(__vminu4(mn, v.x), __vminu4(__vminu4(v.y, v.z), v.w));
            mx = __vmaxu4(__vmaxu4(mx, v.x), __vmaxu4(__vmaxu4(v.y, v.z), v.w));
        }
    // bytes 0, 1: row g (blocks lo, lo + 2); 2, 3: row g + 8. The other lo is lane e ^ 1.
    mn = __vminu4(mn, __shfl_xor_sync(0xffffffffu, mn, 1));
    mx = __vmaxu4(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    const uint32_t lg = min(mn & 0xff, (mn >> 8) & 0xff), lg8 = min((mn >> 16) & 0xff, mn >> 24);
    const uint32_t hg = max(mx & 0xff, (mx >> 8) & 0xff), hg8 = max((mx >> 16) & 0xff, mx >> 24);
    const bool x = lane < 16 && (hg - lg > 31 || hg8 - lg8 > 31 || lg >= 128 || lg8 >= 128);
    const bool any = __any_sync(0xffffffffu, x);
    uint8_t* O = out + static_cast<size_t>(tile) * sc5::tile_bytes(K);
    if (lane < 16 && (lane & 1) == 0) *reinterpret_cast<uint16_t*>(O + lane) = static_cast<uint16_t>(lg | lg8 << 8);
    if (lane == 0) flag[tile] = any ? 1 : 0;
}

// Inclusive prefix sum of flag[0..n) in place, one CTA; *count = the total.
__global__ void __launch_bounds__(1024) sc5_scan_kernel(int* flag, int n, int* count) {
    __shared__ int part[1024];
    const int per = (n + 1023) / 1024, i0 = threadIdx.x * per, i1 = min(n, i0 + per);
    int s = 0;
    for (int i = i0; i < i1; ++i) s += flag[i];
    part[threadIdx.x] = s;
    __syncthreads();
    for (int d = 1; d < 1024; d *= 2) {
        const int v = threadIdx.x >= d ? part[threadIdx.x - d] : 0;
        __syncthreads();
        part[threadIdx.x] += v;
        __syncthreads();
    }
    s = threadIdx.x ? part[threadIdx.x - 1] : 0;
    for (int i = i0; i < i1; ++i) flag[i] = s += flag[i];
    if (threadIdx.x == 1023) *count = part[1023];
}

// One warp per tile: an escaped tile's bytes to ovf + idx K and its header; else the nibbles and planes from the bases.
__global__ void __launch_bounds__(256) sc5_codes_kernel(const uint8_t* raw, int K, int tiles, uint8_t* out, uint8_t* ovf,
                                                        const int* incl) {
    const int tile = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (tile >= tiles) return;
    const uint8_t* R = raw + static_cast<size_t>(tile) * K;
    uint8_t* O = out + static_cast<size_t>(tile) * sc5::tile_bytes(K);
    const int prev = tile ? incl[tile - 1] : 0;
    if (incl[tile] != prev) {
        const int idx = prev;
        for (int i = lane; i < K / 16; i += 32)
            reinterpret_cast<uint4*>(ovf + static_cast<size_t>(idx) * K)[i] = reinterpret_cast<const uint4*>(R)[i];
        if (lane < 8) reinterpret_cast<uint16_t*>(O)[lane] = static_cast<uint16_t>(sc5::kEsc | idx);
        return;
    }
    // entry e of oct o: quads 2o, 2o + 1
    for (int i = lane; i < 16 * (K >> 9); i += 32) {
        const int o = i >> 4, e = i & 15, g = e >> 1;
        const uint32_t B = __byte_perm(*reinterpret_cast<const uint16_t*>(O + 2 * g), 0, 0x1100);
        uint32_t pl = 0;
        for (int h = 0; h < 2; ++h) {
            const int q = 2 * o + h;
            const uint4 v = *reinterpret_cast<const uint4*>(R + (q * 16 + e) * 16);
            const uint32_t d0 = v.x - B, d1 = v.y - B, d2 = v.z - B, d3 = v.w - B;   // bytes >= base: no borrow
            *reinterpret_cast<uint2*>(O + sc5::nib_off(q, e)) =
                make_uint2((d0 & 0x0F0F0F0Fu) | (d1 & 0x0F0F0F0Fu) << 4, (d2 & 0x0F0F0F0Fu) | (d3 & 0x0F0F0F0Fu) << 4);
            const uint32_t p = ((d0 >> 4) & 0x01010101u) | ((d1 >> 3) & 0x02020202u) | ((d2 >> 2) & 0x04040404u) |
                               ((d3 >> 1) & 0x08080808u);
            pl |= p << (4 * h);
        }
        *reinterpret_cast<uint32_t*>(O + sc5::pl_off(K, 2 * o, e)) = pl;
    }
}

// One warp per tile: every quad and entry decoded as the decode kernels do (sc5::load / expand / raw) and as the
// prompt tiles do (the 16-byte shared entry, sc5::expand_entry), against the raw bytes.
__global__ void __launch_bounds__(256) sc5_verify_kernel(const uint8_t* coded, const uint8_t* ovf, const uint8_t* raw, int K,
                                                         int tiles, int* bad) {
    const int tile = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (tile >= tiles) return;
    const uint8_t* T = coded + static_cast<size_t>(tile) * sc5::tile_bytes(K);
    const uint8_t* R = raw + static_cast<size_t>(tile) * K;
    int n = 0;
    for (int i = lane; i < 16 * (K >> 8); i += 32) {
        const int q = i >> 4, e = i & 15, g = e >> 1, t = 2 * (e & 1);
        const uint4 want = *reinterpret_cast<const uint4*>(R + (q * 16 + e) * 16);
        const uint4 c = sc5::load(T, K, q, g, t);
        uint4 got, got2;
        if (sc5::escaped(c)) {
            got = got2 = *reinterpret_cast<const uint4*>(sc5::raw(ovf, c, K, q, g, t));
        } else {
            got = sc5::expand(c);
            const uint2 nb = *reinterpret_cast<const uint2*>(T + sc5::nib_off(q, e));
            const uint4 v = make_uint4(nb.x, nb.y, *reinterpret_cast<const uint32_t*>(T + sc5::pl_off(K, q, e)),
                                       *reinterpret_cast<const uint32_t*>(T + 4 * (g >> 1)));
            got2 = sc5::expand_entry(v, q, g);
        }
        n += (got.x != want.x) + (got.y != want.y) + (got.z != want.z) + (got.w != want.w);
        n += (got2.x != want.x) + (got2.y != want.y) + (got2.z != want.z) + (got2.w != want.w);
    }
    if (n) atomicAdd(bad, n);
}

}  // namespace

cudaError_t sc5_encode(const uint8_t* raw, int K, int tiles, uint8_t* out, uint8_t* ovf, int* work, int* count, cudaStream_t s) {
    if (K % 512 || tiles < 1 || tiles > 32768 || !raw || !out || !ovf || !work || !count) return cudaErrorInvalidValue;
    const unsigned grid = static_cast<unsigned>((tiles + 7) / 8);
    // escaped tiles keep zeros past their header: the same bytes as encode_host
    cudaError_t e = cudaMemsetAsync(out, 0, static_cast<size_t>(tiles) * sc5::tile_bytes(K), s);
    if (e != cudaSuccess) return e;
    sc5_bases_kernel<<<grid, 256, 0, s>>>(raw, K, tiles, out, work);
    sc5_scan_kernel<<<1, 1024, 0, s>>>(work, tiles, count);
    sc5_codes_kernel<<<grid, 256, 0, s>>>(raw, K, tiles, out, ovf, work);
    return cudaGetLastError();
}

cudaError_t sc5_verify(const uint8_t* coded, const uint8_t* ovf, const uint8_t* raw, int K, int tiles, int* bad, cudaStream_t s) {
    if (K % 512 || tiles < 1 || !coded || !raw || !bad) return cudaErrorInvalidValue;
    sc5_verify_kernel<<<static_cast<unsigned>((tiles + 7) / 8), 256, 0, s>>>(coded, ovf, raw, K, tiles, bad);
    return cudaGetLastError();
}

}  // namespace fp4::kern
