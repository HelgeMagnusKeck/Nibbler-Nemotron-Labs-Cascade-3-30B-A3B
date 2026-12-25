// gemm_n4.cu - launchers of the N1X's 4-bit prompt product (gemm_n4.h, kernels in n4.cuh), the quantiser of fp16 rows
// and the pass that finishes the scale records of a product written in the N4 form.
#include "src/nh/gemm/gemm_n4.h"

#include <algorithm>
#include <type_traits>

#include "src/nh/gemm/n4.cuh"
#include "src/nh/machine.h"

namespace fp4::nh {
namespace {

// 128 rows x 256 outputs, one CTA an SM: against 128 x 128 (two CTAs) and 256 x 128 it moves the fewest bytes from L2
// (in_proj, 1024 rows: 262 MB against 394 and 332), and under a long load the chip's power sets its clock.
using Tile128x256 = n4::Cfg<2, 4, 4, 1>;
// Five stages fill the shared memory (2026-12-25, 8K code prompt, clocks against four): in_proj -4 %, out_proj -3 %, the
// experts' first product with its own way to keep the stages apart -5 %, but the products that write N4 rows +3 to +8 %.
template <GemmEpi E, bool kGrouped, bool kQ>
using TileOf = std::conditional_t<!kQ || n4::kDrift<E, kGrouped>, n4::Cfg<2, 4, 5, 1>, Tile128x256>;
constexpr int kRowBlock = 8;   // tiles along the rows that run together (n4::PN::rb): 48 CTAs share few weights and few rows

// A warp a row, a lane a quarter of a block: rows of at most 32 * 4 * kBlocks inputs
__global__ void __launch_bounds__(256) quant_rows_kernel(const __half* __restrict__ x, int ldx, int rows, int k,
                                                         uint8_t* __restrict__ q, uint8_t* __restrict__ s) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint2* xr = reinterpret_cast<const uint2*>(x + static_cast<size_t>(row) * ldx) + lane;
    const int nj = k / 128, tail = k % 128 / 4;   // k % 64 == 0: the last half group belongs to lanes 0-15
    uint2 v[32];
    float m = 0.0f;
    auto val = [](uint2 u, float (&f)[4]) {
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        f[0] = a.x, f[1] = a.y, f[2] = b.x, f[3] = b.y;
    };
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        v[j] = make_uint2(0u, 0u);
        if (j < nj || (j == nj && lane < tail)) v[j] = xr[j * 32];
        float f[4];
        val(v[j], f);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    const int off = n4::row_off(m);
    uint8_t* const qr = q + static_cast<size_t>(row) * k;
    uint8_t* const sr = s + static_cast<size_t>(row) * n4_scales(k);
#pragma unroll   // v stays in registers
    for (int j = 0; j < 32; ++j) {
        const int g = 2 * j + (lane >> 4);
        if (g * 64 >= k) continue;
        float f[4];
        val(v[j], f);
        n4::put_quad(f, off, lane & 3, qr + g * 64, sr + g * 8, (lane >> 2) & 3);
    }
    if (lane == 0) *reinterpret_cast<float*>(sr + n4_scales(k) - 4) = n4::row_factor(off);
}

// The scale records of a product's own N4 rows: every warp of the product wrote its blocks' scales as e5 bytes; the
// row's largest one is known only now. A warp a row.
__global__ void __launch_bounds__(256) fix_kernel(uint8_t* s, int rows, int k) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, words = k / 32;
    if (row >= rows) return;
    uint32_t* const sr = reinterpret_cast<uint32_t*>(s + static_cast<size_t>(row) * n4_scales(k));
    uint32_t v[4], e = 0;   // k <= 4096: at most 128 words
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = j * 32 + lane;
        v[j] = i < words ? sr[i] : 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b) e = max(e, (v[j] >> (8 * b + 3)) & 31u);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) e = max(e, __shfl_xor_sync(0xffffffffu, e, d));
    const int off = static_cast<int>(e) - 14;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = j * 32 + lane;
        uint32_t o = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) o |= n4::e4_of((v[j] >> (8 * b)) & 255u, off) << (8 * b);
        if (i < words) sr[i] = o;
    }
    if (lane == 0) *reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sr) + n4_scales(k) - 4) = n4::row_factor(off);
}

template <GemmEpi E, bool kGrouped, bool kQ, int kTerms>
void launch_terms(const n4::PN& p, cudaStream_t st) {
    using C = TileOf<E, kGrouped, kQ>;
    static const cudaError_t once = cudaFuncSetAttribute(n4::kernel<C, E, kGrouped, kQ, kTerms>,
                                                         cudaFuncAttributeMaxDynamicSharedMemorySize, C::kSmem);
    (void)once;
    n4::kernel<C, E, kGrouped, kQ, kTerms><<<std::min(p.gr * p.gn, kSMs), C::kThreads, C::kSmem, st>>>(p);
}
template <GemmEpi E, bool kGrouped, bool kQ>
void launch(n4::PN p, int gr, int terms, cudaStream_t st) {
    p.gr = gr, p.gn = (p.n + Tile128x256::N - 1) / Tile128x256::N, p.rb = kRowBlock;
    if (terms == 1) launch_terms<E, kGrouped, kQ, 1>(p, st);
    else launch_terms<E, kGrouped, kQ, 2>(p, st);
}

n4::PN dense(const R8& w, const uint8_t* q, const uint8_t* s, int rows, void* y, int ldy) {
    n4::PN p{};
    p.nib = w.nib, p.scl = w.scl, p.gscale = w.gscale, p.q = q, p.qs = s, p.y = y, p.ldy = ldy;
    p.n = w.n, p.k = w.k, p.rows = rows;
    return p;
}
n4::PN grouped(const GemmGroup* groups, int n, int k, const int* tiles, const uint8_t* q, const uint8_t* s, const int* gather) {
    n4::PN p{};
    p.groups = groups, p.tiles = tiles, p.gather = gather, p.q = q, p.qs = s, p.n = n, p.k = k;
    return p;
}
int row_tiles(int rows) { return (rows + Tile128x256::R - 1) / Tile128x256::R; }

}  // namespace

void n4_quant_rows(const __half* x, int ldx, int rows, int k, uint8_t* q, uint8_t* s, cudaStream_t st) {
    quant_rows_kernel<<<(rows + 7) / 8, 256, 0, st>>>(x, ldx, rows, k, q, s);
}

void gemm_r8_n4(const R8& w, const uint8_t* q, const uint8_t* s, int rows, void* y, int ldy, GemmEpi epi, cudaStream_t st,
                int terms) {
    if (rows <= 0) return;
    const n4::PN p = dense(w, q, s, rows, y, ldy);
    if (epi == GemmEpi::store_f16) launch<GemmEpi::store_f16, false, false>(p, row_tiles(rows), terms, st);
    else if (epi == GemmEpi::add_f32) launch<GemmEpi::add_f32, false, false>(p, row_tiles(rows), terms, st);
    else launch<GemmEpi::store_f32, false, false>(p, row_tiles(rows), terms, st);
}

void gemm_r8_n4_q(const R8& w, const uint8_t* q, const uint8_t* s, int rows, uint8_t* q_out, uint8_t* s_out, cudaStream_t st,
                  int terms) {
    if (rows <= 0) return;
    n4::PN p = dense(w, q, s, rows, q_out, w.n);
    p.ys = s_out;
    launch<GemmEpi::relu2_f16, false, true>(p, row_tiles(rows), terms, st);
    fix_kernel<<<(rows + 7) / 8, 256, 0, st>>>(s_out, rows, w.n);
}

void gemm_r8_n4_out(const R8& w, const uint8_t* q, const uint8_t* s, int rows, uint8_t* q_out, uint8_t* s_out, cudaStream_t st,
                    int terms) {
    if (rows <= 0) return;
    n4::PN p = dense(w, q, s, rows, q_out, w.n);
    p.ys = s_out;
    launch<GemmEpi::store_f16, false, true>(p, row_tiles(rows), terms, st);
}

void gemm_r8_n4_split(const R8& w, const uint8_t* q, const uint8_t* s, int rows, __half* y, int ldy, int nsplit, float* y2,
                      int ldy2, cudaStream_t st, int terms) {
    if (rows <= 0) return;
    n4::PN p = dense(w, q, s, rows, y, ldy);
    p.y2 = y2, p.ldy2 = ldy2, p.nsplit = nsplit;
    launch<GemmEpi::store_f16, false, false>(p, row_tiles(rows), terms, st);
}

void gemm_r8_grouped_n4(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const uint8_t* q,
                        const uint8_t* s, const int* gather_dev, __half* y, int ldy, cudaStream_t st, int terms) {
    if (ntiles <= 0) return;
    n4::PN p = grouped(groups_dev, n, k, tiles_dev, q, s, gather_dev);
    p.y = y, p.ldy = ldy;
    launch<GemmEpi::store_f16, true, false>(p, ntiles, terms, st);
}

void gemm_r8_grouped_n4_q(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const uint8_t* q,
                          const uint8_t* s, const int* gather_dev, int rows, uint8_t* q_out, uint8_t* s_out,
                          cudaStream_t st, int terms) {
    if (ntiles <= 0) return;
    n4::PN p = grouped(groups_dev, n, k, tiles_dev, q, s, gather_dev);
    p.y = q_out, p.ys = s_out, p.ldy = n;
    launch<GemmEpi::relu2_f16, true, true>(p, ntiles, terms, st);
    fix_kernel<<<(rows + 7) / 8, 256, 0, st>>>(s_out, rows, n);
}

void gemm_r8_grouped_n4_out(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const uint8_t* q,
                            const uint8_t* s, const int* gather_dev, uint8_t* q_out, uint8_t* s_out, cudaStream_t st,
                            int terms) {
    if (ntiles <= 0) return;
    n4::PN p = grouped(groups_dev, n, k, tiles_dev, q, s, gather_dev);
    p.y = q_out, p.ys = s_out, p.ldy = n;
    launch<GemmEpi::store_f16, true, true>(p, ntiles, terms, st);
}

}  // namespace fp4::nh
