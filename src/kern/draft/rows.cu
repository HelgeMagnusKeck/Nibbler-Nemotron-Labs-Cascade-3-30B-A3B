// rows.cu - the drafter's NVFP4 products for 9..128 activation rows (draft_prod_rows): every value has the bits of
// src/kern/prod's prod() for its row alone, but the f16 activation rows pass through shared memory once per CTA and
// K step, where prod() and the prod_rows tiles let every warp (tile) read them from L2 again: at 16..64 rows those
// reads, not the weights, bound the drafter's products and its candidate screen (README "Many-row products"). The
// kernels are src/kern/prod/rows_core.cuh's (the head's screen runs them too); this file picks the form.
#include "src/kern/draft/draft.h"

#include "src/kern/prod/rows_core.cuh"

namespace fp4::kern {

int g_draft_rows_tree = -1;
int g_draft_rows_cl = -1;

size_t draft_rows_part_bytes(const ProdMatrix& m, int ncap) {
    if (m.chains <= 1) return 0;
    const int groups = ((m.M >> 4) + rowscore::kWarps - 1) / rowscore::kWarps;
    return static_cast<size_t>(groups) * m.chains * rowscore::kWarps * ((ncap + 7) / 8) * 4 * 32 * 4;
}

cudaError_t draft_prod_rows(const ProdMatrix& m, const uint16_t* x16, int ldx, float* y, int ldy, int ncap,
                            const int* n_live, float* part, int* ctr, cudaStream_t st, bool pdl) {
    const int steps = m.K / 64;
    if (m.fmt != WFmt::nvfp4 || !m.w || !m.s || m.M % 16 || m.K % 256 || m.chains < 1 || m.chains > 8 ||
        steps % m.chains || (steps / m.chains) % 4 || !x16 || !y || ncap < 1 || ncap > kDraftRowsMax || ldx < m.K ||
        ldx % 8 || ldy < m.M)
        return cudaErrorInvalidValue;
    const rowscore::Args a{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, m.M, m.K, m.chains,
                           x16, ldx, y, ldy, ncap, n_live, part, ctr};
    // 33..64 rows of a 2- or 4-chain matrix (gate|up): all chains of a tile in one warp, the tree in registers
    // (README "Many-row products", lever 18); the one-chain form there wrote 12.6 MB of partial sums at 64 rows
    // and read them back.
    const bool tree = (m.chains == 2 || m.chains == 4) && ncap > 32 && ncap <= 64 &&
                      (g_draft_rows_tree < 0 ? true : g_draft_rows_tree > 0);
    if (tree) return rowscore::tree(a, rowscore::StoreY{}, st, pdl);
    // 8-chain matrices at 33..64 rows: 4 chains per CTA (the tree's lower levels in registers, a quarter of the CTAs and
    // of the partial sums; lever 18b) for the K = 2048 matrices of 2,048+ rows (o, q|k|v); kp, down and fc stay one chain
    const bool part4 = m.chains == 8 && ncap > 32 && ncap <= 64 &&
                       (g_draft_rows_cl < 0 ? m.K <= 2048 && m.M >= 2048 : g_draft_rows_cl > 0);
    if (part4) {
        if (!part || !ctr) return cudaErrorInvalidValue;
        return rowscore::partial(a, rowscore::StoreY{}, st, pdl);
    }
    if (m.chains > 1 && (!part || !ctr)) return cudaErrorInvalidValue;
    return rowscore::chains(a, rowscore::StoreY{}, st, pdl);
}

namespace {
// The selection's key of a screen value (hot_key in draft.cu): ascending keys for ascending floats, -0 below +0.
__device__ __forceinline__ uint32_t screen_key(float f) {
    const uint32_t b = __float_as_uint(f);
    return b & 0x80000000u ? ~b : b | 0x80000000u;
}
// The hot screen's epilogue (lever 18b): per row the largest key of the CTA's 128 ids (one chunk of the selection:
// shuffles over the 8 lanes of a column, then the 8 warps in shared memory) into ck[row][group] (the CTA owns its chunk:
// a plain store), and y as StoreY, but with `run` only where the chunk can still matter. run[row][32] holds running
// maxima: slot s the largest key so far of the chunks c = s mod 32 (atomicMax, from 0). Once no slot is 0, 32 distinct
// chunks have keys >= the smallest slot, so that value is a lower bound of kappa, the 32nd largest chunk key, and a
// chunk whose key is below it is never read by draft_hot_pick (it reads only chunks with keys >= kappa): its y is not
// written. Any value a slot held is the key of a finished chunk, so a stale read only lowers the bound.
struct ScreenKeys {
    uint32_t* ck;
    int ldc;
    uint32_t* run;   // null: write every y
    template <int NT>
    __device__ __forceinline__ void operator()(const rowscore::Args& a, int tile, bool has, int g, int t, int n,
                                               const float (&d)[NT][4]) const {
        __shared__ uint32_t red[rowscore::kWarps][NT * 8];
        __shared__ bool keep[NT * 8];
        const int warp = threadIdx.x >> 5, grp = tile >> 3;
        float y[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = 8 * nt + 2 * t + p;
                y[nt][p] = d[nt][p] * a.scale2, y[nt][p + 2] = d[nt][p + 2] * a.scale2;
                uint32_t k = has ? max(screen_key(y[nt][p]), screen_key(y[nt][p + 2])) : 0u;
#pragma unroll
                for (int s = 4; s < 32; s <<= 1) k = max(k, __shfl_xor_sync(0xffffffffu, k, s));
                if (g == 0) red[warp][col] = k;
            }
        __syncthreads();
        const int col = threadIdx.x;
        if (col < n) {
            uint32_t k = red[0][col];
#pragma unroll
            for (int w = 1; w < rowscore::kWarps; ++w) k = max(k, red[w][col]);
            ck[static_cast<size_t>(col) * ldc + grp] = k;
            bool kp = true;
            if (run) {
                uint32_t* r = run + col * 32;
                atomicMax(r + (grp & 31), k);
                uint32_t lb = 0xffffffffu;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const uint4 v = __ldcg(reinterpret_cast<const uint4*>(r) + q);
                    lb = min(lb, min(min(v.x, v.y), min(v.z, v.w)));
                }
                kp = k >= lb;
            }
            keep[col] = kp;
        }
        __syncthreads();
        if (!has) return;
        float* yt = a.y + tile * 16 + g;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = 8 * nt + 2 * t + p;
                if (col < n && keep[col]) {
                    yt[static_cast<size_t>(col) * a.ldy] = y[nt][p];
                    yt[static_cast<size_t>(col) * a.ldy + 8] = y[nt][p + 2];
                }
            }
    }
};
}  // namespace

cudaError_t draft_screen_rows(const ProdMatrix& m, const uint16_t* x16, int ldx, float* y, int ldy, int ncap,
                              const int* n_live, uint32_t* ck, int ldc, cudaStream_t st, bool pdl, uint32_t* run) {
    if (m.fmt != WFmt::nvfp4 || !m.w || !m.s || m.chains != 1 || m.M % (16 * rowscore::kWarps) || m.K % 256 || !x16 ||
        !y || !ck || ncap < 9 || ncap > 64 || ldx < m.K || ldx % 8 || ldy < m.M || ldc < m.M / (16 * rowscore::kWarps))
        return cudaErrorInvalidValue;
    const rowscore::Args a{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, m.M, m.K, 1,
                           x16, ldx, y, ldy, ncap, n_live, nullptr, nullptr};
    return rowscore::chains(a, ScreenKeys{ck, ldc, run}, st, pdl);
}

}  // namespace fp4::kern

// Bound probes (src/gpu/probe.h): this file's weight loads and product loops as family "rows" (probe builds only).
FP4_PROBE_FAMILY("rows")
