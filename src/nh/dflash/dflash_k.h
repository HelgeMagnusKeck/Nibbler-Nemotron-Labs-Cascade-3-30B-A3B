// dflash_k.h - the sizes and the CUDA kernels of the DFlash 2 drafter (dflash.h): a block of 8 rows through 5 layers,
// the target's hidden states ("taps") into its K/V rings, the candidates and the walk that picks the drafts. FP16
// between the steps, FP32 sums, weights in the target's R8 form. Launchers only: none allocates or synchronises.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "src/nh/machine.h"
#include "src/nh/nh.h"

namespace fp4::nh::df {

inline constexpr int kDLayers = 5, kDBlock = 8, kDDrafts = kDBlock - 1, kDInter = 4096, kDMask = 990;
inline constexpr float kDEps = 1e-6f;
inline constexpr int kDTaps = 6, kDTapLayer[kDTaps] = {1, 5, 19, 29, 41, 51};   // the residual after these layers
inline constexpr int kDGroups = kHidden / 16, kDDyn = 4 * kDGroups;              // a row's conv kernels: [side][tap][168]
inline constexpr int kDKv = 2 * kKVDim;                                          // 512: k | v
inline constexpr int kDWindow = 4096;    // context positions a block sees (the last layer was trained without a limit)
inline constexpr int kDRing = 8192;      // K/V cells per layer: the window, and room to go back after a long reply
// Tap rows kept until they are committed, a power of two: after a step at most half of them wait (DFlash::keep_up), and the
// next step adds its own, up to kVerifyRows.
inline constexpr int kDTapCells = 2 * std::max(64, kVerifyRows);
inline constexpr uint64_t kDTapHalves = static_cast<uint64_t>(kDTapCells) * kDTaps * kHidden;
inline constexpr int kDCommit = 8;       // rows a draft pass commits first
inline constexpr int kDRank = 256, kDTop = 16;
// The drafts come from the whole head: its first 65,536 rows alone (99 MB less to read, ~0.37 ms of a ~15 ms round) kept
// 1.55 / 2.15 instead of 1.73 / 2.44 of 7 drafts (new code / Python, tools/ref/dflash2_eval.py --vocab), 3-4 % fewer
// tokens a round.
inline constexpr int kDHead = kVocab;
inline constexpr int kDChunk = 4096, kDChunks = kDHead / kDChunk;
// Keys and values that one block of the attention reads. Each leaves 130 floats a head and row, with 64 keys twice what
// it read: on the N1X a pass over a full window took 2.84 ms with 64, 2.51 with 128, 2.26 with 256, 2.27 with 512
// (2026-12-25). The laptop's was not measured.
#ifdef NIBBLER_N1X
inline constexpr int kDSplit = 256;
#else
inline constexpr int kDSplit = 64;
#endif
inline constexpr int kDSplits = kDWindow / kDSplit + 2;
inline constexpr int kDPart = 16 * 130;  // floats of one (range, KV head, row) partial of the attention

constexpr int tap_index(int layer) {
    for (int k = 0; k < kDTaps; ++k)
        if (kDTapLayer[k] == layer) return k;
    return -1;
}

// What the host says before a pass (mapped memory) and what the pass's first kernel makes of it (device).
struct In {
    int32_t from;   // first position to commit
    int32_t end;    // behind the last one
    int32_t lo;     // the lowest position the rings hold
    int32_t pad;
};
struct Ctl {
    int p;          // the anchor's position
    int first;      // position of the commit's row 0 (end - kDCommit; rows before `from` are skipped)
    int from;
    int lo;
};
struct Out {
    int32_t token[kDDrafts];
    float p[kDDrafts];     // the chosen candidate's share among the 16, given the draft before it
};

// Tap cells: [cell][kDTaps][kHidden] fp16, position mod kDTapCells. Rows of x at positions *pos + r. chain: a link of
// a chain of overlapping kernels (pdl.cuh).
void tap_rows(const float* x, const int* pos, int rows, int tap, uint16_t* cells, cudaStream_t s, bool chain = false);

// ctl from in; the block's rows: resid = embedding (anchor ids[*pos], then masks), x = fp16(norm(resid) * w).
void begin(const In* in, const int* ids, const int* pos, const uint16_t* emb, const float* w, Ctl* ctl, float* resid,
           uint16_t* x, cudaStream_t s);
void begin_commit(const In* in, Ctl* ctl, cudaStream_t s);

// y = W x for up to 8 rows on the tensor cores (fp16 operands, fp32 sums; the weights read once, no shared copy of
// them). One launch may take two matrices with the same x (b: null or the second, n % 64 == 0 for a).
struct Prod {
    const uint8_t *nib = nullptr, *scl = nullptr;
    float gscale = 0;
    int n = 0;
    float* y = nullptr;          // [splits][rows][ldy]: with splits > 1 the sum over the splits is the product
    int ldy = 0;
    int splits = 1;              // blocks per 64 outputs, each with a share of the inputs: a matrix of few outputs
                                 // keeps too few loads in flight otherwise. Whoever reads y adds the splits up
};
inline constexpr int kDSplitsDyn = 4, kDSplitsOut = 2;   // the conv kernels' products (672 outputs), o and down (2,688)
void prod8(const Prod& a, const Prod* b, int k, const uint16_t* x, int ldx, int rows, cudaStream_t s);
// The fc product: kDTaps matrices [kHidden][kHidden] one after the other in memory, x from the tap cells of ctl's
// commit; y [kDTaps][kDCommit][kHidden], one part a tap.
void prod8_taps(const Prod& a, const uint16_t* cells, const Ctl* ctl, cudaStream_t s);
// Gate and up in one matrix, groups of 8 rows in turn (gate, up, gate, ...): x2 = fp16(silu(gate) * up) [rows][n / 2].
void prod8_gate(const Prod& a, int k, const uint16_t* x, int ldx, uint16_t* x2, int ldy, cudaStream_t s);

// out = fp16(norm(x) * w), rows of kHidden; x the sum of `splits` arrays of `rows` rows.
void norm_rows(const float* x, const float* w, int rows, uint16_t* out, cudaStream_t s, int splits = 1);
// Block rows only; dyn [kDSplitsDyn][8][kDDyn], o [kDSplitsOut][8][kHidden]. y[r][c] = (base[0][c] + d[r][0][c / 16]) x[r][c] + (base[1][c] + d[r][1][c / 16]) x[r - 1][c].
void conv_in(const uint16_t* x, const float* dyn, const float* base, uint16_t* y, cudaStream_t s);
// resid += the same convolution (side 1) of o; x = fp16(norm(resid) * w).
void conv_out(const float* o, const float* dyn, const float* base, const float* w, float* resid, uint16_t* x,
              cudaStream_t s);

// q (null: context rows) and k normed per head and rotated, k and v into the layer's ring at the rows' positions.
struct Heads {
    const float *q = nullptr, *kv = nullptr;   // [r][ldq], [r][ldkv]
    int ldkv = 0;
    const float *qn = nullptr, *kn = nullptr;  // [128] each; context rows: kn + layer * 128
    uint16_t* qo = nullptr;                    // [r][32][128]
    uint16_t* ring = nullptr;                  // [layer]: K [kDRing][2][128], then V
    int layers = 1;                            // context rows: kv holds that many layers side by side
    const Ctl* ctl = nullptr;
    const double* freq = nullptr;              // [64] theta^(-2 i / 128)
    int base = -1;                             // >= 0: row 0's position (a prompt's rows); else ctl's
};
inline constexpr uint64_t kDRingHalves = static_cast<uint64_t>(kDRing) * kKVDim * 2;   // of one layer
void heads_block(const Heads& h, cudaStream_t s);
void heads_context(const Heads& h, int rows, cudaStream_t s);

// The block's rows over the ring's window and each other (no mask inside the block). part: [kDSplits][2][8][kDPart].
void attend(const uint16_t* q, const uint16_t* ring, const Ctl* ctl, float* part, cudaStream_t s);
void attend_merge(const float* part, const Ctl* ctl, uint16_t* out, cudaStream_t s);

// The 16 best of each row's kDHead logits: first per chunk, then merged and walked: draft j is the candidate c with
// the largest logit + sum_r A[previous][r] g[j][r] B[c][r].
void top_chunks(const float* logits, float* cv, int* ci, cudaStream_t s, int rows = kDDrafts);
void top_merge(const float* cv, const int* ci, float* val, int* id, cudaStream_t s, int rows = kDDrafts);
void walk(const float* val, const int* id, const float* g, const uint16_t* A, const uint16_t* B, const int* ids,
          const int* pos, Out* out, cudaStream_t s);

// *at = the GPU's nanosecond clock once everything before it on the stream is done (events do not time the inside of a
// graph on the N1X).
void stamp(uint64_t* at, cudaStream_t s);
// Prompts: rows of fp32 to fp16.
void to_half(const float* x, int rows, uint16_t* y, cudaStream_t s);

}  // namespace fp4::nh::df
