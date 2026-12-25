// many_k.h - the kernels of the drafter's pass for several sequences at once (--slots, DFlash::draft_many): a block of 8
// rows for each, stacked, so every weight is read once for all of them; reading the weights is nine tenths of a pass. A
// table says which slot a block belongs to. The arithmetic is dflash_k.h's. Built for the N1X only: calls stand behind
// machine.h's kRowSteps.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "src/nh/dflash/dflash_k.h"

namespace fp4::nh::df {

inline constexpr int kDMany = 8;   // blocks at most
// The passes there are: 2, 4 or 8 blocks. Fewer sequences leave blocks idle.
constexpr int many_blocks(int sequences) { return sequences <= 2 ? 2 : sequences <= 4 ? 4 : 8; }

// The host's word before a pass (mapped memory), and what its first kernel makes of it (device).
struct ManyIn {
    struct Seq {
        int32_t slot;    // -1: an idle block
        int32_t p;       // the position of its last token, not run yet
        int32_t token;   // and that token
        int32_t from, end, lo;   // as In
    } seq[kDMany];
};
struct ManyTab {
    Ctl ctl[kDMany];
    int32_t slot[kDMany];
};

void many_begin(const ManyIn* in, const uint16_t* emb, const float* w, ManyTab* tab, float* resid, uint16_t* x, int blocks,
                cudaStream_t s);
// prod8, prod8_taps (cells: slot 0's) and prod8_gate over 8 * blocks rows; y [splits][8 * blocks][ldy].
void many_prod(const Prod& a, const Prod* b, int k, const uint16_t* x, int ldx, int blocks, cudaStream_t s);
void many_prod_taps(const Prod& a, const uint16_t* cells, const ManyTab* tab, int blocks, cudaStream_t s);
void many_prod_gate(const Prod& a, int k, const uint16_t* x, int ldx, uint16_t* x2, int ldy, int blocks, cudaStream_t s);
void many_conv_in(const uint16_t* x, const float* dyn, const float* base, uint16_t* y, int blocks, cudaStream_t s);
void many_conv_out(const float* o, const float* dyn, const float* base, const float* w, float* resid, uint16_t* x, int blocks,
                   cudaStream_t s);
// h.ring: slot 0's, of the layer (block) or of the first one (context); h.ctl is not read.
void many_heads_block(const Heads& h, const ManyTab* tab, int blocks, cudaStream_t s);
void many_heads_context(const Heads& h, const ManyTab* tab, int blocks, cudaStream_t s);
void many_attend(const uint16_t* q, const uint16_t* ring, const ManyTab* tab, float* part, int blocks, cudaStream_t s);
void many_attend_merge(const float* part, const ManyTab* tab, uint16_t* out, int blocks, cudaStream_t s);
// val, id, g: 8 rows a block, the first one of no use. out [blocks].
void many_walk(const float* val, const int* id, const float* g, const uint16_t* A, const uint16_t* B, const ManyIn* in,
               Out* out, int blocks, cudaStream_t s);

}  // namespace fp4::nh::df
