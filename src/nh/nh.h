// nh.h - what the host code, the CUDA kernels and the core-side experts share about Nemotron-H (nemotron_h, the
// Cascade-3 checkpoint): its fixed sizes, the R8 layout of every 4-bit matrix, and the job and answer words the GPU
// and the cores pass each other through mapped host memory once per MoE layer. Plain C++, includable by nvcc.
#pragma once

#include <cstdint>

namespace fp4::nh {

// ------------------------------------------------------------------------------------------------ model sizes
// Checked against config.json at load (model.cpp); a different checkpoint of the family is refused, not guessed at.
inline constexpr int kHidden = 2688;
inline constexpr int kVocab = 131072;
inline constexpr int kLayers = 52;
inline constexpr char kPattern[] = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
inline constexpr int kMambaLayers = 23, kMoeLayers = 23, kAttnLayers = 6;
// Mamba-2
inline constexpr int kMHeads = 64, kMHeadDim = 64, kMState = 128, kMGroups = 8, kConvK = 4;
inline constexpr int kMInner = kMHeads * kMHeadDim;                  // 4096
inline constexpr int kMConv = kMInner + 2 * kMGroups * kMState;      // 6144: x | B | C
inline constexpr int kMInProj = kMInner + kMConv + kMHeads;          // 10304: z | xBC | dt
inline constexpr int kMNormGroup = kMInner / kMGroups;               // 512
// attention
inline constexpr int kQHeads = 32, kKVHeads = 2, kHeadDim = 128;
inline constexpr int kQDim = kQHeads * kHeadDim;                     // 4096
inline constexpr int kKVDim = kKVHeads * kHeadDim;                   // 256
inline constexpr int kQKV = kQDim + 2 * kKVDim;                      // 4608: q | k | v
// MoE
inline constexpr int kExperts = 128, kTopK = 6, kInter = 1856, kSharedInter = 3712;
inline constexpr float kRoutedScale = 2.5f;
inline constexpr float kEps = 1e-5f;

// ------------------------------------------------------------------------------------------------ R8 matrices
// Every 4-bit matrix (N outputs x K inputs, N % 8 == 0, K % 16 == 0) is NVFP4 values in one layout for the cores and
// the GPU alike, so an expert moves between system RAM and the GPU as plain bytes:
//   nib[N/8][K/16][64]: per group of 8 rows and block of 16 inputs, 4 chunks of 16 bytes; chunk c holds inputs
//                       4c..4c+3 of the block; byte j: low nibble = row j/4, high nibble = row 4 + j/4, input j%4.
//   scl[N/8][K/16][8]:  the 8 rows' E4M3 block scales.
//   gscale:             the matrix's FP32 scale (ModelOpt's weight_scale_2).
// value = e2m1(nibble) * e4m3(scale) * gscale. One register (AVX2) or one 16-byte load (a GPU lane) = 8 rows x 4
// inputs, so a block scale is applied as a vector of the 8 rows' scales (lab/hw/fp4cpu).
inline constexpr int kR8Chunk = 16, kR8Block = 64, kR8Scales = 8;
constexpr uint64_t r8_nib_bytes(int n, int k) { return uint64_t(n / 8) * (k / 16) * kR8Block; }
constexpr uint64_t r8_scl_bytes(int n, int k) { return uint64_t(n / 8) * (k / 16) * kR8Scales; }
constexpr uint64_t r8_bytes(int n, int k) { return r8_nib_bytes(n, k) + r8_scl_bytes(n, k); }

struct R8 {
    const uint8_t* nib = nullptr;   // r8_nib_bytes(n, k) bytes
    const uint8_t* scl = nullptr;   // r8_scl_bytes(n, k) bytes
    float gscale = 0.0f;
    int n = 0, k = 0;
};

inline constexpr uint64_t kExpertUpBytes = r8_bytes(kInter, kHidden);     // 2,806,272
inline constexpr uint64_t kExpertDownBytes = r8_bytes(kHidden, kInter);   // 2,806,272
inline constexpr uint64_t kExpertBytes = kExpertUpBytes + kExpertDownBytes;

// ------------------------------------------------------------------------------------------------ GPU <-> cores
// Once per MoE layer and token row the GPU's router kernel fills a MoeJob in mapped host memory with the experts
// the GPU does not hold, then stores seq; the cores (cpu_moe.cpp) compute them and store their sum into MoeDone.y,
// then MoeDone.seq. A wait kernel spins on MoeDone.seq. seq counts every handoff since the start (never reused).
inline constexpr int kMaxRows = 8;   // token rows of one decode step (1, or a verified draft)
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)   // padded to its alignment: wanted, a cache line of its own
#endif
struct alignas(64) MoeJob {
    volatile uint32_t seq;
    uint32_t layer;                  // MoE index 0..22
    uint32_t rows;                   // token rows in this step
    uint32_t pad_;
    // per row: the experts for the cores and their routing weights
    int32_t n[kMaxRows];
    int32_t ids[kMaxRows][kTopK];
    float w[kMaxRows][kTopK];
    // per row: the normed hidden state as int8 with one scale per 16 inputs, and -12 x the sum of each 16 int8 values
    // (the correction for the weights' +12 as the unsigned operand, cpu_moe.cpp)
    float xs[kMaxRows][kHidden / 16];
    int8_t xq[kMaxRows][kHidden];
    int32_t xc[kMaxRows][kHidden / 16];
};
// The GPU's guess of the next MoE layer's experts for the cores: the next layer's norm and router applied to the
// hidden state right after this MoE layer, written then. The cores read the cold ones into their caches while the
// GPU runs the Mamba / attention layers in between (lab/hw/cpumoe: the kernel runs ~1.8x faster from the caches).
struct alignas(64) MoeHint {
    volatile uint32_t seq;
    uint32_t layer;                  // MoE index of the layer guessed
    int32_t n;
    int32_t ids[kMaxRows * kTopK];
};
struct alignas(64) MoeDone {
    volatile uint32_t seq;
    uint32_t pad_[15];
    float y[kMaxRows][kHidden];      // per row: sum over the cores' experts of weight * expert(x)
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

// The layer plan: kind of each of the 52 layers and its index among the layers of its kind.
enum class Kind : uint8_t { mamba, moe, attn };
constexpr Kind layer_kind(int l) { return kPattern[l] == 'M' ? Kind::mamba : kPattern[l] == 'E' ? Kind::moe : Kind::attn; }
constexpr int layer_slot(int l) {
    int s = 0;
    for (int i = 0; i < l; ++i) s += layer_kind(i) == layer_kind(l);
    return s;
}

}  // namespace fp4::nh
