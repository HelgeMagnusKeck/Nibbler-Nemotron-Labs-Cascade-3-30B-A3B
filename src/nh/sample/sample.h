// sample.h - the next-token sampler at the end of the decode graph: repetition penalties, top-k, temperature,
// top-p, min-p and a seeded draw, plus the logprobs of the raw logits. It replaces argmax_next (src/nh/kernels.h):
// fixed launches, no host synchronisation, its parameters read from device memory, so one CUDA graph serves every
// request and the host changes them with a cudaMemcpyAsync before it launches the graph.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::nh {

inline constexpr int kSampleCandidates = 256;    // the largest raw logits the sampling stages see
inline constexpr int kSampleMaxVocab = 1 << 17;  // 131072: token ids fit the 17 bits the ranking keys keep for them
inline constexpr int kSampleMaxTop = 20;         // most likely tokens SampleOut lists

// In device memory. The host writes it (cudaMemcpyAsync on the graph's stream) before a request's first step.
struct SampleParams {
    float temperature;     // <= 0 (or NaN): greedy, no randomness (see sample_next)
    float top_p;           // >= 1: off. Keeps the smallest set of most likely tokens whose mass >= top_p
    float min_p;           // <= 0: off. Keeps tokens with p >= min_p * p_max (p after temperature)
    int32_t top_k;         // <= 0 or > 256: the 256 candidates (see below)
    uint64_t seed;
    float presence;        // OpenAI presence penalty: logit -= presence if the token is in the window
    float frequency;       // OpenAI frequency penalty: logit -= frequency * count in the window
    float repetition;      // llama.cpp repeat penalty, 1 = off, must be > 0: logit /= r if logit > 0, else *= r
    int32_t last_n;        // the window: ids[max(0, pos + 1 - last_n) .. pos], prompt included (as llama.cpp's
                           // ring of accepted tokens); 0: no penalties; < 0: ids[0 .. pos]
    int32_t top_logprobs;  // < 0 or 0: none listed; 1..20: that many most likely tokens in SampleOut
    uint32_t step;         // the draw's counter, incremented by every call (prompt positions included)
};
static_assert(sizeof(SampleParams) == 48);

// In mapped host memory, written by every call.
struct SampleOut {
    int32_t token;
    float logprob;                       // ln p(token) under the softmax of the raw logits over the whole vocabulary
    int32_t n_top;                       // min(max(top_logprobs, 0), 20, candidates)
    int32_t top_ids[kSampleMaxTop];      // most likely first (raw logits), ties to the lower id
    float top_logprobs[kSampleMaxTop];   // their ln p, as logprob
};

// Chooses the next token from logits[vocab] (fp32, device; not modified, so the raw logits stay readable after the
// step); writes ids[*pos + 1] unless *pos + 1 < *prompt_end (a prompt position: the next id is the prompt's own);
// writes *out (a system fence before *pos moves, as argmax_next); increments params->step; then *pos += 1.
// vocab: 1 .. kSampleMaxVocab. Three kernels on s, a fixed configuration for a given vocab, so the call can be
// captured in a graph. Their scratch is device-global: one call in flight per process, as argmax_next.
// Measured in a graph of 100 calls (RTX 4070 Laptop, 131072 logits; tests/nh/sample): 15 us greedy or sampled,
// +2 us with penalties over 64 tokens, +6 us over 100000; argmax_next's two kernels take 16 us. 24 us when more than
// 1024 logits share the first radix bin of the 256th (1/8 octave; e.g. all logits near 20 +- 0.5: the second level
// runs); 224 us when more than 1024 are equal to about 2^-15 relative there (never in model logits; all equal: ties).
//
// The chain (llama.cpp's sampler stages, in the order vLLM and transformers apply them):
//   1. penalties, for each distinct token of the window, as llama.cpp: first the repeat penalty (logit /= r if
//      logit > 0, else logit *= r), then logit -= frequency * count + presence * [count > 0];
//   2. top-k on the penalized logits (ties to the lower id);
//   3. temperature: z = logit / T, softmax;
//   4. top-p: the smallest prefix of the sorted tokens whose mass (of the top-k set) >= top_p;
//   5. min-p: drop tokens with p < min_p * p_max;
//   6. one draw from what is left: u = Philox4x32-10(key = seed, counter = step), 24 bits, inverse CDF.
//   llama.cpp's default chain applies temperature last, after top-p and min-p; here top-p and min-p see the
//   tempered distribution (the order model cards' recommended settings are tuned with in vLLM and transformers).
// Greedy (temperature <= 0): without penalties exactly argmax_next's token (the largest logit, ties to the lower id,
// NaN ignored); with penalties the largest penalized logit, as llama.cpp's chain gives at temperature 0.
//
// Candidates: the stages above see only the 256 largest raw logits (ties to the lower id), found by an exact radix
// select over the whole vocabulary; logits of -inf (a mask; NaN counts as -inf) are never candidates, so fewer than
// 256 remain when fewer are finite. That is exact when the penalties only lower logits (presence >= 0, frequency >= 0,
// repetition >= 1) and the window holds at most 256 - top_k (greedy: 255) distinct candidates, e.g. always for
// last_n = 64 and top_k <= 192. Window ids outside 0 .. vocab - 1 are ignored. Otherwise it approximates:
//   - top_k <= 0 or > 256 acts as top_k = 256: tokens below the 256th raw logit are never drawn;
//   - a negative penalty never lifts a token from below the 256th raw logit into the set;
//   - a window holding more than 256 - top_k of the candidates may leave out an unpenalized token below the 256th.
// logprob and the top list always come from the raw logits (before penalties and temperature), with the log-sum-exp
// over all vocab logits.
void sample_next(const float* logits, int vocab, SampleParams* params, int* ids, int* pos, const int* prompt_end,
                 SampleOut* out, cudaStream_t s);

// The same as `rows` calls (1 .. kSampleRows) for the rows of logits [rows][vocab], in one: out [rows], row t takes
// position *pos + t and draw step + t. The ids between must be there already (drafts before *prompt_end): no row sees another's
// choice. own: row t has params[t] and pos[t] for itself, and neither they nor step move. N1X only (its own scratch of
// 36 MB).
inline constexpr int kSampleRows = 64;
void sample_rows(const float* logits, int vocab, int rows, SampleParams* params, int* ids, int* pos, const int* prompt_end,
                 SampleOut* out, cudaStream_t s, bool own = false);

// For tests: how the last call found its candidates. g1: logits at or above the threshold bin of the first 12-bit
// radix level (>= the candidate count); at most 1024 are ranked directly, more run the second level, g2 (= g1 when it
// was skipped); fallback: more than 1024 remained after the second (near-ties), so the last block finished the select
// over the whole vocabulary alone (slower). Synchronous; not in a graph.
struct SampleStats {
    int g1, g2, fallback;
};
cudaError_t sample_stats(SampleStats* st);

}  // namespace fp4::nh
