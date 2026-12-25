# tools/ref - Python references

Independent numpy programs to test the engine against. The Cascade-3 references (first section) run with
`%USERPROFILE%\AppData\Local\Programs\Python\Python313\python.exe -I` (numpy, tokenizers, jinja2; ml_dtypes for one
selftest check), no GPU. The files after that are inherited from Nibbler (Qwen4-35B-A3B).

## Cascade-3 (nemotron_h)

| File | What |
| --- | --- |
| `cascade_ref.py` | the model: checkpoint reader, BF16 / E4M3 / NVFP4 decoding, Mamba-2, attention and MoE layers, the per-sequence state for decoding; `selftest`, `run` |
| `cascade_golden.py` | writes the golden data: prompt A (chat) with 32 greedy decode steps and the decode-vs-batch check, prompt B (raw text) |
| `cascade_routing.py` | expert routing statistics over a 16K-token calibration corpus, for hot-expert placement |
| `cascade_quant.py` | dense-weight quantisation study: KL against the BF16 reference when classes of dense matrices are stored as the engine's NVFP4 or in 8-bit formats; the engine check with every class in NVFP4 |

The checkpoint (`%USERPROFILE%\models\cascade3-nvfp4`, or `CASCADE_MODEL_DIR`) is read through read-only memory maps
of the safetensors shards; nothing in that folder is imported or run (`chat_template.jinja` is rendered as data in
a sandboxed jinja2 environment). The math was taken from `modeling_nemotron_h.py` and `configuration_nemotron_h.py`
read as documentation, and cross-read with llama.cpp's `src/models/nemotron-h.cpp`, `mamba-base.cpp` and its NVFP4
converter.

### The model as implemented

- 52 layers, `config.json` pattern (M Mamba-2, E MoE, * attention); `x += mixer(RMSNorm(x) * norm.weight)`, eps 1e-5;
  logits = `lm_head(RMSNorm(x) * norm_f.weight)` (not tied). No embedding scale, no logit cap.
- Mamba-2: `in_proj` -> z 4096 | xBC 6144 | dt 64. Causal depthwise conv (kernel 4, tap 3 = current input) + bias,
  SiLU on all of xBC; x = 64 heads x 64, B and C 8 groups x 128, head h reads group h // 8. dt = softplus(dt +
  dt_bias), **no clamp** (`time_step_limit` is absent from config.json; the code's default is (0, inf); `time_step_min
  / max / floor` only initialise dt_bias). A = -exp(A_log). h = exp(dt A) h + (dt B) x; y = C.h + D x. Gated norm:
  g = y * silu(z), RMS over groups of 512 channels (eps 1e-5), times norm.weight; then `out_proj`.
- Attention: q 32 heads, k/v 2 heads (query head h reads kv head h // 16), head dim 128, no rotary embedding, no
  QK norm, causal softmax of q.k / sqrt(128).
- MoE: scores = sigmoid(u @ gate.weight^T) in float32 (gate.weight is stored BF16); top 6 by scores +
  `e_score_correction_bias` (n_group = topk_group = 1, so group selection is a no-op); weights = the chosen scores
  (without the bias) / (their sum + 1e-20) x 2.5. Experts: down(relu(up u)^2), no gate. The shared expert (width
  3712, same form) takes the same normed input and is added with weight 1.
- NVFP4 experts: `weight` U8 [rows, K/2], low nibble = column 2j, high nibble = column 2j+1; `weight_scale`
  F8_E4M3 [rows, K/16], block j = columns 16j..16j+15; `weight_scale_2` F32 scalar. w = e2m1 x (e4m3 x scale_2).
  `input_scale` is not used (activations are not quantised).

Notes on the official code (where it is not a description of the model to copy):

- Its slow PyTorch prefill path expands B and C with `repeat(1, 1, heads // groups, 1)`, which makes head h read group
  h % 8; its own decode path, the mamba_ssm kernels it normally uses, and llama.cpp use h // 8 (repeat_interleave).
  The reference uses h // 8; llama.cpp's identical greedy output (below) agrees.
- `NemotronHBlock` calls the attention mixer without the cache, so its cached generation would attend to the new
  token only; `NemotronHSdpaAttention` reshapes its output to hidden_size (2688) instead of 32 x 128 = 4096. The
  eager attention class is the correct reading.
- Its conv cache keeps 4 inputs; the next step uses only the last 3 (saved here as the conv state).
- `residual_in_fp32` is false (the BF16 original keeps the residual in BF16); this reference keeps everything in
  float32.
- `tokenizer.json`'s post-processor would add `<s>`; `tokenizer_config.json` has `add_bos_token: false` and the chat
  template writes no `<s>`, so none is added. `generation_config.json` stops at ids 2 and 11.

### Arithmetic (the definition)

- float32 everywhere: weights exactly as stored (BF16 -> float32 is exact; the block scale e4m3 x scale_2 is rounded
  to float32 once, then multiplied by the E2M1 code, exact for 0, 0.5, 1, 2, 4), products by numpy's OpenBLAS sgemm,
  norms / softmax / sigmoid in float32 (stable forms).
- The Mamba scan runs token by token (`ssm_scan_sequential`, the decode form; head-vectorised) for every saved
  prompt. `ssm_scan_chunked` (the chunked SSD form, float64 log-decay sums) gives the same results to ~3e-7
  relative and is used for the routing corpus, where it is faster.
- Router top-6 and argmax/top-20: ties to the lower index. Expert ids are saved in descending score + bias order.
  Routed experts are summed in ascending expert id, then the shared expert is added.
- Prompts run layer by layer; MoE layers dequantise only the experts the rows chose (in parallel threads), with an
  LRU cache of dequantised experts for decoding.

### Commands

| Command | What | Time on this machine |
| --- | --- | --- |
| `cascade_ref.py selftest [--scan-scales]` | number formats against ml_dtypes; the dense quantisers (E4M3 and E2M1 rounding as quant.cpp rounds, `nvfp4` bit-exact against a scalar transcription of `quant_bf16_r8`, the improved 4-bit never worse per block); chunked scan == sequential scan; token-by-token scan bit-identical to the batch; NVFP4 shapes; nibble order by next-token loss (both orders); first 5 layers with both scans; `--scan-scales`: all 1.84 G E4M3 block scales for NaN / sign; exit 0/1 | ~44 s |
| `cascade_ref.py run "text"` | top-10 next tokens after a raw text | ~10-60 s |
| `cascade_golden.py [--out DIR] [--steps 32]` | writes the golden data below and `manifest.json` | ~400 s |
| `cascade_routing.py [--out DIR] [--chunk 2048] [--dry]` | routing statistics; `--dry` builds and lists the corpus only | ~590 s (16,384 tokens) |
| `cascade_quant.py --set full --prompts ab --tag ab` | 34 configurations (each class alone in NVFP4 / FP8 per row / int8 per row / MXFP8, all classes in each, improved NVFP4) on prompts A + B, sequential scan; writes `quant_study_ab.json`, `a/logits_last_dense_nvfp4.f32` and compares the engine's logits (`--engine-logits`) | 1,885 s (with another job using all cores for the first half) |
| `cascade_quant.py --set loo --prompts ab --chunks 0 --tag loo` | every class NVFP4 but one in int8 per row, for each class; all int8; `copy` (the quantised path with unchanged weights, must give 0) and `noise` (weights x (1 + 2^-10 N(0,1))); prompts A + B + corpus chunk 0, chunked scan; `quant_study_loo.json` | 1,724 s |
| `cascade_quant.py --set "cum+int8_row:out_proj,o_proj;shared_up;lm_head;shared_down" --prompts ab --chunks 0 --tag cum` | every class NVFP4 but a growing set in int8 per row ({out_proj, o_proj}, then + shared_up, + lm_head, + shared_down); `quant_study_cum.json` | 611 s |

### Golden data (`%USERPROFILE%\models\cascade3-golden`, 32 MB)

Raw little-endian row-major arrays; `manifest.json` lists every file with dtype, shape and meaning, plus the
checkpoint's sha256 values, the arithmetic, the decode-vs-batch numbers and run times.

| Files | Contents |
| --- | --- |
| `a/prompt.txt`, `a/token_ids.i32` | prompt A: system + user message asking for a small C++ function (`parse_version`), rendered by `chat_template.jinja` with the generation prompt, thinking on (ends with `<think>`); 285 tokens, no `<s>` |
| `a/positions.i32`, `a/embeddings.f32`, `a/resid_after_layer.f32` [52, 3, 2688], `a/final_norm.f32` | positions 0, 1, last: embedding rows, the residual stream after every layer, the norm_f output |
| `a/logits_last.f32` [131072], `a/top20_ids.i32`, `a/top20_logits.f32` [285, 20] | full logits of the last position; top-20 of every position |
| `a/layer{00,01,05}_mixer_{in,out}.f32` [285, 2688] | first Mamba, first MoE, first attention layer: normed mixer input and mixer output at every position |
| `a/layer00_conv_state.f32` [3, 6144], `a/layer00_ssm_state.f32` [64, 64, 128] | layer 0 state after the prompt: the last 3 conv inputs (xBC before conv/SiLU, oldest first) and h[head, p, n] |
| `a/moe_layers.i32` [23], `a/moe_expert_ids.i32`, `a/moe_expert_weights.f32` [23, 285, 6] | routing of every MoE layer and position |
| `a_decode/gen_ids.i32` [33] | gen[0] = argmax of the prompt's last logits; decode step s feeds gen[s] at position 285 + s, gen[s+1] = its argmax |
| `a_decode/top20_{ids,logits}` [32, 20], `a_decode/logits_step00.f32`, `logits_step31.f32` | per decode step; full logits of steps 0 and 31 |
| `b/...` | prompt B: 64 tokens of raw English text (no template, no `<s>`), the same files as `a/` |
| `routing_stats.json`, `routing/corpus_ids.i32`, `routing/chunk_offsets.i32` | written by `cascade_routing.py` (below) |
| `a/logits_last_dense_nvfp4.f32` [131072] | prompt A's last-position logits with every dense BF16 class quantised as `src/nh/quant.cpp` does (sequential scan, as `logits_last.f32`); written by `cascade_quant.py` |
| `quant_study_{ab,loo,cum}.json` | `cascade_quant.py`'s results: bytes per class and format, mean KL and top-1 agreement per configuration and sequence; loo and cum also median / p90 / max KL, the share in the top 5 % of positions, weight relative RMS errors |

`routing_stats.json`: `counts` = 23 lists (MoE layers in model order, `moe_layer_ids` = 1, 3, 6, ...) of 128 choice
counts; `weight_sums` the same shape; `tokens`; `skew_by_count` / `skew_by_weight_sum` per layer (share of choices of
the top 32 and top 51 experts, experts needed for 50 / 80 / 90 %); `per_chunk_counts` [8][23][128]; the corpus
(`chunks`: what, tokens, documents). The corpus: 2,048 tokens each of C++/CUDA from this repository's `src/`, C++
from llama.cpp `src/` + `common/`, Python (`tools/`, llama.cpp `gguf-py`, converter), TypeScript (llama.cpp
`ui/apps/chat`), three chunks of chat-formatted coding conversations (questions with short answers written for this
corpus, code reviews of repository excerpts, a tool-calling agent session), and English prose (Markdown docs); each
chunk from a fresh state.

### Results (2026-12-22)

- `selftest`: all checks pass. Nibble order by next-token loss on 25 tokens: mean NLL 2.55 with low nibble = even
  column, 10.29 with the other order. (Comparing column statistics with the shared expert was tried first and is no
  test: its sign differs between layers.) All 1,835,925,504 block scales: no NaN, no sign bit; 99.8 % of the blocks
  of expert 0 use code 6, as ModelOpt's amax / 6 scaling should give.
- Prompt A, greedy from `<think>` (p = 0.61 for the first token): `*   Function signature:
  \`std::optional<std::array<int, 3>> parse_version(std::string_view text)\`.\n    *   Input: Semantic`.
- llama.cpp (build-fork, `cascade3-nvfp4.gguf` = the same NVFP4 weights, GPU, prompt A's token ids, greedy, run once by
  hand through `tools\gpu.ps1`): the same 33 tokens; first-token probabilities 0.58 / 0.23 / 0.055 / 0.051 / 0.038
  (`*`, `The`, `Write`, `Ex`, `We`) against the reference's 0.61 / 0.23 / 0.052 / 0.050 / 0.024.
- Decode form vs one batch over prompt + 32 generated tokens: logits max |diff| 5.3e-5 (logits up to 40.5, mean
  |diff| 5.6e-6), argmax and top-20 sets equal at all 32 steps; states after all tokens within 1.1e-5 relative (conv,
  SSM, K, V). The chunked scan in the batch: 5.4e-5, also all equal.
- Times: prompt A prefill 66 s (285 tokens), 32 decode steps 69 s, each 317-token batch check 80-110 s, prompt B 73 s;
  dequantising experts is about half of it (12,682 expert dequantisations, 177 s).
- Routing (16,384 tokens, 98,304 choices per layer): the 32 most used experts (25 %) receive 48.5 % of the choices on
  average over the 23 MoE layers, the 51 most used (40 %) 64.6 %; 34 / 75 / 94 experts cover 50 / 80 / 90 %. Layers 1
  and 3 are nearly flat (31.5 / 32.6 % for the top 25 %), layers 8-27 the most skewed (50-55 %); no expert is never
  chosen. The hot set depends on the content: the top 32 of source code and of chat share 21 of 32 experts (two
  halves of the source code: 22), of code and prose 13; the overall top 32 receive 52 % of source-code choices, 46 %
  of chat, 43 % of prose.

### Dense quantisation study (`cascade_quant.py`, 2026-12-22)

`Model(dense_quant=...)` / `forward(quants=...)` replace classes of BF16 dense matrices by their quantised and
dequantised float32 values (`DENSE_SCHEMES` in `cascade_ref.py`); routed experts stay as shipped, the router float32,
embeddings BF16, activations float32. `nvfp4` is `src/nh/quant.cpp`'s `quant_bf16_r8` exactly: gs = absmax /
(6 x 448) per matrix (q, k, v stacked into one matrix, one gs), per row and block of 16 scale = E4M3 of (block amax / 6)
/ gs (round to nearest, ties to the even code, saturating at 448), codes = E2M1 of w / (scale x gs) (ties to the even
code), value = (code x scale) x gs; the selftest compares it bit for bit with a scalar transcription of the C++ code.
8-bit formats: `fp8_row` (E4M3, float32 scale = row absmax / 448), `int8_row` (symmetric, scale = row absmax / 127,
round half to even), `mxfp8` (OCP: E4M3 elements, power-of-two scale 2^(floor(log2 block amax) - 8) per 32).
`nvfp4_mse`: per block the E4M3 scale with the smallest squared error among E4M3(amax / 6 / gs x f), f = 1 and 0.80 to
1.10 in steps of 0.025. KL = mean over every position of KL(ref || quantised) in nats (float64 log-softmax of the
float32 logits); top-1 = share of positions whose argmax agrees.

Engine check (prompt A, last position, sequential scan): the reference with every class in `nvfp4` against the
engine's logits: KL(ref_nvfp4 || engine) 8.65e-6, KL(engine || ref_nvfp4) 8.67e-6, max |logit difference| 0.094,
argmax 1042 in both, p(top) 0.46876 against 0.46869. The quantisation alone moves the reference by KL(ref_bf16 ||
ref_nvfp4) = 0.2026 (p(top) 0.607 -> 0.469); the engine's KL to the BF16 reference is 0.2041.

Bytes (over all layers; 4-bit = codes + E4M3 scales + one float32 per matrix; 8-bit per row = elements + a float32
per row; MXFP8 = elements x 33/32):

| Class | Elements | NVFP4 MB | int8 / fp8 row MB | MXFP8 MB | 8-bit minus 4-bit MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mamba in_proj | 637,034,496 | 358.3 | 638.0 | 656.9 | 279.7 |
| Mamba out_proj | 253,231,104 | 142.4 | 253.5 | 261.1 | 111.0 |
| attention qkv | 74,317,824 | 41.8 | 74.4 | 76.6 | 32.6 |
| attention o_proj | 66,060,288 | 37.2 | 66.1 | 68.1 | 29.0 |
| shared up | 229,490,688 | 129.1 | 229.8 | 236.7 | 100.7 |
| shared down | 229,490,688 | 129.1 | 229.7 | 236.7 | 100.6 |
| lm_head | 352,321,536 | 198.2 | 352.8 | 363.3 | 154.7 |
| all | 1,841,946,624 | 1,036.1 | 1,844.4 | 1,899.5 | 808.3 |

Each class alone quantised, the rest BF16 (prompts A + B, 349 positions, sequential scan; mean KL, A / B in brackets
for NVFP4):

| Class | NVFP4 | fp8_row | int8_row | MXFP8 |
| --- | ---: | ---: | ---: | ---: |
| in_proj | 0.07078 (0.07864 / 0.03577) | 0.01853 | 0.01131 | 0.03073 |
| out_proj | 0.06275 (0.06278 / 0.06261) | 0.01639 | 0.01694 | 0.02444 |
| qkv | 0.04890 (0.05584 / 0.01796) | 0.01217 | 0.00944 | 0.01474 |
| o_proj | 0.05939 (0.06524 / 0.03335) | 0.01495 | 0.00861 | 0.01772 |
| shared up | 0.03072 (0.03345 / 0.01857) | 0.01338 | 0.01155 | 0.01190 |
| shared down | 0.02420 (0.02702 / 0.01164) | 0.00923 | 0.00782 | 0.01055 |
| lm_head | 0.02518 (0.02264 / 0.03653) | 0.00344 | 0.00017 | 0.00756 |
| all classes | 0.16939 (0.17166 / 0.15930), top-1 0.779 | 0.03134 | 0.01789 | 0.04532 |

All classes in `nvfp4_mse`: 0.18302 (A 0.19486 / B 0.13033, top-1 0.799), against 0.16939 for `nvfp4`: the scale with
the smallest squared error per block does not lower the KL (worse on A, better on B).

The single-class KLs do not add up: their sum is 0.322, all classes together 0.169. They therefore do not say what
promoting a class to 8 bits gains. Measured directly, every class NVFP4 but one in `int8_row` (prompts A + B + corpus
chunk 0 = 2,048 tokens of this repository's C++/CUDA; 2,397 positions, chunked scan; mean KL, then A / B / chunk 0):

| Config | +MB | Mean KL | A / B / chunk 0 | Gain | Gain per 100 MB | Top-1 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| all NVFP4 | 0 | 0.18194 | 0.17166 / 0.15930 / 0.18408 | | | 0.836 |
| but in_proj | 279.7 | 0.17350 | 0.15256 / 0.13778 / 0.17754 | 0.00844 | 0.0030 | 0.842 |
| but out_proj | 111.0 | 0.10941 | 0.15297 / 0.11169 / 0.10328 | 0.07253 | 0.0653 | 0.869 |
| but qkv | 32.6 | 0.18129 | 0.17428 / 0.15597 / 0.18306 | 0.00065 | 0.0020 | 0.845 |
| but o_proj | 29.0 | 0.16370 | 0.15469 / 0.14073 / 0.16567 | 0.01824 | 0.0630 | 0.847 |
| but shared up | 100.7 | 0.16608 | 0.17367 / 0.13409 / 0.16602 | 0.01586 | 0.0158 | 0.845 |
| but shared down | 100.6 | 0.17346 | 0.17652 / 0.15510 / 0.17361 | 0.00848 | 0.0084 | 0.838 |
| but lm_head | 154.7 | 0.16099 | 0.15015 / 0.11864 / 0.16382 | 0.02095 | 0.0136 | 0.854 |
| all int8_row | 808.3 | 0.02097 | 0.01956 / 0.01043 / 0.02150 | 0.16097 | 0.0199 | 0.951 |

A growing set in `int8_row`, in the order of gain per MB above (same positions and scan; gain against all NVFP4
0.18194 from the run above; `--set cum+...`):

| int8_row classes, rest NVFP4 | +MB | Dense MB | Mean KL | A / B / chunk 0 | Gain | Gain per 100 MB | Top-1 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| none | 0 | 1,036.1 | 0.18194 | 0.17166 / 0.15930 / 0.18408 | | | 0.836 |
| out_proj, o_proj | 140.0 | 1,176.1 | 0.09457 | 0.13502 / 0.10556 / 0.08859 | 0.08737 | 0.0624 | 0.882 |
| + shared up | 240.7 | 1,276.8 | 0.08252 | 0.13234 / 0.09824 / 0.07509 | 0.09942 | 0.0413 | 0.885 |
| + lm_head | 395.4 | 1,431.5 | 0.06274 | 0.10859 / 0.05752 / 0.05652 | 0.11920 | 0.0301 | 0.906 |
| + shared down | 496.1 | 1,532.2 | 0.05666 | 0.11115 / 0.05582 / 0.04910 | 0.12528 | 0.0253 | 0.912 |
| + in_proj, qkv (= all) | 808.3 | 1,844.4 | 0.02097 | 0.01956 / 0.01043 / 0.02150 | 0.16097 | 0.0199 | 0.951 |

Steps: out_proj + o_proj 0.08737 for 140.0 MB (the two leave-one-out gains add to 0.09077); shared up 0.01205 for
100.7 MB; lm_head 0.01978 for 154.7 MB; shared down 0.00608 for 100.7 MB; in_proj + qkv 0.03569 for 312.3 MB, far more
than their leave-one-out gains (0.00844 + 0.00065): with the other classes in 8 bits, in_proj's 4-bit error is no
longer hidden under theirs. That step was not split between in_proj and qkv.

Floors on the same 2,397 positions: `copy` (the quantised path with unchanged weights) gives KL -3.3e-10 (max
1.4e-7 per position: the float32 rounding of the stored reference log-probabilities; top-1 1.000), so the path itself
adds nothing; `noise` (every dense weight x (1 + 2^-10 N(0,1)), relative RMS
error 0.0010) gives 0.01183 (median 0.00085, top-1 0.973), with 64 % of the KL in the top 5 % of positions. Weight
relative RMS errors: `nvfp4` 0.094-0.095 for every class, `int8_row` 0.009-0.0125. The model's output reacts
strongly even to tiny weight changes, and at small perturbations the KL grows much more slowly than the weight error
(`int8_row`'s 10x the error of `noise` gives under 2x its KL), which fits discrete effects such as changed top-6
expert choices (not counted). So KLs near 0.01 are at the floor, and differences below roughly 0.005 between
configurations are probably within the noise of these few thousand positions (an estimate, no confidence interval
was computed). In the configurations with NVFP4 classes a third to two fifths of the KL sits in 5 % of the positions
(all NVFP4: median 0.077, p90 0.440, mean 0.182, max 6.4).

Times: the full set on A + B 1,885 s (another job used all cores during the first half); the leave-one-out set 1,724 s
(forward 1,597 s: Mamba 913, MoE 578, quantisation 76); the cumulative set 611 s (forward 560 s).

## Inherited from Nibbler (Qwen4-35B-A3B)

Written from the Qwen4 specs; run them with `<basalt>\.venv\Scripts\python.exe -I` (numpy only).

| File | What |
| --- | --- |
| `tokenizer_ref.py` | tokenizer reference (spec 09, part A), checked against `tests/golden/basalt/tokenize*.json` |
| `forward_ref.py` | the text model, token ids to per-layer streams and logits (specs 01-07), milestone M1 |
| `drafter_ref.py` | the DFlash 2 drafter (spec 08 section 4: commit, block, candidates, selector, walk), milestone M5 |

## forward_ref.py

The exact reference of Qwen4-35B-A3B as text model, written from `docs/spec/01..07` only. It reads the original
checkpoint (`<models>\RadixArk-Qwen4-35B-A3B-NVFP4`) through read-only memory maps, at the
offsets of `docs/spec/tensors-main.tsv` (checked against each file's own safetensors header on first use), and
touches only what a step needs: one embedding row and 16 n-gram rows per token, the layer's dense weights, the
routed experts the tokens chose.

### Arithmetic (the definition)

- Every stored value is float32. Every operation of a spec step is evaluated in float64 from float32 inputs and
  rounded to float32 once: matrix products and other sums, norms, softmax, exp, sigmoid, silu.
- Weights exactly as stored: BF16 to float64; NVFP4 experts decoded exactly (E2M1 code x E4M3 block scale, exact in
  float64; `weight_scale_2` multiplies the float64 sum); the FP8 n-gram table as E4M3 x `weight_scale` (exact in
  float32, the "exact reading" of spec 05 4.6).
- Routed experts take the unrounded activations (A16 of design A8; `input_scale` is not used).
- Rotary angles exact: float64 `p * 1e7^(-i/32)`, cos and sin rounded to float32.
- Ties: router top-8 and indexer top-512 to the lower index, argmax to the lower token id.
- Rows: the recurrent parts (Gated DeltaNet state, attention over earlier cells with selection above 2,051 tokens,
  the n-gram convolution) run token by token in order: the decode form, never the chunk form. Products with weights
  are batched over the rows of a layer; that changes only the order of float64 sums, so a row's float32 result does
  not depend on its neighbours except for rare one-ulp double roundings. Sequences run layer by layer, each weight
  converted once per layer and pass, from empty state.

What this is not: not the PyTorch model's BF16 arithmetic (spec 01 4.8: that moves decided positions by about
0.01 nats and undecided ones by 0.14), not the engine's rounding of activations at product inputs (design A1),
which `--emulate-a1` reproduces for one measurement.

### Commands

| Command | What | Time on this machine |
| --- | --- | --- |
| `selftest` | test vectors of specs 01 4.9, 02 4.9, 03 4.14, 04 4.7, 05 4.7, 06 4.6 against the blocks; exit 0/1 | ~3 s (warm file cache) |
| `run 760,6511,314,9338,369` | top-10 next tokens after a list of ids | ~14 s for 5 ids (weight conversion dominates; ~0.16 s per extra row) |
| `fixtures` | writes `tests/forward/fixtures/*.safetensors` (one-off) | ~28 s (51 rows) |
| `golden [case ...]` | teacher-forced run of golden files, top-1 at safe steps and log-probabilities against Basalt; exit 0 when every safe step agrees | ~210 s for the 5 default cases (1,328 rows, one-off); one short case ~20 s |
| `spec410` | the prompts of spec 01 section 4.10, against its numbers, Basalt's stored top-20 and the stored float64 forward (data files in `<ref>\scratch\01-forward\`, read if present) | ~27 s (68 rows) |
| `spread` | compares the fixtures with their `--emulate-a1` versions (`*_a1.safetensors`, not kept in the repo) | seconds |

### Fixtures (`tests/forward/fixtures/`)

Each file is a valid safetensors file (u64 header length, JSON header, raw little-endian data), so the engine's
own safetensors reader can open it. `__metadata__` describes the contents in words.

| Tensor | dtype, shape | Meaning |
| --- | --- | --- |
| `token_ids` | I32 [T] | the whole prompt |
| `positions` | I32 [8] | the 8 dumped positions (0-based) |
| `streams` | F32 [8, 41, 8192] | residual streams: index 0 = the four embedding copies before layer 0, index l+1 = after layer l (both writes done; layer 1 includes the PLE term); flat index `c * 2048 + d` |
| `experts`, `expert_weights` | I32 / F32 [8, 40, 8] | routed experts in rank order and their renormalised weights |
| `inject` | F32 [8, 40, 2, 4] | injection weights of the attention read and of the MLP read |
| `h` | F32 [8, 2048] | final mixer output |
| `logits` | F32 [8, 248320] | `lm_head @ h` |

| File | Prompt | Positions |
| --- | --- | --- |
| `ple_example.safetensors` | the 9 ids of spec 06 4.6 (`<\|im_start\|>user\nHello world!<\|endoftext\|>Hello world`): n-gram cut at 248044 | 1..8 |
| `chat10.safetensors` | `tests/golden/basalt/chat/10_chat_format.json`: its 35 prompt ids and the first 7 written ids | 34..41: their logits predict written tokens 0..7, all safe steps of that golden |

### Results (2026-12-08)

- `selftest`: 67 checks pass.
- `spec410`: every probability and KL of spec 01 4.10 reproduced to its printed digits; against the stored float64
  forward, R after layer 39 rel. L2 <= 8.3e-7, logits max difference <= 5.3e-6.
- `golden` (chat/01, 03, 08, 10, copy/01): top-1 equal at 591 of 593 safe steps; both differences in chat/01
  (steps 7 and 35, our margins 0.19 and 1.35 nats), a prose continuation where Basalt's log-probabilities differ from
  ours broadly (largest 1.70 nats at a safe step; mean KL over its top-20 0.12). The other cases: largest difference
  0.026 nats; copy/01 reproduces all 439 greedy steps.
- `spread` (`--emulate-a1`): top-1 equal 16/16, but streams up to rel. L2 0.35 and logits up to 3.3 apart: in layer 10
  one earlier token's routing flips and GDN and attention carry that to later rows. Bounds of rel. L2 1e-2 / logits
  0.05 against this reference do not hold for an engine with A1 rounding.

## drafter_ref.py

Written from spec 08 only; the target's taps (`mixed` of the attention read of layers 20, 24, 28, 32, 36) come from
`forward_ref.py` (a `Model` subclass that saves them). Two arithmetics: `exact` (float64, spec 08's definition) and
`--engine` (the rounding points of `src/kern/draft`, README "Arithmetic"; the GPU is compared with this mode).

| Command | What | Time on this machine |
| --- | --- | --- |
| `selftest` | spec 08 4.11 vectors (32 checks); exit 0/1 | ~3 s |
| `taps [case ...]` | taps and the target's first choice per reply step of golden cases, cached as npz in `<ref>\scratch\m5-drafter\` (default: chat/03_code_python, chat/01_prose_story, copy/03_code_python) | ~213 s for 4 cases (1,279 rows, one-off) |
| `accept [--engine] [case ...]` | on the cached taps: a block at every reply position, drafts kept per block of 7 (equal to the recorded reply), per-slot shares, the loop of spec 08 4.7 (AL = tokens per round), kept against the target's own first choice, mean q | 6-47 s per case |
| `fixture` | writes `tests/kern/draft/data/draft_cases.bin` (engine mode, 11 MB; needs the cached taps of chat/03_code_python) | one-off |

### Results (2026-12-08)

- `selftest`: 32/32. (r+z) after layer 4 and h of row 7 are checked to 5e-5 instead of the printed digits: 4.11 was
  computed with numpy's float32 `pow` for theta (18 of 64 values 1 ulp from f32(1e7^(-d/64)) rounded from double);
  with that table they match.
- Taps of raw/03 equal the cross pass's independent float64 taps to rel. L2 1.2e-5.
- Acceptance, greedy, token match; exact and engine mode give the same numbers:

| Case | drafts kept per block of 7 | against the target's own choice | loop AL | slot 0 .. 6 kept |
| --- | --- | --- | --- | --- |
| raw/03_code_python (spec 08: 5.26, AL 5.94) | 5.38 | 5.08 | 6.00 | .93 .88 .82 .76 .73 .71 .67 |
| chat/03_code_python | 6.45 | 6.13 | 7.38 | .99 .98 .98 .93 .92 .89 .85 |
| chat/01_prose_story | 0.64 | 0.66 | 1.66 | .46 .25 .16 .05 .05 .05 .07 |
| copy/03_code_python | 6.91 | 6.91 | 7.69 | 1.00 1.00 1.00 1.00 .99 .98 .97 |

"Against the target's own choice" stops a block's count where a kept draft differs from the recorded token (the
recorded prefix is then no longer the target's path), so it is a lower bound.
