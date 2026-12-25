# src/nh - the Nemotron-H (Cascade-3) engine

The engine of the Cascade fork. It runs NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B (`nemotron_h`) from Xylolabs' NVFP4
checkpoint on one laptop:

- an RTX 4070 Laptop GPU (Ada, `sm_89`, 36 SMs, 8 GB, PCIe 4.0 x8);
- an i7-13800H (6 P-cores + 8 E-cores, AVX-VNNI);
- 64 GB DDR5-5200.

The 20.9 GB checkpoint does not fit in the GPU. The GPU keeps the dense layers and the experts used most, the cores
compute the others while a token is written, and a prompt streams them over PCIe. `src/nh/engine` wraps it as the
server's `Engine`. Every figure below was measured on that laptop.

## The parts

| File | What |
| --- | --- |
| `nh.h` | The model's fixed sizes; the R8 layout of every 4-bit matrix; the job and answer words the GPU and the cores pass through mapped memory |
| `quant.h` / `quant.cpp` | E4M3 and E2M1 both ways; ModelOpt NVFP4 repacked into R8; BF16 matrices quantised to R8 at load (ModelOpt's recipe) |
| `model.h` / `model.cpp` | Load (dense layers quantised, experts placed), the decode step as one CUDA graph, verify steps for drafts, state snapshots, the adaptive hot set (`swap_tick`) |
| `kernels.h` / `kernels.cu` | The decode step's kernels: R8 products, norms, the Mamba-2 step, attention over the 8-bit cache on tensor cores, router and hand-off to the cores |
| `cpu_moe.h` / `cpu_moe.cpp` | The cores' experts: a pool of pinned threads that spin on the GPU's job word, AVX-VNNI int8 products on R8, and the prompt path's rows (`RowsJob`) |
| `prefill_run.h` / `prefill_run.cpp` | The prompt path: chunks of up to 16,384 rows, cold experts streamed through 32 staging slots, the cores' share planned by rows (`plan_rows`) |
| `prefill.h` / `prefill.cu` | The prompt path's row kernels: embedding, norms, conv, the chunked Mamba scan, router and expert row lists, combine |
| `gemm/` | Prompt products on tensor cores: FP8 (e4m3, FP16 sums per 128 inputs) and the f16 form, dense and grouped for the experts |
| `fattn/` | Prompt attention: flash attention with Q·K in int8 on the 8-bit cache codes and P·V summed in FP16 |
| `sample/` | The sampler at the end of the decode graph: penalties, top-k, temperature, top-p, min-p, a seeded draw, logprobs |
| `kv8.cuh` | The 8-bit KV cache: an int8 code times a power of two per 64 values |
| `draft.h` | Prompt-lookup drafts and `DraftPolicy`, which checks drafts only when they are expected to pay |
| `warm.h` / `warm.cu` | Keeps the laptop's GPU at full clocks between requests (`--warm-hold`) |
| `routing_counts.h` | Calibration counts per (MoE layer, expert), which choose the GPU's first experts (`tools/gen_routing_counts.py`) |
| `run.cpp` | `nh-run`: loads the model, reads a prompt given as token ids, decodes and prints the speeds; `--force` for teacher-forced logits |
| `engine/engine.cpp` | `fp4::Engine` for the server: one request at a time, the conversation cache (live sequence plus 6 snapshots), drafts, warm hold |

## R8, one layout for both sides

Every 4-bit matrix is stored in one layout. Within each group of 8 rows and block of 16 inputs, 64 bytes hold the
nibbles so that one 16-byte piece is 8 rows by 4 inputs, and the 8 rows' E4M3 scales follow. One AVX2 register on a
core and one 16-byte load on the GPU take the same piece. So an expert moves between system memory and the GPU as
plain bytes (5.6 MB, up and down products together), with no conversion either way. That is what lets the adaptive
hot set and the prompt path's streaming move experts freely.

## Memory

With a 64K context the server holds:

- **On the GPU, 5.80 GB:** the dense layers at 4 bits (Mamba, attention, the shared expert and the head; the router
  stays BF16 as stored), 846 of the 2,944 routed experts, 4 spare expert blocks, the 8-bit KV cache (528 bytes a
  position and layer) and the prompt path's workspace. About 0.5 GB of the 8 GB belongs to the desktop, since the
  GPU drives the screen.
- **In pinned system memory, 12.48 GB:** the other experts, the BF16 embedding table (one row per token is read over
  PCIe) and the 6 conversation snapshots.

Every expert has one copy, except the one being swapped. A longer context or a larger prompt chunk takes GPU
memory from the experts, at about 0.03 % of writing speed per expert.

Between prompts the prompt path's workspace is idle, apart from the verify steps' state copy and a few small
buffers. That idle part (578 MB, `PrefillRunner::idle_ranges`) holds 103 more experts, the **lent tier**. A lent
expert is a copy: its home stays in pinned memory, and the cores' tables keep it. So when the next prompt needs the
workspace, the lent experts are simply dropped from the GPU's tables, with nothing copied back. During writing the
free lent blocks fill with the best-scoring experts the GPU does not hold.

## Writing a token

One decode step is one CUDA graph, 10.4 ms on the rewrite text (profile of 2026-12-22):

1. The dense layers run on the GPU. At each MoE layer the router picks 6 experts. The GPU runs the ones it holds
   (2.1 ms down plus 2.1 ms up per token, shared expert included, at 215-235 GB/s), and the shared expert runs on a
   parallel branch.
2. The chosen experts that the GPU does not hold go into a job in mapped memory. 14 threads (one per P-core, plus
   the 8 E-cores) compute them from the R8 bytes with int8 activations: 6 experts take about 0.5 ms at 60-67 GB/s.
   The GPU then waits for the answer, 1.2 ms per token in all.
3. The next MoE layer's router, applied early (the hint), tells the cores which experts to read ahead. It finds
   73-76 % of them (a 6-expert job 501 -> 385 us).
4. Between steps the adaptive hot set swaps the best-scoring cold expert for the weakest hot one through the spare
   blocks (scores halve every 64 tokens, up to 2 swaps a token). Cold experts per MoE layer fall from 3.76 to 2.38.
   The lent tier (see "Memory") takes about 0.3 more per layer: the cores' jobs shrink from about 2.5 experts to
   2.2. Rewrites +3.2 %, edits +4.5 %; new code and prose gain within the noise.

A verify step of r rows is the same graph for r rows. The dense weights are read once, every GPU expert any row
chose is read once, and all rows' cold experts go to the cores in one job. 2 / 4 / 8 rows cost 16.5 / 26.4 / 47.3
ms. The Mamba states are copied before a verify step and rolled back to the kept rows.

## Reading a prompt

- **Chunks of up to 16,384 rows** (`--prompt-chunk`). In each MoE layer the GPU's experts run from memory. The other
  experts are copied over PCIe into 32 staging slots on a copy stream, in a fixed order that runs ahead into the
  next MoE layer while the Mamba and attention layers compute.
- **For chunks of up to 4,096 rows** the cores compute the cold experts expected to get the fewest rows, from int8
  rows the GPU writes to mapped memory. The split per layer balances the cores' measured time per row against the
  stream time of the rest.
- **The products** are FP8 on the tensor cores: X as e4m3 with a power-of-two scale per row and 128 inputs, each
  weight e2m1 × scale rounded to e4m3, FP16 sums per 128 inputs. They reach 80-97 TFLOPS of the GPU's 143 peak.
- **The Mamba scan** runs as 32-row chunks of tensor-core products.
- **Attention** computes Q·K in int8 on the 8-bit cache codes (4x the FP32-sum rate) and P·V with FP16 sums.

Reads on the server (`tools/cbench.py`, 2026-12-23):

| Prompt | 2K | 4K | 8K | 16K | 32K | 60K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tok/s, mean of two runs | 2,812 | 4,255 | 6,897 | 6,534 | 6,659 | 6,158 |

In `nh-run` a warm 16K read takes 1.9 s. 0.9 s of that is the 11.6 GB of cold experts crossing PCIe, and the MoE
layers now run close to that limit.

## Determinism and accuracy

- **Plain decode is bit-deterministic.** Greedy speculative output equals plain decoding.
- **Prompts depend on the split.** The cores' share of a prompt is planned from measured times, so repeated reads
  of a long prompt can split differently: the logits differ by a KL of 0.02-0.23 at the end of the rewrite prompt.
  `--stream-frac` (nh-run) or `NIBBLER_STREAM_FRAC` (server) fixes the split, and the reads are then bit-identical.
- **The adaptive hot set** moves experts between GPU FP8 / FP16 and the cores' int8. Against a fixed set, teacher-forced
  over 400 tokens: KL 1.1e-3, the same top token 99.2 % of the time. `nh_spec_tests` runs with a fixed set.
- **Against NVIDIA's BF16 model** (`tools/ref`, 2,397 positions): mean KL 0.182 with all weights at 4 bits, 0.197
  with the prompt path's FP8 products; the same top token 83.5 %. The engine equals its own NVFP4 reference to a KL
  of 8.7e-6. The gap is the dense layers' 4 bits: int8 for all of them would give 0.021 for 808 MB more of GPU memory.

## Tests and tools

- **Tests** (each prints what it checked and exits 0 or 1; run through `pwsh -File tools\gpu.ps1`):
  - `nh_gemm_tests` (quantising and products against CPU references);
  - `fattn_tests` and `attn_dec_tests` (attention against a double-precision reference, kv8 bit for bit);
  - `nh_ssd_tests` (chunked scan against the row scan);
  - `nh_spec_tests` (speculative against plain decode, 300 tokens);
  - `nh_sample_tests`.
- **Benchmarks:**
  - `nh_gemm_bench`, `fattn_bench` and `nh_mma_peak` for the kernels;
  - `lab/hw/*` for the machine (memory, PCIe, the cores' int8, the GPU's clocks);
  - `tools/cbench.py` for the server.
- **Switches for A B runs** (server environment): `NIBBLER_NO_SPEC`, `NIBBLER_NO_ADAPT`, `NIBBLER_NO_KV8`,
  `NIBBLER_NO_PROMPT_F8`, `NIBBLER_NO_PROMPT_PV16`, `NIBBLER_NO_PROMPT_K8`, `NIBBLER_NO_CPU_PROMPT`,
  `NIBBLER_STREAM_FRAC=<f>`, `NIBBLER_PREFILL_PROF=1`, `NIBBLER_CORES_REPORT=1`, `NIBBLER_SAVE_ROUTING=<file>`,
  `NIBBLER_ROUTE_TRACE=<file>`.
