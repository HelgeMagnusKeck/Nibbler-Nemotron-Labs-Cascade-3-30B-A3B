# src/nh - the Nemotron-H (Cascade-3) engine

The engine of the Cascade fork. It runs NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B (`nemotron_h`) from Xylolabs' NVFP4
checkpoint on one laptop:

- an RTX 4070 Laptop GPU (Ada, `sm_89`, 36 SMs, 8 GB, PCIe 4.0 x8);
- an i7-13800H (6 P-cores + 8 E-cores, AVX-VNNI);
- 64 GB DDR5-5200.

The 20.9 GB checkpoint does not fit in the GPU. The GPU keeps the dense layers and the experts used most, the cores
compute the others while a token is written, and a prompt streams them over PCIe. `src/nh/engine` wraps it as the
server's `Engine`. Every figure below was measured on that laptop, but for the section "On the N1X".

## The parts

| File | What |
| --- | --- |
| `nh.h` | The model's fixed sizes; the R8 layout of every 4-bit matrix; the job and answer words the GPU and the cores pass through mapped memory |
| `quant.h` / `quant.cpp` | E4M3 and E2M1 both ways; ModelOpt NVFP4 repacked into R8; BF16 matrices quantised to R8 at load (ModelOpt's recipe) |
| `model.h` / `model.cpp` | Load (dense layers quantised, experts placed), the decode step as one CUDA graph, verify steps for drafts, state snapshots, the adaptive hot set (`swap_tick`) |
| `kernels.h` / `kernels.cu` | The decode step's kernels: R8 products, norms, the Mamba-2 step, attention over the 8-bit cache on tensor cores, router and hand-off to the cores |
| `step.h` / `step.cu` | The plain decode step on the RTX Spark N1X: the same numbers as `kernels.cu`'s, as one chain of overlapping kernels |
| `rows.h` / `rows.cu` | N1X only: the same chain for a step of 2 to 8 rows, the last token and its drafts (`step.cuh`: what both share) |
| `pdl.cuh` | Programmatic dependent launch for the decode kernels |
| `cpu_moe.h` / `cpu_moe.cpp` | The cores' experts: a pool of pinned threads that spin on the GPU's job word, AVX-VNNI int8 products on R8, and the prompt path's rows (`RowsJob`) |
| `prefill_run.h` / `prefill_run.cpp` | The prompt path: chunks of up to 16,384 rows, cold experts streamed through 32 staging slots, the cores' share planned by rows (`plan_rows`) |
| `prefill.h` / `prefill.cu` | The prompt path's row kernels: embedding, norms, conv, the chunked Mamba scan, router and expert row lists, combine |
| `gemm/` | Prompt products on tensor cores: FP8 (e4m3, FP16 sums per 128 inputs) and the f16 form, dense and grouped for the experts; `gemm_n4`: the N1X's 4-bit form |
| `fattn/` | Prompt attention: flash attention with Q·K in int8 on the 8-bit cache codes and P·V summed in FP16 |
| `sample/` | The sampler at the end of the decode graph: penalties, top-k, temperature, top-p, min-p, a seeded draw, logprobs; on the N1X also for all rows of a verify step in one call |
| `kv8.cuh` | The 8-bit KV cache: an int8 code times a power of two per 64 values |
| `verify.h` / `verify.cu` | N1X only: the kernels of a verify step of up to 128 rows (see "On the N1X"); up to 8 rows `rows.cu` runs instead |
| `slots.h` / `slots.cu` | N1X only: the kernels of a step for several requests that ask whose a row is: states, attention over a cache of its own for each |
| `batch.h` / `batch.cpp` | `SlotBatch`: that step as graphs, and the host's books: which row is whose, what was kept (see "Several requests at once") |
| `share_rows.h` | Which requests' drafts such a step checks, and what it costs |
| `draft.h` | `Drafter`: which tokens to draft from earlier text and how many, only where they are expected to pay. `CopyDrafter` on both machines, each with its own table of step costs (`StepCost`) |
| `dflash/` | The DFlash 2 draft model (`--drafter-dir`); `many.cu`: its pass for several requests (N1X); `share.h`: who drafts a round, the text itself or this model, and how much of it to check |
| `warm.h` / `warm.cu` | Keeps the laptop's GPU at full clocks between requests (`--warm-hold`) |
| `routing_counts.h` | Calibration counts per (MoE layer, expert), which choose the GPU's first experts (`tools/gen_routing_counts.py`) |
| `run.cpp` | `nh-run`: loads the model, reads a prompt given as token ids, decodes and prints the speeds; `--force` for teacher-forced logits |
| `engine/engine.cpp` | `fp4::Engine` for the server: up to `--slots` requests at a time, the conversation cache (the slots' live sequences plus snapshots), drafts, warm hold |

## R8, one layout for both sides

Every 4-bit matrix is stored in one layout. Within each group of 8 rows and block of 16 inputs, 64 bytes hold the
nibbles so that one 16-byte piece is 8 rows by 4 inputs, and the 8 rows' E4M3 scales follow. One AVX2 register on a
core and one 16-byte load on the GPU take the same piece. So an expert moves between system memory and the GPU as
plain bytes (5.6 MB, up and down products together), with no conversion either way. That is what lets the adaptive
hot set and the prompt path's streaming move experts freely.

## Memory

With a 64K context the server holds:

- **On the GPU, 5.84 GB:** the dense layers at 4 bits (Mamba, attention, the shared expert and the head; the router
  stays BF16 as stored), 853 of the 2,944 routed experts, 4 spare expert blocks, the 8-bit KV cache (528 bytes a
  position and layer) and the prompt path's workspace. About 0.5 GB of the 8 GB belongs to the desktop, since the
  GPU drives the screen.
- **In pinned system memory, 12.44 GB:** the other experts, the BF16 embedding table (one row per token is read over
  PCIe) and the 6 conversation snapshots.

Every expert has one copy, except the one being swapped. A longer context or a larger prompt chunk takes GPU
memory from the experts, at about 0.03 % of writing speed per expert.

Between prompts the prompt path's workspace is idle, apart from the verify steps' state copy and a few small
buffers. That idle part (545 MB, `PrefillRunner::idle_ranges`) holds 97 more experts, the **lent tier**. A lent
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

## On the N1X

The same source built for the RTX Spark N1X (`machine.h`) holds every expert on the GPU: no core pool, no hot set, no
streaming. Bytes decide the speed there too (272 GB/s), so a verify step is worth more: it reads each weight once for
all its rows.

- **Verify steps take up to 128 rows.** Up to 8 rows (`rows.cu`) every number is the plain step's, bit for bit. Above
  (`verify.cu`), the dense and expert products run on the tensor cores, with x split into two FP16 halves (error 2.9e-7,
  FP32 1.1e-7).
- **The Mamba states are not copied.** A step leaves them as they were and keeps its rows' inputs. Up to 8 rows these lie
  behind the plain steps' waiting tokens in one log, and the next step of 1 to 8 rows takes the kept ones in while it reads
  the states. A wider step keeps them in buffers of its own: `commit()` takes them in before anything but another wide step,
  `settle()` the log's before a wide step.
- **Costs** (2026-12-25, rewrite text, 1.4K context, a plain step 7.45 ms): 2 / 4 / 8 / 16 / 32 / 64 rows 9.5 / 13.6 / 21.1 / 30.8 /
  45.3 / 65.0 ms, on 2026-12-26 64 / 96 / 128 rows 60.8 / 74.2 / 84.4
  (a plain step 7.41). `kStepCost` holds them in plain steps; measure again with `nh-run --ids <file> --rows-bench 12` when the
  plain step changes.
- **`CopyDrafter`** takes the earlier place with the longest common context, prefers the one just behind the last copy,
  and learns per request how far copies last. `--copy-wide N` caps the rows of a round (0: 8).
- On the server (`tools/cbench.py`, one session, before / after, tok/s): rewrite 170 / 746, edit 203 / 857, a rewrite in
  40K 188 / 666, new code 118 / 122, prose 120 / 120.

Greedy output with drafts equals plain decoding in steps of up to 8 rows. In wider ones the last bits of the logits differ:
5 of 5 texts of 1,024 tokens came out equal (2026-12-25), but with earlier cost tables, whose wide steps fell elsewhere,
one of them parted, once where the two best tokens were 0.0023 apart.

### The plain step

The RTX Spark N1X holds every expert on the GPU, so a plain step only waits for memory: 1.87 GB of weights and states a
token, 6.6 ms at the 281 GB/s a kernel that only reads gets. `step.cu` runs the step as one chain of programmatic
dependent launches (`pdl.cuh`), bit for bit the numbers of `kernels.cu`. In A B B A runs of `nh_step_tests` a token
takes 7.4 ms instead of 8.0 (2026-12-25). What brings it there, in the order of its worth:

- **A product asks for its first weights before it waits** for the kernel in front of it. It decodes the nibbles with
  integer operations instead of a table in shared memory, and few registers let 4 blocks of 256 threads wait on an SM.
- **The Mamba states are stored every 8th token only.** They are 48 MB. A step reads them, but in between only the
  tokens' inputs to the state step are kept (`StepIn`, 25 KB a layer) and replayed: the same operations, so the same
  bits. Whatever else needs the states settles them first (`Model::Impl::settle`, 0.4 ms).
- **Stages wait for the part they need** (`StepSync`): the state step for in_proj's conv rows, the experts for the
  router. Meanwhile the rest of the kernel in front streams on. The small stages (norms, choice, combine) are parts of
  the products.
- **A kernel's last warps prefetch** the next kernel's second weights into the L2 (1 %).

The products carry their sums scaled by 2^-30, which is exact unless an input is smaller than 2^-60. The attention
does put out such values (once in 9,000 products), and a block that sees one computes with the plain values.

What is left between 7.4 and 6.6 ms is mostly the 3-5 us at each full wait in which the memory stands still. A token's
way over the host takes 0.05 ms of it.

### Steps of 2 to 8 rows

`rows.cu` is `step.cu`'s chain for several rows. A weight is decoded once and multiplied with every row's inputs; an expert
is read once for up to 4 of the rows that chose it. In A B B A runs against the kernels
of `verify.cu` one after another (2026-12-25, ms, means of two):

| Rows | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| before | 11.0 | 12.7 | 14.5 | 16.1 | 17.7 | 19.1 | 21.3 |
| now | 9.5 | 11.5 | 13.6 | 14.9 | 16.7 | 18.4 | 21.1 |

The gain shrinks with the rows, because then the experts' bytes decide, and before they came as fast: 2 / 4 / 8 rows read
2.5 / 3.4 / 4.8 GB in all, 8.8 / 12.1 / 17.3 ms at the 280 GB/s of a kernel that only reads. What it took:

- **No load may stand behind a weight.** An SM answers its loads in order. With the weights in flight as loads, as in
  `step.cu`, every load of an input waited for the memory, even one that the L1 had. So the weights come as bulk copies into a
  ring in shared memory, and only the inputs are loads. For the experts' down the inputs come by bulk copy too: they are
  different ones for every expert, and the L1 never had them.
- **The up products of a layer's experts are dealt out** to 96 blocks one group of 8 weight rows at a time, whatever the
  number of experts. More blocks leave less L1 for the inputs.
- **The sampler takes all rows in one call** (`sample_rows`: 64 instead of 154 us for 8 rows, 0.5 instead of 1.2 ms for 64; more
  than 64 in two calls).
- Between a plain step and one of several rows nothing has to be brought up to date any more (it was 0.35 to 0.39 ms).

A kernel here must read what the kernel in front writes without `__restrict__` and `__ldg`: the compiler moves such loads
in front of the wait.

### Prompts

With every expert on the GPU nothing is streamed, so the prompt path (next section) has other sizes and products there:

- **Products take X as two 4-bit terms** (`gemm/gemm_n4.*`): the chip multiplies 4-bit numbers natively, the weights go in
  as stored, and the second term holds what the first one rounded away. 0.9 % RMS error a product; the FP8 form has 5.2 %.
- **A layer's experts are one or two batches** (chunks of 16,384 rows, sub-chunks of 8,192, batches of 49,152), and their
  outputs stay in 4 bits until they are added up.
- **The last combine of an MoE layer writes the next layer's norm too**, and the MoE norm runs the router.
- **The Mamba scan makes x's convolution itself** (`conv_ssd_kernel`), so x crosses the memory once instead of three times:
  1.11 instead of 1.66 ms for 8,192 rows, the same bits.
- **Prompts from 12 tokens on** take this path; shorter ones the verify graphs.
- **Attention in 8 bits** (`attn_prefill_e4`): Q and K in int8, P and V in FP8. The server's default (`NIBBLER_NO_PROMPT_ATTN4`
  turns it off, `nh-run` needs `--attn4`).
- **`--prompt-4bit`** (off by default) takes only the first term in the MoE layers.

`nh-run`, tok/s, medians of two legs each in A B C C B A order (2026-12-25; "before" is FP8 with the laptop's sizes):

| Prompt | before | now, 16-bit attention | 8-bit attention and `--prompt-4bit` |
|---|---:|---:|---:|
| 2K | 10,320 | 12,270 | 13,040 |
| 4K | 11,820 | 14,560 | 16,830 |
| 8K | 12,160 | 15,090 | 18,390 |
| 16K | 10,750 | 14,430 | 18,230 |
| 32K | 10,120 | 12,860 | 16,380 |
| 60K | 7,500 | 8,930 | 12,900 |
| 128K | 5,240 | 6,630 | 8,710 |

What each of the two adds (another session, medians of 2-12 reads a form, forms in A B C D D C B A order):

| Prompt | 16-bit attention | 8-bit attention (the server's default) | 16-bit and `--prompt-4bit` | 8-bit and `--prompt-4bit` |
|---|---:|---:|---:|---:|
| 4K | 14,617 | 14,780 | 16,315 | 16,839 |
| 8K | 15,103 | 15,288 | 17,437 | 18,096 |
| 32K | 12,078 | 13,051 | 13,742 | 15,347 |
| 60K | 9,020 | 10,872 | 10,518 | 12,293 |
| 128K | 6,694 | 8,357 | 7,214 | 9,282 |

So `--prompt-4bit` adds 11-18 % to the server's default, the 8-bit attention 1-2 % at 4K-8K and 25 % at 128K. A 128K read
runs at the power limit (49-57 W, 1.9-2.0 GHz instead of 2.3), and a busy CPU slows every read.

Against the exact forms (`--no-f8 --f32-sums --no-kv8`), 22 separate texts, 12 of prose and 10 of code, 8K and 32K tokens
(2026-12-25; mean over texts, +- its standard error; "loss": the next token's, minus the exact forms'):

| Form | KL prose | KL code | same top token, prose / code | loss |
|---|---:|---:|---:|---:|
| before (93a4bbb) | 0.099 +- 0.010 | 0.119 +- 0.016 | 85.7 / 88.6 % | +0.066 +- 0.013 |
| now, 16-bit attention | 0.021 +- 0.003 | 0.026 +- 0.004 | 93.6 / 94.8 % | +0.001 +- 0.002 |
| 8-bit attention (the server's default) | 0.022 +- 0.003 | 0.028 +- 0.005 | 93.4 / 94.9 % | -0.001 +- 0.002 |
| 8-bit attention and `--prompt-4bit` | 0.056 +- 0.007 | 0.049 +- 0.008 | 89.0 / 92.7 % | -0.011 +- 0.004 |

The 8-bit attention costs 0.0015 +- 0.0010, not to be told from none; `--prompt-4bit` 2.4 times the KL, so it stays an
option. One text a length was not enough to see either.

Where the time goes with the server's default (nsys, 2026-12-25, code prompts, before the scan above; share of the read):

| Kernels | 8K, 532 ms | 32K, 2,698 ms | 128K, 16,086 ms | Bound by |
|---|---:|---:|---:|---|
| experts, up and down | 37 % | 32 % | 21 % | products at 53-58 % of the tensor cores' peak, and waits |
| in_proj, out_proj | 20 % | 18 % | 12 % | products, 69 and 50 % |
| shared expert | 10 % | 9.5 % | 6 % | products, 64 % |
| combine, norms, router | 13 % | 10.5 % | 7 % | memory, 245-250 GB/s |
| convolution and scan | 7 % | 6 % | 4 % | memory |
| attention | 5 % | 18 % | 46 % | tensor cores |
| nothing running | 1.8 % | 0.5 % | 0.1 % | |

Attention is why reads fall with length. The products reach 50-68 % of the tensor
cores' peak; the experts' wait for their weights. The 8-bit attention is at 63 % and does not wait for memory; four other
forms of its loop were no faster on real text (comment at `fattn_e4_kernel`). `fattn_bench` has random keys, so a change
to it counts only on real prompts.

### Several requests at once

`ModelOptions::slots` sequences lie side by side, each with its Mamba states, ids and `max_ctx` positions of K and V. One
is in use (`Model::use`) by everything that knows one sequence: the plain step, verify steps, the prompt path, snapshots.
`Model::batch` runs one step for several. What each part does:

- **The path of one request is the one it always was.** The same graphs, pointed at the slot's memory: changing slots
  re-records them in place (`cudaGraphExecUpdate`), 0.3 ms for the first step and 0.2 to 0.7 ms for `use()` itself. So
  slots cost a request that is alone nothing but memory (A B C C B A on the server, below 1 % between master, `--slots 1`
  and `--slots 8`).
- **A batched step has a graph per row count** (2 to 8, 12, 16, 24, 32, 48, 64), nothing else. Which row belongs to
  which slot, at which position, with which sampling, is a table the host writes (`BatchTab`) and the kernels read. Up to
  8 rows the graph is the chain of "Steps of 2 to 8 rows": the MoE layers, the head and the output products are `rows.cu`'s
  as they are, its in_proj and scan have a form that looks a row's slot up, the attention is `slots.cu`'s. Above 8 rows
  the products are a wide verify step's (`verify.h`), the Mamba and attention kernels `slots.cu`'s.
- **Mamba.** A slot's rows run from its own state, after the rows it kept and has not taken in yet. After steps of up to 8
  rows these wait in a log of the slot's own, as those of a request that is alone do in its log, and a step stores the
  state only when more than 8 would wait. After a wide step they wait in `zk` and `bk`, and the next step stores the
  state (`SlotMamba`, `batch.h`). `Model::use` brings every slot's states up to date first (`SlotBatch::commit`). The
  logs take 13.7 MB of GPU memory a slot.
- **Attention.** Up to 8 rows: `kernels.cu`'s arithmetic, each row's keys in the units of the plain step, so the same
  sums. More: `verify.cu`'s, up to 8 rows of a slot reading a tile of keys together, 96 ranges of keys shared out by length.
  Both are copies with the slot added, so a change of the arithmetic there has to be made in `slots.cu` too.
- **Numbers.** Up to 8 rows in total the logits are the plain step's bit for bit, whoever the neighbours are
  (`nh_slots_tests`). Above, on tensor cores, they are as close as a wide verify step's or closer (RMS 0.004 against
  0.022), and a reply can part from the one written alone at a near tie: 4 of 44 greedy replies did in four runs of
  `tests/server/slots_real.py wide`, seeded ones more often. `--copy-wide 0` keeps every step to 8 rows; then all were equal.
- **Cost** (server, `NIBBLER_STEP_REPORT=1`, programs in different languages): 2 / 4 / 8 requests without drafts 10.3 / 15.6
  / 25.5 ms, against 7.45 for one. Unrelated texts choose different experts, 5.6 MB each, so 8 rows of 8 texts read far
  more than 8 rows of one text (20.7 ms). 64 rows of drafts for 2 to 8 requests take 63 to 67 ms. The chain is worth 9 to 14 %
  up to 8 rows (`nh_slots_tests --bench`, both forms in turn in one process, texts far apart, ms):

  | Requests / rows | 2 / 2 | 3 / 3 | 4 / 4 | 6 / 6 | 8 / 8 | 2 / 8 | 4 / 8 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | kernels one after another | 11.6 | 13.8 | 16.1 | 20.1 | 24.2 | 20.5 | 21.7 |
  | the chain | 9.9 | 12.2 | 14.4 | 18.3 | 21.9 | 19.8 | 20.3 |

- **Drafts** go into the shared rows by their chance to be right, whosever they are (`share_rows`), when the step then
  brings more tokens for its time. Up to 64 rows, 32 while a request has none: that one waits for the whole step. They
  are copies from each text or the draft model's (next section).

## The draft model

With `--drafter-dir <folder>` a second, small model drafts new text (`dflash/`, off without the option): latencylabs'
published Nemotron-Labs-Cascade-3-30B-A3B-DFlash2, 5 layers that read the hidden states of the big model after 6 of its layers and
write 7 drafts in one pass. A verify step checks them, so a round of up to 8 rows never changes what is written.

- **One pass takes about 2.1 ms on the N1X.** It keeps no copy of the embedding or the head: it uses the big model's.
  Its weights are 4 bits; on five recorded replies the drafts kept were the same as with BF16.
- **`RoundDrafter` (`share.h`) picks the source of a round.** A copy from the text goes first when it promises more. The
  model's drafts are checked as far as their confidence, corrected by what the request kept so far, pays for the
  rows. Where the passes do not earn their time (prose) the model rests, longer each time.
- **Its keys and values** cover the last 4,096 positions, in rings of 8,192, so going back to a snapshot keeps them. A
  conversation that comes back from system RAM starts without them, and they fill as it goes on.
- **Memory:** 304 MB on the GPU, 58 MB more for each further slot, and 134 MB of pinned RAM (the selector's two tables,
  of which a pass reads 60 KB).
- **On the server** (N1X, `tools/cbench.py`, A B B A, 2026-12-25, without / with, tok/s): new code 127 / 145, think then
  code 137 / 174, prose 125 / 124, rewrite 853 / 864, edit 920 / 912. Prompts read 1-3 % slower.
- **The laptop** keeps 798 experts on the GPU instead of 853 with it. There it helps thinking (107 / 119 tok/s) and costs
  rewrites and edits up to 11 % (README, "New in 0.4.14"); a pass takes 0.25 of a plain step (`DraftShare::kPass`).
- **With `--slots` above 1** every slot has its own keys, values and waiting hidden states (50 of the 58 MB). A batched
  step writes its rows' hidden states to their slots, at no cost we could measure. So the model drafts for a slot to
  the bit what it drafts for the same text written alone (`nh_slots_tests`), and a request that is alone writes as fast
  as with `--slots 1`, in any slot, also right after others ended.
- **Who pays the pass.** A request more adds about an eighth of what the first one's pass costs. So when a round's drafts together
  earn the pass, each request is charged what it adds, else its part of the whole (`step_together`). Charged its part
  always, one request after another stopped asking on new code, though together the drafts gained: 281 instead of 291 to 296
  tok/s at 8 at once.
- **Drafts in shared steps** come from one pass for all requests that want one (`many.cu`, `Model::draft`), which reads the
  weights once: 2.1 / 2.1 / 2.5 / 3.2 ms for 1 / 2 / 4 / 8 requests, 2.3 / 2.7 / 3.5 / 4.9 ms when each has 4,096
  tokens or more before it. A pass of 2.1 ms for each would lose 2 % on new code at 8 requests (from recorded drafts).
  `DraftShare` counts what the drafts promise there, not what a few rounds kept: one request's gain is too small to tell
  from luck, and requests stopped asking too early (8 replies of new code: +1 % instead of +13 %). All requests' tok/s with
  `--slots 8`, without -> with the draft model (means of A B B A):

  | At once | New code, 400 tokens each | Thinking, 600 each | Prose, 300 each |
  |---:|---:|---:|---:|
  | 1 | 131 -> 157 | 139 -> 159 | 128 -> 122 |
  | 2 | 189 -> 196 | 188 -> 216 | 188 -> 180 |
  | 4 | 242 -> 234 | 236 -> 254 | 242 -> 231 |
  | 8 | 292 -> 291 | 282 -> 325 | 290 -> 292 |

  Since steps of up to 8 rows are the chain, a step without drafts costs 9 to 14 % less and one with 12 rows or more the
  same, so on new code the model earns its passes for 1 and 2 requests only; thinking still gains at every count. (The two
  sides of the table were measured one after the other, so 5 % between them can be the session.)

- **Which numbers.** The model's drafts for 2 and 3 requests are checked in up to 8 rows, as fast as in more (A B B A), so
  each reply is the one written alone. For 4 and more most steps have 12 to 32 rows: KLD 0.0004 a token from the plain
  steps', the same as in wide steps of one request, and about one greedy token in 320 is another one. `--copy-wide 0`
  keeps every step exact; more than 4 then do not ask the model.

## Reading a prompt

- **Chunks of up to 16,384 rows** (`--prompt-chunk`). In each MoE layer the GPU's experts run from memory. The other
  experts are copied over PCIe into 32 staging slots on a copy stream, in a fixed order that runs ahead into the
  next MoE layer while the Mamba and attention layers compute.
- **For chunks of up to 4,096 rows** the cores compute the cold experts expected to get the fewest rows, from int8
  rows the GPU writes to mapped memory. The split per layer balances the cores' measured time per row against the
  stream time of the rest.
- **The products** are exact by default (the f16 form, FP16 sums; LEVERS.md, "The laptop's levers, finished"). With
  `NIBBLER_PROMPT_F8=1` they are FP8 on the tensor cores: X as e4m3 with a power-of-two scale per row and 128 inputs, each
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

- **Plain decode is bit-deterministic.** Greedy speculative output equals plain decoding (steps of more than 8 rows, N1X
  only: nearly always).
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
  - `nh_slots_tests` (sequences written together against each alone; `--bench`: what the steps cost);
  - `nh_sample_tests`;
  - `nh_dflash_tests` (the draft model against its numpy reference, `tools/ref/dflash2_golden.py`) and
    `nh_dflash_spec_tests` (replies with it against plain decode); both need its folder, `NIBBLER_DRAFTER_DIR`;
  - `nh_step_tests` (the N1X's plain step against `kernels.cu`'s, every logit's bits, and both speeds).
- **Benchmarks:**
  - `nh_gemm_bench`, `fattn_bench`, `nh_mma_peak` and `nh_step_bench` (`step.cu`'s) for the kernels;
  - `lab/hw/*` for the machine (memory, PCIe, the cores' int8, the GPU's clocks);
  - `tools/cbench.py` for the server.
- **Switches for A B runs** (server environment): `NIBBLER_NO_SPEC` (no drafts of any kind), `NIBBLER_NO_ADAPT`, `NIBBLER_NO_KV8`,
  `NIBBLER_NO_PROMPT_F8` (N1X) / `NIBBLER_PROMPT_F8` (laptop: the faster FP8 read it had before 2026-12-26),
  `NIBBLER_NO_PROMPT_F16_SUMS`, `NIBBLER_NO_HALF_OUT`, `NIBBLER_PROMPT_MIN=<n>` (shorter prompts token by token), `NIBBLER_NO_PROMPT_PV16`, `NIBBLER_NO_PROMPT_K8`, `NIBBLER_NO_CPU_PROMPT`,
  `NIBBLER_STREAM_FRAC=<f>`, `NIBBLER_PREFILL_PROF=1`, `NIBBLER_CORES_REPORT=1`, `NIBBLER_SAVE_ROUTING=<file>`,
  `NIBBLER_ROUTE_TRACE=<file>`, `NIBBLER_STEP_REPORT=1`.
