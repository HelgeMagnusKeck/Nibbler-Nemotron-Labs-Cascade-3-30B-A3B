# Benchmarks

The full numbers behind the [README's Speed section](README.md#speed). They were measured on one machine, a Razer
Blade 15 laptop:

- NVIDIA GeForce RTX 4070 Laptop GPU: 8 GB, Ada, `sm_89`, 36 SMs, PCIe 4.0 x8, up to 115 W.
- Intel Core i7-13800H: 6 P-cores + 8 E-cores, AVX-VNNI.
- 64 GB DDR5-5200.
- Windows 11 Home x64, NVIDIA driver 621.40, CUDA 13.5.1.

The model is NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B from Xylolabs' NVFP4 checkpoint. All speeds are tokens per
second.

## The tests

[`tools/cbench.py`](tools/cbench.py) sends every test to a running server:

```
python -I tools\cbench.py <port> [out.json] [groups: write,read,long,agent,ttft]
```

- **Writing** (thinking off unless noted):

  | Test | The task | Up to |
  | --- | --- | ---: |
  | New code | a C++20 LRU cache class template with expiry times | 1,024 tokens |
  | Rewrite | `src/nh/prefill_run.h` back in full, with two classes renamed | 2,048 tokens |
  | Edit | a `reset_stats()` method added to `CpuMoe` in `src/nh/cpu_moe.h`, the whole file back | 2,048 tokens |
  | Prose | a 400-word essay on memory bandwidth | 600 tokens |
  | Think then code | an ISO 8601 date parser, with thinking on | 3,072 tokens |

- **Reading:** source code from this repository's `src/` cut to 2K, 4K, 8K, 16K, 32K and 60K tokens (through the
  server's `/tokenize` and `/detokenize`), then up to 4 tokens of answer.
- **Rewrite in a 40K context:** four of the engine's source files (37K tokens), then `src/nh/draft.h` to be written
  back with a class renamed, up to 2,048 tokens.
- **Agent turns:** a coding agent's conversation of six requests, with the prompt cache on and a 3 s pause between
  turns, as when a tool runs. Each turn adds a header file as a tool result (1.6-2.7K tokens), and the model answers
  in up to 80 tokens.
- **First token:** streamed requests with a 30-token prompt and an 8K-token prompt, timed from the request sent to
  the first text.

Every request is greedy (temperature 0). The prompt cache is off except in the agent's turns, so every read is cold.
The speeds are the server's own timings (`timings` in each reply); only the first-token times are taken by the
client. The prompts are built from the repository's files, so they change when those files change. Each result
records its prompt's size.

## Nibbler-Cascade on 2026-12-23

The server's defaults: 64K context, the 8-bit KV cache, FP8 prompt products, the adaptive hot set (4 spares),
prompt-lookup drafts and a 30 s warm hold. It was built from upstream Nibbler 125234e with the fork's changes on top.
At load the server reported 846 experts on the GPU (5.80 GB in use) and 12.48 GB of pinned memory. It loaded in
10.1 s and was ready after 12.1 s.

There were two runs, each in a fresh server session, on mains power with the Balanced power plan, the GPU idle at
45 °C before the first. Only the benchmark was running.

### Writing

| Test | Prompt | Run 1: written | tok/s | drafts kept | Run 2: written | tok/s | drafts kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| New code | 57 | 1,024 | 99.8 | 51 / 75 | 1,024 | 100.6 | 51 / 75 |
| Rewrite | 2,565 | 2,048 | 178.4 | 1,585 / 1,647 | 2,048 | 180.3 | 1,597 / 1,651 |
| Edit | 1,631 | 1,531 | 165.3 | 1,105 / 1,210 | 1,604 | 180.5 | 1,238 / 1,304 |
| Prose | 48 | 507 | 99.1 | 0 / 0 | 568 | 99.8 | 5 / 7 |
| Think then code | 73 | 3,072 | 102.2 | 276 / 410 | 3,072 | 112.7 | 840 / 1,032 |
| Rewrite in 40K | 39,555 | 1,605 | 157.8 | 1,272 / 1,380 | 1,605 | 161.7 | 1,272 / 1,380 |

The answers are greedy, but the two runs did not always write the same text. New code and the 40K rewrite came out
the same (the same drafts kept); the other answers differ between the runs, and so do their drafts and speeds. That is expected: the split of a prompt's cold experts
between PCIe and the cores is planned from measured times, so a long prompt is not computed bit for bit the same
twice ([README, Accuracy](README.md#accuracy)). With a fixed split (`NIBBLER_STREAM_FRAC`) and a fixed hot set
(`--no-adapt`), repeated runs write the same tokens.

### Reading

| Prompt | Run 1: tok/s | s | Run 2: tok/s | s |
| ---: | ---: | ---: | ---: | ---: |
| 2,068 | 2,812 | 0.736 | 2,812 | 0.735 |
| 4,116 | 4,257 | 0.967 | 4,252 | 0.968 |
| 8,211 | 6,901 | 1.190 | 6,893 | 1.191 |
| 16,404 | 6,533 | 2.511 | 6,534 | 2.511 |
| 32,788 | 6,650 | 4.931 | 6,667 | 4.918 |
| 61,460 | 6,162 | 9.973 | 6,154 | 9.987 |
| 39,555 (rewrite in 40K) | 6,715 | 5.890 | 6,742 | 5.867 |

Short prompts read slower because a chunk streams every cold expert it uses over PCIe once, however few tokens it
has. The cores take part of that work for chunks of up to 4,096 tokens. Above 16K the chunks are full (16,384
tokens), and attention over the growing context takes a larger share.

### Agent turns

| Turn | New tokens | Cached | Run 1: read s | tok/s | written | Run 2: read s | tok/s | written |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,547 | 0 | 0.711 | 3,580 | 52 | 0.696 | 3,659 | 54 |
| 2 | 1,613 | 2,598-2,600 | 0.609 | 2,648 | 55 | 0.608 | 2,653 | 56 |
| 3 | 1,647 | 4,265-4,268 | 0.621 | 2,654 | 42 | 0.606 | 2,716 | 54 |
| 4 | 2,425 | 5,953-5,968 | 0.711 | 3,413 | 49 | 0.692 | 3,503 | 58 |
| 5 | 2,709 | 8,426-8,450 | 0.832 | 3,258 | 52 | 0.777 | 3,489 | 65 |
| 6 | 2,104 | 11,186-11,223 | 0.714 | 2,947 | 63 | 0.695 | 3,029 | 65 |
| **2-6** | | | **3.49** | | | **3.38** | | |

The replies were written at 83-107 tok/s. Each turn resumes from the state saved at the end of the turn before. The
cached counts differ by a few tokens between runs because the replies differ.

### First token

| Prompt | Run 1 | Run 2 |
| --- | ---: | ---: |
| 30 tokens | 0.150 s | 0.157 s |
| 8K tokens | 1.211 s | 1.198 s |

## Before and after the upstream update

On 2026-12-23 the fork was moved to upstream Nibbler 125234e (structured output, forced-call names, the cleanup that
removed `late_system_as_user`). The engine (`src/nh`) did not change. The run "before" used the build just before
the update, in an earlier session the same day, with the same tests:

| Test | Before (one run) | After (run 1 / run 2) |
| --- | ---: | ---: |
| New code | 99.7 | 99.8 / 100.6 |
| Rewrite | 175.9 | 178.4 / 180.3 |
| Edit | 173.3 | 165.3 / 180.5 |
| Prose | 98.0 | 99.1 / 99.8 |
| Read 8K | 7,783 | 6,901 / 6,893 |
| Read 32K | 6,657 | 6,650 / 6,667 |
| Rewrite in 40K: read | 6,743 | 6,715 / 6,742 |
| Rewrite in 40K: write | 157.2 | 157.8 / 161.7 |
| Agent turns 2-6 | 3.43 s | 3.49 / 3.38 s |

Writing, the 32K and 40K reads and the agent turns are the same within the noise. The 8K read looked 11 % slower
after the update. It is not the code. An A B B A A B run in one session, on today's prompts, compared the build from
before the update (A) with the one after it (B), each run with a fresh server:

| Read | A | B | B | A | A | B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 2,802 | 2,806 | 2,140 | 2,453 | 2,763 | 2,070 |
| 4K | 4,188 | 4,274 | 4,270 | 4,275 | 4,270 | 4,264 |
| 8K | 6,970 | 6,937 | 6,925 | 6,924 | 6,925 | 6,911 |
| 16K | 6,593 | 6,567 | 6,578 | 6,539 | 6,540 | 6,548 |
| 32K | 6,741 | 6,693 | 6,674 | 6,656 | 6,640 | 6,623 |
| 60K | 6,284 | 6,236 | 6,217 | 6,183 | 6,178 | 6,094 |

Both builds read 8K at about 6,930 tok/s. The 7,783 of the earlier session came from a different 8K text: the
reading prompts are cut from `src/`, and the update changed many of those files. The 2K read swings between about
2,100 and 2,800 tok/s from run to run with either build: it is the first request after a start, and the cores'
share of a chunk is still learning (`plan_rows`).

## On the RTX Spark N1X

Measured on 2026-12-25 on a Surface with the RTX Spark N1X (Blackwell, `sm_121a`, 48 SMs, 128 GB LPDDR5X of which 64 GB
are the GPU's share, Windows 11 on Arm, CUDA 13.5), with the server's defaults there: 256K context, no warm hold. All
2,944 routed experts are on the GPU, so nothing is computed by the cores or streamed. The server takes 20 GB of the GPU's
memory and starts in 8 s.

`tools/cbench.py` in one session, each run with a fresh server on a quiet machine, the versions in the order first, now,
draft model, draft model, now, first; means of two runs. "First" is the first version for this machine, of the same
morning. The laptop's column is the better of its two runs above; its prompts are a little shorter (they come from `src/`)
and its context is 64K, so it compares the machines only roughly.

| Test | Prompt | First, tok/s | Now, tok/s | With the draft model | Laptop |
| --- | ---: | ---: | ---: | ---: | ---: |
| New code | 57 | 124 | 143 | 163 | 100.6 |
| Rewrite | 2,959 | 238 | 875 | 890 | 180.3 |
| Edit | 1,631 | 234 | 846 | 826 | 180.5 |
| Prose | 48 | 126 | 135 | 133 | 99.8 |
| Think then code | 73 | 127 | 150 | 181 | 112.7 |
| Rewrite in 40K | 42,253 | 167 | 699 | 686 | 161.7 |

| Read | First, tok/s | Now, tok/s | Now, s | Laptop |
| ---: | ---: | ---: | ---: | ---: |
| 2,068 | 9,917 | 12,293 | 0.17 | 2,812 |
| 4,116 | 12,290 | 15,845 | 0.26 | 4,257 |
| 8,211 | 12,538 | 16,741 | 0.49 | 6,901 |
| 16,404 | 11,626 | 15,737 | 1.04 | 6,534 |
| 32,788 | 10,416 | 14,462 | 2.27 | 6,667 |
| 61,460 | 8,348 | 12,793 | 4.80 | 6,162 |

With `--prompt-4bit` (off by default, slightly less exact) the same prompts are read at 12,641 / 17,407 / 19,212 / 18,181 /
16,627 / 14,376 tok/s, 12 to 17 % faster from 4K on (means of two runs, alternating with the default in one session).

Agent turns 2-6 were read in 1.18 s together (first 1.55 s, laptop 3.38 s). The first token came after 0.07 s with the
30-token prompt and 0.52 s with 8K (first 0.10 and 0.74 s, laptop 0.15 and 1.20 s).

Rewrites and edits gained most: a step checks up to 63 drafted tokens there, where the laptop's checks 7.

**Several requests at once** (`--slots 8`, each writes a program or solves a puzzle of its own; all requests' tok/s
together, means of two runs):

| At once | New code | Think then code | Prose | New code, draft model | Think then code, draft model |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 131 | 139 | 128 | 157 | 159 |
| 2 | 189 | 188 | 188 | 196 | 216 |
| 4 | 242 | 236 | 242 | 234 | 254 |
| 8 | 292 | 282 | 290 | 291 | 325 |

**Accuracy there.** The engine equals the numpy NVFP4 reference on the first test prompt to a KL of 1.3e-3 read token
by token, and 7.5e-5 in the most exact prompt form. The FP8 prompt products, the default on both machines, cost more on some
prompts than on others. Over 160 teacher-forced tokens after the prompt, against the f16 products: a 1.4K rewrite
prompt mean KL 4.7e-4, the same top token every time; a 285-token chat prompt mean 2.2e-2, median 4.4e-4, the same
top token 94.4 % of the time. The FP8 kernels pass their tests on this chip well inside the tolerance. The second
prompt has not been measured on the laptop.

## Against other engines

All on this laptop, with the same model.

**Magnitude 0.3.48** (CLI, CUDA, installed 2026-12-22). Q4_0 is its fastest file. It cannot use the DFlash 2 GGUFs,
and its own estimate was 7-14 tok/s. It ran in one session with the Nibbler-Cascade build of 2026-12-22: greedy, no
thinking, 64K context, the same writing tests as above with prompts built from the files of that day (the rewrite
prompt was 1,521 tokens).

| Test | Magnitude 0.3.48 | Nibbler-Cascade, same session | Nibbler-Cascade, 2026-12-23 |
| --- | ---: | ---: | ---: |
| New code | 25.3 | 91.1 | 100.6 |
| Rewrite | 32.1 | 137.7 | 180.3 |
| Edit | 22.7 | 138.9 | 180.5 |
| Prose | 22.3 | 85.3 | 99.8 |
| Read 1.5K | 808 | 1,397 | 2,812 (2K) |
| Read 9.9K | 2,064 | 3,033 | 6,901 (8K) |
| Read 38K | 2,462 | 3,248 | 6,667 (32K) |

**llama.cpp** (a b13578-era build, unmodified, CUDA `sm_89`). It ran a Q5_1 GGUF converted from the same NVFP4
checkpoint with `--moe-cache-mib 4096`, measured with its own benchmark script on 2026-12-21:

- Writing: 38-52 tok/s without a drafter, about 46 with the DFlash 2 drafter for Cascade-3 (2.2 tokens per round).
- Reading: 730 tok/s at 2.7K tokens (ubatch 2048).

**Strata 0.2.39**, the newest release (master `4258c7b21` of 2026-12-22, cloned from github.com/Niko1221/Strata on
2026-12-23), has no engine for Cascade-3, so it has no numbers here. Unlike Basalt it supports RTX 40 GPUs, so the
laptop is not the obstacle. The model is:

- Its README offers DeepSeek-V4.1-Flash, Muse-Glimmer 1.5, Mistral 5 NemoChonk Nano, Qwen4-35B-A3B,
  Qwen3.8-Flash-Next, Hy4-Flash, Ling 3.2 Air, Qwen3.6-35B-A3B / Ornith-1.5 and Inkling 2 Mini.
- Its engine picks a model family from a GGUF's `general.architecture`
  (`engine/include/strata/artifact/model_family.hpp`). It knows `qwen4exp`, `qwen35moe`, `hy_v4_flash`, `inkling2*`,
  `bailing_moe_v3*` and `muse-glimmer`, and refuses anything else as "not a model family Strata knows".
- The Cascade-3 GGUFs on this laptop are `nemotron_h_moe`.
- The only mentions of Nemotron in its tree are in its vendored copy of llama.cpp's Python GGUF converter, not in
  the engine.

This comes from reading the source: Strata was not built, because a build could only show that refusal. Strata
0.2.37, checked on 2026-12-22 from its documentation, had no engine for `nemotron_h` either.

**Basalt 0.10.0** (master `cf65943e` of 2026-12-22, cloned from github.com/jesdga95/basalt on 2026-12-23) cannot run
on this laptop, with this model or any other, so it has no numbers here. There are two reasons:

- **No engine for `nemotron_h`.** Its 12 models are Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, Qwen3.8-27B,
  Qwen4-35B-A3B, Qwen3.6-35B-A3B, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4, GLM-5.3-Flash, Mistral 5 Nano
  and Muse Glimmer 1.5. No file in its tree mentions Nemotron.
- **Blackwell only.** Basalt builds for one compute capability, 12.0 or 12.1. Configured for the RTX 4070 Laptop GPU
  (`-DCMAKE_CUDA_ARCHITECTURES=89`), CMake stops with "basalt builds for one compute capability, 12.0 or 12.1". Its
  docs say the main card must be Blackwell, and a 12.0 build's kernels cannot run on an Ada GPU (not tried: building
  it for nothing was not worth the time). An sm_89 card is accepted only as
  a second, "peer" card beside a Blackwell main card, and only for Flash-Next, GLM-5.3-Flash, DeepSeek and Hy4-flash
  (built with `-DPEER_ADA=ON`).

Upstream Nibbler measured Basalt 0.8.0 with Qwen4-35B-A3B on the RTX Spark. Those figures are for another machine
and another model, so they are not comparable with this page.

**The DFlash 2 drafter** (`--drafter-dir`, off by default) was built on 2026-12-25. On the RTX Spark it writes new code 14 %
and thinking plus code 20 % faster ([above](#on-the-rtx-spark-n1x)). On this laptop it is not worth it for coding agents. It
takes the place of 55 experts on the GPU, and each extra row of a step brings cold experts of its own for the cores.
`tools/cbench.py` on 2026-12-25, both runs of each, in the order without, with, with, without:

| Test | Without, tok/s | With the drafter, tok/s |
| --- | ---: | ---: |
| New code | 100.4 / 102.6 | 105.5 / 106.3 |
| Rewrite | 191.5 / 190.1 | 156.5 / 156.3 |
| Edit | 190.2 / 195.5 | 162.6 / 160.3 |
| Prose | 102.4 / 102.8 | 99.9 / 98.5 |
| Think then code | 100.9 / 132.7 | 142.4 / 126.0 |
| Read 8K | 6,953 / 6,991 | 6,742 / 6,770 |

## How the numbers got here

The server's writing tests on the way, each step measured A B B A in one session against the build before it.

| Date | Step | New code | Rewrite | Edit | Prose |
| --- | --- | ---: | ---: | ---: | ---: |
| 2026-12-22 | without drafts (`NIBBLER_NO_SPEC=1`) | 89.4 | 82.8 | 82.6 | 80.4 |
| 2026-12-22 | prompt-lookup drafts | 89.6 | 137.3 | 137.2 | 81.0 |
| 2026-12-22 | the adaptive hot set | 91.5 → 94 | 144 → 171 | 141 → 172 | 85 → 96 |
| 2026-12-22 | the cores' signed int8 product, decode attention on tensor cores | 96 → 100 | 170 → 180 | 168 → 180 | |
| 2026-12-23 | after the upstream update | 100.6 | 180.3 | 180.5 | 99.8 |
| 2026-12-23 | the lent tier (mean of 3 runs each) | 99.9 → 100.6 | 178.6 → 184.4 | 180.8 → 189.0 | 99.0 → 99.6 |

The lent tier puts 103 more experts into the prompt path's idle GPU memory between prompts (see
[src/nh/README.md](src/nh/README.md), "Memory"). Its A B B A A B run, one binary with and without
`NIBBLER_NO_LEND=1`, tok/s:

| Test | A | B | B | A | A | B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| | without | with | with | without | without | with |
| New code | 101.5 | 101.0 | 100.1 | 99.1 | 99.1 | 100.6 |
| Rewrite | 180.3 | 185.0 | 185.9 | 177.6 | 178.0 | 182.3 |
| Edit | 178.8 | 193.3 | 190.6 | 183.1 | 180.5 | 183.1 |
| Prose | 100.0 | 99.6 | 100.1 | 99.3 | 97.7 | 99.2 |
| Think then code | 104.6 | 121.0 | 111.3 | 98.6 | 97.0 | 97.0 |
| Read 8K | 6,763 | 6,481 | 6,440 | 6,313 | 6,398 | 6,384 |
| Read 32K | 6,260 | 5,980 | 6,001 | 5,971 | 5,954 | 5,880 |
| Agent turns 2-6 (s) | 3.49 | 3.46 | 3.56 | 3.50 | 3.52 | 3.52 |

Rewrites and edits gain most: their verify steps use more experts per step than plain writing. Every rewrite run
with the tier is faster than every run without it. The reads only follow the session's warm-up (the first run is
the fastest). The tables at the top of this file were measured before the tier.

Reading went from 3,033 tok/s (9.9K) and 3,248 (38K) on 2026-12-22 to 6,901 (8K) and 6,667 (32K). The largest
steps were these:

- 16,384-token chunks (server reads of 10K and 37K tokens up 5-34 %).
- FP8 products together with FP16 sums for attention's P·V (8K / 32K / 40K reads +24 / +28 / +30 %).
- The Mamba scan as chunked tensor-core products (+3-4 % in `nh-run`).
- The norms writing the next product's FP8 input directly.
- Several epilogue and tile fixes in the FP8 kernel (+1-2 % each).

## Where the time goes

**Writing a token** (decode profile inside the graph, rewrite text, adaptive set, 2026-12-22): 10.4 ms a step. The
largest parts, in ms:

| Part | ms |
| --- | ---: |
| The GPU's experts, up and down products together, shared expert included | 4.23 |
| Mamba's input product | 1.69 |
| Waiting for the cores' experts | 1.23 |
| The output head | 0.83 |
| Mamba's output product | 0.78 |
| Router and top 6 | 0.47 |
| The Mamba step | 0.44 |
| The read-ahead hint | 0.38 |
| Attention | 0.36 |

The GPU's expert products read at 215-235 GB/s, close to the 246 GB/s the memory gives. With a fixed set of experts
the wait for the cores was 4.9 ms. Since then the hint and the shared expert run on a parallel branch of the graph
(+4.4 % in `nh-run`). Decode speed by context length (`nh-run`): 2K 96.6, 8K 90.2, 32K 81.9 tok/s, as attention
grows from 0.38 to 1.20 ms a token.

**Reading a 16K prompt** (`NIBBLER_PREFILL_PROF=1`, 2026-12-23). The profile misplaces the time of short kernels, so
the small entries are only approximate.

| Phase | Share |
| --- | ---: |
| Experts, up products | 17 % |
| Experts, down products | 13.5 % |
| Attention | 13.4 % |
| Mamba's input product | 12.1 % |
| Combining the experts' outputs | 10.2 % |
| The shared expert | 7.7 % |
| Mamba's output product | 6.0 % |
| Norm and router | 4.8 % |
| The scan | 4.0 % |

The cold experts stream over PCIe at about 11.6 GB per 16K read, about 0.9 s of a warm 1.9 s read in `nh-run`. The
MoE layers now run near that limit.

## Noise

- **Identical servers differ too.** Six runs of one build with the same settings (2026-12-23, A B B A A B by
  mistake): new code 98.9-100.6 tok/s, rewrite 177.9-179.3, edit 178.1-184.2, prose 98.3-100.8, think then code
  93.7-103.4, agent turns 2-6 3.47-3.52 s.
- **The GPU warms up over a session.** In some A B B A sessions the reads fell 7-15 % from the first run to the
  last, whatever build ran. Builds are compared only in alternating runs within one session, and a difference
  smaller than the drift between pairs counts as no difference.
- **The GPU sleeps between requests.** About 1.8 s after its last work the GPU drops to low clocks. The 30 s warm
  hold keeps it awake through the agent test's 3 s pauses: turns 2-6 took 3.86-3.89 s with the hold against
  4.69-5.13 s without, in the A B B A run that introduced it.
- **Other programs cost writing speed.** The step thread and the cores' pool run at high priority: with about 7
  cores busy with other work, writing ran at 77 tok/s with that priority against 52 without it.
