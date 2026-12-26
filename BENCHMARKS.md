# Benchmarks

The full numbers behind the [README's Speed section](README.md#speed), measured on the two laptops Nibbler-Cascade is made
for:

| | RTX Spark N1X | RTX 4070 laptop |
| --- | --- | --- |
| Laptop | Microsoft Surface Laptop Ultra | Razer Blade 15 |
| GPU | Blackwell, `sm_121a`, 48 SMs | NVIDIA GeForce RTX 4070 Laptop GPU: Ada, `sm_89`, 36 SMs, 8 GB, up to 115 W |
| CPU | 20 Arm cores | Intel Core i7-13800H: 6 P-cores + 8 E-cores, AVX-VNNI |
| Memory | 128 GB LPDDR5X for GPU and Windows, 64 GB of it the GPU's share | 64 GB DDR5-5200, PCIe 4.0 x8 to the GPU |
| Software | Windows 11 on Arm, CUDA 13.5 | Windows 11 Home x64, NVIDIA driver 621.40, CUDA 13.5.1 |

The model is NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B from Xylolabs' NVFP4 checkpoint. All speeds are tokens per
second.

**On this page:** [At a glance](#at-a-glance) · [The tests](#the-tests) · [On the RTX Spark N1X](#on-the-rtx-spark-n1x) ·
[On the RTX 4070 laptop](#on-the-rtx-4070-laptop) · [The app's tests on both](#the-apps-tests-on-both) ·
[Against other engines](#against-other-engines) · [How the numbers got here](#how-the-numbers-got-here) ·
[Where the time goes](#where-the-time-goes) · [Noise](#noise)

## At a glance

<p align="center">
  <img src="docs/readme/stats-n1x.svg" alt="Nibbler-Cascade on the RTX SPARK N1X, a laptop chip with unified memory: the whole model is on the GPU. N1X RTX Spark Blackwell GPU, 48 SMs (sm_121a); 128 GB LPDDR5X, shared with Windows; 2,944 experts all of them on the GPU; 256K context about 20 GB of GPU memory. Speeds: 848 tok/s rewriting a file (800 editing one, 819 in a 40K context); 143 tok/s writing new code (166 with the draft model); 301 tok/s eight requests at once (all together, new code; 256 with four); 19,799 tok/s reading an 8K prompt (app's test, --prompt-4bit; 15,981 in cbench, default); 0.19 s to an agent's next answer (app's test: 340 to 1,320 new tokens a step); 0.06 s to the first token (0.50 s after an 8K prompt)" width="100%">
  <br><br>
  <img src="docs/readme/stats-rtx4070.svg" alt="Nibbler-Cascade on the RTX 4070 LAPTOP, 8 GB of GPU memory for a 20.9 GB model: GPU, CPU cores and PCIe share the work. RTX 4070 8 GB laptop GPU (Ada, sm_89); i7-13800H 6 P-cores + 8 E-cores, AVX-VNNI; 64 GB DDR5-5200 system memory; 853 experts of 2,944 on the GPU, 64K context. Speeds: 506 tok/s rewriting a file (524 editing one, 563 in a 40K context); 98 tok/s writing new code (about 4x Magnitude, 2x llama.cpp; prose 101); 103 tok/s thinking, then code (119 with the draft model); 4,597 tok/s reading an 8K prompt (3,785 at 60K); 5.0 s for a whole rewrite (a header file read and written; 11.9 s with 0.4.13); 1.7 s to the first token after an 8K prompt (0.15 s with a short prompt, 0.4.12)" width="100%">
</p>

The RTX 4070 laptop's picture shows 0.4.14, which writes rewrites and edits about three times as fast and reads prompts
15-34 % slower than the 0.4.12 in the tables of this page ([README, Speed](README.md#speed) has its tables). The rest is
0.4.12.

The released packages of 0.4.12, both measured on the evening of 2026-12-25 with the same tests and the same prompts, one
request at a time, the better of two runs. Each server ran with its own defaults, so with 256K of context on the N1X and 64K
on the RTX 4070 laptop:

| cbench, tok/s | RTX Spark N1X | RTX 4070 laptop |
| --- | ---: | ---: |
| New code | 143 | 102 |
| Rewrite | 848 | 192 |
| Edit | 800 | 190 |
| Prose | 132 | 102 |
| Think then code | 152 | 119 |
| Rewrite in 40K | 819 | 157 |
| Read 2K | 12,634 | 2,801 |
| Read 4K | 15,159 | 4,288 |
| Read 8K | 15,981 | 6,975 |
| Read 16K | 15,687 | 6,614 |
| Read 32K | 14,395 | 6,726 |
| Read 60K | 12,208 | 6,218 |
| Agent turns 2-6, reading | 1.21 s | 4.15 s |
| First token, 30-token prompt | 0.06 s | 0.15 s |
| First token, 8K prompt | 0.50 s | 1.19 s |

In the N1X's picture, what comes from the app's tests or from another setting than the defaults says so.

## The tests

**`cbench`,** this repository's own ([`tools/cbench.py`](tools/cbench.py)), sends these tests to a running server:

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
  turns, as when a tool runs. Each turn adds a header file as a tool result (1.6-4.7K tokens), and the model answers
  in up to 80 tokens.
- **First token:** streamed requests with a 30-token prompt and an 8K-token prompt, timed from the request sent to
  the first text.

Every request is greedy (temperature 0). The prompt cache is off except in the agent's turns, so every read is cold.
The speeds are the server's own timings (`timings` in each reply); only the first-token times are taken by the
client. The prompts are built from the repository's files, so they change when those files change. Each result
records its prompt's size.

**The app's tests** are the benchmark of the [Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App), sent here by
[`tools/appbench.py`](tools/appbench.py): 15 writing tests in C++, C# and JavaScript, 6 of prose, reads of 4K to 192K
tokens, first-token times, an agent's session and several requests at once. They sample as a chat does (`cbench` is
greedy). Their reading prompts repeat a few code samples, where `cbench` sends different source files. That is most
likely why they read faster on both laptops: compare reads only within one set.

## On the RTX Spark N1X

A Surface Laptop Ultra. All 2,944 routed experts are on the GPU, so nothing is computed by the cores or streamed. The server
takes about 20 GB of the GPU's memory and is ready after 8 s. Three setups, two runs each, every run with a fresh server, in
the order defaults, app's settings, draft model, draft model, app's settings, defaults:

- **Defaults:** 256K of context, one request at a time.
- **`--slots 8 --prompt-4bit`:** up to 8 requests at a time, and prompts read with coarser inputs in the expert layers,
  slightly less exact (below).
- **Draft model:** the defaults and `--drafter-dir` with latencylabs' DFlash 2 model.

The first run of the first two setups shared the machine with other work, which cost the defaults 9-11 % at reads of 8K to
32K and the other setup 5-9 % at writing.

### Writing

| Test | Prompt | Defaults | `--slots 8 --prompt-4bit` | Draft model |
| --- | ---: | ---: | ---: | ---: |
| New code | 57 | 135.4 / 142.8 | 131.7 / 141.6 | 165.9 / 163.4 |
| Rewrite | 2,959 | 848.4 / 841.5 | 805.7 / 847.1 | 879.5 / 853.1 |
| Edit | 1,631 | 774.7 / 799.7 | 749.9 / 798.6 | 819.8 / 733.8 |
| Prose | 48 | 130.1 / 132.5 | 123.2 / 134.6 | 133.0 / 131.9 |
| Think then code | 73 | 151.9 / 146.0 | 138.5 / 152.3 | 185.7 / 188.2 |
| Rewrite in 40K | 42,253 | 818.9 / 783.6 | 733.0 / 786.4 | 813.1 / 803.0 |

A step checks up to 63 drafted tokens here, so rewrites and edits gain most. Of the drafts of a rewrite 92 % were kept,
of an edit 94 %.

### Reading

| Prompt | Defaults | `--slots 8 --prompt-4bit` | Draft model |
| --- | ---: | ---: | ---: |
| 2,068 | 12,634 / 12,376 | 12,796 / 13,645 | 12,706 / 12,533 |
| 4,116 | 14,713 / 15,159 | 16,073 / 15,681 | 15,203 / 15,152 |
| 8,211 | 14,519 / 15,981 | 17,669 / 17,621 | 16,067 / 16,240 |
| 16,404 | 13,914 / 15,687 | 16,773 / 18,117 | 15,335 / 14,172 |
| 32,788 | 13,057 / 14,395 | 15,298 / 15,256 | 14,083 / 14,336 |
| 61,460 | 12,096 / 12,208 | 13,240 / 13,422 | 12,606 / 12,256 |
| 42,253 (rewrite in 40K) | 12,670 / 12,992 | 14,023 / 15,137 | 13,684 / 13,326 |

**What `--prompt-4bit` changes.** By default every input of a product is the sum of two 4-bit terms, as in Nibbler's Qwen4
and Mistral servers. With the option the expert layers take only the first. In alternating runs prompts were read 11 to
18 % faster with it. It costs 2.4 times the KL divergence from the exact form ([README, Accuracy](README.md#accuracy)), so it is off by default.

### Agent turns and first token

|  | Defaults | `--slots 8 --prompt-4bit` | Draft model |
| --- | ---: | ---: | ---: |
| Agent turns 2-6, time spent reading | 1.26 / 1.21 s | 1.17 / 1.10 s | 1.21 / 1.23 s |
| Agent turn 1, nothing cached | 0.21 / 0.21 s | 0.20 / 0.19 s | 0.21 / 0.21 s |
| First token, 30-token prompt | 0.065 / 0.056 s | 0.053 / 0.062 s | 0.072 / 0.066 s |
| First token, 8K prompt | 0.54 / 0.50 s | 0.46 / 0.45 s | 0.53 / 0.53 s |

### Several requests at once

The app's tests with `--slots 8 --prompt-4bit`, new code, one run; the tokens of all requests over the time until the last
one ended:

| At once | The same request n times | n different requests |
| --- | ---: | ---: |
| 1 | 141 | 131 |
| 2 | 196 | 177 |
| 4 | 256 | 245 |
| 8 | 301 | 291 |

With the draft model, measured the same morning with programs and puzzles of their own (`--slots 8`, all requests' tok/s
together, means of two runs):

| At once | New code | Think then code | Prose | New code, draft model | Think then code, draft model |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 131 | 139 | 128 | 157 | 159 |
| 2 | 189 | 188 | 188 | 196 | 216 |
| 4 | 242 | 236 | 242 | 234 | 254 |
| 8 | 292 | 282 | 290 | 291 | 325 |

### Accuracy there

The engine equals the numpy NVFP4 reference on the first test prompt to a KL of 1.3e-3 read token by token, and 7.5e-5 in
the most exact prompt form. The prompt forms against the exact ones, over 22 texts, are in the
[README](README.md#accuracy).

## On the RTX 4070 laptop

A Razer Blade 15 on mains power with the Balanced power plan. The server's defaults: 64K of context, the 8-bit KV cache,
FP8 prompt products, the adaptive hot set, the lent tier and a 30 s warm hold. It put 846 experts on the GPU (5.80 GB in use)
and 12.48 GB into pinned memory, and it was ready after 12 s. Two runs, each with a fresh server, the GPU at 52 °C or less
before each. Only the benchmark was running.

### Writing

| Test | Prompt | Run 1 | Run 2 | Drafts kept, run 1 / 2 |
| --- | ---: | ---: | ---: | ---: |
| New code | 57 | 102.3 | 100.2 | 60 % / 60 % |
| Rewrite | 2,959 | 191.6 | 192.0 | 97 % / 97 % |
| Edit | 1,631 | 187.7 | 190.3 | 95 % / 95 % |
| Prose | 48 | 102.0 | 101.2 | - / - |
| Think then code | 73 | 119.0 | 106.9 | 87 % / 80 % |
| Rewrite in 40K | 42,253 | 157.1 | 155.8 | 89 % / 88 % |

The answers are greedy, but two runs do not always write the same text: the split of a prompt's cold experts between PCIe
and the cores is planned from measured times, so a long prompt is not computed bit for bit the same twice
([README, Accuracy](README.md#accuracy)). With a fixed split (`NIBBLER_STREAM_FRAC`) and a fixed hot set (`--no-adapt`),
repeated runs write the same tokens.

### Reading

| Prompt | Run 1: tok/s | s | Run 2: tok/s | s |
| --- | ---: | ---: | ---: | ---: |
| 2,068 | 2,772 | 0.75 | 2,801 | 0.74 |
| 4,116 | 4,288 | 0.96 | 4,285 | 0.96 |
| 8,211 | 6,975 | 1.18 | 6,957 | 1.18 |
| 16,404 | 6,614 | 2.48 | 6,582 | 2.49 |
| 32,788 | 6,726 | 4.87 | 6,660 | 4.92 |
| 61,460 | 6,218 | 9.88 | 6,084 | 10.10 |
| 42,253 (rewrite in 40K) | 6,840 | 6.18 | 6,731 | 6.28 |

Short prompts read slower because a chunk streams every cold expert it uses over PCIe once, however few tokens it
has. The cores take part of that work for chunks of up to 4,096 tokens. Above 16K the chunks are full (16,384
tokens), and attention over the growing context takes a larger share.

### Agent turns and first token

| Turn | New tokens | Run 1: read s | tok/s | Run 2: read s | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,941 | 0.81 | 3,627 | 0.81 | 3,631 |
| 2 | 1,613 | 0.59 | 2,753 | 0.58 | 2,778 |
| 3 | 4,345 | 1.00 | 4,328 | 1.00 | 4,327 |
| 4 | 3,018 | 0.78 | 3,890 | 0.80 | 3,776 |
| 5 | 4,706 | 1.08 | 4,359 | 1.08 | 4,352 |
| 6 | 2,104 | 0.71 | 2,981 | 0.72 | 2,914 |
| **2-6** |  | **4.15** |  | **4.19** |  |

Each turn resumes from the state saved at the end of the turn before. The first token came after 0.15 / 0.15 s with a
30-token prompt and after 1.20 / 1.19 s with 8K.

### The draft model there

The DFlash 2 draft model (`--drafter-dir`, off by default) is not worth it on this laptop for coding agents. It takes the
place of 55 experts on the GPU, and each extra row of a step brings cold experts of its own for the cores.
`cbench` earlier on 2026-12-25, both runs of each, in the order without, with, with, without:

| Test | Without, tok/s | With the drafter, tok/s |
| --- | ---: | ---: |
| New code | 100.4 / 102.6 | 105.5 / 106.3 |
| Rewrite | 191.5 / 190.1 | 156.5 / 156.3 |
| Edit | 190.2 / 195.5 | 162.6 / 160.3 |
| Prose | 102.4 / 102.8 | 99.9 / 98.5 |
| Think then code | 100.9 / 132.7 | 142.4 / 126.0 |
| Read 8K | 6,953 / 6,991 | 6,742 / 6,770 |

## The app's tests on both

The RTX Spark N1X with `--slots 8 --prompt-4bit` (one run; a second one, stopped after the 16K read, was within 7 % of it in
every test), the RTX 4070 laptop with its defaults (means of two runs).

| Writing, tok/s | RTX Spark N1X | RTX 4070 laptop |
| --- | ---: | ---: |
| New code, C++ | 151 | 102 |
| New code, C# | 143 | 104 |
| New code, JavaScript | 138 | 103 |
| Rewrite a file, C++ | 841 | 169 |
| Rewrite a file, C# | 325 | 156 |
| Rewrite a file, JavaScript | 194 | 158 |
| Edit a file, C++ | 347 | 146 |
| Edit a file, C# | 282 | 147 |
| Edit a file, JavaScript | 338 | 147 |
| Write tests, C++ | 137 | 102 |
| Write tests, C# | 176 | 117 |
| Write tests, JavaScript | 156 | 104 |
| Think, then code, C++ | 134 | 100 |
| Think, then code, C# | 140 | 98 |
| Think, then code, JavaScript | 138 | 96 |
| **Mean of the 15** | **243** | **123** |
| Short story | 133 | 101 |
| Essay | 133 | 101 |
| Explanation | 135 | 105 |
| Letter | 136 | 101 |
| Rewrite a text | 209 | 110 |
| Translate | 136 | 134 |

The N1X gains less here on some rewrites and edits than in `cbench`: the server keeps fewer of its drafts there (62 % for
the C# rewrite and 46 % for the JavaScript one, 88 % for the C++ one).

| Reading, tok/s | RTX Spark N1X | RTX 4070 laptop |
| --- | ---: | ---: |
| 4K | 17,197 | 4,273 |
| 8K | 19,799 | 6,506 |
| 16K | 19,589 | 8,615 |
| 32K | 17,699 | 7,688 |
| 64K | 14,896 |  |
| 128K | 11,131 |  |
| 192K | 8,752 |  |

The RTX 4070 laptop's server holds 64K tokens by default, so it was not asked for more than 32K.

|  | RTX Spark N1X | RTX 4070 laptop |
| --- | ---: | ---: |
| First token: a short prompt | 66 ms | 248 ms |
| First token: the next turn, 15K tokens cached | 48 ms | 139 ms |
| First token: a 29K prompt | 1,754 ms | 3,828 ms |
| First token: four prompts at once, 27K tokens in all, median | 647 ms | 2,355 ms |
| An agent's session of five steps, in all | 3.8 s | 12.0 s |

The session's length depends on what the model writes: 396 tokens on the N1X, about 990 on the RTX 4070 laptop.

## Against other engines

All on the RTX 4070 laptop, with the same model. No other engine has been measured with Cascade-3 on the RTX Spark N1X.

**Magnitude 0.3.48** (CLI, CUDA, installed 2026-12-22). Q4_0 is its fastest file. It cannot use the DFlash 2 GGUFs,
and its own estimate was 7-14 tok/s. It ran in one session with the Nibbler-Cascade build of 2026-12-22: greedy, no
thinking, 64K context, the same writing tests as above with prompts built from the files of that day (the rewrite
prompt was 1,521 tokens).

| Test | Magnitude 0.3.48 | Nibbler-Cascade, same session | Nibbler-Cascade 0.4.12, 2026-12-25 |
| --- | ---: | ---: | ---: |
| New code | 25.3 | 91.1 | 102.3 |
| Rewrite | 32.1 | 137.7 | 192.0 |
| Edit | 22.7 | 138.9 | 190.3 |
| Prose | 22.3 | 85.3 | 102.0 |
| Read 1.5K | 808 | 1,397 | 2,801 (2K) |
| Read 9.9K | 2,064 | 3,033 | 6,975 (8K) |
| Read 38K | 2,462 | 3,248 | 6,726 (32K) |

**llama.cpp** (a b13578-era build, unmodified, CUDA `sm_89`). It ran a Q5_1 GGUF converted from the same NVFP4
checkpoint with `--moe-cache-mib 4096`, measured with its own benchmark script on 2026-12-21:

- Writing: 38-52 tok/s without a drafter, about 46 with the DFlash 2 drafter for Cascade-3 (2.2 tokens per round).
- Reading: 730 tok/s at 2.7K tokens (ubatch 2048).

**Strata 0.2.39**, the newest release (master `4258c7b21` of 2026-12-22, cloned from github.com/Niko1221/Strata on
2026-12-23), has no engine for Cascade-3, so it has no numbers here. Unlike Basalt it supports RTX 40 GPUs, so that
laptop is not the obstacle. The model is:

- Its README offers DeepSeek-V4.1-Flash, Muse-Glimmer 1.5, Mistral 5 NemoChonk Nano, Qwen4-35B-A3B,
  Qwen3.8-Flash-Next, Hy4-Flash, Ling 3.2 Air, Qwen3.6-35B-A3B / Ornith-1.5 and Inkling 2 Mini.
- Its engine picks a model family from a GGUF's `general.architecture`
  (`engine/include/strata/artifact/model_family.hpp`). It knows `qwen4exp`, `qwen35moe`, `hy_v4_flash`, `inkling2*`,
  `bailing_moe_v3*` and `muse-glimmer`, and refuses anything else as "not a model family Strata knows".
- The Cascade-3 GGUFs there are `nemotron_h_moe`.
- The only mentions of Nemotron in its tree are in its vendored copy of llama.cpp's Python GGUF converter, not in
  the engine.

This comes from reading the source: Strata was not built, because a build could only show that refusal. Strata
0.2.37, checked on 2026-12-22 from its documentation, had no engine for `nemotron_h` either.

**Basalt 0.10.0** (master `cf65943e` of 2026-12-22, cloned from github.com/jesdga95/basalt on 2026-12-23) cannot run
on the RTX 4070 laptop, with this model or any other, so it has no numbers here. There are two reasons:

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

## How the numbers got here

### RTX Spark N1X

The first version for this chip ran on the morning of 2026-12-25. `cbench` in one session, first against the one
that became 0.4.12 (now), in the order first, now, now, first; tok/s, means of two runs. The evening's runs further up
were 3 to 6 % slower than "now" in most tests, and faster in the 40K rewrite: another session.

| Test | First | Now |
| --- | ---: | ---: |
| New code | 124 | 143 |
| Rewrite | 238 | 875 |
| Edit | 234 | 846 |
| Prose | 126 | 135 |
| Think then code | 127 | 150 |
| Rewrite in 40K | 167 | 699 |
| Read 4K | 12,290 | 15,845 |
| Read 8K | 12,538 | 16,741 |
| Read 32K | 10,416 | 14,462 |
| Read 60K | 8,348 | 12,793 |
| Agent turns 2-6, reading | 1.55 s | 1.18 s |
| First token, short / 8K prompt | 0.10 / 0.74 s | 0.07 / 0.52 s |

The largest steps were these: verify steps of up to 64 rows for rewrites and edits, the plain step as one chain of
overlapping kernels (8.0 to 7.4 ms a token), prompt products on 4-bit inputs in place of FP8, and prompt attention in 8 bits
([src/nh/README.md](src/nh/README.md), "On the N1X").

### RTX 4070 laptop

The server's writing tests on the way, each step measured A B B A in one session against the build before it.

| Date | Step | New code | Rewrite | Edit | Prose |
| --- | --- | ---: | ---: | ---: | ---: |
| 2026-12-22 | without drafts (`NIBBLER_NO_SPEC=1`) | 89.4 | 82.8 | 82.6 | 80.4 |
| 2026-12-22 | prompt-lookup drafts | 89.6 | 137.3 | 137.2 | 81.0 |
| 2026-12-22 | the adaptive hot set | 91.5 → 94 | 144 → 171 | 141 → 172 | 85 → 96 |
| 2026-12-22 | the cores' signed int8 product, decode attention on tensor cores | 96 → 100 | 170 → 180 | 168 → 180 | |
| 2026-12-23 | after the upstream update | 100.6 | 180.3 | 180.5 | 99.8 |
| 2026-12-23 | the lent tier (mean of 3 runs each) | 99.9 → 100.6 | 178.6 → 184.4 | 180.8 → 189.0 | 99.0 → 99.6 |
| 2026-12-25 | the released 0.4.12 (better of two runs) | 102.3 | 192.0 | 190.3 | 102.0 |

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
the fastest).

Reading went from 3,033 tok/s (9.9K) and 3,248 (38K) on 2026-12-22 to 6,975 (8K) and 6,726 (32K) on 2026-12-25. The largest
steps were these:

- 16,384-token chunks (server reads of 10K and 37K tokens up 5-34 %).
- FP8 products together with FP16 sums for attention's P·V (8K / 32K / 40K reads +24 / +28 / +30 %).
- The Mamba scan as chunked tensor-core products (+3-4 % in `nh-run`).
- The norms writing the next product's FP8 input directly.
- Several epilogue and tile fixes in the FP8 kernel (+1-2 % each).

#### Before and after the upstream update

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

## Where the time goes

### RTX Spark N1X

**Writing a token** takes 7.4 ms and reads 1.87 GB of weights and states. A kernel that only reads would need 6.6 ms for
that (281 GB/s). Most of the rest is the 3-5 µs at each full wait between kernels in which the memory stands still.

**Reading a prompt** (nsys, 2026-12-25, code prompts, the default form; share of the read):

| Kernels | 8K | 32K | 128K |
| --- | ---: | ---: | ---: |
| Experts, up and down | 37 % | 32 % | 21 % |
| Mamba's input and output products | 20 % | 18 % | 12 % |
| The shared expert | 10 % | 9.5 % | 6 % |
| Combine, norms, router | 13 % | 10.5 % | 7 % |
| Convolution and scan | 7 % | 6 % | 4 % |
| Attention | 5 % | 18 % | 46 % |

Attention is why reads get slower with length. The products reach 50-68 % of the tensor cores' peak, and the experts' wait
for their weights.

### RTX 4070 laptop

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

**RTX Spark N1X:**

- **Two runs of one setup** on a quiet machine came out within about 5 % of each other, single edits and reads up to 10 %.
- **A busy CPU slows every read,** because GPU and CPU share the memory: about 10 % in the first run above.
- **Long reads run at the power limit** (49-57 W, 1.9-2.0 GHz instead of 2.3 at 128K tokens), so back-to-back long reads are
  slower than single ones.

**RTX 4070 laptop:**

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
