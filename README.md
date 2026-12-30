<h1><img src="docs/readme/title.svg" width="896" height="56" alt="Nibbler-Cascade (Preview), NVFP4 MoE inference engine for two laptops · RTX Spark N1X and RTX 4070 (8 GB) · nvidia/Nemotron-Labs-Cascade-3-30B-A3B"></h1>

> [!IMPORTANT]
> **This server has moved: please switch to the new [Nibbler server](https://github.com/HelgeMagnusKeck/Nibbler).** Nemotron Cascade-3 now runs there, together with the
> other models, and all further work happens there. This repository gets no more updates and will be taken down later.
>
> - **Get it:** [download the Nibbler server](https://github.com/HelgeMagnusKeck/Nibbler/releases/latest), or let the
>   [Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App/releases/latest) install it for you.
> - **Your settings are taken over** at the first installation, and your model files are used where they are. So keep the
>   old folder if your models are in it. Saved conversations are not taken over.
> - **Stop this server** before you start the new one: both use the same port.
> - **The same computers:** RTX Spark, DGX Spark and laptops with an RTX 4070, on Windows and Linux.
> - **Questions and problems:** the [new server's issues](https://github.com/HelgeMagnusKeck/Nibbler/issues), or
>   [those of the Nemotron Cascade-3 kernel](https://github.com/HelgeMagnusKeck/Nibbler-Kernel-Nvidia-Nemotron-Labs-Cascade-3-30B-A3B/issues).

**Preview:** an early version. Expect rough edges, and changes from one version to the next.

**A 30B mixture-of-experts model on your laptop: 130 to 850 tokens a second on an RTX Spark N1X, 100 to 520 on an
RTX 4070 with 8 GB.**

Nibbler-Cascade is a fork of [Nibbler](https://github.com/HelgeMagnusKeck/Nibbler), the NVFP4 inference engine for
the RTX Spark. It runs NVIDIA's **Nemotron-Labs-Cascade-3-30B-A3B** from its 4-bit NVFP4 checkpoint on two kinds of
Windows laptop. One source builds a server for each, and each uses its machine in its own way:

- **RTX Spark N1X** (Windows on Arm, unified memory). The whole model is on the GPU, so every token costs only what the
  GPU reads from memory. It writes new code at 143 tokens a second, rewrites a file at 848 and reads prompts
  at up to 16,000 (18,100 with `--prompt-4bit`). Up to 8 requests are written at the same time.
- **RTX 4070 laptop** (x64, 8 GB of GPU memory). The checkpoint is 20.9 GB, so it does not fit in the GPU. The GPU holds
  the dense layers and the experts that are used most. The other experts stay in system memory, where the CPU cores
  compute them, or they are streamed to the GPU over PCIe when a long prompt is read. It writes new code at about 100
  tokens a second, rewrites and edits files at 500 and more, and reads prompts at up to 4,600. That is at least 4 times the
  writing speed of Magnitude and about twice llama.cpp's on the same laptop ([Speed](#speed)).

The server is one program, with no Python and no CUDA libraries to install, and it loads the model in 6 to 10 seconds. It
speaks the OpenAI and Anthropic APIs that coding agents use. The HTTP server, the chat APIs and the JSON and network code
are Nibbler's. The engine (`src/nh`), the tokenizer, the chat format and every kernel are new, and they are written for
these two machines, with no fallbacks for others.

**To run it,** take the package for your laptop from the
[releases](https://github.com/HelgeMagnusKeck/Nibbler-Nemotron-Labs-Cascade-3-30B-A3B/releases)
([Building and running](#building-and-running)).

<p align="center">
  <img src="docs/readme/stats-n1x.svg" alt="Nibbler-Cascade on the RTX SPARK N1X, a laptop chip with unified memory: the whole model is on the GPU. N1X RTX Spark Blackwell GPU, 48 SMs (sm_121a); 128 GB LPDDR5X, shared with Windows; 2,944 experts all of them on the GPU; 256K context about 20 GB of GPU memory. Speeds: 848 tok/s rewriting a file (800 editing one, 819 in a 40K context); 143 tok/s writing new code (166 with the draft model); 301 tok/s eight requests at once (all together, new code; 256 with four); 19,799 tok/s reading an 8K prompt (app's test, --prompt-4bit; 15,981 in cbench, default); 0.19 s to an agent's next answer (app's test: 340 to 1,320 new tokens a step); 0.06 s to the first token (0.50 s after an 8K prompt)" width="100%">
  <br><br>
  <img src="docs/readme/stats-rtx4070.svg" alt="Nibbler-Cascade on the RTX 4070 LAPTOP, 8 GB of GPU memory for a 20.9 GB model: GPU, CPU cores and PCIe share the work. RTX 4070 8 GB laptop GPU (Ada, sm_89); i7-13800H 6 P-cores + 8 E-cores, AVX-VNNI; 64 GB DDR5-5200 system memory; 853 experts of 2,944 on the GPU, 64K context. Speeds: 506 tok/s rewriting a file (524 editing one, 563 in a 40K context); 98 tok/s writing new code (about 4x Magnitude, 2x llama.cpp; prose 101); 103 tok/s thinking, then code (119 with the draft model); 4,597 tok/s reading an 8K prompt (3,785 at 60K); 5.0 s for a whole rewrite (a header file read and written; 11.9 s with 0.4.13); 1.7 s to the first token after an 8K prompt (0.15 s with a short prompt, 0.4.12)" width="100%">
  <br><sub>RTX Spark N1X: the released 0.4.12 on 2026-12-25, the better of two runs (<a href="BENCHMARKS.md">BENCHMARKS.md</a>).
  RTX 4070 laptop: 0.4.14 on 2026-12-26, means of two runs (<a href="#speed">Speed</a>). Each with its defaults, except where a
  tile says otherwise.</sub>
</p>

## Contents

- **What it is:** [Features](#features) · [The machines](#the-machines) · [The model](#the-model)
- **Why it is fast:** [Speed](#speed) · [Benchmarks](BENCHMARKS.md) · [How it works](#how-it-works)
- **How accurate it is:** [Accuracy](#accuracy)
- **Run it:** [Requirements](#requirements) · [Building and running](#building-and-running) ·
  [API compatibility](#api-compatibility)
- **Work on it:** [Repository map](#repository-map) · [Contributing](#contributing) · [License](#license)

## Features

**Speed** ([BENCHMARKS.md](BENCHMARKS.md))

| | RTX Spark N1X | RTX 4070 laptop |
| --- | --- | --- |
| Writing new code and prose | 130-143 tok/s, new code 166 with the draft model | 100-102 tok/s |
| Rewriting or editing a file | 770-850 tok/s | 506-524 tok/s |
| Reading a prompt | 12,100-16,000 tok/s, up to 18,100 with `--prompt-4bit` | 2,300 tok/s at 2K, 3,600 at 4K, 3,800-4,600 from 8K to 60K |
| First token of a short request | 0.06 s | 0.15 s |
| Requests at the same time | up to 8 (`--slots`) | 1, further ones wait |

- **Drafts without a second model:** prompt lookup drafts the next tokens from the text so far, or from the request's
  `prediction`: up to 255 a step on the RTX 4070 laptop, up to 127 on the N1X. They are checked in one step, but only when
  the expected gain beats a plain step. Rewrites and edits keep 88-97 % of the drafts.
- **Drafts for new text,** optional: a small second model (`--drafter-dir`) makes new code and thinking faster on the N1X.

**For coding agents**

- **The APIs agents use:** OpenAI Chat Completions, Completions and Responses, Anthropic Messages, and the llama.cpp
  server's helper routes ([API compatibility](#api-compatibility)).
- **Tool calls,** forced ones too, in Cascade-3's own call format.
- **Structured output:** a JSON schema (`response_format`, `text.format`, `output_config.format`) or a strict tool holds
  the answer to its form while it is written, together with the drafts.
- **Thinking on or off** (`chat_template_kwargs.enable_thinking`, `reasoning_effort`), and thinking budgets (the
  server closes a thinking that reaches its budget; how well Cascade-3 answers after that is not measured yet).
- **Conversation cache:** an agent sends its whole conversation with every request, and the engine reads only the
  new tokens. It resumes from the live sequence or from one of 6 saved model states (`--snapshots`). The same request
  again starts writing at once. `--host-cache-gib` keeps the conversations that other ones push out of the GPU.
- **Up to 256K tokens of context** (`--ctx`): 256K is the default on the N1X, 64K on the RTX 4070 laptop. The 8-bit cache
  takes about 3 KB of GPU memory per token of context, and on the RTX 4070 that memory comes out of the room for experts.

**Seeing what it does**

- **A dashboard** at `http://127.0.0.1:8086/` (Nibbler's), with the request that is running and its speeds.
- **Timings in every reply** (`timings`, as llama-server sends them): prompt and writing speed, and how many drafts
  were checked and kept.

**What it does not do**

- **Several requests at once on the RTX 4070 laptop.** Further requests wait in a queue and are answered one after another.
  The N1X writes up to 8 together with `--slots N`. The difference is where the model lies:
  - On the N1X all 2,944 experts are on the GPU. Reading them from memory takes most of the time, and one read serves every
    request: new code comes at 143 tokens a second for one request, at 196, 256 and 301 in all for 2, 4 and 8.
  - The RTX 4070's 8 GB hold about 850 of them; the CPU's cores compute the others from system memory, and that is already
    the slowest part. Different requests mostly need different experts, so each one more would add nearly its full share of
    that work. Its conversation cache would also take GPU memory from the experts, which slows even a single request.
- **No images** and no embeddings ([API compatibility](#api-compatibility)).

## The machines

Every number in this README was measured on one of these two laptops:

| | RTX Spark N1X | RTX 4070 laptop |
| --- | --- | --- |
| Laptop | Microsoft Surface Laptop Ultra | Razer Blade 15 (RZ09-0485) |
| GPU | NVIDIA RTX Spark N1X: Blackwell, compute capability 12.1, 48 SMs | NVIDIA GeForce RTX 4070 Laptop GPU: Ada Lovelace, compute capability 8.9, 36 SMs, up to 115 W |
| CPU | 20 Arm cores | Intel Core i7-13800H: 6 P-cores + 8 E-cores, AVX2 + AVX-VNNI |
| Memory | 128 GB LPDDR5X for GPU and Windows together, 64 GB of it set as the GPU's share | 8 GB GDDR6 on the GPU, 64 GB DDR5-5200 for the CPU |
| The GPU reads its memory at | 272 GB/s | 246 GB/s |
| Between CPU and GPU | the same memory | PCIe 4.0 x8: 12.7 GB/s to the GPU, 13.2 GB/s back |
| Software | Windows 11 on Arm, CUDA 13.5 | Windows 11 Home x64, NVIDIA driver 621.40, CUDA 13.5.1 |

And this is how the server fills them:

| | RTX Spark N1X | RTX 4070 laptop |
| --- | --- | --- |
| GPU memory | about 20 GB | 5.8 GB (the desktop holds about 0.5 GB of the 8) |
| Pinned system memory | 0.7 GB | 12.5 GB |
| Routed experts on the GPU | all 2,944 | 853, and 97 more between prompts |
| The other experts | none | computed by the CPU cores (71-76 GB/s from memory), or streamed over PCIe |
| Context by default | 256K tokens | 64K tokens |
| Ready after | 8 s | 12 s |

## The model

[nvidia/Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) is a hybrid
Mamba-2 / Transformer mixture-of-experts model (`nemotron_h`) with 31.6 B parameters, of which about 3.2 B are active
per token:

- **52 layers:** 23 Mamba-2 layers, 23 MoE layers and 6 attention layers. The attention layers have 32 query heads,
  2 KV heads, head size 128, and no RoPE.
- **MoE layers:** 128 experts with the top 6 chosen by a sigmoid router, plus one shared expert. An expert maps
  2,688 to 1,856 and back with a relu² between the two products.
- **Vocabulary** of 131,072 tokens. Thinking is on or off.

Nibbler-Cascade runs [Xylolabs' NVFP4 build](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4)
(from NVIDIA's revision `69f8b672dd15`). Its 5,888 routed expert matrices are in ModelOpt NVFP4: E2M1 values, one E4M3
scale per 16 inputs, calibrated input scales. Everything else is BF16. That is 20.93 GB in 5 shards.

<p align="center">
  <img src="docs/readme/checkpoint.svg" alt="The checkpoint: nvidia/Nemotron-Labs-Cascade-3-30B-A3B, Xylolabs' NVFP4 build (ModelOpt): routed experts in NVFP4, the rest BF16 · OpenMDW 1.1; 31.6 B parameters; 20.9 GB the checkpoint" width="100%">
</p>

## Speed

All speeds are tokens per second. The tests are [`tools/cbench.py`](tools/cbench.py): greedy, prompt cache off, prompts made
from this repository's source code, the same ones on both laptops. The released 0.4.12 ran with each machine's defaults on
the evening of 2026-12-25, one request at a time, the better of two runs. [BENCHMARKS.md](BENCHMARKS.md) has every run. What
has changed since then, most of it on the RTX 4070 laptop, is below the tables.

| Writing | Prompt | RTX Spark N1X | RTX 4070 laptop |
| --- | ---: | ---: | ---: |
| New code (a C++20 class template) | 57 | 143 | 102 |
| Rewriting a header (two classes renamed) | 2,959 | 848 | 192 |
| Editing a header (one method added, the file back) | 1,631 | 800 | 190 |
| Prose (a 400-word essay) | 48 | 132 | 102 |
| Thinking, then code (an ISO 8601 parser) | 73 | 152 | 119 |
| Rewriting a header at the end of a 40K-token prompt | 42,253 | 819 | 157 |

| Reading | 2K | 4K | 8K | 16K | 32K | 60K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX Spark N1X | 12,634 | 15,159 | 15,981 | 15,687 | 14,395 | 12,208 |
| RTX Spark N1X with `--prompt-4bit` | 13,645 | 16,073 | 17,669 | 18,117 | 15,298 | 13,422 |
| RTX 4070 laptop | 2,801 | 4,288 | 6,975 | 6,614 | 6,726 | 6,218 |

| Agent and latency | RTX Spark N1X | RTX 4070 laptop |
| --- | ---: | ---: |
| An agent's 5 follow-up turns (1.6-4.7K new tokens each, 19K in the end): time spent reading | 1.21 s | 4.15 s |
| First token, 30-token prompt | 0.06 s | 0.15 s |
| First token, 8K-token prompt | 0.50 s | 1.19 s |

**New in 0.4.14 on the RTX 4070 laptop** (2026-12-26). Prompts are read with exact products, so files
come back with fewer mistakes, and up to 256 copied tokens are checked in one step. Rewrites and edits are written about 2.7
to 3.4 times as fast; prompts are read 15-34 % slower. "Before" is 0.4.13 in the same session, the same tests as above, each
value the mean of two runs:

| Writing, tokens per second | Before | New | New, with the draft model |
| --- | ---: | ---: | ---: |
| New code | 102 | 98 | 102 |
| Rewriting a header | 185 | 506 | 448 |
| Editing a header | 186 | 524 | 485 |
| Prose | 100 | 101 | 99 |
| Thinking, then code | 107 | 103 | 119 |
| Rewriting a header at the end of a 40K-token prompt | 165 | 563 | 561 |

| Reading, tokens per second | 2K | 4K | 8K | 16K | 32K | 60K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 2,818 | 4,244 | 6,696 | 6,362 | 6,347 | 5,736 |
| New | 2,310 | 3,625 | 4,597 | 4,416 | 4,297 | 3,785 |
| New, with the draft model | 2,251 | 3,482 | 4,447 | 4,280 | 4,187 | 3,731 |

| Whole request, seconds | Before | New | New, with the draft model |
| --- | ---: | ---: | ---: |
| Rewriting a header | 11.9 | 5.0 | 5.6 |
| Editing a header | 9.1 | 4.1 | 4.0 |
| Rewriting a header at the end of a 40K-token prompt | 18.8 | 13.3 | 13.5 |
| Thinking, then code | 29.0 | 30.1 | 26.0 |
| Reading 32K tokens, a few words as the answer | 5.2 | 7.7 | 7.9 |
| First token after an 8K prompt | 1.2 | 1.7 | 1.7 |

Differences of 3-4 % are within the noise. In seven edit tasks checked line by line, a reply had 4.2 wrong lines on average
before and 2.0 now.

**New in 0.4.14 on the N1X** (2026-12-26). One step checks up to 128 copied tokens instead of 64, for 84 instead of 61 ms.
Long unchanged passages are written faster: one edit of a file (1,500 tokens) at 845 instead of 726 tok/s, another at 1,176 instead of
919. A rewrite with a change every few lines gains nothing (523 instead of 565 tok/s in the worst case seen). One run each; the
replies were the same as before.

**More on the N1X.** With the draft model (`--drafter-dir`) it writes new code at 166 and thinking plus code at 188. With
`--slots 8` it writes 196, 256 and 301 tokens a second in all for 2, 4 and 8 requests of new code at once.

**In the Nibbler App's benchmark** reads come out higher on both laptops, most likely because its prompts repeat a few code
samples: up to 19,799 tok/s on the N1X (8K, with `--prompt-4bit`) and 8,632 on the RTX 4070 laptop (16K). Its 15 writing tests average 243 and
123 tok/s ([both sets](BENCHMARKS.md#the-apps-tests-on-both)).

**Against other engines,** all on the RTX 4070 laptop with the same model. None has been measured with it on the N1X.

| | Nibbler-Cascade 0.4.12 | Magnitude 0.3.48 (Q4_0) | llama.cpp (Q5_1) |
| --- | ---: | ---: | ---: |
| New code | 102.3 | 25.3 | 38-52 |
| Rewriting a file | 192.0 | 32.1 | |
| Editing a file | 190.3 | 22.7 | |
| Prose | 102.0 | 22.3 | |
| Reading ~10K tokens | 6,975 (8K) | 2,064 (9.9K) | 730 (2.7K) |
| Reading ~35K tokens | 6,726 (32K) | 2,462 (38K) | |

Magnitude ran on 2026-12-22 with the same writing tests, whose prompts were built from the source files of that day. llama.cpp
(a b13578-era build, unmodified, `--moe-cache-mib 4096`, a Q5_1 GGUF converted from the same NVFP4 checkpoint) was measured
with its own benchmark on 2026-12-21. Its DFlash 2 drafter for Cascade-3 gave about 46 tok/s. Strata 0.2.39 and Basalt 0.10.0
have no engine for Cascade-3. Details: [BENCHMARKS.md](BENCHMARKS.md#against-other-engines).

**The speed drifts.** Both laptops get slower as they heat up, the RTX 4070's reads by 7-15 % over some sessions. Builds are
compared only in alternating runs within one session.

## How it works

Bytes decide the speed on both machines: a written token costs what has to be read from memory for it. Each part of the
engine exists to keep those reads short, or to overlap them.

### On both

**Everything in 4 bits.** At load time the dense BF16 matrices (Mamba, attention, the shared expert and the output head)
are quantised to 4 bits with ModelOpt's NVFP4 recipe, in 3 to 5 s. The routed experts are repacked into the same layout.

**One graph a token.** A whole decode step is one CUDA graph, so its kernels start without waiting for the CPU.

**Drafts from the prompt.** Rewriting and editing repeat long runs of the prompt. The engine looks up the last few
tokens in the text so far and checks the tokens that followed there, all in one step, only when the expected tokens
per millisecond beat a plain step. Greedy output equals plain decoding in steps of up to 8 rows; in wider ones
it can differ at a near tie.

**An 8-bit KV cache.** Each K and V value is an int8 code times a power of two per 64 values, 528 bytes a position
and layer instead of 1,024. A decoded value is exactly an FP16 value, so decode, verify and prompt read the same
numbers.

**Prompts on tensor cores.** A prompt is read in chunks of up to 16,384 tokens. The products run on the tensor cores, and
the Mamba scan runs as chunked matrix products.

### On the RTX Spark N1X

**The whole model on the GPU.** All 2,944 experts lie in the GPU's share of the unified memory. Nothing runs on the CPU
cores and nothing is streamed.

**A step that only waits for memory.** A plain step reads 1.87 GB. Its kernels are chained so that each one asks for its
first weights while the one before it still computes: 7.4 ms a token, where a kernel that only reads would need 6.6.

**Wide steps for copies.** One step reads each weight once for all its rows, so 128 rows cost 84 ms, not 128 times 7.4.
That is why rewrites gain most here.

**Prompts in 4-bit terms.** The chip multiplies 4-bit numbers natively. The weights go in as stored and each input as the
sum of two 4-bit terms. `--prompt-4bit` takes only the first term in the expert layers: faster, slightly less exact.

**Several requests in one step.** With `--slots N` the rows of all running requests share one step and one read of the
weights. Drafts go to whichever request they help most.

**A draft model for new text,** optional: latencylabs' DFlash 2 model writes 7 drafts in one pass of about 2 ms.

### On the RTX 4070 laptop

**The GPU's share.** Beside the dense layers and the router the GPU keeps as many experts as fit: 853 with a 64K
context. It starts with the experts that calibration text chose most often. Those are 53 % of the calibration choices, and
the counts are compiled in (`src/nh/routing_counts.h`). A token then reads about 1.7 GB on the GPU and about 13 MB of
experts from system memory.

**The cores' share.** At each MoE layer the GPU writes the chosen experts it does not hold as a job into mapped
memory. 14 pinned threads (one per P-core, plus the 8 E-cores) spin on that job word, compute those experts with
AVX-VNNI int8 products on the 4-bit weights, and answer, all inside the step's graph. The next MoE layer's router is
applied early to the hidden state. This hint tells the cores which experts they will need, and it finds 73-76 % of them.

**An adaptive hot set.** The experts that writing chooses drift with the text, and a fixed set holds only 39-44 % of
them. Every (layer, expert) pair keeps a score of recent choices that halves every 64 tokens. Between steps the best
cold expert is swapped with the weakest hot one through 4 spare GPU blocks, up to 2 swaps a token. Cold experts per
MoE layer fell from 3.76 to 2.38, and writing rose from 81-85 to 95 tok/s on plain text and from 144 to 171 tok/s
on rewrites.

**A lent tier.** Between prompts, the prompt reader's 545 MB of GPU workspace is idle, so it holds 97 more experts.
They are copies whose home stays in system memory, so the next prompt simply drops them. Rewrites got 3.2 % faster
and edits 4.5 %.

**Prompts over PCIe.** In a chunk of 16,384 tokens every expert is used, so each chunk streams every cold expert over PCIe
once (about 12.5 GB/s) through 32 staging slots, while the GPU computes the layers. For short chunks (up to 4,096
tokens) the cores take the cold experts that will get the fewest rows. The split is planned per layer from the measured
speeds of both sides. The products take the inputs in FP16. Up to 0.4.13 they took them in FP8, which reads faster but costs
rewritten files lines and words. Attention computes Q·K in int8 directly on the 8-bit cache codes.

**Long copies through the same path.** A step that checks more than 8 copied tokens runs through the prompt reader, streamed
experts and all: 256 tokens take as long as 27 single ones.

**A GPU that stays awake.** About 1.8 s after its last work this GPU drops to low clocks and PCIe gen 1, and the next
prompt then reads 0.2-0.45 s slower. For 30 s after each request (`--warm-hold`) one sleeping warp keeps the GPU at full
clocks, at about 17 W more, so that an agent's next turn finds it ready.

Where the time goes, and what was measured on the way, is in [BENCHMARKS.md](BENCHMARKS.md#where-the-time-goes) and in the
engine's own [README](src/nh/README.md).

## Accuracy

The checkpoint keeps the dense layers in BF16. The engine quantises them to NVFP4 at load, so it runs the whole model at
4 bits, and that is what costs accuracy: about 3.7 GB become about 1 GB, which is less to read for every token on the N1X
and room for more experts on the RTX 4070. Measured against NVIDIA's original BF16 model (`tools/ref`, 2,397 positions of
text, on the RTX 4070 laptop):

| | Mean KL to BF16 | Median | Same top token |
| --- | ---: | ---: | ---: |
| Writing (all 4-bit weights, as served) | 0.182 | 0.076 | 83.5 % |
| Reading prompts (the RTX 4070's FP8 products, its default up to 0.4.13) | 0.197 | 0.087 | 83.5 % |

- The engine equals its own NVFP4 reference to a KL of 8.7e-6 on the RTX 4070 laptop and 7.5e-5 on the N1X, both in the
  most exact prompt form.
- The 4-bit dense weights cause the gap to BF16. Keeping the dense layers in int8 would bring it to 0.021, but it
  would take 808 MB more, on the RTX 4070 the room of about 140 experts. That is not done.
- The BF16 reference (`tools/ref/cascade_ref.py`, numpy) was checked against llama.cpp: both write the same 33
  greedy tokens for the first test prompt.

**The N1X's prompt forms,** against the exact ones there (22 texts of prose and code, 8K and 32K tokens long): the default
costs a KL of 0.022 on prose and 0.028 on code, with no loss in how well the next token is predicted; `--prompt-4bit` costs
0.056 and 0.049.

**On the RTX 4070 laptop** the adaptive hot set changes where a chosen expert is computed (on the GPU, or on the cores with
int8 activations), not the router's choice at that step. Against a fixed set, teacher-forced over 400 tokens: KL 1.1e-3,
the same top token 99.2 % of the time. The cores' share of a prompt is planned from measured times, so two reads of the same
long prompt can split differently and give slightly different logits. `NIBBLER_STREAM_FRAC=<f>` fixes the split, and with
it repeated reads are bit-identical.

## Requirements

One of these two machines; others have not been tried. The RTX 4070's server checks GPU and CPU at the start, and on
another one it says so and ends. Under Linux: [below](#on-linux-preview).

| | RTX Spark N1X | RTX 4070 laptop |
| --- | --- | --- |
| Windows | Windows 11 on Arm | Windows 11 x64 |
| GPU | the N1X (compute capability 12.1), about 20 GB free in the GPU's memory share | compute capability 8.9 with 8 GB |
| CPU | the N1X's | AVX2 and AVX-VNNI (Intel Core 12th generation or later) |
| System memory | 0.7 GB beside the GPU's share | 12.5 GB of pinned memory beside Windows; measured with 64 GB |
| Driver | an NVIDIA driver for CUDA 13.5 | the same |
| To build | Visual Studio 18 (2026) with the Arm64 C++ tools, CUDA 13.5 for Windows on Arm in `%USERPROFILE%\cuda-13.5` | Visual Studio 18 (2026) with the x64 C++ tools, CUDA Toolkit 13.5 in `%USERPROFILE%\cuda\13.5.1` or wherever NVIDIA's installer put it |

CMake and Ninja come with Visual Studio.

- **The model:** [Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4),
  20.9 GB. The server reads `config.json`, `tokenizer.json` and the five `model-0000N-of-00005.safetensors` files
  from its folder. For example, with the Hugging Face CLI:

  ```
  hf download Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4 --local-dir %USERPROFILE%\models\cascade3-nvfp4
  ```

### On Linux (Preview)

The same server for the same two chips; it writes the same tokens as under Windows. **No DGX Spark and no laptop that starts
Linux itself has run it yet:** both versions were built and tested in Ubuntu 24.04 under WSL 2, on the two laptops above. A
report from a real one is welcome.

| | Arm: NVIDIA DGX Spark | Intel: laptop with an RTX 4070 (8 GB) |
| --- | --- | --- |
| System | DGX OS 7 or Ubuntu 24.04, arm64 | Ubuntu 24.04 or another x86_64 Linux with glibc 2.38 or newer |
| GPU | the GB10's (compute capability 12.1, the N1X's twin) | compute capability 8.9 with 8 GB |
| CPU | the GB10's | AVX2 and AVX-VNNI |
| Memory | about 21 GB of the 128 | 13 GB of pinned memory beside the system |
| Driver | 580 or newer: DGX OS 7's own | 580 or newer |
| To build | GCC 14, CMake, Ninja, CUDA 13.0, libcurl's headers | the same |

## Building and running

**You need not build it.** The [releases](https://github.com/HelgeMagnusKeck/Nibbler-Nemotron-Labs-Cascade-3-30B-A3B/releases)
have a package for each machine: unpack it and follow its `INSTALL.txt`.

- **RTX Spark N1X:** `Nibbler-Cascade-<version>-win-arm64.zip`
- **RTX 4070 laptop:** `Nibbler-Cascade-<version>-win-x64.zip`
- **DGX Spark, Linux:** `Nibbler-Cascade-<version>-linux-arm64.tar.gz`
- **RTX 4070 laptop, Linux:** `Nibbler-Cascade-<version>-linux-x64.tar.gz`

The Linux packages (Preview) are there since 0.4.13. They start with `./start-nibbler.sh --model-dir <folder>`;
[docs/linux.md](docs/linux.md) has the rest, and what has been tested so far.

**Or let the [Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App/releases/latest) do it.** It checks your PC, installs
the server, downloads the model or takes a folder that has it, and starts and stops it:

- **RTX Spark N1X:** `Nibbler-<version>-arm64.exe`; choose *Nemotron Cascade-3* in its setup.
- **RTX 4070 laptop:** `Nibbler-<version>-x64.exe` (0.3.14 or newer); this model is the only one it offers there.
- **DGX Spark:** `Nibbler-<version>-linux-arm64.tar.gz`, the app for Linux, looks for this server's Linux package too; nobody
  has tried the two together yet. There is no app for Linux on x86_64.

To build it yourself:

```powershell
# the server alone: binaries in build\srv\bin
.\build.cmd srv 'src/json+src/net+src/text+src/chat+src/media+src/grammar+src/server+src/model+src/nh/gemm+src/nh/fattn+src/nh/sample+src/nh+src/nh/engine' nibbler

# everything, tests and lab programs included: build\main\bin
.\build.cmd main all

# start it on port 8086
build\srv\bin\nibbler.exe --model-dir $env:USERPROFILE\models\cascade3-nvfp4
```

`build.cmd` builds for the machine it runs on: an Arm64 Windows gets the build for the RTX Spark N1X (`sm_121a`), an x64
Windows the one for the RTX 4070 laptop (`sm_89`, AVX2). The options about experts on the CPU cores do nothing on the N1X.

On Linux `build.sh` does the same, for the DGX Spark on aarch64 and the RTX 4070 laptop on x86_64 (the toolchain:
[docs/linux.md](docs/linux.md#build-from-source)):

```bash
bash build.sh main all
build/main/bin/nibbler --model-dir ~/models/cascade3-nvfp4
```

Then point the agent at `http://127.0.0.1:8086/v1` with the model id `nemotron-cascade-3-30b-a3b-nibbler`.

| Option | Default | What it does |
| --- | --- | --- |
| `--model-dir <folder>` | | the checkpoint's folder (or `--models <folder>`, a folder that holds `cascade3-nvfp4\`) |
| `--port N`, `--host <address>` | 8086, 127.0.0.1 | where it listens; `--host 0.0.0.0` for the LAN, together with `--api-key` |
| `--api-key <key>` | none | requests must send it as a Bearer token |
| `--alias <id>` | `nemotron-cascade-3-30b-a3b-nibbler` | the model id the server answers to |
| `--plan` | | prints as one line of JSON what a start with the other options takes on this PC and whether it fits, and ends; it loads nothing |
| **Memory** | | |
| `--ctx N` | N1X 262144, RTX 4070 65536 | context in tokens, up to 262,144; each token takes about 3 KB of GPU memory, on the RTX 4070 from the experts |
| `--slots N` | 1 | N1X only: requests written at the same time, up to 8. Each has a cache of `--ctx` tokens of its own (0.8 GB at 262,144). In total 2 / 4 / 8 at once write 1.4 / 1.8 / 2.2 times what one does |
| `--kv8`, `--no-kv8` | on | the conversation cache as 8-bit codes, half the memory of 16-bit |
| `--snapshots N` | 6, two more for each further slot | saved model states, 50 MB of system memory each, from which a later turn goes on; 0 to 256 |
| `--snap-stride N` | 0 | a saved state every N tokens of a long read too; 0 none |
| `--host-cache-gib N` | 0 | GiB of system memory for conversations that another one pushes out of the GPU's cache: their next turn copies them back instead of reading them again. 1 GiB holds 338K tokens |
| **Performance** | | |
| `--copy`, `--no-copy` | on | drafts from the prompt and the text so far; the same tokens |
| `--copy-wide N` | 128; laptop 256 | the most tokens one step checks when the answer repeats earlier text; 0: up to 8 |
| `--drafter-dir <folder>` | none | a small second model that drafts new text, the same tokens ([latencylabs' DFlash 2 draft model](https://huggingface.co/latencylabs/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2)); takes 0.3 GB of GPU memory, 0.06 more for each further slot, and 0.13 GB of system memory. On the N1X new code is written 14 % and thinking plus code 20 % faster, prose as before; with 4 or more requests at once only thinking gains. On the RTX 4070 thinking plus code is written 12-14 % faster, but rewrites and edits up to 11 % slower. With 4 or more requests at once a reply can part from the one written alone at a near tie; `--copy-wide 0` rules that out |
| `--prompt-4bit`, `--no-prompt-4bit` | off | N1X only: prompts read 11-18 % faster, slightly less exact: the expert layers' inputs as one 4-bit value each instead of the sum of two |
| `--prompt-chunk N` | 16384 | the largest prompt chunk; 8192 leaves ~140 MB more for experts and reads long prompts slower |
| `--warm-hold S` | N1X 0, RTX 4070 30 | seconds the GPU is kept at full clocks after each request; 0 off |
| `--adapt-spares N`, `--no-adapt` | 4 | RTX 4070 only: spare GPU blocks for the adaptive hot set; 0 keeps the calibration set |
| `--lend`, `--no-lend` | on | RTX 4070 only: the lent tier |

`nibbler.exe --help` lists the options that act on the machine it was built for, a few for replies and tests among them.
The other Nibbler servers' options are taken with a note and do nothing, so one start script fits all of them. For A/B
runs the engine also reads environment variables at start:
`NIBBLER_NO_KV8`, `NIBBLER_NO_SPEC` (no drafts), `NIBBLER_NO_ADAPT`, `NIBBLER_NO_LEND` (no lent tier),
`NIBBLER_STREAM_FRAC=<f>` (a fixed split of
the cold experts between PCIe and the cores), `NIBBLER_NO_PROMPT_F8`, `NIBBLER_NO_PROMPT_PV16`,
`NIBBLER_NO_PROMPT_K8` and `NIBBLER_CORES_REPORT=1`.

**For development,** every program that opens a CUDA context runs through `pwsh -File tools\gpu.ps1 [-TimeoutSec s]
<exe> [args]`, which allows one at a time and enforces a time limit. `nh-run` (in `build\main\bin`) loads the model,
reads a prompt given as token ids, decodes and prints the speeds. The tests print what they checked and exit 0 or 1:
`server_tests`, `chat_tests`, `text_tests`, `gbnf_tests`, `schema_tests`, `toolgrammar_tests`, `grammar_cross_tests`,
`nh_rules_tests`, `nh_gemm_tests`, `fattn_tests`, `attn_dec_tests`, `nh_ssd_tests`, `nh_spec_tests`,
`nh_sample_tests`. Nibbler's `tools\start-nibbler.ps1` and its installer are still the Qwen4 ones and do not start
this fork.

## API compatibility

| API | Routes | What works |
| --- | --- | --- |
| OpenAI Chat Completions | `/v1/chat/completions` | streaming, `tools` and `tool_choice`, `reasoning_effort`, stop strings, `response_format` and strict tools, `logprobs` / `top_logprobs`, `seed`, `temperature` / `top_p` / `top_k` / `min_p` and the penalties, `prediction`, usage in the stream |
| OpenAI Completions | `/v1/completions` | raw prompts, streaming, `response_format` |
| OpenAI Responses | `/v1/responses` | stateless: input items, function and custom tools, `text.format`, `reasoning.effort`; no `previous_response_id` |
| Anthropic Messages | `/v1/messages`, `/v1/messages/count_tokens` | text, thinking, `tool_use` and `tool_result` blocks, `tool_choice`, `output_config.format`, `thinking` with `budget_tokens`, `stop_sequences`, typed stream events |
| llama.cpp server style | `/tokenize`, `/detokenize`, `/apply-template`, `/props`, `/slots`, `/health` | as llama-server answers them |
| Models and metrics | `/v1/models`, `/metrics` (JSON) | |

**The prompt cache** is on unless a request says otherwise. `"cache_prompt": false` reads the whole prompt and
keeps nothing of it, which is how the benchmarks read cold.

**Not supported here:**

- **Images and video.** Cascade-3 reads text only; such requests get a 400 error.
- `logit_bias`, embeddings, audio and image generation get a clear error, not a wrong answer.

## Repository map

```
src/nh/         the Cascade-3 engine: model.cpp (load, decode graph, verify, adaptive hot set), cpu_moe (the
                cores' experts), prefill_run + prefill.cu (the prompt path), draft.h (prompt lookup), warm (the
                GPU's clocks), kv8.cuh, quant (NVFP4 / R8), run.cpp (nh-run); gemm/, fattn/, sample/ (kernels),
                engine/ (the server's Engine); step, rows, verify and slots are the N1X's decode steps, dflash/ the
                draft model
src/<part>/     Nibbler's server parts: server, chat (Cascade-3's chat format and call parser), text (its
                tokenizer), json, net, model (model paths), grammar (structured output), media (linked, unused
                by this model)
tests/<part>/   test programs: each prints what it checked and exits 0 or 1, in about a minute
lab/hw/         the RTX 4070 laptop's numbers: one question, one program, one number (memory, PCIe, int8 on the
                cores, the GPU's clocks, kernel variants)
tools/          gpu.ps1 (one GPU program at a time), cbench.py (the benchmark), ref/ (a numpy reference of
                Cascade-3 and the accuracy tools), gen_routing_counts.py
docs/readme/    the pictures above, made by code
build.cmd       the build for the machine it runs on: sm_121a and MSVC Arm64, or sm_89 and MSVC x64 (/arch:AVX2)
build.sh        the same under Linux with GCC 14: aarch64 for the DGX Spark, x86_64 for the RTX 4070 laptop
```

Nibbler's Qwen4 engine and its kernels (`src/engine`, `src/kern`, `src/gpu`, `src/load`, `src/vision`)
are still in the tree, but they are not built. The house rules are in [CONTRIBUTING.md](CONTRIBUTING.md): our own
C++ and CUDA, references read but never copied, one copy of every weight, and every claim measured.

## Contributing

Speed claims need numbers measured on one of the two laptops, or one with the same GPU and CPU, from alternating runs in
one session (A B B A). A change for one machine must not slow the other down. The output has to stay the same, or its cost
in KL against the BF16 model has to be shown. The rules are in [CONTRIBUTING.md](CONTRIBUTING.md).

## License

The code and documentation are under the [MIT License](LICENSE), as Nibbler's are. The model is not part of this
repository. Nemotron-Labs-Cascade-3 and Xylolabs' NVFP4 build are downloaded separately and keep their own license
([OpenMDW 1.1](https://openmdw.ai/license/1-1/)). Code by others is listed in [third_party](third_party/README.md).

---

<sub>The pictures are made by code: `docs/readme/stats.py` writes the two scoreboards and the checkpoint's card,
`docs/readme/title.py` the title `title.svg` (with `mark.py`'s nibble grid). Change the numbers there and run them
again.</sub>
