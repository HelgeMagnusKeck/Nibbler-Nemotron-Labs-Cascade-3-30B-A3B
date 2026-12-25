<h1><img src="docs/readme/title.svg" width="903" height="56" alt="Nibbler-Cascade (Preview), NVFP4 MoE inference engine for an 8 GB laptop GPU · RTX 4070 Laptop + i7-13800H · nvidia/Nemotron-Labs-Cascade-3-30B-A3B"></h1>

**Preview:** an early version. Expect rough edges, and changes from one version to the next.

**A 30B mixture-of-experts model on an 8 GB laptop GPU, at 100 to 180 tokens a second.**

Nibbler-Cascade is a fork of [Nibbler](https://github.com/HelgeMagnusKeck/Nibbler), the NVFP4 inference engine for
the RTX Spark. It runs NVIDIA's **Nemotron-Labs-Cascade-3-30B-A3B** from its 4-bit NVFP4 checkpoint on a gaming
laptop: a Razer Blade 15 with an RTX 4070 Laptop GPU (8 GB), an Intel i7-13800H and 64 GB of DDR5. The checkpoint is
20.9 GB, so it does not fit in the GPU. The GPU holds the dense layers and the experts that are used most. The other
experts stay in system memory, where the laptop's 14 CPU cores compute them, or they are streamed to the GPU over
PCIe when a long prompt is read.

On this laptop it writes new code at 100 tokens a second, rewrites or edits a file at 165 to 181 thanks to drafts
taken from the prompt, and reads prompts at 6,150 to 6,900 tokens a second from 8K to 60K tokens. That is 4 to 8
times the writing speed of Magnitude and about twice llama.cpp's, measured on this laptop with the same model
([Speed](#speed)). The server is one program, with no Python and no CUDA libraries to install, and it loads the
model in 10 seconds. It speaks the OpenAI and Anthropic APIs that coding agents use.

The HTTP server, the chat APIs and the JSON and network code are Nibbler's. The engine (`src/nh`), the tokenizer,
the chat format and every kernel are new. They are written for this one laptop: CUDA `sm_89` and AVX-VNNI, with no
fallbacks. The [releases](https://github.com/HelgeMagnusKeck/Nibbler-Nemotron-Labs-Cascade-3-30B-A3B/releases) have a
ready-made package for it ([Building and running](#building-and-running)).

The same source also builds for the **RTX Spark N1X** (Windows on Arm). There the whole model fits on the GPU, so the
cores and PCIe have no part in it: new code at about 143 tokens a second (163 with the optional draft model), rewrites
and edits at about 850, prompts read at 12,300 to 16,700 ([BENCHMARKS.md](BENCHMARKS.md#on-the-rtx-spark-n1x)). It has a
package of its own in the releases, which the [Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App) installs
together with the model.

<p align="center">
  <img src="docs/readme/stats.svg" alt="Nibbler-Cascade: Cascade-3 30B-A3B, NVIDIA's Nemotron-Labs MoE model; RTX 4070 8 GB laptop GPU (Ada, sm_89); i7-13800H, 6 P-cores + 8 E-cores, AVX-VNNI; 64 GB DDR5-5200 system memory. Speeds: 180 tok/s rewriting or editing a file; 101 tok/s writing new code; 113 tok/s thinking, then code; 6,901 tok/s reading an 8K prompt; 3.4 s reading five agent turns; 0.15 s to the first token. The checkpoint: nvidia/Nemotron-Labs-Cascade-3-30B-A3B, Xylolabs' NVFP4 build (ModelOpt): routed experts in NVFP4, the rest BF16; 31.6 B parameters, 20.9 GB checkpoint" width="100%">
  <br><sub>The better of two runs of <code>tools/cbench.py</code> on 2026-12-23, the server's defaults, 64K context (<a href="BENCHMARKS.md">BENCHMARKS.md</a>).</sub>
</p>

## Contents

- **What it is:** [Features](#features) · [The machine](#the-machine) · [The model](#the-model)
- **Why it is fast:** [Speed](#speed) · [Benchmarks](BENCHMARKS.md) · [How it works](#how-it-works)
- **How accurate it is:** [Accuracy](#accuracy)
- **Run it:** [Requirements](#requirements) · [Building and running](#building-and-running) ·
  [API compatibility](#api-compatibility)
- **Work on it:** [Repository map](#repository-map) · [Contributing](#contributing) · [License](#license)

## Features

**Speed** (measured on this laptop, [BENCHMARKS.md](BENCHMARKS.md))

- **Writing:** 100 tok/s new code and prose, 102-113 tok/s with thinking on, 165-181 tok/s rewriting or editing a
  file, 158-162 tok/s rewriting a file at the end of a 40K-token prompt.
- **Reading:** 2,800 tok/s at 2K tokens, 4,250 at 4K, 6,150-6,900 from 8K to 60K.
- **Agent turns:** a turn that adds 1.6-2.7K tokens of tool output is read in 0.6-0.8 s. The first token of a short
  request comes after 0.15 s.
- **Drafts without a second model:** prompt lookup drafts up to 7 tokens from the text so far, or from the
  request's `prediction`. They are checked in one step, but only when the expected gain beats a plain step. Rewrites
  and edits keep 91-97 % of the drafts.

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
- **64K tokens of context** by default, up to 256K (`--ctx`; on the N1X 256K is the default). The 8-bit cache takes
  about 3 KB of GPU memory per token of context, and on the laptop that memory comes out of the room for experts.

**Seeing what it does**

- **A dashboard** at `http://127.0.0.1:8086/` (Nibbler's), with the request that is running and its speeds.
- **Timings in every reply** (`timings`, as llama-server sends them): prompt and writing speed, and how many drafts
  were checked and kept.

**What it does not do**

- **Several requests at once on the laptop.** Further requests wait in a queue, because the cores and the PCIe link
  serve one sequence. The N1X writes up to 8 together with `--slots N`.
- **No images** and no embeddings ([API compatibility](#api-compatibility)).

## The machine

Every number in this README was measured on this laptop:

| Part | What it is | Measured |
| --- | --- | --- |
| Laptop | Razer Blade 15 (RZ09-0485), on mains power, Windows power plan Balanced | |
| CPU | Intel Core i7-13800H: 6 P-cores + 8 E-cores, 20 threads, AVX2 + AVX-VNNI, no AVX-512 | the cores read memory at 71-76 GB/s; one token's 138 routed expert matrices in 12.5 ms on all cores (62 GB/s) |
| Memory | 64 GB DDR5 in two modules, running at 5,200 MT/s | 12.5 GB of it is pinned for the experts |
| GPU | NVIDIA GeForce RTX 4070 Laptop GPU: Ada Lovelace, compute capability 8.9, 36 SMs, 8 GB GDDR6, 32 MB L2, up to 115 W | reads its memory at 246 GB/s; tensor peak 72.8 TFLOPS FP8 with FP32 sums, 143 with FP16 sums |
| Link | PCIe 4.0 x8 | 12.7 GB/s host to GPU, 13.2 GB/s back; the GPU reads pinned memory at 11.8 GB/s |
| Display | the GPU drives the laptop's screen (MUX in dGPU mode, 2560 x 1440 at 240 Hz) | the desktop holds about 0.5 GB of the 8 GB |
| Software | Windows 11 Home x64, NVIDIA driver 621.40, CUDA 13.5.1, MSVC 14.51 (Visual Studio 18) | a kernel launch plus sync costs 8.6 µs, a kernel inside a CUDA graph 0.54 µs |

The server takes 5.8 GB of the GPU's memory: the dense layers at 4 bits, 846 of the 2,944 routed experts, the KV
cache for 64K tokens and the prompt path's workspace. The rest of the experts, the embedding table and the saved conversation
states live in 12.5 GB of pinned system memory.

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

## Speed

All speeds are tokens per second, as the server's own timings report them. The tests are
[`tools/cbench.py`](tools/cbench.py): greedy, prompt cache off, prompts made from this repository's source code. The
server ran with its defaults and a 64K context, in two separate sessions on 2026-12-23, with nothing else running
([BENCHMARKS.md](BENCHMARKS.md) has every request).

| Writing | Prompt | Written | Run 1 | Run 2 |
| --- | ---: | ---: | ---: | ---: |
| New code (a C++20 class template) | 57 | 1,024 | 99.8 | 100.6 |
| Rewriting a header (two classes renamed) | 2,565 | 2,048 | 178.4 | 180.3 |
| Editing a header (one method added, the file back) | 1,631 | 1,531-1,604 | 165.3 | 180.5 |
| Prose (a 400-word essay) | 48 | 507-568 | 99.1 | 99.8 |
| Thinking, then code (an ISO 8601 parser) | 73 | 3,072 | 102.2 | 112.7 |
| Rewriting a header at the end of a 40K-token prompt | 39,555 | 1,605 | 157.8 | 161.7 |

| Reading | 2K | 4K | 8K | 16K | 32K | 60K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Run 1 | 2,812 | 4,257 | 6,901 | 6,533 | 6,650 | 6,162 |
| Run 2 | 2,812 | 4,252 | 6,893 | 6,534 | 6,667 | 6,154 |

| Agent and latency | Run 1 | Run 2 |
| --- | ---: | ---: |
| An agent's 5 follow-up turns (1.6-2.7K new tokens each, 13K in the end): time spent reading | 3.49 s | 3.38 s |
| Its first turn (2,547 tokens, nothing cached) | 0.71 s | 0.70 s |
| First token, 30-token prompt | 0.150 s | 0.157 s |
| First token, 8K-token prompt | 1.211 s | 1.198 s |

**Against other engines on this laptop**, with the same model:

| | Nibbler-Cascade, 2026-12-23 | Nibbler-Cascade, 2026-12-22 | Magnitude 0.3.48 (Q4_0) | llama.cpp (Q5_1) |
| --- | ---: | ---: | ---: | ---: |
| New code | 100.6 | 91.1 | 25.3 | 38-52 |
| Rewriting a file | 180.3 | 137.7 | 32.1 | |
| Editing a file | 180.5 | 138.9 | 22.7 | |
| Prose | 99.8 | 85.3 | 22.3 | |
| Reading ~10K tokens | 6,901 (8K) | 3,033 (9.9K) | 2,064 (9.9K) | 730 (2.7K) |
| Reading ~35K tokens | 6,667 (32K) | 3,248 (38K) | 2,462 (38K) | |

Magnitude and the 2026-12-22 build of Nibbler-Cascade ran in the same session, on the same writing tests as above,
with prompts built from the source files of that day (the rewrite prompt was 1,521 tokens then, 2,565 now) and reads
of 9.9K and 38K tokens. llama.cpp (a b13578-era build, unmodified, `--moe-cache-mib 4096`, a Q5_1 GGUF converted
from the same NVFP4 checkpoint) was measured with its own benchmark on 2026-12-21. Its DFlash 2 drafter for
Cascade-3 gave about 46 tok/s. Strata 0.2.39, the newest, has no engine for Cascade-3 (`nemotron_h_moe`). Basalt
0.10.0 has none either, and it builds only for Blackwell GPUs (compute capability 12.0 or 12.1), so it cannot run on
this laptop at all. Details: [BENCHMARKS.md](BENCHMARKS.md#against-other-engines).

**The speed drifts.** The laptop's GPU heats up and runs slower over a session: reads fell 7-15 % from the first to
the last run in some A B B A sessions. Builds are compared only in alternating runs within one session.

## How it works

Writing a token reads about 1.7 GB on the GPU and, for the experts the GPU does not hold, about 13 MB from system
memory. Each part of the engine exists to keep those two reads short, or to overlap them.

**The GPU's share.** At load time the dense BF16 matrices (Mamba, attention, the shared expert and the output head)
are quantised to 4 bits with ModelOpt's NVFP4 recipe, by 20 threads, in 4.6 s. The routed experts are repacked
into the same layout. The GPU keeps the dense layers, the router (BF16, as stored) and as many experts as fit:
846 with a 64K context. It starts with the experts that calibration text chose most often. Those are 53 % of the
calibration choices, and the counts are compiled in (`src/nh/routing_counts.h`).

**The cores' share.** At each MoE layer the GPU writes the chosen experts it does not hold as a job into mapped
memory. 14 pinned threads (one per P-core, plus the 8 E-cores) spin on that job word, compute those experts with
AVX-VNNI int8 products on the 4-bit weights, and answer. A whole decode step, including the hand-offs to the cores,
is one CUDA graph. The next MoE layer's router is applied early to the hidden state. This hint tells the cores
which experts they will need, and it finds 73-76 % of them.

**An adaptive hot set.** The experts that writing chooses drift with the text, and a fixed set holds only 39-44 % of
them. Every (layer, expert) pair keeps a score of recent choices that halves every 64 tokens. Between steps the best
cold expert is swapped with the weakest hot one through 4 spare GPU blocks, up to 2 swaps a token. Cold experts per
MoE layer fell from 3.76 to 2.38, and writing rose from 81-85 to 95 tok/s on plain text and from 144 to 171 tok/s
on rewrites.

**A lent tier.** Between prompts, the prompt reader's 578 MB of GPU workspace is idle, so it holds 103 more experts.
They are copies whose home stays in system memory, so the next prompt simply drops them. Rewrites got 3.2 % faster
and edits 4.5 %.

**Reading prompts.** The prompt is read in chunks of up to 16,384 tokens. At that size every expert is used, so each
chunk streams every cold expert over PCIe once (about 12.5 GB/s) through 32 staging slots, while the GPU computes
the layers. For short chunks (up to 4,096 tokens) the cores take the cold experts that will get the fewest rows.
The split is planned per layer from the measured speeds of both sides. The products run on the tensor cores in FP8
(e4m3, sums in FP16 for every 128 inputs). The Mamba scan runs as chunked matrix products. Attention computes Q·K in
int8 directly on the 8-bit cache codes, and P·V with FP16 sums.

**Drafts from the prompt.** Rewriting and editing repeat long runs of the prompt. The engine looks up the last few
tokens in the text so far and checks the tokens that followed there. A verify step of 2, 4 or 8 rows costs 16.5,
26.4 or 47.3 ms, against 11 ms for one plain step. The policy checks drafts only when the expected tokens per
millisecond beat a plain step. Greedy output equals plain decoding.

**An 8-bit KV cache.** Each K and V value is an int8 code times a power of two per 64 values, 528 bytes a position
and layer instead of 1,024. A decoded value is exactly an FP16 value, so decode, verify and prompt read the same
numbers.

**A GPU that stays awake.** About 1.8 s after its last work the laptop's GPU drops to low clocks and PCIe gen 1,
and the next prompt then reads 0.2-0.45 s slower. For 30 s after each request (`--warm-hold`) one sleeping warp
keeps the GPU at full clocks, at about 17 W more, so that an agent's next turn finds it ready.

Where the time goes now: writing waits on the cold experts the cores compute (about 2.4 per MoE layer and token,
~13 MB at ~67 GB/s). The GPU's own expert products already read at 215-235 GB/s, near the 246 GB/s the GPU's memory
gives. In `nh-run` a warm 16K read takes 1.9 s, and 0.9 s of that is the 11.6 GB of cold experts crossing PCIe:
the MoE layers run close to that limit. What was measured on the way is in [BENCHMARKS.md](BENCHMARKS.md).

## Accuracy

The checkpoint keeps the dense layers in BF16: about 3.7 GB, against about 1 GB at 4 bits, and every 5.6 MB
saved holds one more expert on the GPU. The engine quantises them to NVFP4 at load, so it runs the whole model at
4 bits, and that is what costs accuracy. Measured against NVIDIA's original BF16 model (`tools/ref`, 2,397
positions of text):

| | Mean KL to BF16 | Median | Same top token |
| --- | ---: | ---: | ---: |
| Writing (all 4-bit weights, as served) | 0.182 | 0.076 | 83.5 % |
| Reading prompts (the FP8 products) | 0.197 | 0.087 | 83.5 % |

- The engine equals its own NVFP4 reference to a KL of 8.7e-6.
- The 4-bit dense weights cause the gap to BF16. Keeping the dense layers in int8 would bring it to 0.021, but it
  would take 808 MB more of GPU memory, about 140 experts. That is not done.
- The BF16 reference (`tools/ref/cascade_ref.py`, numpy) was checked against llama.cpp: both write the same 33
  greedy tokens for the first test prompt.
- The adaptive hot set changes where a chosen expert is computed (on the GPU, or on the cores with int8
  activations), not the router's choice at that step. Against a fixed set, teacher-forced over 400 tokens: KL
  1.1e-3, the same top token 99.2 % of the time.

The cores' share of a prompt is planned from measured times, so two reads of the same long prompt can split
differently and give slightly different logits. `NIBBLER_STREAM_FRAC=<f>` fixes the split, and with it repeated
reads are bit-identical.

## Requirements

- **This laptop, or one very like it:** an NVIDIA GPU of compute capability 8.9 with 8 GB (the build targets
  `sm_89` only), a CPU with AVX2 and AVX-VNNI (Intel Core 12th generation or later), and enough system memory for
  12.5 GB of pinned memory beside Windows. 64 GB is what it was measured with.
- **Or an RTX Spark N1X** with Windows 11 on Arm and about 20 GB free in the GPU's memory share. To build: the same
  Visual Studio with the Arm64 C++ tools, and CUDA 13.5 for Windows on Arm in `%USERPROFILE%\cuda-13.5`. Other
  machines have not been tried.
- **Windows 11 x64** with an NVIDIA driver for CUDA 13.5.
- **To build:** Visual Studio 18 (2026) with the C++ x64 tools (MSVC 14.51, CMake and Ninja come with it) and the CUDA
  Toolkit 13.5 for Windows x64. `build.cmd` finds the toolkit in `%USERPROFILE%\cuda\13.5.1` or wherever NVIDIA's
  installer put it.
- **The model:** [Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4),
  20.9 GB. The server reads `config.json`, `tokenizer.json` and the five `model-0000N-of-00005.safetensors` files
  from its folder. For example, with the Hugging Face CLI:

  ```
  hf download Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4 --local-dir %USERPROFILE%\models\cascade3-nvfp4
  ```

## Building and running

**You need not build it.** The [releases](https://github.com/HelgeMagnusKeck/Nibbler-Nemotron-Labs-Cascade-3-30B-A3B/releases)
have a package for each machine: unpack it and follow its `INSTALL.txt`.

- **RTX 4070 laptop:** `Nibbler-Cascade-<version>-win-x64.zip`. On another GPU, or a CPU without AVX-VNNI, the server
  says so and ends.
- **RTX Spark N1X:** `Nibbler-Cascade-<version>-win-arm64.zip`, or let the
  [Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App) (0.3.13 or newer) set up the server and the model: choose
  *Nemotron Cascade-3* in its setup. The app does not run on the RTX 4070 laptop: it is for Arm64 computers.

To build it yourself:

```powershell
# the server alone: binaries in build\srv\bin
.\build.cmd srv 'src/json+src/net+src/text+src/chat+src/media+src/grammar+src/server+src/model+src/nh/gemm+src/nh/fattn+src/nh/sample+src/nh+src/nh/engine' nibbler

# everything, tests and lab programs included: build\main\bin
.\build.cmd main all

# start it (port 8086, 64K context); the model loads in about 10 s
build\srv\bin\nibbler.exe --model-dir $env:USERPROFILE\models\cascade3-nvfp4
```

`build.cmd` builds for the machine it runs on: an x64 Windows gets the RTX 4070 laptop's build (`sm_89`, AVX2), an
Arm64 Windows the build for the **RTX Spark N1X** (`sm_121a`). On the N1X every routed expert is on the GPU: no
expert runs on the CPU cores and none is streamed, so the options about them do nothing there. With the default 256K
context it takes about 20 GB of the GPU's memory share, and it starts in about 8 s.

Then point the agent at `http://127.0.0.1:8086/v1` with the model id `nemotron-cascade-3-30b-a3b-nibbler`.

| Option | Default | What it does |
| --- | --- | --- |
| `--model-dir <folder>` | | the checkpoint's folder (or `--models <folder>`, a folder that holds `cascade3-nvfp4\`) |
| `--port N`, `--host <address>` | 8086, 127.0.0.1 | where it listens; `--host 0.0.0.0` for the LAN, together with `--api-key` |
| `--api-key <key>` | none | requests must send it as a Bearer token |
| `--alias <id>` | `nemotron-cascade-3-30b-a3b-nibbler` | the model id the server answers to |
| `--plan` | | prints as one line of JSON what a start with the other options takes on this PC and whether it fits, and ends; it loads nothing |
| **Memory** | | |
| `--ctx N` | 65536 (N1X: 262144) | context in tokens, up to 262,144; each token takes about 3 KB of GPU memory, on the laptop from the experts |
| `--slots N` | 1 | N1X only: requests written at the same time, up to 8. Each has a cache of `--ctx` tokens of its own (0.8 GB at 262,144). In total 2 / 4 / 8 at once write 1.4 / 1.8 / 2.2 times what one does |
| `--kv8`, `--no-kv8` | on | the conversation cache as 8-bit codes, half the memory of 16-bit |
| `--snapshots N` | 6, two more for each further slot | saved model states, 50 MB of system memory each, from which a later turn goes on; 0 to 256 |
| `--snap-stride N` | 0 | a saved state every N tokens of a long read too; 0 none |
| `--host-cache-gib N` | 0 | GiB of system memory for conversations that another one pushes out of the GPU's cache: their next turn copies them back instead of reading them again. 1 GiB holds 338K tokens |
| **Performance** | | |
| `--copy`, `--no-copy` | on | drafts from the prompt and the text so far; the same tokens |
| `--copy-wide N` | 64 | N1X only: the most tokens one step checks when the answer repeats earlier text; 0: up to 8 |
| `--drafter-dir <folder>` | none | a small second model that drafts new text, the same tokens ([latencylabs' DFlash 2 draft model](https://huggingface.co/latencylabs/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2)); takes 0.3 GB of GPU memory, 0.05 more for each further slot, and 0.13 GB of system memory. On the N1X new code is written 14 % and thinking plus code 20 % faster, prose as before; with 4 or more requests at once only thinking gains. Not for the laptop: there rewrites and edits get 16-18 % slower. With 4 or more requests at once a reply can part from the one written alone at a near tie; `--copy-wide 0` rules that out |
| `--prompt-4bit`, `--no-prompt-4bit` | off | N1X only: prompts read 11-18 % faster with 4-bit inputs in the expert layers, slightly less exact |
| `--prompt-chunk N` | 16384 | the largest prompt chunk; 8192 leaves ~140 MB more for experts and reads long prompts slower |
| `--warm-hold S` | 30 (N1X: 0) | seconds the GPU is kept at full clocks after each request; 0 off |
| `--adapt-spares N`, `--no-adapt` | 4 | laptop only: spare GPU blocks for the adaptive hot set; 0 keeps the calibration set |
| `--lend`, `--no-lend` | on | laptop only: the lent tier |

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
                engine/ (the server's Engine)
src/<part>/     Nibbler's server parts: server, chat (Cascade-3's chat format and call parser), text (its
                tokenizer), json, net, model (model paths), grammar (structured output), media (linked, unused
                by this model)
tests/<part>/   test programs: each prints what it checked and exits 0 or 1, in about a minute
lab/hw/         the laptop's numbers: one question, one program, one number (memory, PCIe, int8 on the cores,
                the GPU's clocks, kernel variants)
tools/          gpu.ps1 (one GPU program at a time), cbench.py (the benchmark), ref/ (a numpy reference of
                Cascade-3 and the accuracy tools), gen_routing_counts.py
docs/readme/    the pictures above, made by code
build.cmd       the build: MSVC x64 + CUDA 13.5, sm_89, /arch:AVX2
```

Nibbler's Qwen4 engine and its kernels for the N1X (`src/engine`, `src/kern`, `src/gpu`, `src/load`, `src/vision`)
are still in the tree, but they are not built. The house rules are in [CONTRIBUTING.md](CONTRIBUTING.md): our own
C++ and CUDA, references read but never copied, one copy of every weight, and every claim measured.

## Contributing

Speed claims need numbers measured on this laptop, or one with the same GPU and CPU, from alternating runs in one
session (A B B A). The output has to stay the same, or its cost in KL against the BF16 model has to be shown.
The rules are Nibbler's ([CONTRIBUTING.md](CONTRIBUTING.md)), with this laptop in place of the RTX Spark.

## License

The code and documentation are under the [MIT License](LICENSE), as Nibbler's are. The model is not part of this
repository. Nemotron-Labs-Cascade-3 and Xylolabs' NVFP4 build are downloaded separately and keep their own license
([OpenMDW 1.1](https://openmdw.ai/license/1-1/)). Code by others is listed in [third_party](third_party/README.md).

---

<sub>The pictures are made by code: `docs/readme/stats.py` writes the scoreboard `stats.svg` and `docs/readme/title.py`
the title `title.svg` (with `mark.py`'s nibble grid). Change the numbers there and run them again.</sub>
