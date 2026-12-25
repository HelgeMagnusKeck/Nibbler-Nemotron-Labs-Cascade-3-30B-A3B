# Nibbler-Cascade on Linux (Preview)

The same server for the same two machines, under Linux in place of Windows:

| | aarch64 (Arm) | x86_64 (Intel) |
| --- | --- | --- |
| Machine | NVIDIA DGX Spark: its GB10 chip has the GPU and the cores of the RTX Spark N1X | a laptop with an RTX 4070 Laptop GPU (8 GB) and an Intel CPU with AVX2 and AVX-VNNI |
| Counterpart under Windows | the build for the N1X (`sm_121a`) | the build for the RTX 4070 laptop (`sm_89`) |
| Package | `Nibbler-Cascade-<version>-linux-arm64.tar.gz` | `Nibbler-Cascade-<version>-linux-x64.tar.gz` |

The kernels, the model code, the APIs and the options are those of the Windows versions, so the
[README](../README.md) holds for both; only the calls into the system differ.

## What has run it, and what has not

**No DGX Spark has run it yet, and no laptop that starts Linux itself.** Both versions were built and tested in
Ubuntu 24.04 under WSL 2 (Linux in a virtual machine of Windows, which lends it the GPU): the Arm one on the laptop with
the N1X, the Intel one on the laptop with the RTX 4070. A report from a real one is welcome, good or bad.

What was checked there, on 2026-12-25:

- **The answers are the Windows version's.** Three prompts through the engine (a file rewritten, prose, new code),
  each plain, with drafts from the text, and with the draft model: the same tokens as under Windows on both machines, 600
  each on the N1X and 400 on the RTX 4070. Six prompts through the server, with and without the draft model: the same
  text.
- **Several at once.** Four requests at once give the same texts as under Windows, with and without the draft model: on
  the RTX 4070, where they wait for each other, and on the N1X with `--slots 4 --copy-wide 0`. With wide copy steps and
  the draft model on the N1X up to three of the four parted from the Windows text at a near tie. Two runs under Windows
  part there too: which requests share a wide step depends on the moment they arrive (README, `--drafter-dir`).
- **On the RTX 4070 the texts are equal when the same number of experts is on the GPU.** The server fills what is free,
  about one expert per 5.6 MB, and the cores compute an expert with 8-bit activations, not in the GPU's form. So two
  starts can write different texts, under Windows too.
- **The test programs** pass on both, but for three checks on the RTX 4070 that fail the same way under Windows with the
  same number of experts on the GPU ([Tests](#tests)).

What only a real machine can show: the speed, the DGX Spark's one memory for GPU and programs (WSL has two), NVIDIA's Linux
driver, and how Linux spreads the server's threads over P-cores and E-cores.

**Speeds under WSL,** one run of [`tools/cbench.py`](../tools/cbench.py), the server's defaults, tokens per second. They
say that Linux loses nothing on the way; they are not a DGX Spark's numbers (its memory is slower than the laptop's, 273
against 301 GB/s on paper) and not those of a laptop under Linux alone.

| | N1X, WSL | N1X, Windows | RTX 4070, WSL | RTX 4070, Windows |
| --- | ---: | ---: | ---: | ---: |
| New code | 135 | 143 | 103 | 102 |
| Rewrite | 828 | 848 | 193 | 192 |
| Edit | 770 | 800 | 198 | 190 |
| Prose | 129 | 132 | 103 | 102 |
| Think then code | 154 | 152 | 127 | 119 |
| Read 2K | 13,189 | 12,634 | 2,502 | 2,801 |
| Read 4K | 16,756 | 15,159 | 4,455 | 4,288 |
| Read 8K | 15,987 | 15,981 | 6,694 | 6,975 |
| Read 16K | 16,249 | 15,687 | 6,753 | 6,614 |
| Read 32K | 15,104 | 14,395 | 6,445 | 6,726 |
| Read 60K | 13,202 | 12,208 | 5,650 | 6,218 |

The Windows columns are the README's (the better of two runs, another session, so differences up to about 10 % say nothing).
With four requests at once on the N1X a step takes up to 6 % longer under WSL (16.6 against 16.2 ms without drafts).

## Requirements

| | DGX Spark | RTX 4070 laptop |
| --- | --- | --- |
| System | DGX OS 7, or Ubuntu 24.04 for arm64 | Ubuntu 24.04, or another x86_64 Linux with glibc 2.38 or newer |
| GPU | the GB10's (compute capability 12.1) | compute capability 8.9 with 8 GB |
| CPU | the GB10's | AVX2 and AVX-VNNI (Intel Core 12th generation or later) |
| Driver | 580 or newer; DGX OS 7's own is enough | 580 or newer |
| Memory | about 21 GB of the 128 with the default context | 13 GB of system memory that stays reserved, beside the GPU's 8 GB |
| Libraries | glibc 2.38 and `libcurl.so.4` (`sudo apt install libcurl4t64`) | the same |

The C++ and CUDA runtimes are linked in. The server checks the GPU, the CPU and the memory at the start and says what is
missing. The model is the one of the README, 21 GB in a folder of your own; the server reads it there.

## Install and use

There is no installer: the package is a folder to unpack, `INSTALL.txt` in it says the same as this section.

```bash
tar xzf Nibbler-Cascade-<version>-linux-arm64.tar.gz      # or -linux-x64
cd Nibbler-Cascade-<version>-linux-arm64
sha256sum -c SHA256SUMS
hf download Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4 --local-dir ~/models/cascade3-nvfp4

./start-nibbler.sh --model-dir ~/models/cascade3-nvfp4    # in this terminal; Ctrl+C stops it
```

| | |
| --- | --- |
| `./start-nibbler.sh --model-dir <folder> --background` | starts it on its own, waits until it answers, and writes its output to `nibbler-<port>.log` |
| `./stop-nibbler.sh [--port N]` | stops it; while it answers a request only with `--force` |
| `./start-nibbler.sh --model-dir <folder> --plan` | what a start would take of the memory, as one line of JSON; starts nothing |
| `bin/nibbler --help` | every option; the start script passes them on (`--port`, `--ctx`, `--slots`, `--drafter-dir`, `--host`, `--api-key`, ...) |

The server listens on `http://127.0.0.1:8086`; the options are in the [README](../README.md#building-and-running).
SIGINT, SIGTERM and SIGHUP end it cleanly, with exit code 0. To remove it, stop it and delete the folder.

### The cores' part on the RTX 4070 laptop

- **Threads.** The server runs one thread on each core, P-cores and E-cores, and keeps it there; it takes the layout from
  `/sys/devices/cpu_atom` and the CPUs it may use from the process's affinity (`taskset`). A virtual machine shows
  no P-cores and E-cores, so under WSL it takes 7 of 10 CPUs: 14 of the i7-13800H's 20, as many as it has cores.
  `NIBBLER_CORE_THREADS=<n>` before the command sets another number.
- **Priority.** The threads ask for a nice value of -5 and go on without it when it is refused, which costs speed only while
  other programs keep the cores busy. To allow it: `sudo setcap cap_sys_nice+ep bin/nibbler`. (The same on the DGX Spark.)
- **Pinned memory.** About 12.5 GB stay reserved for the experts the GPU does not hold. The kernel gives such memory without
  a limit and ends programs when it runs out, so the server asks first how much is available and refuses to start when it
  is too little.

### Under WSL 2

- Windows gives WSL half of the memory unless `memory=` under `[wsl2]` in `%USERPROFILE%\.wslconfig` says more, and the GPU
  can pin at most half of Windows' memory.
- Keep the model on WSL's own disk: from a Windows drive (`/mnt/c`) it loads at about 0.2 GB/s, from the Linux one in 6 to
  16 s.
- WSL shuts its virtual machine down when nothing runs in it. The first load after that reads from the disk.

## Build from source

```bash
# the toolchain: GCC 14, CMake, Ninja, libcurl's headers
sudo apt install g++-14 cmake ninja-build libcurl4-openssl-dev
# CUDA 13.0: the compiler and the headers only, from NVIDIA's apt repository
#   https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa      (aarch64)
#   https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64
sudo apt install cuda-minimal-build-13-0 cuda-cccl-13-0

bash build.sh main all                               # everything; binaries in build/main/bin
build/main/bin/nibbler --model-dir ~/models/cascade3-nvfp4
```

`build.sh <build name> [components] [targets]` is the twin of `build.cmd`. The processor decides the machine: aarch64 gets the
build for the DGX Spark, x86_64 the one for the RTX 4070 laptop. CUDA comes from `/usr/local/cuda-13.0` (`CUDA_DIR` names
another folder), the compiler is `g++-14` (`NIBBLER_CXX`), `NIBBLER_CMAKE_ARGS` adds cmake options. From a Windows drive seen
from WSL the build lands in `~/nibbler-build/<source folder>/<build name>`.

**CUDA 13.0,** not the 13.5 of the Windows builds: a program needs a driver for its CUDA version or a newer one, and DGX OS 7
comes with driver 580, which is CUDA 13.0's.

**Two warnings** are expected, `loop is not reachable` in `fattn.cu` and `gemm.cu`, as under Windows.

## Tests

GPU programs run one at a time, through `tools/gpu.sh [-t seconds] <program> [arguments]`, the twin of `gpu.ps1`. Under WSL on
the N1X laptop `pwsh -File tools\gpu.ps1 tools\wslgpu.cmd <program>` takes the Windows lock as well. The engine's tests
read the model named by `NIBBLER_MODEL_DIR` and the draft model named by `NIBBLER_DRAFTER_DIR`; `tools/wsl-models.ps1` copies
both from Windows folders to WSL's disk.

```bash
export NIBBLER_MODEL_DIR=~/models/cascade3-nvfp4 NIBBLER_DRAFTER_DIR=~/models/cascade3-dflash2
for t in json net text chat gbnf schema toolgrammar grammar_cross media server nh_rules; do build/main/bin/${t}_tests; done
for t in nh_gemm fattn attn_dec nh_ssd nh_sample nh_spec nh_dflash nh_dflash_spec; do
    bash tools/gpu.sh -t 170 build/main/bin/${t}_tests; done
build/main/bin/nh_cores_tests                                                # x86_64: ends with "result hash 697baf5173b48753"
for t in nh_step nh_rows nh_slots; do bash tools/gpu.sh -t 170 build/main/bin/${t}_tests; done      # aarch64
```

- `media_tests` compares video frames with FFmpeg 8.1's; Ubuntu's FFmpeg 6.1 rounds them differently and fails there. Without
  FFmpeg it skips them. The server itself reads text only.
- **On the RTX 4070** a step that checks drafts adds up a token's experts in another order than a plain step. The products
  are the same, the rounding is not, and it carries on in the model's state: a greedy text written with drafts can part
  from plain decoding, and which experts are on the GPU decides where. `nh_spec_tests` fails two checks with 905 experts
  on the GPU (token 35, two logits 0.03 apart) and `nh_dflash_spec_tests` one with 850 (token 73, two logits 0.71 apart).
  Three experts more on the GPU move that second pair as far without any drafts, and with the plain step's order in the
  drafts' steps, tried on 2026-12-25, all checks pass. The Windows builds fail the same checks with the same counts when they
  are given the same number of experts (`NIBBLER_PREFILL_SLOTS=<n>`, 32 by default, takes one expert less per step), and
  pass with others.

## The release package

```bash
tools/release/build-release.sh    # <build root>/relbuild/bin/nibbler: no development folders, no private strings
tools/release/package.sh          # <build root>/release/Nibbler-Cascade-<version>-linux-<arm64|x64>.tar.gz, SHA256SUMS
```

`package.sh` packs `bin/nibbler`, the scripts and `INSTALL.txt` of `installer/cascade/linux/`, the licenses, `package.json` and
`SHA256SUMS`; no model file. It refuses a program that needs a library other than glibc's, `libcurl.so.4` and
`libcuda.so.1`, holds a private string, or does not end with exit code 0 on SIGTERM. The Arm package is made for
the N1X's and the GB10's cores; `NIBBLER_CMAKE_ARGS=-DNIBBLER_MCPU=<cores>` when another machine builds it.

## Where Linux differs in the code

Platform code is a pair, `#ifdef _WIN32` with the Windows text unchanged and `#else` with Linux calls, or a file
`<name>_linux.cpp`; `src/sys/linux.h` holds the small system calls the parts share.

- **Loading.** The checkpoint's files are mapped as under Windows, but each part is read in whole blocks, at most four at a
  time, before the threads go through it: 20 threads that meet the pages one by one spent more time in the kernel than on
  the work (a load right after WSL's start took 24 s, now 10 s; 2026-12-25).
- **Sleeping threads** wait on a futex where Windows has `WaitOnAddress`.
- **The memory figures** come from CUDA and `/proc/meminfo`. On a DGX Spark, whose GPU and programs share one memory, the start
  counts the page cache as free, since the kernel gives it back.
