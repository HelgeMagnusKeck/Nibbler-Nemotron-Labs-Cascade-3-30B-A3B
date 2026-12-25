# Contributing to Nibbler-Cascade

Thank you for wanting to help. Nibbler-Cascade does one thing: it runs NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B from
its NVFP4 checkpoint as fast as two laptops allow:

- **RTX Spark N1X:** a Blackwell GPU (`sm_121a`, 48 SMs) and 20 Arm cores on 128 GB of shared LPDDR5X, Windows 11 on Arm.
  The whole model is on the GPU, so bytes read from memory decide the speed.
- **RTX 4070 laptop** (a Razer Blade 15): an RTX 4070 Laptop GPU (Ada, `sm_89`, 8 GB, PCIe 4.0 x8), an Intel i7-13800H
  (6 P-cores + 8 E-cores, AVX2 + AVX-VNNI) and 64 GB DDR5-5200, Windows 11 x64. The model does not fit in the GPU, so the
  GPU, the cores and the PCIe link share the work.

Most of these rules follow from that.

## Before you start

- **Bug fixes:** open a pull request straight away, or an issue first if you are not sure it is a bug.
- **Anything bigger** (a speedup, a feature, a new option): open an issue first and say what you want to change and
  how you will measure it. Many ideas have already been measured, and some were dropped
  ([BENCHMARKS.md](BENCHMARKS.md)). Agreeing on the approach first saves you work.
- **Questions:** open an issue.

## Upstream

This fork sits on top of upstream [Nibbler](https://github.com/HelgeMagnusKeck/Nibbler)'s master and is updated from
it. The HTTP server, the chat APIs, JSON and the network code are Nibbler's. A fix there that is not about
Cascade-3 is best sent to Nibbler, so that both get it. The engine (`src/nh`), the tokenizer and chat format for
Cascade-3, and the kernels belong to this fork.

## What fits Nibbler-Cascade

- **One model, two machines, one source.** `build.cmd` builds for the machine it runs on: `sm_121a` with MSVC Arm64, or
  `sm_89` with MSVC x64 and `/arch:AVX2`; CUDA 13.5 and Windows on both. The choice is made when it is compiled
  (`src/nh/machine.h`). No fallbacks for other machines, no "if the CPU / GPU supports" branches.
- **Our own C++ and CUDA.** No Python in the server (Python is fine in `tools/` and `tests/`). Code by others is
  allowed only where its license lets the fork stay MIT and a measurement shows it pays for itself. Every such
  library is listed in [third_party/README.md](third_party/README.md). No CUDA library DLLs.
- **Other engines are read, never copied.** llama.cpp, Magnitude, other engines and the transformers model code may
  show how something works: describe it in your own words and write your own code.
- **One copy of every weight** in memory. An expert that the GPU holds for good is not also kept in system memory.

## What a pull request needs

1. **One change.** A speedup and a refactor are two pull requests.
2. **Numbers for every speed claim**, measured on one of the two laptops or one with the same GPU and CPU. Name the
   machine, its power mode, the driver, the commit before and after, and the command or tool: `tools/cbench.py` for the
   server, `nh-run` for the engine alone, a `lab/hw` program for one kernel. Both laptops get slower as they heat up (the
   RTX 4070's reads by 7-15 % over a session), so compare the two builds in alternating runs in one session (A B B A, or
   A B B A A B). A difference smaller than the drift between pairs is no difference. A speedup without numbers is not
   merged. Say what the change does on the other machine, or that you could not try it there.
3. **The output stays the same**, shown by the tests in `tests/` for the parts you touched. Where a change moves the
   logits, give the KL divergence: against the build before (teacher-forced, `nh-run --force`) and, for a new number
   format, against the BF16 model (`tools/ref`). On the RTX 4070 laptop a prompt is not computed bit for bit the same
   twice unless the cores' share is fixed (`NIBBLER_STREAM_FRAC`, `--stream-frac`), and the adaptive hot set moves
   experts between the GPU and the cores (`--no-adapt` for comparisons).
4. **Tests stay short:** a test is a program that prints what it checked and exits 0 or 1, in about a minute at most.
   New behaviour gets a test. Programs that open a CUDA context run through `pwsh -File tools\gpu.ps1`.
5. **Docs:** update the README of the component you changed, and [BENCHMARKS.md](BENCHMARKS.md) when numbers change.
6. **Nothing private or large:** no model files, no binaries, no paths or names from your machine.

## Code

- Host code C++23, CUDA code C++20. Warnings are errors (`/W4 /WX`).
- Namespace `fp4`. No exceptions across component borders, no RTTI, no iostreams in the server.
- Fast by construction: know what every hot loop costs, and allocate nothing in a hot path. A trick without a
  measurement is not kept.
- Comments say why, not what. Every file starts with two or three lines on what it is for.
- A component is a folder under `src/` with a `CMakeLists.txt` that only defines its targets; the root sets the flags.

## License and sign-off

Nibbler-Cascade is MIT-licensed, and so is your contribution. Sign off each commit to confirm the
[Developer Certificate of Origin](https://developercertificate.org/), that you have the right to contribute the code
under this license:

```
git commit -s
```

This adds a `Signed-off-by: Your Name <your address>` line. A GitHub noreply address is fine.

Code written with an AI assistant is welcome, as long as you have read it, tested it and stand behind it like your own.

## Security

Please don't describe a security problem in a public issue. Open an issue that asks for a private contact, without
details, and the owner will get back to you.
