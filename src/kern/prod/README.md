# prod - the canonical matrix product (design A1: K0 BF16, K3 NVFP4)

`y[i][0..M-1] = W x[i]` for 1..32 activation rows, W in BF16 as shipped (K0) or NVFP4 in fragment order (K3).
Every other kernel family that multiplies by a weight matrix uses this product: directly through `prod()`, or as
a device building block (`prod_core.cuh`, as `src/kern/moe` does) when it needs its own row mapping or epilogue.
Row i of the result has the same bits whatever n is and whatever the other rows are (design A1, A4).

Files: `prod.h` (host interface), `prod.cu` (the dense launches), `prod_core.cuh` (decode device loop and policy
API), `tile_core.cuh` (many-row tensor-core tiles), `rows_core.cuh` (the staged NVFP4 rows kernel of 9..128 rows
with a pluggable epilogue: src/kern/draft "Many-row products" uses it as `draft_prod_rows`, src/kern/head for the
approximate head's screen with its chunk maxima; moved here from draft/rows.cu on 2026-12-22, lever 18),
`ptx.cuh` (mma, conversions, PDL, loads), `layout.cpp` (host reference of the NVFP4 fragment order).

## Interface (`prod.h`)

```cpp
ProdMatrix m{WFmt::nvfp4, M, K, prod_chains(WFmt::nvfp4, M, K), codes_f, scales_f, weight_scale_2};
prod(m, XFmt::f32, x, ldx, y, ldy, ncap, n_live, stream);     // pdl = true by default
```

- `x`: f32 rows (rounded once, RN, to bf16 for K0 or f16 for K3 at the mma input) or `XFmt::x16`: rows already
  rounded to that 16-bit type. Both give the same bits for the same values. Rows 16-byte aligned, `ldx % 8 == 0`.
- `n = ncap`, or `min(ncap, *n_live)` when `n_live` is given; it is read on the device after the PDL wait, so one
  captured graph per bucket `ncap` serves every live row count (design F3). Rows n..ncap-1 of y are not written.
- `ProdLaunch` (groups per CTA, grid cap, steps per load) changes speed only, never a bit. Leave it `{}`.
- Allocates nothing; graph-capturable; one kernel launch.

## Many rows: `prod_rows` (prompt chunks, design A16)

```cpp
prod_rows(m, XFmt::x16, x16, ldx, y, ldy, ncap, n_live, stream);   // any ncap >= 1; f32 rows need x16_scratch
prod_round_rows(m.fmt, x, ldx, x16, ldx16, K, ncap, n_live, stream); // f32 -> bf16 (K0) / f16 (K3), RN, once
```

Up to 32 rows `prod_rows` is `prod()`. Above, persistent tensor-core tiles (`tile_core.cuh`, K3T/K0T: NVFP4 decoded
to f16 in registers, f16/bf16 mma.m16n8k16, f32 accumulate) whose every value has the bits of `prod()` for that row
alone: the same K-plan chains, ascending k16 steps per chain with the same k-slot permutation, the pairwise chain
tree as a binary-counter stack in registers, weight_scale_2 after the tree. Columns are independent, so tile shape,
row grouping and n never change a bit. Operands go global -> shared by cp.async (4 stages, XOR swizzle); NVFP4 scale
blocks in a 2-slot ring loaded once per 4 steps. CTAs are persistent (grid 48, the pipeline runs across jobs),
jobs in groups of m-tiles covering about 6 MB of weights so CTAs in flight share activations in L2.
`tilecore::gemm<Cfg, Policy>` is the building block for other families (moe uses it with its own row mapping and
epilogues); a policy with `ncols(job)` skips n8 tiles without rows (experts), dense ones leave it out.
`ProdTileLaunch{shape}`: 1 = 64 x 128 (2 x 4 warps), 2 = 128 x 64, 3 = 128 x 128 (2 x 4 warps of 64 x 32, 3
stages). Default (0): shape 3 for BF16 with at most 4 chains, M >= 4,096 and ncap >= 1,024, else shape 1 (shape 3
spills with 8 chains and has too few CTAs for small M or N). K1 (mxf4nvf4, 4x the mma rate, about 480 vs 124
TFLOPS peak) is not used: design A5 allows K1 only where decode uses it, and decode is A16.

Tile interface, M7 extensions (all compatible: existing Cfg and policies compile unchanged; the comments at the top
of `tile_core.cuh` are the reference):
- `Cfg<FMT, C, WM, WN, MI, NI, ST, MINB = 1, C2 = C, U = 1>`: C2 = chain count of the policy's `alt` jobs, so one
  persistent kernel can run two matrices with different K-plans (moe: expert gate+up C = 4, down C2 = 2). U = K
  steps per barrier (1 or 2; with 2 every chain has an even number of steps, the loads run ST - 2 steps ahead).
  Any warp count that is a multiple of 32 threads; the loader guards rows. Every job needs at least ST K steps (the
  2-slot prep ring is rewritten one phase after the job before it began loading).
- Optional policy hooks (detected with `requires`): `alt(job)`, `ksteps(job)` (per-job K), `wait(job)` (all threads
  at the same point before the job's first loads, so it may use `__syncthreads()`), `finish(job)` (one thread, after
  the barrier that follows every thread's stores of the job: at the start of the CTA's next job; a release there is
  cumulative, so no fence and no extra barrier per job), and the
  hoisted epilogue `epilogue(job)` -> E, `column(E, col)` -> V, `store(E, V, m16, col, r, a, b)` instead of
  `store(job, ...)` (loads per job and per column once, not per value).
- `tilecore::opt_in<G, P>()` (shared-memory attribute, once) and `resident_per_sm<G, P>(per)` (occupancy after the
  opt-in): a kernel whose jobs wait on other jobs must launch at most `48 * per` CTAs, all resident.
- BF16 weight tiles: each thread copies its own two 16-byte chunks (rows g and g + 8) by cp.async and permutes
  them in place after the wait, so the fragment of a k16 step is one 16-byte shared load (no ldmatrix, same bits).
- The copy plan is fixed per thread (2026-12-09, branch pr-moe): each thread's shared offsets are computed once, its
  global sources once per job (when the job's first step is loaded) and advanced by a constant stride per step, so
  a step's loads are an add and a cp.async each, back to back (no per-step division or branch; ptxas pads each run
  of cp.async with 3 dummy `@!PT LDS`). NVFP4 codes are decoded with `cvt.rn.f16x2.e2m1x2` on the bytes of a
  `mov.b32 {b0, b1, b2, b3}` (F2FP selects the byte, no shifts). Only the first warps write a job's prep. A policy
  with one K-plan runs its chains unrolled (tree step at compile time); with `alt` one loop serves both K-plans
  and the tree step is chosen at run time (the step's code exists once: the fused expert kernel went from about
  4,730 to 2,000 SASS instructions).
Another weight format plugs in as a new FMT branch of the loader and of `compute()` (decode to 16-bit fragments in
the A1 k-slot order); the job loop, the chain tree, the hooks and the epilogues do not depend on the format.

Tests (`kern_prod_tests rows [n]`, in `all` with n = 1,024): 8 real BF16 matrices, 2 NVFP4 experts, a synthetic
NVFP4 512x8192: n = 33, 100, nmax, shapes 1-3, f32 rows through `prod_round_rows`, `n_live` in a PDL graph,
8 runs each: every value bit-identical to `prod()` at ncap 32. Speed (`kern_prod_tests tiles [N,..] [shape]`,
median of 10 calls, TFLOPS = 2 M K N / time) at N = 4,096: GDN in 12352x2048 60-64 (shape 3: 69), GDN/QSA out
2048x4096 58-62, QSA q 8192x2048 57 (shape 3: 68), index qk 640x2048 51, k/v 512x2048 49-50, shared gate+up 53-55, shared down 2048x512 43-44,
router 55, NVFP4 expert gate+up 56-58, expert down 44 (f16 mma peak about 110 at 2.2 GHz). At N = 1,024 about
10-25 % lower; below 256 rows the weights' read bounds them (use them only for chunks).

Copy plan and loop rewrite (2026-12-09, branch pr-moe; ncu with the clock it reports, cycles = duration x clock,
because wall-time TFLOPS here move by up to 5 % with the GPU clock, 2.14-2.25 GHz): BF16 GDN in, shape 1, 628 ->
617 k cycles (4.37 -> 4.49 instructions per mma: fewer address instructions, more loop bookkeeping); K8 shape 3
1,829 -> 1,825 k cycles (same); the fused NVFP4 expert kernel of moe 9.70 -> 8.72 M cycles (15.2 -> 11.7
instructions per mma, see `src/kern/moe/README.md`). `kern_prod_tests tiles 4096` (3 rounds interleaved): BF16
within noise of before, NVFP4 expert gate+up 53 -> 54.5 TFLOPS. Tried and not kept: the runtime tree step also for
one K-plan (BF16 641 k cycles, 4.66 instructions per mma); the cp.async source size as a 32-bit register instead of
a bool (more instructions: GDN 4.49 -> 5.19 per mma, experts 11.7 -> 12.3); a 3-slot prep ring (the 64 x 128 BF16
tile then needs more than the 99 KB of shared memory a block may have); per-stage mbarriers instead of the CTA
barrier, with every thread loading or with a producer warp (slower for the NVFP4 experts, `src/kern/moe/README.md`;
the producer-warp code is on the local branch pr-moe-pipe).

### Row gate (2026-12-09, branch pr-gdnov)

`prod_rows_gated` (BF16) and `prod8_rows(..., gate)` (K8 tiles) run a many-row product behind the kernel before it,
on the SMs that kernel leaves free, instead of after it: the GDN out_proj behind `gdn::chunk` (32 CTAs on 32 of the
48 SMs; src/kern/gdn README "Out product behind the scan"). `RowGate{done, nwords, exits}` (prod.h):
- The writer (`gdn::Layer::done`) stores, with release, the absolute end row of what each of its CTAs has finished
  into `done[i]` (monotone in one launch; `kRowsDone` = 0x40000000 at its end, also for idle CTAs).
- The gated product launches one CTA per tile (not 48 persistent CTAs: those take fixed jobs spread over all rows,
  and the 32 of them that find no free SM would hold 2/3 of the work until the writer ends), jobs ordered
  activation-row block first, so the CTAs the hardware places first take the first rows. The policy's `jobs()`
  (`tilecore::Gate::wait`) replaces the PDL wait: warp 0 polls the words with `ld.acquire.gpu` until their minimum
  covers the CTA's rows, a barrier passes the order on, then `n_live` is read (only after the acquire: the writer
  published after its own PDL wait, so everything before it is visible).
- At its end each CTA adds 1 to `exits` (acq_rel); the last one executes `griddepcontrol.wait` (so the product's grid
  completes only after the writer: the PDL chain stays transitive, and the writer's last stores are done) and
  zeroes `done` and `exits` for the next launch. Without PDL the writer has finished and nothing waits.
- No deadlock: the product's CTAs wait only for the writer's, and the product launches only once every CTA of the
  writer has executed `griddepcontrol.launch_dependents` (the writer triggers at its start), so all of them are
  resident; a waiting CTA holds its own SM, never one the writer needs.
- The tile hook: a policy with `gate_exit()` (tile_core.cuh) skips the PDL wait at the start and calls it at the end
  (also when it has no job). Same Cfg, same mma sequence: the bits of `prod_rows` / `prod8_rows`.
- Tests: `kern_prod_tests rows` (BF16 matrices) and `k8_tests check` (shapes 1 and 3): a writer kernel
  (`kt::gate_writer_kernel`, 32 CTAs, 8 rows at a time, 3 us apart) copies the rows into a NaN-filled buffer and
  publishes them; the gated product behind it, twice in a PDL graph and once in stream order, all rows and part of
  them (`n_live`): every value equal to the 32-row products, rows beyond n untouched, the words zero again.

### The staged rows kernel with 4 of 8 chains per CTA (`rows_core.cuh`, lever 18b, 2026-12-22, branch pr-l18b)

`rows_core.cuh` had two forms: one K-chain per CTA (grid = tile groups x C; each CTA writes its chain's partial sums
to global memory, counts on the group's counter, and the last of the C adds them in prod_core's pairwise tree), and
all chains of a tile in one warp (lever 18, 2- and 4-chain matrices). A third sits between them: with template TC
(0 < TC < C) a CTA runs TC consecutive chains of its 8 tiles one after the other, adds their sums in the lower levels
of the tree in registers, and C / TC CTAs per group write partial sums; the last adds those in the upper levels. The
adds are the tree's own, in its order, so every value keeps prod()'s bits. `partial()` launches it with TC = 4 for
an 8-chain matrix at 33..64 rows (stages of 2 K steps x 4, as the all-chains form); the drafter takes it for o and
q|k|v (src/kern/draft "The hot screen, o, q|k|v and kp at 33-64 rows").

`kern_draft_tests rowspeed` (us, L2-resident weights, graph of 8 calls; prod_rows / one chain / 4 chains per CTA):
o 2048x2048 at 48 / 56 / 64 rows 24.0 / 18.3 / 17.0, 24.2 / 20.0 / 19.9, 24.5 / 23.5 / 21.1; q|k|v 2560x2048 24.4 /
20.9 / 18.5, 24.6 / 23.2 / 19.9, 24.8 / 25.8 / 22.4. The others lose with it: kp 512x2048 (4 tile groups: 8 CTAs in
all) 9.0 / 15.0 at 48 rows and 11.2 / 18.4 at 64, down 2048x6144 39.7 / 45.7 at 64, fc 2048x10240 56.3 / 74.4.
2 chains per CTA, and 4 with the one-chain form's stages (3 of 2 steps), were slower than 4 with 4 stages on o and
q|k|v (an earlier run: q|k|v 26.3 / 22.9 and o 24.2 / 21.2 us at 64 rows for 2 / 4 chains). Not kept.

**Clusters (dropped).** The same reduction through distributed shared memory: the C chain CTAs of a group as a
cluster, each puts its chain's sums into its own shared memory, a cluster barrier, then CTA c adds tile c of the group
over the C CTAs' shared memory (`mapa` + `ld.shared::cluster`) in the same tree. Bit-exact, but slower everywhere:
rowspeed at 64 rows o 41.2 against 23.2 us, q|k|v 51.7 / 26.1, down 57.7 / 39.3, kp 14.2 / 11.1; in the 8-slot round
o 45 against 28 us per layer, down 70-73 / 54-58, kp 18-19 / 14.4. Occupancy was not the cause (a probe placed 12
clusters of 8 at 2 CTAs per SM, all 96 CTAs at once). Not pinned down; a guess: every CTA of a cluster waits at the
barrier for the slowest of the 8, where the counter lets 7 of them leave early. The patch is not kept.

## K-plan (the only thing besides the weights that decides the bits)

K is cut into `chains` C equal runs of 64-value steps. Warp c of a tile's group sums steps `c S .. c S + S - 1`
(`S = K / 64 / C`) in ascending k inside the mma accumulator (`mma.m16n8k16`, f32, which truncates); the C partial
sums meet in a fixed pairwise tree `((c0 + c1) + (c2 + c3)) + ...` in shared memory inside one CTA. There is no
split across CTAs. NVFP4 multiplies the finished f32 sum once by `weight_scale_2`.

`prod_chains(fmt, M, K, per_call)`: the smallest C in {1, 2, 4, 8} with `tiles * C >= 2048` (tiles = M / 16 times
`per_call`, the number of such matrices one launch reads: 8 for the routed experts of a decode row), limited so
that each chain has at least 2 steps (BF16) or a multiple of 4 steps (NVFP4). Choose it once per matrix at load
and never change it with n. Examples: 8192x2048 BF16 4, 256x2048 8, lm_head 1; routed expert gate+up 4, down 2.

All device code of every family is compiled with `--fmad=false` (set per target; the root CMakeLists does not):
otherwise two kernels could contract the same expression differently.

## Layouts

- BF16: `[M][K]` row-major as shipped, 16-byte aligned.
- NVFP4 fragment order (design F1), produced at load by the permutation `prod_nvfp4_layout()` describes (the loader's
  GPU permutation must give the same bytes; `layout.cpp` is the reference):
  - codes: tile `T` (16 rows), step `s` (64 values), lane `l = 4 g + t`: 16 bytes at `((T K/64 + s) 32 + l) 16`
    holding {a0, a1, a2, a3}: a0 = row g code bytes `32 s + 4 t .. + 3`, a1 = row g + 8 the same bytes,
    a2 = row g bytes `32 s + 16 + 4 t .. + 3`, a3 = row g + 8 the same (one 16-byte load per lane and step).
  - scales: `((T K/256 + q) 16 + e) 16` with `e = 2 g + lo`; for the 4 steps `s = 4 q + j` the word j holds the
    E4M3 scales {row g block 4s+lo, row g block 4s+lo+2, row g+8 block 4s+lo, row g+8 block 4s+lo+2}.
  - `M % 16 == 0`, `K % 256 == 0`.

### Scale codes (sc5, `sc5.h`, `sc5.cu`; docs/LEVERS.md 66, 2026-12-22, branch pr-l66)

The NVFP4 scales of one row rarely use more than 32 neighbouring E4M3 codes (all positive, no zeros, and a row's
blocks are close in size). sc5 stores each 16-row tile's K3 scale bytes as a base byte per row plus a 5-bit offset
per scale. The decoded byte is the stored byte, so every product keeps its bits. Per tile (`K % 512 == 0`):

- `+0`: header, a u16 per lane group g: base of row g, base of row g + 8.
- `+16 + 128 q`: the low 4 bits of the offsets of quad q (steps 4q..4q+3). Entry e = 2 g + lo, 8 bytes at `8 e`;
  each byte holds an offset of the K3 step word, the low nibble the even step.
- `+16 + 128 Q + 64 o`: bit 4 of the offsets of oct o (steps 8o..8o+7), 4 bytes per entry.
- A tile in which any row spans more than 31 codes is escaped: all 8 header words are `0x8000 | idx`, and its K3
  bytes sit unchanged in a side table at `ovf + idx K`.

That is 1,296 bytes per 2048-column tile instead of 2,048 (336 instead of 512 at K = 512). A lane gets its K3 word
back with one byte permute and eight integer operations (`sc5::expand`). `sc5_encode` codes a matrix on the GPU at load
(row bases, a scan for the escape indices, the codes). `sc5_verify` decodes every word with the kernels' own device
functions, in both the register form and the shared-memory form, and counts the words that differ.

Why 5 bits with escapes. A count over every expert row of all 40 layers of both checkpoints (script not kept) gave:
- No flat width is exact on both. NVIDIA's served checkpoint has 2 gate+up tiles that need 7 bits. RadixArk's codes go
  down to 1, so its rows span up to 125.
- At 5 bits, 3.34 % of the gate+up tiles and 0.30 % of the down tiles escape (NVIDIA). RadixArk: 4.30 % and 0.35 %.
- 4 bits do not fit 82-84 % of the gate and up rows. Bases per quad instead of per row would cut the escapes to about
  a tenth, but they cost 128 bytes per 2048-column tile. The escapes cost 68 bytes per tile on average.

Only the routed experts use the codes (src/kern/moe README "Scale codes"). Every kernel family that reads them has an
sc5 form: `prodcore::run` (`policy_sc5`), the decode `a8::dec_kernel`, and the prompt tiles of `tile_core` and
`a8::expert_kernel` (copied coded into their ring slots, then expanded in place before the barrier that publishes
them).

## PDL

Every kernel triggers its dependents at the start. With static weights (`kStaticWeights`) it issues its first two
units of weight loads, then `griddepcontrol.wait`, then reads `n_live` and x and writes y. Kernels whose weights
depend on the previous kernel (MoE experts) wait first. The start is measured best (lever 59, 2026-12-22, src/engine
README "PDL trigger placement"): triggering after the wait costs a decode round up to 0.9 % for the K8 products
(0.6 % at 1 x 4) and 0.1-0.4 % for the NVFP4 ones, no trigger 0.3-1.7 %.

### L2 prefetch before the PDL wait (2026-12-21, branch pr-lv5, lever 5): dropped

Tried: besides the two register units, each warp of `prodcore::run` and `k8core::run` issued
`cp.async.bulk.prefetch.L2` for the rest of its K-chain of its first tile (NVFP4: codes and their scales from lane 0
and 1; BF16: one prefetch per tile row; K8: one per chain) and of its next tiles, up to a byte budget per warp, before
`griddepcontrol.wait`. Only the decode products (`prod()`, `prod8()`, `prod8a8()`, `prod8g()`; not the 32-row slices of
the `*_rows` calls), the budget from `NIBBLER_PREFETCH` (read once) so one binary ran both legs. This is the form the
Mistral fork kept (its README "CTA placement under PDL", -0.06 to -0.15 ms per step there). Same bits by
construction (no arithmetic changed); `kern_prod_tests all` passed with it on, `batch_probe same` PASS.

Measured (same binary, `NIBBLER_PREFETCH=0` against the budget, each lock one A and one B leg, A B then B A;
`batch_probe rounds 9 slots=1,8`, median ms of a decode round, served set, NVIDIA checkpoint):

| budget per warp | 1 x 1 | 1 x 8 | 8 x 1 | 8 x 4 | all 13 shapes (sum) | with the drafter block |
|---|---|---|---|---|---|---|
| 32 KB (the fork's) | 17.66 -> 17.88 | 24.76 -> 25.40 | 30.27 -> 30.68 | 41.62 -> 41.75 | +1.37 % | +1.50 % |
| 8 KB | 19.11 -> 18.83 | 27.28 -> 27.03 | 32.38 -> 32.44 | 46.38 -> 46.38 | -0.01 % | -0.10 % |

(The 8 KB pair ran in a slower, warmer stretch of the session; its two A legs differ by up to 3 % on a shape.) At 32 KB all
13 shapes are slower on the mean of the two pairs (+0.3 to +2.6 %); at 8 KB they scatter around zero. The plain chain
of products (`kern_prod_tests speed`, A B B A, 32 KB; a first form that also prefetched the first unit's scales again)
points the same way: with the prefetch on, small and medium matrices lose read rate, NVFP4 512x2048 at one row 102 / 101 -> 83 / 83 % of the raw read, NVFP4 2048x512 100 / 98 -> 81 / 82 %, BF16
2048x4096 at 8 rows 92 / 91 -> 78 / 81 %, BF16 256x8192 81 -> 75 %; the large ones lose 1-5 %. The likely reason: the products
already stream their first units before the wait, and the kernel before them is mostly still reading weights itself
(hc, GDN, the other products), so DRAM is not idle during the wait; the prefetch only reorders the same bytes and adds
requests. `batch_probe same` (1,536 tokens, 32 KB) agreed: in one adjacent B / A pair 170.3 / 170.3 against
167.6 / 171.5 tok/s at one request (two runs each), 539.2 against 542.6 at eight. Code not kept. Not repeated
here: (b) of docs/research/decode-kernel-techniques.md item 4 (a latency-bound kernel prefetching the next product's
weights) was measured as lever 60 on 2026-12-22 and does not pay either: what the product saves, the hc read beside the
prefetch loses (src/engine README "Warm stream: does not pay", lab/warm).

## Device building block (`prod_core.cuh`)

`run<FMT, NT, G, XT>(policy, K, C, smem)` is the loop; a policy says where tiles, rows and results are:
`kStaticWeights`, `ready()` (after the wait), `items()`, `tile(item)` (`tile_bf16`, `tile_nvfp4`, or a
`TileRef{w, s, rows}` with fewer than 16 rows), `ncols(item)`, `xrow(item, col)` (nullptr = no row), and
`store(item, col, r, v_r, v_r8)` with the raw f32 sums of tile rows r and r + 8. The epilogue may do anything
per value (scale, activation, combine), so long as it is a function of the value and the row. CTA = C x R warps;
`smem_bytes(NT, C, C R)` dynamic shared memory; `launch()` launches with the PDL attribute.

`run<FMT, NT, G, XT, RB>` (and `k8core::run<NT, G, XT, RB>`): RB, the most groups a CTA of the kernel has, picks the
chain-sum barrier (`group_bar`). With the default RB = 8 the barrier id 1 + group is in a register, and ptxas then
reserves all 16 named barriers of the SM for the kernel (`EIATTR_NUM_BARRIERS 16` in `cuobjdump -elf`): one CTA per
SM however small it is. RB < 8 uses the constant ids 1..RB (`ptx::bar_sync_c`), RB + 1 barriers, so several CTAs fit
(the MoE decode's routed and shared-down kernels: 2 per SM, then bounded by their 95-128 registers). RB = 0: a
kernel launched only with C = 1 has no chain sum and reserves no barrier. The bits do not depend on RB.

### Barriers (branch dense-bar, 2026-12-08)

The SM has 24 named barriers for its resident CTAs (occupancy API on this GPU, kernels with constant ids 1..N, 64-256
threads): 1 or 2 barriers allow 12-24 CTAs, 3 8, 4 6, 5-6 4, 7-8 3, 9-12 2, 16 (a register id) 1. The dense kernels
of `prod.cu` (`dense_kernel`, 32 variants) and `k8.cu` (`dense8_kernel`, 24) had the register id, so one CTA per SM.
They now take RB from the launch (`rb_for(chains, groups, one_per_sm)`, dispatched by `with_rb`): 0 for C = 1, else
the groups rounded up to 1, 2 or 4 (`cuobjdump -elf`: 0, 2, 3 or 5 barriers), or RB = 8 (16 barriers, one CTA per
SM) when `ProdLaunch::sm` / `Prod8Launch::sm` is 1. With constant ids registers and threads decide: K8 at G = 2
(80-136 registers, 256 threads) 2 CTAs per SM (1 for f32 rows at NT = 4, 136 registers), BF16 at 4 warps (79-128
registers) 4, NVFP4 at G = 4 3-4.

More CTAs per SM is not always faster. `kern_prod_tests occ` and `k8_tests occ` (each candidate against one CTA per
SM, 5 interleaved rounds, medians; f32 rows below 16, 16-bit rows from 16, as the engine):

| Matrix (C) | N = 1 | N = 8 | N = 16 | N = 32 |
| --- | ---: | ---: | ---: | ---: |
| BF16 8192x2048 (4), several CTAs | -12 % | -13 % | -8 % | -1 %, g1 +1 % |
| BF16 2048x4096 (8) | -12 % | -14 % | -12 % | +2 % |
| BF16 2048x2048 (8) | -4 % | -3 % | -6 % | 0 % |
| BF16 640x2048 (8) | +6 % | +9 % | +15 % | 0 % |
| BF16 512x2048 (8) | +3 % | +13 % | +10 % | -1 % |
| BF16 2048x512 (4) | +10 % | +14 % | +1 % | g1 +17 % |
| NVFP4 8192x2048 (4) | +6 % | +2 % | -1 % | g1 +10 % |
| NVFP4 2048x10240 (8) | -3 % | +4 % | -2 % | +6 % |
| NVFP4 1024x2048 (8) | +46 % | +56 % | +60 % | +78 % |
| NVFP4 2048x512 (2) | +96 % | +92 % | g1 +17 % | g1 +16 % |
| K8 GDN in_proj fused 12352x2048 (2) | -1 % | -1 % | +1 % | g1 +14 % |
| K8 in_proj_qkv 8192x2048 (2) | -1 % | -3 % | -6 % | g1 +3 % |
| K8 out_proj / o_proj 2048x4096 (2) | -1 to -3 % | 0 % | -7 % | g1 +11-13 % |
| K8 k_proj 512x2048 (8) | +35 % | +33 % | +16 % | +9 % |

(g1: one group per CTA; ranges between the two equal shapes. Noise about 2 %.) Large BF16 and K8 matrices read
fastest from one CTA per SM up to 16-24 rows; small ones and NVFP4 (more decode work per byte) gain from several.
In the engine's round (nsys, `batch_probe same 8`) the products overlap their neighbours through PDL, and that
moves the balance: there the 2048x4096 K8 matrices at 32 rows took 35 us per call with one CTA per SM, 53 us with
one group per CTA and 51 us with two, although alone they gain 11-13 %; the GDN in_proj (12352 rows) went 120 ->
113 us with one group per CTA, q_proj (8192 rows) 82-91 -> 84-86 us (within the drift). At one request the small products after
q_proj (k_proj, v, the index key) now start beside it and take their bytes from it (q_proj 64 -> 78 us, the three
small ones 6 -> 3 us per call): the sum per round did not change. The defaults (`prod_default_launch`,
`prod8_default_launch`): BF16 above 4 MiB one CTA per SM, all other BF16 and NVFP4 several, above 16 rows with one
group per CTA; K8 above 4 MiB one CTA per SM, except above 24 rows for 8,192 rows and more (one group per CTA,
several CTAs); small K8 always several. The engine's window buckets are 1, 2, 4, 8, 16 and 32 rows, so the large
K8 matrices change only in the 32-row bucket (4 and more at once).
`gdn::scan_kernel` (src/kern/gdn) still has register ids, but 384 threads x 127-168 registers fill the SM's register
file: one CTA per SM either way. hc, head and head2 kernels use at most one barrier.

## Tests (`tests/kern/prod`, `kern_prod_tests [all|speed|speed16|chain|sweep|rows|tiles|staged|occ ...]`)

- 16 matrices (15 real ones from layers 0, 9, 20 incl. NVFP4 experts and a fused gate+up, 1 synthetic): every
  output against a CPU double sum, max error 3.3e-7 of sum|p| (bound `2 (K/16 + 8 + C) 2^-24` of sum|p|).
- Bit identity of every row against the row alone: n = 1, 2, 3, 4, 5, 8, 11, 16, 32, permuted rows, x16 rows, all
  launch shapes (9-54 per matrix), `n_live`: 0 differing values.
- A graph of 12 PDL products (BF16 and NVFP4 chained, n = 11) equals plain launches.

## Speed (graph of many calls with distinct weights; % of the raw read of the same bytes, ~286 GB/s)

| Matrix | N = 1 | N = 8 | N = 16 | N = 32 | N = 32, x16 rows |
| --- | --- | --- | --- | --- | --- |
| BF16 8192x2048 | 100 % | 99 % | 93 % | 85 % | 96 % |
| BF16 4096x2048 | 100 % | 98 % | 86 % | 70 % | |
| BF16 2048x512 | 99 % | 94 % | 82 % | 60 % | |
| BF16 256x2048 | 97 % | 97 % | 90 % | 61 % | |
| BF16 256x8192 | 82 % | 84 % | 72 % | 53 % | |
| BF16 8192x256 | 102 % | 100 % | 92 % | 72 % | |
| NVFP4 8192x2048 | 94-101 % | 93-98 % | 57-77 % | 46 % | 57 % |
| NVFP4 1024x2048 (one matrix) | 67-72 % | 59 % | 43 % | 25 % | |

(Ranges: different runs; other agents use the GPU too.) Findings:

- Up to 8 rows every large matrix reads at the memory ceiling. Above, the f32 activation rows (read from L2 by
  every tile) limit: 16-bit rows (`XFmt::x16`) bring BF16 8192x2048 at N = 32 from 85 % to 96 %. Producers of
  activations for windows above 8 rows should write a 16-bit copy.
- NVFP4 at 16-32 rows stays near 57 %: there the activation bytes per tile are about 7x the weight bytes.
- Small single matrices (one NVFP4 expert, 256x8192) have too few tiles to fill the GPU; in the MoE block the
  experts of a call are one launch, which fixes it there. A cross-CTA split with a fixed-order fix-up would help
  the remaining ones (not done).

## K8: int8 rows + f32 row scale (`k8.h`, `k8.cu`, `k8_core.cuh`; milestone M7, design A6)

New entry points next to K0/K3 (prod.cu unchanged; prod_core.cuh has the format constant `kInt8`, tile_core.cuh
its operand path since M9):

- `prod8_quantize(bf16, M, K, w8, scale)` - load time: scale = amax(row) / 127, q = round(v / s) clamped to +-127
  (a zero row has scale 0); codes stored excess-128 in fragment order (tile = 16 rows x 64 values = 1,024 bytes;
  lane 4g + t owns row g values 16t..16t+15, then row g + 8 the same values). `k8_bytes(M, K) = M K + 4 M`.
- `prod8(K8Matrix, xf, x, ldx, y, ldy, ncap, n_live, stream, pdl, row0, launch)` - 1..32 rows (windows, decode).
- `prod8_rows(..., w16, Prod8RowsLaunch{loop_rows, shape})` - prompt chunks: up to `loop_rows` (64) rows as 32-row
  `prod8` slices, above that the int8 tiles of tile_core.cuh (`Cfg<kInt8, ..>`) with a store that multiplies by the
  scale. `w16` is unused since M9 (may be nullptr; the engine passes nullptr and no longer allocates the 50 MB
  scratch); `prod8_expand` stays for tests. `shape` as `ProdTileLaunch` (0 = `prod8_default_shape`: 128 x 128 for
  M >= 2,048, at most 4 chains and >= 1,024 rows, else 64 x 128).
- The bits (A1): K0 on the expanded weights (q as bf16, exact) with the activations rounded to bf16 as in K0 (not
  f16 as A1's table says: then the prompt path reuses the BF16 tiles exactly and the rounding equals stage 1),
  chains `prod8_chains(M, K)` = the fewest of 2, 4, 8 with tiles x C >= 256, then x row scale after the sum. Every
  form (window, slices, int8 tiles, expansion + K0 tiles) gives the same bits.
- int8 tiles (M9, tile_core.cuh `kInt8`): one warp per m16 tile and K step copies the tile's 1,024 code bytes by
  cp.async in 16-byte pieces that make whole 32-byte sectors per warp instruction (lane l: pieces l and 32 + l), into
  the first half of each mma lane's 64-byte region of a stage laid out like the BF16 one (BM x 128 B); after the wait
  and a `__syncwarp`, lane l decodes mma lane l's 32 codes with `k8core::dec16` in place into its four A fragments
  (XOR-swizzled, conflict-free), so compute reads one 16-byte fragment per k16 step as K0 does. Same mma, chains and
  tree as K0: the bits of `prod8`. Measured on the way (k8_tests tiles, fused GDN in_proj 12352 x 2048, N = 4,096):
  expansion + K0 tiles 54 TFLOPS; int8 tiles with one lane's 32 bytes per thread (two 16-byte copies at a 32-byte
  stride: every sector read twice, L2 reads equal to BF16's) 61-62; whole-sector copies 66. Not kept (no gain
  beyond noise): an 8-instruction decode (bf16 `sub` of two masked words instead of dec4's 10), and decoding the next
  stage between the mma halves of the current one instead of before the barrier.
- `k8core::run` (`k8_core.cuh`) is the device loop (a copy of `prodcore::run` with the int8 load and an exact int8 ->
  bf16 decode) for other kernels that want K8 weights (the MoE shared expert's decode kernels use it).
- Other families use the int8 tiles through `tilecore::gemm` with `Cfg<kInt8, ..>` and their own policy (a `TileRef`
  of the tile's codes, `{w + m16 (K / 64) 1024, nullptr, 16}`; scale in the store): src/kern/moe's prompt shared
  expert (gate+up with the activation, down with the combine) since M9b, no expansion.

Tests: `tests/gate/k8_tests [check|speed|sweep|tiles [N ..]|tiles1 [N ..]]` on five real matrices (M9 added the
engine's fused GDN in_proj [a; b; qkv; z], 12352 x 2048, whose last 128-row tile is half empty): quantization ==
host (every byte), 1..32 rows == K0 x scale bit for bit (64-144 shapes per matrix), the many-row forms (slices,
int8 tiles in every shape, expansion + K0 tiles) and n_live in a graph: 0 differing values (27 cases per matrix). Error against the BF16 weights for random rows 1.9-2.6 % (per-row int8 on these weights:
median amax/rms 5-8, up to 41).

Speed (graph of PDL calls, 2026-12-08; % of the raw read of the K8 bytes):

| Matrix | K8 N = 1..8 | N = 16 | N = 32 | K8 N = 1 | K0 N = 1 |
| --- | --- | --- | --- | --- | --- |
| 8192x2048 (GDN in_proj part) | 99-100 % | 89 % | 66 % | 58.8 us | 118.7 us |
| 2048x4096 (GDN out_proj, QSA o_proj) | 97 % | 83 % | 53 % | 30.1 us | 61.6 us |
| 512x2048 (QSA k_proj) | 75 % | | | 4.9 us | 7.9 us |

Prompt chunks (`k8_tests tiles 4096`, 2026-12-08, TFLOPS = 2 M K N / t, median of 5 interleaved rounds, two runs):

| Matrix | stage 1 (K0, its own K-plan, default shape) | old K8 (expand + K0 64 x 128) | K8 int8 tiles 64 x 128 | 128 x 128 |
| --- | --- | --- | --- | --- |
| GDN in_proj fused 12352x2048 | 65.5 | 54.4 | 56-59 | 65.9 |
| in_proj_qkv 8192x2048 | 59.8 | 50.4 | 52-54 | 60.8 |
| GDN out_proj 2048x4096 | 55-57 | 49.5 | 52-55 | 61.5 |
| QSA k_proj 512x2048 | 55.4 | 46.2 | 52 | 44 |
| QSA o_proj 2048x4096 | 51.1 | 47.6 | 50-52 | 58.8 |

K8 now matches stage 1 on the GDN in_proj and beats it on out_proj and o_proj (stage 1 needs 8 chains there and
keeps 64 x 128 tiles; K8's 2 chains allow 128 x 128).

## W8A8: K8 weights x int8 activation rows (2026-12-09, branch pr-da8, stage-2 group `dense_a8`)

Decision: a small, budgeted quality loss for speed (the other engines on the DGX Spark run these projections 8 x 8
bit). The same K8 matrices (codes, row scales, fragment order unchanged) times int8 activation rows.

This section is the first form, one f32 scale per row ("D1"). It was removed on 2026-12-22 (`prod8a8*`, tile format
`kI8A8`, the A8 branch of `k8core::run`, `NIBBLER_A8_GROUP=row`, the shared expert's W8A8 `NIBBLER_A8_SHARED`, and
the test modes `k8_tests a8` / `a8check` / `a81`). `dense_a8` runs the group form below ("W8A8 groups"), which kept
D1's quantization kernels, tile shapes and gated path. What follows is the record of D1:

- `prod8a8_quantize(xf, x, ldx, K, q, ldq, xs, ncap, n_live)`: one warp per row, one pass (the row in registers,
  K / 256 uint4 per lane: K = 256 .. 4,096): bf16 values (f32 rows rounded to bf16 first, RN, so f32 and bf16 rows of
  the same values give the same codes), xs = amax / 127 (f32 division), a = clamp(rn(v / xs), +-127); a zero row has
  xs = 0 and codes 0. PDL: waits before it reads.
- `prod8a8_rows` (tiles, `tile_core.cuh` format `kI8A8`) and `prod8a8` (1..32 rows, `k8core::run` with XT = int8_t):
  `mma.sync.m16n8k32.s32.s8.s8.s32`, the codes flipped from excess-128 to two's complement in registers (one XOR per
  word, no decode in shared memory), int32 sums, store y = (float(sum) * scale[r]) * xs[n]. The sum is exact
  (|sum| < 2^31 for K <= 65,536), so k order, chains, the chain tree and the tile shape cannot change a bit: tiles,
  slices and the decode loop give the same values (rule A1 holds by construction).
- Tile layout: per K step (64 values) the tile's 1,024 code bytes as they are (unit u = mma lane u's 32 bytes, half h
  at 16 (h ^ ((u >> 2) & 1)): conflict-free 16-byte loads) and 64-byte int8 activation rows (no swizzle needed). Each
  lane uses the 16 bytes 16 t .. 16 t + 15 of the step on both sides; k32 step i takes words 2 i, 2 i + 1.
- Shapes (`Prod8RowsLaunch::shape`): 1 = 64 x 128 (6 stages), 2 = 128 x 64, 3 = 128 x 128 (4 stages), 4 = 128 x 128 with
  2 steps per barrier (6 stages), 5 = 128 x 128 (5 stages), 6 = 128 x 256, 7 = 256 x 128 (warps of 64 x 64, 3 stages).
  Default (`prod8a8_default_shape`): 4 from 1,024 rows and M >= 512, else 1.

Tests (`k8_tests a8 [N ..]`, `a8check`, `a81`): the quantization against the host (every code and scale), 7 tile
shapes x 100 rows against host int sums x scales bit for bit, the 1..32-row loop (n = 1..32, four launch shapes, f32
rows), 32-row slices and n_live (tiles and slices) equal to the tiles: all pass on the five matrices. Error against
the BF16 product on random rows with 1 % outliers (x8): 3.2-4.6 % rms (K8 alone 1.9-2.6 %); the real quality is
measured by the gate, not here.

Speed (`k8_tests a8 4096 8192`, TFLOPS-equivalent 2 M K N / t, median of 5 interleaved rounds; K8 = today's int8
tiles with bf16 mma, A8 = the int8 tiles alone, best = fastest shape, q+A8 = the quantization kernel in front of
shape 3):

| Matrix | N | K8 | A8 shape 4 | A8 best | A8 / K8 | quant | q+A8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GDN in_proj fused 12352x2048 | 4096 | 64.2 | 109.7 | 110.1 (s7) | 1.71 | 39 us | 102.7 |
| | 8192 | 66.2 | 113.1 | 115.4 (s7) | 1.71 | 208 us | 106.9 |
| in_proj_qkv 8192x2048 | 4096 | 64.3 | 107.2 | 107.4 (s6) | 1.67 | 39 us | 99.1 |
| | 8192 | 59.3 | 99.2 | 105.4 (s6) | 1.67 | 199 us | 92.3 |
| GDN out_proj 2048x4096 | 4096 | 65.3 | 119.6 | 119.6 (s4) | 1.83 | 208 us | 84.5 |
| | 8192 | 58.4 | 108.6 | 116.1 (s7) | 1.86 | 396 us | 78.9 |
| QSA k_proj 512x2048 | 4096 | 55.6 | 111.8 | 111.8 (s4) | 2.01 | 39 us | 39.7 |
| | 8192 | 52.9 | 85.7 | 86.3 (s6) | 1.62 | 200 us | 41.0 |
| QSA o_proj 2048x4096 | 4096 | 64.7 | 118.9 | 118.9 (s4) | 1.84 | 208 us | 83.9 |
| | 8192 | 59.3 | 111.8 | 118.2 (s7) | 1.89 | 396 us | 80.7 |

(First run, before the one-pass quantization and with every number 5-10 % lower in both columns: the two-pass
quantization cost 51 us / 263 us at 4,096 rows for K = 2,048 / 4,096.) The int8 tiles run at 1.6-2.0x the K8 tiles
(~110-120 TOPS; the int8 mma has twice the f16 rate, so about the same fraction of peak as K8 on f16 mma). What does not pay yet: the separate
quantization for K = 4,096 inputs (GDN r, QSA u): 33 MB bf16 read + 17 MB int8 written per 4,096 rows is DRAM-bound
(~240 GB/s) and eats about 40 % of the out_proj / o_proj gain; and k_proj alone (in the engine q, k, v share one
quantization of the attention read's rows). Shapes 6/7 (64 x 64 per warp) gain only at 8,192 rows; 2 steps per
barrier (shape 4) is the best single default.

Engine (`NIBBLER_STAGE2=...,dense_a8`, in kStageServe since int28, not in NIBBLER_STAGE=2): the K8 products of the
GDN in/out_proj and attention q/k/v/o (those whose own groups are on) run W8A8 in prompt chunks and in windows, one
quantization per input (the hc read's rows once for in_proj or q/k/v; r and u each before out_proj / o_proj).
The W8A8 GDN out_proj still runs behind the scan: `prod8a8_quantize_gated`, today `prod8g_quantize_gated` (16
persistent CTAs, 64-row blocks c, c + 16, ..) waits for the scan's words per block, quantizes it and publishes the
start row of its next block in its own words (40..55 of the layer's gate block; so min(words) >= end means every row
below end is done), and the gated A8 tiles wait for those; the quantization leaves the scan's gate as a gated product
does (the last CTA zeroes its words after the PDL wait), the tiles leave the quantization's. Tested in `k8_tests a8`,
today `a8gcheck` (writer -> gated quantization -> gated tiles, PDL graph and stream order, all rows and n_live: bits
equal, every word zero again).
The two variants measured below, the quantization after the whole scan (`NIBBLER_A8_GATE=0`) and out_proj / o_proj
on K8 (`NIBBLER_A8_OUT=0`, gated), lost; their variables were removed on 2026-12-22.

Not done yet: the quantization fused into the producers (hc read_chunk / read_window for the in-projections: one CTA
per row there, so the row amax is local; gdn::chunk and qsa::prompt write r / u per head, so a per-row scale needs a
second pass or per-head scales with float accumulation per group); the shared expert gate+up / down (src/kern/moe
uses `Cfg<kInt8>` with its own policies; the same kI8A8 path would serve it); per-32/64 activation scales.

End to end (`forward_tests prompt speed 4096 32768`, master build int25 with NIBBLER_STAGE2=gdn,hc,head,attn_q,
attn_k,attn_o,shared,moe_y against this branch with `dense_a8` added, alternating, 3 runs each; tok/s, the machine
drifted by about 7 % over the runs):

| Form | 4K runs | 4K median | 32K runs | 32K median |
| --- | --- | ---: | --- | ---: |
| master | 5726, 5859, 5731 | 5731 | 5190, 5324, 4955 | 5190 |
| dense_a8 (out_proj gated) | 6264, 6069, 6122 | 6122 (+7 %) | 5992, 5522, 5778 | 5778 (+11 %) |
| dense_a8, NIBBLER_A8_GATE=0 (1 run) | 6162 | | 5440 | |
| dense_a8, NIBBLER_A8_OUT=0 (1 run) | 6252 | | 5657 | |

Running out_proj behind the scan matters most at 32K (8,192-row chunks): without the gate, W8A8 out_proj is slower
than K8 out_proj behind the scan (single runs; at 4K all three are within the noise).

Identity with `dense_a8` on (the same stage-2 list): `forward_tests window` 17,968 checks, `prompt identity short` 21
and `long` 6 checks passed (chunks, windows and decode steps give the same states and logits bits: the decode path
uses the same int8 arithmetic, rule A1). `k8_tests check`, `kern_prod_tests rows` and `moe8_tests` still pass.

### W8A8, second step (2026-12-09): shared expert, cost of the quantization, decode

- Decode rounds (`forward_tests speed 5`, one run each, ms per round): W = 1 12.90 (master) -> 13.18 (dense_a8),
  W = 8 19.28 -> 19.17, W = 32 30.77 -> 31.11: the quantization kernels in front of the products (one per input: 2
  per GDN layer, 2 per attention layer) cost about 0.3 ms per 1-row round (+2 %); the products themselves are bound
  by the weight read either way.
- What the separate quantization costs in prompt chunks: an engine run with the quantizations of the in-projections
  and o_proj left out (wrong values, a speed bound only; not committed) was not faster than with them (4K 6049 vs
  6062 tok/s, 32K 5418 vs 5426, two runs each, noise about 4 %); by the kernel times (39 us per 4,096 rows at
  K = 2,048 from L2, 200 us at 8,192 rows from DRAM, 200-400 us at K = 4,096) they are 0.3-1 % of a read. Fusing
  them into the producers (hc's up kernel spreads a row's hidden values over CTAs, gdn::chunk and qsa::prompt write
  per head, so a fused form needs a per-row amax by atomics and a second code pass) does not pay for prompts and was
  not done. In decode it would remove the +2 % above; that needs the same producer work in hc read_window,
  gdn::window and qsa::forward (not done).
- Shared expert (removed 2026-12-22 with the row form; src/kern/moe, `MoeScratch` / `MoePromptScratch::a8x, a8xs,
  a8h, a8hs`; engine: `dense_a8` with `NIBBLER_A8_SHARED=1`): x quantized once per block (moe(): from the f32 rows
  before the router; moe_prompt(): from xb), the gate+up sums on int8 (decode `SharedGu8A8P` on k8core with int8
  rows, prompt `SharedGuA8` on kI8A8 tiles of 64 x 128, 6 stages), h = bf16(silu((float(g) sg) xs) ((float(u) su)
  xs)), hs quantized (K = 512), the down sums on int8, ((float(sum) s) hs_scale) into the combine. `moe8_tests`:
  moe() rows equal the row alone, moe_prompt (f32 and x16 rows, n = 33, 300, 1,024, n_live in a PDL graph) equals
  moe() per row: 0 differ; block error against BF16 on random rows 1.50e-2 (K8 1.36e-2). Speed per MoE block
  (us/layer): moe_prompt N = 1,024 K8 2,708 -> W8A8 2,669, N = 4,096 7,679 -> 7,562 (-1.5 %: the shared products are
  a small part of the block); moe() N = 1 72.4 -> 74.7, N = 2-4 +3 us, N = 8-16 +2 us, N = 32 -4 us (the two
  quantization kernels). About +0.7 % for a prompt read and -0.7 % for a 1-row decode round: does not clearly pay, so
  it is off unless NIBBLER_A8_SHARED=1.
- End to end (`forward_tests prompt speed 4096 32768`, 2 rounds alternating, tok/s): master 5882 / 5724 and 5863 /
  5347; dense_a8 6183 / 5861 and 6264 / 5547; dense_a8 + NIBBLER_A8_SHARED=1 6288 / 5719 and 6269 / 5493. The shared
  expert on W8A8 is not measurably faster (within the noise, 32K slightly slower in both rounds): left off.
  Identity with it on: window 17,968, prompt identity short 21 and long 6 checks passed.

### W8A8 groups (2026-12-09): a power-of-two scale per 32 values, the default of `dense_a8`

Gate (emulation, `NIBBLER_GATE_DFAKE`): one scale per row (above, "D1") narrowly fails (KLD 0.0054); int8 with a
power-of-two scale per 32 values ("D2") passes clearly (KLD 0.0016). D2 is now the arithmetic of `dense_a8`; D1 stayed
selectable with `NIBBLER_A8_GROUP=row` until 2026-12-22, when it was removed together with the shared expert's W8A8
(`NIBBLER_A8_SHARED=1`, which existed in the row form only).

- Quantization (`prod8g_quantize`, `prod8g_quantize_gated`; the one-pass warp-per-row kernels of D1, with a template
  flag until D1 went): per group of 32 values amax over 4 lanes (2 shuffles), p = smallest 2^e >= amax / 127 (f32
  division; the gate emulation's rule, 0 for a zero group), a = clamp(rn(v / p), +-127) computed as v * (1 / p) (the
  same rounding of the same exact quotient; subnormal p divides). Codes in group order: within a 64-value step byte
  16 t + 8 i + b holds value 32 i + 8 t + b, so an mma lane's 16 bytes are its 8 values of both groups (one 16-byte
  load in the tiles and in the loop, as D1). Scales f32 [row][K / 32].
- Product: per group one `mma.m16n8k32.s8` from zero (exact s32 sum, |s| < 2^19), then acc = fma(float(s), p, acc)
  (`k8core::mma_s8g`: float(s) p exact, one rounding), groups ascending within each of the matrix's K-plan chains,
  then K0's pairwise chain tree and the row scale: y = scale[r] * acc. The tiles (`tile_core` format `kI8G`, C = the
  matrix's chains like the K8 tiles) and the 1..32-row loop (`k8core::run` with a `kG32` policy) do exactly these
  operations in this order (A1).
- Tile layout: the weight tile in natural row order (rows g and g + 8 in a 128-byte region per g, 16-byte piece p at
  chunk (p % 8) ^ f(p / 8), f(g) = (g & 1) | ((g & 2) << 1): the 8-byte group loads of a half warp hit 32 banks once);
  4 LDS.64 per m16 tile and step instead of 2 LDS.128. The scales of a stage: BN x 8 bytes (cp.async of 8 bytes, one
  per thread). The 1..32-row loop reads the weights as K8 does (2 x 16 bytes per lane and step) and moves the 8-byte
  pairs to the lanes of their groups with 4 shuffles per row (two xor exchanges); reading them as 4 x 8 bytes per
  lane instead cost +13 % per 1-row decode round.
- Shapes 1-5 as D1's; 128-row tiles (3-5) only for K-plans of <= 4 chains (8 chains: 3 partial tiles in registers),
  else shape 1. Default `prod8g_default_shape`: 4 (128 x 128, 2 steps per barrier, 5 stages: 6 do not fit with the
  scales) from 1,024 rows, M >= 512 and <= 4 chains, else 1.
- Cost per mma: 4 I2F + 4 FFMA (FP32 pipe) on top of D1's int8 mma. Tried: accumulator input 0x4B400000 with one FADD
  instead of I2F (3 % slower); packed `fma/sub.rn.f32x2` (ptxas splits them on sm_121: no gain).

Tests (`k8_tests a8g [N ..]`, `a8gcheck`, `a8g1`): the quantization against the host (every code in group order and
every scale; rows with a zero group, tiny values and a subnormal scale), all 5 tile shapes x 100 rows against a host
recomputation of the arithmetic above bit for bit, the 1..32-row loop (n = 1..32, four launch shapes, f32 rows),
slices, n_live (slices and tiles 1, 3, 4) and the gated path (writer -> gated quantization -> gated tiles, PDL and
stream order): all pass on the five matrices, including k_proj (8 chains). Error against BF16 on the same random rows
(1 % outliers x8): 2.2-2.9 % rms (D1 3.2-4.6 %, K8 alone 1.9-2.6 %).

Speed (`k8_tests a8g 4096 8192`, TFLOPS-equivalent, median of 5 interleaved rounds; "q+" = with the quantization
kernel in front, default shapes):

| Matrix (chains) | N | K8 | D1 tiles | D2 tiles (s4) | D2 / D1 | D1 q+ | D2 q+ | D2 quant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GDN in_proj fused (2) | 4096 | 64.6 | 108.5 | 90.2 | 0.83 | 103.7 | 86.5 | 50 us |
| | 8192 | 64.0 | 109.7 | 91.0 | 0.83 | 104.1 | 86.8 | 209 us |
| in_proj_qkv (2) | 4096 | 62.2 | 102.3 | 83.1 | 0.81 | 95.8 | 79.1 | 50 us |
| | 8192 | 59.5 | 101.8 | 84.7 | 0.83 | 94.7 | 78.4 | 210 us |
| GDN out_proj (2) | 4096 | 64.5 | 118.1 | 94.1 | 0.80 | 85.3 | 74.1 | 210 us |
| | 8192 | 57.7 | 106.0 | 85.1 | 0.80 | 78.7 | 66.7 | 416 us |
| QSA k_proj (8) | 4096 | 55.6 | 110.0 | 65.8 (s1) | 0.60 | 42.6 | 34.1 | 50 us |
| | 8192 | 47.0 | 83.7 | 56.5 (s1) | 0.68 | 42.7 | 33.9 | 209 us |
| QSA o_proj (2) | 4096 | 65.1 | 118.2 | 94.5 | 0.80 | 86.0 | 72.8 | 210 us |
| | 8192 | 57.9 | 105.8 | 85.4 | 0.81 | 79.2 | 66.8 | 416 us |

The D2 tiles run at ~0.8x D1 (k_proj, 8 chains on 64 x 128 tiles, 0.6-0.7x) and still 1.3-1.5x the K8 tiles. The
quantization costs about what D1's does (DRAM-bound from 8,192 rows or K = 4,096).

End to end (`forward_tests prompt speed 4096 32768`, master build int25 with NIBBLER_STAGE2=gdn,hc,head,attn_q,
attn_k,attn_o,shared,moe_y against this branch with `dense_a8` added, D2 = default, D1 = NIBBLER_A8_GROUP=row;
alternating master, D2, D1, 2 rounds; tok/s, noisy: master's 32K moved 5699 -> 5247 between rounds):

| Form | 4K round 1 | 4K round 2 | 32K round 1 | 32K round 2 |
| --- | ---: | ---: | ---: | ---: |
| master | 5358 | 5764 | 5699 | 5247 |
| dense_a8 D2 (groups) | 5945 | 6119 | 5637 | 5388 |
| dense_a8 D1 (row) | 6068 | 6310 | 5679 | 5677 |

D2 against D1: -2 / -3 % at 4K, -1 / -5 % at 32K; against master +6-11 % at 4K and -1 / +3 % at 32K (within the
noise there).

Decode rounds (`forward_tests speed 5`, one run each after the shuffle form, ms per round, keep W): master int25
W = 1 12.85, 2 14.08, 4 15.86, 8 19.11, 16 24.10, 32 30.83; D2 12.96, 14.22, 16.07, 19.29, 24.33, 31.34; D1 13.25,
14.33, 16.02, 19.30, 24.21, 30.94: D2 costs the same as D1 in decode (+0-2 % over master, the quantization kernels).

Identity with D2 (`dense_a8` on, default groups): `forward_tests window` 17,968 checks, `prompt identity short` 21 and
`long` 6 checks passed (chunks, windows and decode steps give the same states and logits bits). `k8_tests a8check`
and `check`, `kern_prod_tests rows` and `moe8_tests` still pass.

### Quantization of decode windows: a warp per step (2026-12-09, branch pr-dfuse)

The warp-per-row quantization was the largest latency item of a decode round (`docs/research/decode-round-profile.md`):
77 calls per round, 1-4 CTAs, each warp walking its row's 8-16 steps of 256 values one after the other (loads, two
shuffles, a division, a reciprocal, 8 roundings per step); 9-15 us per call, 0.70 ms of a 20.9 ms 1-request round and
0.95 ms at 4 at once, while the products after it waited. Groups of 32 never cross a 256-value step, so for windows of
up to 64 rows `prod8g_quantize` now runs `quant_g32s_kernel`: one warp per (row, step), the same `quant_g32_step` that
the row kernel calls per step (same bits); prompt chunks (more rows) keep a warp per row.

- `k8_tests a8gcheck`: the split form for n = 1, 5, 8, 17, 32, 64 rows, bf16 and f32 rows, with and without n_live
  (rows past it untouched) equals the warp-per-row kernel's codes and scales; all checks pass.
- nsys, `batch_probe same 1 tokens=256`: quantization 0.70 -> 0.19 ms per round (2-4 us per call); `same 4`: 0.95 ->
  0.38 ms. The products after it start the same way (PDL), so the saving goes straight off the round.

### W8A8 groups on TMA tiles (2026-12-21, lever 23, branch pr-lv23)

`k8tma.cu`, shape 6 of `prod8g_rows`, the default for ungated 2-chain matrices (in_proj, in_proj_qkv, QSA q and
o_proj) from 1,024 rows; `prod8g_tma_select(0)` (the server's `--no-k8-tma`) goes back to shape 4. The arithmetic is D2's above in the same order, so
every value keeps its bits. Lab and the variants that did not pay: `lab/k8tma/README.md`.

- One persistent CTA of 8 warps per SM, 128 x 128 jobs in raster groups. Thread 0 issues every copy by TMA: the
  weights through a 3-D map over the fragment-order tiles (128-byte swizzle, so the A fragments come by `ldmatrix.x4`
  without bank conflicts), the rows through a 2-D map with 64-byte swizzle, the group scales through a 2-D f32 map;
  full / empty mbarriers per stage, a slot refilled as soon as all 8 warps have left it.
- The K-plan's two chains run side by side: warps 0-3 sum chain 0, warps 4-7 chain 1 of the same job, each a 64 x 64
  tile; a stage holds step s of both chains (32 KiB, 2 stages). At the job's end each warp pair swaps half of its sums
  through 16 KiB of shared memory, and each warp adds c0 + c1, scales and stores its half. One chain after the other
  in one 64 x 64 warp tile has no registers for the second chain's sums (255 per thread), and parking chain 0 in y
  cost the whole gain.
- Rows: `n_live` is read on the device (jobs = tiles x ceil(n / 128)), PDL as the other tiles. Gated (GDN out_proj
  behind the scan), 4- and 8-chain matrices and fewer than 1,024 rows keep shapes 4 / 1.
- Kernel alone, `lab/k8tma few` (median of 5 interleaved rounds, every round the same sign): in_proj 12352 x 2048
  1,024 / 2,048 / 8,192 rows 0.621 / 1.210 / 4.538 -> 0.587 / 1.123 / 4.197 ms (-5.5 / -7.2 / -7.5 %; 87.3 -> 94.1
  TOPS with the quantization at 8,192); out_proj 2048 x 4096 -6 to -8 %, q 8192 x 2048 -5 %.

Tests: `k8_tests a8gcheck` (6 tile shapes + the loop, slice, n_live 1 / 3 / 4 / 6 and gated cases == host on the five
matrices) PASS; `lab/k8tma` compares shape 6 to shape 4 on every value of each matrix; `forward_tests` in the served
form (NVIDIA checkpoint, `NIBBLER_STAGE2=gdn,attn_q,attn_k,attn_o,shared,hc,head,moe_y,kv8,moe_a8,dense_a8,dense_w4`,
`NIBBLER_PROMPT_R16=1`, `HC2=1`, `A16=1`; its K8 chunks of 8,192 rows take shape 6, its 64-row K8 calls shape 1):
`prompt identity short` 51, `long` 6, `parallel identity` 22, `cache identity` 43 checks passed.

Reads (`lab/k8tma k8tma_reads 8192 32768`: two engines open at once with the server's stage-2 groups and prompt
options, one on shape 4 and one on shape 6 (`prod8g_tma_select`), reads alternating today / TMA / TMA / today per
round; NVIDIA checkpoint; tok/s, mean of the rounds and median of the per-round gains; two sessions):

| Session | 8K today | 8K TMA | median gain | 32K today | 32K TMA | median gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (4 rounds) | 7,885 | 7,785 | +1.2 % (-8.3 .. +2.2) | 5,912 | 6,101 | +1.0 % (+0.3 .. +13.1) |
| 2 (6 rounds) | 7,328 | 7,417 | +1.0 % (-0.7 .. +5.0) | 6,813 | 6,998 | +1.0 % (+0.4 .. +12.2) |

The means move with single rounds in which the GPU slowed down (heat; one round each way), the medians do not: reads
+1 %, what the kernel numbers predict (in_proj, q and o_proj together save about 1.5 us of a 32K read's ~130 us per
token). Two first tries are not counted: processes in A B B A order varied by +-25 % between openings, and a run
without `NIBBLER_STAGE2` measured nothing (a Core alone runs stage 2 with the head only: no product reaches these
tiles; that is why the reads program sets the server's groups itself).
### K8 copies in two's complement: dropped (2026-12-21, lever 27, branch pr-lv27, code not kept)

The idea (docs/research/basalt-0.8-hc-dense.md D1, last note): the prompt_k8 copies (GDN in_proj and out_proj, q, k,
o_proj) are read only by the W8A8 products, so they could be stored as two's complement at load and the W8A8 loops
(`kI8G` / `kI8A8` tiles, `k8core::run` with int8 rows) would drop their XOR 0x80808080 per A word. Built and checked:
`K8Matrix::s8`, `prod8_quantize(.., s8)` writing q instead of q + 128 (one copy, converted where it is made), a policy
flag `kS8` that makes the XOR constant 0 in the four loops, the bf16 forms (prod8, prod8_rows, prod8_expand)
refusing such a matrix, and the engine's `both()` (convert_stage2) storing the copy signed where dense_a8 is on and no
gate emulation (and a8_out for out_proj / o_proj). `k8_tests s8` (written for it): codes == excess-128 ^ 0x80, scales
equal, 74-88 W8A8 cases per matrix (row and group tiles in every shape, 1..32-row loops, slices, n_live, gated)
signed == excess-128 bit for bit on all five matrices, the bf16 forms refuse it 3/3: PASS.

It is slower. `k8_tests s8 4096 8192` (default tiles, TFLOPS-equivalent, median of 7 interleaved rounds, excess-128 ->
signed):

| Matrix (chains) | N | groups (the default, a8g) | row form (A8_GROUP=row, removed 2026-12-22) |
| --- | ---: | ---: | ---: |
| GDN in_proj fused (2) | 4096 / 8192 | 82.1 -> 58.4 / 87.3 -> 69.7 | 96.7 -> 87.3 / 104.7 -> 102.3 |
| in_proj_qkv (2) | 4096 / 8192 | 84.5 -> 69.6 / 90.4 -> 72.9 | 101.6 -> 101.0 / 109.6 -> 108.2 |
| GDN out_proj (2) | 4096 / 8192 | 95.5 -> 77.4 / 96.6 -> 77.9 | 118.3 -> 116.3 / 120.3 -> 117.8 |
| QSA k_proj (8) | 4096 / 8192 | 66.6 -> 65.7 / 60.1 -> 59.6 | 110.0 -> 109.1 / 88.5 -> 86.2 |
| QSA o_proj (2) | 4096 / 8192 | 91.6 -> 74.8 / 87.9 -> 70.6 | 114.0 -> 111.8 / 108.1 -> 106.0 |

Why (SASS of the default shape-4 tiles, `cuobjdump -sass`): the XOR is not an extra instruction, it is the register
move. An mma's A operand is four consecutive registers, and the four words come from two loads (kI8G: two 8-byte
pieces {lo.x, hi.x, lo.y, hi.y}; kI8A8: two 16-byte halves interleaved). The LOP3 writes its result straight into the
operand quad; without it ptxas has to place the loaded words with MOVs. Group tiles (C = 2): LOP3 195 -> 71 but MOV
122 -> 602, spills 3 -> 58 (STL + LDL), 3,176 -> 3,592 instructions; row tiles: LOP3 108 -> 44, MOV 75 -> 247, 1,704
-> 1,816. Passing the word through an empty `asm("" : "+r"(v))` to keep the XOR's data flow did not help (MOV 602,
spills 46). No engine A B B A was run: the products the lever was meant to speed up lose 1-29 % on their own, so
prompt reads can only lose.

What could still pay (not done; a different, larger change): a fragment order of the signed copy in which each A
operand is one 16-byte shared load (the four words already in mma order). That drops the XOR, the MOVs and half the
A-side LDS together; it needs a new copy layout (`k8_offset` for the signed copy, the tiles' cp.async placement and
swizzle, the 1..32-row loop's loads and `pairs` shuffle). The LOP3s are ~4 % of the group tiles' instructions, so the
bound is about that share of the dense W8A8 time, est. +0.5-1 % of prompt reading.

### Quantizer codes written by the rows' producers (2026-12-21, lever 26, branch pr-lv26)

In a K8 prompt chunk every W8A8 product's input went through `prod8g_quantize`, a pass that reads back the bf16 rows
the kernel before had just written: per 8,192-row chunk 40 passes at K = 2,048 (the hc read's rows, before GDN
in_proj and q / k / v), 30 at K = 4,096 (GDN r before out_proj, gated behind the scan) and 10 at K = 4,096 (attention
u before o_proj). Their kernel times at 8,192 rows (`k8_tests a8g 8192`, RadixArk weights): 210 us at K = 2,048,
418 us at K = 4,096, so 8.4 + 12.5 + 4.2 = 25 ms of a ~1,000 ms chunk (2.5 %; the gated GDN ones partly hidden
behind the scan). nsys could not be used (every engine program crashed under it this day, `--trace=none` too).

The 2026-12-09 note above ("fusing needs a per-row amax by atomics") was written for the row scale (D1). With the
groups (D2) a group of 32 values lies inside one GDN value head and inside one attention head, in one warp of the
kernel that makes it, so the producer can quantize alone. What changed (`q8g.cuh`: the pass's arithmetic as device
functions, now also used by `quant_g32_step`, same bits):

- `gdn::Layer::q8 / ld_q8 / qs8`: the gated RMS norm of the scan (`norm_rows`, chunk mode only by a template flag,
  and `wy_norm` of `chunk_wy`) writes r as codes in group order and the group scales instead of bf16 rows; a group
  is 8 lanes (amax: 3 shuffles), each lane stores its 4 codes as one word. The out_proj product (`prod8g_rows`) runs
  behind the scan's own row gate (`RowGate{gw, 32, gw + 32}`) instead of the gated quantization's.
- `qsa::Layer::q8 / ld_q8 / qs8`: the attention writes u the same way in all three prompt writers: `store_sel8_u`
  (prompt_sel8, a16 too; a group is lanes g 0-3 or 4-7 of one t, one 8-byte store), `store_rows_u` (dense rows) and
  `store_sel_u` (prompt_sel; a group is 8 lanes x 4 values 8 apart, single-byte stores).
- Engine (`CoreOptions::prompt_qfuse`, on; `NIBBLER_QFUSE=0` off, `=gdn` / `=attn` one producer only): with dense_a8
  groups, not while `NIBBLER_W4_HESS` or the gate emulation read the bf16 rows. Decode, windows, the NVFP4 chunks and
  the hc read (below) are unchanged.

Not done: the hc read's 40 passes (8.4 ms per chunk, ~0.8 %). Its up kernel gives each of 47 CTAs 44 values of d, so
most groups of 32 straddle two CTAs; writing their codes needs cross-CTA exchange per 32-row tile (a cluster or a
second-arriver flag), and the bf16 rows stay needed anyway (v, the index key and the attention layers' BF16 products).

Bits: `forward_tests prompt qfuse` (new): reads of 4,096, 8,192 and 11,738 tokens in one K8 call and split (37 +
rest: a 64-row chunk with the ungated out_proj; rest + 37), two engines with the passes and one with prompt_qfuse;
states, 6 decode steps' logits and the states after them. Server form (serve set + kv8, r16, hc2, gdnc, a16): 18 / 18,
prompt_qfuse equal to a pass engine on all 9 reads (the two pass engines differed on 1, below). On the serial scan
(`NIBBLER_PROMPT_GDNC=0`) 16 / 18: the pass engines differed on 4 of 9 reads, and on 2 prompt_qfuse equalled neither
(8,192 in one call, 37 + 8,155), in the KV fingerprint only, like the pass engines among themselves; the GDN states
and both rings were equal on every read of every engine. Those cover every out_proj / o_proj output but the last GDN
layer's (it feeds only layer 39's K / V), so the fused codes are bit-exact wherever this test can see. Also
`prompt identity short long` with prompt_qfuse on (gdnc off, whose reads depend on their cuts): 57 / 57;
`k8_tests a8gcheck` (the decode quantization through q8g.cuh): every case PASS.

Found on the way (pre-existing, not from this change): the KV bytes of a K8 read are not always the same between two
engines in one process, with the passes in both: the KV and TAIL fingerprints take one of a few values (e.g. 4,096
tokens: kv 7d403f20... or d1db41df...), the GDN states, the PLE ring and the drafter ring never differ, and the 6
decode steps after the read then give other logits. Seen at 4,096 to 11,738 tokens, with and without gdnc and with
`NIBBLER_DEAD_TAIL=0`; within one engine the identity tests pass. Not chased further here. (Found and fixed
2026-12-21, branch pr-kvdet: the scales of layer 39's NVFP4 index q/k matrix were written at start by a legacy-stream
`cudaMemcpy` that landed only after the first reads of a process's second and third engine; src/engine README
"Weights written behind the engine's back". `prompt qfuse` now requires all three engines to be equal.)

Speed (`forward_tests prompt speed 8192 32768 ab2=qfuse`, new: both engines open at once with the n-gram table on
the SSD, the reads alternating off on on off per round, so both see the same clocks; separate openings off on on off
swung by up to 20 % this day as the GPU moved between two clock states). 6 rounds, tok/s off / on / on / off:

| read | rounds (on vs off) | mean |
|---|---|---|
| 8,192 | +3.1, +1.1, +1.3, +2.0, +2.3, +2.8 % | 7,679 -> 7,840 (+2.1 %) |
| 32,768 | +0.5, +3.4, +8.2 (a clock step inside the round), +1.7, +1.8, +1.7 % | 6,972 -> 7,171 (+2.9 %; median of the rounds +1.8 %) |

An earlier 4-round run: 8K +1.8, +1.9, +2.1 % and one round across a clock step (-2.3 %); 32K +2.3, -0.1, -5.5
(drift inside the round), +2.0 %. Verdict: kept, about +2 % on prompt reads at 8K and 32K, same bits.

### W8A8 groups at 16-32 rows: the staged kernel (2026-12-22, lever 15, branch pr-l15)

Cause: the 1..32-row loop (`k8core::run` with `kG32`) gives a CTA the C chain-warps of one tile, and every tile reads
all n int8 rows of its K range and their group scales from L1/L2 again. At 32 rows GDN out_proj (2048 x 4096, 2
chains, 30 layers, the only K8 product left in decode with the default `dense_w4` skip list) took 54 us against a
floor of 31 (k8_tests: the 8 MB weights at 270 GB/s), the loss growing with the rows.

`k8.cu` namespace `stg8` (`Prod8Launch::staged`, `Prod8Launch::ctas`): the NVFP4 `stg` kernel's plan (README "W4
decode at 16-32 rows") on the W8A8 group form. A CTA = 8 warps on 8 tiles of one chain, the C CTAs of a group of 8
tiles a cluster (CTA rank = chain); a CTA stages its chain's code slice (n rows x 64 S bytes) and group scales (n x 8 S
bytes, f32 pairs) once by cp.async in 4 commit groups (rows padded by 64 and 16 bytes: the LDS.128 of a quarter warp
and the float2 scale loads fall on distinct banks), runs persistently over tile groups with two weight units of 2
steps in registers, and per step does what the loop does: `g32_pairs` (now a free function in `k8_core.cuh`, shared
by both), the excess-128 flip, and two `mma_s8g` in group order. Chain partials meet over the cluster's shared memory
in the loop's pairwise tree, then x row scale. The cluster helpers (cp.async, the cluster barrier with fence +
relaxed arrive, `ld_cluster`) moved from `prod.cu` to `ptx.cuh` for both kernels. Same operands, same order: the bits
of the loop.

- Default (`prod8g_staged_default`): staged with ncap >= 24, M >= 2048, aligned rows and a slice that fits 99 KB
  (`NIBBLER_K8_STG=0`, the loop at every row count, removed on 2026-12-22; `Prod8Launch::staged` -1 still forces the
  loop). The engine needs no change (its out_proj calls take the default; its decode
  buckets are 16 and 32 rows, so the staged kernel runs in the 32-row bucket, 17-32 rows).
- Identity: `k8_tests stgcheck` on the five matrices: n 1..32 x caps 0 / 1 / 3 clusters and 4 steps per load, n_live /
  row0 cases (n_live past ncap, row0 > 0, rows outside untouched), in stream order and in a PDL graph: 108-140 cases
  per matrix, all equal to the loop; `k8_tests a8gcheck` with the default launch (now staged from 24 rows) passes.
- Kernel (`k8_tests stg 5`, us per call, median of best-of-5 over >= 512 MB of weight copies; loop -> staged):

| Matrix | N = 8 | N = 16 | N = 24 | N = 32 |
| --- | --- | --- | --- | --- |
| GDN out_proj 2048x4096 (C2) | +2.8 % | 35.7 -> 34.6 (-3 %) | 44.0 -> 36.4 (-17 %) | 54.2 -> 37.9 (-30 %) |
| QSA o_proj 2048x4096 (C2) | +2.9 % | -4.3 % | -18.7 % | 54.1 -> 37.8 (-30 %) |
| in_proj_qkv 8192x2048 | +2.0 % | -2.0 % | -9.8 % | 84.8 -> 73.9 (-13 %) |
| fused in_proj 12352x2048 | +4.9 % | +1.0 % | 122.4 -> 108.9 (-11 %) | 124.3 -> 121.1 (-3 %) |
| QSA k_proj 512x2048 (C8) | +18.5 % | +29.6 % | +24.1 % | +14.3 % |

  Floor of out_proj 30.9 us. k_proj stays on the loop (M >= 2048): 4 groups of 8 CTAs leave most SMs idle. The fused
  in_proj at 32 rows has 97 groups over 24 resident clusters (imbalance). A second run (`k8_tests stg3 7`, out_proj,
  a busier GPU) gave -6 / -20 / -35 % at 16 / 24 / 32 rows; 4 steps per load (G4) was equal at 8-24 rows and worse at
  32 (55.2 against 43.7 us: registers), so units stay at 2 steps.
- In the engine's rounds (lab/ktrace on `batch_probe rounds 12 slots=4,8 w=4`, NVIDIA checkpoint, served set; two
  processes whose clocks matched within 1 % by the MoE start kernels): out_proj at 32 rows (8 slots x 4) 43.6 -> 36.4
  us per call, -0.21 ms per round of 36 ms; at 16 rows (4 x 4) 35.4 -> 36.7 us (+3.7 %), hence the 24-row threshold.
  Nothing changes at 1-16 rows (the loop runs there). The shared expert's K8 down (K = 512, 1 MB) stays on the loop
  (at most ~1-2 us per call to gain); its K8 gate+up is in the MoE start (src/kern/moe README "Staged start",
  lever 16: dropped).

## W4: the dense K8 groups as NVFP4 (2026-12-09, branch pr-w4, stage-2 modifier `dense_w4`)

A speed test first (quality later, with calibrated values). `NIBBLER_STAGE2=...,dense_w4` (bit 4096; not in
kStageServe, not in NIBBLER_STAGE=2): the matrices of the K8 groups gdn (fused in_proj [a; b; qkv; z] 12352 x 2048,
out_proj 2048 x 4096) and attn_q / attn_k / attn_o (q 8192 x 2048, k 512 x 2048, o 2048 x 4096 in the seven o_proj
layers) are NVFP4 instead of K8: E2M1 codes, an E4M3 scale per 16 values, one f32 scale2 per matrix (the routed
experts' format, K3 fragment order). 87 matrices, 1,249.7 MB per pass as K8 -> 701.7 MB as NVFP4. The shared expert
(layers 0..19) stays K8 and attn_v / the index key / o_proj of layers 11, 15, 19 stay BF16 (not done yet; done
since, "More coverage" below).

- Values (engine `convert_w4`): by default RTN at load from the BF16 weights (draft.h `nvfp4_compress`, the drafter's
  quantiser without its scale search: scale2 = amax / (6 448), s = e4m3(amax_16 / 6 / scale2), codes to the nearest
  E2M1 value; `NIBBLER_W4_SEARCH=1` adds the +-1 scale search). A side file (`CoreOptions::w4_file`): calibrated values
  from a side file (names of the BF16 tensors they replace, `.weight` U8 [N][K/2] low nibble = even column,
  `.weight_scale` E4M3 [N][K/16], `.weight_scale_2` F32), SHA-256 checked (`NIBBLER_W4_SHA256`, default the GPTQ file
  w4-hdcharles-eb576ba3; 0.5 s), permuted into fragment order on the host (`prod_nvfp4_layout`). The GDN in_proj_a / _b
  rows are not in that file: they are quantised by RTN with the file's in_proj_qkv / _z scale2 (refused, RTN for the
  whole matrix, if a block would saturate). Anything missing or a wrong checksum: RTN, with a line in the report.
  (Since pr-w4def: default file and hash are our own full file, and a missing file or wrong checksum switches
  dense_w4 off instead of RTN; `NIBBLER_W4_FILE=rtn` forced RTN until that variable was removed, 2026-12-22. "W4
  defaults" below.)
- `NIBBLER_W4_SKIP=<type>[@a[-b]],...` (types `gdn_in` = the fused in_proj, `gdn_out`, `attn_q`, `attn_k`,
  `attn_o`; `@a-b` model layers a..b, default all): those matrices stay K8 (with dense_a8 on its int8 rows) while
  the others are NVFP4; a GDN layer may mix (in_proj NVFP4 and out_proj K8 or the other way). The engine prints
  the dense_w4 line (matrices, MB per pass as NVFP4 and as K8, the skip list and how many stay K8) also without
  verbose, so gate_run logs it. Unknown types are refused at start.
- Arithmetic: K3 as it is (A16: f16 rows, f16 mma, the matrix's K-plan, scale2 after the tree), so `dense_a8` does
  not apply to these matrices. The rows: in-projections f16(mixed) (decode: the f32 rows rounded inside `prod`, or
  hc `read_window`'s `mixed_f16` from 16 rows; prompt: hc `read_chunk`'s `mixed_f16`, for attention layers into the
  MoE scratch's `xh`); out_proj / o_proj f16(bf16(r / u)) (`prod_round_rows_bh` in decode, `gdn::Layer::out16_h` /
  `qsa::Layer::out16_h` in the prompt epilogues), so every path rounds the same values the same way (A1). The GDN
  out_proj still runs behind the scan (`prod_rows_gated` now takes NVFP4).

Identity (serving set + dense_w4, RTN and side file builds): `forward_tests window` 17,968 checks, `prompt identity
short` 21, `cache` 43, `parallel` 22: all pass.

Speed (build w4c, serving set `gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y,dense_a8,moe_a8` (A) against it plus
`dense_w4` (B), order A B B A, 15 s pauses, 52-57 C, 2,340-2,346 MHz before every run):

| Test | A | B | B / A |
| --- | --- | --- | --- |
| `batch_probe same 1 tokens=256`: ms per round | 19.3 / 19.7 | 16.8 / 17.4 | -11 % |
| same, tok/s | 154.1 / 151.1 | 169.3 / 162.1 | +8 % |
| same, tokens per round / drafts kept | 2.98 / 50.7 % | 2.84, 2.81 / 51.1, 49.8 % | -5 % AL |
| `same 4`: ms per round | 30.6 / 30.9 | 27.3 / 28.0 | -10 % |
| same, tok/s | 348.6 / 345.3 | 383.4 / 373.6 | +10 % |
| `drafted m5`, drafting off (one row per round) | 77.3 tok/s | 94.2 (RTN), 94.5 (file) | +22 % |
| `forward_tests prompt speed`, 4,096 tokens | 6,494 / 6,553 tok/s | 6,138 / 6,142 | -6 % |
| same, 32,768 tokens | 6,332 / 6,350 | 5,832 / 5,989 | -7 % |

Round time by window (`forward_tests speed 5`, keep W, ms): W = 1 12.93 -> 11.15, 2 14.62 -> 12.42, 4 15.90 ->
14.74, 8 18.79 -> 18.08, 16 23.64 -> 23.01, 24 27.52 -> 28.94, 32 30.36 -> 33.49. W4 pays up to 16 rows and loses
at 24-32 (K3 at 16-32 rows reads at 46-57 % of the memory rate, "Speed" above); the planner then picks shorter
windows: `drafted m5` copy/01 (lookup drafts) 22.0 -> 7.6 tokens per round, 810 -> 413 tok/s. Prompt chunks lose
6-7 %: K3's f16 tiles run at about 56 TFLOPS against the D2 int8 tiles' 85-94.

Sanity (greedy, nibbler-run, chat cases 01, 03, 07, 08; A vs B RTN vs B side file): every reply is fluent and on
topic (the story, a correct is_prime with explanation, German Berlin sights, 7 x 13 = 91); the lossy forms change the
wording after a few tokens (the RTN story ends after one sentence, the file one after 90 tokens, A runs on).

Not done yet: W4A8 (int8 activations on the 8-bit mma rate: needs NVFP4 tiles with the per-16 scale applied per
k16 block, or an int8 transcode as moe H4) to win the prompt speed back; the quality gate with the side file. (The
faster K3 decode at 16-32 rows and the shared expert / BF16 attention matrices: the two sections below.)

### W4 decode at 16-32 rows: the staged kernel (2026-12-09, branch pr-w4dec)

Cause: `run<kNVFP4>` (prod_core.cuh) gives a CTA the C chain-warps of one 16-row tile, and every tile reads all n
activation rows over its K range from L1/L2 again. NVFP4 weights are 0.56 B per value, so at 32 f16 rows the
activation bytes a tile reads are about 7x its weight bytes: the product is bound by L2/L1 traffic, not by DRAM
(kernel `occ`, x16 rows, N = 32: 8192 x 2048 51.7 us, 12352 x 2048 69.9, 2048 x 4096 33.9 against the byte floors
35 / 52.7 / 17.5 us).

`prod.cu` namespace `stg` (`ProdLaunch::staged`): a CTA = 8 warps on 8 tiles of ONE chain c; the C CTAs of a group
of 8 tiles are a thread-block cluster (CTA rank = chain). Each CTA stages its chain's f16 x slice (n rows x the
chain's steps) once into shared memory (cp.async in 4 commit groups, 16-byte pieces XOR-swizzled by row so the
fragment loads are conflict-free) and then runs persistently over tile groups j, j + clusters, ... (clusters =
`cudaOccupancyMaxActiveClusters`), weights double-buffered in units of 4 steps (`ld.global.nc.L1::no_allocate`).
Per group each warp writes its chain partials to shared memory, a cluster barrier (fence.acq_rel.cluster + relaxed
arrive; a release arrive was 3-10 % slower), and CTA c reduces the values e = c, c + C, ... over the cluster's
shared memory (mapa / ld.shared::cluster) in `run()`'s pairwise tree ((c0 + c1) + (c2 + c3)) + ..., then x scale2:
the same K-plan, operands and order, so the same bits as the loop. smem 48 KB at 4 row tiles x 8 steps (2 CTAs per
SM, 128 registers); a slice above 99 KB falls back to the loop.

- Default (`prod_default_launch`): staged for NVFP4 with x16 rows, ncap >= 16, M >= 2048 and a slice that fits;
  else the loop (512 x 2048 and the like were faster on the loop; f32 rows keep the loop).
- Identity: `kern_prod_tests` (all) and `kern_prod_tests staged` (8 synthetic NVFP4 shapes 2048x4096 C8 / C2,
  512x2048, 8192x2048, 12352x2048, 2048x512, 1024x2048, 640x1024: caps 0, 1, 3 clusters x N 1..32, n_live 5 / 21,
  rows past n untouched): all rows identical to the row alone and to the loop.
- Kernel (`kern_prod_tests occ`, x16 rows, us per call; floor = bytes / 270 GB/s): 8192 x 2048 N = 16 33.4-34.8,
  24 34-36, 32 36-38 (floor 35; loop at 32 51.7); 12352 x 2048 N = 24 52.5, 32 55 (floor 52.7; loop 69.9);
  2048 x 4096 N = 16 18-19, 24 23.1, 32 24.9-25.3 (floor 17.5; loop 33.9; there 16 groups on 12 resident
  clusters of 8 CTAs limit).

### More coverage: shared expert, attn_v, index q/k, o_proj 11/15/19 (2026-12-09, branch pr-w4dec)

Under `dense_w4` also NVFP4 now: the shared expert (layers 0..19, K8 before; gate+up 1024 x 2048 interleaved as on
the device, down 2048 x 512; src/kern/moe README "Shared expert as NVFP4"), and in every attention layer the
matrices that were still BF16: v_proj 512 x 2048, the index q/k projection 640 x 2048 (not in the HDCharles file: RTN)
and o_proj 2048 x 4096 of layers 11, 15, 19. Prompt paths: attention v / index key read the MoE scratch's f16
`xh`, o_proj 11/15/19 round u like the other o_proj layers (`out16_h`). Bytes per pass: shared 63.2 MB (K8) ->
35.4, v 21.0 (BF16) -> 5.9, index q/k 26.2 -> 7.4, o 11/15/19 50.3 -> 14.2; all dense_w4 matrices 150 (140 from
the side file), 764.6 MB per pass (before 1,410.4 MB: K8 1,312.9 + BF16 97.5). `NIBBLER_W4_SKIP` takes the types
`shared` (stays K8), `attn_v`, `attn_ik` and `attn_o@11` etc. (stay BF16).

Identity (w4dec5, serving set + dense_w4 + side file): `forward_tests window` 17,968 checks, `prompt identity short`
21, `cache` 43, `parallel` 22 (also with `NIBBLER_W4_SKIP=shared@0-9,attn_o@11`): all pass; kern_moe_tests check,
moe8_tests check pass.

Speed (order A B C K K C B A, 15 s pauses, 57-80 C, 2,255-2,476 MHz; A = pr-w4 base build, B = this branch with
`NIBBLER_W4_SKIP=attn_v,attn_ik,attn_o@11,attn_o@15,attn_o@19,shared` = staged kernel only, C = this branch, all
with serving set + dense_w4 + side file; K = this branch, serving set without dense_w4 = K8 + dense_a8).
`forward_tests speed 5`, ms per round (keep W):

| W | A | B (staged) | C (+ coverage) | K (K8) |
| --- | --- | --- | --- | --- |
| 1 | 10.77 / 10.68 | 10.70 / 10.67 | 10.27 / 10.32 | 12.78 / 12.84 |
| 4 | 13.72 / 13.75 | 13.66 / 13.67 | 13.17 / 13.22 | 15.73 / 15.56 |
| 8 | 17.27 / 17.09 | 17.05 / 17.10 | 16.25 / 16.31 | 18.68 / 18.69 |
| 16 | 22.16 / 22.13 | 21.86 / 22.22 | 21.30 / 21.66 | 23.65 / 23.53 |
| 24 | 26.03 / 26.40 | 25.85 / 26.06 | 25.26 / 25.42 | 27.28 / 27.28 |
| 32 | 29.24 / 29.43 | 28.43 / 28.53 | 28.10 / 28.18 | 29.97 / 30.14 |

(The base A here already beats K8 at 24-32 rows, unlike the w4c numbers above (28.94 / 33.49); same machine state
for all four columns, so the comparison within this table holds.)

| Test | A | B | C | K |
| --- | --- | --- | --- | --- |
| `batch_probe same 1 tokens=256` tok/s (ms per round) | 171.4 / 172.6 (17.8 / 17.7) | 161.8 / 171.4 (19.3 / 17.8) | 177.7 / 177.4 (16.7 / 16.8) | 148.3 / 151.1 (20.1 / 19.7) |
| `same 4` tok/s (ms per round) | 401.8 / 402.5 (27.4) | 390.4 / 401.6 (28.2 / 27.4) | 396.7 / 397.9 (27.5 / 27.4) | 338.6 / 340.3 (31.5 / 31.3) |
| `drafted m5` copy/01 tok/s (tokens per round) | 454.4 / 443.2 (8.63) | 425.0 / 455.8 (8.63) | 868.2 / 864.6 (20.95) | 818.9 / 820.5 (22.0) |
| `drafted m5` drafting off tok/s | 94.0 / 93.8 | 90.4 / 94.3 | 97.5 / 97.5 | 78.0 / 78.5 |

- The staged kernel alone (B vs A): -0.8 ms per round at W = 32 (-3 %), -0.2..-0.4 at 24, none below 16 (both
  orders); batch_probe and copy/01 unchanged (first B runs of each pair slower, the second equal to A).
- The coverage (C vs B): -0.3..-0.8 ms at every W in both orders, drafting off +3.4 %, same 1 +3.5 %; same 4
  equal (27.4-27.5 ms per round; the drafts kept differ: 52.8 vs 55.6 %).
- copy/01: with C the planner takes the long lookup windows again (20.95 tokens per round, 866 tok/s, K8 820;
  A and B stay at the DFlash windows, 8.63 per round, 444-456 tok/s).
- Lossy as before: the changed values change the drafts and the text (chat/01 ends after 17 tokens with C, 90 with
  A) - the quality gate decides about them, not this speed test.

k16 block, or an int8 transcode as moe H4) to win the prompt speed back; a faster K3 decode at 24-32 rows; the
shared expert (moe start / down kernels need an NVFP4 branch) and the BF16 attn_v, index key and o_proj 11/15/19.

### W4 calibration: our own GPTQ side file (2026-12-09, branch pr-w4cal)

- Statistics: `NIBBLER_W4_HESS=<dir>` (engine debug switch, default off; refused with dense_w4) adds one kernel per
  matrix input to the prompt chunk graphs (engine kernels.cu `hess_accum`: H += X^T X on the bf16 rows the products
  read, wmma bf16 with f32 accumulators, only the 128-tiles on and above the diagonal) for the GDN in_proj and
  out_proj inputs and the attention q/k/v and o_proj inputs of all 40 layers (80 matrices, 3.36 GB f32 outside the
  arena); `Core::hess_dump` writes them. `tests/gate/w4_calib <corpus> <dir>` reads a corpus (documents split by a
  0x1E line, pieces of <= 8192 tokens, fresh slot each) on the serving set without dense_w4, so every upstream
  value is the BF16 / K8 one. ~5,100 tokens/s with the accumulation.
- Corpus (local text only, nothing from tests/golden or tests/gate/ref): Python stdlib sources, local repo sources,
  Python's pydoc topics and local Markdown, Claude Code session transcripts rendered as Qwen chat with tool calls,
  some German and Chinese (UI string files, 7-Zip language files); 218 documents, two halves A / B of 540,435 and
  517,196 tokens (sha256 of both e257d023...).
- Solver `tools/w4cal/w4cal.py` (numpy, CPU, 10 processes): scale2 = amax / (6 448) per matrix (the fused GDN
  in_proj [a; b; qkv; z] one for all four: the side file now carries in_proj_a / _b too, and the loader takes them
  when present); per 16 values the E4M3 code from a diag(H)-weighted search over code offsets -4..+1 around RTN;
  then GPTQ with these scales fixed (natural 16-blocks), static act order (columns by diag(H) for the solve, stored
  in natural order, no g_idx), lazy blocks of 128, damp 0.1 x mean diag. Held-out proxy tr(D H D^T) / tr(W H W^T)
  (fit on A, evaluated on B, layers 0, 3, 20, 23) against the HDCharles file: gdn_in 0.00052 vs 0.00067, gdn_out
  0.00085 vs 0.00138, attn_q 0.00054 vs 0.00070, attn_k 0.00170 vs 0.00227, attn_o 0.0049 vs 0.0066 (RTN 0.0013,
  0.0056, 0.0012, 0.0037, 0.059); in the full fit (A + B, evaluated on B) own is 0.47-0.81 x the HDCharles value in
every one of the 90 matrices (o_proj of all 10 layers counted). Damp 0.003 to
  0.05, offsets -7..+2 and scale2 x 1.09 change the proxy by < 2 %.
- File: `<models>\w4-own-20261209-d01\dense-nvfp4.safetensors` (fit on A + B, 716 MB, sha256
  af9b3247fe53a9b9b2a3c7de8fd10ebea2e60f9c0ef3efe569f1a0130152f814, manifest next to it; damp 0.01:
  w4-own-20261209, 7115e29d...). Load: `--w4-file <file>` with `NIBBLER_W4_SHA256=<hash>`; all 87 matrices from it.

Gate (cumulative against stage 1, the serving set + dense_w4; forced: output-position delta NLL and mean KLD below
2048; free: RESULT; serving set without dense_w4: -0.00228 / 0.0170 / PASS):

| Variant | HDCharles | own damp 0.01 | own damp 0.1 | MB per pass (K8) |
| --- | --- | --- | --- | --- |
| all 5 types | +0.0114 / 0.0411 / PASS | +0.0067 / 0.0368 / FAIL (safe steps 0.0110) | +0.0068 / 0.0362 / PASS | 701.7 (1,249.7) |
| all but gdn_out | +0.0021 / 0.0356 / PASS | +0.0094 / 0.0312 / PASS | +0.0019 / 0.0305 / PASS | 560.2 (997.8) |
| gdn_in alone | +0.0002 / 0.0299 / PASS | +0.0034 / 0.0253 / PASS | +0.0013 / 0.0268 / PASS | 426.9 (760.4) |
| gdn_out alone | +0.0026 / 0.0203 / PASS | -0.0012 / 0.0226 / PASS | -0.0001 / 0.0214 / PASS | 141.6 (251.9) |

The KLD (the steadier number) drops by 12-25 % of the dense_w4 share in the combined variants; the output delta NLL
moves by up to 0.007 between two files with the same proxy (damp 0.01 vs 0.1, all but gdn_out): it is noise at
this size. Within the budget (forced output delta NLL <= +0.005, free gate passes): all but gdn_out with the damp
0.1 file, 437.6 MB less per pass than K8. All 5 types (548 MB less) stay above it (+0.0068).

### W4 defaults: own values for every matrix, the gate's choice (2026-12-09, branch pr-w4def)

- Hessians for the rest: attn_v and the index q/k projection read the attention input (the existing `attn_in`),
  o_proj 11/15/19 have their `attn_o` ones (all 10 layers were captured). New: the shared expert's input (`sh_in`,
  the bf16 xb its gate+up read) and its hs (`sh_down`) in layers 0..19, from the same corpus halves A / B
  (`NIBBLER_W4_HESS_SET=sh_in,sh_down`: only those; 107 / 101 s each, 540,435 / 517,196 rows as before).
- Solver: `w4cal.py` types `attn_v`, `attn_ik`, `shared` (gate_proj + up_proj, one scale2: the engine fuses them),
  `shared_down`; same method (damp 0.1). Held-out proxy (fit A, evaluated on B; HDCharles in brackets, RTN after it):
  attn_v 0.00229 (0.00285, RTN 0.00441), index q/k 0.00106 (not in that file; RTN 0.00245), shared gate+up 0.00153
  (0.00201, 0.00328), shared down 0.00117 (0.00128, 0.00423); own is at or below HDCharles in every matrix but the
  shared down of layers 14 and 16 (+6 % / +1 %).
- File: `<models>\w4-own-20261209-full\dense-nvfp4.safetensors` (765 MB, sha256
  41af76fd3ac89f615076513b78aaef3896560e353fb019b520fde64052456bf3, manifest next to it): the new matrices fitted on
  A + B, merged (`--merge`) with the d01 file, whose 540 tensors it holds byte for byte (the "base" row below repeats
  the d01 gate exactly). 150 matrices; with it nothing is made by RTN. The loader reads the index q/k projection
  (`self_attn.indexer.index_qk_proj`) from a side file now.

Gate (cumulative against stage 1, serving set + dense_w4 with this file, build w4def1; forced: output delta NLL
[90 %] and mean KLD below 2048; free: output delta NLL (95 % bound), safe steps lost, RESULT; MB per pass: NVFP4
(before: K8 + BF16). The serving set without dense_w4: -0.0023 / 0.0170 / PASS. "base" = the 4 original types
without gdn_out, i.e. skip `gdn_out,shared,attn_v,attn_ik,attn_o@11,attn_o@15,attn_o@19`):

| Variant | Matrices | MB per pass | forced output dNLL | KLD < 2048 | free output dNLL | safe lost | free gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| everything | 150 | 764.6 (1,410.4) | +0.0051 [-0.0002, +0.0111] | 0.0433 | +0.0088 (+0.0209) | 1.14 % | FAIL |
| all but gdn_out | 120 | 623.0 (1,158.5) | +0.0055 [+0.0005, +0.0111] | 0.0371 | +0.0054 (+0.0206) | 0.83 % | FAIL |
| base | 57 | 560.2 (997.8) | +0.0019 [-0.0029, +0.0070] | 0.0305 | +0.0025 (+0.0106) | 0.79 % | PASS |
| base + shared | 97 | 595.6 (1,060.9) | +0.0059 [+0.0002, +0.0121] | 0.0349 | +0.0079 (+0.0179) | 0.69 % | PASS |
| base + attn_v | 67 | 566.1 (1,018.7) | +0.0001 [-0.0051, +0.0056] | 0.0330 | -0.0011 (+0.0084) | 0.60 % | PASS |
| base + attn_ik | 67 | 567.6 (1,024.0) | +0.0018 [-0.0030, +0.0069] | 0.0305 | +0.0028 (+0.0110) | 0.79 % | PASS |
| base + o_proj 11/15/19 | 60 | 574.3 (1,048.1) | +0.0059 [+0.0004, +0.0118] | 0.0328 | +0.0001 (+0.0121) | 0.69 % | PASS |
| **base + v + ik (default)** | 77 | 573.5 (1,045.0) | +0.0004 [-0.0048, +0.0059] | 0.0330 | -0.0012 (+0.0083) | 0.57 % | PASS |
| base + v + ik + o 11/15/19 | 80 | 587.6 (1,095.3) | +0.0013 [-0.0044, +0.0075] | 0.0368 | +0.0082 (+0.0238) | 0.76 % | FAIL |
| base + v + ik + shared | 117 | 608.8 (1,108.1) | +0.0034 [-0.0014, +0.0085] | 0.0362 | +0.0097 (+0.0220) | 0.91 % | FAIL |

- Shares over base: the shared expert +0.0040 dNLL and +0.0044 KLD (as much as the whole GDN in_proj), o_proj
  11/15/19 +0.0040 / +0.0022 (the layers the M9 gate kept BF16 for K8 already); attn_v -0.0018 / +0.0025, the index
  q/k nothing measurable (it only acts beyond 2,048 positions: KLD below 2,048 unchanged). The dNLL points move by
  about +-0.005 between equivalent variants, so the single-type shares are rough; the KLD is the steadier number.
- Chosen (the fastest within the budget: forced output dNLL <= +0.005 and the free gate passes): base + attn_v +
  attn_ik, i.e. skip `gdn_out,shared,attn_o@11,attn_o@15,attn_o@19` (core.cpp `kW4DefaultSkip`, the engine README
  "dense_w4"). 77 matrices NVFP4: GDN in_proj (30), q, k, v, index q/k (10 each), o_proj of layers 3, 7, 23, 27, 31,
  35, 39; 573.5 MB per pass instead of int29's 1,045.0 MB (K8 997.8 + BF16 47.2): 471.5 MB less. Adding o_proj
  11/15/19 or the shared expert fails the free gate (free output dNLL bound +0.024 / +0.022); everything and all but
  gdn_out fail it too.
- dense_w4 is in `kStageServe` with these defaults; without a valid side file it is off (int29's K8), never RTN.

Identity (w4def2, `NIBBLER_STAGE2` = serving set + dense_w4, file and skip list from the defaults): `forward_tests
window` 17,968 checks, `prompt identity short` 21, `cache` 43, `parallel` 22, `server_tests` 3,675: all pass. The
real server with nothing set prints the dense_w4 line (77 from the side file, skip ... (default)) and answers; a
missing file or a wrong `NIBBLER_W4_SHA256` gives `WARNING: dense_w4 is OFF` and int29's precision line.

Speed (A = int29, its serving set; B = w4def2, serving set + dense_w4 defaults; order A B B A, 15 s pauses, 52-55 C,
2,340-2,366 MHz):

| Test | A | B | B / A |
| --- | --- | --- | --- |
| `batch_probe same 1 tokens=256` tok/s (ms per round) | 154.5 / 154.4 (19.3) | 186.0 / 186.1 (17.6) | +20 % |
| same, tokens per round / drafts kept | 2.98 / 50.7 % | 3.28 / 55.5 % | |
| `same 4` tok/s (ms per round) | 350.3 / 350.1 (30.5) | 394.2 / 394.4 (29.2) | +13 % |
| `forward_tests prompt speed`, 4,096 tokens | 6,493 tok/s | 6,099 | -6 % |
| same, 32,768 tokens | 6,328 | 5,970 | -6 % |

The round time drops by 1.7 ms at one request, as the bytes predict (471.5 MB, about 2 ms per 550 MB); the rest of
the +20 % is the drafts (the changed values keep more of them on this prompt: 55.5 against 50.7 %, which another
text may not repeat). Prompt chunks lose 6 % (K3's f16 tiles, "W4" above).

### Prompt chunks on K8, windows on NVFP4 (2026-12-09, branch pr-promptk8, `prompt_k8`)

dense_w4 cost prompt reading 6-7 % (K3's f16 tiles against the D2 int8 tiles). With `prompt_k8` (default on with
dense_w4, `NIBBLER_PROMPT_K8=0` off; engine README "prompt_k8") the dense_w4 matrices that were K8 keep that form
too: prompt chunks run them as K8 + dense_a8, windows as NVFP4. 57 of the 77 default matrices (GDN in_proj, q, k,
o_proj of the seven kAttnOLayers; v and the index q/k were BF16 and stay NVFP4). Memory: 997.8 MB of K8 placed
behind the NVFP4 bytes inside the old BF16 tensors (9/16 + 1 of 2 bytes per value): no extra device memory.
**Not bit-identical between prompt chunks and windows** (a deliberate exception to A1, the user's decision); score
mode stays on NVFP4, so the gate and `gate_probe identity` keep measuring the decode form.

Speed (master int36 (A) against this branch (B), serving set + dense_w4, order A B B A per test, 15 s pauses,
53-60 C, 2,340-2,359 MHz; `forward_tests prompt speed 4096 32768` median of 3, `prompt speed 131072 reps=1`):

| Test | A | B | B / A |
| --- | --- | --- | --- |
| read 4,096 tok/s | 5,964 / 6,032 | 6,431 / 6,443 | +7.3 % |
| read 32,768 tok/s | 5,663 / 5,949 | 6,295 / 6,294 | +8.4 % |
| read 131,072 tok/s | 5,298 / 5,302 | 5,585 / 5,548 | +5.0 % |
| `batch_probe same 1 tokens=256` ms per round | 18.1 / 18.1 | 18.1 / 17.9 | unchanged |

(batch_probe tok/s 181 -> 199-201: the K8 prompt state gives other drafts on this one text, 3.28 -> 3.61 tokens
per round; the round time, what decoding costs, is the same.)

Quality (gate_run, reference stage 1; budget: forced output dNLL <= serving + 0.005, free gate passes). Serving =
score mode on NVFP4 (equal to int36); "K8 form" = `NIBBLER_SCORE_FORM=prompt` (every scored row through the K8
prompt form, the form prompt reads now write their KV / GDN state with):

| | forced: mean KLD | forced: output dNLL | free: output dNLL (95 % bound) | free: safe steps lost | free gate |
| --- | --- | --- | --- | --- | --- |
| serving (NVFP4) | 0.0466 | +0.0004 | -0.0012 (+0.0083) | 0.0057 | PASS |
| K8 form | 0.0238 | -0.0045 | -0.0047 (+0.0014) | 0.0071 | PASS |

Identity (build pk8, serving set): prompt_k8 on - `prompt identity short` 21 and `long` 6 (against 64-token chunk
reads), `cache` 43 (runs with prompt_k8 off), `cache k8` 55 (two passes, each with a new cache), `parallel` 22,
`window` 17,968, `gate_probe identity`: all pass. NIBBLER_PROMPT_K8=0 - `prompt identity short` 21 and `long` 6
(against 32-row windows, as before), `parallel` 22, `gate_probe identity`: all pass.

### W4 side file from public text (2026-12-10, branch pr-w4pub): not adopted

- Aim: a dense_w4 side file that may ship. The default file's corpus holds Claude Code session transcripts; this
  one is fitted only on text that may be published.
- Corpus (`tools/w4cal/generate.py`, `tools/w4cal/corpus.py`; public manifest `calib/corpus.manifest.json` next to
  the file): Python 3.13 stdlib sources and pydoc topics (PSF-2.0); Nibbler's tracked code and Markdown at dc0ac95
  (MIT; home paths, LAN addresses and e-mail addresses replaced; nothing from tests/golden or tests/gate/ref); and
  conversations the model wrote itself on a Nibbler server with dense_w4 off (8 at once), rendered by
  `/apply-template` as Qwen chat: code in 10 languages, think-then-code, prose, German, Chinese, and agent tasks
  with three tool-schema styles against a simulated workspace. Only the first 300 of generate.py's 600 shuffled jobs
  ran (568 requests, 518,376 model-written tokens): all 600 would have given ~1.4M tokens, more than the old corpus.
  422 documents, 1,075,808 tokens, 72 % generated; halves A / B 540,727 / 535,081 tokens (sha256 c60f320a... /
  16f10266...):

| Source | Tokens | Source | Tokens |
| --- | --- | --- | --- |
| Python stdlib | 107,604 | generated: agent | 226,414 |
| pydoc topics | 39,769 | generated: code | 202,736 |
| Nibbler code | 91,988 | generated: think-then-code | 89,917 |
| Nibbler docs | 63,964 | generated: snippets | 70,213 |
| generated: German | 51,136 | generated: prose | 57,995 |
| generated: Chinese | 74,072 | | |

- Same flow as above: `w4_calib` on A and B (all kinds, 120 Hessians each, 124 / 129 s), `w4cal.py` damp 0.1, all
  150 matrices, no merge. File `<models>\w4-pub-20261210\dense-nvfp4.safetensors` (764,667,344
  bytes, sha256 5c2bc46f42e4836af9ee2988d58f532e0ede9373112c968990c3d8aa89870417, the default's 780 tensor names and
  shapes; manifest next to it, relative names only).

Gate (cumulative against stage 1, serving set + dense_w4 with the default skip list, build w4pub; "old" = the
default file, whose numbers repeat the table above exactly; paired = new - old on the same blocks, bootstrap 90 %):

| | old (default) | new (public text) | paired new - old |
| --- | --- | --- | --- |
| forced output dNLL [90 %] | +0.0004 [-0.0048, +0.0059] | +0.0046 [-0.0005, +0.0101] | +0.0042 [+0.0002, +0.0084] |
| forced mean KLD < 2048 (p99) | 0.0330 (0.406) | 0.0315 (0.372) | -0.0015 [-0.0055, +0.0020] |
| free output dNLL (95 % bound) | -0.0012 (+0.0083) | -0.0032 (+0.0083) | -0.0021 [-0.0074, +0.0043] |
| free safe steps lost | 0.57 % (24 of 4,200) | 0.83 % (35) | |
| free gate | PASS | PASS | |

Both files are within the budget (forced output dNLL <= +0.005, free gate passes), the new one only just;
`compare.py --cumulative` on forced fails for both (KLD, p99 and top-1 bounds), as when the default was chosen.
Identity with the new file (serving set + dense_w4): `forward_tests window` 17,968 checks, `prompt identity short`
51 and `long` 6, `cache` 43, `cache k8` 59, `parallel` 22, `gate_probe identity`: all pass.

Speed (server defaults on 8087, A = default file, B = new file, order A B B A, 15 s pauses, 51-53 C, 2,346-2,359
MHz; the speed test's requests, seed 42, no thinking; tokens per round from `NIBBLER_TRACE`):

| Test | A1 / A4 tok/s | B2 / B3 tok/s | B / A | tokens per round A1, A4 / B2, B3 | drafts kept A / B |
| --- | --- | --- | --- | --- | --- |
| C++ new code | 224.6 / 230.6 | 203.2 / 223.1 | -6.3 % | 3.64, 4.12 / 3.37, 3.70 | 61.9 / 57.0 % |
| C# new code | 257.8 / 257.5 | 227.4 / 236.9 | -9.9 % | 4.38, 4.79 / 4.02, 4.03 | 66.7 / 62.2 % |
| JS new code | 262.0 / 245.3 | 231.6 / 243.1 | -6.4 % | 4.44, 4.49 / 4.11, 4.19 | 67.0 / 63.6 % |
| C++ rewrite | 849.0 / 795.8 | 809.9 / 833.6 | -0.1 % | 26.14 in all four | 96.8 % both |

The round time is the same (16.6-17.8 ms on new code); the new file keeps fewer drafts. Equal runs differ too (A1
and A4 on C++: 3.64 and 4.12 per round), but each B mean is below its A mean.

- Decision: not adopted. The new file is worse on the budget's number (forced output dNLL +0.0042 over the default,
  paired interval above zero), in safe steps lost, and by 6-10 % on new code; it is better only in KLD < 2048, within
  the noise. `kW4DefaultFile` / `kW4DefaultSha` stay on the default file.

### W4 side file from public text, v2: mostly human-written (2026-12-10, branch pr-w4pub): not adopted

- Aim: the mix of the default file's corpus (about 35 % model-written) instead of v1's 72 %. Corpus v2
  (`corpus.py --repo`, the same tools; public manifest `calib/corpus.manifest.json` next to the file): Python stdlib
  and pydoc topics as in v1; human-written code and Markdown from Nibbler (MIT), Basalt (MIT, e389f4ec) and Strata
  (MIT, 8db8753d; its JS / TS and its German and Chinese README pages): the files of each repository's HEAD commit
  read with git, without third-party / vendored folders, build output, test fixtures and data, generated, minified
  or SYCLomatic files, and code whose head names a licence, a copyright or an origin elsewhere; at most 30,000
  characters per file; scrubbed as in v1. Generated: all German and Chinese of v1's 300 conversations, the other
  categories capped. 408 documents, 3,504,400 characters, 1,017,472 tokens, 38.4 % generated (38.9 % of the
  tokens); halves A / B 515,770 / 501,702 tokens (sha256 59b60400... / fadfe9a9...):

| Source | Characters | Tokens | Source | Characters | Tokens |
| --- | --- | --- | --- | --- | --- |
| Python stdlib | 723,199 | 198,264 | generated: agent | 472,306 | 146,592 |
| pydoc topics | 304,732 | 73,900 | generated: code | 202,878 | 53,648 |
| Nibbler code | 172,857 | 56,199 | generated: think-then-code | 121,437 | 31,609 |
| Nibbler docs | 153,497 | 56,138 | generated: snippets | 80,030 | 21,620 |
| Basalt code | 172,572 | 53,815 | generated: prose | 68,933 | 16,900 |
| Basalt docs | 132,596 | 38,693 | generated: German | 191,028 | 51,136 |
| Strata code (Python, C++, CUDA) | 187,635 | 54,685 | generated: Chinese | 208,707 | 74,072 |
| Strata JS / TS | 179,155 | 51,235 | | | |
| Strata docs | 132,838 | 38,966 | | | |

- Same flow: `w4_calib` on A and B (117 / 113 s), `w4cal.py` damp 0.1, all 150 matrices, no merge. File
  `<models>\w4-pub2-20261210\dense-nvfp4.safetensors` (764,667,344 bytes, sha256
  fe7ba6300267756502408145d3a88795e3f3c62ea73b0fbad74e7b9acdbd0afe; manifest next to it, relative names only).

Gate (as for v1; v1 = `w4-pub-20261210`; paired = v2 - old on the same blocks, bootstrap 90 %):

| | old (default) | v1 | v2 | paired v2 - old |
| --- | --- | --- | --- | --- |
| forced output dNLL [90 %] | +0.0004 [-0.0048, +0.0059] | +0.0046 [-0.0005, +0.0101] | +0.0062 [+0.0002, +0.0134] | +0.0059 [+0.0016, +0.0108] |
| forced mean KLD < 2048 (p99) | 0.0330 (0.406) | 0.0315 (0.372) | 0.0339 (0.360) | +0.0009 [-0.0023, +0.0042] |
| forced top-1, F decided | 0.9942 | 0.9942 | 0.9951 | |
| forced delta NLL, all positions | -0.0215 | -0.0226 | -0.0287 | -0.0072 [-0.0113, -0.0030] |
| free output dNLL (95 % bound) | -0.0012 (+0.0083) | -0.0032 (+0.0083) | -0.0001 (+0.0038) | +0.0011 [-0.0081, +0.0107] |
| free safe steps lost | 0.57 % (24 of 4,200) | 0.83 % (35) | 0.69 % (29) | |
| free gate | PASS | PASS | PASS | |

v2 is above the budget (forced output dNLL +0.0062 > +0.005); better than the default on all positions (-0.0072)
and on the free bound, worse on the output positions the budget counts. Identity with v2 (serving set + dense_w4):
`forward_tests window` 17,968 checks, `prompt identity short` 51 and `long` 6, `cache` 43, `cache k8` 59, `parallel`
22, `gate_probe identity`: all pass.

Speed (as for v1; A = default, B = v2, C = v1, order A B C C B A, 15 s pauses, 50-52 C, 2,340-2,359 MHz):

| Test | A1 / A6 tok/s | B2 / B5 | C3 / C4 | B / A | C / A | tokens per round A / B / C | drafts kept A / B / C |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C++ new code | 219.0 / 216.9 | 221.3 / 216.5 | 224.6 / 226.5 | +0.4 % | +3.5 % | 3.62 / 3.85 / 3.72 | 57.3 / 59.6 / 59.3 % |
| C# new code | 261.5 / 257.0 | 216.6 / 232.9 | 231.6 / 240.8 | -13.3 % | -8.9 % | 4.39 / 4.07 / 4.08 | 64.5 / 62.1 / 63.3 % |
| JS new code | 263.2 / 260.0 | 246.2 / 227.8 | 240.5 / 228.2 | -9.4 % | -10.4 % | 4.44 / 4.29 / 4.08 | 67.6 / 66.2 / 61.8 % |
| C++ rewrite | 851.1 / 845.8 | 789.7 / 790.0 | 812.2 / 773.0 | -6.9 % | -6.6 % | 26.14 in all six | 96.8 % in all six |

The rewrite has the same tokens per round in all six runs: its -7 % is a longer time per round in those runs, not
fewer tokens per round (v1's first session: -0.1 %). On new code, equal runs differ by up to 0.5 tokens per round
(A in v1's session, C++: 3.64 / 4.12).

- Decision: not adopted. v2 misses the budget (forced output dNLL +0.0062, paired +0.0059 over the default with the
  interval above zero) and the speed bar (C# -13 % and JS -9 %, drafts kept -2.4 / -1.4 points; C++ even). Neither
  public file matches the default yet. `kW4DefaultFile` / `kW4DefaultSha` stay on the default file.

### W4 side file from public text, v3: a bigger mix, and the gap measured again (2026-12-20, branch pr-w4pub3): passes both bars

Aim: docs/LEVERS.md lever 2, a public side file as good as the private one (`w4-own-20261209-full`, 41af76fd...,
fitted on a corpus with Claude Code transcripts that is not published). Installs load v1 (5c2bc46f...). Build pw4
(master 7ba1965), serving set + dense_w4 with the default skip list throughout; only the 77 loaded matrices are compared.

**Why the private file looked better: mostly noise.** Measured again before anything new was fitted:

- The pipeline reproduces: v1's corpus halves read again by `w4_calib` and solved again give v1's values exactly; the
  gate reproduces both files' numbers above to the last digit (private +0.00038, v1 +0.00460 forced output dNLL).
- The two files are different GPTQ solutions of equal size: |private - v1| is 0.08 of |W| per matrix while each one's
  error is 0.096 of |W|; 23-26 % of the code bytes and 4-7 % of the E4M3 scales differ, evenly over all types.
- Drafts kept over many prompts (`tools/w4cal/draftprobe.py`, new): the app's three new-code prompts (1,536 tokens)
  plus 24 held-out ones (12 other tasks x C++ / C# / JS, 1,024 tokens), the app's request body (seed 42, default
  sampling, no thinking), branch server on the installed NVIDIA checkpoint, `--ctx 65536 --slots 2`. Equal runs of
  one file and prompt differ by up to 0.8 tokens per round (C++ 01 with v1: 4.11 and 3.28), so three prompts cannot
  show a 6-10 % gap. A B B A (private, v1, v1, private), tokens per round over the 27 prompts: 3.90 / 3.89 / 3.83 /
  3.87; drafts kept 59.0 / 58.3 / 59.1 / 58.7 %; the three speed-test prompts alone 3.97 / 4.37 / 4.02 / 3.90. With
  the second session below (four runs of each): v1 - private -0.8 % tokens per round (standard error 1.7 %): no gap.
- Layer-wise proxy tr(D H D^T) / tr(W H W^T) on Hessians of held-out model text (the 27 answers above, 30,893
  tokens): v1 is 0.87-0.89 x the private file's in every type (per layer 0.84-0.90), so on the text the speed bar
  writes, v1's values are the closer ones.
- The gate gap (forced output dNLL, v1 - private +0.0042 [+0.0001, +0.0082], `tools/w4cal/paired.py`, new) by group
  of output positions: score +0.0075 over 1,941 positions (of it the English and German essays inside a JSON string,
  one document each: v1 0.000 / +0.017 against -0.012 / -0.008, single-document intervals +-0.02-0.03; the two code
  documents favour v1), code +0.011 (437), copy +0.0009 (1,622), prose -0.0007, chat and document Q&A -0.0012. Two or
  three documents carry it; the steadier numbers favour v1 (KLD < 2048 -0.0015, all positions -0.0012).

**Corpus v3** (public text only: no transcripts, no user documents, nothing from this machine beyond this repo's
tracked files; manifests with relative names in `D:\Models\w4-pub3-20261220\calib\`). Three parts, Hessians per part
(`NIBBLER_W4_HESS_SET=gdn_in,attn_in,attn_o`, the kinds the 77 loaded matrices read), summed by rows:

| Part | What | Tokens read (A / B) |
| --- | --- | --- |
| v1 | v1's corpus unchanged (stdlib, pydoc, Nibbler, 518K model-written tokens) | 540,727 / 535,081 |
| pub | `corpus.py --pub-root` (new source (e)): 15 public repositories, release tarballs of a tag (curl.exe): Newtonsoft.Json, Humanizer, Polly (C#), lodash, express, axios (JS), zod, ky (TS), fmt (C++), ripgrep (Rust), cobra (Go), gson (Java), the Rust book in English, German (rustbook-de) and Chinese (trpl-zh-cn); MIT, BSD-3-Clause, Apache-2.0 | 300,246 / 316,913 |
| gen3 | `generate3.py` (new; server with dense_w4 off, 8 at once): 211 of its 330 conversations, 485,421 tokens written: new code in the speed test's form (70, tasks not among draftprobe's), multi-turn code edits returning whole files (42), JSON answers (35), long-document Q&A 4K-12K tokens incl. German / Chinese chapters (43), agent sessions of up to 14 requests on the stdlib, Nibbler and the public repositories (38); long categories in pieces of up to 48,000 characters, read with `w4_calib --seq 16384` | 564,658 / 557,905 |

2,815,530 tokens in all (v1: 1,075,808). Solver as before (`w4cal.py`, damp 0.1, offsets -4..+1; new: `NIBBLER_MODEL_DIR`
for the checkpoint, `<dir>@<w>` weights a Hessian folder), types gdn_in, attn_q/k/v/ik, attn_o (80 matrices,
430 s); gdn_out and the shared expert, which the skip list keeps K8, are v1's bytes (`--merge`).

Gate (paired = candidate - private on the same blocks, 90 %; free: output dNLL (95 % bound), safe steps lost):

| | private | v1 | v1 + pub (97e840cc...) | **v3: v1 + pub + gen3 (7c48f390...)** |
| --- | --- | --- | --- | --- |
| forced output dNLL | +0.0004 | +0.0046 | +0.0031 | **+0.0035** |
| paired - private | | +0.0042 [+0.0001, +0.0082] | +0.0027 [-0.0025, +0.0076] | +0.0031 [-0.0011, +0.0074] |
| forced mean KLD < 2048 | 0.0330 | 0.0315 | 0.0318 | **0.0302** (paired -0.0028 [-0.0061, +0.0004]) |
| forced dNLL, all positions | -0.0215 | -0.0226 | -0.0230 | **-0.0284** (paired -0.0069 [-0.0114, -0.0023]) |
| forced top-1, F decided | 0.9942 | 0.9942 | | 0.9946 |
| free output dNLL (95 % bound) | -0.0012 (+0.0083) | -0.0032 (+0.0083) | -0.0035 (+0.0051) | -0.0013 (+0.0107) |
| free safe steps lost | 0.57 % (24) | 0.83 % (35) | 0.67 % (28) | 0.83 % (35) |
| free gate | PASS | PASS | PASS | PASS |
| proxy on held-out new code (x private) | 1 | 0.87-0.89 | 0.87-0.89 | 0.86-0.89 |

v3 is within the budget (+0.0035 <= +0.005, free gate passes) and closer to stage 1 than the private file on every
steady number (KLD, all positions, top-1); on the budget's output positions it is +0.0031 behind, an interval that
includes zero (by group: score +0.0096, prose +0.0033; code -0.0052, chat and document Q&A -0.0060, copy 0.000).
Identity with v3: `forward_tests window` 17,968 checks, `gate_probe identity`: pass.

Speed bar (draftprobe, one session, order private, v3, v1, v1, v3, private, 15 s pauses; means of the two runs):

| | private | v3 | v1 |
| --- | --- | --- | --- |
| 27 prompts: tokens per round | 3.896 | 3.982 (+2.2 %) | 3.812 (-2.2 %) |
| 27 prompts: drafts kept | 60.0 % | 60.6 % | 58.8 % |
| 27 prompts: tok/s | 223.6 | 224.1 | 213.0 |
| speed test's 3 prompts: tok/s | 232.8 | 243.5 (+4.6 %) | 226.3 |
| speed test's 3 prompts: tokens per round / kept | 3.98 / 62.0 % | 4.16 / 64.6 % | 4.13 / 61.5 % |
| C++ / C# / JS new code tok/s | 216.9 / 224.2 / 257.4 | 224.7 / 241.0 / 265.0 | 195.4 / 254.8 / 228.8 |

Per prompt (the two runs averaged), v3 - private +3.0 % tokens per round (standard error 1.5 %), v3 - v1 +0.17
tokens per round (standard error 0.055). tok/s moves with the machine (other agents' builds: v1's two runs 241 and 212
on the speed-test prompts at the same tokens per round), so tokens per round is the number to read.

- Result: v3 passes both bars: the quality budget, and at least the private file's drafts kept on new code (on the
  three speed-test prompts and on the 24 held-out ones). File `D:\Models\w4-pub3-20261220\dense-nvfp4.safetensors`
  (764,667,344 bytes, sha256 7c48f3905f74ca8b83eb083b028b1a5b640f305d33f3d1b35b853142af11ef3b, the default's 780
  tensor names and shapes), public manifest `dense-nvfp4.manifest.json` next to it (relative names only) and `calib\`
  (the three corpus parts with their manifests, generate3's JSONL).
- Shipped 2026-12-20 (branch pr-w4ship): the file, its manifest and the four corpus manifests (not the texts) are on
  Hugging Face (HelgeKeck/Qwen4-35B-A3B-NVFP4-Nibbler, model card `installer/hf/README.md`), the hash is in core.cpp
  `kW4Known` beside v1's and the private file's, and installer/models.json pins the new commit. Installs of older
  releases keep downloading v1 from their pinned commit.
- Not done: the other 119 of generate3's 330 conversations (another ~250K written tokens) and weighting the parts
  (`@w`); the speed bar at 2 / 4 / 8 requests and on rewrites (rewrites copy, the drafts do not depend on the file
  there: v1's sessions above).
