# src/kern/gdn - Gated DeltaNet kernels (spec 02, design A2)

Everything of a linear-attention layer (30 of the 40 layers) between its input products and `out_proj`. The products
(`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`) belong to the prod family; these kernels take their
f32 outputs and give `out_proj` its f32 input r. Library `fp4_kern_gdn`, header `gdn.h`, tests `tests/kern/gdn`.

## Kernels

| Call | Grid | Does |
| --- | --- | --- |
| `prep(L, rows_cap, s)` | (8, rows_cap) x 256 | per row: 4-tap causal conv over (hist, the slot's pending rows, earlier window rows), SiLU, L2 norm of q and k (eps on the sum), q scale 128^-0.5, gates beta = sigmoid(b), dec = exp(-exp(A_log) * softplus(a + dt_bias)) with `w > 20 ? w : log1p(exp(w))`. Writes the staged row (kn, v, dec, beta, and the raw m unless the slot is in place) and qs |
| `window(L, s)` | (32 heads, max_slots) x 384 | per slot: loads S[h] once into the registers of 8 consumer warps, replays the slot's pending rows (Lazy commit, below) and writes S, then runs THE step for its own rows in order, then the gated RMS norm r = o * rsqrt(mean(o^2) + 1e-6) * norm.weight * sigmoid(z). 4 producer warps stage the rows into shared memory and do the norm. Writes S and hist for its own rows only for `kInPlace` slots |
| `commit(L, s)` | (32 heads, max_slots) x 384 | per non-in-place slot: replays rows 0..keep-1 from staging with the same step, writes S, hist <- last three of (hist, m_0..m_{keep-1}). keep = 0 is a no-op. The engine no longer uses it (lazy commit); tests and timing do |
| `chunk(L, s)` | (32 heads, max_slots) x 384, clusters of 2 | the prompt path (design A16, milestone M3): prep fused into an in-place window. Per slot, every row: conv, gates, step, r; then S and hist. Reads m, z, b, a directly; no staging, no qs |
| `chunk_wy(L, s)` | (32 heads, max_slots) x 384, clusters of 2, 95 KB dynamic shared memory | chunk()'s job in chunked (WY) form on tensor cores, 16 rows per step, f16 operands, f32 sums and state; not bit-identical (engine `prompt_gdnc`, default off; "Chunked form on tensor cores" below) |

### The step

Spec 02 step 8, S02 order: decay S' = dec S, read p = S'^T kn, delta d = (v - p) beta, write S = S' + kn d, output
o = S^T qs from the new S. f32, `--fmad=false`, every multiply-add an explicit `__fmaf_rn`. Layout: consumer warp w,
lane = 4 rg + cq holds the 4 columns j = 4Q..4Q+3 (Q = 4w + cq) for the 16 rows i = 4(8 cc + rg) + e (cc, e = 0..3), as
16 float4 registers. Summation order, part of the arithmetic (`threads_per_column()` = 8): per lane and column four
accumulators, accumulator e over its rows in ascending cc, combined (a0 + a1) + (a2 + a3); then the 8 row lanes of a
column by the tree ((x0 + x4) + (x2 + x6)) + ((x1 + x5) + (x3 + x7)), done as a reduce-scatter over lane bits 4, 3, 2
(each lane ends with one column, which it shuffles back as d to the others). The same device function serves window,
commit and chunk, so a row's bits never depend on W, k, its place in the window, the chunk cut or the other slots
(tested, below). These bits differ from the kernels before 2026-12-08 (4 lanes per column, one accumulator): the FP64
distance is the same or smaller (below); states saved by the old kernels continue with new-order bits.

## Interface (`gdn.h`)

- `Layer`: weights as stored (BF16 bits: conv1d [8192][4], A_log, dt_bias, norm.weight), product outputs m [rows][8192],
  z [rows][4096], b, a [rows][32] with row strides (b and a may share one [rows][64] buffer), `state_base` + `state_stride`,
  `stage` [rows][14,400 f32] per layer, `qs` [rows][2048] scratch (may be shared by all layers), `out` r [rows][4096],
  optional `o_debug`, the `Slot` table. Row pointers must be 16-byte aligned, strides multiples of 4.
- State per layer per slot (`kStateBytes` = 2,195,456 B; 30 layers 65,863,680 B, spec 02 5.1): S [32][128][128] f32
  in spec order [h][i][j], then hist [3][8192] f32 (raw m, newest last). Zero at the first token of a sequence.
- Staging per row per layer: 57,600 B (kn 8,192 + v 16,384 + dec/beta 256 + m 32,768). Design A9 budgets 57,472.
- `Slot {row0, nrows, state, flags, keep, nleaf, take}`: rows of a slot are consecutive window rows; `nrows = 0` =
  idle; `kInPlace` = the window commits all its rows itself (1-row slot, prompt chunk); `keep` for the commit;
  `nleaf`, `take`: the draft tree (Leaves, below). `nleaf = 0, take = 0` is the old behaviour. Since 2026-12-22 also
  `buf, pkeep, prow0, palt` (Lazy commit), `snap` (chunk snapshot) and `nlog, lput` ("Log" below): 64 bytes.
- `Layer::log`, `log_stride` (optional, window mode): the slots' logs, a row of 24,832 B (`kLogFloats`) per layer.

## What the engine must know

- **Which Slot fields are read before `griddepcontrol.wait`.** `row0`, `nrows`, `state` (host-written mapped table,
  written before the graph launch). `flags` and `keep` are read after the wait, so a cancel latch or the accept kernel
  earlier in the same graph may write them.
- **S is loaded before `griddepcontrol.wait`** (window and commit; measured 1.5-3 us per layer faster than after the
  wait). Legal only if no kernel that writes this layer's S is in flight in the same graph launch: true for A10 rounds
  (S is written once per round, by the in-place window or by the commit, and read by nothing after that write) and for
  prompt sub-graphs that touch each layer once. A graph that runs the same layer twice must not rely on this.
- Cancelled 1-row slot (A12): set `flags = 0, keep = 0`: nothing is written. Cancelled multi-row slot: `keep = 0`.
- In-place slots shift hist from `L.m` directly (prep does not stage m for them), so `L.m` must stay unchanged until
  the layer's window kernel has run (true when the next layer's product writes it after its own wait).
- Everything is graph-capturable, allocates nothing, and every CTA executes `griddepcontrol.wait` before it exits
  (completion stays transitive along the PDL chain). One `Layer` per layer per bucket; per-round values only through
  the Slot table.
- **`chunk()` (new, beside prep + window, which still work for prompts).** One launch per layer per prompt chunk of any
  length (tested to 4,096 rows): `Slot{row0, nrows, state}` per sequence; `flags` and `keep` are ignored (every row is
  kept); `stage` and `qs` are not touched and may be null. Same S-before-wait contract as the window; hist is read by
  both CTAs of a cluster before either shifts it, so the cluster launch (attribute set inside `chunk()`) is required.
  Bit-identical to prep + window with `kInPlace` and to decoding the same tokens one by one. Needs `L.m` unchanged
  until the layer's chunk has run (as for in-place windows).
- **16-bit output (`Layer::out16`, `ld_out16`, 2026-12-08).** When set, the norm stores r rounded once (RN, `cvt.rn.bf16x2`)
  to bf16 there instead of f32 rows in `out`: the input of out_proj (K0 or K8 tiles) exactly as `prod_round_rows` made
  it, so the engine's chunk graph has no rounding pass after the scan (40 passes per chunk with qsa, 17 ms per
  4,096-row chunk) and writes half the bytes. Window and commit never set it.
- **Progress words (`Layer::done`, 2026-12-09).** Chunk mode only: the scan publishes its finished rows for a
  row-gated out_proj ("Out product behind the scan" below). Null: nothing is stored.
- `tune::` (test-only variants) is gone; the engine never used it.

## Lazy commit (2026-12-08)

The kept rows of a window are replayed by the slot's next window instead of a commit pass, so a drafted round passes
over S twice (the window reads it, replays the previous round's kept rows and writes it) instead of three times
(window read, commit read + write).
- `Layer::stage_b`: a second staging buffer. `Slot::buf` says where the window's own rows go (0: `stage`, 1:
  `stage_b`); the slot's pending rows are in the other buffer: `pkeep` rows (0: none), the first at window row `prow0`,
  the second at `prow0 + palt` (1, or for a taken leaf `nchain + take - 1`), the others at `prow0 + i`. All
  host-written, read before the wait.
- prep: a row's conv taps before the slot's first row are the last three of (hist, the pending rows' staged m): the
  history the commit would have left.
- window: the pending tiles run first, through `step<false>` (the commit's arithmetic), BEFORE `griddepcontrol.wait`:
  their inputs (the other buffer) and S come from earlier launches and no kernel of this launch touches this layer's S.
  Then S is stored (unless the slot is in place: it stores once at the end), the wait, the own rows as before. At the
  end, after the wait (prep of this launch has read hist), hist <- the last three of (hist, pending m, and for an
  in-place slot its own m). A slot with `nrows = 0, pkeep > 0` only commits: a flush entry.
- `flags` of a window slot is read before the wait now (host-written in the engine).
- The log ("Log" below): `nlog`, `lput` are host-written and read before the wait; log rows are read and appended
  before the wait too (no kernel of the launch reads the rows it appends). With `lput` the host keeps `nlog + pkeep`
  within the log's rows.
- Bits: the replay is the commit's step on the same staged rows in the same order, so S and hist equal the commit's
  (`kern_gdn_tests check` section 7: window pairs with every kind of pending set, in place, flush entries, a taken leaf,
  two slots).
- The engine's side (src/engine README "Lazy GDN commit"): the buffers alternate per window; slots with pending rows
  that are not in a window get a flush entry in it; a flush graph (30 windows on flush entries) before anything reads
  the state directly.

## Log (docs/LEVERS.md 57, 2026-12-22, branch pr-l57)

With the lazy commit a drafted round still passes over S twice: the window loads it, replays the previous round's
kept rows and stores it again. The log saves most of the stores. The kept rows of a few rounds stay in a per-slot log
(`Layer::log`, rows of kn, v, dec and beta at the staged row's offsets, no m), and the state block keeps S from before
them. Each window replays the log rows and then the pending rows, all before `griddepcontrol.wait`. With
`Slot::lput = 1` it then copies the pending rows into the log behind the others (log row i = replay row i) and does
not store S. With `lput = 0` it stores S as before and the log is empty afterwards. The host decides: lput while
`nlog + pkeep` < the log's rows (src/engine README "GDN log"). hist is shifted at once, as before (the pending rows'
m), so a log row never needs its m and prep is unchanged.
- Bits: a replayed log row is the same `step<false>` (+ `round_s` for 16-bit S) on the same staged values as the
  replay of a pending row, so S after the replay is the state the old lazy window stored. The stored S at a log
  boundary is the state the old path stored at that row. So the bits are those of single-row decoding, with f32 and
  with 16-bit S.
- The producers load replay row i from the log (i < nlog) or the pending buffer, in mixed tiles. With lput the
  producer warps write the rows they just loaded: kn by the even value head of a key head pair (the odd head has the
  same bits), v and dec / beta by every head. That is 24.8 KB per row and layer, against 2.2 MB for a store of S and
  hist.
- `nrows = 0` entries work as before (a flush): `nlog > 0` alone also flushes. Chunks and commit ignore the log, so
  the engine folds it into S before a chunk (`flush`).
- Test (`kern_gdn_tests check` section 8, 30 runs and 325 windows per layer): runs of drafted windows (W 1..17, keeps
  0..W, rejected rows, in-place and non-in-place one-row rounds, cancelled windows) with Tl 1, 4, 8, 16, 33 and 48 log
  rows. Every row equals single-row decoding. After each append the state block holds S of the last store and the
  current hist; after each store and each in-place row it holds the single-step state. The flush entries at the end,
  with and without pending rows, also give the single-step state. Also covered: a taken leaf through the log, two
  slots (one a flush entry appending to its log), and 16-bit S (bf16) against its own single-row run. 2,720 checks
  per layer, all passed.

Timing (`kern_gdn_tests log`: decode rounds of prep + window, 30 layers, the steady cycle of buffer parity and log
fill as one graph per round; each round keeps K rows per slot; us per layer and round; Tl 0 = no log, which is today's
lazy commit, and its 1-row rounds run in place):

| slots x rows, keep | Tl 0 | Tl 8 | Tl 16 | Tl 24 | Tl 32 | stores per round at 16 | rows replayed per round at 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 x 1, 1 | 18.70 | 11.12 | 10.86 | 11.39 | 12.15 | 0.06 | 8.5 |
| 1 x 6, 4 | 22.74 | 21.02 | 20.28 | 20.90 | 21.36 | 0.25 | 10.0 |
| 1 x 8, 6 | 24.78 | 23.00 | 23.04 | 23.19 | 24.71 | 0.33 | 12.0 |
| 4 x 1, 1 | 72.24 | 43.33 | 42.78 | 45.54 | 48.13 | 0.06 | 8.5 |
| 4 x 4, 3 | 84.98 | 62.87 | 61.03 | 63.64 | 68.57 | 0.17 | 10.5 |
| 8 x 1, 1 | 148.18 | 87.23 | 91.21 | 98.43 | 107.42 | 0.06 | 8.5 |
| 8 x 4, 3 | 181.96 | 141.13 | 142.72 | 147.34 | 163.12 | 0.17 | 10.5 |

So the stores were the cost: replaying 10 rows instead of 3-4 costs far less than storing 2.2 MB per slot and layer
(at 1 slot x 1 row, the in-place store after the row was on the critical path: -42 %). 16 rows is the best or close
to it everywhere (Tl 8 is 1-4 % better at 8 slots), so the engine uses 16. These rounds have no products around the
scan; how much of it a served round sees is in src/engine README "GDN log". A second run 25 minutes later
(`kern_gdn_tests speed`) gave Tl 0 / 16: 1 x 1 19.10 / 11.12, 8 x 1 146.02 / 87.78, 8 x 4 177.05 / 134.84.

Not done: the lever's other half, "decode, a draft of 8 and a 4,096-row chunk give the same bits" with gdnc. The
chunked form `chunk_wy` is not bit-identical to the serial step, and a read with it already differs from decoding
(`prompt_gdnc` is a deliberate exception to A1). Equal bits would need the decode windows to run the WY arithmetic too,
on runs aligned to positions mod 16. That changes every decoded token's bits against master, so it is not exact in
the sense the identity tests use. Not built.

## Leaves (the draft tree, M9)

A decode slot may end with `nleaf` (<= `kMaxLeaves` = 2) leaf rows: further candidates for the position of row 1,
children of row 0, invisible to every other row. Slot rows are `[0, 1 .. nchain - 1, leaf 0, leaf 1]` with
`nchain = nrows - nleaf`.
- prep: a leaf's conv taps are (hist, row 0): it treats itself as the slot's row 1 (`pos = 1`), so its own m is
  its tap 0, row 0's m tap 1, then hist. Chain rows never see a leaf.
- window: the scan steps in the order `seq_row(i)` = row 0, the leaves, then rows 1 ..: a leaf's output comes from
  the state after row 0, through `step_leaf` (the same operations and rounding as `step<true>`, the new state in
  temporaries, so S stays the state after row 0 for the next leaf and for row 1). The producers load the rows in
  that order; norm and r go to the right rows.
- commit: `take = 0` replays rows 0 .. keep - 1 as before; `take = k > 0` (written by the accept after the wait,
  then keep = 2) replays row 0, then leaf k - 1, and shifts hist with the same mapping. So a taken leaf leaves the
  bits of decoding [row 0, leaf] one by one (tests/forward `tree_tests`: state fingerprints equal).
- `nleaf` is read before the wait (host-written), `take` after it. Chunks and in-place slots: `nleaf = 0`.

## Measured (2026-12-08, `kern_gdn_tests speed`, GPU otherwise idle)

GPU: 48 SMs at 2.55 GHz while busy, plain read 280-288 GB/s, FP32 ~119 FMA per clock and SM (packed
`fma.rn.f32x2` gives the same: sm_121 has no FFMA2, ptxas splits it). 30 layers in one CUDA graph with PDL, layer-0
weights, best of 20, per layer, three runs (before = the kernels of the morning, same test):

| N rows (1 slot) | prep + window | window alone | commit (keep N) | round | before: round (window alone) | byte model |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (in place) | 19.2 us | 19.5 | - | 19.2 us | 19.4 | 15.5 us |
| 4 | 12.4 us | 9.3 | 20.6 us | 33.0 us | 34.4 | 23.2 us |
| 8 | 15.8 us | 11.0 | 22.0 us | 37.8 us | 39.1 (13.8) | 23.2 us |
| 16 | 21.0 us | 15.1 | 25.0 us | 46.0 us | 48.9 (19.1) | 23.2 us |
| 32 | 33.4 us | 22.9 | 30.2 us | 63.5 us | - | 23.2 us |
| 4 slots x 1 | 73.5 us | 72.5 | - | 73.5 us | 72.0 | 61.9 us |
| 4 slots x 4 | 38.4 us | 34.2 | 76.2 us | 114.6 us | 120.2 | 92.8 us |

Prompt (`prompt_speed`: 4 layers, one sequence, chunk of C rows in place, best of 5-10, per token and layer):

| C | prep + window | chunk | chunk, 30 layers | before |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.83 us | 0.70-0.71 us | 21 us/token | |
| 256 | 0.81 us | 0.56 us | 17 us/token | |
| 1,024 | 0.73-0.74 us | 0.50-0.51 us | 15 us/token | ~1.0 us (30 us/token) |
| 4,096 | 0.72-0.75 us | 0.52-0.56 us | 16-17 us/token | |

Byte model: window reads S + hist (2.2 MB), in place also writes them; commit reads and writes them. For a prompt the
floor is m, z in and r out, 64 KB per token and layer = 0.23 us (7 us per token for 30 layers at 280 GB/s); design
A16's ~2 us per token is below even that.

### Why the scan is built like this (Nsight Compute, SASS)

- Each row now costs ~0.5 us (window) and ~0.33 us (commit) on top of the state traffic (was 0.65-0.75 and 0.40-0.48).
  The rest is issue-bound: per row a consumer warp issues ~373 instructions (4 FP32 ops x 64 state values, the loads of
  kn, qs, the shuffles), two consumer warps per scheduler. Measured on this GPU, FFMA issues at only 0.33-0.39 per
  clock and scheduler when its 3 operands are distinct vector registers, 0.5-0.6 with 2, 0.63-0.86 with 1 (register
  reads, not FMA units, are the limit). Four columns per thread let one kn / qs register feed four FMAs in a row; the
  decay, read, write and output passes cannot be merged without changing the arithmetic (each is 1 op per value).
- What was slow before, and the fix: (1) the q-lanes read shared memory with a lane-&3 pattern, 4 wavefronts per
  LDS.128 (now high lane bits: 2); (2) rows were staged synchronously with `__syncthreads` (long-scoreboard 21% of
  stalls): now 4 producer warps fill a double-buffered tile of 8 rows while 8 consumer warps step the previous one
  (named barriers FULL / EMPTY), and the producers also do the norm; (3) 32-long dependent FMA chains: now 4
  accumulators; (4) a rolled row loop moved the state through ~48 MOVs per row: the tile loop is unrolled.
- Chunk: the producers were the limit (consumers waited 26-35% at FULL): every `__fdiv_rn` (in each sigmoid) has a
  slow-path branch, and each branch ends a block the scheduler cannot overlap, so the 32 sigmoids of a tile ran as
  serial latency chains. Now branch-free (below) and done for all 8 rows at once: 0.81-0.98 -> 0.50-0.56 us per token.
- Not done: only 32 of the 48 SMs work (one value head per CTA; the norm needs the whole head); the q, k conv was done
  by both CTAs of a key head (shared through DSMEM since 2026-12-16, "q / k once per key head"); 8 producer warps
  (512 threads caps registers at 128, the consumers use ~127).
- The scan kernels compute the FULL / EMPTY barrier ids (`kBarFull + b`) in a register, so ptxas reserves all 16
  named barriers (`EIATTR_NUM_BARRIERS 16`; src/kern/prod README "Barriers"). That alone allows one CTA per SM, but
  384 threads x 127-168 registers (49-64 K of the SM's 64 K) allow only one anyway: constant ids would change
  nothing, so the scan kernels keep them.

### Sigmoids

`sigm_n` computes 1 / (1 + e^-x) for N values with `rcp_in_range`: MUFU.RCP and two Newton steps, the fast path of
`div.rn` with a = 1. For every float d in [1, 2^126) it equals `__fdiv_rn(1, d)` bit for bit (checked exhaustively on
this GPU, all 2^32 x: 3,257,838,673 in range, 0 differences); one branch per batch falls back to `__fdiv_rn` when any
d is outside (x < -87 or NaN). Same bits as before in prep, window, commit and chunk.

## Out product behind the scan (2026-12-09, branch pr-gdnov)

`chunk()` runs 32 CTAs (one per value head) on 32 of the 48 SMs; the engine's out_proj (K8 or BF16 tiles, 2048 x 4096)
used to start only when the whole scan had ended. Now `Layer::done` (chunk mode only, optional) makes the scan
publish its finished rows, and the engine runs out_proj behind it as a row-gated product (src/kern/prod README
"Row gate"): its first tiles run on the 16 idle SMs while the scan goes on, the rest on all 48 after it.
- The CTA of slot s and head h stores (release, gpu scope) the absolute end row of the rows whose r it has written at
  `done[32 s + h]`, every 64 rows (`kPublishRows`) and `kRowsDone` (0x40000000) after its last tile, by producer warp
  3 lane 0 after the barrier that follows every producer's norm stores. An idle slot stores `kRowsDone` at once.
- The words must be zero at the launch; the gated product zeroes them again at its end. A launch with `done` set
  must be followed by exactly one gated product reading those words (the engine's chunk graph).
- Bits unchanged (the scan's arithmetic is not touched; the product is the same tiles). `kern_gdn_tests check`
  section 6 runs its 3-slot launch (two chunks and an idle slot) with `done` set: rows and states as before, every
  word `kRowsDone`.

Measured (nsys, `forward_tests prompt speed 4096 reps=3`, stage-2 set + moe_y, base master int23 and new back to
back, medians over 90 GDN layers, per layer of 4,096 rows): scan 2,352 -> 2,601 us, out_proj after the scan's end
1,062 -> 271 us, in_proj end to out_proj end 3,347 -> 2,807 us (-16 %); per token: scan 17.2 -> 19.1 us, out_proj
on the critical path 7.8 -> 2.0 us, both 24.5 -> 20.6 us. The chunk 713 -> 692 ms (-3 %). The scan's own slowdown is
a clock step, not interference: in every new profile the first 6-9 layers of chunk 0 scan at the base's 2,320 us,
then every scan steps to 2,600-2,700 us and stays (tensor work on 16 more SMs during the scan draws more power).
Publishing every 8-row tile from producer warp 0 (each a gpu-scope release on a producer that feeds the consumers)
or every 64 rows from warp 3 made no difference. End to end: see src/engine README "GDN out_proj behind the scan".

Not done / tried: the persistent 48-CTA tile kernel behind the gate (its CTAs own fixed jobs spread over all rows,
and the 32 that find no free SM hold 2/3 of the work until the scan ends: nothing gained; one CTA per tile in
row order instead, without the cross-job cp.async pipeline (its cost not measured apart); the scan on all 48 SMs
was tried before (branch pr-gdn, "Chunk on all SMs" there: +0.5 %, within noise).

## q / k once per key head (2026-12-16, built in 09588c7 / readgap7; tested exact, no speed number of its own)

The two CTAs of a `chunk()` cluster (value heads 2 kh and 2 kh + 1) used to compute the same q and k of key head kh
twice: producer warps 0 and 1 of each ran the conv, SiLU and L2 norm. Now (docs/research/basalt-0.8-gdn.md R3) warp 0
of cluster rank 0 computes q and warp 1 of rank 1 computes k; each stores its rows into its own stage and into the
sibling's (DSMEM, `st.shared::cluster`). The sibling's warp of the same index waits instead of computing, then arrives
on FULL as before, so the consumers and the rest of the pipeline are unchanged. Per stage two mbarriers per CTA: `in`
(32 releasing arrivals, one per sender lane after its stores; the receiver waits with acquire, parity = (t / 2) & 1)
and `back` (one arrival from the sibling's receiver after its EMPTY barrier, only for tiles that will be refilled, so
no arrival reaches a CTA that has left; the sender waits on it before it overwrites the sibling's stage). The
barriers are initialised before a cluster barrier at the start of the kernel.
- Exact: the same functions on the same values (conv weights and hist of key head kh, the same m rows) in the CTA
  that computes them; the other CTA receives the bits. On readgap7 `kern_gdn_tests check` (PASS 4,062) and
  `forward_tests prompt identity short long` (PASS 57) showed no difference (docs/research/basalt-0.8-plan.md).
- Expected gain: one of the three conv + L2 producer jobs per CTA is gone (producers ~16.5 % of the scan's issue
  slots, research note estimate 0.3-1 us per token). Not measured on its own: an A B B A against
  `NIBBLER_GDN_KSHARE=0` is not recorded.
- The only chunk form since 2026-12-22: `NIBBLER_GDN_KSHARE=0` and the old form it launched were removed.

## Chunked form on tensor cores (2026-12-16, built in 1e158b5, measured; engine `prompt_gdnc`, default off)

docs/research/basalt-0.8-gdn.md R1, plan step 2 item C. `chunk_wy()` takes the same `Layer` and `Slot` table as
`chunk()` (outputs r / out16, o_debug, S, hist, the snapshot inside the chunk, the progress words of the row-gated
out_proj) and the same launch contract (S loaded before the wait, clusters of 2 for hist), but
runs the delta rule in the chunk form of spec 02 4.4: runs of 16 rows, per run and value head from the state S0 at its
start, with G_t = dec_0 .. dec_t and P[t][s] = dec_{s+1} .. dec_t (products of dec, never quotients; 0 above the
diagonal):

- X_Q = Q S0, X_K = K S0 (one product [Q; K] S0, 32 x 128 x 128); R = V - diag(G) X_K;
- D = T R with T = (I + A)^-1 diag(beta), A[t][s] = beta_t P[t][s] (k_t . k_s) for s < t: forward substitution in f32;
- O = diag(G) X_Q + M D with M[t][s] = P[t][s] (q_t . k_s) for s <= t;
- S = G_15 S0 + K^T diag(P[15][.]) D, accumulated into the f32 state by the mma itself (the state is never rounded,
  only the operands of its increment).

Layout: one CTA per value head (32 CTAs, as `chunk()`), 8 consumer warps own the state transposed (S^T[j][i], warp w
the value columns 16 w .. 16 w + 15) as f32 accumulators of m16n8 tiles, 64 floats per thread. A pair of accumulator
tiles is exactly the A fragment of an m16k16 product, so the state turns into its f16 operand with 32 conversions per
run and no shuffles. Per run and warp: 32 mma for [Q; K] S0, 2 for D, 2 for O, 16 for the update (m16n8k16 f16, f32
sums); q and k by ldmatrix, K^T by ldmatrix.trans. 4 producer warps: warps 0..2 run conv + SiLU (+ L2 norm, as f16)
of q, k, v from a 3-stage cp.async ring of m rows (8 rows per stage, so two stages are always in flight), warp 3 the
gates and P; then warp 0 builds M (QK^T on mma), warp 1 T (KK^T on mma, the solve in f32 on 16 lanes); all four do
the gated RMS norm of the run before last (z loaded before they wait) and r leaves once, as bf16 (out16) or f32.
Everything per run stays in shared memory (two stages: q, k as f16, v and o as f32, T, M, P, G, beta); nothing goes
through DRAM but m, z in and r out.

- Padded rows of the last run get q = k = v = 0, beta = 0, dec = 1: d = 0 and they change neither the state nor any
  row. The snapshot (Slot::snap = k) is the run's state after row k - 1: G_k S0 + K^T diag(P[k][.]) D, 16 more mma
  into temporaries, once per chunk; its hist as in `chunk()`.
- Why f16, not BF16: the same mma rate, 10 instead of 7 mantissa bits. Ranges: |S| <= ~1.2, q and k are normalised, R
  and D are of the size of v (spec 02 4.7). The state operand is one f16 half. A second form that added the rounding
  rest of S0 as a second f16 operand (hi + lo, `NIBBLER_GDNC_SPLIT=1`: nearly f32-exact reads of the state for 32
  more mma per run and warp) was never served, as the gate never needed it (removed 2026-12-22).
- Not exact: a read with it is no longer bit-identical to `chunk()` or to decoding, and differs from a read cut into
  other chunks (the run grid starts at each chunk's first row). The same launch gives the same bits (fixed fragment
  and summation orders). Decode, windows and commits keep the serial scan.
- Cost model (estimates): the products are ~0.9 M multiply-adds per run and head, under ~1.4 us per run on the tensor
  cores of one SM; the producers issue ~2,000 instructions per warp and run. The floor is the bytes: m, z in and r out
  = 56 KB per row and layer (0.84 ms per 4,096-row layer at 272 GB/s).
  Against `chunk()`'s 2.25-2.6 ms per 4,096-row layer that is ~1.4-1.7 ms less scan, of which the row-gated out_proj
  gives back part (it overlapped the long scan on the 16 free SMs). Expected 5-9 us per token of ~160 (3-6 % read
  speed), as the research note. Measured (src/engine README "GDN scan in chunked form"): 18.7 -> 8.5 us per token
  for 30 layers at 4,096 rows; reads A B B A +3.6-5.1 % (`prompt_r16` on both sides); the gate passes against F.
- Built: 168 registers, 60 bytes of spill stores in the producer path (the conv weights, reloaded a few times per run),
  none in the consumers' run. `kern_gdn_tests wy`: below.

Test (`kern_gdn_tests wy`, part of the default run): the fixtures' real rows in a shuffled order, from the FP64
reference state after 96 tokens, lengths 16, 37, 300, 1,000 and 4,096 with snapshots inside a run (21, 150, 997,
4,093) and at the end (16): r, o, S and the snapshot's S against
`chunk()` within 5e-2 of the largest value and 1e-2 rms (relative; errors printed), hist and the snapshot's hist
bit-identical, no row after the chunk written; the same launch twice bit-identical; two slots and an idle one in one
launch with progress words (all done, idle state untouched); from S = 0 against the FP64 fixture. Then the prompt
timing at 1,024 and 4,096 rows: chunk, chunk_wy.

### Value columns over more CTAs: measured, not built (2026-12-17)

The idea (from another engine, whose scan runs 128-256 CTAs of 16-32 value columns each): split each head's value
columns over 2 or more CTAs so that the scan uses all 48 SMs, not 32. Before building it we measured what it could
win with throwaway variants of `wy_kernel` (`kern_gdn_tests prompt 4096`, us per token and layer, same session,
order 0 1 2 3 0):

| variant | us/token/layer |
| --- | ---: |
| chunk_wy as built | 0.285, 0.285 |
| consumers do nothing (no tensor-core work, no state) | 0.271 |
| producers copy m instead of conv, SiLU, L2 norm, M and T | 0.257 |
| both: only the loads, the norm and the stores are left | 0.257 |

The kernel is limited by its loads and stores: 64 KB per token and layer in 0.257 us is 249 GB/s, against 284 GB/s
for a plain read. All of the consumers' work costs 5 % of the kernel, and that 5 % is the most a column split could
save. That is 0.4 us per token over 30 layers, about 0.3 % of a whole read, well below the 10 % drift between runs. It
would also cost a lot. One CTA fills an SM: 168 registers x 384 threads use the whole register file, plus 95 KB of
shared memory. So 64 CTAs would either run in two waves or need half the registers and shared memory each, and 48
SMs cannot share 64 or 128 equal CTAs evenly. Each slice would also redo the q and k conv, M and T, unless they
were shared through DSMEM. The out_proj that now runs on the 16 idle SMs behind the scan would lose those SMs too.
Not built.

### Decode: conv in the in_proj epilogue, not pursued (2026-12-17)

The other engine runs the causal conv and the history update inside its in_proj product. In our decode round the
conv is not a kernel of its own. It runs in `prep`, together with SiLU, the q/k L2 norm, the gates and the staging
for the lazy commit, and the history shift runs inside `window` / `commit`. Moving only the conv into the in_proj
epilogue would not remove any launch. `prep` would still be needed: the L2 norm needs all 128 channels of a head
after the conv, but an NVFP4 in_proj CTA owns only a slice of them, and the gates and staging remain. Moving the rest
of prep into the scan was measured on 2026-12-09 (`prep_window`, docs/research/decode-round-profile.md): -14 us per
round at 1 request, slower with more slots, dropped.

### Wide decode windows: the scan's share, no exact faster form (2026-12-17; the column split measured 2026-12-22)

The engine's wide copy rounds (src/engine README "Wide copy rounds") run `prep` + `window` on 64 or 128 rows. The GDN
family of such a round (`engine_wide_tests profile approx`, serving stage set; scan only and products only measured by
dropping the other part from the family graph, a throwaway build) splits as:

| rows | GDN family | prep + window | in_proj + out_proj (+ rounding) |
| ---: | ---: | ---: | ---: |
| 32 | 4.3 ms | 1.09 ms | 3.16 ms |
| 64 | 8.5 ms | 1.97 ms | 6.97 ms (K8 out_proj as two 32-row slices) |
| 128 | 9.9 ms | 3.81 ms | 6.70 ms |

So the sequential scan is 3.8 of the 9.9 ms at 128 rows (plus the lazy commit's replay of the kept rows in the next
round), not most of it. Its rows must stay in order: a row's state is the previous row's state after one step, and the
step's arithmetic (spec 02, S02 order, the fixed summation trees above) is what makes a row's bits independent of W.
The chunked WY form is faster but not bit-identical (`chunk_wy`, design A2 rejects it for the same reason), so it is out
for decode windows, where wide and narrow rounds must give the same tokens. The one exact lever left is the value
column split ("Value columns over more CTAs" above): columns are independent in the step, so 32 heads x 3 column
slices (96 CTAs, 2 per SM) would use all 48 SMs and could take the scan from ~3.8 to ~2.6 ms at 128 rows (~2 % of the
round), at the cost of a second kernel layout (the norm needs the whole head: a cluster exchange) and smaller CTAs.
Not built then; the engine instead sends 64-row K8 products to the int8 tiles (products 6.97 -> ~5.0 ms at 64 rows,
src/engine). Built and measured on 2026-12-22: slower, dropped (next section).

### Value columns over three CTAs in wide windows: built, exact, slower; dropped (2026-12-22, lever 13, branch pr-l13)

The split of the section above, built for the window kernel (`Layer::split`, used only in wide rounds): a cluster of 3
CTAs per value head, rank c with consumer warps 3c .. 3c + 2 of the 8 (rank 2's third idle; each warp its 16 columns,
the step unchanged) and 3 producer warps (6 warps per CTA, so two CTAs per SM keep 168 registers: with 4 producer
warps ptxas allowed 128 and spilled 800 loads in the step). Every rank loaded the whole rows; rank 0 alone loaded z,
appended the log and shifted hist, and normed each output row with the other ranks' o read through DSMEM (two
mbarriers per stage: "o ready" in rank 0, "o read" in ranks 1 and 2). The stage barriers took immediate ids: an id
computed in a register reserves all 16 named barriers and allows one CTA per SM (above). It was exact: `kern_gdn_tests
check` with every window in the split form passed all 5,440 checks (W 1..32, five slots, the lazy commit, the log with
16-bit S, leaves, two slots). No code is kept (the patch went with the lever's report).

`kern_gdn_tests wide` (30 layers, us per layer and round; one slot of N rows replaying the previous round's K kept
rows; split off / on alternating in one process, medians of 3-5 runs):

| N, K | prep + window: one CTA | split | window alone: one CTA | split |
| --- | ---: | ---: | ---: | ---: |
| 32, 32 | 56.0 | 76.4 (+36 %) | 36.9 | 46.4 (+26 %) |
| 64, 64 | 101.0 | 144.6 (+43 %) | 64.7 | 78.3 (+21 %) |
| 128, 0 | 145.9 | 199.2 (+37 %) | 82.5 | 110.5 (+34 %) |
| 128, 128 | 197.8 | 271.6 (+37 %) | 114.1 | 144.2 (+26 %) |

In the engine (`engine_wide_tests profile approx`, the serving stage set with Key16, the NVIDIA checkpoint, a switch
in `record` for wide rounds, runs off, on, off, on, off): GDN family at 128 rows 10.43-10.44 ms one CTA, 12.10-12.14
ms split (+1.7 ms); the whole 128-row window 61.3-62.4 / 63.0-64.1 ms; at 64 rows GDN 7.23-7.27 / 8.21 ms.

Why: the step is partly issue-bound per scheduler, not per SM. One split CTA alone on an SM (extra shared memory, so
96 CTAs run in two waves) steps 128 rows in ~63 us against the 8-warp CTA's ~84 us: one consumer warp per scheduler
instead of two is ~25 % faster per row. But two CTAs on an SM put 6 consumer warps on 4 schedulers, so at least two
schedulers carry two again, together with the producers of both CTAs (6 producer warps per SM instead of 4); every
CTA has a warp there, and a head runs at the pace of its slowest rank (the norm couples them at every tile). So no CTA
steps faster than today, and the extra producer warps and the coupling make it slower. No split shape escapes this:
256 consumer warps on 192 schedulers leave 64 schedulers with two, and one CTA per SM means two waves (+50 % window
alone). The window also takes every SM now, so prep's last wave and the window's start compete (prep + window loses
more than the window alone). Lighter warps (2 columns per lane, 3 half-warps per scheduler) would at best take ~1/4
off the consumers' part, with less operand reuse per FMA; not tried.

What does cost in a wide round besides the steps: `prep`. At 128 rows it takes 41.7 us per layer alone (1,024 CTAs,
3.6 waves), and it adds 63-67 us per layer to prep + window (148.5 against 81.7 window alone, K 0), ~1.9 ms per
128-row round: a window CTA (384 threads x 168 registers, a whole SM) can start on an SM only once every prep CTA there
has left, so its S load and its replay of the pending rows, both before `griddepcontrol.wait`, cannot hide prep. A
quick try (prep looping over rows in 16-64 CTA rows, same per-row code) was inconclusive: the loop itself made the
row-per-CTA form slower (41 -> 61 us), so the comparison says nothing about the original; not pursued here.

### Decode prep: the history taps before the wait (2026-12-21, lever 6, branch pr-lv6)

prep now finds its slot, loads the conv taps that lie before the slot's first row (hist and the pending rows' staged
m: written by earlier launches; this launch's window writes hist only after its own wait, when prep has ended) and the
gate weights (dt_bias, a_log) before `pdl_wait`; only the taps of the window's own rows (`L.m`, the product's output)
and `flags` wait. Not the 2026-12-09 fold into the scan: two kernels as before. `kern_gdn_tests` (all) PASS, 4,160
checks; prep + window in isolation N = 4 13.59 -> 11.51, N = 8 17.11 -> 15.52 us per layer, 4 slots x 4 39.6 -> 37.8.
In the round (CUPTI trace, src/engine README "Zero-byte kernels: shorter chains") prep fell 350 -> 176 us per round
and the scan rose 342 -> 486: at 1 slot both run at the byte floor (in_proj 14.2 MB + S 2.1 MB = 67.6 us per layer
against 68.5), so the scan's S load absorbs most of it. A B C C B A with and without this change: 0.1-0.4 % of the
round at 1 slot, -0.4 % (all lever 6 changes) also at 4 slots; kept.

## 16-bit state (`Layer::s16`, Ultra mode lever U10, 2026-12-22)

S can be stored as bf16 (`kS16Bf16`) or f16 (`kS16F16`): the first `kStateS / 2` floats of a state block hold
`S16[h][i][j]`, and the f32 hist follows (`state_floats(s16)`, `hist_offset(s16)`). The same layout is used for
`Layer::snap`. The step stays f32. The window, commit and serial chunk kernels round S in their registers after every
row (`round_s`), so a row's bits stay independent of W, k, the window position and chunk cuts, as in f32. `wy_kernel`
rounds at every 16-row run end. With `s16 = 0` nothing changes (`kern_gdn_tests` 4,160 checks). Engine side,
measurements and verdict: src/engine README "16-bit GDN state".

## The scan writes the out_proj input in decode windows (Ultra lever U11, 2026-12-22): dropped, no gain

The Nibbler-Ultra fork (78387d2) let the window scan write out_proj's 16-bit input rows itself, as `f16(bf16(r))` into
Z16 (`Layer::out16`, `out16_h`). That replaced `round_z` / `prod_round_rows_bh`, 30 kernels per round. The fork's
out_proj was NVFP4 (dense_w4). On master the default skip list (`kW4DefaultSkip`) keeps gdn_out in K8 with W8A8
activations. There `round_z` is already skipped (the quantization reads the f32 r), so the ported change never acts
in the served set.

The served-set equivalent was built and measured: the window scan writes out_proj's int8 group codes and scales into
Q8 / QS (`store_q8`, the `prompt_qfuse` path of the chunks, enabled for `kWindowMode`). The engine then calls `prod8g` /
`prod8g_rows` directly instead of `prod8g_quantize` + `prod8g`, which is 30 kernels fewer per round.
- Bits: exact. `nibbler-run --fingerprint` over 400 drafted tokens of a C++ prompt gave the same state (GDN, KV, PLE
  ring, DFlash ring) with and without it. `forward_tests drafted m5` passed 4 checks, golden 439/439, served set.
- Speed: `batch_probe rounds 60 slots=1,4 w=1,8,16`, A B B A (A = without), ms per round: 1 x 1 10.08 / 10.03 /
  10.03 / 10.02, 1 x 8 17.55 / 17.67 / 17.53 / 17.51, 4 x 1 16.35 / 16.37 / 16.19 / 16.22, 4 x 8 36.31 / 37.60 /
  34.53 / 35.36. That is no difference: under PDL the quantization kernels mostly overlap with the scan's tail.

Verdict: dropped. It is exact, but gains nothing measurable. Not kept as a switch either, because a lossless change
needs none. If gdn_out ever goes to NVFP4 (lever 53), the fork's one line in `convert_stage2`
(`g.L.out16 = Z16, ld_out16 = kValue, out16_h = true`, with `round_z` skipped) applies unchanged. It is the GDN twin of
the attention merge's `a.L.out16`.

## U24: prep in one wave at 32 rows (2026-12-22, docs/LEVERS.md U24)

The question was which serial "zero-byte" chains of a decode round could still be shortened, with the output bits
unchanged. It was measured with lab/ktrace (CUPTI; nsys 2026.5.2 still crashes every CUDA program on this machine,
even gpu_basics) and with bound probes (src/gpu/probe.h, `batch_probe rounds ... probes=skip:<kernel>`, served stage
set, nvidia checkpoint, A B B A A B B A inside one process).

| X skipped (its boundary kept) | 1 slot x 4 rows | 8 slots x 4 rows |
| --- | ---: | ---: |
| GDN prep | +0.7 % | **+2.2 %** (A 29.40-29.48 ms, B 28.78-28.85) |
| QSA merge | -0.4 % (nothing) | noisy |
| drafter attn_tc + attn_merge | +0.5 % | noisy |
| QSA pick + bound16 | +0.1 % (1 x 6: +0.8 %) | noisy |

At 1 slot the chains have little left to give, as lever 6 found: they sit beside byte-bound work under PDL. At 32K
context the QSA chain grows (per layer at ~6 rows: bound16 16, pick 18, attend 52, merge 18 us in the trace), but in
isolation (`kern_qsa_tests tdecode 32768 6`) merge takes 4.3 us and bound16 7.3. So in the engine their extra time is
the o_proj weight stream and the cold group keys, not their own chains. attend is byte-bound (the selected cells).

At 8 slots prep shows a real cost, and the trace says why. With 48 registers, 5 prep CTAs fit on an SM, so at 32 rows
(grid 8 x 32 = 256 CTAs, 240 slots) the last 16 CTAs ran as a second wave. The window grid launches only once every
prep CTA has started. So the window started at +1.7 us after in_proj's end (at 1 slot: -4.4 us), and its first wave
began loading S late. `__launch_bounds__(256, 6)` gives 40 registers (no spills, no local memory), and 256 CTAs then
fit in one wave. The code is the same, so the bits are the same.

| per GDN layer, 8 at once (ktrace `batch_probe same 8`, 2,130 layer instances, medians; A = 48 regs, B = 40) | A | B | B | A |
| --- | ---: | ---: | ---: | ---: |
| prep end after in_proj's end (us) | 15.2 | 11.6 | 11.3 | 15.3 |
| window start (us) | +1.8 | +0.1 | +0.1 | +1.7 |
| window end (us) | 175.6 | 172.5 | 168.7 | 171.6 |

So the window ends about 3-4 us sooner per layer, about 0.1 ms per round at 8 at once (~0.3 %). The traced round
spans (34.96 / 33.01 / 31.85 / 32.57 ms) drift too much with heat and the other GPU jobs to give a round number.
`kern_gdn_tests speed` (A B B A, us per layer): only the 256-CTA shape moves. 1 slot x 32 rows window + prep 39.35 /
38.02 / 38.07 / 39.55. Every other shape (1 x 1..16, 4 x 1, 4 x 4) is within +-0.5 %. Below 31 rows the grid already
fit in one wave, so 1-4 at once are unchanged.

Identity (RadixArk checkpoint), all passed: `kern_gdn_tests check` 4,062, `forward_tests golden` 3, `parallel identity`
22, `drafted code` 1, `cache identity` 43, `window short` 13,238, `engine_wide_tests single` 22; with NIBBLER_GDN16=1
`drafted m5` 4 and `parallel identity` 22.

Not done (measured, no gain worth the risk): the drafter's attn_merge loads all chunks' o up front (~2 us per layer,
but 3 -> 1 CTA per SM at 8 slots); a last-CTA or spin-wait merge in QSA attend / drafter attn_tc (saves only the
~1 us boundary; at 32K merge's engine time is o_proj's prefetch); pick across a cluster (exact but a large rework for
<= 0.8 %).

## Exactness of the prompt path (design A2, A16, section 16)

The design rejects the chunked WY / low-rank form ("breaks F4"): A16 makes the prompt path the token-serial scan, so a
token's bits do not depend on how the prompt was cut or on whether it was decoded. `chunk()` is that scan, bit-identical
(tested). The chunked form would not save arithmetic either (same multiply-adds per token); it only moves them onto
tensor cores (TF32 / BF16), which are not exact: spec 02 4.4 gives FP32 chunk-64 vs FP64 9.5e-7 against 7.0e-7 for
the recurrent form. Measured distance of this kernel's recurrence to FP64 is in Correctness below.

Because the scan is token-serial, the state after any row of a chunk exists in the registers. `Slot::snap` = k with
`Layer::snap` (2026-12-16) stores it there after row k - 1 (S) and at the end (hist of rows k - 3 .. k - 1): a
conversation snapshot inside a chunk (src/engine README "Snapshot inside the chunk"). One warp-uniform compare per row
in chunk mode; window and commit are not touched.

## Correctness (`kern_gdn_tests check`, real weights of layers 0 and 1, 96 tokens)

- Against the FP64 spec reference (`make_fixture.py`, which first reproduces the spec's test vector of 02 4.9 to
  1.9e-7), relative to the largest value: layer 0 r max 4.8e-7 / rms 3.3e-7, o 7.1e-7 / 4.4e-7, S 7.9e-7 / 7.2e-7;
  layer 1 r 3.9e-7, o 3.9e-7, S 5.3e-7; hist exact (the old order: r 5.3e-7, o 7.1e-7, S 8.9e-7). Layer 1 includes a
  head whose dec underflows to 0 in f32.
- Bit identity with single-row decoding: 322 windows per layer (W = 1..16 with every k = 0..W, W = 24 and 32 with 9 k
  each; with and without rejected rows after row k): every row's r and every state after the commit.
- A CPU twin of the step (std::fmaf in the kernel's order) on the GPU's staged rows: 65,536 o and 524,288 S values
  bit-identical.
- 5 slots in one window (keep 4, cancelled 1-row, idle, keep 9, 1-row in place) and two 40-row in-place prompt chunks
  (tile boundaries): rows and states bit-identical; idle and cancelled states untouched; padded rows not written.
- `chunk()`: 96 tokens cut into 8 chunks of 1..39 rows (state checked after each), one 96-row chunk, two slots and an
  idle one in one launch: r, o and states bit-identical to single-row decoding; unused rows not written.
- 675 checks per layer, 1,350 in all.
