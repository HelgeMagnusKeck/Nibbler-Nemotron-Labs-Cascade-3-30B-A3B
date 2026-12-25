# head - the stage-1 output head (spec 07 4.1 A9-A10 and 4.2, design A15 stage 1, A14 tie rule)

For 1..32 rows: the full BF16 lm_head product (248320 x 2048, 1,017 MB) to f32 logits, then per row the argmax,
the log-sum-exp and the k <= 32 largest logits with their log-probabilities. The final mixer that produces h
(spec 07 A1-A8) is not part of this family (it is a hyper-connection read: `src/kern/hc`).

Interface: `head.h` - `head(lm_head, xf, h, ldh, ncap, n_live, k, out, scratch, stream, pdl)`,
`head_select(...)` (selection only, on logits already in `out.logits`, e.g. after penalties),
`head_scratch_bytes()` (1.1 MB), `head_matrix()`.

## Kernels (three PDL launches, graph-capturable, no allocation)

1. `prod()` with `head_matrix()`: BF16 K0, K-plan `prod_chains` = 1 chain (15,520 tiles already fill the GPU), so
   each logit is one ascending-k mma chain over 2,048 values. h is f32 (rounded to bf16 at the mma input) or bf16
   (`XFmt::x16`). Logits go to `out.logits [ncap][ldl]` and stay there for the sampler.
2. Chunk kernel, one CTA of 128 threads per (row, chunk of 1,940 ids; 128 chunks): chunk max and argmax and the sum
   of `expf(z - max)` (per thread in id order, 32-lane butterfly, then `(w0 + w1) + (w2 + w3)`).
3. Select kernel, one CTA of 512 threads per row, thread c < 128 = chunk c: argmax and max over the chunk maxima,
   `lse = M + logf(sum_c csum_c expf(m_c - M))` in the same fixed tree; then the top-k by a threshold screen: L =
   the k-th largest chunk maximum bounds the k-th largest logit from below, so the top-k are among the values >= L,
   all in chunks whose maximum is >= L. Those values are gathered (any order, up to 2,048) and each is placed by
   its rank in the total order (value desc, id asc), so the result does not depend on the gathering order. More
   than 2,048 values >= L (near-constant rows) take k rounds of a block argmax instead. `top_logprob = top_logit -
   lse` (f32).

Every order depends only on the id layout, so a row's results are the same bits whatever n and the other rows.
Ties: larger value first, then the lower token id (design A14; argmax = torch's first index, S07 B3). The top-k
returns exactly k ids; logits equal to the k-th that lie beyond it (spec 07's "every logit equal to the 20th")
are not listed - the sampler, which has the full row, must count them if it wants the reference's T20 set.

## Tests (`tests/kern/head`, `kern_head_tests [all|check|speed]`)

Real lm_head; h = 32 bf16 rows of norm about 105 (spec 07 3.3), row 9 = row 4.

- Logits of rows 0, 7, 31 (744,960 values) against a CPU double sum: max error 5.1e-7 of sum|p| (bound 1.6e-5).
- Selection of 32 rows, k = 20, against a CPU sort of the GPU's logits: argmax, top-k ids, logits and logprobs
  exact; |lse - CPU double| <= 6.4e-7.
- Tie rule on logits in steps of 1/4 (as bf16 logits have), a constant row, the maximum at the last id and 128
  equal maxima at chunk starts; k = 32, 7, 0: exact.
- Rows identical to the row alone: n = 1..32, permuted, f32 input rows, n_live 13 of 32 (logits, argmax, lse,
  top-k of 122 rows): 0 differences. A PDL graph of two calls sharing the scratch equals plain launches.

## Speed (graph of 6 calls, k = 20; raw read of the lm_head 285 GB/s)

| N | us / call | GB/s | % of raw | selection alone |
| --- | --- | --- | --- | --- |
| 1 | 3,682 | 276 | 97 % | 9 us (was 22) |
| 2 | 3,644 | 279 | 100 % | 11 us (was 32) |
| 4 | 3,654 | 278 | 100 % | 15 us (was 46) |
| 8 | 3,696 | 275 | 99 % | 20 us (was 72) |
| 16 | 3,866 | 263 | 94 % | 26 us (was 123) |
| 32 | 4,024 | 253 | 91 % | 111 us (was 230) |

Byte model: 1,017 MB at 280 GB/s = 3,633 us. "Selection alone" re-runs the selection on the same logits: up to 16
rows (16 MB) they stay in L2; at 32 rows the chunk kernel's read of 32 MB of logits from memory is most of the
111 us. Fusing the chunk statistics into the product's epilogue would remove that read; stage 2's two-plane head
(A15) replaces this path.

## Stage 2: two byte planes (`head2.h`, `head2.cu`; design A15 sec. 9, spec 07 7.2)

**Format.** `head2_convert(lm_head, table, stream)` turns the BF16 lm_head in place (same 1,017 MB buffer, one copy)
into int16 fixed point per vocab row: code c = 256 h + l, |c| <= 32639, scale s_v = amax_v / 32639 (f32). Tile T
(16 rows) at T * 65,536: high plane [16][2048] then low plane [16][2048], bytes offset binary. The table
(`head2_table_bytes()` = 1,986,560 B, separate allocation) holds {s_v, e2_v}, e2_v = sqrt(sum l^2) rounded up. Both
planes decode exactly to f16 in registers (byte_perm into 0x64xx, subtract 1152); f16 x f16 mma, f32 accumulation in
the canonical K order (one chain, k ascending; high and low plane in separate accumulators). Weight error per row
||q - w||_2: median 2.8e-5, max 1.5e-4.

**Screen.** Pass 1 reads the high plane only (508.6 MB): a_v = s_v * 256 (h . x). Bound |z_v - a_v| <= eps_v =
s_v (min(e2_v ||x||_2, 128 ||x||_1) + 2.14 ||x||_1) (low plane by Cauchy-Schwarz or Hoelder, plus every f32 rounding
of both chains; all rounded up). The epilogue of pass 1 folds lo = a - eps and up = a + eps into per-chunk maxima (485
chunks of 512 ids). tau = the K-th largest lo (bitonic sort of the chunk maxima, then the ids of the chunks above);
every id with up >= tau is rescored with both planes (z_v, the full pass's exact bits) and ranked (value desc, id asc).
Any id of the exact top-K has z >= z_(K) >= tau, hence up >= tau: none is dropped. More than 2,048 candidates, or a
row flagged in `full_rows`, runs the full two-plane pass plus `head_select_rows` (exact lse and log-probabilities).
Per-row K via `k_row` (greedy 1). A row's bits never depend on the other rows (A1).

**tau kernel at 1-8 rows (2026-12-09, branch pr-fuse2).** One CTA per row and fully serial in the decode round (nsys,
1 request, approximate head C = 128: 50.6 us exclusive, no overlap with anything). Its gather of the qualifying chunks'
ids did one dependent L2 round trip per chunk (128+ chunks per row at K = 128); now thread c takes id c of 8 chunks at
once (loads first, then the compares and the atomics), and the rank pass reads the candidate list once for all of a
thread's (up to 4) candidates instead of once per candidate. 50.6 -> 34-37 us per call. Same tau: the candidates'
order in the list came from atomics before too, and the rank is a total order (value, then id), so the K-th is the same
element (`kern_head2_tests approx`: screened == masked full, kept logits == the exact pass, rows == the row alone).

**tau kernel, second pass (2026-12-21, lever 6, branch pr-lv6).** Still the longest serial kernel of the head in the
decode round (own CUPTI trace, src/engine README "Zero-byte kernels: shorter chains"): 34.9 us per round at 8 rows
plus 32.7 at 4 rows. Two chains shortened: the gather takes 32 ids per thread at once instead of 8 (nq / 8 dependent L2
round trips became nq / 32), and the rank pass (cnt x 4 dependent compares per thread) became a bitonic sort of the
list in shared memory, padded to a power of two with (-inf, id 0x7fffffff), best first by `better` (value desc, id
asc); tau = element K - 1, the same element as the one with rank K - 1, so the same bits. Same session, base -> new:
34.9 -> 28.8 us (8 rows), 32.7 -> 27.0 (4 rows); in the first trace 35.5 -> 25.9 and 32.3 -> 24.4. `kern_head2_tests
check`: all checks ok; `approx`: 4 CHECK ok (C = 32 / 64 / 128 screened == full masked bit for bit, rows alone equal;
argmax differs 0 of 10,016, top-K 0 / 0 / 2 of 3,360 / 3,328 / 3,328 as before).

**Calls.** `head2` (top-k, argmax; lse/top_logprob NaN on screened rows), `head2_scores` (pass 1 only; with
`head_select` k = 16: the drafter's candidates from the high plane), `head2_rescore_ids` (exact z of given ids, same
bits as the full pass), `head2_full`. Scratch `head2_scratch_bytes()` (1.88 MB).

**Tests** (`kern_head2_tests [all|check|speed|sweep|prof|approx|mask|bits] [rows]`, rows = head_screen rows, default 10016; `mask`: section "Masked rows" below; `bits`: "Bitmask rows"): conversion
vs host reference (all 248,320 rows); logits vs BF16 head (64 rows: max |dz| 0.035, argmax 64/64, KL max 2.3e-5) and
vs float64 (34 real rows of spec 07: two-plane 0.0041, BF16 0.029); head_screen 10,016 rows K = 1, 20, 32: 0 differ,
0 fallbacks (rescored per row K = 1 median 3 / max 185, K = 20 median 187 / max 729); per-row K; fallback rows; row
identity (n = 5, 32 permuted, n_live, bf16); PDL graph; rescore_ids; drafter overlap (98% of top-16 ids, first id
32/32).

**Speed** (graph of 6 calls, best of 5, 2026-12-08, same session as the stage-1 head):

| N | stage-1 head | head2 k=20 | head2 k=1 | pass 1 alone | full two-plane |
|---|---|---|---|---|---|
| 1 | 3664 us | 1927 | 1922 | 1896 (268 GB/s) | 4578 |
| 2 | 3661 | 1929 | 1911 | 1881 | 4575 |
| 4 | 3687 | 1932 | 1908 | 1882 | 4536 |
| 8 | 3707 | 1994 | 1938 | 1897 | 4500 |
| 16 | 3843 | 2143 | 2076 | 2033 | 3988 |
| 32 | 4002 | 2274 | 2158 | 2072 (245 GB/s) | 4125 |

Pass 1 is persistent (tiles claimed by an atomic counter, double-buffered loads of 8 x 64 values); one CTA of 4
warps per SM up to 8 rows, two above (`sweep` mode measures the shapes).

## Lighter screen: measured, does not pay (2026-12-09, `head2_study`, host only)

Idea (docs/research/decode-techniques.md item 2): screen on the drafter's 286 MB NVFP4 head copy or a 2-bit copy
(~127 MB, RAD's Q2U) instead of the 508.6 MB high plane, with a provable bound b_v >= |(q_v - s_v) . x| so the
rescored top-K stays exact. `tests/kern/head/head2_study.cu` counts the ids such a screen leaves on the 34 real h of
spec 07 (x rounded to f16). ||q - s||_2 per id: NVFP4 median 0.068 (max 0.17), 2-bit 0.27 (0.66). Bounds: cs =
||e|| ||x|| (TensorFold's form), blk = Cauchy-Schwarz per 8 blocks of 256, out = the 32 largest dims of x exact plus
Cauchy-Schwarz on the rest. Threshold: head2's (K-th best lower bound) or TensorFold's (K-th best exact value of the
2K best screened ids). Survivors per row, median / p90 / max:

| screen, bound | K = 1, head2 threshold | K = 1, exact seeds | K = 20, exact seeds |
|---|---|---|---|
| high plane (today) | 3 / 10 / 15 | - | (head2 threshold) 135 / 366 / 421 |
| NVFP4, cs | 167,696 / 248,265 / 248,292 | 344 / 5,290 / 20,311 | 28,885 / 130,718 / 140,886 |
| NVFP4, blk | 148,440 / ... | 274 / 3,684 / 13,637 | 28,243 / 129,419 / 137,694 |
| NVFP4, out | 19,349 / ... | 81 / 783 / 5,063 | 12,708 / 86,591 / 104,440 |
| 2-bit, any | all 248,320 | 247,201+ | all |

The NVFP4 error is ~7x the high plane's, and the logits near the top are dense, so the worst-case (Cauchy-Schwarz)
bound keeps thousands of ids on many rows and tens of thousands for sampled rows (K = 20); 2-bit keeps everything. x
is not low-rank either (a held-out row keeps 93-96 % of its norm off the span of the other 17 rows), so splitting x
into an exact subspace and a bounded rest gains little. Even the best variant (greedy only, NVFP4 + 32 exact dims,
exact seeds, a high-plane fallback above ~8K) would save at most ~0.65 ms of a ~20 ms greedy round with a heavy tail
risk and nothing for sampled rows; not built. Tightening today's threshold with exact seeds gains nothing either:
pass 1's read is the cost, the rescore of 3-421 ids is < 2 MB.

## Approximate head (`Head2::approx`, engine `NIBBLER_HEAD_APPROX=C`, 2026-12-09, branch pr-headapprox)

**Engine default (2026-12-09): C = 128**, with `Head2::exact_full`: the rows flagged full (`head2`'s `full_rows`,
`head2_full`'s optional `full_rows`) skip the screen and tau and keep every exact logit, and score mode passes a copy
without `approx`. So only rows that sample from the top 20 use the approximation; logprob requests and the gate's
score mode see the exact head. The text below describes the kernels without `exact_full` (all full rows truncated).

The lighter screen above does not pay as long as it must prove the top-K. Without the proof it does: score every id
with an NVFP4 copy of the BF16 head (286.1 MB, `draft_screen_build(.., hot = 0)`: E2M1 codes, an E4M3 scale per 16,
one f32 scale; built at load from the BF16 head before `head2_convert`, a separate buffer because the drafter's own
screen holds only the hot vocabulary), keep per row the C ids with the largest screen value y_v, and take every result
from their exact two-plane values. Lossy only when an id of the exact top-K is not among the C.

**Kernels.** `head2` / `head2_full` with `approx = C` (1..480): prep (f16 rows), `prod` of the NVFP4 copy on those
rows (y into `out.logits`), `chunkmax_kernel` (the 485 chunk maxima of y), then head2's own `tau_kernel` and
`collect_kernel` with eps = 0 and K = C (tau = the C-th largest y; every id with y >= tau: C ids, more on a tie),
rescore and rank as before. Full rows (logprob requests, `head_exact`, score mode) run the full two-plane pass and
set every id with y < tau to -inf, so their argmax, top-k, lse and log-probabilities are those of the distribution
renormalised over the candidates (the -inf ids add 0 to the sums: `head.cu` chunk sums and `score_select` skip
them). A screened row's top-k equals the masked full row's bit for bit, and the candidate set is a function of the
row alone (prod is row-independent), so prompt chunks (score mode), windows and decode give the same bits (A1).
Draft tokens are deliberately NOT added to a row's candidates: the row's result would then depend on the drafter
(drafted and undrafted output would differ when a draft outside the C is the exact argmax), which A1/A14 forbid.
The drafter's own rescoring stays exact (`dmodel.head2` without approx).

**Sampling.** The sampler reads top_id/top_logit (k = 20) of screened rows and the masked full logits of full rows:
its distribution is the request's top-k/top-p/temperature over the C candidates. With top-k <= 20 it equals today's
whenever the exact top-20 lie among the C (then their order and values are the same bits); the tail beyond the C is
dropped. Logprob requests report log-probabilities over the C (higher by -log(mass inside C)).

**Recall** (`head2_study approx [rows.f32 [stride]]`, CPU: NVFP4 as the drafter's quantiser, exact two-plane values in
double, rows rounded to f16; 11,654 rows = the 34 real h of spec 07 + every 3rd of the 34,860 gate positions, written
by `gate_run` with `NIBBLER_DUMP_H=<file>` (score mode appends each chunk's f32 rows h)):

| C | exact argmax in C | exact top-20 all in C | top-20 ids missed | softmax mass outside C (T 1), mean / p99 | default sampler (T 1, k 20, p .95), TV mean / max |
|---|---|---|---|---|---|
| 32 | 100 % | 98.65 % | 167 | 0.117 / 0.86 | 3.8e-5 / 0.032 |
| 64 | 100 % | 99.991 % (1 row) | 1 | 0.104 / 0.83 | 1.2e-6 / 0.014 |
| 128 | 100 % | 100 % | 0 | 0.093 / 0.80 | 0 / 0 |
| 256 | 100 % | 100 % | 0 | 0.083 / 0.77 | 0 / 0 |

Rank of the exact argmax in the NVFP4 order: median 0, p99.9 3, max 5; largest rank of the exact top-20: median 21,
p99.9 42, max 77 (a spec-07 row). On the GPU (gate score files, all 34,860 positions, approx run against the exact run
of the same build: score mode feeds nothing back, so h is the same): top-1 identical in 100 % for C = 32, 64, 128;
top-20 ids in order identical 100 % (C = 128, 64), 98.68 % (C = 32). `kern_head2_tests approx 3008 <h.f32>` (every
11th gate row): screened == masked full bit for bit, kept logits == the exact full pass, rows alone == rows together,
for C = 32, 64, 128; against the exact head top-20 differs in 9 of 992 rows at C = 32, 0 at 64 and 128.

**Gate** (serving set, cumulative against F, base = the same build with the switch off). Score mode runs the
approximate head (full rows, masked). compare.py and ids outside C: their log-probability is -inf; the KLD clamps it
to -1e30, so KLD(F || C) is ~1e28 whenever F has mass outside the C (it is infinite for any truncation: not a usable
number here); delta NLL drops positions whose next token has -inf (`valid`), and on the others the renormalisation
lowers the NLL by -log(mass inside C). So the NLL lines read low, and the honest check is the comparison with the
exact run (`vsbase2.py`-style: top-1 / top-20 identity, positions whose next token falls outside C):

| run | forced: dNLL output (90 %) | free: dNLL output (95 % bound) | free: safe steps lost | free | top-1 / top-20 = exact | output positions with next token outside C (its exact p, max) | -log(mass in C), output mean |
|---|---|---|---|---|---|---|---|
| base | +0.00038 | +0.00825 | 0.571 % | PASS | - | - | - |
| C = 128 | -0.00443 | +0.00377 | 0.571 % | PASS | 100 % / 100 % | 121 of 4,834 (3.7e-4) | 0.0069 |
| C = 64 | -0.00572 | +0.00251 | 0.571 % | PASS | 100 % / 100 % | 148 (4.8e-4) | 0.0089 |
| C = 32 | -0.00542 | +0.00158 | 0.571 % | PASS | 100 % / 98.68 % | 182 (2.9e-3) | 0.0119 |

The forced run's KLD bounds fail for base already (serving set, cumulative: 0.033 > 0.02) and are meaningless for
the truncated head. Prompt positions with the next token outside C: 16.8 % (C = 128), mostly ids of exact p ~1e-5.

**Speed.** Kernel (`kern_head2_tests approx`, graph of 6 calls, best of 5): head2 exact k = 20 / approx C = 128,
us per call: N = 1 1,922 / 1,058 (the screen reads 286 MB at ~271 GB/s), 4 1,919 / 1,075, 8 1,942 / 1,102,
16 2,101 / 1,295, 32 2,188 / 1,508: 0.86 ms saved per round at 1-8 rows, 0.68 ms at 32. Engine (`batch_probe`,
serving set via NIBBLER_STAGE2, A = off, B = C 128, order A B B A, 15 s pauses, GPU 52-61 C, 2,340 MHz):

| probe | A ms / round | B ms / round | A tokens / round | B tokens / round | A tok/s | B tok/s |
|---|---|---|---|---|---|---|
| same 1 (T 1, k 20, p .95) | 17.6, 17.7 | 16.8, 16.8 | 3.28, 3.28 | 3.24, 3.28 | 186.3, 185.3 | 192.4, 195.6 |
| same 4 | 30.0, 29.1 | 28.4, 28.3 | 3.09, 3.09 | 3.09, 3.09 | 383.6, 394.8 | 405.6, 406.8 |
| long 32K (greedy), decode | 18.02, 18.23 | 17.20, 17.22 | 3.59, 3.59 | 3.59, 3.59 | 199.2, 196.9 | 208.7, 208.5 |
| long 32K, fixed 1 row | 12.87, 12.86 | 11.98, 12.04 | | | | |
| long 32K, fixed 6 rows | 20.12, 19.99 | 19.45, 19.16 | | | | |

About -0.85 ms per round (-5 %), +4-6 % tok/s; tokens per round unchanged. Identity with the switch on (C = 128,
serving set): `forward_tests window` (17,968 checks), `prompt identity short`, `cache`, `parallel`, `batch_probe
identity`: all pass. Default stays off: the gate cannot bound a truncated distribution (above), and logprob requests
would report log-probabilities over the C. Recommended C = 128 when switched on (64 had one top-20 miss in 11,654
rows; 128 none, at the same speed: the rescore of 128 ids is ~0.5 MB).

### C = 64 instead of 128 (Ultra lever U12, 2026-12-22): dropped, no gain

The Nibbler-Ultra fork lowered C to 64 together with its hot-vocabulary screen (`NIBBLER_ULTRA_HEAD_HOT`, lever U6).
There, at C = 128, the exact full pass (4.6 ms) ran in 78 % of the rounds, so C mattered. Master has no hot screen.
C only sets how many ids are rescored (about 0.25 MB at 64 against 0.5 MB at 128 per row) and the width of tau / collect.
- Exactness: not exact by construction. The recall table above has one row in 11,654 with an exact top-20 id
  outside 64 (none at 128), and the argmax was inside C in every row at both. Greedy runs with `NIBBLER_HEAD_APPROX=64`
  against 128 (nibbler-run, served set with kv8, nvidia checkpoint, 400 tokens each, C++ prompt and a German story):
  the same state fingerprints (GDN, KV, PLE ring, DFlash ring), so the same tokens.
- Speed: nibbler-run on the German story (1.45 tokens per round, the head's share of the round at its largest), round
  medians, A B B A A B (A = 128): 12.87 (first run, warm-up) / 12.25 / 12.40 / 12.39 / 12.27 / 12.25 ms. That is 12.33
  against 12.30 without the warm-up run, i.e. noise. `batch_probe rounds 60 slots=1,4 w=1,8,16` A B B A was noise too
  (1 x 1: 10.02 / 10.30 / 10.13 / 11.28 ms, a hot second half).

Verdict: dropped. It gains nothing on master and is not exact by construction. If U6 (the hot-vocabulary screen) is
ported, retest C = 64 there, where the fork measured its gain.

## One screen for many rows (`head2_screen_rows`, `head2(..., screened)`, 2026-12-17)

What: the approximate head's screen product for any number of rows in one call, and a `screened` flag on `head2` that
skips the slice's own screen product because `out.logits` already holds y. Why: `head2` takes at most 32 rows, so the
engine's wide copy rounds (src/engine README "Wide copy rounds", up to 128 rows) ran it as four 32-row slices, and each
slice read the 286 MB NVFP4 screen again. Now the engine calls `head2_screen_rows` once on all rows (f32 rows rounded
to f16 by `prod_round_rows`, then `prod_rows`: tensor-core tiles above 32 rows) and each slice runs `head2` with
`screened = true` (chunk maxima, tau, collect, rescore, rank, full pass as before).

Bits: unchanged. prep's f16 rows are `cvt.rn` of the f32 values, the same rounding `prod_round_rows(WFmt::nvfp4)` does,
and `prod_rows` gives every row the bits of `prod` for that row (src/kern/prod README, A1), so y is the same per row and
everything after it is the old code. Checked end to end: `engine_wide_tests approx` (a core with the approximate head:
wide rounds against rounds of at most 32 rows, greedy and sampled, tokens and slot state equal, 44 checks; also with
64-row rounds, `w64 approx`).

Speed (`engine_wide_tests profile approx`, serving stage set, head family alone, same session): 128 rows 5.79 ->
3.10-3.26 ms, 64 rows 2.93 -> 2.48 ms; the whole 128-row round 64.3 -> 61.5-61.7 ms. Rows that ask for logprobs (full
rows, `exact_full`) do not read y; the screen is computed for them anyway (one product for all rows).

## The screen at 17-32 rows with its chunk maxima (lever 18, 2026-12-22, branch pr-l18)

At 8 at once the round's windows have 17-32 rows, and there the screen ran prod()'s loop (15,520 CTAs, every warp
reading the 32 f16 rows from L2 again for each 16-id tile): 1,582 us per round in the 8-slot trace (ktrace, exclusive)
against ~1,050 at 1-8 rows, then `chunkmax_kernel` read y again (68 us). Now `head2` runs the screen at 17..32 rows
(and not after `head2_screen_rows`) as the staged rows kernel of the drafter (`src/kern/prod/rows_core.cuh`, one
chain: no partial sums), the rows through shared memory once per CTA and K step, with its own epilogue: y as before,
and per row the maximum of the CTA's 128 ids (a quarter of one 512-id chunk; shuffles, then the 8 warps in shared
memory) into the chunk's `cstat` by `atomicMax` of `enc`, from prep's `enc(-inf)`. `chunkmax_kernel` is not launched.
Bits: y is prod()'s (the staged kernel's guarantee, `kern_draft_tests rows`), and fmaxf drops a NaN as
`chunkmax_kernel` does; the maxima can differ only in the sign of a zero (and a chunk of nothing but NaN: -inf here),
which compare the same, and the maxima are only compared. `kern_head2_tests approx`: 32 rows and n_live 13 of 32 give
each row's top-20, tau and candidate count bit for bit as the row alone (prod() loop and chunkmax_kernel).

Speed, `kern_head2_tests approx` (graph of 6 calls), approx C = 128 at N = 32, k = 20 / k = 1: master 2,048 / 2,041
us, now 1,400 / 1,639 and 1,362 / 1,365 us (two runs; N = 1..16 unchanged, 1,056-1,296 us in all three). In the
8-slot round (ktrace, `batch_probe same 8`, windows of up to 32 rows): screen + chunk maxima 1,582 + 68 us -> 1,171-
1,250 us in one kernel over three runs, about -0.25 ms per round after scaling by the runs' DRAM clocks (src/engine
README "Round tail leftovers"). The staged kernel alone is no faster than prod() at 21-32 rows (`kern_draft_tests
rowspeed`: 1,119-1,248 / 1,143-1,210 us); in the round prod()'s loop, its 15,520 CTAs reading the rows from L2 for
every tile, lost far more.

## Screen in 2 or 3 bits (lever 4, 2026-12-21, branch pr-lv4): dropped

Idea: the approximate head's NVFP4 screen (286.1 MB, ~1.05 ms per round at 1-8 rows) replaced by a 2-bit copy (~159
MB) or a 3-bit copy (~222 MB) built at load, the C best ids rescored exactly as today (C up to 480, the tau kernel's
limit). Lossy whenever an id of the exact top-20 is not among the C, so it would be an option, default off.

**Recall first** (`head2_study approx <rows> 3`, CPU, 30 min). Rows: the 34 real h of spec 07 + every 3rd of the 34,860
gate positions with the serving groups and kv8 (`gate_run <out> --ref tests\gate\ref --stage
gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y,dense_a8,moe_a8,dense_w4,kv8` with `NIBBLER_DUMP_H=<file>`), 11,654
rows, rounded to f16. Copies: uniform symmetric levels (k - (L-1)/2) d per group of 16 with an E4M3 scale per group and
one f32 scale (as NVFP4 stores its scales), d by least squared error over 64 candidates. "aw": the squared error
weighted by the mean x_i^2 of the 34 spec-07 rows; "o64": the 64 dims of largest mean x^2 (33 % of sum x^2) kept
exact (+64 B per id). Exact top-20 all among the C screened ids, % of rows:

| copy | MB | C = 64 | 128 | 256 | 480 | 1024 | largest rank of the top-20: median / p99.9 / max | rank of the argmax: p99.9 / max |
|---|---|---|---|---|---|---|---|---|
| NVFP4 (served) | 286 | 99.983 | 100 | 100 | 100 | 100 | 21 / 44 / 77 | 3 / 5 |
| 3-bit | 222 | 99.039 | 99.923 | 100 | 100 | 100 | 24 / 126 / 188 | 5 / 7 |
| 3-bit aw | 222 | 99.554 | 100 | 100 | 100 | 100 | 23 / 91 / 115 | 3 / 8 |
| 2-bit | 159 | 75.811 | 92.432 | 98.189 | 99.537 | 99.897 | 41 / 1,041 / 2,646 | 43 / 95 |
| 2-bit o64 | 175 | 90.106 | 97.846 | 99.459 | 99.871 | 99.957 | 33 / 573 / 2,661 | 27 / 79 |
| 2-bit aw | 159 | 86.640 | 96.851 | 99.073 | 99.768 | 99.931 | 35 / 905 / 1,455 | 25 / 91 |
| 2-bit aw o64 | 175 | 88.622 | 97.331 | 99.442 | 99.768 | 99.966 | 34 / 653 / 1,683 | 19 / 91 |

The default sampler (T 1, top-k 20, top-p 0.95) on the C against the exact row, total variation mean / max: 2-bit at
C = 480 1.2e-5 / 0.022, 3-bit at C = 128 1.5e-6 / 0.0088, at 256 0 / 0. A scale per 32 (f16) instead of per 16 at the
same bits is worse (34 spec-07 rows: largest rank of the top-20 4,171 instead of 2,646 for 2-bit, 190 instead of 93
for 3-bit). The NVFP4 line reproduces the table in "Approximate head" (max rank 77).

Also tried, offline in numpy (chat rows every 2nd for training, the other sets' rows for the test): a rank-r screen
y = Q(W P)(P^T x) with P the top r directions of the rows' covariance (r = 1,024: 143 MB, 94.9 % of the rows' energy)
or of W^T W. Exact top-20 inside C = 480: 88.2 % (rows, r = 1,024), 98.2 % (rows, r = 1,536, 98.4 % of the energy;
max rank 8,916), 20-38 % (W^T W). x is not low-rank enough for a screen.

**Speed bound.** At 1-8 rows the screen reads at ~271 GB/s, so a 3-bit copy saves at most 64 MB = 0.24 ms per round
(est. +1.3 % at one request) and a 2-bit copy 127 MB = 0.47 ms (+2.6 %), less a larger tau and rescore at C = 480.
At 16-32 rows (several requests) the NVFP4 screen is already bound by its activation reads (1,295 / 1,508 us against
1,058 at one row), which a smaller copy does not shrink.

**Verdict: dropped.** 2-bit is not near-perfect at any C the kernels take: at C = 480, 0.13-0.46 % of the rows lose
an id of their exact top-20 (54 of 11,654 in the plain form), against 0 for NVFP4 at C = 128. 3-bit keeps every
top-20 at C = 256, but for at most 0.24 ms per round at one request and nothing at 16-32 rows, as a default-off option
(not exact), it would need a new weight format and two products (up to 32 rows, and the wide rounds' many-row form,
else 128-row rounds read the copy four times): not built. Kept: `head2_study approx` measures all these copies in
one pass.

Not built either, for later: the drafter's hot screen (lever 4's note, ~0.55 ms per round) only chooses drafts, so a
2-bit form there would be an "unchanged" lever (the target verifies every row): it keeps the 32 best screened ids and
takes the top 16 of their exact values, and the 2-bit argmax rank above (p99.9 43, max 95, on the target's rows, not
the drafter's) says the drafts would rarely change, for about -0.25 ms per round. It needs the 2-bit product this
lever did not build.

## Masked rows (`kHead2Masked`, 2026-12-22, branch pr-toolmask, GitHub issue #16)

Why: the forced tool call's name (src/engine README "Call names") must be one of the offered names, so the head of
such a row must choose only among the ids the name's automaton allows (src/chat `CallNames`), and the drafts and their
verification must see the same restricted distribution. A row with `full_rows[j] == kHead2Masked` and `masks` given
takes its candidates from `masks[j * kHead2MaskLd]` (count in word 0, then up to 2,048 ids) instead of from the
screen: prep copies the list into the candidate buffer, tau and the full pass skip the row, rescore computes the exact
two-plane z of every listed id (the full pass's bits), and rank sorts them as usual (value desc, id asc) and adds the
row's lse over the listed ids (a block reduction in a fixed order), so top_logprob = z - lse of the restricted
distribution. A row with fewer ids than K fills the ranks past them with -1 / -inf; the engine's accept kernel stops
its distributions at the first -inf (src/engine kernels.cu `dist`). The screen still reads the row (it is one product
for all rows), so the cost is the rescore of the list and the lse, and nothing for the other rows: their bits do not
change (prep reads `masks` only for a masked row; `full_rows` == 1 is the full pass as before, and `head.cu`'s
selection takes only those rows).

`kern_head2_tests mask` (2026-12-22, 32 real rows; GPU shared with other work that day): 8 masked rows of 1 / 7 / 20 /
50 / 203 / 600 / 2,048 / 3 ids (every other list holds the row's own argmax), rows 6 and 20 full, k = 20, on the exact
head and on the approximate head (C = 128, exact_full, as served): masked top-20 and argmax == the exact full pass
restricted to the list, the ranks past the list -1 / -inf: 0 differ; top_logprob == z - lse: 0 differ; lse within
5.1e-7 of float64; the same bits twice and for the row alone (n = 1): 0 differ; the 24 other rows bit-identical to a
call without masks: 0 differ. Cost (graph of 6 calls, best of 5, approximate head C = 128), one masked row against
none:

| N | no mask | 203 ids | 2,048 ids |
|---|---|---|---|
| 1 | 1,051.2 us | 1,040.0 (-11.2) | 1,182.2 (+131.0) |
| 4 | 1,087.5 | 1,079.7 (-7.8) | 1,225.0 (+137.5) |
| 32 | 1,378.2 | 1,390.0 (+11.9) | 1,540.5 (+162.3) |

A second run the same day: 203 ids +42.4 / -127.4 / -61.5 us, 2,048 ids +169.2 / +125.0 / +107.8 us at N = 1 / 4 /
32 (the GPU was busy with other work, so the base moved by up to 120 us between runs). A name's list is up to a few
hundred ids (203 at most for six real names, src/chat README), so its cost is within the noise; 2,048 ids (only from
many tools sharing long prefixes) cost about 0.11-0.17 ms per head call.

## Bitmask rows (`kHead2Bits`, `kHead2BitsFull`, 2026-12-22, branch pr-gram-engine, docs/LEVERS.md 45)

Why: structured output (src/engine README "Grammar masks") restricts a row to the ids its grammar allows, and a
grammar often allows more than a list holds (any string character: most of the vocabulary). Such a row comes as a
bitmask: `full_rows[j] == kHead2Bits` (or `kHead2BitsFull`, a row that wants logprobs) and `bits` given, bit (v & 31)
of word v >> 5 of row j set = id v allowed (7,760 words, `kHead2BitsLd`). prep copies the row's words into the
scratch (the engine's buffer is mapped host memory; the later kernels then read device memory), so the scratch grows
by 32 x 31,040 B (993 KB, 2.87 MB in all).

- **kHead2Bits: screened within the mask.** The screen (pass 1's high plane, or the approximate head's NVFP4 screen)
  still runs for all rows as one product. tau_kernel then remakes the row's 485 chunk maxima over its allowed ids only
  (`masked_maxima`: a warp per chunk, the chunk's 16 words passed round, a word without an allowed id skipped by the
  whole warp), gathers only allowed ids, and takes tau = the K-th largest lower bound among them; collect takes only
  allowed ids and skips chunks without one; rescore and rank are those of a screened row. The threshold rule stays
  exact over the allowed ids: K allowed ids have lo >= tau, so each of the K best allowed ids by z has up >= z >= tau
  and is collected. The approximate head keeps its meaning too (the C best screened allowed ids, rescored). More than
  2,048 candidates (a mask whose allowed ids crowd into fewer chunks than K, or a near-constant row) run the full pass.
- **kHead2BitsFull and the fallback: the full pass with every other id at -inf** (full_kernel, after the approximate
  head's tau cut), so head.cu's selection gives argmax, top-K, lse and top_logprob of the distribution over the allowed
  ids, exactly. A screened bitmask row's lse and top_logprob are NaN, as a screened row's (the engine asks for
  logprobs with kHead2BitsFull).
- **Other rows keep their bits**: prep reads `bits` only for a bitmask row, every other kernel branches on the row's
  own flag, and the masked list rows (`kHead2Masked`) are unchanged.

`kern_head2_tests bits` (2026-12-22, 32 real rows; GPU shared with other agents' work that day): 10 bitmask rows (random
masks of 90 / 50 / 5 % of the ids, 2,100 random ids, 3 ids, 3,000 ids in 6 neighbouring chunks, every id but the row's
argmax, every id; two of them kHead2BitsFull) beside rows 6 and 20 full and 20 free rows, k = 20, on the exact head and
on the approximate head (C = 128, exact_full, as served): every id given is allowed and carries the full pass's z: 0
bad; top-20 == the exact full pass restricted to the mask in 10 of 10 rows on both heads (required on the exact head
and for the full-pass rows; the approximate head's screened rows met it too); full-pass rows: lse within 3e-7 of
float64, top_logprob == z - lse, every other id -inf: 0 differ; screened rows' lse NaN; the full pass exactly for the
two BitsFull rows and the clustered mask; an all-ones mask == no mask (bits); the same bits twice and for the row alone
(n = 1); the 20 other rows bit-identical to a call without bits: 0 differ. Cost (graph of 6 calls, best of 5,
approximate head C = 128, the words from mapped host memory as in the engine), one bitmask row against none:

| N | no mask | 50 % | 5 % | 3 ids | logprobs row: no mask | logprobs row: 50 % |
|---|---|---|---|---|---|---|
| 1 | 1,156.2 us | 1,274.4 (+118.2) | 1,246.6 (+90.3) | 1,216.3 (+60.0) | 6,300.8 | 6,244.5 (-56.3) |
| 4 | 1,234.5 | 1,269.5 (+34.9) | 1,257.3 (+22.8) | 1,221.5 (-13.1) | 6,299.3 | 6,679.0 (+379.8) |
| 32 | 1,897.5 | 1,718.1 (-179.4) | 1,710.5 (-187.1) | 1,693.5 (-204.0) | 6,544.1 | 6,193.8 (-350.2) |

The base moved by up to 0.3 ms between columns (other work on the GPU), so a bitmask row costs about 0.1 ms or less
per head call: tau_kernel's chunk maxima over the mask (one block reads the row's 1 MB of screen values, words without
an allowed id skipped) and prep's copy of 31 KB. A first run before the skips (every value read, every chunk gathered
when fewer than K chunks hold an allowed id) measured +29 to +87 us for 50 % / 5 % and +61 to +144 us for 3 ids. A
logprobs row costs the full pass with or without a mask (the mask adds nothing measurable). Not measured: a mask
whose allowed ids crowd into fewer chunks than K yet number more than 2,048 runs the full pass (~5 ms); token ids
follow merge order, not spelling, so a grammar's sets rarely crowd so.
