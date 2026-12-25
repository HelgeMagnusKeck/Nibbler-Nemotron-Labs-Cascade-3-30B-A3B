# draft - the DFlash 2 drafter on the GPU (spec 08 section 4, design section 7, stage 1)

The drafter as shipped (BF16 weights, design stage 1): the commit of kept rows into a slot's ring of keys and values
(spec 08 4.2), the block of 8 rows through 5 layers (4.3), the candidates from the target's head (4.4), the selector
and the greedy walk (4.5-4.6). Every product goes through `src/kern/prod` (A1: BF16 K0 weights, activations rounded
once to BF16 at the mma input, fixed K-plan), the head through `src/kern/head`. All launches are PDL, graph-capturable
and allocate nothing; a slot's results have the same bits whatever other slots share the call.

Reference: `tools/ref/drafter_ref.py` (numpy, spec 08 section 4; its `--engine` mode applies the rounding points
below). Fixture: `tests/kern/draft/data/draft_cases.bin`, written by `drafter_ref.py fixture`.

## Interface (`draft.h`)

| Call | What |
| --- | --- |
| `draft_model(w)` | once at load: the weight pointers plus the K-plan of every matrix and the RoPE table (`theta[d] = f32(1e7^(-d/64))`, from double) |
| `draft_rings_clear(rings, ring, stream)` | tags of one ring (or all, ring < 0) to -1: fresh rings, or a slot given to a new conversation |
| `draft_commit(m, rings, taps, ldt, rows, ncap, n_live, ring_end, scratch, stream, pdl)` | rows i < n: taps row i -> fc, hidden_norm, k/v of the 5 layers, k_norm, RoPE at `rows[i].pos` -> ring cells, then the tag. A row is written only if `pos < ring_end[ring]`. ncap <= 32, 13 launches |
| `draft_round(m, rings, slots, ncap, n_live, out, scratch, stream, pdl)` | slots s < n (ncap <= `m.scratch_slots` <= 16, M8): block + candidates + walk -> `out.drafts[s][0..6]`, `out.q[s][0..6]`. Reads the rings, never writes them. 92 launches up to 4 slots; above, every product is one `prod_rows` tile pass over all 8 ncap rows (each weight read once) and the head selection and rescoring run per 32 rows (95-99 launches). A slot's bits do not depend on ncap |
| `draft_block`, `draft_walk` | the two halves of `draft_round` (timing, tests) |
| `draft_scratch_bytes(slots = 4)` | scratch for passes of up to `slots` slots: 47.8 MB for 4 (27.8 MB of it the 28 candidate logit rows), about 94 MB for 8, 187.7 MB for 16; one scratch serves commit and round in turn. A scratch for more than 4 slots needs `DraftModel::scratch_slots` set to the same number (M8) |
| `draft_debug(scratch, slots = 4)` | views of h, candidates, head values, g, the walk's rows, layer-0 values, the commit's c, the selector's full lattice (`lattice`, [s][7][16 predecessors][16], 2026-12-17: the tree-cut study reads it through `Core::draft_lattice`, src/engine README "Tree cut after layer 5") |
| `draft_screen_bytes()`, `draft_screen_build(m, buffer, stream)` | fast path, optional: an NVFP4 copy of the head (286.1 MB = 0.266 GiB of device memory, the only extra memory) built from `m.w.lm_head`; afterwards `draft_walk` scores all ids with it, keeps the best `kDraftScreenK` = 32 per row and takes the top 16 of their exact BF16 scores. Synchronises the stream |
| `draft_screen_bytes(hot)`, `draft_screen_build(m, buffer, stream, hot[, order, n])` | the screen of the hot vocabulary only (`draft_hot_rows(hot)` rows, section "Hot vocabulary"); `m.hot` holds its ids |
| `draft_compress(m, scratch, stream)` | fast path, optional: converts the drafter's 10 matrix kinds (fc, kernel/hidden projections, q, k, v, o, gate, up, down) to NVFP4 in place (codes + scales overwrite the BF16 weights; the `draft_scratch_bytes()` scratch is the staging area, no extra memory); sets `m.nvfp4` and `m.tc_attn` (tensor-core attention). Once, after `draft_model`; the BF16 drafter weights are gone afterwards |

Alternatives (M9, the draft tree): with `DraftOut::alt` / `alt_q` set (both or neither), the walk also writes per
slot `kDraftAlt` = 8 ids and shares: [0], [1] the selector's second and third candidate for d1 (predecessor: the
anchor; first of equal scores wins, as for the best), [2..7] the walk continued from the second candidate (d2'..d7',
unused by the engine so far: chains from it did not pay in the trace replay). The shares are those of the best
path's d1 (ex / sum of its lane). d1..d7 and q are unchanged bit for bit; the cost is a few warp reductions.

Ring memory: `kDraftRingKvBytes` (10.57 MB) + `kDraftRingTagBytes` (8 KB) per conversation slot, layout
`kv[ring][layer][cell][K|V][kv head][128]` BF16, cell = position mod 2064. A block row at P reads the cell of
position t only if its tag is t and `max(lo, P - 2047) <= t <= p - 1`; so stale cells, cells of another
conversation and cells of positions below a resume point (lo) are never read, whatever the ring holds.

## What the engine calls, and when

1. **Load.** Fill `DraftWeights` from `Weights::find_drafter(name)` (names of `docs/spec/tensors-drafter.tsv`; `ptr`
   of each, the codebooks are mapped host) plus the main model's `model.language_model.embed_tokens.weight` (may be
   mapped host) and `lm_head.weight` (device). `draft_model(w)` once. Allocate one ring per conversation slot
   (`count` rings), `draft_rings_clear(rings, -1)`, and one `draft_scratch_bytes()` scratch (it may be shared with
   other kernels' scratch only if nothing else runs between a call's launches). Fast drafter: then
   `draft_screen_build(dmodel, screen, stream)` with a `draft_screen_bytes()` buffer and
   `draft_compress(dmodel, scratch, stream)` - before any graph is captured; the calls below stay the same.
2. **Taps.** In every target pass (prompt and window), copy `mixed` of the attention HC read (`HcRead::mixed`,
   f32 [rows][2048]) of layers 20, 24, 28, 32, 36 into a taps buffer `[row][5][2048]` (tap k at k * 2048, ldt a
   multiple of 8 floats). hc writes `mixed` with stride 2048, so this is one 2-D copy (2048 floats x rows) per tap
   layer, or hc gets a row stride and writes there directly.
3. **New conversation in a slot.** `draft_rings_clear(rings, slot)`. Resuming at n0 > 0 without a saved ring: lo =
   n0 in its `DraftSlot`s (spec 08 5.4); with a ring snapshot (A17): lo = 0.
4. **Prompt.** After the prefill sub-graph(s): `draft_commit` for positions max(lo, n - 2047) .. n - 1 (earlier ones
   are never read), at most 32 rows per call, `ring_end = nullptr`. Chunked prefill may commit each chunk's rows
   right after the chunk.
5. **Every round, after acceptance (A14), in the same graph.** Window rows of slot s are at positions p .. p+w-1
   (anchor + drafts). Accept writes, per slot, on the device: `ring_end[ring] = p + m + 1` (anchor + kept drafts) and
   the next `DraftSlot{ring, anchor = t_m (the bonus / sampled token), pos = p + m + 1, lo}`. Then
   `draft_commit` over all window rows (taps of this window, `rows[i] = {ring of the row's slot, its position}`,
   ncap = window rows, at most 32 per call) - only kept rows land in the ring, so the host never needs m (its
   products on a graph branch from the last tap, only the store after the accept: measured, dropped, src/engine
   README "Round tail leftovers"). Then
   `draft_round` over all drafted slots (one call) -> drafts and q into the result block (mapped) for the next plan (A13:
   `q` is the calibration input of `f_class`).
6. **Limits.** Up to 16 slots per `draft_round` call (M8; before: 4, and 8 slots needed two calls that read the
   drafter's weights twice). Rows of one commit call need
   distinct (ring, position) pairs. The commit and the round both use the same scratch: call them in sequence.

Drafts never change the output (A14): the walk is greedy (first maximum), whether the request samples or not; the
target's own draw decides what is kept. The exception is the speculative-sampling option (below, "Sampled drafts").

## Sampled drafts (speculative sampling, design A14 "rs", src/engine/README "Speculative sampling")

`DraftOut::sample` (per pass slot, `DraftSample`) and `DraftOut::qtab` (per ring, `DraftQ`): a slot whose sample
entry is on takes `walk_sampled` instead of the greedy walk. Per row e (warp per slot, lane = candidate):

- scores v = the lattice row of the drawn predecessor (row 0: the anchor); ranks by value desc, candidate index asc
  (the head values of the row alone, `src = 1` set by `NIBBLER_SPEC_Q=head`, were removed on 2026-12-22);
- q_e = exp((v - v_max) / (T x qtemp)) over the ranks the request's top-k (at most 16), top-p (smallest prefix of
  the top-k mass reaching top_p) and min-p keep, divided by their sum; all sums in rank order, so q is one set of f32
  numbers; qtemp = `kDraftQTemp` = 0.8 (engine README "Speculative sampling": the largest sum min(p, q) on recorded
  rows; `NIBBLER_SPEC_QT`, which set it, was removed on 2026-12-22);
- the draw: u from Philox (seed, counter (P, 3, anchor position, 0), P = the draft's position), the first rank r
  with u x sum < cum_r;
- writes d_{e+1} into `drafts`, the row's largest share into `q` (the window rule's calibration input: it depends on
  d_1..d_e, never on d_{e+1}), and into the ring's `DraftQ` the 16 ids, their q, their scores v (for measurements:
  `think_probe rsdump`), the drafts and the anchor position;
- row 0 only: `alt[0..1]` = the two best ranks other than the drawn d_1 (rank 0 and 1, or 1 and 2 when d_1 is rank
  0), `alt_q` their q (0 when the sampler cut them), `alt[2..7]` = -1: the tree's leaves in rs mode.

Cost: the same kernels; the sampled walk adds a few warp shuffles per row (not measurable in the round).
Test: `spec_tests draw` (1,000 blocks for one anchor with different seeds: d_1 against q_1 and d_2 against
q_2(. | d_1), chi-square z 0.41 / -1.41).

## Arithmetic (where rounding happens; the reference's `--engine` mode)

- Rows (residual, norms, conv, attention, softmax, walk) are f32; every product input is rounded once to BF16 (A1);
  products accumulate f32 in the mma, which truncates (prod's README).
- Ring cells and the block's own keys and values: BF16, as in spec 08's reference. RoPE: angle = f32(f32(P) *
  theta[d]); cos and sin in double, rounded to f32; pairs (d, d + 64).
- Attention per (slot, kv head, chunk of 64 key positions): scores as an f32 chain over the 128 dims in order;
  chunk max and sum in key order; the merge combines the 33 chunks in chunk order, then the block's own keys 0..i.
  No order depends on other slots, so results are batch-invariant.
- Candidates: head top-16 of rows 1..7 (ties: value desc, id asc, A14). Selector: `g = hidden_proj . h7`, score =
  un + sum_r A[pred][r] g[r] Bc[cand][r] in a fixed lane order; walk: first maximum; q = 1 / sum exp(score - max).

## The fast drafter (`draft_screen_build` + `draft_compress`)

Drafts never change the output, so the fast drafter is bound by AL, not by bits; it stays deterministic and
batch-invariant (each slot alone = its row in a 4-slot pass, checked). The engine always runs it (`NIBBLER_DRAFT16`,
which kept the 16-bit drafter, was removed on 2026-12-22); the 16-bit forms stay for `kern_draft_tests`, whose BF16
checks are the reference the fast drafter is checked against.

- Screen: the head copy is NVFP4 (E2M1 codes, one E4M3 scale per 16, matrix scale2 = amax / 2688; each scale is the
  one of e4m3(amax/6/scale2) and its two neighbour bytes with the least squared error). `prod` scores rows 1..7 in
  f32 input, `head_select` keeps 32 per row, `rescore` (CTA per row) recomputes their exact BF16 dot products with
  `h7` and ranks them (value desc, id asc). On the fixture: best candidate 28/28, 448/448 of the full head's top-16
  found, drafts 28/28 equal.
- NVFP4 matrices: same format, stacked q|k|v and gate|up share one scale2 and run as one product each (k|v is the
  commit's view); product inputs are f16 (x16) instead of BF16. Measured AL in the reference with these weights:
  unchanged (chat/03 7.38, chat/01 1.70, copy/03 7.69, raw/03 6.00).
- Tensor-core attention: per (slot, kv head, 128 key positions) a CTA of 4 warps, K and V in f16, S = QK^T and PV by
  mma.m16n8k16 (f32 accumulate), masking and softmax in registers, the same parts and merge as the f32 path (17
  chunks). Layer-0 att rel. RMS 1.6e-4 to the f32 path.
- AL gate (A7, chat/01..12 at 128 tokens, `draft_probe`, pooled): 16-bit drafter with screen 2.966, fast drafter
  2.926 (-1.35 %, gate 2 %); single cases move both ways (chat/01 1.80 -> 1.69).

## Hot vocabulary (`draft_screen_build(.., hot)`, 2026-12-09, branch pr-hotvocab)

The screen reads all 248,320 head rows every round (286 MB, about half of the walk), yet a draft that is not a
frequent token rarely survives. With hot = N (the engine: 131,072, core.cpp `kDraftVocab`; 0: the full screen; the
variable `NIBBLER_DRAFT_VOCAB` that set it was removed on 2026-12-22) the screen holds only T = N rounded up to 128 rows: the 33 added tokens 248044..248076 (chat template, `<think>`, tool
calls), then the ids of `hot_vocab.inc` by count, then the lowest ids (merge ranks) until T is full; ascending, so
"id asc" on a tie still holds. The rows keep the full screen's codes and scales (scale2 of the whole head), so a hot
id scores as before. `hot_select_kernel` (section "Drafter kernels, round tail" below: a cluster of 8 CTAs per row,
each the exact 32 best of its eighth, CTA 0 ranks the 256) replaces `head_select`, which is fixed to 248,320 columns;
it maps rows to ids, and the rescore and ranking run as before. Memory at 96K: 113 MB instead of 286 MB. From 9
screen rows (the 4- and 8-slot graphs) `hot_pick_kernel` selects instead, from the screen's chunk maxima (section "The
hot screen, o, q|k|v and kp at 33-64 rows", lever 18b).
`NIBBLER_DRAFT_VOCAB_ORDER=<file>` (int32 ids, most wanted first) replaces `hot_vocab.inc`, for trying other orders.

Output: only drafts change, the target verifies every row (greedy: the same tokens, `drafted copy / chat / m5`,
`window`, `prompt identity short`, `cache`, `parallel` pass with 98304). Sampled (rs): `DraftQ` holds the 16
candidates with their q, every other id has q = 0 as before; the hot set only changes which ids are candidates, so
the rule stays exact.

The order: merge ranks are not frequencies for code and chat text (` ``` ` is id 71093, `."""` 71483, `**:` 92217),
so `tools/hot_vocab.py` counted 14.3 M tokens of local text (the Python 3.14 standard library and the Privat
repositories, without tests, docs and golden folders) and kept the 39,231 ids seen at least twice, by count (since
2026-12-21 the model's own output ranks first: section "Hot ids from the model's own output").
Code cases (chat/03-05, raw/03-05, 128 tokens, `draft_probe`, drafts kept per block of 7 / loop AL):

| Set | kept per block | loop AL |
| --- | --- | --- |
| full | 5.559 | 5.495 |
| merge ranks 32K / 64K | 5.105 / 5.374 | 4.974 / 5.294 |
| counted order 48K / 64K | 5.477 / 5.563 | 5.343 / 5.443 |

AL gate chat/01..12 (128 tokens, pooled, counted order; per case kept / AL in `draft_probe`): full 3.014 / 2.731;
64K 2.903 / 2.523; 80K 2.931 / 2.544; **96K 2.953 / 2.615**. At 96K every case but two is unchanged: chat/09
(Chinese: its ids lie above the counted set and rank 96K) 2.13 -> 1.68 and chat/07 (German) 1.50 -> 1.46; the code,
JSON, list and document cases keep their AL exactly (64K loses chat/03 5.57 -> 5.33, 80K too). Without chat/09 the
pool loses 0.6 %. `batch_probe speed 4 8` (16 coding tasks): drafts kept 55.8 % / 63.6 %, the same as full.

Speed (`kern_draft_tests hot 98304`, graph of 5 calls): candidates + walk 1 slot 1,070 -> 529 us, 4 slots 1,262 ->
619, 8 slots 1,615 -> 691, 16 slots 2,727 -> 1,715; commit 8 + round 1 slot 1,770 -> 1,247, commit 32 + round 4
slots 2,628 -> 1,976. Engine, A B B A, 15 s pauses (other agents' builds on the chip, so the drafting-off rate
moved 69-76 tok/s between runs): `forward_tests drafted m5` total 193.9 / 225.0 / 216.7 / 204.6 and 210.1 / 224.9 /
206.8 / 197.5 tok/s (full / 96K / 96K / full), +3.5 % against the drafting-off rate of the same run; chat/03 AL
unchanged (4.74). `batch_probe speed 4 8 tokens=128`: 34.8 / 34.3 / 34.1 / 37.3 ms per round at 4 slots, 49.0 /
48.4 / 48.2 / 52.7 at 8 (-0.6 to -0.8 ms per round).

## Prompt ids outside the hot set (`DraftModel::extra`, 2026-12-09, branch pr-hotprompt)

With the hot screen the drafter can never propose an id outside it, even when the reply copies it from the prompt.
So each slot keeps up to `kDraftExtra` = 512 of its prompt's ids that the hot set lacks (engine: mapped table, filled
by `job_start` from the prompt's tokens, first come; rebuilt from the history on resume; cleared on reset; always on
in the engine since `NIBBLER_DRAFT_EXTRA=0`, which turned it off, was removed on 2026-12-22). Every round, `extra_ids_kernel` copies its ring's list to rows 1..7, the ids are
scored exactly (`head2_rescore_ids` with a per-row count; BF16 head: `extra_bf16_kernel`), and `hot_select_kernel`
selects the 32 best over the T screen values and these exact values together; the rescore and ranking run as before.
An empty list costs the two small launches. Drafts only: the target verifies every row.

The opportunity (golden replies, 128K hot set): code copies nothing outside the set (copy/03-04, chat/03-05: 0 of
1,108 reply tokens; 1.3 M tokens of code not in the counting corpus: 0.02-0.11 % outside the set, so rare code
identifiers are not the problem: they split into common pieces). German prose is: copy/02 has 65 of 362 reply tokens
(18 %) outside the set, all of them in its prompt (62 distinct ids). `draft_probe copy/02_prose_german 256` with the
full screen: AL 3.88 -> 6.92. German or Chinese text the prompt does not hold (chat/07, chat/09) keeps its loss.

Measured (NIBBLER_STAGE2 set, 128K hot set; `draft_probe ... 256`): copy/02 AL 3.88 -> 7.11 (kept per block 2.92 ->
6.41); copy/04, chat/03, chat/07 unchanged bit for bit (7.53, 4.74, 1.45). `forward_tests drafted copy2`, A B B A,
15 s pauses, GPU 62-73 C at 2.35-2.48 GHz:

| copy2, drafts | case | extras off | extras on |
| --- | --- | --- | --- |
| DFlash only | copy/02 German | 91 rounds, 3.98 tok/round, 21.3-21.6 ms/round, 184-187 tok/s | 50 rounds, 7.24 tok/round, 22.0-22.1 ms/round, 328-330 tok/s |
| DFlash only | copy/04 C++ | 53 rounds, 23.3-23.6 ms/round, 324-328 tok/s | the same rounds, 23.3-23.4 ms/round, 326-328 tok/s |
| lookup + DFlash (default) | copy/02 German | 16 rounds, 22.62 tok/round, 721-777 tok/s | the same rounds, 707-743 tok/s |
| lookup + DFlash (default) | copy/04 C++ | 48 rounds, 332-353 tok/s | the same rounds, 331-356 tok/s |

So with prompt-lookup drafts on (the engine's default) a verbatim copy is already served by them and nothing
changes; the extras pay where DFlash drafts the copied span itself (lookup off, or text the lookup's n-gram does not
find). No measurable cost on prompts without extras.

## Hot ids from the model's own output (2026-12-21, branch pr-lv1, lever 1)

The order in `hot_vocab.inc` was counted from local source text (section "Hot vocabulary"). Now it comes from what
the model itself writes, as the Mistral fork's lever 13 did (`tools/hot_vocab.py`, which now has the subcommands
`text` (the first order), `gen`, `rank` and `cover`):

- gen: the server (8 slots, the NVIDIA checkpoint) answered the 233 prompts of `tools/hot_vocab_prompts.txt`, each
  greedy with thinking off (800 tokens at most) and sampled with thinking on (effort low, 1,200 tokens at most; the
  thinking is counted too). The file holds code in about 25 languages and tools, reviews, diffs, JSON,
  explanations, reasoning, stories, essays and letters (the first 106 lines are the Mistral fork's list without
  three that come close to batch_probe's tasks), and about 95 prompts in Chinese, German, French, Spanish,
  Japanese, Korean, Russian, Portuguese, Italian, Dutch, Polish, Vietnamese and Turkish, all written for the list.
  384,369 tokens (153 K greedy, 231 K with thinking), about 19 minutes of GPU in eight short server sessions. The
  answers stay out of the repository.
- rank: the 39,809 ids the model wrote, by count, then the 23,521 ids of the text order it did not write: 63,330 ids.
  draft_screen_build still adds the merge ranks until the set is full.
- held out: `tools/hot_vocab_eval.txt` (the app's new-code, think-then-code and prose tests, five more of
  batch_probe's tasks and four more; none is in the build list), greedy and sampled, 35,899 tokens; the golden
  cases; batch_probe's 16 tasks.

Held-out tokens inside the hot set (`hot_vocab.py cover`), and the golden replies' tokens outside it (5,839 tokens):

| order | 64K | 80K | 96K | 112K | 128K | golden outside at 96K / 128K |
| --- | --- | --- | --- | --- | --- | --- |
| local text (before) | 96.91 % | 98.03 % | 98.90 % | 99.28 % | 99.37 % | 232 / 158 |
| model output (now) | 97.23 % | 98.72 % | 99.35 % | 99.62 % | 99.69 % | 134 / 99 |

At 128K the text order missed nothing in English prose or code: of its 227 misses in the held-out answers, 176 are
German and 32 Chinese. The model-output order removes 59 of them (the Chinese ones nearly all).

AL gate (`draft_probe` chat/01..12, 128 tokens, pooled kept per block / loop AL; deterministic, a repeat gives the
same numbers):

| set | kept | loop AL | cases that move |
| --- | --- | --- | --- |
| full screen | 3.256 | 2.910 | |
| text order 128K (before) | 3.247 | 2.894 | chat/07 1.50 -> 1.47, chat/09 2.00 -> 1.97 against full |
| text order 96K | 3.206 | 2.870 | chat/09 1.88 |
| **model order 128K (now)** | 3.254 | 2.910 | chat/09 2.03; chat/07 1.47 (its words are neither in the set nor in the prompt) |
| model order 96K | 3.248 | 2.902 | chat/09 2.03, but chat/02 2.54 -> 2.47 |
| model order 80K | 3.253 | 2.902 | as 96K |

`batch_probe speed 1 4 8 tokens=768` (16 coding tasks; rounds, drafts kept): text 128K 206 / 231 / 320 rounds,
53.5 / 67.6 / 71.1 %; model 128K 206 / 231 / 320, 53.1 / 67.6 / 71.1 %: code is unchanged. `think_probe 1 gen 768 0`
(greedy thinking): 214 rounds and 554 drafts kept with either order. The identity tests pass with the new order
(src/engine README "Tests"; reference checkpoint): `forward_tests drafted copy` / `copy2` / `chat` / `sampled`
4 / 4 / 10 / 4 checks, `cache identity` 43, `parallel identity` 22, `think batch` 92, `batch_probe identity` 3,
`kern_draft_tests hot 131072` 2, all passed.

**A smaller set does not pay.** `kern_draft_tests hot N` (graph of 5 calls, A B A B): commit 8 + round, 1 slot
1,441 / 1,470 us at 128K against 1,203 / 1,291 at 96K; commit 32 + round, 4 slots 2,688 / 2,609 against 2,109 /
2,583. In the engine that does not show: `batch_probe speed 1 4 8 tokens=256`, A B B A (A = text order 128K, B =
model order 96K), ms per round 1 slot 23.8 / 24.9 / 23.8 / 23.8, 4 slots 38.4 / 39.9 / 38.3 / 38.9, 8 slots 48.3 /
51.9 / 48.6 / 48.9; `tokens=768`, 1 slot 23.9 / 23.7 / 24.0 / 25.7, 4 slots 39.3 / 39.5 / 38.5 / 41.9, with other
agents' GPU runs between the legs. 96K also loses drafts: batch_probe's first task 206 rounds at 128K, 207-208 at
96K (3.73 -> 3.69-3.71 tokens per round), chat/02 above, and every language outside the 233 prompts loses more at
96K than at 128K. 131072 stays.

Verdict: kept, the model-output order at 128K. It helps only text outside English and code (gate +0.5 % AL, all of
it chat/09); code and English prose keep their drafts, so the tok/s of the app's tests does not move. The Mistral
fork's gain (+1.9-2.0 points of drafts) came from a 32K set that missed 12 % of the model's tokens; Qwen's 128K set
missed 0.6 %.

## Drafter kernels, round tail (2026-12-09, branch pr-draftk)

Exact changes only: `kern_draft_tests dump` gives the same bits as before for every drafter form (16-bit with the
screen, fast, fast with the hot vocabulary; 1 and 4 slots, ring wrap, window cut), `batch_probe` the same drafts kept.

- `hot_select_kernel`: was one CTA of 512 threads per row (7 CTAs for 1 slot), 5 reads of the row from L2 with
  contended shared atomics: latency bound. Now a cluster of 8 CTAs per row; CTA c holds its eighth of the row as keys
  in registers (one read), finds its exact 32 best by (value desc, row asc) with a byte-wise radix select (one atomic
  per warp and digit for the lanes that share the first active lane's digit; warp 0 finds the digit by a suffix scan;
  it stops once every element of the chosen digit is needed), and only when the 32nd key has more ties than it needs,
  a second radix select over ~row picks the lowest rows. Under that strict order the row's 32 best lie among the
  8 x 32 local ones; CTA 0 reads them through distributed shared memory and ranks them (count of better ones), so the
  ids come best first and the result is exact for any number of ties (the old kernel kept at most 512 tie rows).
- `attn_tc_kernel` does qk_prep's work (B5 + B6, `head_prep`: the same norm, sum tree and RoPE arithmetic) for its own
  queries into shared memory (f16, the bits `pack_f16` gave of the f32 Q); the chunk-0 CTAs also write the f32 Q and
  the block's BF16 keys and values for the merge (also when the slot has no context). The chunk's tags and cells are
  loaded in two batches of 16 pieces per thread (the first before that work) instead of 32 dependent loads after a
  barrier. One kernel fewer per layer. The f32 attention (16-bit drafter) keeps qk_prep_kernel.
- The RoPE table (cos and sin in double, rounded to f32) is computed once per block in embed_norm_kernel into the
  scratch (`rope`, 512 bytes per row), not in every layer's qk_prep.
- conv, conv_addnorm, embed_norm, commit_norm and qk_prep load their weights (base kernel taps, norm weights) before
  `griddepcontrol.wait`; they do not depend on the previous kernel.

Critical-path increment per kernel (nsys, `batch_probe same 1 tokens=256`, NIBBLER_STAGE2 full, median, us; under
the profiler):

| Kernel | before | after |
| --- | ---: | ---: |
| hot_select (once per round) | 166.6 | 38.3 |
| attn_tc + qk_prep (per layer) | 28.5 + 4.9 | 19.4 |
| conv_addnorm (2 per layer) | 8.0 | 2.3 |
| conv (2 per layer) | 4.1 | 1.6 |
| attn_merge (per layer) | 5.5 | 3.8 |

`kern_draft_tests hot 131072` (graph of 5 calls, A B B A): candidates + walk 1 slot 685 / 671 -> 576 / 573 us, 4
slots 851 / 785 -> 754 / 758; block 1 slot 680 / 629 -> 626 / 626; commit 8 + round 1 slot 1,492 / 1,369 -> 1,316 /
1,288. `hotsel` on its tie-heavy random rows (T 131,072): 7 rows 137 -> 68 us, 28 rows 138 -> 204 us (there every
element matches every digit; real screen rows leave the later digits nearly empty).

Engine, `batch_probe same N tokens=256`, A B B A, 15 s pauses (GPU 60-71 C, 2,275-2,437 MHz):

| | before | after | after | before |
| --- | ---: | ---: | ---: | ---: |
| same 1: ms per round | 17.5 | 17.0 | 16.8 | 17.8 |
| same 1: tok/s | 187.9 | 190.1 | 194.9 | 184.5 |
| same 4: ms per round | 31.8 | 28.2 | 30.4 | 33.6 |
| same 4: tok/s | 362.3 | 407.7 | 377.9 | 342.7 |

Same 4 kept the same drafts (89 rounds, 59.5 % kept in all four runs).

## Many-row products (`rows.cu`, `draft_prod_rows`, 2026-12-08, branch round-tail)

Since 2026-12-22 the kernel itself lives in `src/kern/prod/rows_core.cuh` (with an epilogue functor; the approximate
head's screen uses it too, src/kern/head) and `rows.cu` is its launch for the drafter.

At 2..8 drafted slots the block runs its NVFP4 products on 16..64 rows (8 per slot) and the screen on 7 per slot.
prod() (up to 32 rows) and the prod_rows tiles let every warp read the f16 activation rows from L2 again for each
weight tile; at 16..64 rows those reads, not the 4-bit weights, bound the products (the screen at 32 rows: 1.5 ms for
143 MB of codes and scales). `draft_prod_rows` stages the rows in shared memory once per CTA and K step instead:

- A CTA of 8 warps takes one K-chain of 8 weight tiles (one tile of 16 outputs per warp); its job is (tile group,
  chain), so grid = groups x C. Weights come in units of 4 K steps, double-buffered in registers and loaded before
  `griddepcontrol.wait` (they do not depend on the previous kernel); the rows come by cp.async in 2-3 stages of 1-2 K
  steps (row stride K-step bytes + 16: no bank conflicts). Template on NT = row tiles of 8 (16..128 rows).
- Bits: the same K-plan as prod() (the matrix's chains C, ascending k within a chain, the same mma.m16n8k16 fragments
  and E4M3/E2M1 decode), the pairwise chain tree, weight_scale_2 last; so every value equals prod() for that row alone,
  for any row count and n_live. C > 1: each warp writes its chain's partial sums, `atomicAdd` on the group's counter,
  and the CTA that finishes a group's last chain adds them in the tree and resets the counter (counters live in the
  scratch at `cnt + 16`, zeroed by `draft_compress` and by the block's first kernel; every call leaves them 0).
- `rows_path` picks it wherever it measured faster (table below): gate|up (768 tiles, 4 chains) at any row count up
  to 64 (up to 40 before 2026-12-22, see "All chains in one warp" below), down at any row count up to 64, the 512-row
  kernel projections from 33 rows, q|k|v (up to 56 rows before lever 18b), o and the screen from 17 rows. The block's
  row count is 8 x ncap, and the engine's drafter graphs come in tiers of 1, 4, 8, 16 slots, so: 1 slot gate|up and
  down, 2-4 slots everything but the kernel projections (screen: 28 rows), 5-8 slots all (screen: 56 rows; since lever
  18b the kernel projections there run as prod() per 32 rows instead, and o and q|k|v with 4 chains per CTA: section
  "The hot screen, o, q|k|v and kp at 33-64 rows" below), 9-16 slots none. The choice never changes a bit.
- The commit's fc product (10,240 inputs, 8..32 rows) reads f16 taps (`draft_commit` overload): the NVFP4 fc rounds
  its f32 input to f16 at the mma anyway, so the engine now writes its taps as f16 (half the bytes) and the bits stay.

`kern_draft_tests rows` (bits vs prod() per row, every shape, 9..128 rows, n_live in a PDL graph, counters back to 0)
and `rowspeed` (us, prod_rows / draft_prod_rows, median of graphs):

| matrix (chains) | MB | 7 rows | 8 | 16 | 24 | 32 | 48 | 64 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| kp 512x2048 (8) | 0.59 | 2.8 / 4.0 | 2.9 / 3.9 | 4.0 / 5.0 | 5.3 / 6.2 | 5.8 / 7.1 | 26.5 / 9.6 | 26.5 / 12.3 | 26.8 / 21.7 |
| q\|k\|v 2560x2048 (8) | 2.95 | 7.1 / 8.2 | 7.1 / 8.1 | 10.9 / 10.9 | 18.6 / 15.0 | 22.2 / 17.1 | 27.0 / 21.9 | 27.5 / 35.3 | 29.3 / 75.3 |
| o 2048x2048 (8) | 2.36 | 8.1 / 7.6 | 6.3 / 7.7 | 9.1 / 9.9 | 14.5 / 12.7 | 16.8 / 15.0 | 26.8 / 19.6 | 27.0 / 25.1 | 35.4 / 50.5 |
| gate\|up 12288x2048 (4) | 14.16 | 33.9 / 24.9 | 33.9 / 25.5 | 45.0 / 31.9 | 72.2 / 37.9 | 87.8 / 44.8 | 101.7 / 107.4 | 102.4 / 130.4 | 110.2 / 215.6 |
| down 2048x6144 (8) | 7.08 | 15.4 / 15.3 | 15.9 / 15.3 | 26.6 / 18.9 | 38.8 / 21.9 | 43.7 / 25.2 | 74.1 / 34.3 | 74.4 / 43.6 | 76.3 / 94.1 |
| fc 2048x10240 (8) | 11.80 | 24.1 / 20.2 | 25.0 / 19.9 | 41.7 / 25.4 | 62.3 / 30.8 | 71.1 / 35.1 | 121.5 / 48.3 | 121.7 / 62.5 | 123.1 / 133.2 |
| screen 248320x2048 (1) | 286.06 | 1,010 / 1,021 | 1,011 / 1,029 | 1,083 / 1,110 | 1,231 / 1,167 | 1,526 / 1,212 | 2,131 / 1,295 | 2,070 / 1,378 | 2,249 / 2,603 |

At 7-16 rows the screen is at the byte model already (1,022 us at 280 GB/s) and stays with prod(). Above 64 rows
(16 slots) the tiles win: they read each weight once for 128 rows, draft_prod_rows keeps 8 tiles per CTA and runs
out of registers and shared memory for its rows. A second run gave gate|up 54 / 50 us at 7-8 rows (the GPU's speed
drifts between runs; the order held in both).

Fast drafter, `kern_draft_tests speed4`, two interleaved runs each, the range of the two (the speed test's commit
takes f32 taps, so its fc stays on prod()):

| Call | base us | round-tail us |
| --- | ---: | ---: |
| block, 1 slot / 4 / 8 / 16 slots | 673-688 / 1,365-1,378 / 2,231-2,258 / 3,024-3,080 | 665 / 1,206-1,220 / 2,043-2,096 / 2,979-3,109 |
| candidates + walk, 1 / 4 / 8 / 16 slots | 1,080-1,089 / 1,677-1,693 / 2,315-2,456 / 2,647-2,823 | 1,082-1,089 / 1,274-1,278 / 1,634-1,649 / 2,637-2,655 |
| commit 8 + round, 1 slot | 1,833-1,837 | 1,832-1,907 |
| commit 32 + round, 4 slots | 3,236-3,237 | 2,757-2,906 |
| commit 32 + round, 8 slots | 4,691-4,731 | 3,873-3,947 |

### All chains in one warp: gate|up at 33-64 rows (lever 18, 2026-12-22, branch pr-l18)

At 5-8 slots (64 block rows) gate|up ran the prod_rows tiles: 91 us alone, ~148 us per layer in the 8-slot round
(ktrace, exclusive), 0.75 ms per round for the 5 layers against a ~50 us byte model per layer. The one-chain form was
slower still above 40 rows (82-128 us): each of the 4 chains' CTAs writes its partial sums (64 rows x 12,288 x 4 B per
chain) and the last one adds them. Now, for a 2- or 4-chain matrix at 33..64 rows, a CTA takes its 8 tiles over the
whole K: the warp runs the chains one after the other (the same ascending k within a chain), keeps the finished chain
sums in registers and adds them in prod()'s pairwise tree ((c0 + c1) + (c2 + c3)) before weight_scale_2. No partials,
no counters, one pass; the rows stream through 4 stages of 2 K steps. 164-215 registers per thread (one CTA per SM,
no spill: `cuobjdump -res-usage`). Bits: every value is still prod()'s for that row alone; `kern_draft_tests rows`
checks both forms against prod() (gate|up at 40, 56, 64 rows, and n_live in a PDL graph).

`kern_draft_tests rowspeed gate` (us; tiles / all chains in one warp / one chain per CTA), two sessions: 48 rows 91.3
/ 50.6 / 82.4 and 90.1 / 48.8 / 93.5, 56 rows 91.5 / 56.5 / 117.8 and 90.0 / 58.8 / 119.0, 64 rows 91.8 / 62.7 / 127.7
and 90.2 / 69.3 / 129.4 (byte model 50.6). In the 8-slot round (ktrace, `batch_probe same 8`): the 5 gate|up products
744 -> 539 us per round, at the same clock for the drafter's kernels (its down products 694 / 694 us). `rows_path` now
sends gate|up to `draft_prod_rows` at every row count up to 64; `g_draft_rows_tree` (tests): 0 forces the one-chain
form. Every wide-pass check (`kern_draft_tests wide`: 16, 8 and 5 slots against each slot alone) and `check` pass.

### The hot screen, o, q|k|v and kp at 33-64 rows (lever 18b, 2026-12-22, branch pr-l18b)

At 8 at once (64 block rows, 56 screen rows, the hot screen of 131,072 ids) the drafter took 2,436 us per round on
master f04f54a (ktrace, `batch_probe same 8 tokens=256`, the served stage set, NVIDIA's checkpoint; median exclusive
us per round, the 5 layers summed): screen 686 + hot_select 227, gate|up 407, down 277, o 140, q|k|v 132 (the
prod_rows tiles: rows_path stopped at 56 rows), kpa 72 + kpm 72, hidden_proj 23. Five exact changes, kept:

- **The hot pick.** hot_select_kernel read all of z (56 x 131,072 f32, 29 MB) in clusters of 8 CTAs per row. From 9
  screen rows the screen runs as `draft_screen_rows` (rows.cu): the staged rows kernel with the epilogue `ScreenKeys`,
  which besides y writes per row the largest selection key (hot_key's order) of each CTA's 128 ids, a chunk, into
  `ck` (scratch `L.ck`, 2,048 chunks per row). `hot_pick_kernel` (one CTA of 512 per row) finds kappa, the 32nd
  largest chunk key, by hot_select's radix steps. 32 chunks with keys >= kappa hold 32 ids with keys >= kappa, so an id
  of a chunk below kappa has 32 better ones under the strict order (key desc, column asc) and can never be among the
  32 best, extras included. The kernel reads only the chunks with keys >= kappa (32 of 1,024 unless chunk maxima tie
  at kappa) and the extras, in passes of 32 chunks that carry the best 32 so far, each pass a radix select (the 32nd
  key, then the lowest columns of its ties), and ranks the 32: the same ids in the same order as hot_select_kernel
  for any values. `hotsel`, T 131,072: 7 / 28 / 56 / 112 rows 45.9 / 131.0 / 284.3 / 532.5 us -> 15.0 / 15.3 / 19.2
  / 26.5 us. In the round 227 -> 10 us at 8 at once, 108 -> 9 us at 4 at once.
- **Screen stores skipped.** `ScreenKeys` also keeps 32 running maxima per row (`run`, after draft_prod_rows' counters
  in `cnt`, zeroed by embed_norm_kernel): slot s = atomicMax of the keys of chunks c = s mod 32. Once no slot is 0,
  32 distinct chunks have keys >= the smallest slot, so it is a lower bound of kappa; a chunk below it is never read by
  the pick, and its 128 values are not stored (a stale read of the slots only lowers the bound). Screen 686 -> 575 us
  at 8 at once (the byte model of its 151 MB of codes and scales: ~555 us), 611 -> 551 at 4 at once.
- **o and q|k|v with 4 chains per CTA** (rows_core.cuh `partial`, src/kern/prod README "The staged rows kernel with
  4 of 8 chains per CTA"): at 33..64 rows, 2 CTAs per tile group instead of 8, a quarter of the partial sums.
  `rows_path` sends q|k|v to draft_prod_rows up to 64 rows. o 140 -> 122 us, q|k|v 132 -> 119 (but the conv kernel
  before it took ~5 us more: net ~-8).
- **kpa and kpm as prod() per 32 rows** (draft_block's `mp`, `cnt[8 + g]` the live rows per group): draft_prod_rows
  ran 4 tile groups x 8 chains (32 CTAs) and a last CTA per group adding 8 partial sums. In isolation the two are equal
  (rowspeed: 9.9 us at 56 rows against 5.7 + 5.2), in the round prod() wins: a trace pair with one binary, the split
  off / on / on / off: kpa + kpm 134 / 97 / 97 / 134 us, the conv kernels after them +3 us, drafter 2,063 / 2,038 /
  2,050 / 2,076 us.
- **hidden_proj per 32 rows** as prod() (S3): above 32 rows prod_rows ran its tiles (4 CTAs), 23 us at 56 rows;
  two prod() calls 8 us. prod_rows has prod()'s bits per row, so the split changes none.

Before / after, the same session, base and new back to back (ktrace as above; the drafter's part of each round, the
rounds of the two runs paired by order: the same tokens, the same 113 rounds): 8 at once drafter 2,438 -> 2,058 us per
round (paired median -378 us), the round -349 us (median; mean -298) of 29.8 ms; 4 at once drafter 1,759 -> 1,596
(paired -159 us), the round -103 us of 23.4 ms. The target's part moved +24 / +50 us (paired medians), as much as it
moves between two runs of one binary (+59 / +88 us). At 1 slot nothing changes (7 screen rows); at 9-16 slots neither
(64+ screen rows: the prod_rows tiles and hot_select).

Measured and dropped: o, q|k|v, kp and down with the reduction through a cluster's shared memory (slower everywhere;
src/kern/prod README); 2 chains per CTA; 4 chains for kp, down and fc (rowspeed at 64 rows: kp 18.4 against 11.2 us,
down 45.7 / 39.7, fc 74.4 / 56.3); silu_mul with one CTA per row or 4 columns per thread (down -42 us per round, but
silu_mul +26 us and gate|up +19, or silu_mul +50: drafter 2,183 / 2,188 against 2,184-2,190 us). down (283 us at 64 rows against a ~130 us byte model for its 5
x 7.1 MB) and gate|up (408 against ~260) stay as they are.

Tests: `kern_draft_tests rows` checks the 4-chain form against prod() per row for every 8-chain shape at 40, 56, 64
rows (g_draft_rows_cl 1 forces it on kp, down and fc too); `hotsel` checks the pick against the CPU order and against
draft_hot_select with the same extras; `hot 131072` runs whole rounds at 2, 3, 4, 5, 8 slots (n_live, without and
with 300 extras that win places) with every change off (g_draft_hot_pick, g_draft_rows_cl, g_draft_kp_split = 0) and
on, the screen's values poisoned before the second run (a skipped chunk read by the pick would show), every output
bit for bit; `dump` gives the same file as master f04f54a.

## The block against its bytes (lever 7 of docs/LEVERS.md, 2026-12-21, branch pr-lv7)

Question: the block's products take 0.8 ms per round against ~0.45 ms of NVFP4 bytes (docs/research), so which
products sit far from their byte time? Answer: none. The 0.45 ms left out the ring: at 1 slot the block reads 138.6 MB
of NVFP4 weights (27.7 MB per layer: kp 0.59 x 2, q|k|v 2.95, o 2.36, gate|up 14.16, down 7.08) plus 10.5 MB of ring
cells (2,047 positions x 1 KB x 5 layers), 149 MB = 548 us at 272 GB/s. The block takes 619-711 us
(`kern_draft_tests speed4`, the session's GPU clock decides), 87-89 % of that floor.

nsys (`--cuda-graph-trace=node`, the 1-slot block graph of `kern_draft_tests`, 55 calls, median increment = end minus
the previous kernel's end, mean of the 5 layers, us; sum 619 = the call's time):

| kernel | us | bytes at 272 GB/s |
| --- | ---: | ---: |
| conv_addnorm x 2, conv x 2, silu_mul | 2.7 + 2.1 + 1.7 + 1.9 + 1.7 | - |
| kp products x 2 (32 CTAs) | 1.9 + 1.9 | 2.2 + 2.2 |
| q\|k\|v (160 CTAs) | 7.6 | 10.8 |
| attn_tc (34 CTAs) + merge | 15.2 + 6.4 | 7.7 (ring) |
| o (128 CTAs) | 12.0 | 8.7 |
| gate\|up (`draft_prod_rows`, 384 CTAs) | 44.6 | 52.1 |
| down (`draft_prod_rows`, 128 CTAs) | 23.3 | 26.0 |

The products together take less than their bytes: they load their first weights before the PDL wait while the small
kernels run. What is left is DRAM idling during the latency chains of attention + merge and the small kernels, about
10 us per layer; o's own weights already stream during the attention.

Tried at 1 slot, the same bits, not kept (`kern_draft_tests` with an env switch, configurations interleaved in one
process, median of 5-7 passes; block 1 slot unless said):

- L2 prefetch (`cp.async.bulk.prefetch.L2`) of coming weights from a kernel that waits anyway, before its PDL wait:
  o + kp from attn_merge 631.6 -> 644.3 us; plus gate|up's second and third quarters 639-640; plus the tails of down
  (from silu_mul) and q|k|v (from the layer's first conv_addnorm) 639.0. In nsys the attention got slower (15.1 ->
  18.0 us: its ring reads queue behind the prefetch), o faster (11.9 -> 9.4), gate|up not at all (44.5 -> 44.9).
- The layer's ring cells into L2 at the layer's start (conv_addnorm after its wait) or before q|k|v (conv), as
  per-line `prefetch.global.L2` or bulk: 706.8 against 714.0-720.8 (all four slower).
- gate|up's 8-row kernel at 3 or 4 CTAs per SM (`__launch_bounds__(256, 3 / 4)`: 80 / 64 registers, the latter
  spilling): 652.3 / 685.6 against 656.5.
- `draft_prod_rows` for o, q|k|v or the kp products at 8 rows: 648.7 / 663.6 / 659.7 against 656.5 (noise or worse).
- attn_tc loading all its cells before the queries' norm and RoPE (191 registers): 718.4 against 714.9.
- attn_merge's block-key loops unrolled (`sb` out of local memory, 32 bytes of stack gone): 666.6 against 654.0.

### Attention with one key/value buffer (kept, from 2 slots)

attn_tc_kernel holds the chunk's keys and values in two f16 buffers plus Q's staging: 91.6 KB of shared memory, one
CTA per SM. From 2 slots the attention has 68+ CTAs (4 slots 136, 8 slots 272) and runs in waves: 80 us per layer at
4 slots, 154 at 8 (nsys). `attn_tc2_kernel` uses one buffer of 34.8 KB: Q's f16 rows pass through it, then the keys
for S = Q K^T, then the values replace them for O = P V (their loads issued right after the keys are stored, so S and
the softmax cover their latency); 40 KB with the static arrays, 232 registers, two CTAs per SM. The same fragments,
mma and orders: the same bits. Both kernels share their parts (`tc_qprep`, `tc_qfrag`, `tc_scores`, `tc_softmax`,
`tc_pv_store`). `draft_block` takes attn_tc_kernel for one slot (34 CTAs; there the two-buffer kernel's chain is
shorter: attn_tc2 alone measured 631.8 -> 653.7 us per 1-slot block) and attn_tc2_kernel from 2 slots.

- Bits: `kern_draft_tests dump` of the base and the new build (16-bit, fast, fast with hot vocabulary; 1 and 4
  slots, ring wrap, window cut) has the same SHA-256 (D12AF724...); `kern_draft_tests check` 40/40 (each slot alone,
  through attn_tc_kernel, equals its row in the 4-, 5-, 8- and 16-slot passes, through attn_tc2_kernel);
  `forward_tests parallel identity` 22/22, `forward_tests drafted chat` 10/10, `batch_probe identity` 16/8/5 at once
  equal to alone.
- `kern_draft_tests speed4`, base / new / new / base in one GPU lock (us per call; the test's slots share one ring):

| call | base | new | new | base |
| --- | ---: | ---: | ---: | ---: |
| block, 1 slot | 636.1 | 638.2 | 634.1 | 648.9 |
| block, 4 slots | 1,264.2 | 1,171.4 | 1,163.8 | 1,235.0 |
| block, 8 slots | 2,214.6 | 2,101.2 | 2,063.6 | 2,203.1 |
| block, 16 slots | 3,308.7 | 3,209.5 | 2,993.8 | 3,417.5 |
| commit 32 + round, 4 slots | 2,761.6 | 2,705.7 | 2,655.1 | 2,727.0 |
| commit 32 + round, 8 slots | 4,074.0 | 4,063.9 | 3,906.6 | 4,096.4 |

  Block -6 % at 4 slots, -6 % at 8, -8 % at 16; the round with commit -2 %.
- Engine, `batch_probe speed 1 4 8 tokens=128` A B B A in one GPU lock (served checkpoint; the same drafts kept: 52.0 /
  55.5 / 59.3 %): decoding tok/s 1 at once 149.6 / 145.7 / 147.7 / 148.9, 4 at once 251.9 / 245.8 / 255.2 / 250.5,
  8 at once 325.4 / 319.3 / 329.8 / 327.5. The expected -0.06 to -0.1 ms of a 38-48 ms round (0.2 %) is below the
  run-to-run spread (1-3 %): not measurable in the engine.

## Kernels (one round, per layer)

conv_addnorm (the previous half's output conv, residual add, norm; layer 0: embed_norm, which also writes the RoPE
table of every block row's position for all 5 layers), kernel_projection product, conv, q/k/v products, qk_prep
(q_norm, k_norm, RoPE, BF16 block keys; the tensor-core path does it inside attn_tc), attn_chunk (CTA per slot, kv
head, 64 positions; padded shared rows: Q 132 floats, K/V 136 bf16; P reuses the keys' space) or attn_tc (attn_tc2
from 2 slots), attn_merge, o product, conv_addnorm, kernel_projection, conv, gate, up, silu_mul (BF16 out), down. Then the final norm, the head
(`head()` on rows 1..7 of every slot, x16 input), hidden_proj, lattice (CTA per slot and row), walk (warp per slot).
The fast drafter's block: 66 launches up to 4 slots (71 before 2026-12-09: one qk_prep fewer per layer).

## Drafts while the model thinks (M7, 2026-12-08, `think_probe`)

The speed test's three "think, then code" prompts (C++, C#, JS; reasoning effort high, thinking open, sampled as the
server's default: T 1, top-p 0.95, top-k 20, seed 42). Nibbler keeps 41-44 % of its drafts there (37.6-38.0 % inside
the thinking, 49-51 % after it), Basalt 63-68 %. Measured with `think_probe` (every round offers all 7 drafts, 1,500
thinking tokens per prompt, 1,905 first drafts):

- The drafter is not worse while thinking than its calibration says: kept share by q, inside the thinking, 0.31 ->
  0.26, 0.50 -> 0.39, 0.62 -> 0.51, 0.75 -> 0.68, 0.88 -> 0.80, 0.97 -> 0.96 - the same as Basalt's own table for its
  DFlash 2 windows (0.32 / 0.50 / 0.64 / 0.75 / 0.85 / 0.93, spec 11 2.6). The 16-bit drafter (then NIBBLER_DRAFT16=1, removed
  2026-12-22) gives the same numbers as the fast one (first draft equal to the target's argmax 65.5 % against 64.9 %).
- The limit is the text: at T 1 the target's own argmax equals its draw only 71.3 % of the time while thinking; the
  drafter's first draft equals the target's argmax 66.6 % of the time and its draw 55.6 %. The same prompt greedy
  (C++, 1,500 tokens): first draft kept 76 %, 3.07 tokens per round, 108 tok/s while thinking (sampled: 2.22, 84).
- The 40 % against 65 % is the window rule, not the drafts. Replaying the rounds (q and kept per round) under
  Basalt's survival threshold (0.35) gives 70 % kept but 2.0 tokens per round and 5-7 % fewer tok/s than our A13 rule
  (2.25-2.30 tokens per round, 41-46 % kept); the A13 rule with the calibration measured after the fact is within
  1 % of the online one. Offering a draft at a 20-30 % chance pays here because a row costs 1.1-1.6 ms of a 22.6 ms
  round (measured: 22.6, 24.2, 25.3, 26.4, 27.4, 28.4, 29.2, 30.3 ms for 1..8 rows with the drafter block).
- Tried and dropped (no gain, not kept): drawing each draft from the selector's distribution with the uniform the
  target will draw that position with (Philox is keyed by position, so the drafter knows it): 52.8-55.9 % against
  55.6 % greedy for the first draft, at any selector temperature 0.5-1.5. It would give 100 % with the target's own
  distribution, but the selector's order below its first candidate differs from the target's too often. A sampled
  prior of q^1.5 for the calibration (closer to the table above): tok/s unchanged in the replay (+-0.3 %).
  Prompt-lookup drafts off (same text, 3,500-token budget): 95.8 / 91.7 / 97.9 tok/s against 97.2 / 90.5 / 94.8,
  i.e. no effect either way.
- What could still pay: a second candidate at the first draft (a 2-branch tree, engine work): the target's draw is
  the selector's second candidate in 28.6 % of the first drafts it rejects, so the first position would hold 68.3 %
  instead of 55.6 % (three candidates: 74.3 %).

## Tests (`tests/kern/draft`, `kern_draft_tests [all|check|wide|speed|speed4|hot [N]|hotsel|dump <file>]`)

`hotsel` (no model files): `draft_hot_select` on random rows full of ties (coarse grids, +0 / -0, rows of one value)
at T = 1,024 .. 247,936 and n_live, against a CPU sort; `draft_hot_pick` on the same rows (T >= 65,536) from chunk keys
made on the host, with extras on some rows, against the CPU order and against draft_hot_select given the same extras;
then both speeds. `dump <file>`: the round outputs (h,
candidates, head values, g, path, drafts, q) of fixed cases for the 16-bit drafter with the screen, the fast drafter
and the fast drafter with the hot vocabulary, 1 and 4 slots, ring wrap and window cut; two builds' files compare bit
for bit.

39 checks (wide: only the three 8/16-slot checks; speed4: only the fast drafter's speeds). Wide passes (M8), for the
16-bit drafter, with the screen and for the fast drafter: each of 16 slots alone equals its row in a 16-slot pass,
an 8-slot pass, a 5-slot pass and a 16-slot pass with n_live 11 equal their rows of it, bit for bit. The fast path: screen candidates and drafts 28/28, tensor-core
attention drafts >= 26/28 (h <= 5e-2), NVFP4 drafter h rel. RMS <= 0.35 (measured 0.21-0.23) and drafts >= 24/28
(measured 28/28), bit identity for each. `draft_probe <case> [tokens] [dump]` runs greedy 1-row rounds through the
engine and prints drafts kept per block, per-slot agreement, loop AL and mean q (the AL sweep above); several cases
joined by commas run with one model load and end with the pooled numbers. `hot [N]` (also in `all`, N = 98304): the
hot screen's candidates all lie in the set, its ids ascend, wide passes are bit-identical, whole rounds with lever
18b's forms on and off are bit-identical (section "The hot screen, o, q|k|v and kp at 33-64 rows"), then both speeds.
`think_probe <0|1|2> gen|all7 [tokens] [temp] [dump]` runs the speed test's think-then-code prompts through the
engine (Generator with the A13 rule, or 7 drafts every round) and splits tok/s, drafts offered / kept and the kept
share by draft slot and q bin into thinking and answer (section above). `batch_probe` (M8) runs 16 coding tasks
through `Batch`: `speed [N ..] [tokens=T] [cost=slots|rows] [whole=W] [rows=R]` (total tok/s, tokens per
request-round, drafts kept per request and per draft position), `rounds [reps] [slots=..]` (the T(n, R) table of
policy.cpp), `identity [N ..]` (greedy and sampled requests at once equal to each alone); `kv=GiB ctx=N snap=N`
size the core (default small; the server's is kv=4 ctx=524288 snap=32). The 16-bit path,
30 checks, real weights, taps of `chat/03_code_python` from `forward_ref.py` (158 positions):

- RoPE table bits; commit of 158 positions: tags 158/158, ring cells 400,963 of 404,480 bit-equal to the reference,
  the rest one BF16 step apart (largest 2.3e-2 of the head RMS); c rel. RMS 4.2e-7; groups of 1/5/32 bit-equal;
  `ring_end` writes 200..202 and leaves 203..207.
- Layer 0 of 4 real blocks: a' 1.7e-7, Q 1.3e-7, att 9.2e-5 (rel. RMS).
- Blocks at p = 63, 64, 100, 157 (real), at p = 2300 with lo 0 and 2200 (ring wrap, window cut) and the spec 4.11
  context: h rel. RMS <= 7.6e-3 (s411: 2.0e-2, a random-looking context with large values); candidates differ only at
  the top-16 border; drafts 7/7 equal in all 6 real/wrap blocks; s411 4/7 with the first difference at a near tie.
  The mma truncation (about 1e-5 of sum|p| per product) grows to 0.3-0.8 % of h over 5 layers; the reference's own
  engine-vs-exact spread is 0.56-0.69 %. Since drafts only cost AL, the gate is AL (below), not bits.
- Bit identity: each slot alone = its row in a 4-slot pass, permuted slots, n_live 2 of 4: 0 differences.
- A PDL graph (commit 8 rows + round of 4 slots) equals plain launches.

## Speed of the fast drafter (2026-12-08, same method; screen + NVFP4 + tensor-core attention)

| Call | 16-bit (below) us | fast us |
| --- | --- | --- |
| block, 1 slot / 4 slots | 2,096 / 2,893 | 689 / 1,427 |
| candidates + walk, 1 slot / 4 slots | 3,760 / 4,524 | 1,048 / 1,966 |
| commit, 8 rows / 32 rows | 211 / 244 | 53 / 148 |
| round, 1 slot | 6,064 | 1,783 |
| commit 8 + round, 1 slot | 6,458 | 1,853 |
| commit 32 + round, 4 slots | 7,292 | 3,606 |
| block / walk, 8 slots (one call, M8) | - | 2,364 / 2,307 |
| commit 32 + round, 8 slots: one call / two calls of 4 | - | 4,850 / 6,389 |
| commit 32 + round, 16 slots: one call / four calls of 4 | - | 6,096 / 12,544 |

Steps (round, 1 slot): screen 3,259 us, + NVFP4 matrices 1,943, + tensor-core attention (64 keys) 1,842, 128 keys
1,762; fusing q|k|v and gate|up saved 15 launches but no time. The engine's round with the drafter costs about
1.5-2.5 ms more than without (forward_tests speed; 16-bit: 5.7 ms).

## Speed (2026-12-08; graph of 5 calls, median of 7; ring full: 2,047 context positions per row)

Byte model at 280 GB/s: block 493.1 MB (own weights 0.46 GiB), candidates + walk 1,018.3 MB (the full BF16 head),
commit 52.4 MB (fc + k/v).

| Call | us | % of byte model |
| --- | --- | --- |
| block, 1 slot | 2,096 | 84 % |
| block, 4 slots | 2,893 | 61 % |
| candidates + walk, 1 slot | 3,760 | 97 % |
| candidates + walk, 4 slots | 4,524 | 80 % |
| commit, 8 rows / 32 rows | 211 / 244 | 89 % / 77 % |
| round, 1 slot | 6,064 | 89 % |
| commit 8 + round, 1 slot | 6,458 | 86 % |
| commit 32 + round, 4 slots | 7,292 | 77 % |

First working version: block 2,337 us (1 slot), 3,792 us (4 slots). Padded shared rows, a parallel merge and BF16
outputs of the norms for the products: 2,105 / 2,892 us. 32-key chunks measured slower (2,211 / 3,264 us), kept at 64.
nsys, 1 slot: gate/up products about 909 us (268 GB/s), q/o/down 779 us, attention 247 us (49 us per layer), conv
56 us, merge 39 us. At 4 slots the f32 attention (CUDA cores, about 6x its compute minimum) is the gap; a tensor-core
attention is the next step. The head pass is 62 % of a round; stage 2's two-plane head (A15) halves it.
