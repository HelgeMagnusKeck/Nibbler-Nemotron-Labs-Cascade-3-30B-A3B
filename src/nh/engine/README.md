# src/nh/engine - the server's Engine on nh::Model

`fp4::Engine` (`src/server/engine_api.h`) for Cascade-3: one launch thread serves up to `--slots` requests at a time (1; up
to 8 on the N1X, always 1 on the RTX 4070), further ones in the order they came; everything else here decides what a
request does not have to read again, what it may write, and what a start will take.

| File | What it holds |
|---|---|
| `engine.cpp` | the launch thread: the slots, resume, read, write, status |
| `constraint.h/.cpp` | a request's rules on the next token: a forced call's name, a grammar; drawing again on the CPU |
| `host_tier.h` | the books of `--host-cache-gib` (which conversation lies in which block); plain C++, no copies |
| `setup.h`, `plan.cpp` | from the server's `Settings` to a start, its memory by part, `--plan` |

Libraries: `fp4_nh_rules` (constraint, no CUDA; `tests/nh/engine`, target `nh_rules_tests`) and `fp4_nh_engine`.

## A request

1. **Resume.** The longest stored beginning of the prompt is found and brought into place (next section).
2. **Read.** One chunk of the prompt path at a time, cut as `PrefillRunner::run` would cut the whole prompt, or in parts
   while others write (below). Between two chunks the engine publishes how far it is and looks at the cancel flag: a
   cancelled read ends after at most one chunk (16,384 tokens, up to 2 s), and what was read is kept as a resume point.
3. **Write.** Each round is a plain step or a verify step of drafts, copied from the text itself (`src/nh/draft.h`) or
   written by the draft model if one is loaded (`src/nh/dflash/share.h`), at most `Model::max_draft_rows()` rows, or one
   step for all that write (`Model::batch`). Tokens go to the sink as they come.

## Several requests at once

`loop()` goes round: requests from the queue into idle slots, one part of one waiting prompt, then rounds of writing.

- **One request that writes** takes the path of one sequence, with its graphs and its numbers. **Two or more** share a
  step; their drafts share its rows (`share_rows.h`). With the draft model loaded, one pass of it before the step drafts
  for all whose text promises no better copy; a request it does not pay for lets it rest (`DraftShare`).
- **Reading beside writers** goes in parts of 1,536 tokens (`kPartRows`), about 0.22 s each. After a part the writers get a
  quarter of its time, at least a round. A writer's longest pause was 0.29, 0.31 and 0.36 s in three runs (the last with
  compilers beside it) while 30,000 tokens were read at 4,400 to 5,000 tok/s (alone: 9,400). Parts of 2,048 gave 0.29 to
  0.34 s on a quiet machine, 0.39 and 0.51 s on a busy one, and read at 3,800 to 6,400. Parts of 1,024 / 1,536 / 2,048 /
  4,096 tokens with no writer read at 5,900 / 7,000 / 7,600 / 7,300 tok/s. While nobody writes the chunks are whole.
- **Of several prompts** the one with the least left goes first; one that stood still for 2 s goes before it.
- **Prompts with the same long beginning** that come together (an agent's helpers) are read once: a request whose
  beginning a slot is just reading waits in the queue for a resume point where the two part (`waits_for_read`). Three
  prompts of 6,815 tokens that share all but the last few read 6,841 in all. That needs the others to come before the
  read has passed the place: on an idle engine a prompt of up to 16,384 tokens is one chunk, and when the others come
  while it runs, the second reads the beginning again and leaves the resume point for the third (13,643 in all).
- **A request's rules, sampling, stop conditions, drafts and counters** are in its `Slot`. The rules are looked at right
  after the step, for all slots, because the next step overwrites the logits.

Measured on the N1X (2026-12-25, programs in different languages, 320 tokens each, greedy, own prompts, all sent at once,
means of two runs each, in the order 8 slots, 1, 1, 8):

| Requests at once | tok/s in all, `--slots 8` | `--slots 1` | gain | the last first token, `--slots 8` | `--slots 1` |
|---:|---:|---:|---:|---:|---:|
| 1 | 126 | 130 | none | 0.11 s | 0.10 s |
| 2 | 159 | 129 | 1.24x | 0.21 s | 2.6 s |
| 4 | 206 | 129 | 1.60x | 0.42 s | 7.5 s |
| 8 | 258 | 129 | 2.00x | 0.94 s | 17.4 s |

Since then steps of up to 8 rows run as one chain. With 400 tokens each, A B B A against the build before it: 1 / 2 / 4 / 8 at once
130 / 163 / 220 / 270 -> 131 / 189 / 242 / 292 tok/s.

(One request alone takes the same path either way; its two figures differ by the session's noise.) Requests that each
repeat a file of their own, 600 tokens: 1 / 2 / 4 / 8 at once 672 / 740 / 697 / 706 tok/s in all, their reads included.

It is less than rows of one text would give (`src/nh/README.md`, "Several requests at once"): a step's time is the bytes it
reads, and 8 unrelated texts choose mostly different experts.

## The conversation cache

A Mamba state cannot be rewound, so a conversation can only go on from a position where the state was saved.

- **The live sequences.** K and V of a slot's last request stay on the GPU, with the state at their end. A next turn
  that begins with exactly these ids goes on there.
- **Which slot.** A request goes on in the idle slot that holds its beginning, unless the conversation there would lose 1,024
  tokens or more it could be resumed at. Then, and when that slot is busy, the beginning is copied to another idle slot
  (`Model::copy_from`): an empty one, else the one used longest ago.
- **Snapshots** (`--snapshots`; 4 and 2 for each slot without it): the state after a prompt's last id, in pinned RAM (50
  MiB each, the logits after it included). One is taken at each prompt's end, where a prompt leaves everything known (conversations with a long common
  beginning), at a cancelled read's last chunk, and every `--snap-stride` tokens if asked for. The one at the end is saved
  once the first token is out, so the client does not wait for the copy (7 to 14 ms a turn of an agent when it did). A
  snapshot is of use while the K and V before it are on the GPU or in the host tier.
- **The same prompt again** (an answer to be written anew) restores its own end's snapshot and draws the first token from
  the stored logits with the same draw number, so nothing is read, and greedy or seeded, the reply is the one a cold read
  gives. The usage counts all but one token as cached, because clients divide by the tokens read.
- **The host tier** (`--host-cache-gib`, off): before another conversation takes the GPU's cache, the K and V up to the old
  one's last snapshot are copied to pinned RAM, in blocks of 2,048 positions; blocks that are already there are not
  copied again. Its next turn copies them back. 1 GiB holds 338K tokens. The conversation used longest ago makes room.
- `cache_salt` separates all of this; `cache_prompt: false` reads cold and leaves nothing behind.

Measured on the N1X (2026-12-25, 20,307 and 30,295 token prompts, end to end): cold 1,872 ms and 3,538 ms; the same prompt
again 1.2 ms; back from the host tier 5 to 9 ms.

## Structured output and forced calls

The sampler on the GPU knows no grammar. A choice the rules refuse is drawn again on the CPU from the same logits among
the allowed ids, with the request's own sampling. Drafts are cut at the first token the rules refuse before they are
checked, so speculation goes on under a grammar and only the last token of a round can be refused. A grammar starts at
once, after `</think>`, or at each `<tool_call>` (`RequestSpec::GrammarSpec`).

What a json_schema costs while writing (N1X, 2026-12-25, 1,024 tokens of JSON records, greedy, three runs each way in
turn): nothing measurable, 8.4 to 8.6 ms a round with it and 8.4 to 8.6 without (121-125 against 118-122 tok/s). The
first schema of a process costs about 70 ms (the vocabulary's indexes and the compile), one already compiled nothing.

## The plan

`Engine::plan` runs the arithmetic of a start (`resolve`, `Model::plan`, `need_of`) on the checkpoint's headers. It opens no
CUDA context and allocates nothing. The keys are those of the other Nibbler servers, so the app reads them as they are.

What a process takes beyond its own allocations (CUDA's context, the kernels, the graphs) cannot be computed, so it is
measured (`kContextBytes` 193 MiB, `kBatchGraphs` 14 MiB with more than one slot, `kDraftGraphs` 7 MiB if the draft model is
loaded too, `kContextPinned` 74 MiB; the table's rows are from before `rows.cu` and `sample_rows`, with 161, 20 and 70, but for
those that say so). The table
compares the plan with Windows' counters of the loaded server (N1X, 2026-12-25), at the end of the load and after a long read, verify steps and all snapshots:

| Options (GiB) | GPU: plan | GPU: real | Pinned: plan | Pinned: real, all snapshots taken |
|---|---:|---:|---:|---:|
| `--ctx 262144`, steps of up to 64 rows | 18.335 | 18.334 | 1.0255 | 1.0254 |
| the same, steps of up to 8 (before `verify.cu`, as the rows below) | 18.095 | 18.094 | 1.0255 | 1.0254 |
| `--ctx 262144 --slots 8 --snapshots 6`, steps of up to 64 rows | 24.105 | 24.105-24.106 | 1.0255 | 1.0254 |
| `--ctx 65536 --slots 4`, the same | 18.403 | 18.402-18.403 | 1.3185 | 1.3184 |
| `--ctx 262144 --slots 8 --snapshots 6 --drafter-dir ...` | 25.018 | 25.018 | 1.1505 | not compared |
| `--ctx 65536 --slots 4 --snapshots 6 --drafter-dir ...` | 19.047 | 19.047 | 1.1505 | not compared |
| since steps of 2 to 8 rows are a chain: `--ctx 65536` | 17.904 | 17.904 | 1.0255 | not compared |
| the same: `--ctx 65536 --slots 4` | 18.689 | 18.688 | 1.3185 | not compared |
| the same: `--ctx 262144 --slots 8 --snapshots 6 --drafter-dir ...` | 25.149 | 25.149 | 1.1505 | not compared |
| since steps of up to 128 rows (2026-12-26): `--ctx 65536` | 18.139 | 18.139 | 1.0255 | not compared |
| the same: `--ctx 262144` | 18.882 | 18.883 | 1.0255 | not compared |
| the same: `--ctx 65536 --slots 4` | 18.924 | 18.920 | 1.3185 | not compared |
| the same: `--ctx 262144 --slots 8 --snapshots 6 --drafter-dir ...` | 25.414 | 25.412 | 1.1505 | not compared |
| `--ctx 65536 --prompt-chunk 8192 --snapshots 2` | 17.311 | 17.310-17.311 | 0.8255 | 0.8262 |
| `--ctx 262144 --no-kv8 --host-cache-gib 2` | 18.821 | 18.824-18.825 | 3.0037 | 3.0059 |

Pinned memory is planned full; a snapshot is allocated when it is first used, so a fresh server holds 0.29 GiB less with 6
of them. (The last two rows were measured before the logits were added to a snapshot: 2 MiB each on both sides,
since the driver pins whole pieces of 2 MiB.) **For the RTX 4070 the two
constants are the N1X's, not measured there.** The rest of its plan is the load's own arithmetic, the number of experts on
the GPU included; that number also depends on the GPU memory other programs hold at that moment, and the plan takes it
from Windows' counters where the load asks CUDA (not compared there either).

## Environment switches (for A B runs, read at start)

`NIBBLER_NO_KV8`, `NIBBLER_NO_SPEC` (no drafts), `NIBBLER_NO_ADAPT`, `NIBBLER_NO_LEND` turn the option of that name off whatever the
command line says. `NIBBLER_SAVE_ROUTING=<file>`, `NIBBLER_CORES_REPORT=1`, `NIBBLER_ROUTE_TRACE=<file>`,
`NIBBLER_STEP_REPORT=1` (what the steps of several requests took, on stderr at each pause): `engine.cpp`, `after_request()`.
