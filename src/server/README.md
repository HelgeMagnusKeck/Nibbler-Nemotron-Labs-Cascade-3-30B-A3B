# src/server - the OpenAI-compatible API server (nibbler)

Library target `fp4_server` (links `fp4_net`, `fp4_chat`, `fp4_json`, `fp4_text`, `fp4_media`, `fp4_grammar`, `bcrypt`,
`synchronization`) and the executable `nibbler.exe` (also `fp4_engine` and `fp4_vision` when they are in the build). It turns HTTP requests (OpenAI chat and text completions, Anthropic Messages, OpenAI
Responses) into `RequestSpec`s for an `Engine` and the engine's token ids
back into Basalt-shaped JSON and SSE (docs/spec/14-api-compat.md). Today the only engine is the `FakeEngine`
(`nibbler --fake`); the real one (src/engine) implements the same `engine_api.h`. Tests: `tests/server`
(target `server_tests`).

## In the Cascade fork

Here `nibbler.exe` is built with the Nemotron-Labs-Cascade-3 engine (`src/nh/engine`, `FP4_WITH_NH`; its README: the
request loop, the conversation cache, the plan) in place of Nibbler's Qwen4 engine. The rest of this README describes
upstream's server and still holds for the HTTP side. What differs:

| What | In this fork |
| --- | --- |
| Model id | `nemotron-cascade-3-30b-a3b-nibbler` (`--alias` changes it) |
| Port | 8086 (`--port`) |
| Context | `--ctx`; without it 262,144 tokens (the most the model reads) on the N1X, 65,536 on the RTX 4070 laptop |
| Slots | `--slots`: 1 without it, up to 8 on the N1X, always 1 on the RTX 4070; further requests queue in arrival order (`status.queued`). How they share the GPU: src/nh/engine/README.md, "Several requests at once" |
| Conversation cache | each slot's live sequence plus `--snapshots` saved states (without it 4 and 2 for each slot; a Mamba state cannot be rewound), the same prompt again without reading, and with `--host-cache-gib` the conversations another one pushed out of the GPU's cache; `cache_salt` separates them, `cache_prompt: false` reads cold and keeps nothing |
| Structured output | served as below ("Structured output"), with this vocabulary's ids: `<\|im_end\|>` 11, `<tool_call>` 14, `</tool_call>` 15. The engine draws a refused choice again on the CPU instead of masking its rows on the GPU |
| Forced calls | the opening is `"\n<tool_call>\n<function=NAME>\n"`: the model writes a newline between `</think>` and a call and the template prints it, so the next turn finds the same ids in the cache |
| Thinking's end | `think_control()` is false: the server's second passes (below); they go on in the conversation cache |
| Pictures and video | refused with a 400 (`this model reads text only`) before anything is fetched or decoded; the vision tower is not built. `modalities` in `/props` say so |
| Drafts | copied from the text so far or the request's `prediction` (`--copy`), and with `--drafter-dir` from a DFlash 2 draft model (src/nh/README.md, "The draft model") |
| Token ids | the added tokens are the ids 0 to 999: `<\|im_end\|>` 11 and `</s>` 2 end a reply, `</think>` 13 (`generate.cpp`) |
| `/props` | also `nibbler.memory`, what this start took by part (the names of the plan's `need`), and `nibbler.options`, the options it runs with |
| `/metrics` | also `engine.context`: tokens the context can hold and holds (`size`, `used`), the same of the host cache (`host_size`, `host_used`) |

### Options (`options.h`, `options.cpp`)

One table holds every option: its name, its argument, its `--no-` form, its help lines and the function that sets the
field. The command line, `--help` and the error messages are made from it. **To add one:** a line in `kTable` under its
section; a field in `Settings` (`engine_api.h`) if the engine needs it; `resolve()` in `src/nh/engine/plan.cpp` to act on
it, and `options_json()` there to show it in `/props`. The Nibbler app reads `--help` (an option is a line that starts
with `--`) to know which switches it can offer, so a new option needs no version check there.

Three kinds of names are not in `--help`:

- **Options of the other Nibbler servers** that have nothing to act on here (`--kv-gib`, `--kv-disk-dir`, ..., the lists
  after the table) are taken with a note on stderr, so one start script fits every server.
- **Options of the other machine:** `--adapt-spares` / `--no-adapt` and `--lend` / `--no-lend` act on the experts that
  do not fit the GPU. On the N1X all fit: taken with a note, not listed. `--copy-wide` and `--slots` the other way
  round: only the N1X has steps above 8 tokens and steps of several requests. An entry says so itself (`Option::idle`, the reason in the note).
- Anything else stops the start with exit code 2 and a sentence that names the option.

`--help` of the N1X build is the reference for what each one does; the fork's README has the table with both machines'
defaults. `tests/server/options_tests.cpp` checks the table (below).

### The plan and the running server

`--plan` prints one line of JSON and ends in 0.2 to 0.35 s: what a start with the other options would take, by part,
whether it fits, and if not, why. It loads nothing and opens no CUDA context, so it can be asked beside a running server; one on the
plan's `--port` counts as stopped (`system.runningServer`). The keys are those of the Qwen and Mistral servers. What this
model adds: `deviceExperts` (of `deviceWeights`), `pinnedExperts` (of `pinnedTables`), `expertsGpu` and `expertsTotal`;
what it does not have is there with 0 (`deviceVision`, `engineDrafter`, `hostNgramCache`). How close it is to a real load:
src/nh/engine/README.md, "The plan".

## Engine interface (`src/server/engine_api.h`)

As design section 14: `RequestSpec` (ids, segments, sampling, max_tokens, stop_ids, top_logprobs), `Sink`
(`progress`, `tokens`, `done`), `Finish`, `StatusSnapshot` (rows of `SlotStatus`, `n_ctx`, `total_slots`, `queued`),
`Engine` (`open`, `submit`, `cancel`, `status`). Two additions to the sketch, both needed by Basalt's responses:
`Sink::progress` (defaulted; `return_progress` chunks and llmtop's prefill line) and `Finish` as a struct with the
clocks (`prompt_ms`, `predicted_ms`, `cached_tokens`, `draft_n`, `draft_accepted`, `slot`) for `usage`/`timings`.

What an engine must do for this server:
- `submit` copies the spec and returns at once; `SlotId` is a request handle, never 0, never reused.
- Every Sink call on the launch thread; none blocks (the `Job` sink copies under a short lock and wakes the
  connection thread with `WaitOnAddress`). Order: `progress*` while the prompt is read, `tokens*`, `done` once;
  the Sink is never touched after `done` returns.
- The end token (`<|im_end|>`) is delivered as the last id, then `done(stop)`; ids listed in `stop_ids` likewise.
  `done(length)` at `max_tokens`; `done(cancelled)` after `cancel` (latched at the start of a round).
- `TokenInfo` per id when `top_logprobs >= 0` (logprob of the written token, up to 20 alternatives).
- `status()` is a copy of the last published snapshot; rows carry the request handle so `/slots` can name the
  request. It is read on connection threads for every `/slots` and `/metrics` poll.
- `Engine::open` is declared, not defined: src/engine supplies it.

Third addition (M4, compatible: a trailing member with a default and a virtual with a default):
`RequestSpec::think` (`ThinkControl`) and `virtual bool Engine::think_control() const` (false). An engine that
returns true ends the thinking itself, in the same pass: inside the thinking (the prompt ends with `<think>`, until a
`</think>` is written) it writes `wrap` after `budget` thinking tokens, writes `close` instead of an end token
(the end token is not delivered) and after `loop_tokens` equal tokens in a row, and writes `after` (a forced call's
opening) right after every `</think>`, its own or the model's. The ids it writes itself go through `Sink::tokens`
like generated ones (TokenInfo with logprob 0 and no alternatives), count against `max_tokens` and `predicted_n`,
and the model then goes on from them. An engine that returns false never sees `think` filled: the server then stops
the pass (`stop_ids` = `</think>` for a forced call, else a cancel at the budget, the loop or an end token inside the
thinking), drops what came after, and submits a further pass whose prompt is the old one plus the ids kept plus its
own ids (`segments` gain one segment for them). That costs a prompt read per pass unless the engine reuses the
earlier pass's cache (the FakeEngine does, A17). The real engine implements `think_control()` since M8 (forced rows,
src/engine/README.md); `NIBBLER_THINK_CONTROL=0` in its environment turns it off for measurements.

Fourth addition (vision, design section 4): `RequestSpec::media`, one `MediaRows` per image or video frame group:
`cell` (the prompt index of its first pad), the merged grid `gh` x `gw`, `key` (the span's content key, below),
`rows` (device BF16 [gh*gw][2048], row-major over the merged grid) and `owner` (a `shared_ptr` that keeps the rows
alive; the engine holds it until the request is done). Spans ascend, do not overlap, cover every pad id of the
prompt, and the prompt ends at least 4 tokens after the last one; the server checks this before `submit`, and the
FakeEngine checks it again.

## Routes

| Route | What |
|---|---|
| `GET /`, `/dashboard` | The dashboard page (below), text/html; no API key needed. |
| `GET /health`, `/api/health` | `{"status": "ok", "max_context", "model", "images": bool, "image_fetch": bool}`, and with the engine `"memory": {"device", "pinned"}` (bytes the server holds by its own count, `gpu::held`; a `--plan` beside it on Linux counts them as free); no API key needed. |
| `GET /props`, `/v1/models`, `/models`, `/v1/models/<id>` | Model id `nemotron-cascade-3-30b-a3b-nibbler` (`--alias`), n_ctx, slots, `build_info`. `/props`: `modalities: {"vision", "video"}` and `nibbler.capabilities` with `"vision"` / `"video"` when served; `/v1/models`: `architecture.input_modalities` `["text", "image", "video"]` as served. |
| `GET /slots` | Basalt's field names, one row per slot, from the snapshot. |
| `GET /v1/status` | The part of Basalt's status object that tools read to wait until the server is idle (the shape of a Basalt 0.10.0 capture, the same as the Mistral fork's): `{"engine": "nibbler 0.4.12", "model", "checkpoint", "concurrency": {"running", "queued", "serving"}, "activity": {"requests", "in_flight"}, "context": {"native", "max_positions"}, "dialects": [...]}` (below). `model` is the model id (`--alias`), `checkpoint` the name of the checkpoint's folder behind it (the last component only, never the path; null with the fake engine). `/status` is not served (404): Basalt's is another object. API key as `/slots`. |
| `GET /metrics` | Basalt's JSON: the 12 newest finished requests and the totals (llmtop reads it because `build_info` starts with "basalt"); a request's `decode_tok_s` is the engine's `decoded_n / predicted_ms` (that clock starts before the round that writes the first token, so all n tokens fall inside it; the Mistral fork's starts at the first token and takes n - 1), null for a one-token answer, whose one round is a latency and no writing speed (the fork's issue #8 showed 500,000 tok/s and more there); the answers' final `timings` give `predicted_per_second` and `predicted_per_token_ms` 0 for one token, and the live ones (`timings_per_token`, the monitor record; the server's clock from the first batch of ids) count the ids after that batch, 0 until a later one came; `engine.vision` holds the image counters (below), `engine.cache` the conversation cache's (hits, tokens reused, evictions, snapshots; below), `engine.grammar` the compiled grammars' (structured output, below). |
| `GET /api/monitor`, `?id=`; `POST /api/monitor/clear` | Last 100 requests; detail with input (indented as Basalt, so llmtop splits the messages), reasoning, answer, tool calls, usage, as they stream. |
| `GET /api/agents?window=S` | The monitor's requests as agents (agents.h, for the dashboard page), conversations active in the last S seconds (default 10800): `{"now", "agents": [{key, title, state, kind, requests, tools, ctx_tokens, slot, started_at, last_at, active}]}`, working ones first. 400 for a window that is not a number >= 0. |
| `GET /api/agents/detail?key=K` | One agent's task, latest instruction, error, and its latest request's thinking, answer and tool calls (main argument), unwrapped: `{"key", "lines": [{"kind": "text\|thinking\|answer\|call\|info", "s"}]}`; `info` lines head the sections. 404 for an unknown key, 400 without one. |
| `GET /api/routes?since=N` | The model view (below): the routed experts of the tokens the engine ran after record N, `{"layers": 40, "experts": 256, "next", "dropped", "tokens": [{"seq", "request", "slot", "id", "text", "experts": [320 ints]}]}`. since 0 or absent: the newest 64. At most 512 tokens per answer. 400 for a since that is not a number. |
| `POST /v1/chat/completions` | Plain and streamed; `image_url` / `video_url` parts with data: URLs (below); reasoning_effort, tools/tool_choice (forced call; required among several tools holds the name to the offered ones), `parallel_tool_calls` (tool calls, below), `response_format` and strict tools (structured output, below), stop strings, logprobs/top_logprobs, return_progress, stream_options.include_usage, seed, sampling ranges as Basalt; keep-alive comments while the prompt is read. |
| `POST /v1/completions` | Raw prompt (special tokens parsed), or token ids as vLLM takes them (a list of integers, or a list of one such list; ids outside the vocabulary are a 400: RigMark's prefill lane reads exact depths this way), plain and streamed; `<\|image_pad\|>` / `<\|video_pad\|>` refused (a raw prompt has no pictures). `logprobs: true` / `top_logprobs` (since lever 46) in the chat form, `"logprobs": {"content": [...]}` in the choice and the stream chunks (not OpenAI's legacy `logprobs: <n>` form, which stays a 400). `response_format` as in chat, its grammar from the first token. |
| `POST /v1/messages` (also `/v1/v1/...`) | Anthropic Messages as Basalt 0.7.1 (dialects.cpp rewrites it as a chat request, writers.cpp answers): system blocks, text/image (base64 source)/thinking/tool_use/tool_result blocks, tools with `input_schema` (and `strict`), `tool_choice` auto/any/tool/none (and `disable_parallel_tool_use`), `output_config.format` (and the beta's `output_format`), `thinking` disabled/enabled with `budget_tokens`, `output_config.effort`, `stop_sequences` (no limit; `stop_reason` `stop_sequence` with the string), typed SSE events (`message_start`, `content_block_*`, `message_delta` with usage and timings, `message_stop`, `error`). Unknown model 404 `not_found_error`. |
| `POST /v1/messages/count_tokens` | `{"input_tokens": N}`: the prompt the same request would get (tool order included), without the engine. |
| `POST /v1/responses` | OpenAI Responses, stateless (`previous_response_id`, `conversation`, `background`, `prompt` 400): input items (message with `input_text` / `input_image` (data: URL), reasoning with `reasoning_text` or our `encrypted_content`, function_call, custom_tool_call, function_call_output; namespaces flattened), function/custom/namespace tools (hosted ones dropped; function tools' `strict`), `text.format`, `parallel_tool_calls`, `reasoning.effort`, `max_output_tokens`, `include: ["reasoning.encrypted_content"]`; events with `sequence_number`, `response.in_progress` as keep-alive; `incomplete` at the cap. `GET`/`POST /v1/responses/<id>...` 404 `not_found`. |
| `POST /apply-template`, `/tokenize`, `/detokenize` | As llama.cpp/Basalt (`/apply-template` with the stable tool order); `/tokenize` also takes vLLM's `prompt` for `content` (its `add_special_tokens` changes nothing: Qwen's tokenizer adds no BOS). |
| other known families (`/v1/embeddings`, `/v1/audio`, ...) | 501 with a JSON error. Unknown paths 404, wrong method 405 with `Allow`. |

Beyond the route table (S14 2.2, 2.8):
- **Stable tool order** (tool_order.cpp, Basalt's): the last 64 tool name orders are remembered; a request whose
  tools share at least half their names with a remembered order (the one sharing most, ties to the newest) gets
  the known names in that order, then the new ones as sent, so a client that shuffles its tools keeps its cached
  prompt. Fewer than 2 tools or a repeated name: as sent. Used by all three chat families, count_tokens and
  /apply-template.
- **Answer room and the thinking's ends**: a thinking request with a cap of 32 or more keeps
  `min(max(512, cap/4), cap/2)` tokens for the answer (`--answer-room N` sets it, 0 off); at `cap - reserve - 16`
  thinking tokens the server (or the engine, ThinkControl) writes Basalt's wrap-up "\n\nI have thought about this long
  enough; time to give my answer.</think>" (a bare `</think>` when the cap has no room for it).
  `reasoning_budget_tokens`, `thinking_budget_tokens`, `reasoning_budget` or `thinking.budget_tokens` set a smaller
  budget; a value <= 0 opts out. An end token inside the thinking becomes `</think>` and the model answers; 256 equal
  tokens in a row (`--thinking-loop N`) close it too. A forced call (`tool_choice` required or named) with thinking
  on gets its opening after `</think>`; how many calls follow: "Tool calls" below.
- **Host and Origin** (no API key only): `Host` must be an IP, `localhost`, `*.localhost`, one of the server's names
  (listen address, PC name and `.local`, `host.docker.internal` when bound beyond loopback) or `--allowed-host`
  (`"*"`, `.example.org`), else 403 `forbidden` (also /health). A POST under `/v1/`, `/tokenize` or `/detokenize` with
  an `Origin` must come from `--trusted-origin`, an app scheme, the same host:port as `Host`, or a loopback/own name
  (never an IP), else 403; and must be `application/json`, else 415.
- **Per-token timings**: `"timings_per_token": true` puts the running `timings` in every streamed chat chunk; the
  monitor record's `timings` is updated with every batch while the request runs (the engine's figures at the end).
- **Structured output** (`response_format`, `text.format`, `output_config.format`, strict tools): its own section
  below.
- **`cache_salt`** (2026-12-17, vLLM's name; servers from 2026-12-17): an optional string in a chat, completions,
  Messages or Responses body. The conversation cache shares prompt cells only between requests with the same salt:
  a request with a salt never resumes from an unsalted conversation or one with another salt, and an unsalted request
  never resumes from a salted one. Absent, `null` or `""`: no salt, exactly as before (unsalted requests share with
  each other). Not a string: 400. Uses: honest cold-read benchmarks (a fresh random salt per request reads the whole
  prompt, whatever ran before; `usage.prompt_tokens_details.cached_tokens` is then 0) and keeping users apart (each
  user's id as the salt). How: `RequestSpec::cache_salt` -> `BatchRequest::salt` -> `ConvCache::find` matches only
  conversations opened with the same salt (the exact string is compared, no hash, so no collisions); a salted and an
  unsalted read of the same prompt give the same tokens (`engine_salt_tests`). Every pass of a request (the thinking's
  second pass) keeps the salt. Cost: one string compare per cached conversation per lookup.
- **`cache_prompt`** (2026-12-20, llama.cpp's field; servers after 0.4.6, which took it and ignored it): missing,
  `null` or `true` changes nothing. `false` reads the whole prompt cold and leaves nothing behind, as llama.cpp does:
  `RequestSpec::cache_prompt` -> `BatchRequest::cache` -> `Batch::open_read` treats the request as if the cache were
  off (the slot is reset, no `ConvCache::find`/`open`, so no match, no snapshot points, no conversation to close; with
  the host tier no copies back are prepared for it), and `Vision::rows` neither looks up nor stores its pictures'
  tower rows. Only room is still made: when the KV pool has no free pages for the read, `make_room` evicts idle
  conversations (to the host tier when there is one) as for any request. Not a boolean: 400. Accepted in the
  Messages and Responses bodies too. Every pass of a request keeps it (a later pass then re-reads the whole kept
  conversation too: rare, the engine ends the thinking itself). Tests: server_tests `nocache` and `vision` (2b),
  `engine_salt_tests`. Benchmarks that send it (the App's speed test, tools/appbench.py, prosebench.py) now read
  every prompt cold, also the parallel streams' identical prompts.
- **Watched requests** (2026-12-23, docs/LEVERS.md lever 22, pr-lat; `RequestSpec::watched`): the engine is told whether
  someone reads a request's tokens as they arrive, for the automatic slice (`--agent-slice-ms`, below; src/engine
  README "The automatic slice"). The rule: a stream (`"stream": true`) without tools is watched, a chat; a request
  that offers tools (an agent, whatever `tool_choice` says) or has no stream (the client waits for the whole answer)
  is not. OpenAI's `service_tier` overrides it: `"priority"` is watched, `"flex"` is not (OpenAI's own meanings:
  fastest answers, and slower ones for less); other values (`auto`, `default`, Anthropic's `standard_only`) and other
  types leave the rule. Accepted in every family (chat, completions, Messages and Responses pass it on); never
  refused, a scheduling hint only; every pass of a request carries it. Scheduling only: the tokens are the same
  either way. While a watched request writes, other requests' prompt reads take one chunk part per decode round as
  before; while every writer is unwatched, a read goes on for up to `--agent-slice-ms` between rounds (off by
  default; 600 recommended for coding agents). Test: server_tests
  `watched` (22 checks).
- **`prediction`** (2026-12-20, OpenAI's predicted outputs; pr-predict, ported from the Mistral fork's lever 14):
  `{"type": "content", "content": "<text>"}`, or `content` as a list of `{"type": "text", "text": ...}` parts, which
  are joined. The text the answer is expected to repeat largely, such as an edited file. Read in chat completions
  and /v1/completions; Messages and Responses have no such field (OpenAI defines it for chat completions only), so
  their bodies' `prediction` is ignored. The server tokenizes it as plain text (special-token names stay text) and
  hands it over as `RequestSpec::prediction` on every pass of the request; the engine bounds it to the context length.
  The engine's prompt-lookup drafts (always on in the server) copy from it as from the prompt (src/engine/README.md
  "Prediction field"). Drafts are only checked against the tokens the model chooses, so the answer is the same with
  or without it; only the speed changes. It is a hint, so a shape the server does not know is ignored instead of
  refused: not an object, a `type` other than `content`, `content` neither a string nor a list, parts that are not
  text parts, an empty text. With a prediction, `usage` gets `completion_tokens_details` with
  `accepted_prediction_tokens` (drafts proposed from the prediction and kept, `Finish::prediction_accepted`, at most
  the prediction's length) and `rejected_prediction_tokens` (the prediction's other tokens); the streamed usage chunk
  too. These are the engine's counts: OpenAI counts by its own matching, and a token the model chooses at the end of a
  copy window is not counted even when it equals the prediction. Without a prediction, `usage` is unchanged. Tests:
  server_tests `prediction` (FakeEngine), `engine_predict_tests`.

- **Call guard** (2026-12-20, lever 46, pr-toolgate; `NIBBLER_CALL_GUARD=0` switches it off): Qwen4 sometimes writes
  `<tool_call>read_file>...` (or `<tool_call>=read_file>`, `<tool_call>function=...`) instead of
  `<tool_call>\n<function=read_file>`; the parser cannot read such a call and the client gets it as text. On 117
  agent prompts with thinking off the defaults did it on 4 (stage 1 on 2), sampled up to 18 times in 20
  (src/engine README "Tool calls with thinking off"). With tools in the request, after a `<tool_call>` the model wrote
  in the answer (not in the thinking), the next id must be "\n"; when it is not, the server drops that id, cuts the
  pass and writes "\n<function" itself (one more pass, as for a forced call: the prompt, the kept ids and these;
  the cache makes it cheap), and the model goes on with "=name>". Not "\n<function=": "=" and the name's start are one
  token for the model ("=read"), and a lone "=" pushed it to other tools. Measured: the four worst prompts 80/80
  readable calls with the right tool and argument (31/80 without); +70-80 ms per guarded call, nothing when it does
  not fire. Tests: server_tests `stream` ("call guard", "call guard off").

- **`GET /v1/status`** (2026-12-23, pr-i8q; the Mistral fork's issue #8 finding 10, its pull request #13's shape;
  counted as on the fork): tools made for Basalt poll it until the server is idle, or to see whether others used it
  meanwhile. Not `/status` (404), which on Basalt is another object. `concurrency.running`: requests in a slot;
  `queued`: every other request being handled (still being prepared before the engine: checks, chat encoding, a
  picture fetched or run through the encoder, a grammar compiled, tokenizing; in the engine's queue; between two
  passes; or finished by the engine with its end not yet processed by the connection thread); `serving`: the slots;
  `activity.requests`: every request the engine took, so it only grows (once they have ended, /metrics
  `totals.requests`, where a request an internal error ended counts with finish `error`); `activity.in_flight`: running + queued, as Basalt's. The server counts them itself (api.h
  `preparing`, `taken`, `ended`): a request is preparing from its arrival until the hand-off to the engine or until
  just before its refusal goes out, taken when its first pass is submitted (before it leaves preparing, so it is
  never in neither), ended before the answer's end goes out (or by `~Generation` after an exception, which first
  cancels the engine's pass and waits for its end, so none stays running for ever). A client holding its answer
  never finds it running, which the engine's snapshot, a round behind, could still show; a request whose client went
  away stays counted until the engine has confirmed the cancel (a round or two). `in_flight` comes from these counts
  alone; the split into `running` and `queued` takes the busy slots from the engine's snapshot (`running` = the busy
  slots, at most the requests the engine has), so for a moment after a request enters or leaves a slot it can stand
  on the other side. A request
  refused before the engine is queued while it is checked, never in `requests`. `checkpoint` (2026-12-24, as on the
  fork): the name of the checkpoint folder the engine loaded (its model dir: `--model-dir`, settings.json `modelDir` or
  the installation's `models\qwen4-nvfp4`), the last component only, never the path; null with the fake engine.
  `context.native` and `max_positions`: the context in tokens; `dialects`: the chat routes. Basalt's other members
  (preempted, swap, models, startup) are left out. Idle, 8 slots, 1M context: `{"engine": "nibbler 0.4.12", "model":
  "qwen4-35b-a3b-nibbler", "checkpoint": "qwen4-nvfp4", "concurrency": {"running": 0, "queued": 0, "serving": 8},
  "activity": {"requests": 42, "in_flight": 0}, "context": {"native": 1048576, "max_positions": 1048576}, "dialects":
  ["/v1/chat/completions", "/v1/messages", "/v1/responses"]}`.

- **Tool calls: how many, and to which names** (2026-12-23, pr-i8q; the findings 2-4 of the Mistral fork's GitHub
  issue #8, the same rules as the fork's pull request #10). How many calls a reply may have:
  - `tool_choice` auto: any number, as the model writes them.
  - `tool_choice` required (Messages `{"type": "any"}`): at least one; the server writes the first call's opening
    (below), the model may write more calls after it (as vLLM's grammar for "required" allows a list). Until
    2026-12-23 the reply ended after the first call (Basalt's rule), so "read these three files" gave one call.
  - a named choice (`{"type": "function", "function": {"name": ...}}`, Messages `{"type": "tool", ...}`): exactly
    one call, then the reply ends (`tool_calls`), as Basalt.
  - `parallel_tool_calls: false` (chat and Responses; Messages `tool_choice.disable_parallel_tool_use: true`): the
    reply ends when the first call is complete, with auto and required alike. A value that is not a boolean is a 400
    (`parallel_tool_calls`; `tool_choice` for `disable_parallel_tool_use`), as OpenAI and Anthropic answer.
  How: `one_call` (generate.cpp) is a named choice or `parallel_tool_calls` false; at the first complete call
  (`tool_end`) the pass is cut and the finish reason is `tool_calls` (Messages `tool_use`, Responses `completed`).
  The engine is cancelled right after the batch that holds the cut (or a stop string), not after the connection
  thread's next wait, which let it write another round. With tools offered the engine also stops by itself at the
  answer's first `</tool_call>` (`RequestSpec::one_call`): delivered like an end token and not fed, so the
  conversation cache holds the reply up to `</function>\n` with `</tool_call>` as the anchor, exactly what the next
  turn's prompt repeats (`...</tool_call><|im_end|>\n<|im_start|>tool...`), and the next turn continues in place.
  Before, the cut came a round or more after the call, the cache held the model's further ids (`\n<tool_call>...` or
  `<|im_end|>`-less text), and the next turn diverged right after the call and resumed from a snapshot (real model,
  `toolmask_real.py cache`, 39 first turns: 18 next turns diverged, 727 tokens read again; with the stop 39 of 39
  whole, none read again; src/engine/README.md "One call"). The stop applies
  outside the thinking only: with ThinkControl the engine knows where the thinking ends (its round stops at
  `</think>`, the answer's rounds carry the stop id); without it the server asks for it only in a pass whose prompt is
  past the thinking. Its cost is one more stop id per row. When the `</tool_call>` the engine stopped at closed no
  call the client gets (a call that went out as text: `--unknown-calls-as-text`, a name that is no function name, a
  call the parser could not read; or the tag alone), the server goes on in one more pass whose prompt is everything
  delivered (a cache hit up to that id) and which keeps the stop, so the real call the model writes after it is the
  reply's one call (before 2026-12-23 it was lost: the reply ended with the text call); with no room left under
  `max_tokens` the reply ends there with `length`. A call written inside the thinking under `parallel_tool_calls`
  false (auto: Qwen's rule makes it the reply's call) is still ended by the server's cut alone, since the engine is
  still in its thinking there. With a grammar the grammar holds the
  same count (structured output below: `calls` with `max_calls` 1 for a named choice or `parallel_tool_calls` false,
  else no limit; `one_call` and `answer_or_calls` with `max_calls` 1 when not parallel), and the cut agrees with it;
  with one call the engine's stop ends the reply at the call's `</tool_call>`, before the grammar's `<|im_end|>`. A
  request that forces its call (`tool_choice` required or named, by the server's opening or a grammar of calls) gets
  it in the answer: a call written inside the thinking stays thinking text (`Parser::reset`'s `think_calls` false), so
  a named choice's reply is neither ended by a call the model only thought about nor given two calls. A forced
  opening that names the tool (a named choice, or required with one tool) is read by the parser with the engine's
  first batch of ids, so its call's start reaches a streamed client after the prompt's progress chunks and at the
  first token's time (it was dropped before 2026-12-23: arguments without a call, Messages "delta outside its
  block"; on pr-i8q it first went out before the prompt was read). What a call to a name the request does not offer
  becomes (`chat::Unknown`, decided when the name's `>` arrives; the forced call's name mask below and a grammar's
  calls never let one through):
  - a call like the others, by default: an agent answers "unknown tool" and the model corrects itself, where text
    would end the agent's turn (it was always a call here; the Mistral fork made it text until its 0.4.12);
  - the text the model wrote (`<tool_call>`, the body, `</tool_call>`, as for a call the parser cannot read) when the
    request offers no tools (none sent, or `tool_choice` none: the client asked for no calls), when the name is no
    function name (`chat::tool_name_like`: letters, digits, `_`, `-`, `.` for Responses namespaces, 1 to 128 bytes;
    the model's thinking written after `<function=` is not one), or with `--unknown-calls-as-text` (the fork's
    option of the same name). The reply then ends as a text reply (`stop`) unless it has real calls too; the
    newlines after such a text call stay text (after a real call they go). Inside the thinking a call opened there
    that turns out to be none (its name refused, no name before `</tool_call>` or `</think>`) is thinking text and
    the reply is back in the thinking; with no tools and every unknown name text, `<tool_call>` in the thinking opens
    nothing at all. So the server's thinking budget, loop limit and `reasoning_tokens` keep following the thinking.
  A Messages answer without streaming writes a complete call whose arguments are no JSON object (a bare value,
  broken JSON) as the model wrote it (`chat::Event::raw`), in a text block in the call's place, and `stop_reason` is
  `tool_use` only while a `tool_use` block remains, else `end_turn` (2026-12-23; before, the block was dropped and the
  client got `"content": []` with `tool_use`, as the Mistral fork showed). Qwen's parser always builds an object from
  the `<parameter=...>` tags (chat_tests' random streams check it), so here this guards the writer; a call the cap
  cut off is left out as before (`max_tokens`).
  Tests: server_tests `toolrules` (FakeEngine with `fake:calls=N`, `fake:thinkcall=NAME`; strict and named with the
  grammar's limit and the cut each alone, `FakeOptions::ignore_grammar` / `ignore_one_call`; the next turn after a
  one-call reply without divergence; a cut stopping the engine at once; a text call, then a real call, under one
  call: two passes on all three APIs, and the cap with no room for the second; the Messages writer fed calls whose
  arguments are no object), `structured`, `toolmask`, `stream` (a named
  call's start after the progress chunks); chat_tests `parser` (unknown names and calls in the thinking);
  `toolmask_real.py cache` (real model, the next turn's cache).

- **Forced call names** (2026-12-22, pr-toolmask, GitHub issue #16): `tool_choice` "required" among several tools
  (Chat and Responses; Messages `{"type":"any"}`) opens the call with `<tool_call>\n<function` and the model writes
  `=NAME>`. That name is now held to the request's tool names: the server builds a `chat::CallNames` automaton from
  them (0.3-0.9 ms per request; the vocabulary's byte index once per server on first use, 46-97 ms) and hands it to the
  engine with every pass of the request (`RequestSpec::call_names`; `call_names_now` when the pass's prompt ends with
  the opening, i.e. thinking off, or the server's pass after `</think>`; with ThinkControl the engine starts it after
  `after`). The engine masks the rows that may write the name to the allowed ids, drafts and verification included
  (src/engine README "Call names"). A named choice and "required" with one tool write `=NAME>\n` in the opening and
  carry no constraint; neither do auto, the call guard's pass (it writes `\n<function` only where the model opened a
  call itself), the arguments and `response_format`. Request-driven, no option: requests without a forced choice
  hand the engine nothing and get the same bits. Tests: server_tests `toolmask` (FakeEngine), `toolmask_real.py`
  (real model, below).

Refusals as Basalt: JSON errors with line/column, unknown model 404 `model_not_found`, prompt + max_tokens + 8 over
the context 400 `context_length_exceeded` (the widened prompt, every image row counted), `logit_bias` 400; the
structured output refusals (below) and the image refusals of the section after it. All refusals happen before `submit`.

## Structured output (`structured.h`, lever 45)

A request can hold the reply to JSON (a format) or a tool call's arguments to the tool's schema (a strict tool). The
server reads the fields, plans what the grammar must allow, has src/grammar write it as one GBNF text, compiles it
(cached by text) and hands the Program to the engine (`RequestSpec::grammar`), which masks every row the grammar
covers to the ids its State allows (src/grammar/README.md; the engine's side is src/engine's).

**In the Cascade fork** read the ids in this section as this vocabulary's (`structured.cpp`, `src/grammar/tool_calls.h`: `<|im_end|>` 11,
`<tool_call>` 14, `</tool_call>` 15 instead of 248046, 248058, 248059), and the engine's side is `src/nh/engine`
(README "Structured output and forced calls"). The end of a reply is always `<|im_end|>`: a grammar does not allow `</s>`.
Checked on the real model (2026-12-25): json_schema with and without thinking and on a raw completion, a strict tool,
named and required choices.

**Fields**, read by `read_answer_format` in all their shapes:

| API | Answer format | Strict tools |
|---|---|---|
| Chat | `response_format`: `{"type": "text"}`, `{"type": "json_object"}` (llama.cpp's optional `"schema"` too), `{"type": "json_schema", "json_schema": {"name", "schema", "strict", "description"}}` (also flat, without the `json_schema` box); also on /v1/completions | `tools[i].function.strict`; `parallel_tool_calls` |
| Responses | `text.format`: `{"type": "json_schema", "name", "schema", "strict", "description"}`, `{"type": "json_object"}`, `{"type": "text"}` | function tools' `strict` (in namespaces too); `parallel_tool_calls` |
| Messages | `output_config.format`: `{"type": "json_schema", "schema": {...}}` (Anthropic's structured outputs, platform.claude.com docs, build-with-claude/structured-outputs); the deprecated beta's top-level `output_format` | `tools[i].strict` (Anthropic's strict tool use); `tool_choice.disable_parallel_tool_use` |

`strict` on a format: unsupported schema keywords are errors (true) or left out, the grammar looser (false). Chat and
Responses formats are not strict unless they say so (OpenAI's default for Chat); Messages formats are (Anthropic checks
every schema). A tool is strict only with `"strict": true`: OpenAI's Responses API treats a function tool without the
field as strict, here it does not, so agents that send no `strict` see no change.

**What the grammar holds** (`plan_grammar`; the answer begins after `</think>` when the prompt thinks, else at once):

| Request | Shape | Grammar | Start |
|---|---|---|---|
| JSON format, no tools (or `tool_choice` none) | answer | white space, one JSON value (the schema; json_object: any object), `<\|im_end\|>` (`response_format_gbnf`) | after_think / now |
| JSON format with tools, `tool_choice` auto | answer_or_calls | `root ::= root-ws ( answer root-ws \| root-call ( root-ws root-call )* ) <[248046]>`, `root-call ::= <[248058]> call`, `root-ws ::= [ \t\n]{0,16}`, with `answer` from the schema and `call` from `tool_call_rules` (all offered tools); with `parallel_tool_calls` false `root ::= root-ws ( answer \| root-call ) root-ws <[248046]>` | after_think / now |
| `tool_choice` required or named, a strict tool among those it may call | calls | `tool_choice_gbnf`: 1 or more calls (1 with `parallel_tool_calls` false, and for a named choice) to the offered tools (named: that one), then `<\|im_end\|>`; no forced opening, no name mask | after_think / now |
| `tool_choice` auto, a strict tool offered | one_call | the body of every call the model opens (`tool_call_rules`, rule `root`); free text before, between and after; with `parallel_tool_calls` false `root ::= call root-ws <[248046]>`, so the first call ends the reply | on_trigger, `<tool_call>` 248058 |
| anything else | none | no grammar: free text, and for required/named today's forced opening and name mask | |

In the call rules every offered tool is there; a non-strict tool's arguments are any argument text. A format applies to
the direct answer only, not to the thinking or the calls (as Anthropic's). With a grammar the call guard is off (its
pass would write the trigger into the prompt; the grammar holds the call's form anyway). A later pass (the server's,
after it ended the thinking) starts the grammar at once.

**Compiling**: `compile_gbnf` with the server's `TokenIndex` (the one the forced call names use, built once on first
use), on the request's own thread, before `submit`. `ProgramCache` keeps three maps, each least recently used out
first: the grammar texts by their inputs (`grammar_key`: the plan's shape and call counts, the format's kind, strict
and schema, each covered tool's name, strict and parameters, as sent; at most 256 or 64 MiB with the keys), so a
request that sends the same format or tools again skips the writers (a tool set with length-limited strings takes
1-5 ms to write, its key and lookup about 2 us); the Programs by text (at most 64 or 256 MiB, the compiler's
`CompileStats::bytes` plus the text; a request holds its Program after eviction); and the compiler's refusals by text
(at most 64 or 16 MiB), so a grammar the compiler refused is refused again at once (a refusal takes up to the
compiler's 1.5 s deadline; one by that deadline alone is not kept, since a busy machine can cause it:
src/grammar/README.md "Known costs"). One compile per text at a time: requests that need a text another request is
compiling wait for that compile and share its Program or its refusal (also one by the deadline), so agents that send
the same new tool set at once compile it once instead of each on every core. Each compile logs a line to stderr:
`nibbler: grammar (answer, response_format): N bytes of GBNF written or found in X ms, compiled in Y ms (R rules, S
states, K KiB); P grammars cached, M MiB` (a request that waited logs none). `/metrics` `engine.grammar`: programs,
bytes, hits, misses, evictions, failures, refusals_again, compiles, waits (requests that waited for a compile in
flight), compile_ms, texts, text_bytes, text_hits, text_misses, text_evictions.

**Refusals** (400 `invalid_request_error`, before `submit`, `param` naming the field as sent): a format that is not
an object, an unknown `type`, `json_schema` without a schema object, `name` / `description` not strings, `strict` not a
boolean (param `response_format`, `text.format`, `output_config.format` or `output_format`); a tool's `strict` not a
boolean (`tools[1].function.strict`, `tools[0].strict`); `parallel_tool_calls` not a boolean; a schema the writers
refuse, with the schema's path (`#/properties/a/type`): the format's param, or the strict tool's
`tools[i].function.parameters` / `tools[i].parameters` / `tools[i].input_schema`; a grammar that does not compile
("...: its grammar did not compile: ...", e.g. "grammar too large" for tools with long length-limited strings:
src/grammar/README.md "Known costs").

**The reply** is the family's usual one: the JSON as ordinary content (`message.content`, a Messages text block, a
Responses `output_text`), calls through the parser (`tool_calls`, `tool_use`, `function_call`). A reply cut by the cap
is cut JSON with `finish_reason` `length` (Messages `max_tokens`, Responses `incomplete`); nothing checks the JSON
afterwards.

## Images and video (`vision.h`, `fetch.h`, `tool_images.h`, `gpu_tower.h`; design docs/design/vision.md sections 4, 5)

Where they come from: OpenAI chat `image_url` parts (`{"url": ...}` or the URL as a string) and `video_url` parts;
Anthropic `image` blocks with `source: {"type": "base64", "media_type", "data"}` (dialects.cpp makes them data:
URLs) or `{"type": "url", "url"}`; Responses `input_image` with `image_url`; and pictures in tool results that a
client's fetch tool read as text (step 0 below). data: URLs, base64 and http(s) URLs are read; a URL that cannot be
fetched is 400 "image 1 of the request: the URL could not be fetched: <why>"; a URL, or a redirect, to a non-public
address is such a failure ("... 127.0.0.1 is not a public address; --image-fetch-private allows it", "... a
redirect leads to 169.254.169.254, not a public address; ...", "... intranet.example does not lead to a public
address; ..."; the kind of address and the address a name resolves to go to the server's log, not to the client).
With `--no-image-fetch` a remote URL
(http, https) is refused with 400 "remote URLs (http, https) are not fetched by this server (it was started with
--no-image-fetch); send it inline as a data: URL ... or as a base64 source"; local paths and `file:` URLs, file ids
and Anthropic `file` sources are always refused, each with its own message naming the picture ("image 2 of the
request: ..."). Broken base64, an undecodable picture,
a video without ffmpeg on the PATH, and `<|image_pad|>` / `<|video_pad|>` typed into a prompt that has no media are
400 `invalid_request_error`, before the engine sees anything. A picture larger than `--image-max-pixels` is resized
(src/media `plan_image`), never refused; smaller than 65,536 pixels is scaled up.

The flow for a request with media (generate.cpp, on the connection thread):
0. Before the chat request is encoded (after dialects.cpp's rewrite; count_tokens and /apply-template do the same),
   `Vision::attach_tool_images` (tool_images.h) reads every role `tool` message for results that hold a picture read
   as text: a `URL: http(s)://...` line, then `Content-Type: image/<x>` (not `image/svg+xml`), the head lines and
   `--- Content ---`, then the body (Cline's `fetch_web_content` decodes every download as UTF-8). The body becomes
   a one-line note and the picture an `image_url` part after the message's text, fetched now and checked (header and
   plan); one that cannot be fetched keeps a note with the reason and no picture, and the request goes on. The AI
   SDK's JSON form (`[{"query", "result"}, ...]`) is edited inside each result's string, every other byte as sent;
   plain text may hold several results. Same request, same tree.
1. The chat template puts one `<|vision_start|><|image_pad|><|vision_end|>` per picture (one `<|video_pad|>` per
   video); `Vision::prepare` reads the bytes (data: URL, base64, or an http(s) URL through `UrlFetcher` in fetch.h:
   WinHTTP, 20 MiB, about 10 s per wait and 20 s in all, redirects followed by the fetcher hop by hop, gzip, the
   system proxy; public addresses only unless `--image-fetch-private`, checked on every hop as fetch_guard.h
   describes; the bodies kept by exact URL in a 64 MiB LRU cache, a failure's error kept 60 s (at most 256);
   `--no-image-fetch` refuses URLs), finds the size (`probe_image`, header only) and
   the grid (`plan_image`), for a video runs src/media's ffmpeg path once (frames, grid, timestamps), and widens the
   prompt with `chat::expand_media` (src/chat): gh x gw pads per picture, per frame group `<t.t seconds>` and its
   own markers. Every span gets its key: `span_hash(kind, content hash, grid, group, first frame, last frame)`
   (a 64-bit hash of the decoded bytes' hash and the shape; the same picture at another size is another key).
2. The context check runs on the widened prompt; the last span must end 4 tokens before the prompt does.
3. `Vision::rows` looks up every span in the embedding cache. A miss decodes and preprocesses the picture (src/media)
   and hands the patches to the tower worker (one thread, "vision tower", with its own CUDA stream on the GPU); the
   connection thread waits for it. The rows go straight into a cache block (BF16, 4 KiB a row). A hit skips decode,
   preprocess and the tower; a resent video skips ffmpeg too (the plan of the last 256 media is remembered by content).
4. `RequestSpec::media` gets one `MediaRows` per span, its `owner` a reference on the cache block, and every pass of
   the request (the server's thinking passes too) carries the same spans.

The embedding cache (`--image-cache-mib`, default 512 MiB = 131,072 rows): one arena allocated before the engine
(the GPU tower: `cudaMalloc` before `Engine::open`, so the KV pool is sized from what is left), first-fit blocks, LRU
by bytes. Eviction takes only blocks no running request holds. A request whose rows cannot all be placed while
other requests hold theirs gets 503 `server_busy` ("the embedding cache is full with the images of running requests;
retry ..."); one whose own rows are more than the whole cache gets 400 `context_length_exceeded` naming
`--image-cache-mib`. `/metrics` `engine.vision`: `images`, `video`, `tower` (description), `requests`,
`images_seen`, `videos_seen`, `spans`, `cache_hits`, `cache_misses`, `evictions`, `cache_full`, `tower_calls`,
`tower_rows`, `tower_ms`, `prepare_ms`, `cache_entries`, `cache_rows`, `rows_in_use`, `rows_capacity`;
`image_fetch`, `tool_images` and `tool_image_failures` (pictures in tool results attached, or left out with a
note), `url_downloads`, `url_download_failures`, `url_bytes_downloaded`, `url_download_ms`, `url_cache_hits`,
`url_cache_entries`, `url_cache_bytes`, `url_cache_evictions`, `url_failure_hits` (errors given again without a
download), `url_failures_kept`.

The tower backend (`TowerBackend` in vision.h): `open_gpu_tower` (gpu_tower.cpp, nibbler.exe only, when src/vision is
in the build) wraps `vision::Tower` with its own stream and copies its BF16 output into the cache blocks;
`make_fake_tower` (`--fake` and the tests) computes deterministic rows from the patches on the CPU into a host
arena. The monitor (`/api/monitor`) keeps a request's input without the media bytes: data: URLs of 512 characters or
more and base64 `data` members become a short note of their length (`elide_media`).


## Agents (`agents.h`)

`list_agents(monitor, now, window, max_rows)` and `agent_details(monitor, key, width)`: the Video repo's llmtop.ps1 monitor code
in C++, with the same rules. A conversation is the requests with the same system prompt and first user message
(key: a hash of both, the record id without a user message); one whose first user message starts with a summary
("Context summary:", "<summary>", ...) continues the latest conversation with the same system prompt; a request
without tools whose system prompt or task mentions "summar" or "title" joins the conversation nearest in time (kind
`title`/`summary` only when alone) but never gives it its title or task: a conversation without a task of its own is
`request <id>`. An input the monitor cut (131,072 characters) is scanned message by message, and the message the cut
fell in is closed and read too, so a very long first user message keeps its start: the request keeps its task, title
and conversation. Kind `subagent`: a system prompt with "file search specialist" (OpenCode's
explore) or a task that starts "You are a subagent". The title is llmtop's Task-Title (the summary's goal, tags and
markdown taken off). States: `waiting` (queued), `reading` (no output yet), `thinking`, `writing`, `calling` (a call
being written), `tool` (ended with tool calls, no next request yet; `done` after 15 minutes), `done`, `error` (the
request ended in an error; the details show it). The state, slot and `ctx_tokens` are those of the latest running
request, else the latest; a conversation's own requests go before its title/summary helpers. Where the server knows more than
llmtop: the record carries the slot (looked up in the engine's snapshot once per pass), the prompt's tokens (at
submit) and the tokens written so far, so `ctx_tokens` is exact (an estimate of 4 characters per token only for a
request refused before submit). Cost: what a request's input says is read once and kept in the record
(`agent_facts`); a call copies the list under the list lock and a few numbers of each record under its own mutex
(100 records with 40 KB each: 0.43 ms for the first call, then 0.04 ms).
Details wrap by code points to `width` columns (wide characters 2), at spaces where possible; `width` <= 0 keeps the
lines as they are; controls and bidi overrides become `?`, tabs 4 spaces. Thinking and answer: their last 32,000
characters.

## Threads

One thread per connection (fp4_net), and one vision tower thread (when images are served) that runs every tower
call in turn. The connection thread encodes the prompt (and waits for the tower on a cache miss), submits, then waits on its `Job`,
turns ids into parser events and writes chunks; it polls `cancelled()` and calls `Engine::cancel` when the client
goes. Status routes never wait for the engine. The monitor records are filled by the connection threads.

## What the server costs (measured 2026-12-08, real engine, build srv)

The speed test's tok/s is the final chunk's `timings.predicted_per_second`: the engine's own `decoded_n /
predicted_ms`, where `predicted_ms` runs from the end of the prompt read to the end of the last round (the rates,
`predicted_per_second` and `predicted_per_token_ms`, are 0 for a one-token answer since 2026-12-23). A client
that times the streamed events itself (`tests/server/stream_speed.py`, the speed test's request) sees the same
within 0.3 %: C++ new code 131.6 tok/s engine / 131.7 client, C++ think-then-code 98.1 / 98.1, C# 91.5 / 91.5,
JS 97.8 / 97.8. The same prompt ids and sampling (T 1, top-p 0.95, top-k 20, seed 42) through `nibbler-run` (the
Generator alone, 1 slot, 32K context) give the same tokens at 131.25 and 97.7 tok/s, so the server adds nothing
measurable per round (the launch thread's host time besides the spin wait: src/engine/README.md, `NIBBLER_TRACE`).
Outside the engine's clocks a request spends about 1 ms in the server (parse, template, submit; done to the last
write). The user's speed-test runner (dot-sourced, headless) gave C++ new code 131.9, 1 at once 137.1, 8 at once
440.3 tok/s in the same session; the lower numbers of an earlier run came from that run's conditions, not the
server. A thinking request that reaches its budget without `think_control()` costs a cancelled round and a re-read
of the kept thinking (the conversation cache has no snapshot at the cut). Measured 2026-12-08 (build tc,
`think_real.py measure off|on 3 300`, twice each, alternating): "think, then C++" with `thinking_budget_tokens` 300,
`max_tokens` 700, seed 42, three different prompts. Off (`NIBBLER_THINK_CONTROL=0`, the server's second pass): 2
engine passes, 5-13 tokens and 1 whole round after the budget dropped, 320 prompt tokens read again (~110 ms of
prompt read). On (the engine's forced rows, M8): 1 pass, nothing dropped, nothing read again. The replies are
identical in both modes, character for character; time to the last byte 7,758 / 7,254 / 6,438 ms off against
7,536 / 7,037 / 6,174 ms on (second round 7,681 / 7,265 / 6,404 against 7,582 / 7,047 / 6,182): 99-264 ms, median
220 ms (3 %) less per request that reaches its budget.

`stream_speed.py nibbler.exe [--port P] [new|think|par:N ...]` starts nibbler, runs the cases and stops it; GPU, so
through tools\gpu.ps1 (`-Is`, because gpu.ps1 takes a bare `-I` for one of its own parameters):
`pwsh -File tools\gpu.ps1 -TimeoutSec 90 <basalt>\.venv\Scripts\python.exe -Is tests\server\stream_speed.py build\<name>\bin\nibbler.exe`.

## nibbler

**In the Cascade fork** `nibbler.exe --help` and "Options" at the top of this file say what the command line takes; the Qwen4
options below (`--w4-file`, `--kv-gib`, the prompt forms, ...) are taken with a note and do nothing.

`nibbler [--fake] [--host 127.0.0.1] [--port 8086] [--alias id] [--models dir] [--model-dir dir] [--drafter-dir dir]
[--w4-file file] [--no-w4] [--api-key k] [--ctx n] [--slots n] [--kv-gib g] [--answer-room n]
[--thinking-loop n] [--unknown-calls-as-text] [--allowed-host name] [--trusted-origin url] [--fake-speed tok/s] [--fake-read tok/s]
[--fake-round n] [--fake-reply n] [--fake-think-control] [--no-vision] [--image-max-pixels n] [--image-cache-mib n]
[--no-image-fetch] [--image-fetch-private] [--kv-on-demand]`.
Without `--fake` it runs the real engine (refused in a build without src/engine). The tokenizer comes from the
checkpoint folder.

**Defaults since 2026-12-20** (the user's decision; docs/LEVERS.md 39, 41, 42): the 8-bit prompt path's gated forms
(below), `--qsa-key16`, `--copy-wide 128` and `--snap-stride 8192` are on without being asked for (engine.cpp
`core_options`; `Settings` -1 = the server's default). Key16, wide copy rounds and the snapshot stride are turned off
with `--no-qsa-key16`, `--copy-wide 0` and `--snap-stride 0` (settings.json `false` / `0`); the plain flags still say
on. Where `NIBBLER_QSA_KEY16` or `NIBBLER_SNAP_STRIDE` is set and the flag is not given, the variable decides as
before. The core's own defaults (`CoreOptions`, what the engine's tests open) stay off. What the defaults cost: +0.59
GiB in the GPU share (wide copy rounds), ~5 % fewer tokens in the same KV pool (Key16), and the automatic snapshot pool
takes 96 entries instead of 64 when it grows (snap_stride; docs/memory.md). The measurement behind the switch:
docs/LEVERS.md rows 39, 41, 42.

**`--kv8` on by default since 2026-12-20** (the user's decision; docs/LEVERS.md 40): the conversation cache as 8-bit
codes (engine `kStageKv8`, gate-passed, tests/gate README "kv8"): the same pool holds 1.86x the tokens, decode is equal
(32-row round 28.43 against 28.30-28.92 ms), and the 16-bit prompt attention acts. `--no-kv8` (settings.json `"kv8": false`,
`tools\start-nibbler.ps1 -NoKv8`) keeps the 16-bit cache; `NIBBLER_KV8=0/1` decides where neither flag is given.
`engine::kServeKv8` stays false, so nibbler-run and the engine's tests keep their forms.

**The call guard stays on by default** (the user's decision, 2026-12-20; "Call guard" below, `NIBBLER_CALL_GUARD=0`
off).

**The 8-bit prompt path's gated forms** are always on (their server switches `--prompt-r16`, `--prompt-hc2`,
`--prompt-gdnc`, `--prompt-k4x2`, `--prompt-a16` and the `--no-` forms were removed 2026-12-22; each passed the quality
gate in the prompt form and makes long reads faster). They act on the K8 chunks, reads of `--prompt-k8-min` tokens
(4,096) and more, and need dense_w4 (`--no-w4` turns the path off):

- BF16 streams (engine `prompt_r16`, 2026-12-16, src/engine README "BF16 streams in K8 prompt chunks"): the
  hyper-connection streams in BF16, reads +4.9-5.2 %.
- The chunked GDN scan on tensor cores (engine `prompt_gdnc`, 2026-12-16, src/engine README "GDN scan in chunked
  form"): reads +3.6-5.1 %.
- The faster hyper-connection kernels (engine `prompt_hc2`, 2026-12-18, src/engine README "Faster hyper-connection
  kernels in K8 prompt chunks"): with the BF16 streams, reads +3.9-4.6 % at 8K-16K, the numbers change in the last bits.
- Two 4-bit terms per routed expert input (engine `prompt_k4x2`, 2026-12-17, src/kern/moe README "k4x2"): closer to
  16-bit than 8-bit inputs, reads ~4-5 % faster.
- With kv8, attention with q and P at 16 bits (engine `prompt_a16`, 2026-12-16, src/engine README "Prompt attention at
  16 bits"): ~1.4 % at 32K; without kv8 it does nothing (the start report says so).

For tests and the quality gate, `NIBBLER_PROMPT_R16`, `_HC2`, `_GDNC`, `_K4X2` and `_A16` (0 / 1) still decide a form
when set, as in the engine's tests and nibbler-run; `NIBBLER_PROMPT_K8=0` (the Nibbler app's "8-bit prompt path"
switch) turns the whole path off. settings.json keys of the removed switches (`promptR16`, `promptHc2`, `promptGdnc`,
`promptK4x2`, `promptA16`) are ignored by the start scripts.

`--copy-wide N` (2026-12-17; default 128 since 2026-12-20, 0 off): after a confirmed copy from the prompt, a round of
one request may verify up to N rows (64, 128; engine `wide`, src/engine README "Wide copy rounds", "Wide round
policy"): rewrites and edits +8-61 %, other writing unchanged, greedy output the same; +0.59 GiB of the GPU share.
`tools\start-nibbler.ps1 -CopyWide 0`, installed settings.json `"copyWide": 0`.

`--prompt-k8-min N` (2026-12-16, for tests): prompts (a request's uncached rest) of N tokens and more read on the
8-bit path; shorter ones on the 4-bit path, the decode windows' bits (engine `prompt_k8_min`, src/engine README). The
default stays 4,096 for now. On 2026-12-10 the drafter kept 4.5 % fewer tokens per round after 8-bit short reads. On
2026-12-16 (readgap15, 16K chunks, R16, GDNC, kv8; the 15 writing tests twice each, A B B A) 0 read their ~1K-token
prompts 13-21 % faster, kept 2-3 % fewer tokens per round and wrote as fast: +4.4 % on the average of the tests, -0.4 %
over all tokens and time. 1K-3K reads alone ran 9-11 % faster. The gated prompt forms act on the 8-bit reads, so they
follow N. `tools\start-nibbler.ps1 -PromptK8Min 0`, installed settings.json `"promptK8Min": 0`; without
the flag `NIBBLER_PROMPT_K8_MIN` still sets it.

`--snap-stride N` (2026-12-17; default 8192 since 2026-12-20, 0 off): long prompt reads also keep a snapshot every N
tokens (rounded up to whole prompt chunks, at chunk ends the read cuts anyway: the same bits) and where a prompt
leaves the longest prefix the cache has seen, so a NEW conversation about the same long document resumes near the
document's end instead of reading it again (engine `BatchConfig::snap_stride`, src/engine README "Snapshots along
long reads"). Measured on a 104K-token document: a new question 15.5 s -> 0.9 s, every further one 0.03 s; the
continued conversation was already fast (49 ms) and stays so. Reads give the same tokens with the option on and
off; a read resumed from one of these snapshots rounds like any cache hit (with the 8-bit prompt path a short rest is
read on the 4-bit path; with the chunked GDN scan the fork cut changes the chunking), src/engine README. No extra GPU memory (snapshot entries come from the
existing pool; a conversation keeps at most 4; the automatic pool takes half as many entries again, docs/memory.md).
`tools\start-nibbler.ps1 -SnapStride 0`, installed settings.json `"snapStride": 0`; without the flag
`NIBBLER_SNAP_STRIDE` still sets it.

`--prompt-slice-ms N` (2026-12-20, default 0): while other slots decode, a prompt read goes on with further chunk
parts until N ms have passed before the next decode round (engine `BatchConfig::prompt_slice_ms`, src/engine README
"Many readers behind writers"); 0 is one chunk part (2 layers of an 8,192-row chunk) per round. Larger values bring
the first token of long prompts queued behind writers sooner and give the writers fewer rounds meanwhile; the same
tokens either way. For many agents with long contexts (docs/linux.md "Many agents, long contexts").
`tools\start-nibbler.ps1 -PromptSliceMs 600`, installed settings.json `"promptSliceMs": 600`. The start log says
`engine: prompt_slice_ms N` when it is on.

`--agent-slice-ms N` (2026-12-23, docs/LEVERS.md lever 22; 0, off, the default; `--agent-slice-ms 600` turns it on,
recommended for machines that serve coding agents): the same slice,
but only while no writing request is watched (above, "Watched requests"): agents' reads beside agents' answers get
up to N ms between two decode rounds, and a chat's stream never waits for more than one chunk part (engine
`BatchConfig::agent_slice_ms`, src/engine README "The automatic slice"). `--prompt-slice-ms` still applies beside
every writer; the larger of the two acts while no writer is watched. The same tokens either way. Off by default, as
every new speed option: an agent's stream a person watches pauses for up to N ms beside another long read (0.7 s
with 600). `tools\start-nibbler.ps1 -AgentSliceMs 600`, settings.json `"agentSliceMs": 600`
(installer/linux/start-nibbler.sh too). The start log says `engine: agent_slice_ms N` when it acts.

`/metrics` `engine.cache` (2026-12-20): the conversation cache's counters (engine_api.h `CacheStatus`, from
`ConvCache::stats()`): `conversations`, `idle`, `lookups` (requests matched), `hits` (those that resumed),
`tokens_reused` (prompt tokens not read again), `evictions` (conversations dropped or moved to the host tier for
room), `snapshots_used` / `snapshots` (the pool), `snapshots_taken`, `host_conversations`, `host_saves`,
`host_restores`, and why (issue #6): `takeovers` / `forks` (hits that continued an idle conversation in place / that
branched off one, which stays as it was), `evictions_snapshots` / `evictions_pages` (for a snapshot entry / for KV
pages) and `evictions_branched` (of those, conversations a later request had branched off: older versions of a
conversation that went on, wanted again only by a request that goes back to the older version; since 0.4.8 they go first), `snapshots_thinned`
(older snapshots a conversation let go) and `snapshots_dropped` (since 2026-12-20: entries a full pool took from
idle conversations instead of evicting one; each keeps the entry its next turn resumes from, src/engine README
"Snapshot entries before conversations"). A pool that stays full while `evictions` climb, and not mostly
`evictions_branched`, wants more snapshots or a larger KV pool. The FakeEngine fills the ones its small cache has
(lookups, hits, tokens_reused, evictions, conversations). `/slots` stays llama.cpp's array of slots: the counters belong
to no slot.

Cache divergence (docs/LEVERS.md lever 47, 2026-12-20): `divergences` counts requests whose prompt left the cached
conversation they continue before its ideal point (its prompt + the reply the model wrote, all but the last token),
`divergence_tokens_lost` the tokens that cost (from the cache's restart point to where the conversation's text ends in
the new prompt), `divergence_last_at` / `divergence_last_ideal` the newest one's positions (-1: none yet). The engine's
cache lookup compares where its match stopped anyway (`ConvCache::find`, engine_api.h `cache_divergence`): the
conversation is the idle one with the longest common prefix; a prompt that holds it whole, a retry (a prefix of it)
and another conversation (the difference lies before its last reply and that reply's last 12 ids do not come back
later in the prompt) count nothing. `NIBBLER_CACHE_TRACE=1` (off by default) also logs one line per such engine pass:
`nibbler: cache divergence: request <id> pass N (engine id, slot): ideal I, differs at D (in its last reply / in the
history), resumes at R, cached text ends at E in the new prompt: L tokens read again; at "<text before>|": cached
"..." new "..." (ids a / b)`, about 40 characters of each side with newlines escaped. The snippets are conversation
text: they go to the local log only. Causes it finds: a client that drops the thinking (`reasoning_content`, Anthropic
thinking blocks), edits or clears earlier turns, or a reply that renders other than the model wrote it.
`tools/cachediv.py` drives long tool chains through the routes as different clients send them back and lists the
divergences per client. Measured 2026-12-21 (real model, greedy, 12-request tool chains, efforts low / high / off):
clients that send the replies back as received (OpenAI chat with `reasoning_content`, Anthropic blocks plain and
streamed, Responses items) resumed at the ideal point on all 77 resumes: the server's own rendering of thinking,
text and calls showed no drift. Divergences came only from clients changing text: thinking dropped (9 of 11 resumes,
31-130 tokens each), arguments re-serialized with sorted keys (the parameters render in the client's key order: 2-3
of 11, 59-120 tokens; compact spacing alone changes nothing), old tool results cleared (every request after the
clear re-read 2.7-5.1K tokens, 300-900 of them only because the restart snapshot lies at the end of the system turn).

Read ahead (docs/LEVERS.md lever 54, 2026-12-24; on with 2 slots or more, `NIBBLER_READ_AHEAD=0` turns it off): after
a reply with thinking that ends the turn without a tool call, the engine reads it again while it idles, in the form a
client that drops the thinking sends it back, so that client's next turn reads only its own new turn (after a
1,500-token answer ~20 tokens in ~30 ms instead of ~1,500 in ~300 ms; src/engine README "Read ahead"). A request that
comes meanwhile stops it at once (it waits at most for the chunk part in flight); it takes only free pages and
snapshot entries and goes first when a request needs room; the same tokens. `/metrics` `engine.cache` counts it:
`ahead_reads`, `ahead_tokens`, `ahead_hits`, `ahead_used`, `ahead_cancelled`, `ahead_dropped`, `ahead_ms`,
`ahead_part_max_ms`. A dropping client's turn that a read ahead served is no divergence (it continues a cached
conversation whole).

`--host-cache-gib N` (2026-12-17, default 0 = off): the conversation cache's host tier (engine `host_cache_gib`,
src/engine README "Host tier"): conversations the GPU pool evicts keep their KV pages and snapshots in N GiB of pinned
Windows RAM (taken at start) and are copied back when a later request continues them, instead of the whole prompt
being read again; the same tokens. `tools\start-nibbler.ps1 -HostCacheGib N`, installed settings.json
`"hostCacheGib": N`.

`--kv-disk-dir DIR`, `--kv-disk-gib G` (2026-12-24, docs/LEVERS.md 70, default off): the disk store (src/engine README
"Disk store"): a clean stop writes the cached conversations to DIR (at most G GiB, default 8, the most recently used
first), and after a restart a request that continues one reads it back through the host tier (2 GiB of it when
`--host-cache-gib` is not given) instead of the whole prompt; the same tokens. It stores what users wrote, so it is
never on unasked; the server makes DIR readable by the current user alone (Windows: a protected DACL with that user
only, on the folder when it makes it and on every file; Linux: mode 0700 and 0600). A clean stop is Ctrl+C, SIGTERM
(Linux), or on Windows the named event `Local\nibbler-stop-<pid>` (tools\stop-nibbler.ps1 sets it and kills the
process only if it has not ended in 30 s; a plain TerminateProcess writes nothing). `tools\start-nibbler.ps1
-KvDiskDir DIR [-KvDiskGib G]`, installed settings.json `"kvDiskDir"`, `"kvDiskGib"` (installer/linux/start-nibbler.sh
the same keys).

`--qsa-key16` (2026-12-17; default on since 2026-12-20, `--no-qsa-key16` off): decode windows pick the attended groups of the 10 full-attention layers from
an f16 copy of the QSA index keys, with exact rescoring of the uncertain ones: the same groups and tokens bit for bit,
faster writing at long context (engine `qsa_key16`, src/engine README "Key16", src/kern/qsa README "Key16"):
writing (decode) +4 % at 128K tokens, +16 % at 512K, +30 % at 1M (65 -> 85 tok/s), measured 2026-12-17 with DFlash drafts A B B A; short contexts about unchanged (the kernel costs ~2 us per layer more below 16K). The copy takes 660 B per token inside the KV pool (`--kv-gib`), so ~5 % fewer tokens fit in the
same pool (kv8). `tools\start-nibbler.ps1 -NoQsaKey16`, installed settings.json `"qsaKey16": false`; without the
flag `NIBBLER_QSA_KEY16` still decides.

`--tables-gpu` (2026-12-19, default off, experimental: for 64 GB machines, not tested on one): the gather tables
(embedding, n-gram table, drafter codebooks, 20.26 GiB) go into the device block in the GPU share instead of mapped
pinned Windows RAM (engine `tables_gpu`, src/engine README "Tables in the GPU share"). Windows lets the GPU map only a
part of its RAM (half on a 64 GB laptop: 15.4 of 30.7 GiB), too little for the tables; the share has room for them
when it is set to 48 GB. The block grows by 20.26 GiB, the pinned memory shrinks by as much; the same tokens, the same
speed (A B B A on this laptop). A start refused for want of pinned room says when it would fit with it.
The first start on a 64 GB laptop (0.4.5, issue #4) failed at the CUDA graphs; fixed 2026-12-20 (src/engine README
"The CUDA graphs", docs/memory.md) and tested here with the share held at 48 GB (`NIBBLER_DEV_SHARE_FREE_GIB`).
`tools\start-nibbler.ps1 -TablesGpu`, settings.json `"tablesGpu": true`.

`--ngram-ssd` (2026-12-21, default off; pull request #15): the 19.07 GiB n-gram table stays in the checkpoint files,
and each window's and prompt chunk's rows are read through a page cache of plain RAM (`--ngram-cache-mib N`, 64..65536,
default 1024). Without `--tables-gpu` it frees 19 GiB of pinned Windows RAM; with it, the block shrinks by as much
(a 64 GB machine's start fits a 32 GB share instead of 48). The same tokens; writing about 9 % and long reads about
15 % slower (src/engine README "N-gram table on the SSD"). `/metrics` `engine.ngram_ssd`: pages, hits, ssd_reads,
stage_us. `tools\start-nibbler.ps1 -NgramSsd [-NgramCacheMib N]`, settings.json `"ngramSsd": true`, `"ngramCacheMib"`.

`--kv-on-demand` (2026-12-24, default off, `--no-kv-on-demand`; docs/LEVERS.md 50): the KV pool (`--kv-gib`) takes
GPU memory as conversations need it, 8 MiB at a time, and gives free memory above 1 GiB back while the engine is idle,
instead of holding its whole size from the start (engine `kv_on_demand`, src/engine README "On-demand KV memory").
With the defaults (the automatic 16 GiB pool) the server holds 16.0 GiB less at start (GET /health `memory.device`
26.65 against 42.64 GiB) and grows with its conversations; the same tokens. Off by default: a program that fills the
GPU after the start can leave the pool smaller than planned (idle conversations then make room; a request that still
finds none ends as with a full pool). `tools\start-nibbler.ps1 -KvOnDemand`, settings.json `"kvOnDemand": true`.

**Kernel forms of 2026-12-21** (docs/LEVERS.md 23, 26, 32): the K8 prompt tiles on TMA (shape 6), the GDN scan and
the attention writing out_proj's / o_proj's int8 rows themselves in long prompts (prompt_qfuse), and pick's partitioned
pass in decode windows past 256K always run; they give the bits of the forms before them. Their switches back
(`--no-k8-tma`, `--no-qfuse`, `--no-pick-parts`, branch pr-offswitch, 2026-12-21) were removed on 2026-12-23 with
`--no-sc5` (below; branch pr-rmfb, the maintainer's decision: the new kernels work, no fallback is needed). The server
still takes all eight spellings (`--k8-tma`, `--qfuse`, `--pick-parts`, `--sc5` and their `--no-` forms) and ignores
them with one start-log line each (`nibbler: ignored --no-qfuse: the fallback kernels are gone`), so an older Nibbler
app that passes them still starts the server. The start scripts pass them no more and ignore the settings.json keys
`k8Tma`, `qfuse`, `pickParts` and `sc5`. The start report's line `kernel forms: K8 prompt tiles on TMA on,
prompt_qfuse on, pick partitions on` still shows what runs (the TMA tiles are off only when the driver gives no
tensor-map encoder, prompt_qfuse without dense_a8). Lever 3 and lever 6 rewrote kernels in place and never had a
switch. Two more switches of 2026-12-21, `--hc2-level 2` (hc2 level 2, the kernels before the tensor copies of lever
28) and `--sel8 v1` (prompt_sel8 v1, before lever 31), were removed on 2026-12-22 with the kernels they selected
(`NIBBLER_PROMPT_HC2` now takes only 0 and 1, `NIBBLER_SEL8` is gone): hc2 level 3 and prompt_sel8 v3 are simply what
runs.

Tests: `forward_tests prompt qfuse` still compares prompt_qfuse with the quantization passes (it sets
`NIBBLER_QFUSE=0`, a test's variable, for its pass engines); past 256K, pick's partitions are covered by
`kern_qsa_tests` (`NIBBLER_AB=parts`), the expert scale codes by `kern_moe_tests sc5all`. `forward_tests prompt
switches` went with the switches. The installers' tests (tests/installer/install_w4_tests.ps1 G,
tests/installer/linux/install_tests.sh H, tests/installer/start_args_tests.ps1) check that the scripts pass none of
the removed options.

**Block verification** (2026-12-22, branch pr-l67; docs/LEVERS.md 67; always on since the same day's cleanup,
pr-clean-bv): sampled requests (temperature > 0, also the default 1.0) check a drafted block as a whole instead of
token by token (Sun et al., arXiv 2403.10444): the text keeps exactly the model's distribution and at least as many
drafts are kept on average (+0.5 % tokens per round on the App's tests, measured on the served rounds). Greedy
requests are not touched. It costs no memory. With `--ultra` the sampled lossy acceptance (U2) acts on top of it.
The option `--block-verify` / `--no-block-verify` and settings.json `blockVerify` are gone. Details and
measurements: src/engine README "Block verification (lever 67)".

**Copy corpus** (2026-12-22, branch pr-l44; docs/LEVERS.md 12): `--copy-corpus N` (MiB, 1..4096; settings.json
`"copyCorpusMib": N`, `start-nibbler.ps1 -CopyCorpusMib N`, installer/linux/start-nibbler.sh; off by default,
`--copy-corpus 0` or `--no-copy-corpus`) keeps earlier requests' new prompt text and replies in a ring of N MiB of
Windows RAM (16 bytes a token, 64 MiB = 4M tokens) and lets a later request draft from them where they match longer
than its own text: a retry, a subagent's file the parent writes again, the same edit in another conversation. Drafts
only, so the text is the same. Off by default because it is a timing side channel between users (one request's speed
shows whether another's text continued the same way); requests with a `cache_salt` neither add to it nor read from
it, `cache_prompt: false` requests add nothing. The start scripts pass nothing for 0, as the Nibbler app does, which
passes the key where the server's `--help` names `--copy-corpus` (no switch on its settings page). The start log says
`engine: copy corpus N MiB ...`. Details and measurements: src/engine README "Copy corpus".

Edit copy (lever 44, src/engine README "Edit copy") has no option: drafts that carry a replacement the model already
made while copying (a rename) to its later places; always on, the same text (`NIBBLER_EDIT_COPY=0` turns it off for
tests).

Diff and JSON views (levers 85 and 86, src/engine README "Diff and JSON views") have no option either: when the
prompt shows a diff format (an apply_patch tool, a hunk header, "a diff", ...) the server adds the prompt's lines as
a diff writes them (after ' ', '-' and '+') to the lookup's copies, and when the answer is JSON (`response_format`
json_object or json_schema) the prompt's text JSON-escaped, so a patch or a JSON string that quotes a file copies
from it. Drafts only, the same text; `NIBBLER_DIFF_VIEW=0` and `NIBBLER_JSON_VIEW=0` turn them off for tests.

**Expert scale codes** (2026-12-22, branch pr-l66; docs/LEVERS.md 66): on by default. At start the routed experts'
8-bit block scales are re-coded in place as 5-bit offsets from a base per row, which gives the same tokens with
3.73 % fewer routed expert bytes per decode round. Decode windows and wide rounds are 0.3-2.2 % faster per MoE
layer. Long prompt chunks are 1-3 % slower in their routed stage, about 0.2-0.5 % of a long read.
The start log says `expert scales: sc5 codes in 40 of 40 layers, 2013.3 MB -> 1336.5 MB (...)`. The 677 MB saved stay
unused in the scale region. Always on since 2026-12-23: the switch `--no-sc5` (settings.json `"sc5": false`) is gone,
and the server ignores it as above. A layer whose codes would not give every byte back, or a KV pool too small for
the encoder's scratch, keeps its scales as loaded, and the start log says so. Details: src/kern/moe README "Scale
codes".

**Ultra mode** (2026-12-22, branch pr-ultra-a; docs/LEVERS.md "Ultra mode"): `--ultra` (settings.json `"ultra": true`,
`start-nibbler.ps1 -Ultra`, off by default, `--no-ultra`) turns on lossy speed levers, U1 and U2: greedy requests
keep a drafted token that is among the model's top 3 with at least a tenth of the best one's probability (never at
special or stop tokens); new code +5.6 % at one request, +11-13 % at four and eight. Sampled requests (temperature >
0, also the default 1.0 when a client sends none, as the App's tests do) keep a drafted token the exact test refused by
the same rule on their own temperature / top-p distribution (U2; tokens per round +18 % on the App's tests at 1.0).
`--ultra` also keeps the linear attention state in 16 bits (`--gdn16`; `--no-gdn16` keeps 32 bits). `--ultra-accept
K,A` and `--ultra-accept-sampled K,A` tune the two acceptances and act only with `--ultra`. The start log says `engine: ultra mode: ...`. Measurements: src/engine README "Ultra mode".

`--snapshots N|auto` (2026-12-19): the snapshot pool's entries, the conversation cache's resume points (74.4 MiB of
pinned RAM each); auto (no option) is the choice it always was (32, 64 with room, fewer when short), 0 turns the
conversation cache off. It wins over `NIBBLER_SNAPSHOTS`. settings.json `"snapshots": N`, `start-nibbler.ps1
-Snapshots N`. What every option costs: docs/memory.md; `--plan`'s fields: docs/memory.md "Which --plan field belongs
to which option".

Vision: the tower and the embedding cache start before the engine (the GPU tower from the checkpoint's
`model.visual.*` tensors; the fake tower with `--fake`); a tower that does not start stops nibbler with "the vision
tower did not start: ... (start with --no-vision to serve text only)". `--no-vision` loads no tower and allocates
no cache: memory and behaviour as before vision, image requests 400. `--image-max-pixels` (default and most 4,194,304 =
2048 x 2048 = 16,384 patch rows, the largest call the tower takes) is the resize limit and sizes the tower's workspace (pixels / 256 patch rows, at least
4096); `--image-cache-mib` (default 512, 16..65,536). A build without src/vision serves no images and says so.
`--no-image-fetch`: no downloads; http(s) URLs in image and video parts are refused as before fetching existed, tool
results stay as sent, and /health says `"image_fetch": false`. `--image-fetch-private`: URLs may lead to any
address. Without it the fetcher takes public addresses only (fetch_guard.h): loopback, private, shared (100.64/10),
link-local, unique-local, multicast, the IANA special-purpose ranges and the IPv6 forms that carry such an IPv4
address are refused, also by way of a name or a redirect, and so are this machine's own interface addresses, the
on-link networks of its interfaces, the routes it sends without a gateway (prefixes of /8 or longer for IPv4, /32
for IPv6) and the /64 around each of its IPv6 addresses; while the system gives no list of them (re-read every 5 s,
a failed read not kept), every URL is refused and the log says why. An internal network with global addresses
behind a router is not recognised. Hosts are checked in the ASCII form the request carries (international names converted; on Windows
IPv4 in dotted decimal and other spellings refused, on Linux libcurl rewrites them to dotted decimal first). The
client gets one sentence ("... does not lead to a public address; --image-fetch-private allows it"); the kind and
the address go to the log. A refusal for a lookup that timed out or found the lookup limit full (32 at once) is not
kept in the failure cache. On Windows WinHTTP is kept from fetching a certificate's AIA URLs (they would bypass the
check; a site without its intermediate certificate fails unless Windows has it, as on Linux). Through a proxy a name
must resolve here, every address public, and the proxy is given the checked address (plain http in the request line;
https on Linux as the CONNECT or SOCKS target); on Windows an https request through a proxy names the host, so the
proxy must refuse private destinations itself (so must a proxy with split-horizon DNS, and a local agent proxy on
127.0.0.1 that opens a company network). The start line says what happens to picture URLs: refused, fetched from any
address, or fetched from public addresses.

Model files (src/model/paths.h): `--models <root>` names a models folder that holds `qwen4-nvfp4\` (the checkpoint:
`config.json`, `tiktoken.model`, `tokenizer_config.json`, the shards `model-0000N-of-00004.safetensors`), `dflash2\`
(`config.json`, `model.safetensors`) and `w4\dense-nvfp4.safetensors` (the dense_w4 side file, in a folder of its own
because the loader reads every `*.safetensors` of a folder). Without `--models`: `<exe dir>\..\models` when that
folder exists (the installed layout `<dir>\bin\nibbler.exe` + `<dir>\models\`), else this machine's development
folders under `<models>`. `--model-dir`, `--drafter-dir` and `--w4-file` override single paths;
`NIBBLER_W4_SHA256` in the environment still overrides the side file's hash. The first
output line says where the files came from (`nibbler: model files: ...`). Before anything else starts, the files the
run needs are checked (the fake engine: the tokenizer's two; the real engine: the checkpoint's and the drafter's); a
missing one stops the start with exit code 1 and a plain message on stderr: the file, the folder it was expected in,
where that folder came from, and "run the Nibbler installer again, or start with --models". A missing side file is not
an error: the engine starts without dense_w4 (slower) and says so.

**`--no-w4`** (2026-12-20, the user's request: the side file is the user's choice): dense_w4 off on purpose
(`Settings::w4` false, `CoreOptions::w4_off`). The side file is neither opened nor hashed and need not be there; the
start log says `dense_w4: off (--no-w4): the dense matrices stay K8 / BF16, the side file is not read` instead of the
missing file's `WARNING: dense_w4 is OFF`, and nothing goes to stderr. The engine then runs as without a valid file:
the dense matrices in K8 / BF16 from the checkpoint (with the file, writing was 13-20 % faster: src/kern/prod README
"W4 defaults", 2026-12-09, one request 154.5 -> 186.0 tok/s, four 350 -> 394), and since the 8-bit prompt path
(`prompt_k8`) needs dense_w4, its gated forms have nothing to act on. `--no-w4` wins over `--w4-file` (the start log
then names no side file).
`--plan` takes it into account (its `plan.w4` says whether dense_w4 would be on; docs/memory.md). settings.json
`"w4": false` (the Nibbler app's setup, `installer\install.ps1 -NoW4`, `install.sh --no-w4`) makes
`tools\start-nibbler.ps1` (`-NoW4`) and `installer/linux/start-nibbler.sh` pass it, without `--w4-file`.

Other start errors in plain words (stderr, exit code 1): not an N1X ("this build runs only on the NVIDIA N1X (compute
capability 12.1)"), a driver older than the CUDA runtime ("update the NVIDIA driver to 616.41 or later"; on Linux
"install an NVIDIA driver for CUDA 13.0 or newer", the build's CUDA version). Those two come from `gpu::start()`, which main calls once before the
vision tower and the engine, so they read `nibbler: <sentence>` and not as a fault of the tower (issue #6: with
`--no-vision` the same check would fail the same way). Then a GPU share
without room for the device block (the GiB needed and free, and "NVIDIA app > System > Advanced > GPU memory (set at
least 32 GB), then restart"), and too little free RAM or shared GPU memory for the pinned tables, or a share another
program holds (src/engine README "Memory plan": checked before the first big allocation, with the share the NVIDIA
app should be set to).

`--plan` (2026-12-18): prints what a start with the other options would take on this PC as one line of JSON on
stdout and ends, exit code 0 when it would fit, 1 when not; it opens no CUDA context and reads only the model files'
headers (~2 s), so it runs beside a running server or another GPU program (the numbers are then those of the machine
as it is, with that program's memory in use; but a nibbler server on the plan's `--port` is the one the start would
replace, so its memory counts as free: `system.runningServer`, below). The Nibbler app's setup asks it, and so does `installer\install.ps1`
once the model files are in place (with the settings' memory options; before that it uses the same rule in
PowerShell, tested by `tests\installer\install_memory_tests.ps1`). Fields: `format` (1), `ok`, `error`
(the start's sentence when not ok; since issue #6 also a driver older than this build's CUDA, from
`cudaDriverGetVersion` against `cudaRuntimeGetVersion`, neither of which opens a context: then `ok` is false with the
driver sentence of the start, `system` and nothing else), `system` (`gpuShare`, `gpuShareUsed`, `sharedGpuMemory`, `sharedGpuMemoryUsed`,
`ramTotal`, `ramFree`, `ramInstalled`: bytes; `runningServer` only when a nibbler listens on `--port`: `pid`, `port`,
`counted`, and when counted `device`, `pinned` and `ram`, its bytes in the share, of Windows RAM mapped for the GPU
and of its other resident RAM, which the figures before it and the plan then count as free; on Linux from the
server's own `GET /health` "memory" and its `RssAnon`, and `counted` false for a server older than that field;
docs/memory.md "--plan while a server runs"), `need` (`device` = `deviceWeights` + `deviceEngine` (buffers and KV
pool) + `deviceVision`; `pinned` = `pinnedTables` + `pinnedSnapshots` + `pinnedHostTier` + `pinnedBuffers`;
`freeShare`, `pinnedRoom` (-1: no limit known)), `plan` (`kvGib`, `kvAuto`, `kvTokens`, `snapshots`, `snapshotsAuto`,
`context`, `slots`, `why`), `advice` (`minShareGb`, `maxShareGb`, `installedGib`, `text`: empty when the share fits).
The vision tower is counted from its measured size (0.83 GiB weights, 0.27 GiB workspace per 16,384 patch rows, the
picture cache) as `--plan` does not load it. On this machine (64 GiB share, defaults): device 41.9 GiB, pinned 25.1
GiB, a 16 GiB pool, 64 snapshots, share range 32-88 GB.

`tests/server/installed_layout.py <nibbler.exe>` (CPU only, `--fake`, ~5 s) builds the installed layout in a temp
folder (a copy of nibbler.exe in `bin\`, the tokenizer's two files in `models\qwen4-nvfp4\`) and checks that the
server finds it without `--models`, that `--models` overrides it, the missing-file and missing-folder messages, and the
fallback to the development folders: `<basalt>\.venv\Scripts\python.exe -I tests\server\installed_layout.py
build\<name>\bin\nibbler.exe`.

## Start and stop (`tools/start-nibbler.ps1`, `tools/stop-nibbler.ps1`)

`tools\Start Nibbler.cmd` starts the newest build under `build\` (the folder with the newest `bin\nibbler.exe`) in its
own window, titled "Nibbler server :8085", and waits until `/health` answers (about 10-15 s), then prints the dashboard's address. The window shows the
server's output and stays open if the server ends, so an error stays readable; the output also goes to
`build\<build>\nibbler-<port>.log`. If the port already has a Nibbler server it says so and starts nothing. The
settings are the script's parameters: port 8085, context 196608 (fits the Surface's 32 GB GPU share with 8 slots),
8 slots, 127.0.0.1, no API key.

`tools\Stop Nibbler.cmd` stops the server on port 8085 and closes its window, but leaves it running while requests
are in progress (it lists them); `-Force` stops it anyway. Both run in Windows PowerShell 5.1 and pwsh 7:

```
pwsh -File tools\start-nibbler.ps1 -Build int17     that build instead of the newest
pwsh -File tools\start-nibbler.ps1 -Port 8086 -Ctx 131072 -Slots 4
pwsh -File tools\stop-nibbler.ps1 -Force
```

## Dashboard (`dashboard.html`, http://127.0.0.1:8085/)

A live page nibbler.exe serves itself at `/` and `/dashboard`: status, uptime, context and build; writing and reading
tok/s, requests running of the slots and agents working; charts of the speeds and of the requests running over the
last 5 minutes (a table view beside them); one card per slot (reading with its progress and cached part, writing
with tokens of the cap, t/s, draft acceptance, context; a request that just ended shows for 6 s); the finished
requests (from `/metrics`, kept by the page up to 50); the agents (`/api/agents`), and per agent a panel with its
task, thinking (folded), answer and tool calls as they stream, following the end unless scrolled up (`#agent=KEY` in
the URL reopens it; an agent whose request ended in an error shows `error` in red in the list and the panel's
head). One HTML file with inline CSS, JS and SVG that loads nothing from elsewhere (a policy header
says so too); `embed.cmake` compiles it into the exe as a generated header, so edit the .html and rebuild.

It reads only `/health`, `/props`, `/slots`, `/metrics`, `/api/agents` and `/api/agents/detail`, all from snapshots
and the monitor, never waiting for the launch thread: `/metrics` then `/slots` every 1.5 s, the agents every 3 s (6 s
while a panel is open; its detail every 1.5 s), `/props` every 30 s; about 2 requests per second, every 10 s (agents
30 s) while the tab is hidden. The speeds are llmtop's: the deltas of `/metrics`' totals plus the running slots; reading
is over its own time (the deltas of `totals.prompt_ms` plus the slots' `read_ms`), not the time between polls. With
`--api-key` the page itself loads without the key, asks for it at the first 401, keeps it in the browser's
localStorage and sends it as `Authorization: Bearer`. Without a key the Host check applies as on every route
(127.0.0.1, an IP, the PC's name); to open it from another PC, start the server with `--host 0.0.0.0` (and a key).

## Model view (`GET /api/routes`, `routes.h`, `Engine::routes`)

For the Nibbler App's grid of 40 layers x 256 routed experts. Per token a decode round ran through the model one
record (engine_api.h `RouteRecord`, 344 bytes): `seq` (global, from 1, +1 per record), `request` (the submit id),
`slot`, `token`, and `experts[40][8]`, each layer's 8 experts in rank order (rank 0 = largest router probability).

What a record shows: **the experts that processed token X** (whose outputs chose the token after X). A decode round
runs a slot's rows [anchor, d_1, ..]; row j processes the token at position p + j. The kept rows are exactly the
tokens that entered the sequence: the anchor (the previous round's last token, or the prompt's last token in the
first round) and the kept drafts (= the round's written tokens but its last). A kept leaf of the draft tree replaces
row 1 by the leaf's own row; forced rows (ThinkControl) are all kept. So a request's records are its last prompt
token, then every written token but the last one, which never runs through the model (src/engine/route_rows.h).
The newest written token's record therefore comes with the next round.

The answer, layer-major: `experts[l * 8 + k]` = layer l, rank k. `next` is the since of the next poll (one after the
last record returned, or where the log stands). `dropped` is true when records between since and the first returned
one are gone (the log keeps the newest 4,096, about 16 s at 256 tok/s) or since was ahead of the log (a server
restart: the newest 64 then). `text` is the token's own bytes as UTF-8 (part of a character becomes U+FFFD). Same
key rule as the other `/api` routes. The route is cheap: buffers per HTTP thread, one copy of the records out of
the log, about 1.4 KB of JSON per token.

`routes.h` is the log both engines use: a ring of 4,096 cells, each a seqlock of its own (record as atomic words),
one writer (the launch thread, never waits: 64 ns per record measured with the test pattern) and any readers (a cell
the writer lapped during the copy is skipped and counted as dropped). A read marks the log watched; the real engine
records only while it was read in the last 2 s, so with no viewer a round's host work is one clock read. On the GPU
the top-k kernel of every MoE layer writes the bytes into pinned mapped memory whether watched or not (no node, no
sync; src/engine/README.md "Model view"). The FakeEngine records every round (watched or not, for deterministic tests)
with synthetic routes: per layer 5 hot experts that drift (a rank moves every 48 tokens) and 3 that change per token.

## FakeEngine (`fake_engine.h`)

In the Cascade fork it reads the offered tools from this model's XML tool block (`<function>\n<name>...`) and writes its calls as
the model does: a newline, `<tool_call>`, the call, with the ids 14 and 15. A forced opening's rest starts after its newline.

Deterministic: a launch thread with rows (slots), prompt read at `prompt_tok_s` with progress per 256 tokens,
`tokens_per_round` ids per round at `decode_tok_s`, cancel latched per round, a prefix cache of the last 16
conversations (cancelled ones kept). Replies: thinking text when the prompt ends with `<think>`; a tool call to the
first offered tool when the last turn is the user's; else "Fake reply to a prompt of N tokens. " and a repeating
paragraph. Directives in the prompt text: `fake:tokens=N`, `fake:nocall`, `fake:fail=N`, `fake:think=N`,
`fake:thinkend` (the thinking ends with an end token), `fake:loop` (one token forever inside the thinking). A prompt
whose turn holds an unclosed `<tool_call>` (a forced opening) gets the rest of that call. `fake:callname=NAME`: the
call it writes names NAME (offered or not). It honours `RequestSpec::call_names` as the real engine does: a planned
token the automaton refuses is replaced by the rest of the first offered name that fits what it wrote so far, and
`seen()` records the constraint (`call_names`, `call_names_now`, `names_overridden`). With
`FakeOptions::think_control` (`--fake-think-control`) it honours `RequestSpec::think` as described above.
`script(prompt, reply, info)` replays exact ids and logprobs (the golden tests). It checks `RequestSpec::media` by
the rules above (an invalid spec is refused like a bad prompt), hashes every span's rows, keeps the owners until the
request is done, and `seen()` gives the last 64 submissions (prompt length, pads, spans with keys and row hashes,
`cache_salt`, `cache_prompt`, `prediction`). Its prefix cache honours `cache_salt` as the real one does (only
conversations with the same salt), and `cache_prompt` false (no match, nothing kept). Its `Finish::prediction_accepted`
is the prefix of its reply that equals `RequestSpec::prediction`.
`fake:say=TEXT` makes TEXT (to the end of its message) the answer, then the end token (structured output's tests).
It honours `RequestSpec::grammar`: from the grammar's start (now; after_think: once `</think>` and ThinkControl's
`after` are written; on_trigger: after each trigger until the State is done) every id walks the State: the planned id
when the State accepts it, else the end token when allowed, else the first allowed id (from the list or the bitmask);
a State that allows nothing ends the request with an engine error. `seen()` records `grammar`, `grammar_start`,
`grammar_trigger`, `grammar_refused` (planned ids the grammar did not allow) and `grammar_done`. It honours
`RequestSpec::one_call` as the real engine does (outside the thinking the first `</tool_call>` written ends the
request and stays in its cached conversation; without ThinkControl only for a prompt that does not think), and
`seen()` records `one_call` and `written` (the ids the request wrote, delivered or not). `FakeOptions::ignore_grammar`
and `ignore_one_call` make it ignore either, so a test can tell the grammar's limit, the engine's stop and the
server's cut apart. `fake:thinkcall=NAME`: the thinking holds a complete call to NAME on lines of its own. A `+` in
`fake:callname=NAME` is a space (`look+first`: a name that is no function name). A prompt whose turn already holds
the start of the calls it would write (the server's pass after a one-call stop at a text call) gets their rest.

## Tests (`server_tests [model dir] [golden|routes|errors|stream|cancel|parallel|curl|dialects|details|order|think|security|curl2|agents|dashboard|vision|fetch|modelview|salt|nocache|prediction|divergence|toolmask|structured|fetchguard|toolrules|watched|options]`, 25 to 35 s)

**In the Cascade fork** all 28 sections run against this server and this tokenizer (2026-12-25: 6,203 checks, 0 failed, 25 s). What
differs from the descriptions below, which are upstream's:

- golden, dialects: the captured requests are the same; the ids, prompts and counts of tokens are this vocabulary's. Text, keys,
  tool calls and finish reasons are compared with the capture as before.
- vision, fetch: the model reads text only. 13 ways to send a picture or a video (three families, tool results, streamed, in an
  earlier turn, by URL) get a 400 that says so and never reach the engine, with and without a picture tower behind the
  server; nothing is fetched. The fetcher's and the rewrite's own checks run as upstream's.
- options (`options_tests.cpp`): `--help` and the parser agree (every option listed is taken without a note and changes a setting,
  in both forms; none that is only ignored is listed), values land in their own field, bad numbers, missing values and
  unknown options are refused by name, the defaults of the machine built for, the other servers' options one note each.

- toolrules (`tool_rules_tests.cpp`, 2026-12-23, 243 checks, 0.9 s): how many calls (the FakeEngine writes three
  with `fake:calls=3`): chat auto, `parallel_tool_calls` true and false, required (three tools; one tool, whose name
  the server's opening writes), named, each thinking off and on, plain and streamed, by the server's passes and by
  the engine's ThinkControl; Messages auto / any with and without `disable_parallel_tool_use` and a named tool;
  Responses auto and required with `parallel_tool_calls` true and false (echoed); strict tools auto, required, named
  (the grammar's count), and strict named with one tool, thinking off and on, the grammar's `max_calls` alone (the
  fake ignores `one_call`; the grammar refuses the second call) and the server's cut alone (the fake ignores the
  grammar and `one_call`); a call inside the thinking of a named choice (`fake:thinkcall`) stays thinking and the
  reply's call is the named one, both thinking paths, plain and streamed; after a one-call reply (auto with
  `parallel_tool_calls` false, named, required and not parallel; both thinking paths) the next turn, the first
  exchange as the template writes it plus a tool result, finds no divergence in the fake's cache and the whole first
  exchange cached; a cut stops the engine at once (4 ids every 6 ms, the fake ignoring `one_call`: at most the rest of
  the batch written past the cut, best of three); non-boolean values 400 in all three families. A call to an unoffered tool
  (`fake:callname=terminal`) in all three families, thinking off and on, plain and streamed: a call by default, the
  text with `--unknown-calls-as-text`; without tools and with `tool_choice` none the text either way, and a scripted
  call whose name is the model's thinking the text with tools offered too. One call wanted, a text call
  (`--unknown-calls-as-text` with `fake:callname=terminal`, and `fake:callname=look+first`) then a real call
  (`fake:calls=2`): all three families thinking off, chat with ThinkControl thinking off and on, plain and streamed:
  the content is the text call and its "\n", the call is the real one, two passes with `one_call` each; with
  `max_tokens` ending at the text call's `</tool_call>` one pass and `length`. The Messages writer without streaming
  fed calls whose arguments are a bare value, broken JSON, an object then a bare value, an object, and a call the cap
  cut off: text blocks with the model's text, `end_turn` without a `tool_use` block left.
- routes (`sections.cpp` `test_routes`) also: a one-token answer has no rate (`decode_tok_s` null, the answer's and
  the streamed pieces' `predicted_per_second` and `predicted_per_token_ms` 0, a longer answer's rate kept);
  `/v1/status` idle (its keys in order, the version, the checkpoint's name, 8 slots, the context, the three dialects,
  `activity.requests` equal to /metrics' finished requests, in flight 0; with the key and no checkpoint name
  `checkpoint` null), a request refused with 400 not counted, `/status` 404; one slot
  and two slow requests: running 1, queued 1, in flight 2 as `/slots` and /metrics' `engine.queued` say, the count
  never lower, running 0, queued 0 and in flight 0 right after both answers, /metrics catching up to 2; a 2 MB prompt
  being prepared (then refused): queued 1, in flight 1, never in requests (held there by `ServerConfig::preparing`
  until the test has seen it: its 25 ms of tokenizing were shorter than one status read while a Linux build filled
  the machine, 2026-12-23); a streamed answer's live rate 0 in its
  first batch, then about the engine's; a client gone mid-stream: back to 0 / 0 / 0; a request whose picture is
  still being fetched: queued 1, in flight 1, not counted once refused; 401 without the key, 200 with it; with the
  request's thread held 300 ms right after its answer went out (`ServerConfig::answer_sent`), the client holding the
  answer finds running, queued and in flight 0. /metrics is polled until its totals arrive (a request's line is added
  just after its answer went out).
- stream (`sections.cpp` `test_stream`) also: a named call streamed with `return_progress` has its call's start after
  the last progress chunk (the forced opening is read with the engine's first ids) and the role chunk first.
- cancel (`sections.cpp` `test_cancel`) also: an exception on the request's thread while the engine still writes (the
  `ServerConfig::ids_taken` hook throws after the first batch): HTTP 500, the engine cancelled the request before the
  answer went out (`~Generation` cancels and waits for the end before the Job is freed), in flight 0 after it, and the
  next request answered.

- structured (`structured_tests.cpp`, 2026-12-22, lever 45, 167 checks): src/grammar's three parts answer; the format
  fields (17 shapes and refusals of `response_format`; `text.format` and `output_config.format` / `output_format`
  through the dialects; strict tools and their paths, `tools[2].tools[0]` in a namespace, `disable_parallel_tool_use`);
  15 plans (shape, start, trigger, tools, call counts) and the server's own rules heading 4 grammar texts; the Program
  cache with toy Programs (hits, LRU order, the count and byte bounds, a Program larger than the bound, an evicted
  Program alive where held, `get` compiling once, a refusal counted once and given again without a compile); grammar
  keys (equal for the same tools in another request; a schema, the tools' order, strict and the call count change
  them; an answer's key without the tools, a calls key without the format) and the text cache (hits, LRU order, the
  count and byte bounds, too large or an empty key handed back, a key kept twice), writing a tool set with
  length-limited strings against its key and lookup (7.9 ms against 2 us); the FakeEngine walking toy grammars (start
  now through the list and the bitmask, after_think by the server and after ThinkControl's wrap-up and `after`,
  on_trigger on its own `<tool_call>`, the end-token and first-allowed fallbacks, a grammar that allows nothing); 11
  refusals over HTTP with their params, none reaching the engine; requests without a format or strict tool carry no
  grammar, and those that need one reach the engine with it. End to end with src/grammar's writers and compiler (by
  the server and by the engine: json_object and json_schema, plain and streamed, thinking, the budget's wrap-up, a
  refused answer cut by the cap, Responses and Messages, the same format again finding its text and its Program,
  invalid schemas naming their field; strict tools auto, required, named, not parallel, thinking, Messages any,
  Responses required, a format with tools as answer and as call, a strict tool's invalid schema).

- toolmask (`dialect_tests.cpp` `test_toolmask`, 2026-12-22, 32 checks): two tools nobody would pick
  (`zq_lookup_city_weather`, `xx_fetch`) and a fake that wants `read_file` (`fake:callname=read_file`). Chat
  required, Messages any and Responses required, thinking off and on, plain and streamed, once with the server's
  passes and once with the engine's ThinkControl, plus a required call after the thinking's wrap-up: 26 of 26 calls
  name an offered tool with its arguments, each pass carries the two names (`call_names_now` as expected) and the fake
  was overridden at least once. A named choice and required with one tool carry no constraint (the name is in the
  opening); auto carries none, and there the fake's `read_file` comes through (so it really wants the wrong name). All
  sections 3,895 checks, 0 failed, 23.9 s.

- modelview (`routes_view_tests.cpp`): `/api/routes` with the FakeEngine: the form (40 x 8 distinct ids < 256 per
  record), one request's records against its written text (the prompt's last token first, then every written token
  but the end token), seq continuity while polling during a 600-token request, since 0 (newest 64), the 512 cap, a
  since ahead of the log, a lapped ring (dropped, then on without a gap), bad since values (400), the key rule.
- salt (`dialect_tests.cpp` `test_cache_salt`, 2026-12-17, 15 checks): `cache_salt` with the FakeEngine's prefix
  cache: an unsalted repeat hits, a salted request misses the unsalted cells, the same salt hits, another salt misses,
  `""` and `null` are no salt, three random salts all read cold; Messages and Responses carry the salt (cold, then a
  hit), completions hands it to the engine; a number is refused (400). On the real engine: `engine_salt_tests`
  (tests/engine) and `doc_cache_real.py` (below).
- watched (`dialect_tests.cpp` `test_watched`, 2026-12-23, lever 22, 22 checks): `RequestSpec::watched` as the
  FakeEngine saw it (`seen().watched`): a chat stream without tools yes; no stream, a stream with tools (also with
  tool_choice none), tools without a stream no; service_tier flex no, priority yes (also with tools), auto and
  default the rule, a number the rule; Messages, Responses and completions (stream or not, tools or not, the tiers);
  both passes of a request whose thinking the server ends itself carry it.
- prediction (`dialect_tests.cpp` `test_prediction`, 2026-12-20, 15 checks): no prediction gives no
  `completion_tokens_details`. The string form and the text-part form reach the engine as the plain-text tokens
  (parts joined), with the same reply; the usage counts add up to the prediction's length (the FakeEngine accepts the
  prefix of its reply that equals the prediction, `seen().prediction`). Special-token names stay text. A streamed
  request with include_usage carries the counts. Eight odd shapes (null, a string, a number, another type, a
  non-string content, no content, non-text parts, empty text) are ignored with 200. /v1/completions hands it over;
  Messages and Responses ignore it. 2026-12-20: all sections 3,855 checks, 0 failed, 24.5 s.
- stream, lever 46 (2026-12-20, pr-toolgate, 4 checks more): /v1/completions with logprobs, plain and streamed; the
  call guard with a scripted malformed reply (the second pass from the prompt plus `<tool_call>\n<function` gives
  the call read_file {"path": "src/main.cpp"}) and with `NIBBLER_CALL_GUARD=0` (the text stays, no call). All
  sections 3,859 checks, 0 failed, 25.0 s.

- golden: the 27 captured Basalt requests (tests/golden/basalt/agent and chat) with Basalt's ids and logprobs as
  scripts: prompt ids, key order, content, reasoning, tool calls, finish, usage, cached tokens, logprobs, stream
  chunk kinds, monitor records and llmtop's message split. 2102 checks.
- routes, errors (32 refusals, none reaching the engine, median 0.3 ms), stream (progress, keep-alive, stop
  strings, caps, thinking, calls, forced call, logprobs, errors mid-stream, raw), cancel (6 disconnects: slot free
  after median 12 ms, slowest 20 ms with 20 ms rounds; each within 250 ms, since a trial took 55 ms while a build
  ran; queued and plain; shutdown), parallel (12 streams on 4 slots; 400 status reads during a 32K-token read: median
  0.3 ms, p99 0.8 ms; the median within 100 ms: a status read that waits for the engine takes hundreds of ms, a busy
  machine does not, 33 ms here while a Linux build filled every core, 8.8 ms in the Mistral fork during a CUDA
  build), curl.exe (HTTP/1.1 and 1.0 streams, plain,
  2 MB body with `Expect: 100-continue`, aborted stream).
- dialects: the 27 goldens rewritten as Messages and Responses requests, plain and streamed (108 requests): the
  scripts match only identical prompt ids, so each must encode to Basalt's prompt; content, reasoning, calls, stop
  reason, input/output tokens against Basalt's chat answers; event order and sequence numbers; count_tokens equals
  the prompt ids. 1136 checks.
- details (Messages/Responses refusals, aliases, stop sequences, stateless ids, encrypted reasoning, /slots `api`),
  order (tool order), think (answer room, explicit budgets and opt-out, end token and loop in the thinking, forced
  named/required calls with thinking, also after the wrap-up, via chat, Messages and Responses, once with the
  server's passes and once with the engine's ThinkControl), security (16 Host/Origin cases, key bypass,
  timings_per_token, live monitor timings), curl2 (curl.exe on Messages and Responses streams, count_tokens).
- agents: hand-made monitor records: a multi-turn conversation through every state, title requests joining (also
  one running beside the conversation's call), a summary continuing (and one with another system prompt not), a
  subagent of each kind, an error (also after a call, and a later request ending it), helper requests alone, a cut
  input (Anthropic `system`), cut first user messages (a string, a text part, a cut system prompt) beside title
  requests that must not lend their titles, cuts at every offset of an escape, the window, details and their wrapping
  (widths 30/10/9 and 0, CJK by columns, controls). Then the routes with the FakeEngine: a plain answer and a tool
  call, the follow-up joining, the detail, a running request's slot and state, an engine error (`fake:fail`), the
  refusals.
- dashboard: `/`, `/dashboard` and `/dashboard/` give the page (text/html, its marker, policy and cache headers; HEAD
  without a body), the routes it reads answer, it knows every agent state (error in red), it names no other site, a
  foreign Host gets 403 without a key; with a key the page loads without it while its data routes answer 401 without
  and 200 with it.
- vision (FakeEngine and the fake tower, test pictures from tests/media/data and generated BMPs; 49 checks, about
  2.5 s): capabilities on /health, /props, /v1/models; a chat `image_url` (64 x 64 BMP: 64 pads, 8 x 8, the expected
  key and rows, usage, the engine holding the rows); the same picture as an Anthropic base64 block (a cache hit,
  the same rows, count_tokens equal); a Responses `input_image` (JPEG 120 x 80: 7 x 10); three pictures in one
  request (ascending spans, each its key); 1000 x 700 PNG at the default limit (22 x 31); streamed, and the server's
  thinking passes each with the span; 16 refusals (https and http with `--no-image-fetch`, `file:`, a Windows path,
  ftp, broken base64, not a picture, an empty data: URL, a part without a URL, a Responses `file_id`, Anthropic `file`
  and (with `--no-image-fetch`) `url` sources, image
  and video pads in raw prompts, a broken second picture named as such, an undecodable video), none reaching the
  engine; the monitor without the bytes; a 3-group video (if ffmpeg is on the
  PATH: spans, timestamps, keys, the resend all hits and runs no ffmpeg); `--no-vision` refusing; and a 260-row cache
  with `--image-max-pixels` 262,144: the 1000 x 700 PNG resized to 13 x 19, LRU evictions, a resend after eviction
  running the tower again, 503 while a running request holds the rows and 200 after it ends, 400 for rows beyond the cache.
- fetch (fetch_tests.cpp; a picture server of the test's own on a loopback port and one that accepts and never
  answers, nothing on the internet; 62 checks, about 12 s, most of it the two time limits): the tool-result rewrite on
  Cline's shapes (the AI SDK's JSON text with `\n`, `\u0000` and U+FFFD, the plain text, a picture and an HTML page in
  one message in both forms, SVG / ftp / pages / no Content-Type left alone, a failed fetch's note, a whole request
  with numbering per message and the other messages untouched, the same bytes twice, `root` itself when nothing
  changes); the fetcher (a second get from the cache, LRU eviction, a 404 given again without a download and tried again
  after its shortened 400 ms, two failures kept and the oldest dropped, a redirect, 21 MiB with and
  without a length (the chunked one by a fetcher with long limits: the size limit is checked, not the time, which
  ran past 8 s once while a Linux build filled the machine), ftp, a silent server ending after about 4 s for a 1.5 s limit (WinHTTP's coarse timer: the
  process's first such wait 1.8-6.0 s, over 5.5 s in seven of fourteen full runs, every later one 4.0 s; so under 5.5 s
  at best of up to three tries; Linux 1.5 s), a drip ending at the 2.5 s total,
  six threads on one URL); through the server: an http `image_url` (70 pads, the photo's key, no second download), an
  Anthropic url source, five refusals (404, too large, not a picture, ftp, silent) none reaching the engine; a Cline
  tool result with the photo and a page (70 pads, the resend the same prompt without a download, /apply-template:
  head lines, note, page as sent, then the picture inside the tool turn), the plain form, a `tool_result` block over
  /v1/messages, a 404 picture (answered, the note, no pads), an SVG left as text; /metrics counters;
  `--no-image-fetch` (the URL refused, /health `image_fetch` false, the tool result as sent, nothing downloaded);
  and without `--image-fetch-private` (the loopback URL refused with the guard's sentence before the engine, the
  tool result answered with the note, nothing downloaded). The rest of the section runs with `allow_private`.
- fetchguard (fetch_guard_tests.cpp, the same file in the Mistral 5 Nano fork; 337 checks on Windows, 348 on Linux,
  about 2 s): the address classifier on IPv4, IPv6 and every IPv6 form that carries an IPv4 address (mapped, translated,
  compatible, NAT64, 6to4; Teredo refused whole), this machine's own networks (interface addresses, on-link prefixes,
  the /64 around an IPv6 address, routes without a gateway; the system's list, one given in its place, and none, which
  refuses every address) and the list's cache (a failed read not kept, a stale list dropped), international names in
  their ASCII form, pin texts, IPv4-mapped proxy addresses, lookups, the guard's one sentence to the client and the
  address and its kind to the log, `proxy_for` against libcurl's rules, `resolve_redirect` against RFC 3986; then the
  fetcher with two picture servers of its own (127.0.0.1 as a private address, 127.0.0.2 taken as public by a test hook)
  and a recorder that plays proxy: twelve spellings of a private host refused with no request reaching the server, a
  name and an international name pinned to the checked address, https to a name sent to its checked address with the
  name as SNI, five redirects from the public server to private places refused on their hop, a connection to another
  address than the checked one refused (Windows after the one request, Linux at connect), this machine's addresses
  refused, `allow_private` fetching both, no network list refusing a public host; a TLS server (aia_tls_server.py, needs
  `python` / `python3` on the PATH or NIBBLER_PYTHON) whose certificate names issuer, OCSP and CRL URLs on the private
  picture server, which must get no request, by name and with `allow_private`; a lookup cut at its time limit, the limit
  of 32 lookups at once, and refusals from either not kept in the failure cache (an ordinary refusal kept); through a
  proxy unresolved and slow names refused, plain http asked for the checked address, https by its CONNECT target on
  Linux (by name on Windows); and on Linux `http_proxy` / `no_proxy`, a direct hop redirecting to a proxied one, and
  SOCKS 4, 4a, 5 and 5h.
- `vision_real.py nibbler.exe --model-dir ... --drafter-dir ... --w4-file ...` (GPU, through tools\gpu.ps1 with
  `-Is -TimeoutSec 240`): the real tower and engine on port 8099: /props, a drawn picture (a red circle left of a
  blue square, 640 x 400 PNG as a data: URL) whose answer must name both, and the resend a cache hit. 2026-12-11
  (build w67g, the engine as it was on pr-vision then): ready in 109.5 s (checkpoint from the USB SSD), 281 prompt
  tokens read in 123 ms, first request 771 ms in all, the tower 25.8 ms for 240 rows; "On the left, there is a
  **red circle**. On the right, there is a **blue square**."; resent 458 ms, a cache hit, the same answer.
- `think_real.py nibbler.exe check` (M8; GPU, through tools\gpu.ps1 with `-Is`): the think cases against the REAL
  engine on port 8098 (started and stopped by the script): answer room (cap 200: 84 + 16 reasoning tokens),
  budget 50, Messages `budget_tokens`, Responses reasoning tokens, a forced named call after the wrap-up, a forced
  required call after the model's own `</think>`, a loop of one token (`--thinking-loop 32`, if the model repeats);
  each must be one engine pass (counted from the `NIBBLER_TRACE` request lines). `think_real.py nibbler.exe measure
  on|off [N] [budget]`: the measurement below. The engine-level cases are `forward_tests think` (src/engine/README.md).
- `doc_cache_real.py nibbler.exe [tokens=100000] [reply=4] [cold=N]` (2026-12-17; GPU, through tools\gpu.ps1 with
  `-Is -TimeoutSec 300`, port 8097): "a new question about the same long document": request 1 = system + ~100K tokens
  of the repo's sources + question A, request 2 a new conversation with question B, 2' request 1 continued with B,
  3 a new conversation with question C, then request 2 read cold (cache_salt) and its reply compared; then cache_salt
  on request 1 (salted repeat cold, same salt hits, another salt cold, same reply). Prints cached tokens, the
  engine's prompt_ms and the client time per request (table in src/engine/README.md "Snapshots along long reads").
  `cold=N`: only N cold reads (a fresh salt each), for A B B A runs of a read option.

- `toolmask_real.py nibbler.exe default|bv [model dir]` (2026-12-22; GPU, through tools\gpu.ps1 with `-Is`, port
  8094, started and stopped by the script; `bv` adds `--ultra` (until 2026-12-22 also `--block-verify`, now always
  on) and `NIBBLER_THINK_CONTROL=0`): forced
  calls on the REAL model with two tools it would not pick (`zq_lookup_city_weather`, `xx_fetch`) in a conversation
  that called `read_file` (not offered) before and asks for it again. 2026-12-22, NVIDIA's checkpoint, both modes
  PASS (21 checks each, 20-25 s of requests after a 10 s start): chat required at T = 0 and T = 1 (4 seeds) thinking
  off, T = 0 and T = 1 (2 seeds) thinking high, Messages any and Responses required at T = 1 (2 seeds each): all
  `xx_fetch` with `{"url": "src/main.cpp"}`; named `xx_fetch` at T = 0 and 1. At T = 3 the unconstrained raw
  completion after the opening names no offered tool in 8 (default) / 9 (bv) of 16 seeds (`read_file`, `fetch`,
  `xxxx_fetch`, `zz_browse_file`, `xs_fetch<xs_url`, ...); forced and streamed, the same 16 seeds name an offered tool
  in 16 of 16 (15 `xx_fetch`, 1 `zq_lookup_city_weather`), and so do 4 more with thinking high (the wrap-up, then the
  opening) and 4 + 4 on Messages and Responses. Logprobs (top 20) of a forced call at T = 1 and T = 3: all finite;
  the name's rows `=`, `xx`, `_fetch` list 3, 3 and 4 alternatives (the masked distribution), each on the way to an
  offered name; the `>` row lists 20.

- `structured_real.py nibbler.exe default|bv [model dir]` (2026-12-22, lever 45; GPU, through tools\gpu.ps1 with
  `-Is`, port 8093, started and stopped by the script, which refuses a port that already answers; `bv` as above):
  structured output on the REAL model, every reply checked by the script's own small JSON-schema checker (no
  jsonschema package here): json_object; json_schema weather (enum), nested (an array of 2 to 4 objects, const,
  email), anyOf with a nullable field, recursive `$defs`, array bounds, formats (date, date-time, uuid, ipv4), not
  strict; json_object on /v1/completions; thinking high, with a budget of 64 (the wrap-up, then the grammar),
  streamed; the cap cutting the JSON (`length`); T = 1 (4 seeds) and enums at T = 3 (6 seeds); strict tools required,
  not parallel, named, auto, with thinking, streamed, at T = 1; a format with tools (answer or call); Responses
  `text.format` and a strict required tool; Messages `output_config.format`, `output_format`, a strict tool with
  `any`, with thinking and streamed; an invalid schema (400, its path). Prints `/metrics` `engine.grammar` and the
  server's grammar log lines (stderr kept in the temp folder). Not run yet: it needs the engine's masking (src/engine)
  merged.

## Known limits

- Not implemented: custom tools' grammars (they get it only as description text), checking a structured reply after
  the fact (the grammar is the check), `logit_bias`, local files and file ids as images, logprobs on Messages and Responses, `OPTIONS` (CORS preflight), Anthropic
  `signature` checks (we send ""), Responses `store` (always false) and stored responses.
- Without `Engine::think_control()` the thinking's ends cost a second pass, i.e. a new prompt read of the kept ids
  unless the engine reuses its cache. Only the FakeEngine without `--fake-think-control` and the real engine with
  `NIBBLER_THINK_CONTROL=0` take that path now.
- With ThinkControl and logprobs, the ids the engine wrote itself carry logprob 0 (no alternatives).
- Images: two requests that send the same new picture at the same time both run the tower (no in-flight
  sharing; the second insert finds the first and uses it). Every picture of a request is its own tower call (no
  batching across pictures). The patches are copied from pageable host memory. The content key is a 64-bit
  non-cryptographic hash. `/apply-template` and `Prompt::text` show the unwidened markers. server_tests use the
  fake tower; the GPU tower runs only in `vision_real.py`.
- The Video repo's llmtop finds nibbler only when pointed at it (`-Llama 127.0.0.1:8086`); it detects Basalt by
  process name. The dashboard (above) replaces it for Nibbler.
