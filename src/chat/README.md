# src/chat - the Cascade-3 chat format

Library target `fp4_chat` (standard library only; links `fp4_json` and `fp4_text`). Two halves:

- **Encoder** (`chat.h`): an OpenAI-style chat request, parsed by `fp4_json`, becomes exactly the prompt token ids
  that the checkpoint's `chat_template.jinja` gives when transformers renders it with jinja2 and the Hugging Face
  tokenizer encodes the text (`add_special_tokens=False`, as `apply_chat_template` does), with the segments and the
  token offsets of every turn.
- **Parser** (`parser.h`): the model's reply, fed one token id at a time, becomes events: reasoning text, answer
  text, tool calls (start, argument pieces, end) and the end of the reply. The call syntax is the one the template
  prints (Qwen3-Coder's XML form, the same as Qwen4's), so the parser is Nibbler's Qwen4 parser (structured after
  Basalt 0.7.1's `Qwen4Parser`) with Cascade-3's ids and the few changes listed under "Reading the reply".

Tests: `tests/chat` (target `chat_tests`). Build: `build.cmd textchat src/json+src/text+src/chat+tests/chat`.

## Interface

`src/chat/chat.h`, namespace `fp4::chat`:

| What | Meaning |
|---|---|
| `Encoder(tok, EncoderOptions)` | One per server; thread-safe. Options: `default_effort` (high = thinking on), `cache_bytes` (256 MB), `cache_min_bytes` (256). |
| `encode(request, prompt, &error, EncodeOptions)` | `request` is the root object of the body. Fills `prompt`; `false` with one sentence for an HTTP 400 in `error`. `EncodeOptions`: `want_text` (also keep `Prompt::text`), `add_generation_prompt` (true). |
| `Prompt` | `ids`; `turns` (message index or `kServerTurn` / `kGenerationPrompt`, role, `token_begin`/`token_end`); `segments` (token and byte range, `special`); `media` (always empty); `tools` (`ToolSpec`: name and function object, views into the request); `text`; `effort`, `thinking()`; `preserve_thinking`; `tool_choice`, `forced_tool`; `cached_bytes`. Reuse one `Prompt` per connection: its scratch makes later encodes allocation-free. |
| `Encoder::forced_opening(name)` | For `tool_choice` required (one tool) or named: `"\n<tool_call>\n<function=NAME>\n"`, which the server feeds to the model and to the parser (`encode_with_special`). An empty name gives `"\n<tool_call>\n<function"`. The first newline is the one the model and the template write between `</think>` and a call: without it the next turn's prompt would leave the cached ids there. |
| `cache_stats()`, `clear_cache()` | The segment cache: hits, misses, entries, bytes, evictions. |

What changed against the Qwen4 version, for the server:

- A **segment** is now either one added token (`special`: `<|im_start|>`, `<think>`, `<tool_call>`, ...) or the
  text between two added tokens. Every id of a text segment is that text tokenized alone with `encode`.
- The **first turn** is the system turn the template always writes. Its `message` is 0 when the first message is a
  system message (that turn holds its text and the tools); otherwise it is `kServerTurn`.
- **Tool results** are one turn each. Consecutive results share one `<|im_start|>tool` header, which belongs to the
  first result's turn; the later ones start at their `<tool_response>`.
- **Images and video** are refused (400, "this model reads text only: image and video content is not supported").
  `Prompt::media` is always empty, and `media.h` (`expand_media`) is kept only so the server builds: with no media it
  returns at once.
- **Thinking levels:** Cascade-3 knows only on and off. `Effort::low`, `high` and `xhigh` give the same prompt;
  `Prompt::effort` still records what was asked for.
- **New template switches:** `chat_template_kwargs.truncate_history_thinking` and `render_tool_as_user` are read.
  `preserve_thinking == false` now means "truncate".
- An empty `messages` list is refused (the template reads `messages[0]`).

`src/chat/call_names.h` (GitHub issue #16; the engine side is `src/nh/engine/constraint.h`):

| What | Meaning |
|---|---|
| `TokenIndex(tok)` | The base tokens (ids from `special_count()` up: Cascade-3's added tokens come first and are left out) sorted by their bytes, so every set of tokens that begin with the same bytes is one range (`narrow`). One per server, built on first use (30 ms), read-only after. |
| `CallNames::build(index, names)` | The automaton for `"=" + name + ">"` over token ids: per state the allowed ids (ascending) and the state each leads to (`next`: >= 0, `kDone` when the text has reached a name's `">"`, `kDead` outside the names). A token is allowed when its bytes stay on the way to some name, or reach a name's `">"` and go on with anything (`">\n"` is one token). Empty names, names with `>` or a line break (the parser could not read them back) and repeats are left out; false when none is left. At most `kMaxIds` (2,048, the head's candidate list) ids per state: a state with more keeps the tokens inside the names first, then those ending at `">"`, then the shortest running past it. |
| `allowed(state)`, `next(state, id)`, `states()`, `names()`, `largest()` | State 0 is the text right after the opening. `next` is a binary search in the state's ids. |

`src/chat/parser.h`:

| What | Meaning |
|---|---|
| `Parser(tok)`, `reset(thinking, tools, unknown, think_calls)` | One per generation, reused. `thinking`: the prompt ends in an open `<think>` (`Prompt::thinking()`). `tools`: `Prompt::tools`; their schemas decide which values stay text. `unknown` (default `Unknown::call`): what a call to a name outside `tools` becomes. `think_calls` (default true): false keeps a `<tool_call>` in the thinking as thinking text (`tool_choice` required or named). |
| `push(id, events)` | `events` is cleared and gets what the token produced; the views stay valid until the next call. Returns true when the token ended the reply (`<\|im_end\|>` 11, `</s>` 2). |
| `finish(reason, events)` | The reply ends without an end token (`EndReason::length`, `cancelled`): flushes held bytes, closes an open call, sends `end`. |
| `Event` | `reasoning` / `content` (text), `tool_start` (text = name), `tool_args` (a piece of compact JSON), `tool_end` (text = the arguments as `json.dumps`; `raw` = the call as written: `"<tool_call>"`, the body and `"</tool_call>"` when it came; `complete` false for a call cut off), `end` (`reason`). `call` is the call's index. |
| `finish_reason()` | `"tool_calls"`, `"length"` or `"stop"` (rule below). Also `ended()`, `in_thinking()`, `calls_complete()`, `call_cut()`. |

### Usage

```cpp
#include "src/chat/chat.h"
#include "src/chat/parser.h"

fp4::chat::Encoder encoder(tok);                     // once; tok is the loaded fp4::text::Tokenizer
fp4::chat::Prompt prompt;                            // per connection, reused
std::string error;
if (!encoder.encode(doc.root(), prompt, &error)) return http_400(error);
std::vector<fp4::text::TokenId> start = prompt.ids;
if (!prompt.forced_tool.empty())                     // tool_choice made the call: start it for the model
    tok.encode_with_special(fp4::chat::Encoder::forced_opening(prompt.forced_tool), start);

fp4::chat::Parser parser(tok);                       // per slot, reused
parser.reset(prompt.thinking(), prompt.tools);
std::vector<fp4::chat::Event> events;
for (fp4::text::TokenId id : opening_and_generated) {    // the opening's ids first, then the model's
    const bool over = parser.push(id, events);
    for (const fp4::chat::Event& e : events) send(e);    // reasoning_content / content / tool_calls deltas
    if (over) break;
}
if (!parser.ended()) { parser.finish(fp4::chat::EndReason::length, events); for (auto& e : events) send(e); }
finish(parser.finish_reason());
```

## Design in ten lines

1. Reading the request turns every message into plain strings in reused vectors: its content, its thinking, and
   each earlier call printed as the template prints it. Client text is not copied, except text that has to be built
   (joined parts, calls, values printed as JSON); that goes into an arena of stable blocks.
2. Rendering writes the template's output, statement by statement, into one string (`Prompt::text`). That is how
   the reference works too: it renders text, then tokenizes it.
3. Tokenizing cuts that text at every added token (`Tokenizer::find_special`, as the Hugging Face tokenizer cuts
   it). Each added token is one id; each text between two of them is tokenized whole. The reference's pre-split
   never joins across an added token, so these pieces do not depend on each other.
4. Texts of 256 bytes or more go through a cache keyed by a 64-bit hash of their bytes. A hit compares the stored
   bytes, so a collision costs a tokenization, never a wrong id.
5. The cache is an LRU list under one mutex with a byte budget; one entry may use at most a quarter of it. A resent
   2 MB conversation is encoded in 1.5-2.0 ms instead of 18-19 ms.
6. The parser reads control tokens by id; their text written as ordinary tokens stays text. A token that ends a
   character the previous token began is joined first (`Utf8Stream`); a control token flushes a cut character as
   U+FFFD.
7. Inside a call the body is kept as text and scanned incrementally: every search keeps its cursor between tokens
   (the end of a value, quoted calls, `</function>`), so a reply of any length costs time linear in its bytes.
8. A string value streams as it arrives; held back are only a final `\n` and the end that could still become
   `</parameter>`. Other values are sent whole when they end.
9. The thinking's code state (fences, indented blocks, backtick spans) is kept in counters per line, so the rule
   "a call in the thinking opens only at the start of a line outside code" costs one pass.
10. Hostile input: no recursion beyond fixed depths (schemas 8 union levels, 32 `$ref` hops, JSON equality 300),
    tool schemas indexed by hash and built once per reply, merged enums bounded; every scan bounded by the input.

## How it works

The rules below are what the code does. "Python whitespace" is `str.isspace()`: ASCII `\t\n\v\f\r`, space,
`\x1c`-`\x1f`, `\x85`, `\xa0`, U+1680, U+2000-U+200A, U+2028, U+2029, U+202F, U+205F, U+3000. `strip` is Python's
`str.strip()` with that set; the template's `trim` is `str(x).strip()`.

### 1. Reading the request

The template takes plain strings, and a request becomes those strings by the rules in this section. These rules are
our convention, not the reference's; `tests/chat/gen_cases.py` holds a Python copy of them. The rendering and the
tokens are the reference's.

**Thinking.** The template knows only `enable_thinking`. A client's words are read as in Nibbler (Basalt's levels),
in this order, and any "off" wins:

1. `reasoning_budget` (llama.cpp): a whole number, else 400. 0 = off; negative = max; <= 2048 low; <= 8192 medium;
   larger high.
2. A word: `reasoning_effort` if truthy, else `reasoning.effort` (Responses style). Empty or null: nothing. `false`:
   off. Strings are stripped and lower-cased: `none off disabled false no_think` = off, `minimal`, `low`, `medium`,
   `high`, `xhigh max maximum` = max. Anything else (also a number or `true`) is a 400: "unknown reasoning effort
   ...: use none, low, medium, high or max".
3. `reasoning.enabled == false` or a top-level `enable_thinking == false`: off.
4. `chat_template_kwargs` (an object or null, else 400): `reasoning_effort` is read as in 2. `enable_thinking`
   falsy (when `thinking` is absent) or `thinking` falsy: off. `preserve_reasoning` and `preserve_thinking`: a
   boolean or null, else 400 (default true).
5. Off or minimal gives `Effort::off`, which renders `enable_thinking = false`. Every other level gives thinking on,
   and the prompt is the same for all of them (`low`, `high`, `xhigh` are kept in `Prompt::effort` only). When
   nothing is said, the encoder's default applies (`high`).

**Template switches** (in `chat_template_kwargs`, each a boolean or null, else 400):

- `truncate_history_thinking`: default `not preserve` from step 4, so it is false unless the client turned
  preservation off. `Prompt::preserve_thinking` is its negation.
- `render_tool_as_user`: default false.

**Tools.** `tools` falsy: none. Otherwise a list of objects (else 400). The function is the tool's `function` member
if it has one, else the tool itself. It needs a non-empty string `name`, and `parameters` must be an object, null or
absent (else 400). `ToolSpec.function` is that function object. The template is given the tool as sent, and it
unwraps `function` itself.

**tool_choice.**

- null, `"auto"`, `{"type": "auto"}`: automatic.
- `"none"`, `{"type": "none"}`: the tools are left out of the prompt, and the parser gets none.
- `"required"`, `{"type": "any" | "required"}`: needs a tool (400 otherwise). With exactly one tool, `forced_tool` is
  its name.
- `{"type": "function" | "tool" | "custom"}` with `function.name` or `name` (prefixed `namespace.` if given): must
  name a tool, and `forced_tool` is that name.
- Anything else: 400.

**Messages.** `messages` must be a non-empty list of objects. Roles: `system`, `developer` (= system), `user`,
`assistant`, `tool`; any other role is a 400. Content becomes one string:

- null: `""`.
- A string: as it is.
- A number or boolean: its JSON (`42`, `true`).
- An object: one part. A list: parts.
- Text parts are joined with `"\n"`, which is how vLLM hands parts to a template that wants a string. A text part is
  a bare string, or an object whose `type` is null, `text` or `input_text`; its `text` must be a string or null.
- `image_url`, `input_image`, `image`, `video_url`, `input_video` and `video` parts are a 400. Any other part (audio,
  file, ...) is dropped.

**Assistant extras.**

- Thinking: `reasoning_content` if the key is present (even null), else `reasoning`. A string is taken as it is. A
  list of strings or text parts is joined with nothing (any other item as its JSON). Any other non-null value
  becomes its JSON.
- `tool_calls`: falsy means none. Otherwise a list of objects; each call's `function` member (or the call itself)
  needs a non-empty string `name`.
- `arguments`:
  - an object: its members, in order;
  - a string that is blank: no arguments;
  - a string of strict JSON: that value (vLLM parses it before the template sees it);
  - other text: stays a string;
  - null or absent: no arguments;
  - any value that is not an object: one parameter named `arguments` (Basalt's rule).
- A call's `id` matters only for ordering tool results.

**Tool-result order (Basalt's rule).** A run of consecutive `tool` messages right after an assistant message is put
into the order of that assistant's calls, but only if the run is complete and unambiguous:

- as many results as calls;
- every call id and every `tool_call_id` a non-empty string;
- no id twice on either side;
- the same set of ids on both sides.

Otherwise the run keeps its order. Nothing else moves.

**Late system messages.** A system message after the first message stays a system turn, as the template has it.

### 2. The prompt

`render` writes what the template writes. SYSTEM is the first message's content if that message is a system
message, else `""`. "Loop messages" are the messages after it.

```
"<|im_start|>system\n" SYSTEM                                   always, even with no system message and no tools
if tools:  ["\n\n" if SYSTEM is not empty]
           "# Tools\n\nYou have access to the following functions:\n\n<tools>"   TOOL per tool   "\n</tools>"
           "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n
            <function=example_function_name>\n ... </IMPORTANT>"   (the template's fixed text, kCallFormat)
"<|im_end|>\n"
per loop message:
  user, system:  "<|im_start|>ROLE\n" content "<|im_end|>\n"
  assistant:     below
  tool:          ["<|im_start|>tool\n" ("user" with render_tool_as_user) when the loop message before it is not a
                  tool result; nothing when it is the first loop message]
                 "<tool_response>\n" content "\n</tool_response>\n"
                 ["<|im_end|>\n" when the next message is not a tool result, or this is the last message]
generation prompt:  "<|im_start|>assistant\n<think>" (thinking on) / "<|im_start|>assistant\n<think></think>" (off)
```

**TOOL**:

```
"\n<function>\n<name>" name "</name>"
["\n<description>" trim(description) "</description>"]
"\n<parameters>"
  for each member of parameters.properties (when both are objects):
    "\n<parameter>\n<name>" key "</name>"
    if the schema is an object:
      ["\n<type>" str(type) "</type>"]  ["\n<description>" trim(description) "</description>"]
      ["\n<enum>" tojson(enum) "</enum>"]  extra keys except name, type, description, enum
    "\n</parameter>"
  extra keys of parameters except type, properties, required
  ["\n<required>" tojson(required) "</required>"]
"\n</parameters>"
extra keys of the function except type, name, description, parameters
"\n</function>"
```

An extra key is `"\n<KEY>" VALUE "</KEY>"`, where VALUE is `tojson` for an object or a list and `str()` for
anything else.

**An assistant message.**

```
CONTENT = "<think>" strip(thinking) "</think>" strip(content)   when strip(thinking) is not empty
        = content                                               when content holds "<think>" or "</think>"
        = "<think></think>" content                             otherwise
with calls:     "<|im_start|>assistant\n" strip(CONTENT) "\n" CALL per call "<|im_end|>\n"
without calls:  "<|im_start|>assistant\n" strip(CONTENT) "<|im_end|>\n"
CALL = "<tool_call>\n<function=" NAME ">\n"
       per argument: "<parameter=" KEY ">\n" VALUE "\n</parameter>\n"
       "</function>\n</tool_call>\n"
```

**Truncated thinking.** With `truncate_history_thinking`, an assistant message that comes before the last user
message loses its thinking:

- With calls: CONTENT is cut to the text after its last `</think>` (or, with only `<think>`, to the text before the
  first `<think>`), and the message is written as `"<think></think>" strip(that) "\n"`.
- Without calls, when CONTENT holds both tags: `"<think></think>" rstrip(text after the last "</think>")`.
- Otherwise: `strip(CONTENT)`.

With no user message, nothing is truncated. By default (`truncate_history_thinking` false) earlier thinking stays in
the prompt as `<think>...</think>`, and an earlier answer without thinking is written as `<think></think>answer`.

**Python's printing**, which the template uses through `|string`, `~` and `trim`:

- `tojson` is `json.dumps(x, ensure_ascii=False)`: separators `", "` and `": "`, members in the order sent.
- `str()`: `None`, `True`, `False`; numbers as JSON prints them (the same text as Python's `str()` of an int or a
  finite float; strict JSON has no inf or NaN); a string as it is; a list or dict as its `repr()`.
- `repr()` of a string uses single quotes unless the text holds `'` and no `"`. It escapes `\\`, the quote, `\t`,
  `\n`, `\r` and the other controls as `\xNN`, and every character `str.isprintable()` rejects as `\xNN`, `\uNNNN` or
  `\UNNNNNNNN`.
- The non-printable code points above U+007F are the 712 ranges of `printable.inc`, written by `gen_printable.py`
  from Python 3.13 (Unicode 15.1).

A string argument value or description is printed as it is. A boolean argument becomes `True`, a null `None`, a
number `1.5`. A list or object argument becomes JSON.

**Added tokens in client text.** The Hugging Face tokenizer recognises every added token anywhere in the text,
special or not, client text included. A user message or a tool result holding `<|im_end|>`, `</think>` or
`<tool_response>` therefore gets those control tokens, exactly as with the reference. Text a tool read from a file or
a web page can close a turn this way. The ids must match the reference's, so this is reproduced and not escaped
(open points).

**Segments and turns.** The text is cut at every added token (leftmost first, as `find_special` finds them). Each
added token is a special segment of one id. Each run of text between two added tokens is one segment, tokenized
alone. Empty runs are left out, and the segments cover the prompt in order.

Every turn starts with an added token: `<|im_start|>`, or `<tool_response>` for a result that shares the previous
result's header or opens the loop. Turn k runs from its first token to the next turn's first token; the last turn
runs to the end of the prompt.

### 3. Reading the reply

**Tokens.**

- `</think>` (13), `<tool_call>` (14) and `</tool_call>` (15) act by id.
- `<|im_end|>` (11) and `</s>` (2) end the reply (`end`, reason stop). These are `generation_config`'s end tokens.
  Tokens after the end are ignored.
- `<think>` (12) is text, and so is every other added token (`<|im_start|>`, `<tool_response>`, `[INST]`,
  `<SPECIAL_n>`, ...).
- Any other token is its bytes, joined into whole UTF-8 characters. A control token flushes an unfinished character
  as U+FFFD.

**States.** The reply starts in the thinking if the prompt ended in an open `<think>`, else in the answer.

- **Thinking.** Text is `reasoning`, and `</think>` ends it. `</tool_call>` is text. `<tool_call>` opens a call only
  under two conditions:
  - the current line holds only white space so far and is not code (below);
  - the text after it, left-stripped, starts with `<function=`. Until that is known nothing is sent; if it does not,
    `<tool_call>` and the held text are reasoning.

  A call opened in the thinking ends the thinking early: text after the call stays `reasoning` up to `</think>`.

  No call opens in the thinking (`<tool_call>` is reasoning) when `reset`'s `think_calls` is false, because the request
  forces its call after the thinking, nor with no tools and `Unknown::text`, because no call could be valid. A call opened
  there that turns out to be none (invalid, below, or `</think>` before its name's `>`) is reasoning too, and the reply is
  back in the thinking as if the tag had opened nothing. Until the name is decided `in_thinking()` stays true, so the
  server's thinking budget and `reasoning_tokens` never take such a body for the answer.
- **Answer.** Text is `content`. `</think>` and `</tool_call>` are text, and `<tool_call>` opens a call.
- **Newlines before a call.** The template writes the stripped answer, then `"\n"`, then the calls. So `\n`
  characters at the end of the answer so far are held:
  - dropped if `<tool_call>` comes next;
  - given back, in front of the `"<tool_call>"` text, if that call turns out invalid;
  - sent with the next text or tag otherwise, and at the end of the reply.

  For example, `"Let me look.\n\n"` + a call gives the content `"Let me look."`.
- **After a call**, `\n` characters at the start of the following text are dropped. After a call that became text they
  are text too.

**Code in the thinking** (Basalt's CodeTracker, per line):

- **Fences.** A line whose first non-white run is 3 or more backticks or tildes opens a fence, unless a run of 3 of
  that character follows later text on the line. A fence closes on a line that starts with a run of the fence
  character at least as long, with only white space after it.
- **Indented code.** A line starting with a tab or 4 spaces is code when the line before was blank or was itself
  such code.
- **Backtick spans.** An odd number of backtick runs so far on the line opens an inline span. If earlier lines of the
  paragraph left an odd number open and the last of them ended in a backtick, the span stays open on this line until
  another run closes it. A blank line ends the paragraph.

**The call body** (the text between `<tool_call>` and `</tool_call>`):

1. Left-stripped, it must start with `<function=`; the name runs to the first `>`. Otherwise (or if the body ends
   first) the call is invalid: `"<tool_call>"`, the body and `"</tool_call>"` are sent as text (content, or
   reasoning after a call in the thinking), as soon as that is known. `reset`'s `Unknown` (the server's choice,
   src/server/README.md "Tool calls") makes a name outside the request's tools invalid too: `text` every such name,
   `name_like` one that is no function name (`tool_name_like`: letters, digits, `_`, `-`, `.`, 1 to 128 bytes), `call`
   (the default) none.
2. Between parameters:
   - white space is skipped;
   - `<parameter=NAME>` opens a parameter;
   - `</function>` ends the arguments;
   - other text is skipped up to the next of those two tags;
   - the end of the body ends the arguments, also inside a tag that never closes (`<parameter=x` at the end).
3. A value starts after the `>` and one `\n` if there is one. It ends at the first `</parameter>` that meets both
   conditions below:
   - It is followed, after white space, by the end of the body, `</function>`, or `<parameter=OTHER>`. If the
     parameter is text or not declared, OTHER must differ (stripped) from this name; the same name again is text
     inside the value. Text after the tag means the tag is part of the value.
   - It is not inside a quoted call. Each `<function=X>` inside the value (X without `<`, `>` or white space) opens
     one when white space and then `<parameter=` or `</function>` follow it; each `</function>` closes one. The tag
     counts only if the openings before it do not outnumber the closings.

   If no tag meets both, the first one that met only the first is used. If there is none either, the value runs to
   the stripped end of the body. One `\n` before the end is removed.
4. What a value is depends on the tool's schema for that parameter (`schema.cpp`, Basalt's `_text_kinds` and
   `_tool_properties`). The parameter is text if its schema is an all-string non-empty enum, `type: "string"`, a type
   list with `"string"`, or a single `anyOf` / `oneOf` / one-branch `allOf` of plain string or null types.
   Parameters given only as `oneOf`/`anyOf` object variants (local `$ref` followed) are merged across the variants as
   Basalt merges them.
   - Text, not nullable: the value as a string.
   - Text and nullable: `null` if the stripped value is `null` or `None`, else the string.
   - Otherwise (not text, not declared, or an unknown tool): JSON if it parses (strict JSON, no `NaN`). Failing that,
     Python's `True`, `False` and `None` become `true`, `false` and `null`: the template prints earlier calls'
     scalars with `str()`, so the model sees them spelled that way in the history. Anything else is the string.
5. Final arguments (`tool_end`): `{"k": v, ...}` as `json.dumps(ensure_ascii=False)` prints it. A repeated parameter
   keeps its first place and takes the last value.

**Streaming a call.** `tool_start` (the name) is sent when the `>` after the name arrives. Then come `tool_args`
pieces that join to compact JSON:

- `{` first.
- Per parameter `"key":`, with a leading `,` after the first; keys are escaped ASCII-only.
- A text parameter that is not nullable: `"`, the value escaped ASCII-only as it arrives, `"`.
- Any other value whole when it ends (spaced `json.dumps`).
- `}` last.

These are the piece rules of Nibbler's Qwen4 parser, whose streams matched Basalt's. Joined and read as JSON, the
pieces equal the final arguments; a repeated key appears twice, and JSON readers keep the last.

**The end.** At an end token or `finish()`, held bytes and held newlines are flushed. Then:

- A call still open whose arguments were complete (`</function>` seen, only `</tool_call>` missing) is a complete
  call.
- A call cut earlier ends with `tool_end`, `complete = false`, its arguments as far as they were read, and `raw` =
  `"<tool_call>"` + body. (A complete call's `raw` ends with `"</tool_call>"` when that came.)
- An open call with no name yet is text.

`finish_reason` is `"length"` for the token cap, and `"tool_calls"` when an end token came after at least one call and
every call is complete. Otherwise it is `"stop"`.

### 4. Where the reference leaves a gap, and what was chosen

"Template" is `chat_template.jinja` as transformers renders it, given the request's values as they are.

| Point | Template with the raw value | Here |
|---|---|---|
| Content that is a list of parts | user: the Python list's `repr`; system, tool: the list printed raw; assistant: no `<think></think>` added | text parts joined with `"\n"` (vLLM's way) |
| Null content | user, tool: `None`; system: an error (`str + None`) | `""` |
| Number or boolean content | user: `str()` (`True`, `1.5`) | its JSON (`true`, `1.5`) |
| Image and video parts | - (text model) | 400 |
| `reasoning` instead of `reasoning_content`; non-string thinking | ignored | read (vLLM's newer name; lists joined, others as JSON) |
| `arguments` as JSON text | an error (`\|items` on a string); vLLM parses it first | parsed (strict JSON) |
| `arguments` not an object | an error | `{"arguments": value}` (Basalt) |
| Tool-result order | as sent | Basalt's reorder of complete, unambiguous runs |
| Late system messages | system turn | system turn |
| Empty `messages` | an error (`messages[0]`) | 400 |
| Effort levels | only `enable_thinking` | low / high / xhigh: thinking on, same prompt |
| Added-token text in client text | control tokens | control tokens (the same ids) |
| A tool result as the first loop message | no `<\|im_start\|>tool` header | the same |

## Measurements

`chat_tests` on this machine (i7-13800H, MSVC x64 `/arch:AVX2`, Release). The speed runs are pinned to one P-core,
and other agents' builds were busy on the machine (CPU 18-59 % busy, 2026-12-22):

| What | Result |
|---|---|
| A 2.0 MB agent conversation (6,314 segments, 555,665 tokens): JSON parse | 0.63 to 1.37 ms |
| Tokenizing its text segments alone (the floor) | 18.0 to 31.2 ms (31 ms in the busiest run) |
| `encode` without the cache | within 0.02 to 2.5 ms of the floor, the run-to-run noise |
| `encode` with every long segment cached (the same conversation resent) | 1.49 to 2.00 ms |
| The conversation resent with one more message | 1.71 to 2.15 ms |
| Cache memory for it | 552 entries, 2.4 MB (text and ids) |
| Parser, answer text / thinking (code tracked) / a call's string value | 27-29 / 19-21 / 27-31 M tokens per second |
| Parser, hostile call values (`</parameter>` followed by text, quoted calls never closed, cut tags, one long line), 120 K to 960 K tokens | 17 to 45 ns per token; 4x the size took 4 to 8x the time on the busy machine (the check allows the time per token to grow up to 2.5x) |
| Parser, 28.9 MB of hostile tool schemas, 2,000 calls naming them | 362 to 677 ms (each schema built once per reply) |

The cached encode costs about 1.5 ms where the Qwen4 version took 0.34 ms (on the N1X). This version renders the
whole text and scans it for added tokens every time, instead of copying ids of fixed parts tokenized once. It still
saves 90 % of the uncached time.

## Tests

`build\textchat\bin\chat_tests.exe [model dir] [cases] [parser] [speed] [names]` takes 1.9-3.7 s. The model dir defaults to
`NIBBLER_MODEL_DIR`, else `%USERPROFILE%/models/cascade3-nvfp4`; only `tokenizer.json` is read from it.

- **cases** (`tests/chat/cases.json`, 3.9 MB, written in about 23 s by `python -I tests/chat/gen_cases.py`):
  - Each request is rendered by the checkpoint's `chat_template.jinja` in jinja2's `ImmutableSandboxedEnvironment`,
    set up the way transformers sets it up, and tokenized by the `tokenizers` library. The request is first turned
    into the template's input by the Python copy of section 1.
  - 54 hand-made requests, one or more per branch of the template:
    - system + user, user only, an empty or lone system message, a developer message;
    - multi-turn with `reasoning_content`, with `<think>` in content, with only one of the tags, white-space
      thinking;
    - `enable_thinking` false (three spellings), effort words with no effect;
    - tools with and without a system message, every schema shape (extra keys, enums, type lists, `None`
      descriptions, non-object schemas);
    - one call, several calls with every JSON type, every argument form, calls without the `function` wrapper;
    - one and several tool responses, tool responses as user turns, a tool response opening the conversation, null
      and list content;
    - `truncate_history_thinking` with every content form, `preserve_thinking` false, truncation with no user
      message;
    - late system messages, content parts, number and boolean content, added-token text in client text, the
      `tool_choice` forms, the `reasoning` field and non-string thinking, Unicode everywhere;
    - no generation prompt.
  - 400 random conversations.
  - 107 tool-order cases with their expected order, each with truncation on and off.
  - 27 invalid requests that must be refused.

  Checked for each request:
  - The text and every id equal the reference's (668 prompts, 305,710 tokens).
  - The segments cover the prompt, special segments are one added token, and each text segment's ids are its text
    tokenized alone.
  - The turns cover the prompt and start where the rules say.
  - A second encode from the cache gives the same ids.

  Then 8 threads share one encoder with a 64 KB cache (constant eviction) and must reproduce every prompt (5,325
  prompts).
- **parser**:
  - 300 round trips: an assistant turn with thinking, answer and up to 3 calls, rendered by the encoder and fed back.
    The content must come back as the template's `strip` leaves it.
  - The same replies fed byte by byte, and with each token cut in two at every byte (7,094 feeds).
  - 76 hand-made replies, each also byte by byte:
    - the newline rules around calls;
    - three calls in a row;
    - Python literals, and nullable `null` / `None`;
    - unterminated calls at an end token and at the cap, a call cut before its name, a tag cut at the cap;
    - missing `</function>`, garbage bodies, names that never close;
    - values by schema, repeated parameters, unknown tools;
    - `</parameter>` inside values, quoted calls;
    - calls in the thinking at line start, mid-line and in a fence;
    - unknown names under each `Unknown`, and calls in the thinking that turn out to be none;
    - `</s>` inside a call and as the end, other added tokens as text, cut characters.
  - String-value hold-back and a forced call.
  - 4,000 random token streams (tag pieces, control tokens, any id), checked for invariants:
    - the final arguments are a JSON object printed as `json.dumps` prints it;
    - the streamed pieces read as the same JSON;
    - the output is valid UTF-8;
    - feeding byte by byte reads the same.
- **speed**: the table above, with checks that hostile inputs stay linear and that encoding costs under 10 ms beyond
  tokenizing.
- **names** (`call_names_tests.cpp`, upstream's, ported to Cascade-3's vocabulary 2026-12-23, 76 checks): six tool
  names (`zq_lookup_city_weather`, `xx_fetch`, `read_file`, `read`, `run_command`, `größe_ä`) plus three left out
  (one with `>`, an empty one, a repeat). In every state every base token is checked against a plain rule (its bytes
  on the way to a name, or ending a name's `">"`): allowed exactly when the rule says so, with the state it gives;
  added tokens never. Each name as the tokenizer spells it walks to `kDone`; 4,000 random walks through allowed ids
  all end in an offered name and reach every name; `"=read"` goes on with `">"` and `"_"`; `"=write_file"`,
  `<|im_end|>` and `</s>` are refused. 61 states, 625 allowed ids, the largest state 82, state 0 allows 4. Build: 6
  names 0.14 ms; 128 long names 0.4 ms, 194 states, the largest 86 ids. The engine applies the
  constraint (`RequestSpec::call_names`) since 2026-12-25: src/nh/engine/constraint.h.

Results (2026-12-25): 15,488 checks, 0 failed. The cases are 668/668 exact
and 27/27 refused, and all 596 calls that follow `</think>` in the reference's prompts begin with the text
`forced_opening` writes. The parser passes 300/300 round trips, 7,094/7,094 split feeds, 76/76 hand-made replies,
27/27 unknown names and calls in the thinking, and 4,000/4,000 random streams; names 76/76.

## Open points

- **Few real Cascade-3 replies.** The parser's rules come from the template's call syntax and Nibbler's Qwen4
  parser, checked by round trips, hand-made replies and random streams. Seen on the real model (2026-12-25): a call after
  thinking is `"\n<tool_call>\n<function=..."`, as the template prints it, and is read right. Without thinking the model
  sometimes leaves `<tool_call>` out and starts with `<function=NAME>`; that stays text. Python literals and calls in the
  thinking were not seen yet.
- **Our own request rules.** The rendering and the ids are checked against an independent reference (jinja2 and the
  `tokenizers` library). The request-to-template rules of section 1 are not: they are ours, written twice (C++ and
  Python) by the same author. This covers joined parts, null and number content, argument wrapping, strict JSON for
  argument strings, the tool-result reorder and the effort words.
- **Added tokens in client text** become control tokens, as with the reference. A tool result that holds
  `<|im_end|>` or `</think>` can close a turn early. Escaping them would make the ids differ from the reference's;
  whether to do it is the server's decision.
- **Python 3.13's printable table.** `repr()` follows it. A reference run with another Python version could escape
  a few newer characters differently, and only inside printed lists and dicts (`type` lists, non-string
  descriptions).
- **Not implemented.** Basalt's `stable_tool_order` (state across requests, for prefix reuse) belongs to the server.
  Document content parts are dropped.
- **Tokens around a forced call.** The opening for "any tool" ends at `"<function"`, so the model writes
  `"=name>"`. In Cascade-3's vocabulary `"="` merges with some name starts (`=get`) but not with others (`=`,
  `read`). Qwen4's call guard finding (a prompt ending in a lone `=` pushes the model to other tools) has not been
  re-measured for this model.
