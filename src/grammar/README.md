# src/grammar - structured output (docs/LEVERS.md 45)

`response_format` (`json_object`, `json_schema`), the Responses API's `text.format`, strict tools and forced tool
calls: the server writes a grammar for what the answer may be, compiles it once, and the engine masks every row it
writes to the ids that keep the text inside the grammar. Requests without one run exactly as before (same bits, no
extra work per round).

**In the Cascade fork** the component is upstream's, moved to Cascade-3's vocabulary (2026-12-25): 131,072 ids whose first
1,000 are the added tokens, so text matches the ids from 1000 on (upstream: added tokens after the base tokens). The
tags are `<|im_end|>` 11, `<tool_call>` 14, `</tool_call>` 15; the call format is the same XML form as Qwen4's. The GPU's
sampler knows no grammar there: the engine takes the model's choice, and one the State refuses is drawn again on the CPU
from the same logits among `fill`'s ids; drafts are cut at the first id the State refuses (src/nh/engine/README.md). So
"the engine masks a row" below reads "the engine draws again when it has to". The measured tables below are upstream's, on
Qwen4's 248,320 ids; this vocabulary's numbers stand under "Tests".

## The parts

| File | What | Built by |
|---|---|---|
| `constraint.h` | `Program` (compiled, shared) and `State` (per request: `accept`, `rollback`, `fill`, `done`), the engine's view | contract |
| `gbnf.h` / `gbnf.cpp` + own files | GBNF text -> `Program` over the model's ids: the fast matcher and its masks | grammar engine |
| `json_schema.h` / `json_schema.cpp` + own files | JSON schema -> GBNF rules; any JSON; whole response_format grammars | schema compiler |
| `tool_calls.h` / `tool_calls.cpp` | tools -> GBNF rules in the model's call format; tool_choice grammars | tool grammar |
| `src/server/engine_api.h` `GrammarSpec` | a request's grammar and when it starts | contract |
| `src/server/structured.h` | the request's fields, which grammar it gets, the grammar text by its inputs and the Program by its text (both cached, one compile per text at a time), the refusals (src/server/README.md "Structured output") | server |

The engine (src/engine, src/kern/head) masks rows: short allowed lists through the stage-2 head's listed-ids path
(the one issue #16's tool-name mask uses), long ones through a bitmask. The server (src/server) reads the request
fields, builds and caches the grammar, and fills `GrammarSpec`.

## The GBNF dialect

The text the compilers write and `compile_gbnf` reads. It is llama.cpp's GBNF format (its `grammars/README.md`
describes it) plus token terminals and state loops:

- `name ::= expression` defines a rule; names are `[a-zA-Z0-9_-]+`; `root` is where matching starts. A rule may span
  lines; a new rule starts at a line `name ::=`. `#` starts a comment to the end of the line.
- Expressions: sequences by juxtaposition, alternatives with `|`, grouping `( ... )`, repetition `?`, `*`, `+`,
  `{m}`, `{m,}`, `{m,n}`.
- `"..."`: literal text as UTF-8 bytes; escapes `\n \r \t \\ \" \[ \] \- \^ \xHH \uHHHH \UHHHHHHHH`. `\xHH`,
  `\uHHHH` and `\UHHHHHHHH` are code points, written as their UTF-8 bytes: `\xE9` is the two bytes C3 A9, the same as
  `\u00E9`, never the single byte E9 (llama.cpp reads it the same way). There is no way to write a byte that is not
  part of a whole UTF-8 character. A surrogate (U+D800 to U+DFFF) in a string is an error.
- `[...]`: one Unicode character (all the bytes of its UTF-8 form) in the set; ranges `a-z`, the same escapes (`\]`,
  `\-` and `\^` for those characters themselves), `[^...]` for the complement (any valid UTF-8 character not listed).
  Surrogates are taken out of ranges. `.`: any valid UTF-8 character.
- `<[ID]>`: exactly the token with id ID (a special token; here ids below 1000: `<|im_end|>` 11, `<tool_call>` 14,
  `</tool_call>` 15). Text terminals match the bytes of base tokens (ids from 1000 on) only; a special token is
  never matched by text.
- No left recursion (`a ::= a "x"` is an error); right recursion and nesting are fine (JSON's arrays and objects).
- State loops (ours; the tool-call guard writes them, "Tool calls"): `@{m,n} s` (also `@{m}`, `@{m,}`) runs m..n
  *rounds* through *state rules*, starting in rule `s`. A state rule's alternatives are rounds, `text @t` (read the
  text, count a round, go on in state rule `t`), and ways out: any alternative without a marker, the text after the
  last round, allowed once m rounds are done (`""` for none). The matcher counts the rounds whatever the number of
  states, as it counts `x{m,n}`, the state loop of one state with the round `x @s` and the way out `""`. A state rule
  is reached through `@` only (never called by name, never `root`); a marker stands only last in a state rule's
  alternative; every state a loop can reach has a round, none of which may read nothing, and a way out that can
  match, so no count within the bounds can strand a text (errors name the state rule).

A token is allowed when its bytes, appended to the text so far, keep the text a prefix of some sentence of the
grammar; a token may run across terminals and rules. A grammar's root ends with the token after which the engine stops
masking: `<|im_end|>` for an answer, `</tool_call>` for one call's body.

## The engine (`gbnf.cpp`, `gbnf_*.cpp`)

`compile_gbnf` runs four steps; a `State` then walks the result.

1. **Parse** (`gbnf_parse`): recursive descent to a syntax tree. Errors carry line and column: undefined rule, rule
   defined twice, no `root`, unterminated string or class, unbalanced parentheses, unknown escape, bad bounds
   (`{m,n}` up to 100,000), `<[ID]>` outside the special ids, `@` without a name.
2. **Automaton** (`gbnf_fsm`): one byte-level automaton per rule, with edges that call rules (push), edges for special
   tokens and final nodes (pop). Classes become UTF-8 byte-range sequences, so a class always matches whole
   characters, while a token may end or start in the middle of one. Checks: left recursion (a rule that reaches
   itself before reading a byte, also through rules that can match nothing; the error names the path) and rules that
   match no text. Rules that do not recurse are inlined into their callers when used once, or when they are narrow
   and small (up to 256 NFA states). A *broad* rule (a loop over a class of 16 or more characters, such as a JSON
   string) used more than once stays a rule, so its masks are computed once and not at every place it is used. So
   does a rule used more than once whose every use sits at the end of its caller (where the caller only ends after
   it), and one that is itself such a chain: copying those copies whole lattices, such as the call guard's (below).
   A call whose return only ends the caller is a *tail call*: it takes the caller's frame instead of pushing one, so
   mutual right recursion (`a ::= "x" b`, `b ::= "y" a?`) keeps a flat stack, as a rule's call to itself at its end
   always did. **Counted repetitions** `x{m,n}` with n of 8 or more (or `x{m,}` with m of 8 or more), where x
   cannot match nothing, become a loop: x is built once as a rule of its own, and the stack frame that calls it holds
   the count. So `[^"\\]{0,1000}` is 14 nodes, not 8,004, and `("a"{1000}){1000}` compiles. Shorter repetitions
   are copied out. A **state loop** (any bounds) is the same loop with a *slot* per state rule it can reach: each
   distinct round (its text and the slot after it) is a body rule of its own, a frame holds the slot the running round
   leads to and the rounds done, and each slot has its own way out in the caller; every slot must be able to go on
   and to end. Subset construction makes each rule deterministic; nodes from which the rule cannot end are trimmed,
   so every stack the matcher keeps is a viable prefix. The next-node table holds 1 + the node in 16 bits (half the
   bytes of 32, the largest table of a Program). Limits: 256K NFA states, 65,534 nodes and loop counts up to 2^30 over
   all slots ("grammar too large"), 100M units of automaton work ("grammar too expensive").
3. **Masks** (`gbnf_mask`, `gbnf_vocab`): the vocabulary as a trie (591,553 nodes, about 6 MB, built once per
   process and shared by all Programs). For every node that takes bytes, one walk of the trie from that node on an
   unknown stack sorts each base token into one of three kinds. *Allowed in every context*: it can be read to its end
   inside the node's rule, or through the rules it calls. *Stack-dependent*: it only survives by ending the rule and
   going on in some caller. These go in a short list per node. *Never allowed*: the rest. Inside a loop's body a
   token that runs past the body's end goes on into the rounds of the slot the body leads to (for a state loop, the
   next state rule's), or out through that slot's way out once the count allows:
   the walk marks such tokens by the number of further rounds they need, and those that need d rounds and nothing
   else go in an *up* list for d (allowed when the frame's count leaves d rounds). Only tokens that also depend on
   leaving the loop, or on the caller, are stack-dependent. A mask is stored as an id list, a complement list or a
   bitset, whichever is smallest; identical masks and up lists are stored once; a mask of over 1,024 ids that
   differs in at most a quarter of them from one of the 4 largest masks before it is stored as that difference. The
   walks run in parallel, with as many threads as the estimated work pays for. Where walking is costly (estimated
   over 8M trie steps), nodes that agree on every string up to 128 bytes long (the longest token) share one walk
   (Moore's partition refinement, cut off after 128 rounds). All walks together may take 2,000M units, trie steps
   and the closure steps through calls and returns ("grammar too expensive"), and the whole compile 1.5 s
   (`BuildOptions::max_ms`, checked in both steps): a grammar too costly for the engine is refused in about a second
   and a half at most, with that message (upstream: 5,000 strings each followed by other text, 0.9-1.2 s, by the work
   limit; with this vocabulary's smaller trie they compile, 1,361M units in 1.1-1.2 s, and 2,500 strings of two readings
   each, 1,900M units, are refused by the time limit). `CompileStats::timed_out` marks a refusal by the time limit alone, which a busy machine can cause: the
   server keeps other refusals by text and refuses them again at once, but compiles such a text again.
4. **State** (`gbnf_state`): the set of configurations (node, stack). Stacks are interned as shared frames, so equal
   stacks have equal ids and comparing two sets is cheap.
   - `accept` steps every configuration by the token's bytes (or by its special-token edge), then follows calls and
     returns.
   - `rollback` moves back in a ring that holds the last `kMaxRollback` + 2 sets, so it costs O(1).
   - `fill` ORs the masks of the configurations' nodes and adds the special tokens their nodes have edges for. In a
     loop's body the frame's count decides how much of the up lists joins the mask (written as the shorter of the
     sure part plus the lists, or the whole mask minus the rest). Only the stack-dependent tokens are checked
     against the real stacks, and tokens with a common prefix share those steps. The result is a list when every
     node's mask is a short list, and bits otherwise. The last 4 fills are cached by configuration set, so the fill
     after a rollback and re-accept finds its result there.

Behaviour the contract leaves open:

- `fill` in list mode leaves `bits` alone. In bit mode it writes `min(bits.size(), kMaskWords)` words.
- `rollback(n)` past what is kept rolls back what is kept.
- A `State` keeps its `Program` alive (it holds a `shared_ptr`).
- `CompileStats::bytes` counts the Program alone. The shared vocabulary trie is extra, once per process.
- `compile_gbnf` may use every hardware thread for its few milliseconds of walks. Several threads may compile at
  once.

### Measured on the engine's own grammars (2026-12-23, `gbnf_tests`, Qwen4's tokenizer)

Correctness: at every state of random walks through 11 test grammars (15,390 states on Windows, 15,359 on Linux),
the engine's mask over all 248,320 ids equals that of an independent reference matcher. The reference walks the
syntax tree and has its own UTF-8 handling. The comparison covers bit mode, list mode, a cap of 2048, `done()` and
rollbacks of 1 to 160 tokens. Grouped walks give every node the mask its own walk gives (all 11 grammars, forced).
Windows: 103,132 checks in 31 s. Linux (WSL 2, GCC 14): 103,143 checks in 26 s. 0 failed on both (2026-12-23).

| Grammar | What | Nodes | Walks | Compile, 20 threads / one thread, Windows; Linux | Program |
|---|---|---:|---:|---|---:|
| json | any JSON | 52 | 45 | 5.5 / 6.3 ms; 4.5 / 4.9 ms | 114 KB |
| schema | object schema, enum, nested arrays, recursive tree | 362 | 289 | 7.1 / 7.1 ms; 5.2 / 5.3 ms | 127 KB |
| big60 | 60-property object | 1,088 | 1,049 | 9.6 / 13.2 ms; 7.7 / 9.7 ms | 281 KB |
| tool | Qwen4 tool call with parameters | 132 | 124 | 6.3 / 10.3 ms; 6.5 / 7.8 ms | 58 KB |
| tail | right recursion everywhere | 53 | 47 | 8.2 / 10.7 ms; 6.8 / 8.2 ms | 87 KB |
| bounded | `[^"\\]{0,40}` | 26 | 23 | 26 / 27 ms; 20 / 20 ms | 280 KB |
| long1000 | `[^"\\]{0,1000}` | 14 | 11 | 27 / 27 ms; 20 / 20 ms | 278 KB |
| states | a quoted string of 2-24 characters without `</ab>` (5 tag states, a way out that needs `!`), then `@{3,}` | 66 | 51 | 62 / 144 ms; 47 / 111 ms | 1,361 KB |
| nested | `@{0,9}` with a 2-byte round inside `( ... ){1,10}`, then `@{0,200}` without `</p` | 66 | 53 | 61 / 137 ms; 46 / 110 ms | 1,249 KB |

- One run each (2026-12-23, after the state loops and the 16-bit next-node table, which took up to a third off the
  Programs: big60 424 KB before, schema 170).
  Before the counted loops (2026-12-22): schema 1,039 nodes, 11-28 ms; bounded 336 nodes, 21-39 ms (194-255 on one
  thread); long1000 8,004 nodes, 38-121 ms (425-900 on one). states and nested walk most of the vocabulary from every
  round's body, with a closure step at every byte; the thread estimate gives them 3-4 threads.
- A trie step costs 6-12 ns on one core; in bounded and long1000, 33-43 ns, as the closure steps through the loop
  (512K for 0.6M trie steps) count in.
- The first compile in a process also builds the trie: 8-35 ms.

| | Windows | Linux |
|---|---|---|
| `fill`, fresh State (no cache), json text, median / p99 | 8.4 / 10.0 us | 7.1 / 8.7 us |
| `fill`, random-walk states of 5 grammars, median / p99 / max | 1.3-7.9 / 4.8-13.3 / 45 us | 1.0-6.8 / 4.6-30 / 162 us |
| `fill` along a text (cache on), median / p99 | 0.1-0.3 / 9-18 us | 0.3-0.4 / 9-19 us |
| `accept`, median / p99 | 0.2 / 0.5-0.8 us | 0.2 / 0.7-0.9 us |
| `rollback` of 1, 8 or 160 tokens | under 0.2 us | under 0.2 us |

A cold fill in bit mode passes over the 31 KB bitmask about three times: it clears the cache entry, ORs the masks
into it and copies it out. By estimate (not profiled) that is most of its ~8 us. A fill whose nodes all have short
lists (most places in a schema, outside free strings) takes 0.2 us.

## JSON schemas (json_schema.h)

`schema_rules` writes one rule per schema node that needs one: the value's rule is the given name, helpers are
`name-*`, shared pieces (white space, any string, any value) once per name. `$ref` targets become named rules, so
recursive schemas work. Files: `json_schema.cpp` (the compiler), `schema_regex.*` (patterns, formats),
`schema_numbers.*` (digit grammars), `schema_guard.*` (constrained strings inside a tool call, "Tool calls" below),
`gbnf_writer.*` (writing GBNF text: parentheses, shared rules, a final check of the text: every rule defined, no left
recursion, some finite text), `schema_compiler.h` (the forms the tool grammar needs beyond json_schema.h).

### Keywords

| Keyword | How |
|---|---|
| `type` (a name or a list) | alternatives; without `type` the other keywords say which types (object, array, string, number), else any |
| `enum`, `const` | the listed values as literals, filtered by `type` and the string and number keywords; equal by value |
| `properties`, `required` | members in the schema's order, required ones always, optional ones may be left out (in order) |
| `additionalProperties` | `false`: only declared keys; absent, `true` or a schema: more members after the declared ones, keys none of the declared |
| `items`, `prefixItems`, `additionalItems` | the 2020-12 forms and the older list form of `items` |
| `minItems`, `maxItems` | exact (up to 1000) |
| `minLength`, `maxLength` | exact, in code points; beside `pattern` / `format` see "Patterns" |
| `pattern` | the subset below |
| `format` | the formats below |
| `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` | exact decimal bounds (also draft-04's boolean `exclusive*`) |
| `multipleOf` | integers: any rational step (`0.5` -> every integer, `1.5` -> multiples of 3) up to c x 10^k with c <= 100; numbers: an integer step, or a power of ten (`0.01`: at most 2 fraction digits) |
| `anyOf`, `oneOf` | alternatives (`oneOf` as `anyOf`: a grammar cannot count matches; branches that overlap let a value match two) |
| `allOf` | merged into one schema: types, enums, properties (each key's schemas from every member), required, items, the tightest bounds; `anyOf` inside or beside it distributed (at most 64 branches) |
| `$ref` | `#`, `#/...` JSON pointers (`~0 ~1 %XX`), into `$defs`, `definitions` or anywhere; siblings of `$ref` apply too |
| `nullable` | adds null (OpenAPI) |
| `uniqueItems` | `false` only |
| `minProperties`, `maxProperties` | only where `required` / `properties` already decide them |

Not supported (an error with strict, left out without): `not`, `if` / `then` / `else`, `dependentRequired`,
`dependentSchemas`, `dependencies`, `patternProperties`, `propertyNames`, `unevaluatedProperties`, `unevaluatedItems`,
`contains`, `minContains`, `maxContains`, `$dynamicRef`, `$recursiveRef`, `uniqueItems: true`, `$ref` to another
document or by anchor, `multipleOf` beyond the above, formats not listed below, pattern features outside the subset.
Keywords not named here (`title`, `description`, `default`, `examples`, `$schema`, `$id`, `$comment`, ...) are
annotations and ignored.

Strict (`SchemaOptions::strict`, the default) means the grammar allows exactly what the schema allows, up to the
narrowings named in this section; anything it cannot hold to is an error that names the place:
`#/properties/when/format: format "idn-email" is not supported`. Without strict the unsupported parts are left out
and the grammar is looser there. Invalid schemas are errors either way, and so are schemas that allow no value
(`"minLength": 5, "maxLength": 2`; a required property `false`) or only an infinite one, and left recursion
(`{"$ref": "#"}`, `{"anyOf": [{"$ref": "#"}, ...]}`).

### White space

Between JSON tokens: nothing, one space, or a line break and up to 40 spaces or tabs; after `{ [ , :` and before
`} ]`, never before `,` or `:`. So `json.dumps` with its default separators, compact separators and `indent=2` up to 20
levels deep all fit; long runs of white space do not (they cost tokens and could run on forever). A whole answer
(`response_format_gbnf`) has up to 4 spaces, tabs or line breaks before and after the value, then `<|im_end|>`.

### Strings

Unconstrained strings take any JSON spelling (every escape). Strings with `pattern`, `format`, lengths or as enum
values take one spelling per character: as it is, except `"` `\` and controls, which take `\"` `\\` `\b \f \n \r \t`
or `\u00XX` (either case). A `\u` escape of a surrogate is only allowed as a pair (our JSON reader refuses lone ones);
a pair is one character for lengths.

### Patterns

ECMAScript syntax, matched as JSON Schema says (anywhere in the string unless anchored) and by code points (as with
the `u` flag):

- literals; escapes `\d \D \w \W \s \S` (ECMAScript's sets: `\s` includes U+00A0, U+2028, U+FEFF, ...), `\t \n \r \v
  \f \0`, `\cX`, `\xHH`, `\uHHHH` (with a following low surrogate escape: one character), `\u{H...}`, and `\` before
  any other punctuation;
- classes `[...]`, `[^...]` with ranges and the class escapes (`\b` in a class: backspace); `.` (anything but
  `\n \r` U+2028 U+2029);
- groups `( )`, `(?: )`, `(?<name> )`; alternation `|`; quantifiers `* + ? {n} {n,} {n,m}` (lazy forms the same:
  a grammar has no preference), counts up to 100000;
- `^` and `$` at the start and end of a top-level alternative (also of a group that is a whole alternative).

Not supported: look-ahead and look-behind, back references, `\b` / `\B` word boundaries, `\p{...}`, octal escapes,
anchors inside the pattern, flags. Where `minLength` / `maxLength` stand beside a pattern or format they are kept when
the pattern already keeps them, or when every alternative is anchored at both ends and has one part of varying length
that is a repeated character class (`^[a-z0-9_]+$`, `^id-[0-9]*$`): that part's count is narrowed. Otherwise strict
refuses the schema (`format: email` with `maxLength` is one such case).

### Formats

Each format is a pattern of the subset (schema_regex.cpp), anchored:

| Format | Written as |
|---|---|
| `date` | `YYYY-MM-DD` with the month's days, February 29 in leap years only |
| `time` | `HH:MM:SS`, optional `.` and 1-9 digits, then `Z` or `+HH:MM` / `-HH:MM` (no leap second, upper case `Z`) |
| `date-time` | date `T` time |
| `duration` | ISO 8601 as RFC 3339 appendix A (`P1Y2M3DT4H5M6S`, `P3W`), numbers of 1-9 digits |
| `email` | dot-atom local part `@` hostname (no quoted local parts, no IP literals) |
| `hostname` | labels of letters, digits, `-` (not at either end), the first up to 63 characters, up to 6 more of up to 30 (at most 249 characters) |
| `ipv4` | dotted quad, 0-255, no leading zeros |
| `ipv6` | every RFC 4291 form, `::` and an embedded IPv4 tail included |
| `uuid` | 8-4-4-4-12 hex digits, either case |
| `uri`, `uri-reference` | RFC 3986 (scheme, authority with IPv6 literals, paths, query, fragment, percent escapes) |
| `json-pointer`, `relative-json-pointer` | RFC 6901 and its relative form |

Not supported: `idn-email`, `idn-hostname`, `iri`, `iri-reference`, `uri-template`, `regex` and any other name.

### Numbers

Unbounded numbers: JSON's syntax with at most 2 exponent digits (our reader refuses numbers outside the doubles;
`1e99` is fine). Unbounded integers: any length. Bounded numbers are written without an exponent; bounds are exact
decimals of any size (`0.1` is one tenth, not the nearest double), integers by digit ranges, multiples of a step by
remainder tables. `-0` is not written where there is a bound. A reader that turns numbers into doubles can see a
value within about 1e-16 of an exclusive bound as equal to it (17 or more significant digits).

### Limits

`minLength` above 10000 and `minItems` above 1000 are refused with strict; larger `maxLength` / `maxItems` are not
counted (no upper limit), so counted repetitions in the text go up to `{0,10000}` and `{0,999}` (pattern counts up to
100000). Duplicate keys among additional members are not prevented (our reader keeps the last). Schema nesting while
compiling: 200. Unanchored patterns (`"pattern": "api"`) and overlapping `anyOf` branches make ambiguous grammars:
the text allows several derivations, which the matcher has to carry along.

## Tool calls (tool_calls.h)

The body after `<tool_call>` (the engine starts the grammar right after it):

```
\n<function=NAME>\n
<parameter=KEY>\nVALUE\n</parameter>\n      one block per argument
</function>\n<[15]>
```

- NAME is one of the offered tools (the reply parser takes the last of a name; names with `>` cannot be written:
  an error for a strict tool, left out otherwise).
- A strict tool's arguments: its `properties` in schema order, required ones always, optional ones may be left out,
  no other keys (also when `additionalProperties` would allow them). A parameter whose schema src/chat `schema.h`
  `text_kinds` calls text is written raw (no quotes, no escapes) and must be one of the strings the schema allows
  (enum values as they are, patterns, formats, lengths), or `null` where null is a type; any other parameter is the
  JSON its schema allows (the rules above, with the white space above). Supported on the parameter object: `type:
  object`, `properties`, `required`, `additionalProperties`, `$defs` / `definitions`; `anyOf`, `oneOf`, `allOf`, `$ref`,
  `not`, `if`, `enum`, `const`, `minProperties`, `maxProperties`, `patternProperties`, `propertyNames`,
  `dependent*`, `unevaluatedProperties` there are errors, and so are required names without a schema in
  `properties`, empty names, names with `>`, and two names that are equal once stripped of white space (the
  parser compares them stripped).
- A tool without strict takes free arguments: any number of blocks with keys of up to 128 characters (no `<`, `>` or
  line break) and any value text.
- What ends a value for the reply parser (src/chat/parser.cpp `find_end`): a `</parameter>` anywhere in the text
  (no line break needed before it) that is followed by white space and the next `<parameter=` or `</function>` (or
  the end); and a value holding a quoted call (`<function=X>` then `<parameter=` / `</function>`) makes it skip
  `</parameter>`s until as many `</function>`s have come. So no value, raw or JSON, ever contains `</parameter>` or
  `</function>`, and nothing else is kept out: `<` is free everywhere else (`a < b`, `vector<int>`, `<div>`,
  `</div>`, `</param`, `<function=x>`). With neither tag in a value its first `</parameter>` is the real one and the
  parser reads back exactly the text the grammar meant (tested with values full of `<` and almost-tags).
- Unconstrained text (raw, or a JSON string's text): any character, a `<` only where it does not go on to complete
  one of the two tags (the complement-of-a-substring construction over the tags' common trie). JSON strings may
  also spell `<` as `\u003c` (any escape). Additional keys of objects inside a call spell `<` as `\u003c`.
- Constrained text (a pattern, a format, `minLength` / `maxLength`; `schema_guard.*`): the pattern's tree walked
  together with the automaton of the tags' prefixes (20 states: none begun, `<`, `</`, `</p` ... `</parameter`,
  `</f` ... `</function`). A part without `<` entered with no tag begun is written as the plain pattern; elsewhere
  each node is written once per state it can be entered in. A counted repetition whose body can begin a tag (2 or
  more counted copies) is a **state loop** over the tag states it can reach: a rule per state, whose rounds read one
  copy and go on in the state that copy ends in, and whose way out is what follows (`@{0,60} st-1`; the matcher keeps
  the count). For a character set the rounds from state 0 are the set's own units (one broad body and `<`), and from
  a tag begun one body of what continues no tag in any state, shared by all states, and the tags' characters one by
  one. A state from which what follows cannot start (it would complete a begun tag: `^.{0,30}parameter>$` after
  `</`) takes up to 7 more copies in its way out, peeled off the count (there `@{0,29}` with ways out of 0 or 1
  copies). Where a state loop cannot be exact (a state with no round, more copies needed than that), a body that
  cannot begin a tag (back in state 0 within a tag's length), an optional part and the unbounded rest of `*` / `+`
  stay as before: a rule per copy and state, then a rule per state. Raw text leaves out the character that would
  complete a tag (a pattern whose every text holds a tag is an error: `#/properties/x/pattern: every text of the
  pattern holds a tool-call tag`); a JSON string writes that character as its `\u00XX` escape instead
  (`</parameter\u003e`). Constrained JSON strings take `<` as it is (one spelling per character, as above).
- Cost and the cut: a state loop costs a rule per tag state whatever its count (`"maxLength": 700` in raw text: 20
  rules, against 701 x 20 as a lattice), so no length narrows a string any more: every schema of the tests and every
  string of tool_set.h keeps out exactly `</parameter>` and `</function>` (`SchemaCompiler::guard_cut()` 12), with
  `<b>`, `</p>`, `</para>`, `</functio>`, `</parameterx>` free. What is still written as product rules (short
  lattices, continuations) is estimated against budgets of 512 rules a string (`kStringBudget`) and 2,048 a grammar
  (`kGrammarBudget`; rules equal to an earlier string's are shared and cost nothing); past them the tags are cut to
  fewer characters, which needs fewer states and keeps out a little more (`</par`). They are a safety net for
  patterns of many short counted parts with `<`: no schema of the tests comes near them. Until 2026-12-23 every
  counted repetition was a lattice (each rule a node with a vocabulary walk) under budgets of 256 and 768, which cut
  the tags of longer strings: `maxLength` 30 with a pattern kept out `</par`, 60 `</p`, 100 `</`, 200 and more every
  `<` in raw text (write_markup: the snippet `</p`, the notes every `<`, the lines `</pa`).
- Raw enum values holding a tag are errors. Parameters that allow other types beside strings (`type: ["string",
  "integer"]`) are written as their strings only: the parser keeps such text as a string anyway.

`tool_choice_gbnf`: up to 4 spaces, tabs or line breaks, then `min_calls`..`max_calls` calls, each `<tool_call>` and
the body above, with up to 2 line breaks between and after them, then `<|im_end|>`. `max_calls` 0: white space and
`<|im_end|>` only. The server's forced opening for a named tool (`<tool_call>\n<function=NAME>\n`) is a prefix of it.

## Cost on the server's grammars

Targets: `fill` typical < 50 us per row, p99 < 0.5 ms (the engine fills up to 8 rows per slot per round of ~17 ms);
`accept` and `rollback` a few microseconds; `compile_gbnf` < 100 ms (the server caches the text by its inputs and the
Program by its text, so a client that sends the same format or tools again pays nothing).

Measured by `grammar_cross_tests` (2026-12-23, Windows, 20 threads; compile best of 3; fill on a request's own
State along random paths, list cap 2048, and cold on a fresh State at every 4th place; unc: the most stack-dependent
ids at one node, which fill checks against the real stacks one by one). The ranges are over two full runs and an A B B
A of the tool grammars the same day, on a machine with other work at times (single maxima vary most). Linux (WSL 2,
GCC 14) compiles in 0.7-0.9 of these times (allof_merge 37 ms, the 8-tool grammars 58-64, the maxLength-40 tool 26,
create_event 34, write_markup 41, all 10 tools 92-100), with fills within the same targets (p99 at most 78 us, the
slowest 281 us).

| Grammars | Written | Compile | Program | unc | fill median / p99 / max | cold median / p99 / max |
|---|---|---|---|---|---|---|
| the 23 corpus schemas as response_format | 0.0-5 ms | 1-21 ms, but optional_props 32-40, order 39-42, formats 45-50, allof_merge 50-52 | 0.02-1.25 MB | 0-166 | 0.1-0.3 / 6-34 / 219 us | 0.1-19 / 6-83 / 156 us |
| any JSON value, any JSON object | 0.0 ms | 5-6 ms | 0.12 MB | 94 | 0.3 / 8-9 / 43 us | 8 / 26-31 / 32 us |
| 8 of tool_set.h's 10 tools: one call's body, choice 1..1, 0..3 | 0.7 ms | 68-75 ms | 0.84 MB | 65 | 0.3 / 5-13 / 32 us | 5-11 / 6-27 / 27 us |
| tool_set.h's read_file alone (named) | 0.3 ms | 28-29 ms | 0.06 MB | 0 | 0.3 / 5.5-12 / 58 us | 5 / 6 / 14 us |
| a tool with short guarded strings (pattern with `<`, maxLength 8, minLength 2, JSON strings of 6) | 3 ms | 32-36 ms | 1.7 MB | 179 | 0.2 / 13-14 / 98 us | 0.2 / 9-11 / 16 us |
| a strict tool with one string of maxLength 40 | 0.6 ms | 30-33 ms | 0.67 MB | 0 | 0.1 / 59-62 / 201 us | 0.2 / 74-75 / 182 us |
| a tool with long guarded strings (raw text of 300, a peeled pattern, a group with `<` 4..60 times, JSON strings of 3-120) | 3 ms | 54-61 ms | 2.4 MB | 210 | 5 / 45-46 / 409 us | 5 / 25 / 75 us |
| create_event alone (maxLength 80, date-time, emails) | 1.2 ms | 35-44 ms | 1.0 MB | 5 | 0.1 / 45-48 / 180 us | 0.2 / 33-62 / 76 us |
| write_markup alone (tag pattern, maxLength 60 and 700, JSON strings of 40) | 2.5 ms | 40-44 ms | 2.2 MB | 179 | 0.1 / 44-45 / 182 us | 0.2 / 60 / 62 us |
| all 10 of tool_set.h's tools, one call's body | 4 ms | 114-129 ms | 3.8 MB | 179 | 0.2 / 14-21 / 145 us | 0.2 / 27 / 34 us |

Before (pr-gram-int 9069c83, 2026-12-22, the same test then): the corpus the same but Programs up to 1.9 MB (the
32-bit next-node table); the 8-tool grammars 67-69 ms, 1.2 MB; read_file 30 ms, 0.10 MB; the short guarded strings
55 ms, 1.26 MB, unc 210, fill p99 8 us; the maxLength-40 tool 194 ms, 1.65 MB, fill p99 17 us; create_event 281 ms,
2.1 MB, p99 11 us; write_markup 449 ms, 5.1 MB, p99 25 us; all 10 tools 592 ms, 7.5 MB, p99 10 us; and the cut
narrowed the longer strings as "Tool calls" tells.

Misses: all 10 tools compile in 114-129 ms on Windows (92-100 on Linux), over the 100 ms target; the server pays
that once per tool set and keeps the Program. The short guarded strings' Program is larger than before (1.7 MB
against 1.26: three state loops, each with two bodies that read most of the vocabulary, where the lattices of 8, 6
and 2 copies were smaller); every other Program is smaller. Fills inside a counted string have a higher p99 than the
lattices had (45-62 us against 8-25): the matcher's count changes every row, so the fill cache misses, and near the
bound the up lists are walked ("Known costs"); every median and p99 is within the targets.

## Known costs and open problems

- **Strings inside a tool call with a length or a pattern** (the guard, "Tool calls") are the costliest grammars the
  server writes. Since 2026-12-23 a counted one is a state loop: about 35 bodies (a broad one from state 0, a broad
  one shared by the tag states, and the tags' characters one by one), two of which walk most of the vocabulary with a
  closure step at every byte (25-50 ms each; a walk is one thread's work, so a grammar with one such loop takes at
  least that). A grammar with several loops has each loop's bodies apart, also where two loops share their state
  rules (write_markup's snippet and notes): a body leads to its loop's slots and ways out, so it cannot serve two
  loops. tool_set.h's create_event compiles in 35-44 ms, write_markup 40-44, all ten tools 114-129 ms, into Programs
  of 1.0, 2.2 and 3.8 MB; one string of 40 characters 30-33 ms. The other layout measured, the shared broad body from
  state 0 too (one vocabulary walk fewer per loop): Programs 23-35 % smaller (all ten tools 2.9 MB, the short guarded
  strings 1.29), but compiles 20-95 % slower (all ten tools 151-157 ms, the short guarded strings 61) and fill p99
  30-55 % higher (state 0 then has 16 rounds, so 16 configurations to OR; A B B A, 2026-12-23).
- Fill inside a counted string: the frame's count changes with every row, so the fill cache misses, and a node whose
  tokens need more rounds than are left ORs its sure part and walks the shorter side of its up lists (about half the
  vocabulary in the middle of the range): p99 45-62 us on the tool grammars (the lattices took 8-25 us, with a node
  per place).
- The budgets that cut the tags (512 product rules a string, 2,048 a grammar) see an estimate made before writing;
  it takes a state loop as about one copy. Where the guard then falls back to the lattice (a state with no round, or
  more than 7 copies needed before what follows can start), a long count is a lattice after all and the engine may
  refuse the grammar as too large or too expensive. No schema of the tests does that.
- Before 2026-12-22 (what changed, for the record): the lattice was copied out by inlining until each copy reached
  256 NFA states (40 characters: refused after 54 s, the walk budget then counting trie steps alone); loops through
  the guard were mutual right recursion with a frame per character; every place within 128 characters of a bounded
  repetition's end took its own walk (`{0,1000}`: 8,004 nodes, order 215 ms); and the call guard's break rule in
  JSON strings was a rule of its own, so after `<` or `</` 236,289 ids depended on the stack (fills of 11-32 ms,
  Programs of 17-20 MB). Then: rules used more than once at their callers' ends are not copied, tail calls take the
  caller's frame, counted repetitions are loops, the break rule is written once and inlined (`(a | c* b)* c*`), and
  walks count their closure steps and a time limit. On 2026-12-22 the guard's lattices (a rule per counted character
  and tag state) were held to 256 / 768 product rules, which cut the tags of strings of 30 characters and more.
- **Program sizes** of the tool grammars with guarded strings (write_markup 2.2 MB, all ten tools 3.8) are mostly
  masks and up lists of the state loops' broad bodies; the next-node table (2 bytes per node and byte class since
  2026-12-23) is the rest.
- Only calls whose return only ends the caller are tail calls. A rule used more than once at its callers' ends stays
  a rule (one walk per node, not per copy), so tokens that read past its end in some caller depend on the stack: at
  most 213 ids at a node in the tool grammars, 166 in the corpus, 94 in any JSON value.
- A State's interned frames are never freed while it lives; they grow with the nesting the text reaches.
- The cost estimate that picks the thread count is an upper bound and can be far off: 26M trie steps estimated for
  "schema", which takes 0.7M. That only means more threads than needed for a few milliseconds.
- The test oracle (`gbnf_oracle`) is Earley's parser without Leo's optimization: in nullable right recursion (the
  guard's loops, which it reads as a lattice of rules per count and state) every step costs the length of the string
  so far, so cross-check states in the tool grammars take up to 7.6 s and those grammars get fewer states within the
  test's minute (create_event, write_markup and the long guarded strings: 1 of 2-3 paths each to `done()`, 170-600
  states).

## Tests (tests/grammar)

**In the Cascade fork** (2026-12-25, Windows, Cascade-3's tokenizer; the machine had other work):

| Test | Result |
|---|---|
| `gbnf_tests` | 103,499 checks, 0 failed, 18 s; 14,959 states, each mask over all 131,072 ids equal to the reference's |
| `grammar_cross_tests` | 81,032 checks, 0 failed; 1.98 billion ids compared with the oracle, 0 mismatches |
| `schema_tests` | 290,966 checks, 0 failed, 6 s |
| `toolgrammar_tests` | 71,491 checks, 0 failed, 4 s |

The vocabulary is half the size, and so are the costs: any JSON compiles in 2.8 ms (71 KB), the object schema in 4.2 ms
(105 KB), the 60-property object in 6.9 ms (229 KB), a tool call in 5.3 ms (43 KB), the state loops in 43-46 ms (671-737
KB); a cold `fill` takes 0.1 to 5.5 us (median), `accept` 0.2 us.

- `gbnf_tests [model folder] [parse|recognize|masks|speed]`: the engine on the model's vocabulary against its own
  reference matcher (`gbnf_ref.h`): parse errors (state loops' among them), recognition, every fill over all
  ids at states of random walks through 11 test grammars (two with state loops), rollback, special tokens and UTF-8,
  counted repetitions up to `(("a"{1000}){1000}){1000}`,
  the limits (5,000 strings compile, in under 1.5 s of a thread's own processor time, since a busy machine stretches the
  clock; 2,500 strings of two readings are refused by the clock, a 20 ms deadline is kept), and the speed of compile / fill / accept /
  rollback ("Measured on the engine's own grammars").
- `grammar_cross_tests [model folder] [--paths N] [--seconds S] [--only NAME]`: the engine against the schema
  compiler's oracle (`gbnf_oracle`), two parts written apart, on the grammars the server writes: the response_format
  grammar of every corpus schema, any JSON value and object, and tool grammars (8 of `tool_set.h`'s tools as one
  call's body, choice 1..1 and 0..3, read_file named, a tool with short guarded strings, a strict tool with one
  string of `maxLength` 40, a tool with long guarded strings (state loops: raw text of 300, a pattern whose last copy
  is peeled off, a repeated group with `<`, JSON strings in an array), all 10 tools as one call's body, create_event
  and write_markup alone). Paths of real token ids, picked from `fill()` (any id, a short one or one with a closing
  character) or tokenized from the
  oracle's own sentences: at every state the engine's mask equals the oracle's over all ids (the oracle's `Chart` walks the
  vocabulary sorted by bytes, prefixes shared; special ids one by one), `done()` equals the oracle's full match, and fill
  keeps its contract (an ascending list within the cap, else a mask of more); a path that reaches `done()` matches the
  oracle's whole-text run and its JSON holds to the schema (`schema_check`), or its calls are read back by
  `chat::Parser` with strict arguments valid; the `Chart` against the oracle's whole-text run every 16 steps. Then the
  table of "Cost on the server's grammars" (a grammar that does not compile fails). Paths run on every
  core until `--seconds` (45); paths not finished then are cut or left out and counted. 2026-12-23 (35 grammars, 6
  paths a grammar), 0 mismatches and 0 failed on both: Windows 11,803 states, 2.93 billion ids compared, 98 of 125
  paths to `done()`, the chart checked 802 times, 63,320 checks in 54 s (another run: 10,661 states, 79 of 106 paths,
  on a machine with other work); Linux 10,506 states, 2.61 billion ids, 77 of 104 paths to `done()`, 55,367 checks in
  51 s.

- `schema_tests [section ...] [--update-goldens]` (sections `oracle golden corpus numbers strings call strict`): the
  reference recognizer (`gbnf_oracle.*`, an Earley parser over bytes sharing no code with src/grammar) checks itself;
  `golden/*.gbnf` are the exact texts for five schemas; every schema in `schemas/` compiles, its valid documents match
  in compact, default and indented spellings, its invalid ones do not, both agree with a validator of the test's own
  (`schema_check.*`: exact decimals, code-point lengths, std::wregex, hand-written format checks), and 1000 random
  documents drawn from each grammar parse with src/json and validate; integer and decimal ranges against exact
  predicates; 27 patterns against std::wregex on random strings; 13 formats against the hand-written checks;
  constrained strings inside a call (16 schemas as raw text and as JSON, lengths up to 5000, a peeled pattern, a
  repeated group with `<`: generated text valid and free of the tags, random text full of `<`, whole tags and
  almost-tags, every tenth long, taken exactly when valid and free of them, the cut 12 everywhere; six different
  strings in one grammar, each keeping out exactly the two tags); strict-mode errors and their paths.
  `schema_tests --print-call raw|json <schema>` prints the grammar of a string parameter inside a call and its cut.
- `toolgrammar_tests [model folder]` (the tokenizer: NIBBLER_MODEL_DIR or the argument): 5000 calls drawn from the
  grammar of 10 tools, tokenized and read by chat::Parser: one call, the right name, arguments equal to the text's
  meaning and valid by the strict schemas; 8000 free values and 2000 JSON strings made of `<` and almost-tags, 8000
  values in write_markup's constrained parameters (a pattern with `<`, `maxLength` 60 and 700, JSON strings of 40),
  each taken exactly when it holds no whole tag and read back exactly; whole answers of min..max calls; errors.
- `schemas/*.json`, the corpus (also for the engine's speed tests): `{"description", "strict" (optional, default
  true), "schema", "valid": [...], "invalid": [...]}`; valid documents list keys in schema order. The files are
  written by `make_corpus.py` beside them: change the corpus there and run `python -I tests/grammar/make_corpus.py`
  (it writes into `tests/grammar/schemas/`, or into the folder given), then check the new files in.
