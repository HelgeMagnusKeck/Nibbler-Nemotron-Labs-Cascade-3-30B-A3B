# src/text - the Cascade-3 tokenizer

Library target `fp4_text` (standard library and Win32 only; no JSON or regex library). It turns text into the token
ids of NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B exactly as the Hugging Face `tokenizers` library does with the
checkpoint's `tokenizer.json` (a byte-level BPE with `ignore_merges`, one Split pattern and 1,000 added tokens), turns
ids back into bytes, and turns a stream of generated ids into valid UTF-8 text.
Tests: `tests/text` (target `text_tests`). Build: `build.cmd text src/text+tests/text`.

## Interface

`src/text/tokenizer.h`, namespace `fp4::text`, `using TokenId = std::int32_t`:

| What | Meaning |
|---|---|
| `Tokenizer::load(model_dir, &error)` | Reads `<model_dir>/tokenizer.json` (17 MB). `false` with a reason if the file is missing or not what the code implements (another model type, normalizer, pattern or pre-tokenizer; ids not 0 .. N-1; added tokens not ids 0 .. K-1 or not `<...>` / `[...]`; merges not in the order the code relies on, see "Merge"). 84 to 156 ms. After it, the object is immutable: share one between all threads. |
| `encode(text, out)` | Appends the ids of `text`. The text of an added token is ordinary text here (`<\|im_end\|>` is 1060 1124 1329 23836 1124 1062). Never produces an id below 1000. |
| `encode_with_special(text, out)` | The same, but each occurrence of an added token's text (`<\|im_start\|>`, `<think>`, `[INST]`, `<SPECIAL_42>`, ...) becomes that token, and the text between two of them is encoded as a whole text. This is the reference's `encode(text, add_special_tokens=False)`: it recognises all 1,000 added tokens, the 6 with `special: false` (`<think>` .. `</tool_response>`) too. |
| `find_special(text, from)` | The leftmost added token in `text[from..]`: `{pos, len, id}`, or `pos = text.size()`, `id = -1`. What `encode_with_special` cuts at; the chat encoder uses it to cut its rendered prompt into segments. |
| `special_id(name)` | The id of an added token by its text, or -1. |
| `is_special(id)` | `id` is in 0 .. 999 (the added tokens). |
| `token_bytes(id)` | The bytes of a base token (not always valid UTF-8 on their own) or the text of an added token; empty for an id outside the vocabulary. |
| `decode(ids, out)` | Appends the bytes of all ids (added tokens as their text); `false` if an id was outside the vocabulary (it adds nothing). |
| `Utf8Stream(tok)` | `push(id, out)` / `push_bytes(bytes, out)` append only complete UTF-8 characters and hold back up to 3 bytes of an unfinished one; `finish(out)` ends the stream. Bytes that can never become a character become U+FFFD. Whatever it appends is valid UTF-8, and all pieces together equal Python's `bytes.decode("utf-8", "replace")` of all bytes. |
| `special_count()`, `vocab_size()`, `max_token_bytes()` | 1000, 131072, 76. |

Changed from Nibbler's Qwen4 tokenizer: `load` reads `tokenizer.json` only; `base_tokens()` is gone (the added tokens
are now the lowest ids, so `special_count()` replaces it: base tokens are `special_count() .. vocab_size() - 1`);
`is_special` means ids 0 .. 999; `find_special` and `SpecialMatch` are new.

`src/text/utf8.h`: `utf8_valid(bytes)` and `utf8_sanitize(bytes, out)` (one U+FFFD per maximal invalid subpart).

**Invalid UTF-8.** `encode` accepts any bytes. It first replaces each maximal invalid subpart by U+FFFD, exactly as
Python's `bytes.decode("utf-8", "replace")` does, and encodes that text; that is what the reference gets from a Python
server that decodes a body with `errors="replace"` (the reference itself takes only `str`). The replacement touches
only bytes >= 0x80, so it cannot make or break the (ASCII) text of an added token.

### Usage

```cpp
#include "src/text/tokenizer.h"

fp4::text::Tokenizer tok;                                  // one for the whole server
std::string error;
if (!tok.load("%USERPROFILE%/models/cascade3-nvfp4", &error)) die(error);

std::vector<fp4::text::TokenId> ids;                       // reuse it: encode only appends
tok.encode_with_special("<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>", ids);
const fp4::text::TokenId im_end = tok.special_id("<|im_end|>");   // 11

fp4::text::Utf8Stream stream(tok);                         // one per generation
std::string piece;
for (fp4::text::TokenId id : generated) {
    piece.clear();
    stream.push(id, piece);                                // "" while a character is unfinished
    if (!piece.empty()) send_event(piece);
}
piece.clear();
stream.finish(piece);
```

## Design in ten lines

1. Load: our own small JSON reader (the file is read once; `vocab` and `merges` are streamed into flat arrays, the
   rest becomes a small tree). Every token's byte-level name becomes its bytes in one blob with an offset table; an
   open-addressing hash table (2^18 slots of 8 bytes: a 32-bit hash tag, id and length) maps bytes to id. Then the
   merges are checked (see "Merge"), which is half of the load time.
2. Encode: check UTF-8 (8 bytes per step while ASCII); on failure copy with U+FFFD replacements, then go on.
3. The pre-split scanner (`split.h`) is the pattern written as a hand-made decision on the first character and the
   run of letters after it (see "How it works"); classes come from an ASCII table or a two-stage Unicode table (8.7 KB
   + 29 KB, generated by `gen_unicode_tables.py` from the reference itself). Linear in the text.
4. A one-byte piece is a table read; a piece of up to 76 bytes is first looked up whole (`ignore_merges`: a piece that
   is a token is that token).
5. Otherwise the piece merges: up to 64 bytes in a loop on the stack (cached pair keys, a linear scan for the lowest),
   longer ones with a 4-ary min-heap of (token, left part, start) keys over a linked list, O(n log n) in time.
6. A per-thread word cache (8,192 direct-mapped entries) keeps the ids of pieces up to 32 bytes that needed a merge.
   It is filled only with results it can check byte for byte, so it cannot change an answer.
7. Added tokens: every one is `<...>` or `[...]` with its closing character only at its end, so at most one can start
   at a place and the leftmost match is the reference's. `find_special` follows the next `<` and the next `[` with
   memchr, tests the second byte against a 256-bit set, looks for the closing character within the longest name (64
   bytes) and asks a small hash table.
8. Decode is an append per id from the blob; `Utf8Stream` runs the same maximal-subpart rule as the validator over a
   4-byte holding buffer.
9. Nothing allocates in the hot path except `out` growing; scratch is thread-local and reused.
10. Hostile input: every loop is bounded by the input; no recursion; memory is linear in the longest piece.

## How it works

This is the rule as implemented and checked against the `tokenizers` library (1.0.0); a spec can be written from it.

**Vocabulary.** `model.vocab` maps 131,072 byte-level strings to ids 0 .. 131071. Byte-level: GPT-2's alphabet, each
byte one character (printable Latin-1 bytes stand for themselves, the other 68 bytes are U+0100 .. U+0143). Ids 0 ..
999 are the added tokens, in `added_tokens` with the same text and id: `<unk>` 0, `<s>` 1, `</s>` 2, `[INST]` 3,
`[/INST]` 4, `[AVAILABLE_TOOLS]` 5, `[/AVAILABLE_TOOLS]` 6, `[TOOL_RESULTS]` 7, `[/TOOL_RESULTS]` 8, `[TOOL_CALLS]` 9,
`<|im_start|>` 10, `<|im_end|>` 11, `<think>` 12, `</think>` 13, `<tool_call>` 14, `</tool_call>` 15,
`<tool_response>` 16, `</tool_response>` 17, `<SPECIAL_18>` .. `<SPECIAL_999>`; none has `single_word`, `lstrip`
or `rstrip`. Byte b is id 1000 + b. The longest base token has 76 bytes.

**Added tokens in text.** Plain `encode`: never recognised. With added tokens: the leftmost occurrence of any added
token's text becomes its id and scanning goes on after it; the text before, between and after them is encoded as
separate texts (each one's end is "the end of the text" for the white-space rule below). No base token's bytes equal
an added token's text and no merge makes an id below 1256, so the added tokens never come out of the BPE.

**Characters.** The text is a sequence of code points (invalid UTF-8 first replaced, see above). Each has one class:
upper (Lu, Lt), lower (Ll), caseless (Lm, Lo), mark (M*), number (N*), space (`\s`: U+0009 .. 000D, 0020, 0085, 00A0,
1680, 2000 .. 200A, 2028, 2029, 202F, 205F, 3000), other (everything else). The classes are those of the reference's
own regex engine (about Unicode 16), probed code point by code point by `gen_unicode_tables.py`. Python's `regex`
module (Unicode 17) differs on 17,560 code points (all but one newly assigned ones) and `unicodedata` (Unicode 15.1)
on 4,433 (all of them code points it calls unassigned); the table follows the reference.

**Pre-split.** The pattern (Split, behaviour Isolated) is

```
[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

applied leftmost-first with backtracking, each match starting where the previous one ended. Call A = upper, caseless
or mark, B = lower, caseless or mark. "Letters from q" means: the run of A from q; if a lower-case letter follows it,
up to the end of the run of B after that; else, if the run holds a caseless letter or mark, up to the last one of
those (the rest is given back); else, when allowed, the whole run of upper-case letters; else nothing. So `"HTTP"`
and `"HTTPServer"` are one piece each, and `"getHTTPServer"` is `get`, `HTTPServer`. At position p with character c:

1. c is a letter: letters from p (always matches).
2. c is a mark: letters from the next character, without the upper-case-only case; if that finds nothing, c alone.
3. c is a number: c alone. Digits are never grouped.
4. c is other: letters from the next character (c is the prefix: `"(word"`, `"_name"`); if nothing, the run of other
   and mark characters from p, then every following `\r`, `\n` and `/`.
5. c is a space other than `\r`, `\n`: letters from the next character (`" word"`, `"\tword"`); if nothing and c is
   U+0020 followed by other or mark: the space, that run, then every following `\r`, `\n`, `/`.
6. Otherwise c is a space. Let R be the run of spaces from p.
   a. If R contains `\r` or `\n`: R up to and including its last `\r` or `\n`.
   b. Else if R reaches the end of the text, or R is one character: all of R.
   c. Else: R without its last character (which then starts the next piece, usually by rule 5).

**Merge.** Each piece's UTF-8 bytes become ids on their own:

1. If the bytes of the whole piece are a token: that one id (`ignore_merges`).
2. Otherwise start with one part per byte. Repeat: among all adjacent pairs of parts whose joined bytes are a token,
   take the pair whose token has the lowest id; among pairs making the same token, the one whose left part has the
   lower id; among equal pairs, the leftmost. Join it. Stop when no adjacent pair joins to a token.

That is the reference's merge loop (lowest rank in `model.merges`, then leftmost) because of what the 269,443 merges
are, checked at every load: each is a split of a token into two tokens, the list is strictly ordered by (result id,
left id, right id), and it holds every split of every base token into two tokens (269,443 of them). So merge priority
is token-id order of the result, as in tiktoken, but ties between two splits of one token go to the lower left id,
not to the leftmost place. The merges make ids 1256 .. 131071 (129,816 tokens; up to 57 splits for one token).

**Decode.** The ids' bytes concatenated (an added token gives its text). Text is made of the bytes with Python's
`errors="replace"` rule.

## Measurements

On this machine (Razer Blade 15, x64, MSVC, Release), the speed runs pinned to one core of the fastest kind. Other
agents' programs kept the cores 30 to 70 % busy, so numbers vary up to 2x between runs.

| What | Result |
|---|---|
| `load` | 84 ms with the machine nearly idle, up to 156 ms with other agents busy (best of 5, file in the OS cache). In a busy run (148 ms): reading 8 ms, JSON 47 ms, blob 7 ms, hash table 4 ms, checking the merges' order 42 ms, checking that they are all splits 39 ms. Once per server start. |
| `encode`, 7.5 MB of mixed text (Basalt's 200 KB mix of 16 languages, code and emoji x10; this repository's code; its documents) | 80 to 97 MB/s, 29 to 32 M tokens/s (the mix 89, code 97, documents 99 MB/s in one run); 47 to 49 MB/s in a run with the cores 71 % busy. Pieces are 3.3 bytes on average; the pre-split scanner takes 46 to 53 % of the time. |
| the same text through `encode_with_special` | 86 to 95 MB/s (it finds 521 to 618 added-token texts quoted in the sources) |
| `encode` in a new thread (word cache empty) | 24 to 89 MB/s |
| Long single pieces (hostile input), 1 MiB each | one letter 67 to 145 ms, random letters 110 to 127 ms, spaces 121 to 123 ms, newlines 90 to 98 ms, 0xFF (3 MiB of U+FFFD) 229 to 279 ms, random bytes 69 to 190 ms |
| `decode` | 140 to 430 MB/s |
| `Utf8Stream::push` | 12 ns per token |

## Tests

`build\text\bin\text_tests.exe [model dir] [reference] [properties] [speed]` (about 10 s; the model folder defaults to
`%USERPROFILE%/models/cascade3-nvfp4` or `NIBBLER_MODEL_DIR`):

- **reference**: `tests/text/golden.bin`, written by `tests/text/make_golden.py` with the `tokenizers` library reading
  `tokenizer.json` (28,929 texts, 3.5 MB, 1.94 M tokens: this repository's sources and documents, Basalt's test
  prompts, prose in 24 scripts, emoji, combining marks, identifiers in every case style, 20,000 short random strings
  over the characters the pattern tells apart, white-space runs, added-token texts alone, joined and in text, long
  runs, long single pieces, every 32nd code point, invalid UTF-8, random bytes), both modes (with and without added
  tokens) and decoding; 3,000 id sequences through `Utf8Stream` against Python's `decode("utf-8", "replace")`; the
  class of all 1,114,112 code points against the reference's regex engine. Every id matches.
- **properties**: known ids, all 1,000 added tokens both ways, `find_special`, bad ids, 3,000 random texts and byte
  strings (`decode(encode(x)) == x`, U+FFFD where invalid), 2,000 streams in random cuts, 13 hostile 1 MiB texts,
  8 threads at once, loading errors.
- **speed**: the table above; fails below 10 MB/s.

`python -I tests/text/make_golden.py` writes `golden.bin` again (about 8 s). `python -I src/text/gen_unicode_tables.py`
writes `unicode_tables.inc` again and prints how the `regex` module and `unicodedata` differ from the reference.
Both need the `tokenizers` package (1.0.0 here) and read the model folder with `-I`.

## Not exact, and open points

- A single piece longer than 2^30 - 2 bytes (1 GiB of one letter) is cut there; the reference would not cut it. A
  server body cannot be that large.
- The reference takes Python strings; for bytes that are not UTF-8 the comparison is with Python's "replace"
  decoding first (as above).
- The Unicode classes follow `tokenizers` 1.0.0's regex engine. Another version of the library with other Unicode
  tables would split some newly assigned code points differently.
