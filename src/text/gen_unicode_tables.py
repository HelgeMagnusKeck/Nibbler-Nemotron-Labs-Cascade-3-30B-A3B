r"""Writes src/text/unicode_tables.inc: the class of every code point that Cascade-3's pre-split pattern asks about.

    python -I src/text/gen_unicode_tables.py [tokenizer.json]     (re)write the table, print what was checked, exit 0/1

The pattern (tokenizer.json, pre_tokenizer Split) asks about \p{Lu} \p{Lt} \p{Ll} \p{Lm} \p{Lo} \p{M} \p{N} and \s. Its
reference is the Hugging Face `tokenizers` library, whose regex engine and Unicode version decide what each property
means, so the classes are read from that library itself: for each property a throw-away tokenizer (WordLevel model,
one Split pre-tokenizer written exactly as tokenizer.json writes its pattern) encodes "#X#" for every code point X; three
pieces mean X matched. The bracket expressions of the real pattern are probed the same way and must agree with the
classes. The `regex` module and Python's unicodedata are compared and their differences printed (not used).

Classes: 0 other, 1 upper (Lu, Lt), 2 lower (Ll), 3 caseless letter (Lm, Lo), 4 mark (M), 5 number (N), 6 space (\s).
The table is stage1[cp >> 7] -> block, stage2[block * 128 + (cp & 127)] -> class.

(This belongs in tools/; it lives here because the tokenizer task may change only src/text and tests/text.)
"""
from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

import regex
import tokenizers
from tokenizers import Tokenizer

OUT = Path(__file__).resolve().parent / "unicode_tables.inc"
DEFAULT_JSON = Path("%USERPROFILE%/models/cascade3-nvfp4/tokenizer.json")
O, U, LW, C, M, N, W = range(7)
NAMES = ["other", "upper", "lower", "caseless", "mark", "number", "space"]
BLOCK = 128
CODEPOINTS = [c for c in range(0x110000) if not 0xD800 <= c < 0xE000]   # surrogates cannot be passed as text


def probe(pattern: str) -> set[int]:
    """The code points the library's regex engine matches with `pattern` (a one-character class)."""
    spec = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
            "pre_tokenizer": {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False},
            "post_processor": None, "decoder": None,
            "model": {"type": "WordLevel", "vocab": {"[UNK]": 0}, "unk_token": "[UNK]"}}
    tok = Tokenizer.from_str(json.dumps(spec)).compile()
    for sep in "#a0":   # a separator the pattern does not match: "sss" stays one piece
        if len(tok.encode(sep * 3, add_special_tokens=False).ids) == 1:
            break
    else:
        raise SystemExit(f"no separator for {pattern}")
    encs = tok.encode_batch([sep + chr(c) + sep for c in CODEPOINTS], add_special_tokens=False)
    return {c for c, e in zip(CODEPOINTS, encs) if len(e.ids) == 3}


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_JSON
    spec = json.loads(path.read_text(encoding="utf-8"))
    split = spec["pre_tokenizer"]["pretokenizers"][0]
    print("pattern:", split["pattern"]["Regex"])
    fails = 0
    props = {k: probe(p) for k, p in (("Lu", r"\p{Lu}"), ("Lt", r"\p{Lt}"), ("Ll", r"\p{Ll}"), ("Lm", r"\p{Lm}"),
                                      ("Lo", r"\p{Lo}"), ("M", r"\p{M}"), ("N", r"\p{N}"), ("s", r"\s"),
                                      ("L", r"\p{L}"))}
    cls = bytearray(0x110000)   # surrogates stay "other": valid UTF-8 never holds them
    for c in CODEPOINTS:
        hits = []
        if c in props["Lu"] or c in props["Lt"]:
            hits.append(U)
        if c in props["Ll"]:
            hits.append(LW)
        if c in props["Lm"] or c in props["Lo"]:
            hits.append(C)
        if c in props["M"]:
            hits.append(M)
        if c in props["N"]:
            hits.append(N)
        if c in props["s"]:
            hits.append(W)
        if len(hits) > 1:
            print(f"FAIL U+{c:04X} is in two classes {[NAMES[h] for h in hits]}")
            fails += 1
        cls[c] = hits[0] if hits else O
        if (c in props["L"]) != (cls[c] in (U, LW, C)):
            print(f"FAIL U+{c:04X}: \\p{{L}} disagrees with Lu|Lt|Ll|Lm|Lo")
            fails += 1

    # the real pattern's bracket expressions, probed as written, against the classes
    composite = {
        r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]": lambda c: cls[c] in (U, C, M),
        r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]": lambda c: cls[c] in (LW, C, M),
        r"[^\r\n\p{L}\p{N}]": lambda c: cls[c] in (O, M, W) and c not in (0x0D, 0x0A),
        r"[^\s\p{L}\p{N}]": lambda c: cls[c] in (O, M),
    }
    for pattern, want in composite.items():
        if pattern not in split["pattern"]["Regex"]:
            print(f"FAIL {pattern} is not in the pattern")
            fails += 1
        got = probe(pattern)
        bad = [c for c in CODEPOINTS if (c in got) != want(c)]
        if bad:
            print(f"FAIL {pattern}: {len(bad)} code points disagree, e.g. {[hex(c) for c in bad[:8]]}")
            fails += 1
    ws = sorted(props["s"])
    print("\\s:", " ".join(f"U+{c:04X}" for c in ws))

    # for the record: the regex module and unicodedata
    rx = {U: regex.compile(r"[\p{Lu}\p{Lt}]"), LW: regex.compile(r"\p{Ll}"), C: regex.compile(r"[\p{Lm}\p{Lo}]"),
          M: regex.compile(r"\p{M}"), N: regex.compile(r"\p{N}"), W: regex.compile(r"\s")}
    diff_regex: dict[str, int] = {}
    diff_ucd: dict[str, int] = {}
    ucd_map = {"Lu": U, "Lt": U, "Ll": LW, "Lm": C, "Lo": C, "Mn": M, "Mc": M, "Me": M, "Nd": N, "Nl": N, "No": N}
    for c in CODEPOINTS:
        ch = chr(c)
        r = next((k for k, p in rx.items() if p.match(ch)), O)
        if r != cls[c]:
            key = f"{NAMES[cls[c]]}->{NAMES[r]}"
            diff_regex[key] = diff_regex.get(key, 0) + 1
        cat = unicodedata.category(ch)
        u = ucd_map.get(cat, W if ch.isspace() and c not in range(0x1C, 0x20) else O)
        if u != cls[c]:
            key = f"{NAMES[cls[c]]}->{NAMES[u]}" + (" (unassigned in unicodedata)" if cat == "Cn" else "")
            diff_ucd[key] = diff_ucd.get(key, 0) + 1
    print(f"tokenizers {tokenizers.__version__}, Python {sys.version.split()[0]}, unicodedata "
          f"{unicodedata.unidata_version}, regex {regex.__version__}")
    print("code points per class:", {NAMES[k]: cls.count(k) - (0x800 if k == O else 0) for k in range(7)})
    print("the regex module differs (ours->its):", diff_regex or "nowhere")
    print("unicodedata differs (ours->its):", diff_ucd or "nowhere")

    blocks: dict[bytes, int] = {}
    stage1 = []
    for b in range(0x110000 // BLOCK):
        blk = bytes(cls[b * BLOCK:(b + 1) * BLOCK])
        stage1.append(blocks.setdefault(blk, len(blocks)))
    if len(blocks) > 256:
        print("FAIL more than 256 distinct blocks")
        return 1
    lines = [f"// Generated by src/text/gen_unicode_tables.py from the regex engine of tokenizers {tokenizers.__version__}"
             " (the reference). Do not edit.",
             "// Class of a code point: 0 other, 1 upper (Lu Lt), 2 lower (Ll), 3 caseless letter (Lm Lo), 4 mark, "
             "5 number, 6 space (\\s).",
             f"// class(cp) = kStage2[kStage1[cp >> 7] * 128 + (cp & 127)]; {len(blocks)} distinct blocks of 128.",
             f"inline constexpr unsigned char kStage1[{len(stage1)}] = {{"]
    for i in range(0, len(stage1), 32):
        lines.append("    " + ",".join(str(x) for x in stage1[i:i + 32]) + ",")
    lines.append("};")
    lines.append(f"inline constexpr unsigned char kStage2[{len(blocks) * BLOCK}] = {{")
    for blk in blocks:
        for i in range(0, BLOCK, 64):
            lines.append("    " + ",".join(str(x) for x in blk[i:i + 64]) + ",")
    lines.append("};")
    OUT.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    print(f"wrote {OUT.name}: {len(stage1)} + {len(blocks) * BLOCK} bytes ({len(blocks)} blocks)")
    print("PASS" if fails == 0 else f"FAIL ({fails})")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
