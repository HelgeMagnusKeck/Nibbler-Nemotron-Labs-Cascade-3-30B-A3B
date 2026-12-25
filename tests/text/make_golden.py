"""Writes tests/text/golden.bin: texts and the token ids the reference (the Hugging Face `tokenizers` library reading
the checkpoint's tokenizer.json) gives for them, for text_tests to reproduce. Deterministic (fixed seeds).

    python -I tests/text/make_golden.py [model dir]        (default %USERPROFILE%/models/cascade3-nvfp4)

Texts: this repository's own source and documents, the texts of tests/golden/basalt/tokenize.json, prose made of the
letters of 24 scripts, identifiers in every case style, emoji sequences, combining marks, white-space runs with CR/LF,
digits, many short random strings over an alphabet of the characters the pre-split pattern tells apart (upper, lower
and caseless letters, marks, numbers, each kind of white space, \\r \\n /, punctuation), added-token text and near
misses, long runs and long single pieces, every 32nd code point, invalid UTF-8 and random bytes.
Each text is encoded two ways: special = the reference's encode(text, add_special_tokens=False), every added token's
text an added token; plain = the same tokenizer with its added tokens taken out (added-token text is ordinary text).
Bytes that are not valid UTF-8 are read as Python's bytes.decode("utf-8", "replace") reads them.

Also written: token-id sequences with the text bytes.decode("utf-8", "replace") makes of their bytes (for the UTF-8
stream), and the class of every code point as the reference's regex engine sees it, as runs (for the scanner's table;
probed as src/text/gen_unicode_tables.py does).

Format, little-endian: b"FP4TOKG2"; u32 case count; per case: u8 flags (1: ids with added tokens follow), u32 name
length, name, u32 text length, text, u32 id count, ids as LEB128, [u32 id count, ids]; u32 stream count; per stream:
u32 id count, ids, u32 length, text; u32 run count; per run: u32 first code point, u8 class (0 other, 1 upper, 2 lower,
3 caseless, 4 mark, 5 number, 6 space).
"""
from __future__ import annotations

import json
import random
import struct
import sys
import time
from pathlib import Path

import regex
import tokenizers
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "text"))
from gen_unicode_tables import probe  # noqa: E402  (our own generator: the same probes)

OUT = Path(__file__).resolve().parent / "golden.bin"
MODEL = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("%USERPROFILE%/models/cascade3-nvfp4")
SOURCE_SUFFIXES = {".cpp", ".h", ".cu", ".cuh", ".py", ".ps1", ".md", ".cmd", ".txt", ".cmake", ".jinja", ".sh"}
SOURCE_BUDGET = 1_500_000


class Ref:
    """The reference both ways, and the bytes of every token (for the streams)."""

    def __init__(self, model: Path) -> None:
        spec = json.loads((model / "tokenizer.json").read_text(encoding="utf-8"))
        self.special = Tokenizer.from_str(json.dumps(spec)).compile()
        plain = dict(spec)
        plain["added_tokens"] = []
        plain["post_processor"] = None
        self.plain = Tokenizer.from_str(json.dumps(plain)).compile()
        self.added = [t["content"] for t in sorted(spec["added_tokens"], key=lambda t: t["id"])]
        bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
        cs = bs[:]
        k = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(0x100 + k)
                k += 1
        byte_of = {chr(c): b for b, c in zip(bs, cs)}
        vocab = spec["model"]["vocab"]
        self.token = [b""] * len(vocab)
        for s, i in vocab.items():
            self.token[i] = s.encode("utf-8") if i < len(self.added) else bytes(byte_of[ch] for ch in s)
        self.byte_id = {self.token[i][0]: i for i in range(len(self.added), len(vocab)) if len(self.token[i]) == 1}

    def encode(self, texts: list[str], special: bool) -> list[list[int]]:
        tok = self.special if special else self.plain
        out = []
        for k in range(0, len(texts), 2000):
            out += [e.ids for e in tok.encode_batch(texts[k:k + 2000], add_special_tokens=False)]
        return out


def leb128(ids: list[int]) -> bytes:
    out = bytearray()
    for v in ids:
        while v >= 0x80:
            out.append(v & 0x7F | 0x80)
            v >>= 7
        out.append(v)
    return bytes(out)


def repo_sources() -> list[tuple[str, bytes]]:
    files = []
    for top in ("src", "tools", "docs", "lab", "probe", "tests"):
        for p in sorted((REPO / top).rglob("*")):
            if p.is_file() and (p.suffix in SOURCE_SUFFIXES or p.name == "CMakeLists.txt") and p.stat().st_size <= 150_000:
                if "__pycache__" in p.parts or p.name == "unicode_tables.inc":
                    continue
                files.append(p)
    files.sort(key=lambda p: (p.suffix, str(p)))
    out, total = [], 0
    rng = random.Random(1)
    rng.shuffle(files)
    for p in files:
        data = p.read_bytes()
        if total + len(data) > SOURCE_BUDGET:
            continue
        total += len(data)
        out.append(("file:" + p.relative_to(REPO).as_posix(), data))
    return out


def basalt_texts() -> list[tuple[str, bytes]]:
    p = REPO / "tests" / "golden" / "basalt" / "tokenize.json"
    if not p.exists():
        return []
    d = json.loads(p.read_text(encoding="utf-8"))
    return [("basalt:" + c["name"], c["text"].encode("utf-8")) for c in d["cases"] if isinstance(c.get("text"), str)]


def letters(lo: int, hi: int, cls: str = "L") -> list[str]:
    rx = regex.compile(r"\p{%s}" % cls)
    return [chr(c) for c in range(lo, hi + 1) if rx.match(chr(c))]


SCRIPTS = {
    "latin": (letters(0x41, 0x5A) + letters(0x61, 0x7A) * 4 + letters(0xC0, 0x17F), [], "0123456789"),
    "latin_ext": (letters(0x180, 0x24F) + letters(0x1E00, 0x1EFF), letters(0x300, 0x36F, "M"), "0123456789"),
    "greek": (letters(0x391, 0x3C9) + letters(0x1F00, 0x1FBC), [], "0123456789"),
    "cyrillic": (letters(0x400, 0x4FF), [], "0123456789"),
    "armenian": (letters(0x531, 0x587), [], "0123456789"),
    "hebrew": (letters(0x5D0, 0x5EA), letters(0x591, 0x5C7, "M"), "0123456789"),
    "arabic": (letters(0x620, 0x64A) + letters(0x671, 0x6D3), letters(0x64B, 0x65F, "M"), "٠١٢٣٤٥٦٧٨٩"),
    "devanagari": (letters(0x904, 0x939), letters(0x93E, 0x94D, "M"), "०१२३४५६७८९"),
    "bengali": (letters(0x985, 0x9B9), letters(0x9BE, 0x9CD, "M"), "০১২৩৪৫৬৭৮৯"),
    "tamil": (letters(0xB85, 0xBB9), letters(0xBBE, 0xBCD, "M"), "௦௧௨௩௪௫௬௭௮௯"),
    "thai": (letters(0xE01, 0xE30), letters(0xE31, 0xE4E, "M"), "๐๑๒๓๔๕๖๗๘๙"),
    "georgian": (letters(0x10A0, 0x10FA) + letters(0x1C90, 0x1CBF), [], "0123456789"),
    "ethiopic": (letters(0x1200, 0x135A), letters(0x135D, 0x135F, "M"), "፩፪፫፬፭፮፯፰፱"),
    "hangul": (letters(0xAC00, 0xD7A3), [], "0123456789"),
    "kana": (letters(0x3041, 0x3096) + letters(0x30A1, 0x30FA) + ["ー"], letters(0x3099, 0x309A, "M"), "０１２３４５６７８９"),
    "cjk": (letters(0x4E00, 0x9FFF), [], "0123456789一二三"),
    "cjk_ext": (letters(0x20000, 0x2A6DF) + letters(0x30000, 0x3134A), [], "0123456789"),
    "khmer": (letters(0x1780, 0x17B3), letters(0x17B6, 0x17D3, "M"), "០១២៣៤៥៦៧៨៩"),
    "myanmar": (letters(0x1000, 0x102A), letters(0x102B, 0x103E, "M"), "၀၁၂၃၄၅၆၇၈၉"),
    "tibetan": (letters(0xF40, 0xF6C), letters(0xF71, 0xF84, "M"), "༠༡༢༣༤༥༦༧༨༩"),
    "sinhala": (letters(0xD85, 0xDC6), letters(0xDCA, 0xDDF, "M"), "0123456789"),
    "mongolian": (letters(0x1820, 0x1878), [], "᠐᠑᠒᠓᠔᠕᠖᠗᠘᠙"),
    "cherokee": (letters(0x13A0, 0x13F5) + letters(0xAB70, 0xABBF), [], "0123456789"),
    "math_alnum": (letters(0x1D400, 0x1D7CB), [], "𝟎𝟏𝟐𝟑𝟒𝟓𝟔𝟕𝟖𝟗"),
}
PUNCT = list(".,;:!?-()\"'«»“”‘’—…/[]") + ["。", "、", "，", "「", "」", "،", "؟", "।", "॥", "፡", "።", "·"]
SPACES = [" "] * 30 + ["\n", "\n\n", "\t", " ", "　", " \n", "\r\n", "  "]


def prose(rng: random.Random, script: str, size: int) -> str:
    alpha, marks, digits = SCRIPTS[script]
    out, n = [], 0
    while n < size:
        k = rng.randint(1, 12)
        w = []
        for _ in range(k):
            w.append(rng.choice(alpha))
            if marks and rng.random() < 0.35:
                w.append(rng.choice(marks))
        if rng.random() < 0.05:
            w = [rng.choice(digits) for _ in range(rng.randint(1, 6))]
        if rng.random() < 0.03:
            w = [rng.choice(letters(0x61, 0x7A)) for _ in range(rng.randint(2, 9))]  # a Latin word inside
        word = "".join(w)
        if rng.random() < 0.15:
            word += rng.choice(PUNCT)
        if rng.random() < 0.05:
            word = rng.choice(PUNCT) + word
        out.append(word)
        out.append(rng.choice(SPACES))
        n += len(word) + 1
    return "".join(out)


EMOJI = ["😀", "👍", "👍🏽", "👨‍👩‍👧‍👦", "🏳️‍🌈", "🇩🇪", "🇯🇵", "🇺🇸", "❤️", "❤", "1️⃣", "#️⃣", "*️⃣", "🧑🏿‍💻", "👩‍❤️‍👨",
         "🫠", "🦀", "🐍", "✅", "⚠️", "©️", "™", "🔥🔥🔥", "🏴󠁧󠁢󠁳󠁣󠁴󠁿", "🤷‍♂️", "☺︎", "🀄", "🃏", "‍", "️", "︎"]


def emoji_text(rng: random.Random, size: int) -> str:
    out, n = [], 0
    words = ["ok", "done", "Fix", "build", "test", "x", "über", "日本", "42", "", "", "README", "iOS"]
    while n < size:
        piece = rng.choice(EMOJI) if rng.random() < 0.6 else rng.choice(words)
        out.append(piece)
        out.append(rng.choice(["", "", " ", " ", "\n", "!", ", ", "/"]))
        n += len(piece) + 1
    return "".join(out)


MARKS = letters(0x300, 0x36F, "M") + ["⃣", "ั", "ि", "॑", "ִ", "᪰", "︠", "\U0001e000", "️"]


def combining_text(rng: random.Random, size: int) -> str:
    bases = list("aeiouAZnN09 .!-_'\n\t/") + ["é", "É", "中", "😀", "ß", " ", "٣", "Ⅻ", "½", "ǅ", "ʰ"]
    out, n = [], 0
    while n < size:
        out.append(rng.choice(bases) if rng.random() < 0.7 else "")
        for _ in range(rng.choice([0, 1, 1, 2, 3, 8])):
            out.append(rng.choice(MARKS))
        n += 3
    return "".join(out)


WORDS = ["get", "set", "http", "request", "xml", "json", "id", "url", "parse", "token", "value", "max", "min", "i",
         "a", "html", "io", "api", "v2", "über", "straße", "naïve", "café", "data", "x", "y", "z", "id3", "utf8"]


def identifier(rng: random.Random) -> str:
    ws = [rng.choice(WORDS) for _ in range(rng.randint(1, 5))]
    style = rng.randrange(7)
    if style == 0:
        return "".join(w.capitalize() for w in ws)                      # PascalCase
    if style == 1:
        return ws[0] + "".join(w.capitalize() for w in ws[1:])           # camelCase
    if style == 2:
        return "_".join(ws)                                              # snake_case
    if style == 3:
        return "_".join(w.upper() for w in ws)                           # SCREAMING_CASE
    if style == 4:
        return "".join(w.upper() if rng.random() < 0.5 else w.capitalize() for w in ws)   # XMLHttpRequest
    if style == 5:
        return "-".join(ws) + rng.choice(["", "()", "[0]", "->next", "::new", "/", "/*", "//"])
    return "".join(rng.choice([w, w.upper(), w.title(), w[::-1]]) for w in ws) + str(rng.randrange(1000))


def identifiers_text(rng: random.Random, size: int) -> str:
    out, n = [], 0
    while n < size:
        w = identifier(rng)
        out.append(w)
        out.append(rng.choice([" ", " ", "(", ")", ", ", ".", "\n", "\n    ", " = ", ";\n", "/", " // ", "\r\n"]))
        n += len(w) + 2
    return "".join(out)


# characters the pattern tells apart: upper (Lu, Lt), lower (Ll), caseless letters (Lm, Lo), marks, numbers, each kind
# of white space, \r and \n, '/', punctuation and symbols, ZWJ, emoji, U+FFFD
ALPHABET = (["A", "B", "Z", "É", "Σ", "Ж", "Ⴀ", "Ა", "ǅ", "ᾈ", "Ａ", "\U0001e900"] +
            ["a", "b", "z", "é", "σ", "ж", "ß", "ſ", "ǆ", "ⴀ", "ა", "\U0001e922"] +
            ["中", "ㄱ", "한", "ʰ", "ー", "ا", "अ", "ª", "\U0001e5d0", "ࢨ"] +
            ["́", "̈", "ि", "️", "⃣", "ࢗ", "ं"] +
            ["0", "7", "٣", "५", "Ⅻ", "½", "²", "\U00010d40"] +
            [" ", " ", " ", "  ", "\t", "\n", "\n", "\r", "\r\n", "\x0b", "\x0c", "\x1c", "\x85", " ", " ",
             " ", " ", " ", " ", "　"] +
            ["'", "!", ".", ",", "-", "_", "(", ")", "<", ">", "|", "/", "/", "\\", "{", "}", "[", "]", "\"", "#",
             "@", "$", "€", "©", "‍", "​", "😀", "🇩🇪", "�", "\x00", "\x7f", ""])


def short_random(rng: random.Random, alphabet: list[str], lo: int, hi: int) -> str:
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(lo, hi)))


def whitespace_text(rng: random.Random) -> str:
    ws = [" ", "\t", "\n", "\r", "\r\n", "\x0b", "\x0c", "\x85", " ", " ", "　", " ", "/"]
    tail = ["", "x", "Word", "WORD", "1", "!", "'s", "é", "́", "中", " x", "  ", "<|im_end|>", "/", "//", "[INST]"]
    return rng.choice(tail) + "".join(rng.choice(ws) for _ in range(rng.randint(1, 12))) + rng.choice(tail)


def specials_text(rng: random.Random, names: list[str]) -> str:
    near = ["<|im_end", "<|im_end|", "im_end|>", "<think", "</think >", "<<|im_start|>>", "<SPECIAL_1000>",
            "<SPECIAL_018>", "<SPECIAL_", "<tool_call>>", "<|IM_END|>", "< think>", "<>", "<|>", "[INST", "[/INST]]",
            "[[INST]]", "[INST ]", "<s><s>", "</s >", "<unk>x", "[TOOL_CALLS]x", "<tool_call>\n<function=f>\n",
            "[", "]", "<", ">", "[AVAILABLE_TOOLS", "<|endoftext|>", "<function=x>", "</tool_response>"]
    parts = []
    for _ in range(rng.randint(1, 12)):
        r = rng.random()
        if r < 0.35:
            parts.append(rng.choice(names))
        elif r < 0.55:
            parts.append(rng.choice(near))
        else:
            parts.append(short_random(rng, ALPHABET, 0, 8))
    return "".join(parts)


def corrupt(rng: random.Random, data: bytes) -> bytes:
    bad = [b"\x80", b"\xbf", b"\xc0", b"\xc1\xbf", b"\xc2", b"\xe0\x80", b"\xe0\x9f\xbf", b"\xe2\x82", b"\xed\xa0\x80",
           b"\xed\xbf\xbf", b"\xef\xbf", b"\xf0\x8f\xbf\xbf", b"\xf0\x9f", b"\xf0\x9f\x98", b"\xf4\x90\x80\x80",
           b"\xf5", b"\xf8\x88\x80\x80\x80", b"\xfe", b"\xff", b"\xc3\x28", b"\xe2\x28\xa1", b"\xf0\x28\x8c\xbc"]
    out = bytearray(data)
    for _ in range(rng.randint(1, 6)):
        at = rng.randint(0, len(out))
        out[at:at] = rng.choice(bad)
    if rng.random() < 0.3 and out:
        del out[rng.randint(0, len(out) - 1)]  # may cut a character in two
    return bytes(out)


def build_cases(ref: Ref) -> list[tuple[str, bytes]]:
    rng = random.Random(20261222)
    cases: list[tuple[str, bytes]] = []
    cases += repo_sources()
    cases += basalt_texts()
    for script in SCRIPTS:
        cases.append(("prose:" + script, prose(rng, script, 6000 if script != "latin" else 30000).encode("utf-8")))
    cases.append(("emoji", emoji_text(rng, 20000).encode("utf-8")))
    cases.append(("combining", combining_text(rng, 20000).encode("utf-8")))
    cases.append(("identifiers", identifiers_text(rng, 60000).encode("utf-8")))
    for i in range(3000):
        cases.append((f"identifier:{i}", identifier(rng).encode("utf-8")))
    for i in range(20000):
        cases.append((f"alphabet:{i}", short_random(rng, ALPHABET, 1, 24).encode("utf-8")))
    for i in range(2000):
        cases.append((f"whitespace:{i}", whitespace_text(rng).encode("utf-8")))
    for i in range(1500):
        cases.append((f"special:{i}", specials_text(rng, ref.added).encode("utf-8")))
    cases.append(("special:all", "".join(ref.added).encode("utf-8")))
    cases.append(("special:all-spaced", " ".join(ref.added).encode("utf-8")))
    runs = ["a", "A", "Z", "é", "É", "中", " ", "\n", "\t", "\r\n", "!", "1", "ab", "aB", "Ab", "AB", "́", "ſ", "xyz ",
            "😀", " a", "'s", "　", "-", "0x", "<|", "á", "/", "/\n", "aa", "aaa", "ǅ", "ʰ"]
    for ch in runs:
        for count in (63, 64, 65, 129, 1000, 2500):
            cases.append((f"run:{count}x{ch!r}", (ch * count).encode("utf-8")))
    for n in (65, 100, 300, 1000, 2000, 4000):  # one long piece of random letters each: the heap merge
        cases.append((f"letters:{n}", "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(n)).encode()))
        cases.append((f"Letters:{n}", "".join(rng.choice("aAbBeEiInNoOsStT") for _ in range(n)).encode()))
        cases.append((f"LETTERS:{n}", "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(n)).encode()))
        cases.append((f"hanzi:{n}", "".join(rng.choice("的一是不了人我在有他这中大来上国个到说们为子和你地出道") for _ in range(n)).encode()))
        cases.append((f"symbols:{n}", "".join(rng.choice("=-+*/<>!&|^~%") for _ in range(n)).encode()))
        cases.append((f"abab:{n}", "".join(rng.choice(["a", "b", "ab", "ba", "aa"]) for _ in range(n // 2)).encode()))
    # every 32nd code point, separated by nothing or a space (surrogates left out: not encodable)
    cps = [c for c in range(0, 0x110000, 32) if not 0xD800 <= c < 0xE000]
    for sep in ("", " "):
        cases.append((f"codepoints:{sep!r}", sep.join(chr(c) for c in cps).encode("utf-8")))
    # invalid UTF-8
    valid = [d for _, d in cases if len(d) < 400]
    for i in range(1500):
        cases.append((f"invalid:{i}", corrupt(rng, rng.choice(valid))))
    for i in range(500):
        n = rng.randint(1, 300)
        if i % 2:
            data = bytes(rng.randrange(256) for _ in range(n))
        else:  # mostly ASCII with some high bytes
            data = bytes(rng.randrange(128) if rng.random() < 0.8 else rng.randrange(128, 256) for _ in range(n))
        cases.append((f"bytes:{i}", data))
    cases.append(("bytes:64k", bytes(rng.randrange(256) for _ in range(65536))))
    return cases


def build_streams(ref: Ref) -> list[tuple[list[int], bytes]]:
    rng = random.Random(7)
    high = [ref.byte_id[b] for b in range(0x80, 0x100)]
    out = []
    for i in range(3000):
        n = rng.randint(1, 40)
        ids = []
        for _ in range(n):
            r = rng.random()
            if r < 0.4:
                ids.append(rng.choice(high))
            elif r < 0.9:
                ids.append(rng.randrange(len(ref.added), len(ref.token)))
            elif r < 0.95:
                ids.append(rng.randrange(len(ref.added)))
            else:
                ids.append(ref.byte_id[rng.randrange(128)])
        data = b"".join(ref.token[t] for t in ids)
        out.append((ids, data.decode("utf-8", "replace").encode("utf-8")))
    return out


def class_runs() -> list[tuple[int, int]]:
    props = {k: probe(p) for k, p in ((1, r"[\p{Lu}\p{Lt}]"), (2, r"\p{Ll}"), (3, r"[\p{Lm}\p{Lo}]"), (4, r"\p{M}"),
                                      (5, r"\p{N}"), (6, r"\s"))}
    runs, last = [], -1
    for c in range(0x110000):
        k = next((k for k, s in props.items() if c in s), 0)
        if k != last:
            runs.append((c, k))
            last = k
    return runs


def main() -> int:
    t0 = time.perf_counter()
    ref = Ref(MODEL)
    cases = build_cases(ref)
    texts = [d.decode("utf-8", "replace") for _, d in cases]
    plain = ref.encode(texts, False)
    special = ref.encode(texts, True)
    blob = bytearray(b"FP4TOKG2")
    blob += struct.pack("<I", len(cases))
    n_text = n_ids = n_special = 0
    for (name, data), p, s in zip(cases, plain, special):
        differ = s != p
        nb = name.encode("utf-8")
        blob += struct.pack("<BI", 1 if differ else 0, len(nb)) + nb + struct.pack("<I", len(data)) + data
        blob += struct.pack("<I", len(p)) + leb128(p)
        if differ:
            blob += struct.pack("<I", len(s)) + leb128(s)
            n_special += 1
        n_text += len(data)
        n_ids += len(p)
    streams = build_streams(ref)
    blob += struct.pack("<I", len(streams))
    for ids, text in streams:
        blob += struct.pack("<I", len(ids)) + leb128(ids) + struct.pack("<I", len(text)) + text
    runs = class_runs()
    blob += struct.pack("<I", len(runs))
    for c, k in runs:
        blob += struct.pack("<IB", c, k)
    OUT.write_bytes(bytes(blob))
    print(f"tokenizers {tokenizers.__version__}: {len(cases)} texts, {n_text} bytes, {n_ids} tokens ({n_special} texts "
          f"differ with added tokens), {len(streams)} id streams, {len(runs)} class runs -> {OUT.name} {len(blob)} bytes, "
          f"{time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
