"""Takes the texts out of a public copy's tests/text/golden.bin that must not be published (export.ps1 runs it).

    python -I clean_golden.py <the copy's folder>        (NIBBLER_PRIVATE_RX: the private strings, a regex;
                                                          NIBBLER_PUBLIC_NAMES: names it ignores, one per line)

golden.bin holds this repository's own texts with the reference tokenizer's ids. A text goes when it holds a private
string (this machine's paths) or is of a file the copy leaves out. The others stay byte for byte, so every id left is
still the reference's own, and no tokenizer is needed here. The format is make_golden.py's.
"""
import os
import re
import struct
import sys
from pathlib import Path

copy = Path(sys.argv[1])
path = copy / "tests" / "text" / "golden.bin"
private = re.compile(os.environ["NIBBLER_PRIVATE_RX"].encode("utf-8"))
public = [n.encode() for n in os.environ.get("NIBBLER_PUBLIC_NAMES", "").split("\n") if n]
data = path.read_bytes()
at = 0


def u32() -> int:
    global at
    v = struct.unpack_from("<I", data, at)[0]
    at += 4
    return v


def blob() -> bytes:
    global at
    n = u32()
    at += n
    return data[at - n:at]


def ids() -> None:
    global at
    for _ in range(u32()):
        while data[at] >= 0x80:
            at += 1
        at += 1


if data[:8] != b"FP4TOKG2":
    sys.exit("golden.bin: not the format this script knows")
at = 8
count = u32()
kept, private_n, left_out = [], 0, 0
for _ in range(count):
    start = at
    flags = data[at]
    at += 1
    name = blob()
    text = blob()
    ids()
    if flags & 1:
        ids()
    seen = name + b"\n" + text
    for n in public:
        seen = seen.replace(n, b"")
    if private.search(seen):
        private_n += 1
    elif name.startswith(b"file:") and not (copy / name[5:].decode("utf-8")).is_file():
        left_out += 1
    else:
        kept.append(data[start:at])
path.write_bytes(data[:8] + struct.pack("<I", len(kept)) + b"".join(kept) + data[at:])
print(f"{len(kept)} of {count} texts kept; out: {private_n} with private strings, {left_out} of files not published")
