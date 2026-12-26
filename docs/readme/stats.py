# Writes the scoreboards of the README and BENCHMARKS.md, one picture for each laptop, and the checkpoint's card: flat
# tiles on the banner's dark band. A scoreboard says which laptop it is and what the engine does with it, then the best
# numbers of the latest benchmark, each keyed by its series colour as on the dashboard (writing blue, reading orange).
# The N1X's numbers are the better of two runs of the released 0.4.12 on 2026-12-25 (BENCHMARKS.md has every one), the RTX
# 4070 laptop's the means of two runs of 0.4.14 on 2026-12-26 (README.md, "New in 0.4.14"). Change them here and run it
# again; the second line prints the pictures' alt texts for the two .md files. The Nibbler App's README shows both
# scoreboards too (its docs/readme/stats-cascade-*.svg): copy them there.
#   python docs/readme/stats.py docs/readme
#   python docs/readme/stats.py --alt
import os
import sys
from xml.sax.saxutils import escape

BOARDS = {
    "stats-n1x.svg": {
        "head": ("RTX SPARK N1X", "a laptop chip with unified memory: the whole model is on the GPU"),
        "info": [  # big text, small text after it, what, detail
            ("N1X", "RTX Spark", "Blackwell GPU, 48 SMs (sm_121a)", "and 20 Arm cores, Windows 11 on Arm"),
            ("128", "GB", "LPDDR5X, shared with Windows", "64 GB are the GPU's share, 272 GB/s"),
            ("2,944", "experts", "all of them on the GPU", "none on the cores, none streamed"),
            ("256K", "context", "about 20 GB of GPU memory", "ready in 8 s"),
        ],
        "tiles": [  # big number, unit, what, detail, series
            ("848", "tok/s", "rewriting a file", "800 editing one, 819 in a 40K context", "write"),
            ("143", "tok/s", "writing new code", "166 with the draft model", "write"),
            ("301", "tok/s", "eight requests at once", "all together, new code; 256 with four", "write"),
            ("19,799", "tok/s", "reading an 8K prompt", "app's test, --prompt-4bit; 15,981 in cbench, default", "read"),
            ("0.19", "s", "to an agent's next answer", "app's test: 340 to 1,320 new tokens a step", "read"),
            ("0.06", "s", "to the first token", "0.50 s after an 8K prompt", "read"),
        ],
    },
    "stats-rtx4070.svg": {
        "head": ("RTX 4070 LAPTOP", "8 GB of GPU memory for a 20.9 GB model: GPU, CPU cores and PCIe share the work"),
        "info": [
            ("RTX 4070", "8 GB", "laptop GPU (Ada, sm_89)", "5.8 GB used, PCIe 4.0 x8"),
            ("i7-13800H", "", "6 P-cores + 8 E-cores, AVX-VNNI", "compute the experts the GPU lacks"),
            ("64", "GB", "DDR5-5200 system memory", "12.5 GB of it pinned for experts"),
            ("853", "experts", "of 2,944 on the GPU, 64K context", "the most used ones, chosen as it writes"),
        ],
        "tiles": [
            ("506", "tok/s", "rewriting a file", "524 editing one, 563 in a 40K context", "write"),
            ("98", "tok/s", "writing new code", "about 4x Magnitude, 2x llama.cpp; prose 101", "write"),
            ("103", "tok/s", "thinking, then code", "119 with the draft model", "write"),
            ("4,597", "tok/s", "reading an 8K prompt", "3,785 at 60K", "read"),
            ("5.0", "s", "for a whole rewrite", "a header file read and written; 11.9 s with 0.4.13", "write"),
            ("1.7", "s", "to the first token after an 8K prompt", "0.15 s with a short prompt, 0.4.12", "read"),
        ],
    },
}
CHECKPOINT = ("THE CHECKPOINT BOTH RUN", "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
              "Xylolabs' NVFP4 build (ModelOpt): routed experts in NVFP4, the rest BF16 \u00b7 OpenMDW 1.1")
SCORES = [("31.6 B", "parameters", "3.2 B active per token"), ("20.9 GB", "the checkpoint", "5 shards, loads in 6-10 s")]
SERIES = {"write": "#338ced", "read": "#e76624"}   # src/server/dashboard.html --write, --read
NVIDIA, NEUTRAL = "#76b900", "#9c9c9c"
BAND, SURFACE, INK, INK2 = "#111111", "#191919", "#efefef", "#9c9c9c"
W, PAD, GAP = 1120, 24, 16
HEAD_H, INFO_H, TILE_H, CP_H = 26, 101, 126, 101
SANS = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"


def words(*parts):
    return " ".join(p for p in parts if p)


def board_label(b):
    return (f"Nibbler-Cascade on the {b['head'][0]}, {b['head'][1]}. "
            + "; ".join(words(big, small, what) for big, small, what, _ in b["info"]) + ". Speeds: "
            + "; ".join(words(n, u, w) + (f" ({d})" if d else "") for n, u, w, d, _ in b["tiles"]))


def checkpoint_label():
    return f"The checkpoint: {CHECKPOINT[1]}, {CHECKPOINT[2]}; " + "; ".join(f"{n} {w}" for n, w, _ in SCORES)


def card(s, x, y, w, h, accent):
    s.append(f'<rect x="{x + 0.5:.1f}" y="{y + 0.5:.1f}" width="{w - 1:.1f}" height="{h - 1:.1f}" rx="8" fill="{SURFACE}" '
             'stroke="#ffffff" stroke-opacity="0.1"/>')
    s.append(f'<rect x="{x:.1f}" y="{y + 12:.1f}" width="3" height="{h - 24:.1f}" fill="{accent}"/>')


def picture(height, label, draw):
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" role="img" '
         f'aria-label="{escape(label, {chr(34): "&quot;"})}">',
         f'<rect width="{W}" height="{height}" rx="14" fill="{BAND}"/>', f'<g font-family="{SANS}">']
    draw(s)
    s += ['</g>', '</svg>']
    return "\n".join(s) + "\n"


def draw_board(b):
    def draw(s):
        name, line = b["head"]
        s.append(f'<text x="{PAD}" y="{PAD + 13}" font-size="13" font-weight="600" letter-spacing="1.5" fill="{NVIDIA}">'
                 f'{escape(name)}<tspan font-weight="400" letter-spacing="0" font-size="14" fill="{INK2}" dx="12">{escape(line)}</tspan></text>')
        # The laptop: four cards across.
        y = PAD + HEAD_H
        w = (W - 2 * PAD - 3 * GAP) / 4
        for i, (big, small, what, detail) in enumerate(b["info"]):
            x = PAD + i * (w + GAP)
            card(s, x, y, w, INFO_H, NEUTRAL)
            tail = f'<tspan font-size="18" font-weight="400" fill="{INK2}" dx="7">{escape(small)}</tspan>' if small else ""
            s.append(f'<text x="{x + 20:.1f}" y="{y + 46:.1f}" font-size="30" font-weight="600" fill="{INK}">{escape(big)}{tail}</text>')
            s.append(f'<text x="{x + 20:.1f}" y="{y + 71:.1f}" font-size="14" fill="{INK}">{escape(what)}</text>')
            s.append(f'<text x="{x + 20:.1f}" y="{y + 89:.1f}" font-size="12" fill="{INK2}">{escape(detail)}</text>')
        # The speeds: three by two.
        y0 = y + INFO_H + GAP
        w = (W - 2 * PAD - 2 * GAP) / 3
        for i, (num, unit, what, detail, series) in enumerate(b["tiles"]):
            c, r = i % 3, i // 3
            x, y = PAD + c * (w + GAP), y0 + r * (TILE_H + GAP)
            card(s, x, y, w, TILE_H, SERIES[series])
            s.append(f'<text x="{x + 22:.1f}" y="{y + 60:.1f}" font-size="44" font-weight="600" fill="{INK}">{escape(num)}'
                     f'<tspan font-size="18" font-weight="400" fill="{INK2}" dx="8">{unit}</tspan></text>')
            s.append(f'<text x="{x + 22:.1f}" y="{y + 90:.1f}" font-size="15" fill="{INK}">{escape(what)}</text>')
            s.append(f'<text x="{x + 22:.1f}" y="{y + 113:.1f}" font-size="13" fill="{INK2}">{escape(detail)}</text>')
    return draw


def draw_checkpoint(s):
    sw = 184
    cw = W - 2 * PAD - 2 * (sw + GAP)
    card(s, PAD, PAD, cw, CP_H, NVIDIA)
    kicker, name, note = CHECKPOINT
    s.append(f'<text x="{PAD + 22}" y="{PAD + 38}" font-size="13" font-weight="600" letter-spacing="1.5" fill="{NVIDIA}">{escape(kicker)}</text>')
    s.append(f'<text x="{PAD + 22}" y="{PAD + 68}" font-size="28" font-weight="600" fill="{INK}">{escape(name)}</text>')
    s.append(f'<text x="{PAD + 22}" y="{PAD + 90}" font-size="13" fill="{INK2}">{escape(note)}</text>')
    for i, (num, what, detail) in enumerate(SCORES):
        x = PAD + cw + GAP + i * (sw + GAP)
        card(s, x, PAD, sw, CP_H, NVIDIA)
        s.append(f'<text x="{x + 20}" y="{PAD + 48}" font-size="34" font-weight="600" fill="{INK}">{escape(num)}</text>')
        s.append(f'<text x="{x + 20}" y="{PAD + 72}" font-size="14" fill="{INK}">{escape(what)}</text>')
        s.append(f'<text x="{x + 20}" y="{PAD + 90}" font-size="12" fill="{INK2}">{escape(detail)}</text>')


if __name__ == "__main__":
    if sys.argv[1] == "--alt":
        sys.stdout.reconfigure(encoding="utf-8")
        for name, b in BOARDS.items():
            print(f"{name}: {board_label(b)}")
        print(f"checkpoint.svg: {checkpoint_label()}")
        sys.exit(0)
    pictures = {name: picture(2 * PAD + HEAD_H + INFO_H + 2 * TILE_H + 2 * GAP, board_label(b), draw_board(b))
                for name, b in BOARDS.items()}
    pictures["checkpoint.svg"] = picture(2 * PAD + CP_H, checkpoint_label(), draw_checkpoint)
    for name, svg in pictures.items():
        with open(os.path.join(sys.argv[1], name), "w", encoding="utf-8", newline="\n") as f:
            f.write(svg)
