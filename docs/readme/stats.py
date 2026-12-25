# Writes the Cascade fork's README scoreboard (stats.svg): one picture of flat tiles on the banner's dark band. On top
# what it runs (the model, the laptop's GPU, CPU and memory), then the best numbers of the latest benchmark, each keyed
# by its series colour as on the dashboard (writing blue, reading orange), and at the bottom the checkpoint.
# The numbers are the better of the two runs of tools/cbench.py on 2026-12-23 (BENCHMARKS.md), the comparisons
# Magnitude 0.3.48 (2026-12-22) and llama.cpp (2026-12-21) as measured on the same laptop (BENCHMARKS.md "Against
# other engines"). Change them here and run it again (python docs/readme/stats.py docs/readme/stats.svg).
import sys
from xml.sax.saxutils import escape

out = sys.argv[1]
INFO = [  # big text, small text after it, what, detail
    ("Cascade-3", "30B-A3B", "NVIDIA's Nemotron-Labs MoE model", "Mamba-2, 6 attention layers, 128 experts"),
    ("RTX 4070", "8 GB", "laptop GPU (Ada, sm_89)", "5.8 GB used, PCIe 4.0 x8"),
    ("i7-13800H", "", "6 P-cores + 8 E-cores, AVX-VNNI", "compute the experts the GPU lacks"),
    ("64", "GB", "DDR5-5200 system memory", "12.5 GB of it pinned for experts"),
]
TILES = [  # big number, unit, what, detail, series
    ("180", "tok/s", "rewriting or editing a file", "5.6x / 8.0x Magnitude; 162 in a 40K context", "write"),
    ("101", "tok/s", "writing new code", "4.0x Magnitude, 2x llama.cpp", "write"),
    ("113", "tok/s", "thinking, then code", "3,072 tokens; prose 100 tok/s", "write"),
    ("6,901", "tok/s", "reading an 8K prompt", "6,667 at 32K, 6,162 at 60K; Magnitude 2,064", "read"),
    ("3.4", "s", "reading five agent turns", "1.6-2.7K new tokens each, 13K in the end", "read"),
    ("0.15", "s", "to the first token", "1.20 s after an 8K prompt", "read"),
]
CHECKPOINT = ("THE CHECKPOINT IT RUNS", "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
              "Xylolabs' NVFP4 build (ModelOpt): routed experts in NVFP4, the rest BF16 \u00b7 OpenMDW 1.1")
SCORES = [("31.6 B", "parameters", "3.2 B active per token"), ("20.9 GB", "the checkpoint", "5 shards, loads in 10 s")]
SERIES = {"write": "#338ced", "read": "#e76624"}   # src/server/dashboard.html --write, --read
NVIDIA, NEUTRAL = "#76b900", "#9c9c9c"
BAND, SURFACE, INK, INK2 = "#111111", "#191919", "#efefef", "#9c9c9c"
W, PAD, GAP = 1120, 24, 16
INFO_H, TILE_H, CP_H = 101, 126, 101
H = 2 * PAD + INFO_H + 2 * TILE_H + CP_H + 3 * GAP
SANS = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"


def card(s, x, y, w, h, accent):
    s.append(f'<rect x="{x + 0.5:.1f}" y="{y + 0.5:.1f}" width="{w - 1:.1f}" height="{h - 1:.1f}" rx="8" fill="{SURFACE}" '
             'stroke="#ffffff" stroke-opacity="0.1"/>')
    s.append(f'<rect x="{x:.1f}" y="{y + 12:.1f}" width="3" height="{h - 24:.1f}" fill="{accent}"/>')


label = ("Nibbler-Cascade: " + "; ".join(" ".join(p for p in (a, b, c) if p) for a, b, c, _ in INFO) + ". Speeds: "
         + "; ".join(f"{n} {u} {w}" for n, u, w, _, _ in TILES) + f". The checkpoint: {CHECKPOINT[1]}, {CHECKPOINT[2]}; "
         + "; ".join(f"{n} {w}" for n, w, _ in SCORES))
s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
     f'aria-label="{escape(label)}">']
s.append(f'<rect width="{W}" height="{H}" rx="14" fill="{BAND}"/>')
s.append(f'<g font-family="{SANS}">')

# What it runs: four cards across.
y = PAD
w = (W - 2 * PAD - 3 * GAP) / 4
for i, (big, small, what, detail) in enumerate(INFO):
    x = PAD + i * (w + GAP)
    card(s, x, y, w, INFO_H, NEUTRAL)
    tail = f'<tspan font-size="18" font-weight="400" fill="{INK2}" dx="7">{escape(small)}</tspan>' if small else ""
    s.append(f'<text x="{x + 20:.1f}" y="{y + 46:.1f}" font-size="30" font-weight="600" fill="{INK}">{escape(big)}{tail}</text>')
    s.append(f'<text x="{x + 20:.1f}" y="{y + 71:.1f}" font-size="14" fill="{INK}">{escape(what)}</text>')
    s.append(f'<text x="{x + 20:.1f}" y="{y + 89:.1f}" font-size="12" fill="{INK2}">{escape(detail)}</text>')

# The speeds: three by two.
y0 = PAD + INFO_H + GAP
w = (W - 2 * PAD - 2 * GAP) / 3
for i, (num, unit, what, detail, series) in enumerate(TILES):
    c, r = i % 3, i // 3
    x, y = PAD + c * (w + GAP), y0 + r * (TILE_H + GAP)
    card(s, x, y, w, TILE_H, SERIES[series])
    s.append(f'<text x="{x + 22:.1f}" y="{y + 60:.1f}" font-size="44" font-weight="600" fill="{INK}">{escape(num)}'
             f'<tspan font-size="18" font-weight="400" fill="{INK2}" dx="8">{unit}</tspan></text>')
    s.append(f'<text x="{x + 22:.1f}" y="{y + 90:.1f}" font-size="15" fill="{INK}">{escape(what)}</text>')
    s.append(f'<text x="{x + 22:.1f}" y="{y + 113:.1f}" font-size="13" fill="{INK2}">{escape(detail)}</text>')

# NVIDIA's checkpoint: one wide card and its two scores.
y = y0 + 2 * (TILE_H + GAP)
sw = 184
cw = W - 2 * PAD - 2 * (sw + GAP)
card(s, PAD, y, cw, CP_H, NVIDIA)
kicker, name, note = CHECKPOINT
s.append(f'<text x="{PAD + 22}" y="{y + 38}" font-size="13" font-weight="600" letter-spacing="1.5" fill="{NVIDIA}">{escape(kicker)}</text>')
s.append(f'<text x="{PAD + 22}" y="{y + 68}" font-size="28" font-weight="600" fill="{INK}">{escape(name)}</text>')
s.append(f'<text x="{PAD + 22}" y="{y + 90}" font-size="13" fill="{INK2}">{escape(note)}</text>')
for i, (num, what, detail) in enumerate(SCORES):
    x = PAD + cw + GAP + i * (sw + GAP)
    card(s, x, y, sw, CP_H, NVIDIA)
    s.append(f'<text x="{x + 20}" y="{y + 48}" font-size="34" font-weight="600" fill="{INK}">{escape(num)}</text>')
    s.append(f'<text x="{x + 20}" y="{y + 72}" font-size="14" fill="{INK}">{escape(what)}</text>')
    s.append(f'<text x="{x + 20}" y="{y + 90}" font-size="12" fill="{INK2}">{escape(detail)}</text>')

s.append('</g>')
s.append('</svg>')
open(out, 'w', encoding='utf-8', newline='\n').write("\n".join(s) + "\n")
