# Writes the README's title (title.svg): the mark at the left, as tall as both lines; "Nibbler" in GitHub's heading
# face and colour with the engine's description beside it, smaller and muted on the same baseline; below, smaller
# and muted, what it runs and on which chip. An image because GitHub's README HTML keeps no colours or font sizes.
# The text colours follow the viewer's light or dark theme (GitHub's fg.default, fg.muted and, for the tag,
# attention.fg); the mark keeps its accent (mark.py). Widths are Segoe UI's, measured, with room for wider system
# faces. Change a line here, rerun:
#   python docs/readme/title.py docs/readme/title.svg
import importlib.util
import math
import os
import sys

NAME = "Nibbler-Cascade"
WHAT = "NVFP4 MoE inference engine"
TAG = "PREVIEW"                                # after the description; remove it when the server is no preview any more
RUNS = ("for two laptops \u00b7 RTX Spark N1X and RTX 4070 (8 GB) \u00b7 "
        "nvidia/Nemotron-Labs-Cascade-3-30B-A3B")   # the machines, and the model it runs

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"  # GitHub's
SIZE_NAME, SIZE_WHAT, SIZE_RUNS = 32, 22, 17   # GitHub's h1 is 32 px; the rest sits below it
SIZE_TAG, SPACE_TAG = 13, 1.5                  # the tag: small letter-spaced capitals, as the headings in stats.py's pictures
CAP = 0.70                                     # Segoe UI's capital height per size
TOP = 4                                        # room above the capitals
GAP_LINES = 26                                 # baseline to baseline
GAP_MARK, GAP_WHAT, GAP_TAG = 14, 11, 14       # mark to text, name to description, description to tag
ROOM = 1.10                                    # wider faces than Segoe UI (San Francisco, Noto) still fit

# Segoe UI widths at the sizes above: semibold for the name, regular for the rest. Measured with a browser's canvas
# measureText (headless Edge; it gave Nibbler's old lines 108.7 / 279.2 / 605.2 where PIL's getlength gave 108 / 279 /
# 615), the last line raised by those 1.6 %. The tag: PIL's getlength plus
# its letter spacing.
WIDTH = {NAME: 239.0, WHAT: 283.0, RUNS: 758.0, TAG: 65.5}


def load_mark():
    spec = importlib.util.spec_from_file_location("mark", os.path.join(os.path.dirname(os.path.abspath(__file__)), "mark.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def title_svg():
    mark = load_mark()
    base1 = TOP + round(CAP * SIZE_NAME)
    base2 = base1 + GAP_LINES
    side = base2 - TOP                      # the mark spans the capitals of line 1 to the baseline of line 2
    x = side + GAP_MARK
    line1 = WIDTH[NAME] + GAP_WHAT + WIDTH[WHAT] + GAP_TAG + WIDTH[TAG]
    width = math.ceil(x + ROOM * max(line1, WIDTH[RUNS]))
    height = base2 + round(0.25 * SIZE_RUNS)  # descenders of line 2
    inner = mark.mark_svg(mark.ACCENT).strip()
    full = mark.MARGIN + mark.CELL + mark.GAP + mark.CELL - mark.MARGIN
    inner = inner.replace(f'width="{full}" height="{full}"', f'x="0" y="{TOP}" width="{side}" height="{side}"', 1)
    label = f"{NAME} (Preview), {WHAT} {RUNS}"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{label}">'
        '<style>.p{fill:#1f2328}.s{fill:#59636e}.t{fill:#9a6700}'
        '@media (prefers-color-scheme:dark){.p{fill:#f0f6fc}.s{fill:#9198a1}.t{fill:#d29922}}</style>'
        f'{inner}'
        f'<text x="{x}" y="{base1}" font-family="{FONT}">'
        f'<tspan class="p" font-size="{SIZE_NAME}" font-weight="600">{NAME}</tspan>'
        f'<tspan class="s" dx="{GAP_WHAT}" font-size="{SIZE_WHAT}">{WHAT}</tspan>'
        f'<tspan class="t" dx="{GAP_TAG}" font-size="{SIZE_TAG}" font-weight="600" letter-spacing="{SPACE_TAG}">{TAG}</tspan></text>'
        f'<text class="s" x="{x}" y="{base2}" font-family="{FONT}" font-size="{SIZE_RUNS}">{RUNS}</text>'
        '</svg>\n')


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
        f.write(title_svg())
