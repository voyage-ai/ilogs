"""The README's overview figure: Fig. 1 of the compression post (research/compress/index.html) and Fig. 1 of the
classification post (research/classify/index.html) side by side, at the same height and in the posts'
style, as one static SVG (.github/fig_overview.svg; GitHub READMEs cannot show the posts' interactive charts).

Both panels share one x-axis (time per GB of text, log scale) and differ only in their y-axis (compression ratio vs.
classification score), which the figure puts first: each y-axis title is large and in the main color, on a thick green
axis line. Values are the posts' own (each point's hover text), copied below.

Run from the repo root:  python research/readme_overview_fig.py
"""
import math
import re
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / ".github" / "fig_overview.svg"

GREEN, GREEN_D, GREEN_L = "#00684a", "#005239", "#e6f4ec"  # the posts' main color (wp_post.GREEN)
INK, INK_2, INK_3, TRACK = "#212529", "#495057", "#868e96", "#e9ecef"
LIGHT, LIGHT_S = "#b4b9be", "#818588"  # classical / cheap baselines
DARK, DARK_S = "#495057", "#212529"  # language-model / strong baselines

# Compression post, Fig. 1 (desktop chart): "name · ratio Rx · zip T · unzip T per GB" -> x = zip + unzip time.
# (card, style, label or "", text); style "light" = classical baselines, "dark" = language-model baselines.
COMPRESS = [
    ("gzip", "light", "gzip -9", "ratio 3.8x · zip 4.5 s · unzip 290 ms"),
    ("zstd", "light", "zstd -19", "ratio 5.2x · zip 23.3 s · unzip 383 ms"),
    ("xz", "light", "xz -9e", "ratio 5.3x · zip 32.6 s · unzip 735 ms"),
    ("brotli", "light", "", "ratio 5.5x · zip 148 s · unzip 209 ms"),
    ("paq8px", "light", "paq8px -8", "ratio 8.7x · zip 4.1 h · unzip 3.9 h"),
    ("paq8px", "dark", "", "ratio 8.8x · zip 14.2 h · unzip 14.1 h"),
    ("paq8px", "dark", "", "ratio 9.1x · zip 14.9 h · unzip 14.2 h"),
    ("gptzipb", "dark", "gptzip", "ratio 6.0x · zip 16.7 h · unzip 20.9 h"),
    ("gptzipb", "dark", "", "ratio 7.9x · zip 4.4 d · unzip 4.6 d"),
    ("gptzipb", "dark", "", "ratio 9.3x · zip 9.4 d · unzip 10 d"),
    ("tufazip", "dark", "", "ratio 6.8x · zip 11 d · unzip 11 d"),
    ("nacrith", "dark", "", "ratio 8.9x · zip 3.8 d · unzip 3.8 d"),
    ("cmix", "dark", "cmix", "ratio 9.4x · zip 18.6 h · unzip 17.6 h"),
    ("nncp", "dark", "NNCP", "ratio 5.1x · zip 15.4 h · unzip 15.6 h"),
    ("ts_zip", "dark", "", "ratio 6.0x · zip 18.6 h · unzip 16.7 h"),
    ("trace", "dark", "", "ratio 4.1x · zip 6.2 h · unzip 7.4 h"),
    ("statesmix", "dark", "", "ratio 5.1x · zip 8.9 h · unzip 6.6 h"),
    ("lstmcompress", "dark", "", "ratio 4.9x · zip 8.0 h · unzip 6.8 h"),
    ("hybridllm", "dark", "", "ratio 9.1x · zip 37 d · unzip 36 d"),
    ("alphazip", "dark", "", "ratio 4.8x · zip 1.0 y · unzip 1.0 y"),
    ("lmic", "dark", "", "ratio 2.6x · zip 36.1 h · unzip 2.7 y"),
    ("llmzip", "dark", "", "ratio 11.8x · zip 92 d · unzip 92 d"),
    ("adams", "dark", "", "ratio 7.8x · zip 5.7 h · unzip 16.0 h"),
    ("llamazip", "dark", "", "ratio 13.4x · zip 25 d · unzip 25 d"),
    ("llamazip", "dark", "", "ratio 15.0x · zip 19 d · unzip 19 d"),
    ("llamazip", "dark", "llama-zip", "ratio 17.9x · zip 26 d · unzip 26 d"),
    ("yan", "dark", "", "ratio 6.5x · zip 2.6 h · unzip 3.0 h"),
    ("yan", "dark", "", "ratio 7.3x · zip 4.3 h · unzip 7.8 h"),
    ("yan", "dark", "Yan et al.", "ratio 10.7x · zip 17.2 h · unzip 25.5 h"),
    ("finezip", "dark", "", "ratio 5.1x · zip 4.5 h · unzip 4.2 h"),
    ("finezip", "dark", "", "ratio 6.2x · zip 12.5 h · unzip 12.1 h"),
    ("finezip", "dark", "", "ratio 7.2x · zip 45.1 h · unzip 44.8 h"),
]
ILOGS = [  # main model (4K-32K-event segments), then the long-window model (--long; 8K-32K)
    "ratio 12.0x · zip 462 s · unzip 11 min", "ratio 12.6x · zip 462 s · unzip 11 min",
    "ratio 12.7x · zip 462 s · unzip 12 min", "ratio 12.8x · zip 463 s · unzip 12 min",
    "ratio 14.1x · zip 24 min · unzip 1.5 h", "ratio 14.6x · zip 26 min · unzip 1.9 h",
    "ratio 15.0x · zip 31 min · unzip 2.7 h"]

# Classification post, Fig. 1: (label, style, score, seconds per GB on 1 CPU core, label offset and anchor).
CLASSIFY = [
    ("Qwen3-Embedding-0.6B", "dark", 77.8, 1622930, (0, -11, "middle")),
    ("MiniLM-L6", "dark", 77.2, 24291, (9, 4, "start")), ("Luxical-Two", "dark", 76.8, 277, (9, 4, "start")),
    ("Shimmer", "dark", 76.6, 13.7, (-9, 4, "end")), ("potion-32M", "dark", 75.4, 16.9, (-9, 4, "end")),
    ("Blink-8M", "dark", 74.4, 12.6, (-9, 4, "end")),
    ("TF-IDF", "light", 76.6, 138, (9, 6, "start")), ("fastText", "light", 76.2, 64, (0, 19, "middle")),
    ("XGBoost", "light", 76.2, 134, (9, 4, "start")), ("Vowpal Wabbit", "light", 75.0, 72, (9, 4, "start"))]  # the post also has Naive Bayes (68.5), left out here (user, 2026-12-22)
CLASSIFY_LINE = ("Blink-8M", "potion-32M", "Shimmer")  # Minish Lab's static models, joined by a line as in the post
CLASSIFY_OURS = ("ilogs-classify", 77.0, 5.4)

UNIT = {"ms": 1e-3, "s": 1, "min": 60, "h": 3600, "d": 86400, "y": 365.25 * 86400}


def secs(t):
    v, u = t.split()
    return float(v) * UNIT[u]


def parse(text):
    r = float(re.search(r"ratio ([\d.]+)x", text).group(1))
    z, u = re.search(r"zip ([\d.]+ \w+) · unzip ([\d.]+ \w+)", text).groups()
    return r, secs(z) + secs(u)


# Layout (px): two equal panels.
W, H = 1040, 420
PW, PH = 400, 270  # plot box
TOP = 70
LEFTS = (88, 608)
X0, X1 = 0.5, 5 * 365.25 * 86400  # shared x range, seconds per GB
XT = [(1, "1 s"), (10, "10 s"), (60, "1 min"), (600, "10 min"), (3600, "1 h"), (86400, "1 d"), (864000, "10 d"),
      (8640000, "100 d")]


def fx(left, s):
    return left + PW * (math.log10(s) - math.log10(X0)) / (math.log10(X1) - math.log10(X0))


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;")


def text(x, y, t, size=12, fill=INK_2, anchor="start", weight=400, halo=True, extra=""):
    h = ' stroke="#fff" stroke-width="3" stroke-linejoin="round" paint-order="stroke"' if halo else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{h}{extra}>{esc(t)}</text>')


def square(x, y, style, size=9):
    f, s = (LIGHT, LIGHT_S) if style == "light" else (DARK, DARK_S)
    return (f'<rect x="{x - size / 2:.1f}" y="{y - size / 2:.1f}" width="{size}" height="{size}" rx="1.5" fill="{f}" '
            f'fill-opacity="{0.6 if style == "light" else 0.85}" stroke="{s}" stroke-width="1.2"/>')


def dot(x, y, r=6.5):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{GREEN}" fill-opacity=".9" stroke="{GREEN_D}" stroke-width="1.5"/>'


def frame(left, n, verb, ytitle, yticks, fy, gid, hw):
    """Grid, axes, heading and the BETTER corner of one panel."""
    o = [f'<defs><radialGradient id="{gid}" cx="{left}" cy="{TOP}" r="170" gradientUnits="userSpaceOnUse">'
         f'<stop offset="0" stop-color="{GREEN}" stop-opacity="0.10"/><stop offset="1" stop-color="{GREEN}" '
         f'stop-opacity="0"/></radialGradient></defs>',
         f'<rect x="{left}" y="{TOP}" width="210" height="170" fill="url(#{gid})"/>']
    for s, lab in XT:
        x = fx(left, s)
        o.append(f'<line x1="{x:.1f}" y1="{TOP}" x2="{x:.1f}" y2="{TOP + PH}" stroke="{TRACK}"/>')
        o.append(text(x, TOP + PH + 16, lab, 11, INK_3, "middle", halo=False))
    for v, lab in yticks:
        y = fy(v)
        o.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + PW}" y2="{y:.1f}" stroke="{TRACK}"/>')
        o.append(text(left - 8, y + 4, lab, 11, INK_3, "end", halo=False))
    o.append(f'<line x1="{left}" y1="{TOP}" x2="{left}" y2="{TOP + PH}" stroke="{GREEN}" stroke-width="2.5"/>')
    o.append(f'<line x1="{left}" y1="{TOP + PH}" x2="{left + PW}" y2="{TOP + PH}" stroke="{INK_3}"/>')
    yc = TOP + PH / 2
    o.append(f'<text transform="translate({left - 52} {yc}) rotate(-90)" text-anchor="middle" font-size="16" '
             f'font-weight="700" fill="{GREEN}">{esc(ytitle)}</text>')
    o.append(text(left + PW / 2, TOP + PH + 36, f"Time per GB of text (log scale, {hw})", 12.5, INK_2,
                  "middle", halo=False))
    o.append(f'<text x="{left + PW / 2:.1f}" y="48" text-anchor="middle" font-size="19" font-weight="800" fill="{INK}">'
             f'{n}. {verb}</text>')
    o.append(text(left + 10, TOP + 16, "BETTER", 10, GREEN, weight=700, halo=False, extra=' letter-spacing="1.2"'))
    return o


def compress_panel(left):
    lo, hi = 2, 20
    fy = lambda r: TOP + PH * (1 - (r - lo) / (hi - lo))
    o = frame(left, 1, "Compress", "Compression ratio", [(v, f"{v}x") for v in (2, 5, 10, 15, 20)], fy, "bc", "GPU")
    pts = [(c, st, lab, *parse(t)) for c, st, lab, t in COMPRESS]
    groups = {}
    for c, st, lab, r, s in pts:
        groups.setdefault(c, []).append((fx(left, s), fy(r)))
    for c in ("gptzipb", "llamazip", "yan", "finezip"):  # each method's sizes joined, as in the post
        o.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in groups[c])}" fill="none" '
                 f'stroke="{DARK}" stroke-width="1.3" stroke-opacity="0.6"/>')
    for c, st, lab, r, s in pts:
        o.append(square(fx(left, s), fy(r), st))
    off = {"gzip -9": (8, 4, "start"), "zstd -19": (0, -9, "middle"), "xz -9e": (8, 13, "start"),
           "paq8px -8": (-8, -8, "end"), "cmix": (8, -8, "start"), "llama-zip": (-9, 4, "end"),
           "Yan et al.": (-9, 4, "end")}
    for c, st, lab, r, s in pts:
        if lab in off:
            dx, dy, a = off[lab]
            o.append(text(fx(left, s) + dx, fy(r) + dy, lab, 11.5, INK_2 if st == "dark" else LIGHT_S, a))
    il = [parse(t) for t in ILOGS]
    o.append(f'<polyline points="{" ".join(f"{fx(left, s):.1f},{fy(r):.1f}" for r, s in il)}" fill="none" '
             f'stroke="{GREEN}" stroke-width="2.6" stroke-linejoin="round"/>')
    for r, s in il:
        o.append(dot(fx(left, s), fy(r), 5))
    o.append(text(fx(left, il[5][1]), fy(il[6][0]) - 16, "ilogs-compress", 13, GREEN, "middle", 700))
    return o


def classify_panel(left):
    lo, hi = 74, 78
    fy = lambda v: TOP + PH * (1 - (v - lo) / (hi - lo))
    o = frame(left, 2, "Classify", "Classification score", [(v, f"{v:g}") for v in (74, 74.5, 75, 75.5, 76, 76.5, 77, 77.5, 78)],
              fy, "bk", "CPU")
    at = {lab: (fx(left, s), fy(v)) for lab, _, v, s, _ in CLASSIFY}
    o.append('<polyline points="' + " ".join(f"{at[n][0]:.1f},{at[n][1]:.1f}" for n in CLASSIFY_LINE)
             + f'" fill="none" stroke="{LIGHT_S}" stroke-width="1.3"/>')
    for lab, st, v, s, (dx, dy, a) in CLASSIFY:
        o.append(square(fx(left, s), fy(v), st, 11))
        o.append(text(fx(left, s) + dx, fy(v) + dy, lab, 12, INK_2 if st == "dark" else LIGHT_S, a))
    lab, v, s = CLASSIFY_OURS
    o.append(dot(fx(left, s), fy(v), 7.5))
    o.append(text(fx(left, s) + 4, fy(v) - 14, lab, 13, GREEN, "start", 700))
    return o


def main():
    body = compress_panel(LEFTS[0]) + classify_panel(LEFTS[1])
    ly, lx = H - 12, W / 2 - 265  # one legend row, centered under both panels
    leg = [square(lx, ly - 4, "light"), text(lx + 10, ly, "Classical / cheap baselines", 12, INK_2, halo=False),
           square(lx + 190, ly - 4, "dark"), text(lx + 200, ly, "Language-model / strong baselines", 12, INK_2, halo=False),
           dot(lx + 440, ly - 4, 5), text(lx + 450, ly, "ilogs (ours)", 12, GREEN, weight=700, halo=False)]
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           f'font-family="Lato, system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif">'
           f'<rect width="{W}" height="{H}" rx="10" fill="#fff"/>' + "".join(body + leg) + "</svg>\n")
    OUT.write_text(svg)
    print(f"wrote {OUT} ({len(svg) // 1024} KB)")


if __name__ == "__main__":
    main()
