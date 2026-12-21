"""Inline SVG scatter panel for the report generators: log-scale x, linear y, one coloured dot per point with a hover title,
labels placed next to their dots (touching dots share one label, "name +k") without overlapping each other or other dots (leader lines when a label has to move away).
Used by data/benchmarks/long_bench_table.py (report 01 Fig. 1); same look as Fig. 3 (data/benchmarks/fig_tradeoff.py).
"""
import html
import math

E = html.escape
# 5-point star around (0, 0): outer radius 7, inner 3 (points "x,y ..."), drawn for named versions (pts[i]["star"])
STAR = " ".join(f"{r * math.sin(math.pi * k / 5):.2f},{-r * math.cos(math.pi * k / 5):.2f}" for k, r in ((k, 7 if k % 2 == 0 else 3) for k in range(10)))
# marker shapes around (0, 0), about the area of the r = 5 dot: p["marker"] in MARKERS (default: a circle)
MARKERS = {"star": [tuple(map(float, q.split(","))) for q in STAR.split()],
           "square": [(-4.4, -4.4), (4.4, -4.4), (4.4, 4.4), (-4.4, 4.4)],
           "diamond": [(0, -6), (6, 0), (0, 6), (-6, 0)],
           "triangle": [(0, -6.2), (5.6, 4), (-5.6, 4)]}


def mark(x, y, color, marker=None, r=5, hollow=False):
    """One filled marker at (x, y): a circle, or a MARKERS polygon; hollow: outline only (e.g. an estimated time)."""
    paint = (f'fill="white" stroke="{color}" stroke-width="2" stroke-linejoin="round"' if hollow else
             f'fill="{color}" fill-opacity="0.55" stroke="{color}" stroke-width="1.5" stroke-linejoin="round"')
    if marker in MARKERS:
        k = r / 5
        return f'<polygon points="{" ".join(f"{x + u * k:.1f},{y + v * k:.1f}" for u, v in MARKERS[marker])}" {paint}/>'
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" {paint}/>'


def lkey(color, marker=None):
    """The key that ties a legend entry to its points and lines: colour plus marker shape (so two series of one colour, e.g. a
    version's short- and long-window models, stay apart)."""
    return E(f"{color}|{marker or 'dot'}")


def pkey(p):
    """lkey of a scatter point (a hollow ring is its own shape), or its explicit `key` (unique series id, e.g. a version)."""
    if "key" in p:
        return E(str(p["key"]).replace(" ", "_"))  # keys are space-separated lists in data-k
    return lkey(p["color"], p.get("marker") or ("star" if p.get("star") else "ring" if p.get("hollow") else None))


# Legend hover: hovering a legend entry (any element holding an icon with data-lk) dims the other series of the figure's panels,
# thickens the matching lines and outlines, and moves them to the front; leaving restores the drawing order. Sent once per page.
HOVER = ('<script>if(!window.__lgh){window.__lgh=1;(function(){const st=document.createElement("style");'
         'st.textContent="svg.lgdim [data-k]{opacity:.15} svg.lgdim [data-k].lghl{opacity:1} svg.lgdim polyline.lghl:not(.hit),svg.lgdim line.lghl'
         '{stroke-width:3.2px;stroke-opacity:1} polyline.hit{pointer-events:stroke} svg.lgdim g.lghl polygon,svg.lgdim g.lghl circle{stroke-width:2.6px;fill-opacity:.85}";'
         'document.head.appendChild(st);function hl(k,root,on){root.querySelectorAll("svg").forEach(s=>{const h=[...s.querySelectorAll("[data-k]")]'
         '.filter(e=>e.dataset.k.split(" ").includes(k));if(!h.length)return;s.classList.toggle("lgdim",on);h.forEach(e=>{if(on){e.classList.add("lghl");'
         'e.__ph=document.createComment("");e.parentNode.insertBefore(e.__ph,e);s.appendChild(e)}else{e.classList.remove("lghl");'
         'if(e.__ph){e.__ph.replaceWith(e);e.__ph=null}}})})}function init(){document.querySelectorAll("[data-lk]").forEach(ic=>{'
         'const it=ic.parentElement,root=it.closest("figure")||document.body;it.addEventListener("mouseenter",()=>hl(ic.dataset.lk,root,true));'
         'it.addEventListener("mouseleave",()=>hl(ic.dataset.lk,root,false))});'
         'let cur=null,croot=null,T=0;const off=()=>{if(cur){cur.forEach(k=>hl(k,croot,false));cur=null}};'
         'const seen=new Set();document.querySelectorAll("svg [data-k]").forEach(e=>{const s=e.ownerSVGElement;if(!s||seen.has(s))return;seen.add(s);'
         'const root=s.closest("figure")||document.body;const at=ev=>{const t=ev.target.closest&&ev.target.closest("[data-k]");'
         'if(!t||!s.contains(t)){clearTimeout(T);T=setTimeout(off,90);return}clearTimeout(T);if(cur&&cur.join(" ")===t.dataset.k&&croot===root)return;'
         'off();cur=t.dataset.k.split(" ");croot=root;cur.forEach(k=>hl(k,root,true))};'
         's.addEventListener("mousemove",at);s.addEventListener("mouseleave",()=>{clearTimeout(T);T=setTimeout(off,90)})})}document.readyState==="loading"?'
         'document.addEventListener("DOMContentLoaded",init):init()})()}</script>')


def darken(color, f=0.72):
    """A #rrggbb colour scaled toward black (for label text in a series' colour, readable on the light theme)."""
    if not (isinstance(color, str) and color.startswith("#") and len(color) == 7):
        return color
    return "#" + "".join(f"{int(int(color[i:i + 2], 16) * f):02x}" for i in (1, 3, 5))


def legend_icon(color, marker=None, key=None):
    """A 13 px inline SVG of the marker, for legends; data-lk ties the entry to its series in the panels (HOVER): the points' `key`
    when given, else colour plus marker."""
    return (f'<svg width="13" height="13" viewBox="-6.5 -6.5 13 13" style="flex:none" data-lk="{E(str(key).replace(" ", "_")) if key else lkey(color, marker)}">'
            f'{mark(0, 0, color, marker, 4.6)}</svg>')


def _time_grid(lo, hi, gap=0.1):
    """Round times (seconds) between 10^lo and 10^hi for a tight log axis, at least `gap` decades apart: [(seconds, label)]."""
    cand = sorted({(m * u, f"{m:g} {n}") for n, u, ms in (("s", 1, (1, 2, 5, 10, 20, 30)), ("min", 60, (1, 2, 5, 10, 15, 20, 30, 45)),
                                                          ("h", 3600, (1, 1.5, 2, 3, 4, 6, 8, 12, 16)),
                                                          ("d", 86400, (1, 2, 3, 5, 7, 10, 14, 20, 30, 50, 100, 200)))
                   for m in ms})
    out = []
    for v, lab in cand:
        if lo <= math.log10(v) <= hi and (not out or math.log10(v) - math.log10(out[-1][0]) >= gap):
            out.append((v, lab))
    return out


def axis_range(pts, ystep, xfmt=None, xextra=0):
    """(lo, hi, ylo, yhi) that scatter() picks for pts: log10 x bounds and y bounds (pass them as xlim / ylim to share axes)."""
    if xfmt:
        lo = math.log10(min(p["x"] for p in pts)) - 0.08
        hi = math.log10(max(p["x"] for p in pts)) + 0.25  # room for labels right of the slowest dot
    else:
        lo = math.floor(math.log10(min(p["x"] for p in pts)))
        hi = math.ceil(math.log10(max(p["x"] for p in pts)) + 0.3) + xextra  # room for labels right of the slowest dot (xextra: more decades)
    ylo = math.floor(min(p["y"] for p in pts) / ystep) * ystep
    yhi = math.ceil(max(p["y"] for p in pts) / ystep + 0.4) * ystep  # room for labels above the best dot
    return lo, hi, ylo, yhi


def scatter(pts, title, xlabel, ylabel, xtick, ystep, W=470, H=380, xfmt=None, left=46, notes=(), xextra=0, bold_first=False, xlim=None, ylim=None, xlinear=False, rect=None, tight=False, fs=11, afs=None):
    """pts: [dict(label, x, y, color, tip[, hollow])] (hollow: a ring instead of a filled dot; marker: a MARKERS shape; star: marker='star'); xtick(e) -> label of the 10^e gridline; ystep: spacing of the y gridlines.
    Lines: points with the same `group` are joined in order of `gord` (then x) by a thin line (`gcolor`, dashed when
    `gdash`; points sharing a `link` id also get a dotted `lcolor` line where one group ends and the next begins), and only the group's first point is labelled, with `glabel`; when any point has a group, ungrouped points keep their labels and
    touching dots are not merged. A point with label None gets no label and is never merged with labelled ones.
    notes: [dict(id, text, color[, below])]: one bold label for all points with p["note"] == id, above the largest cluster of them, with a
    thin line to each other cluster (point labels avoid it).
    xfmt(seconds) -> label: a tight x axis (bounds just outside the data, gridlines at 1, 2 and 5 x 10^e) instead of whole decades."""
    L, R, Tp, B = left, 18, 26, 40
    lo, hi, ylo, yhi = axis_range(pts, ystep, xfmt, xextra)
    if xlim:  # xlim: (lo, hi) in log10 of x; ylim: (ylo, yhi); e.g. another panel's axis_range, to share its axes
        lo, hi = xlim
    if ylim:
        ylo, yhi = ylim
    X = lambda s: L + (math.log10(s) - lo) / (hi - lo) * (W - L - R)  # noqa: E731
    if xlinear:  # xlinear: a linear time axis from 0 (gridlines at a round step, labelled by xfmt)
        lo, hi = 0.0, max(p["x"] for p in pts) * 1.18
        X = lambda s: L + s / hi * (W - L - R)  # noqa: E731
    Y = lambda v: Tp + (1 - (v - ylo) / (yhi - ylo)) * (H - Tp - B)  # noqa: E731
    afs = afs or fs  # afs: the axis labels' font size (px); defaults to fs
    k_ = fs / 11  # fs: the chart's font size (px); label widths, line heights and boxes scale with it (11: the old fixed size)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{E(title)}" style="max-width:{W}px;font:{fs}px system-ui,sans-serif">',
         ('' if bold_first else f'<text x="{L}" y="14" font-weight="600" fill="var(--text-1)" font-size="12">{E(title)}</text>')]
    xlabel, ylabel = xlabel[:1].upper() + xlabel[1:], ylabel[:1].upper() + ylabel[1:]  # axis labels: first word capitalized
    if isinstance(bold_first, str) and xlabel.startswith(bold_first):  # bold_first="Zip + unzip": bold that phrase
        w0, rest = bold_first, xlabel[len(bold_first):].lstrip()
    else:
        w0, _, rest = xlabel.partition(" ")
    xl = f'<tspan font-weight="700" fill="var(--text-1)">{E(w0)}</tspan> {E(rest)}' if bold_first else E(xlabel)  # bold_first: no title, bold first word
    if xlinear:
        step = next(st for st in (60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 14400, 21600, 43200, 86400) if hi / st <= 9)
        grid = [(k * step, xfmt(k * step) if k else "0") for k in range(int(hi // step) + 1)]
    else:
        grid = _time_grid(lo, hi) if xfmt else [(10 ** e, xtick(e)) for e in range(lo, hi + 1)]
        if xfmt and len(grid) < 3:  # a narrow range (zoom panel): evenly stepped round times, at least 3 in view
            a, b = 10 ** lo, 10 ** hi
            st = next((st for st in (5, 10, 30, 60, 120, 300, 600, 900, 1800, 3600) if (b - a) / st <= 6), 3600)
            grid = [(k * st, f"{k * st / 60:g} min" if k * st >= 60 and st % 30 == 0 else f"{k * st:g} s")
                    for k in range(math.ceil(a / st), math.floor(b / st) + 1) if math.log10(k * st) <= hi - 0.05 * (hi - lo)]  # no label cut at the right edge
    kept = []  # drop gridlines closer than 40 px to the last one kept, so tick labels never overlap
    for v_, lab in grid:
        if not kept or X(v_) - X(kept[-1][0]) >= 40:
            kept.append((v_, lab))
    for v_, lab in kept:
        x = X(v_)
        o.append(f'<line x1="{x:.1f}" y1="{Tp}" x2="{x:.1f}" y2="{H - B}" stroke="var(--track)"/>'
                 f'<text x="{x:.1f}" y="{H - B + 14}" text-anchor="middle" fill="var(--text-3)">{lab}</text>')
    v = ylo
    while v <= yhi + 1e-9:
        o.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}" stroke="var(--track)"/>'
                 f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="var(--text-3)">{v:g}x</text>')
        v += ystep
    o.append(f'<text x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle" fill="var(--text-2)" font-size="{afs}">{xl}</text>'
             f'<text x="12" y="{(Tp + H - B) / 2}" text-anchor="middle" fill="var(--text-2)" font-size="{afs}" transform="rotate(-90 12 {(Tp + H - B) / 2})">'
             f'{E(ylabel)}</text>')
    if rect:  # rect: (x0, x1, y0, y1) in data units, a light box (e.g. the region a zoom panel shows)
        rx0, rx1, ry0, ry1 = X(rect[0]), X(rect[1]), Y(rect[3]), Y(rect[2])
        o.append(f'<rect x="{rx0:.1f}" y="{ry0:.1f}" width="{rx1 - rx0:.1f}" height="{ry1 - ry0:.1f}" fill="var(--text-3)" fill-opacity="0.07" '
                 f'stroke="var(--text-3)" stroke-opacity="0.6" stroke-dasharray="3 2"/>')
    xy = [(X(p["x"]), Y(p["y"])) for p in pts]
    grouped = any("group" in p for p in pts)
    linepts, lineown = [], []  # points along the drawn lines, which labels avoid, and the line each belongs to (tight: only a label's own line)

    def trace(a, b, own=None):
        n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 4))
        linepts.extend((a[0] + (b[0] - a[0]) * t / n, a[1] + (b[1] - a[1]) * t / n) for t in range(n + 1))
        lineown.extend([own] * (n + 1))
    if grouped:
        G = {}
        for i, p in enumerate(pts):
            if "group" in p:
                G.setdefault(p["group"], []).append(i)
        for g, ix in G.items():
            ix.sort(key=lambda i: (pts[i].get("gord", 0), xy[i][0]))
            if len(ix) > 1:
                p0 = pts[ix[0]]
                for a, b in zip(ix, ix[1:]):
                    trace(xy[a], xy[b], ("g", g))
                pts_attr = " ".join(f"{xy[i][0]:.1f},{xy[i][1]:.1f}" for i in ix)
                o.append(f'<polyline class="hit" data-k="{pkey(p0)}" points="{pts_attr}" fill="none" stroke="transparent" stroke-width="10"/>')  # wider hover target
                o.append(f'<polyline data-k="{pkey(p0)}" points="{" ".join(f"{xy[i][0]:.1f},{xy[i][1]:.1f}" for i in ix)}" fill="none" '
                         f'stroke="{p0.get("gcolor", "var(--text-3)")}" stroke-width="{p0.get("gwidth", 1.5)}" stroke-opacity="{0.95 if p0.get("gwidth") else 0.7}"'
                         + (' stroke-dasharray="4 3"' if p0.get("gdash") else "") + "/>")
        # link: points sharing a `link` id (e.g. the short- and long-window models of one version) get a dotted line, in `lcolor`,
        # between consecutive points (by gord) that belong to different groups, i.e. from the end of one model's line to the next
        LK = {}
        for i, p in enumerate(pts):
            if "link" in p:
                LK.setdefault(p["link"], []).append(i)
        for ix in LK.values():
            ix.sort(key=lambda i: (pts[i].get("gord", 0), xy[i][0]))
            for a, b in zip(ix, ix[1:]):
                if pts[a].get("group") != pts[b].get("group"):
                    trace(xy[a], xy[b], ("l", pts[a]["link"]))
                    o.append(f'<line data-k="{pkey(pts[a])} {pkey(pts[b])}" x1="{xy[a][0]:.1f}" y1="{xy[a][1]:.1f}" x2="{xy[b][0]:.1f}" y2="{xy[b][1]:.1f}" '
                             f'stroke="{pts[a].get("lcolor", "var(--text-3)")}" '
                             + (f'stroke-width="{pts[a].get("gwidth", 1.6)}" stroke-opacity="0.95"' if pts[a].get("lsolid") else 'stroke-width="1.6" stroke-dasharray="1.5 3"')
                             + ' stroke-linecap="round"/>')  # lsolid: a solid join at the line's width (one model's two parts)
        named = {G[g][0] for g in G}
        galts = {G[g][0]: list(G[g]) for g in G if pts[G[g][0]].get("gany")}  # gany: the line's label may sit at any of its points
        pts = [p if p.get("gkeep") or "group" not in p else dict(p, label=p["glabel"]) if i in named else dict(p, label=None)
               for i, p in enumerate(pts)]  # gkeep: a grouped point keeps its own label
    # dots that touch (centres under 10 px apart, chained) share one label: the first point's, with "+k" for the others
    grp = list(range(len(pts)))
    find = lambda i: i if grp[i] == i else find(grp[i])  # noqa: E731
    for i in range(len(pts)):
        for k in range(i):
            if not grouped and pts[i]["label"] is not None and pts[k]["label"] is not None and \
                    math.hypot(xy[i][0] - xy[k][0], xy[i][1] - xy[k][1]) < 10:
                a, b = sorted((find(i), find(k)))
                grp[b] = a  # the root stays the earliest point
    size = {}
    for i in range(len(pts)):
        size[find(i)] = size.get(find(i), 0) + 1
    text = {i: pts[i]["label"] + (f" +{size[i] - 1}" if size[i] > 1 else "") for i in range(len(pts))
            if find(i) == i and pts[i]["label"] is not None}
    dr = [(p.get("mr", 5) + 1.5 if tight else 7) for p in pts]  # tight: labels may sit flush against a marker (its own radius mr + 1.5)
    dots = [(x - d, y - d, x + d, y + d) for (x, y), d in zip(xy, dr)]
    labels, leaders, place = [], [], {}
    note_svg = []
    for nt in notes:
        mem = sorted((i for i, p in enumerate(pts) if p.get("note") == nt["id"]), key=lambda i: xy[i][0])
        if not mem:
            continue
        cl = [[mem[0]]]
        for i in mem[1:]:  # clusters: runs of members less than nt["gap"] px apart in x (default 130)
            (cl[-1].append(i) if xy[i][0] - xy[cl[-1][-1]][0] < nt.get("gap", 130) else cl.append([i]))
        bb = lambda c: (min(xy[i][0] for i in c), min(xy[i][1] for i in c), max(xy[i][0] for i in c), max(xy[i][1] for i in c))  # noqa: E731
        main = max(cl, key=len)
        x0, y0, x1, y1 = bb(main)
        w = 6.1 * k_ * len(nt["text"]) + 6  # bold 11 px text (Lato), about 6.1 px a character
        lx = min(max((x0 + x1) / 2 - w / 2, L + 2), W - R - w - 2)
        ly = min(y1 + 30, H - B - 6) if nt.get("below") else max(y0 - 24, Tp + 12)  # below: under the cluster instead of above
        lx, ly = lx + nt.get("dx", 0), ly + nt.get("dy", 0)  # dx / dy: a hand nudge off a marker (px)
        box = (lx - 4, ly - 15 * k_, lx + w + 4, ly + 7 * k_)  # a margin all round, so no point label touches a group note
        labels.append(box)
        note_svg.append(f'<text x="{lx:.1f}" y="{ly:.1f}" fill="{nt["color"]}" font-weight="700">{E(nt["text"])}</text>')
        for c in cl:
            if c is main:
                continue
            cx0, cy0, cx1, cy1 = bb(c)
            if tight or cx1 < box[0] + 20:  # tight: no dotted connectors (user, 2026-12-13); a cluster left of the label sits next to it: none needed
                continue
            tx, ty = cx0 - 10, (cy0 + cy1) / 2  # just left of the other cluster
            near = max(main, key=lambda k: xy[k][0]) if cx0 > x1 else min(main, key=lambda k: xy[k][0])  # the main cluster's point nearest it
            sx, sy = xy[near][0] + (8 if cx0 > x1 else -8), xy[near][1]  # from that point, straight to the other cluster
            note_svg.append(f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="{nt["color"]}" stroke-width="1" '
                            'stroke-dasharray="3 3" stroke-opacity="0.8"/>')
            leaders.append([(sx + (tx - sx) * t / 24, sy + (ty - sy) * t / 24) for t in range(25)])
    inside = lambda q, b: b[0] < q[0] < b[2] and b[1] < q[1] < b[3]  # noqa: E731
    overlap = lambda a, b: a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]  # noqa: E731

    def leader(x, y, box):
        ax, ay = min(max(x, box[0]), box[2]), min(max(y, box[1]), box[3])
        return (ax, ay) if math.hypot(ax - x, ay - y) > 14 else None

    _ml = {}

    def mylines(i):  # the line points a label must avoid: all of them, or (tight) only its own series' line
        if not tight:
            return linepts
        if i not in _ml:
            mine = (("g", pts[i].get("group")), ("l", pts[i].get("link")))
            _ml[i] = [q for q, ow in zip(linepts, lineown) if ow in mine]
        return _ml[i]

    def free(i, box):
        x, y = xy[i]
        if any(overlap(box, b) for b in labels) or any(overlap(box, d) for d in dots):
            return False
        if any(inside(q, box) for seg in leaders for q in seg) or any(inside(q, box) for q in mylines(i)):  # tight: other series' lines may pass under a (haloed) label
            return False
        end = leader(x, y, box)
        if end:
            seg = [(x + (end[0] - x) * t / 12, y + (end[1] - y) * t / 12) for t in range(2, 12)]
            crossed = labels + ([] if pts[i].get("lpos") == "belowright" else [d for k, d in enumerate(dots) if k != i])  # belowright: its leader may pass over markers
            if any(inside(q, b) for q in seg for b in crossed):
                return False
        return True

    def place_all(order):  # one greedy pass: each label in turn takes its first free spot
        for i in order:
            rows = text[i].split("\n")  # a label may break into lines at "\n"
            w, h = 6.1 * k_ * max(len(r) for r in rows) + 6, 13 * k_ * (len(rows) - 1)
            def nears(x, y):
                asked = {"below": [(x - w / 2, y + 19)], "above": [(x - w / 2, y - 11 - h)], "right": [(x + 9, y + 4)]}.get(pts[i].get("lpos"), [])
                return asked, asked + [(x + 9, y + 4), (x - 9 - w, y + 4), (x + 9, y - 9), (x - 9 - w, y - 9), (x + 9, y + 16), (x - 9 - w, y + 16)]
            def fits(j, spots):
                return any(lx >= L + 2 and lx + w <= W - 2 and ly - 10 >= Tp and ly + h <= H - B - 2 and free(j, (lx - 1, ly - 11, lx + w + 1, ly + 3 + h))
                           for lx, ly in spots)
            js = galts.get(i, []) if grouped else []  # gany: move the label to a point of its line with a free spot next to it,
            pick = next((j for j in js if fits(j, nears(*xy[j])[0])), None)  # first where the asked side (lpos) is free,
            pick = pick if pick is not None else next((j for j in js if fits(j, nears(*xy[j])[1])), None)  # else any side
            if pick is not None and pick != i:
                text[pick] = text.pop(i)
                pts[pick] = dict(pts[pick], label=pts[i]["label"])
                i = pick
            x, y = xy[i]
            cands = [(x + 9, y + 4), (x - 9 - w, y + 4), (x + 9, y - 9), (x - 9 - w, y - 9), (x + 9, y + 16), (x - 9 - w, y + 16),
                     (x - 0.15 * w, y - 11), (x - w / 2, y - 11), (x - w / 2, y + 19)]  # above and mostly right of the dot, then centred
            if pts[i].get("lpos") == "above":  # lpos="above": try centred above the dot first, then a little higher (with a leader)
                cands[:0] = [(x - w / 2, y - 11), (x - w / 2, y - 23), (x + 2, y - 23), (x - w - 2, y - 23), (x - w / 2, y - 35)]
            if pts[i].get("lpos") == "below":  # lpos="below": try centred below the dot first, then a little lower (with a leader)
                cands[:0] = [(x - w / 2, y + 19), (x - w / 2, y + 31), (x + 2, y + 31), (x - w - 2, y + 31), (x - w / 2, y + 43)]
            if pts[i].get("lpos") == "left":  # lpos="left": try left of the dot first (level, then lower, then higher)
                cands[:0] = [(x - 9 - w, y + 4), (x - 9 - w, y + 16), (x - 9 - w, y - 9)]
            if pts[i].get("lpos") == "belowright":  # lpos="belowright": try below and to the right of the dot first
                cands[:0] = [(x + 8, y + 17), (x + 9, y + 12), (x + 14, y + 17), (x + 20, y + 20), (x + 4, y + 21), (x + 8, y + 29)]
            if pts[i].get("lpos") == "right":  # lpos="right": try right of the dot first (level, then lower, then higher)
                cands[:0] = [(x + 9, y + 4), (x + 9, y + 16), (x + 9, y - 9)]
            if pts[i].get("lnear"):  # lnear=(key, text): first try right of the point with that key whose tip contains text (e.g. a neighbour's old label spot)
                nk, nt = pts[i]["lnear"]
                for j, q in enumerate(pts):
                    if j != i and q.get("key") == nk and nt in q.get("tip", ""):
                        cands[:0] = [(xy[j][0] + 9, xy[j][1] + 4), (xy[j][0] - w / 2, xy[j][1] + 19)]  # right of it, else below it
                        break
            far = [(x + dx, y + dy) for dy in range(-180, 181, 6) for dx in (9, -9 - w, -w / 2, 40, -40 - w, 80, -80 - w, 130, -130 - w)]
            cands += sorted(far, key=lambda c: math.hypot(c[0] + w / 2 - x, c[1] - 4 - y))  # nearest first
            if tight:  # tight: a fine grid around the dot, ranked by the leader it would need (distance from the dot to the label box)
                gap = lambda c: math.hypot(max(c[0] - 1 - x, 0, x - (c[0] + w + 1)), max(c[1] - 11 - y, 0, y - (c[1] + 3 + h)))  # noqa: E731
                grid = [(x + dx, y + dy) for dy in range(-45, 46, 3) for dx in range(int(-w - 45), 46, 3)]
                diag = sorted(((x + dx, y + dy) for dx in range(4, 90, 3) for dy in range(12, 90, 3)), key=gap) if pts[i].get("lpos") == "belowright" else []  # belowright: the nearest free spot below and right of the dot, a short leader allowed
                cands = diag + [c for c in cands[:len(cands) - len(far)] if gap(c) <= 9] + sorted(grid, key=gap) + cands
            ok = [(lx, ly) for lx, ly in cands if lx >= L + 2 and lx + w <= W - 2 and ly - 10 >= Tp and ly + h <= H - B - 2]
            def clash(c):  # fallback when no spot is free: least label area overlapped
                b = (c[0] - 1, c[1] - 11, c[0] + w + 1, c[1] + 3 + h)
                return sum(max(0, min(b[2], q[2]) - max(b[0], q[0])) * max(0, min(b[3], q[3]) - max(b[1], q[1])) for q in labels + dots)
            lx, ly = next(((lx, ly) for lx, ly in ok if free(i, (lx - 1, ly - 11, lx + w + 1, ly + 3 + h))), None) or (min(ok, key=clash) if ok else cands[0])  # fallback computed only when needed
            box = (lx - 1, ly - 11, lx + w + 1, ly + 3 + h)
            labels.append(box)
            end = leader(x, y, box)
            if end:
                leaders.append([(x + (end[0] - x) * t / 12, y + (end[1] - y) * t / 12) for t in range(13)])
            place[i] = (lx, ly, w)

    if not tight:
        place_all(sorted(text, key=lambda i: -pts[i]["y"]))
    else:  # tight: try several orders and keep the one whose leaders are shortest in total
        saved = (list(labels), [list(s) for s in leaders], dict(text), list(pts))
        def total():  # leader length, plus a penalty when a label sits nearer another series' marker than its own (it would read as theirs)
            t = 0
            for i, (lx, ly, w) in place.items():
                box = (lx - 1, ly - 11 * k_, lx + w + 1, ly + 3 * k_ + 13 * k_ * text[i].count("\n"))
                e = leader(xy[i][0], xy[i][1], box)
                t += math.hypot(e[0] - xy[i][0], e[1] - xy[i][1]) if e else 0
                d = lambda k: math.hypot(max(box[0] - xy[k][0], 0, xy[k][0] - box[2]), max(box[1] - xy[k][1], 0, xy[k][1] - box[3]))  # noqa: E731
                g = pts[i].get("group")
                own = min(d(k) for k in range(len(pts)) if k == i or (g is not None and pts[k].get("group") == g))
                other = min((d(k) for k in range(len(pts)) if k != i and (g is None or pts[k].get("group") != g)), default=1e9)
                t += 40 + own - other if other < own + 10 else 0  # within 10 px of another series: ambiguous
            return t
        ks = list(text)
        import random
        rng = random.Random(0)
        orders = [sorted(ks, key=lambda i: -pts[i]["y"]), sorted(ks, key=lambda i: pts[i]["y"]), sorted(ks, key=lambda i: xy[i][0]),
                  sorted(ks, key=lambda i: -xy[i][0]), sorted(ks, key=lambda i: -sum(math.hypot(xy[i][0] - u, xy[i][1] - v) < 40 for u, v in xy))]
        orders += [rng.sample(ks, len(ks)) for _ in range(4)]
        orders = [sorted(o, key=lambda i: not (pts[i].get("lfirst") or pts[i].get("lpos") == "belowright")) for o in orders]  # lfirst (or an asked diagonal): placed before the others
        best = None
        for order in orders:
            labels[:], leaders[:] = list(saved[0]), [list(s) for s in saved[1]]
            text.clear(); text.update(saved[2]); pts[:] = saved[3]; place.clear()
            place_all(order)
            t = total()
            if best is None or t < best[0] - 0.5:
                best = (t, list(labels), [list(s) for s in leaders], dict(text), list(pts), dict(place))
        _, labels[:], leaders[:], t2, p2, pl = best
        text.clear(); text.update(t2); pts[:] = p2; place.clear(); place.update(pl)
    for i, p in enumerate(pts):
        x, y = xy[i]
        if p.get("card"):  # card: an HTML hover card drawn by the page's own script (report 00), in place of the SVG title
            hit = (f'<g data-k="{pkey(p)}" data-card="{E(p["card"])}" data-num="{E(p.get("cardnum", ""))}" style="cursor:pointer">'
                   f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="transparent"/>')
        else:
            hit = f'<g data-k="{pkey(p)}"><title>{E(p["tip"])}</title><circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="transparent"/>'
        if p.get("star") or p.get("marker"):  # a shape instead of a dot (star: the old flag for a 5-point star)
            dot = hit + mark(x, y, p["color"], p.get("marker") or "star", p.get("mr", 5), hollow=bool(p.get("marker") and p.get("hollow"))) + "</g>"  # mr: marker radius (default 5)
        elif p.get("hollow"):
            dot = hit + f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="none" stroke="{p["color"]}" stroke-opacity="0.75" stroke-width="2.5"/></g>'
        else:
            dot = hit + f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{p["color"]}" fill-opacity="0.55" stroke="{p["color"]}" stroke-width="1.5"/></g>'
        if i not in place:
            o.append(dot)
            continue
        lx, ly, w = place[i]
        lx += p.get("ldx", 0)  # ldx: a hand nudge of the placed label (px), e.g. toward its dot when the width estimate leaves a gap
        rows = text[i].split("\n")
        ax, ay = min(max(x, lx), lx + w), min(max(y, ly - 10 * k_), ly + 2 + 13 * k_ * (len(rows) - 1))
        crowded = any(math.hypot(x - u, y - v) < 14 for k, (u, v) in enumerate(xy) if k != i)  # say which dot a label belongs to
        if not p.get("noleader") and (math.hypot(ax - x, ay - y) > 14 or (crowded and math.hypot(ax - x, ay - y) > 6)):  # noleader: no line to the dot
            o.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{ax:.1f}" y2="{ay:.1f}" stroke="var(--text-3)" stroke-width="1"/>')
        lab = "".join(f'<tspan x="{lx:.1f}" dy="{0 if k == 0 else 13 * k_:.1f}">{E(r)}</tspan>' for k, r in enumerate(rows)) if len(rows) > 1 else E(text[i])
        lab = lab if not p.get("hl") else f'<tspan data-lk="{pkey(p)}" style="cursor:default">{lab}</tspan>'  # hl: the label acts as a legend entry (HOVER)
        bold = ' font-weight="700"' if p.get("tbold") else ""  # tbold: a bold label
        halo = ' stroke="#fff" stroke-width="3" stroke-linejoin="round" paint-order="stroke"' if tight else ""  # tight: a white halo keeps a label over a line readable
        o.append(dot + f'<text x="{lx:.1f}" y="{ly:.1f}" fill="{p.get("tcolor", "var(--text-2)")}"{bold}{halo}>{lab}</text>')
    o += note_svg
    o.append("</svg>")
    return "".join(o) + HOVER
