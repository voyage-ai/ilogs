"""Render research/fast-search/reports/01_infinigram_mini_fsx.html: infini-gram mini against fsx (this folder's FM-index)
on 1-1000 GB of FineWeb text: build time, index size, query latency (count, snippets) and batch throughput.

Inputs (all under research/fast-search/results/): build/<engine>_<set>.json (scripts/parse_build.py, scripts/fsx_build.py),
query/<engine>_<set>_<mode>.json (scripts/bench_query.py), throughput/<engine>_<set>_<mode>.json
(scripts/bench_throughput.py), jobs.json (scripts/job_costs.py), queries.json (scripts/make_queries.py). Missing files
are skipped, so the report can be rendered while jobs still run. Then rebuilds the reports index.
  .venv/bin/python report_01.py
"""
import glob, html, json, math, os, re, statistics as st, subprocess, sys, time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "reports", "01_infinigram_mini_fsx.html")
SETS = ["fw-1g", "fw-10g", "fw-46g", "fw-1t"]
LENS = ["1", "2", "5", "10", "20", "50", "100", "200", "500", "1000"]
SNIPS = ["5_50", "10_50", "20_50", "50_50", "100_50", "5_500", "10_500", "20_500", "50_500", "100_500"]
ET = ZoneInfo("America/New_York")
C_FSX, C_IGM, C_FSX2 = "#257de0", "#f47230", "#00b894"  # dataviz default slots 1-3 (validated light surface)
E = html.escape


# ---------------------------------------------------------------- loading
def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def load():
    B, Q, TP = {}, {}, {}
    for f in glob.glob(f"{RES}/build/*.json"):
        d = json.load(open(f)); B[(d["engine"], d["set"])] = d
    for f in glob.glob(f"{RES}/query/*.json"):
        d = json.load(open(f)); Q[(d["engine"], d["set"], d["mode"])] = d
    for f in glob.glob(f"{RES}/throughput/*.json"):
        d = json.load(open(f)); TP[(d["engine"], d["set"], d["mode"])] = d
    jobs = jl(f"{RES}/jobs.json") or []
    return B, Q, TP, jobs


def gb(x):
    return x / 1e9


def text_gb(B, s):
    for e in ("fsx_g2", "fsx_g3", "fsx_c3", "fsx_c2", "fsx_s1", "fsx_k8", "igm"):
        if (e, s) in B:
            return gb(B[(e, s)]["text_bytes"])
    return None


def fsx_index_bytes(d, with_text=True):
    f = d["files"]
    core = f.get("wt.bin", 0) + f.get("samp.bin", 0) + f.get("hdr.bin", 0) + f.get("doff.bin", 0) + f.get("moff.bin", 0) + f.get("marks.bin", 0)
    if not with_text:
        return core
    return core + f.get("text.bin", 0) + f.get("meta.bin", 0) + f.get("text (prepare parts)", 0) + f.get("meta (prepare parts)", 0)


def igm_index_bytes(d):
    return sum(v for k, v in d["files"].items() if k != "memory_traces.html")


# ---------------------------------------------------------------- formatting
def ms(x):
    if x is None:
        return "&ndash;"
    if x >= 100:
        return f"{x:,.0f}"
    if x >= 10:
        return f"{x:.1f}"
    if x >= 1:
        return f"{x:.2f}"
    if x >= 0.01:
        return f"{x:.3f}"
    return f"{x:.4f}"


def secs(x):
    if x >= 3600:
        return f"{x / 3600:.1f} h"
    if x >= 100:
        return f"{x / 60:.1f} min"
    return f"{x:.1f} s"


def speed(ref, x, better_low=True):
    """speedup of x over ref as '(Nx)', blue when x is better, red when worse"""
    if ref is None or x is None or x <= 0 or ref <= 0:
        return ""
    r = ref / x if better_low else x / ref
    cls = "pos" if r > 1.0001 else "neg" if r < 0.9999 else ""
    s = f"{r:.0f}x" if r >= 10 else f"{r:.1f}x" if r >= 1 else f"{r:.2f}x"
    return f' <span class="dd {cls}">({s})</span>'


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


def et(utc_str):
    """'YYYY-mm-dd HH:MM' in UTC (bench JSON) -> ET"""
    t = datetime.strptime(utc_str, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc).astimezone(ET)
    return t.strftime("%Y-%m-%d %H:%M")


def mean_of(q, kind, key):
    if q is None or key not in q.get(kind, {}):
        return None
    return q[kind][key]["mean"] * 1e3 if q[kind][key]["mean"] < 1 and False else q[kind][key]["mean"]


# ---------------------------------------------------------------- SVG
def loglog(series, W, H, xlab, ylab, xticks, yticks, xfmt, yfmt, aria, legend=True):
    """series: [(name, color, dash, [(x, y, tip), ...])]; log-log axes; hover = <title> on a large hit circle."""
    L, R, T, Bm = 62, 14, 14 if not legend else 34, 44
    lx0, lx1 = math.log10(xticks[0]), math.log10(xticks[-1])
    ly0, ly1 = math.log10(yticks[0]), math.log10(yticks[-1])
    X = lambda x: L + (math.log10(x) - lx0) / (lx1 - lx0) * (W - L - R)
    Y = lambda y: H - Bm - (math.log10(y) - ly0) / (ly1 - ly0) * (H - T - Bm)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{E(aria)}" style="max-width:{W}px;font:11px system-ui,sans-serif">']
    for x in xticks:
        o.append(f'<line x1="{X(x):.1f}" y1="{T}" x2="{X(x):.1f}" y2="{H - Bm}" stroke="var(--track)"/>'
                 f'<text x="{X(x):.1f}" y="{H - Bm + 14}" text-anchor="middle" fill="var(--text-3)">{xfmt(x)}</text>')
    for y in yticks:
        o.append(f'<line x1="{L}" y1="{Y(y):.1f}" x2="{W - R}" y2="{Y(y):.1f}" stroke="var(--track)"/>'
                 f'<text x="{L - 6}" y="{Y(y) + 4:.1f}" text-anchor="end" fill="var(--text-3)">{yfmt(y)}</text>')
    o.append(f'<text x="{(L + W - R) / 2}" y="{H - 8}" text-anchor="middle" fill="var(--text-2)">{xlab}</text>'
             f'<text transform="translate(13 {(T + H - Bm) / 2}) rotate(-90)" text-anchor="middle" fill="var(--text-2)">{ylab}</text>')
    if legend:
        lx = L
        for name, col, dash, _ in series:
            o.append(f'<line x1="{lx}" y1="12" x2="{lx + 18}" y2="12" stroke="{col}" stroke-width="2" {dash}/>'
                     f'<circle cx="{lx + 9}" cy="12" r="4" fill="{col}" stroke="var(--surface-0)" stroke-width="2"/>'
                     f'<text x="{lx + 24}" y="16" fill="var(--text-2)">{E(name)}</text>')
            lx += 30 + 6.3 * len(name)
    for name, col, dash, pts in series:
        pts = [p for p in pts if p[1] is not None and p[1] > 0]
        if len(pts) > 1:
            o.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" {dash} points="' +
                     " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y, _ in pts) + '"/>')
        for x, y, tip in pts:
            o.append(f'<g><title>{E(tip)}</title><circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4.5" fill="{col}" stroke="var(--surface-0)" stroke-width="2"/>'
                     f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="11" fill="transparent"/></g>')
    o.append("</svg>")
    return "".join(o)


def tfmt(x):
    return f"{x:g} s" if x < 60 else f"{x / 60:g} min" if x < 3600 else f"{x / 3600:g} h"


def gfmt(x):
    return f"{x:g} GB" if x < 1000 else f"{x / 1000:g} TB"


def lfmt(y):
    return f"{y * 1000:g} &micro;s" if y < 1 else f"{y:g} ms" if y < 1000 else f"{y / 1000:g} s"


# ---------------------------------------------------------------- render
def render(B, Q, TP, jobs):
    now = datetime.now(ET).strftime("%Y-%m-%d %H:%M")
    tg = {s: text_gb(B, s) for s in SETS}
    ig46, g46, c46 = B.get(("igm", "fw-46g")), B.get(("fsx_g2", "fw-46g")), B.get(("fsx_c2", "fw-46g"))
    g1t, g31t = B.get(("fsx_g2", "fw-1t")), B.get(("fsx_g3", "fw-1t"))
    best1t = min([d for d in (g1t, g31t) if d], key=lambda d: d["wall_s"]) if (g1t or g31t) else None
    igm_rate = ig46["text_bytes"] / ig46["wall_s"] if ig46 else None  # bytes / s of the igm build at 46 GB
    igm_1t_est = (best1t["text_bytes"] / igm_rate) if (best1t and igm_rate) else None

    # same-job pair for fw-46g query comparisons: run_cmp.sbatch (igm_cmp vs fsx_c3) when done, else igm (gpu-45) vs fsx_g2 (gpu-21)
    cmp_ok = all((e, "fw-46g", m) in Q for e in ("igm_cmp", "fsx_c3") for m in ("ram", "mmap", "cold"))
    PI, PF = ("igm_cmp", "fsx_c3") if cmp_ok else ("igm", "fsx_g2")
    pair_note = ("both engines in the same job on one node (run_cmp.sbatch)" if cmp_ok else
                 "infini-gram mini on voyage-gpu-45 (run_set.sbatch) and fsx on voyage-gpu-21 (run_v2.sbatch), same CPU model; "
                 "the same-job comparison (run_cmp.sbatch) is still running")

    def lat(e, s, m, kind, key):
        q = Q.get((e, s, m))
        return q[kind][key]["mean"] * 1e3 if q and key in q.get(kind, {}) else None  # bench JSON stores seconds

    # ---- correctness: counts agree across engines on every set where both ran
    agree = []
    for s in SETS:
        for m in ("ram", "mmap", "cold"):
            qi = Q.get(("igm", s, m)) or Q.get(("igm_cmp", s, m))
            for e in ("fsx_s1", "fsx_k8", "fsx_k2", "fsx_g2", "fsx_c3"):
                qf = Q.get((e, s, m))
                if qi and qf:
                    n = sum(len(qi["counts"][L]) for L in LENS)
                    same = sum(a == b for L in LENS for a, b in zip(qi["counts"][L], qf["counts"][L]))
                    agree.append((s, m, e, same, n))
    agree_all = all(a[3] == a[4] for a in agree)
    n_cmp = sum(a[4] for a in agree)
    bad_sets = sorted({a[0] for a in agree if a[3] != a[4]})
    agree_txt = (f"Counts agree on all {n_cmp:,} query comparisons." if agree_all else
                 f"Counts agree on {sum(a[3] for a in agree):,} of {n_cmp:,} query comparisons; the rest are on {', '.join(bad_sets)} (<a href=\"#sec-4\">Sec. 4</a>).")

    # ---------------- Table 1: build
    rows1 = []
    order = [("igm", "infini-gram mini (CPU)"), ("fsx_s1", "fsx v1, CPU, one shard"), ("fsx_k8", "fsx v1, CPU, 8-chunk shards &times; 2"),
             ("fsx_k2", "fsx v1, CPU, 2-chunk shards &times; 16"), ("fsx_c2", "fsx v2, CPU (libsais), 2.2 GB shards"),
             ("fsx_c3", "fsx v3, CPU, text by reference"), ("fsx_g2", "fsx v2, GPU (libcubwt), 2.2 GB shards"),
             ("fsx_g3", "fsx v3, GPU, text by reference")]
    for s in SETS:
        ref = B.get(("igm", s))
        first = True
        for e, name in order:
            d = B.get((e, s))
            if not d:
                continue
            cls = ' class="ref"' if e == "igm" else ' class="gap"' if first and s != SETS[0] else ""
            first = False
            if e == "igm":
                size = igm_index_bytes(d); search = d["files"]["data.fm9"] + d["files"]["meta.fm9"]
                gpus, disk = 0, f'{d["peak_disk_gb"]:,.0f}'
                tip = "; ".join(f"{k} {v:.0f} s" for k, v in d["steps"].items())
            else:
                size = fsx_index_bytes(d); search = fsx_index_bytes(d, False)
                gpus = d.get("gpus", 0) or 0
                disk = "&ndash;"
                tip = "summed over shards: " + "; ".join(f"{k} {v:.0f} s" for k, v in d["steps_sum_over_shards"].items())
            tb = d["text_bytes"]
            rate = tb / 1e9 / (d["wall_s"] / 3600)
            rows1.append(f'<tr{cls}><td class=l>{s}</td><td class=l>{name}</td><td>{gb(tb):,.1f}</td><td title="{E(tip)}">{secs(d["wall_s"])}'
                         f'{speed(ref["wall_s"], d["wall_s"]) if ref and e != "igm" else ""}</td>'
                         f'<td>{rate:,.0f}</td><td>{gpus}</td><td>{d["peak_rss_gb"]:.0f}</td><td>{disk}</td>'
                         f'<td>{search / tb:.2f}</td><td>{size / tb:.2f}</td><td>{d.get("shards", 1)}</td></tr>')
        if s == "fw-1t" and igm_1t_est:
            rows1.append(f'<tr><td class=l>{s}</td><td class=l><i>infini-gram mini, estimate</i></td><td>{best1t["text_bytes"] / 1e9:,.0f}</td>'
                         f'<td><i>{secs(igm_1t_est)}</i></td><td><i>{igm_rate * 3600 / 1e9:,.0f}</i></td><td>0</td><td>&ndash;</td>'
                         f'<td><i>{ig46["peak_disk_gb"] * best1t["text_bytes"] / ig46["text_bytes"] / 1e3:,.1f} TB</i></td>'
                         f'<td>&ndash;</td><td>&ndash;</td><td>&ndash;</td></tr>')

    # ---------------- Fig 1: build wall time vs text size
    def best(prefixes, s):
        ds = [B[(e, s)] for e in prefixes if (e, s) in B]
        return min(ds, key=lambda d: d["wall_s"]) if ds else None
    s_igm, s_cpu, s_gpu = [], [], []
    for s in SETS:
        t = tg[s]
        if t is None:
            continue
        if ("igm", s) in B:
            d = B[("igm", s)]; s_igm.append((t, d["wall_s"], f"infini-gram mini, {s}: {secs(d['wall_s'])} for {t:.1f} GB"))
        d = best(["fsx_s1", "fsx_k8", "fsx_k2", "fsx_c2", "fsx_c3"], s)
        if d:
            s_cpu.append((t, d["wall_s"], f"fsx CPU ({d['engine']}), {s}: {secs(d['wall_s'])} for {t:.1f} GB"))
        d = best(["fsx_g2", "fsx_g3"], s)
        if d:
            s_gpu.append((t, d["wall_s"], f"fsx GPU ({d['engine']}, {d.get('gpus')} H100), {s}: {secs(d['wall_s'])} for {t:.1f} GB"))
    est = [(s_igm[-1][0], s_igm[-1][1], s_igm[-1][2])] if s_igm else []
    if igm_1t_est:
        est.append((best1t["text_bytes"] / 1e9, igm_1t_est, f"infini-gram mini at 1 TB, linear estimate from 46 GB: {secs(igm_1t_est)}"))
    fig1 = loglog([("infini-gram mini", C_IGM, "", s_igm), ("infini-gram mini, linear estimate", C_IGM, 'stroke-dasharray="4 4"', est[1:] and est),
                   ("fsx, CPU", C_FSX2, "", s_cpu), ("fsx, GPU", C_FSX, "", s_gpu)],
                  700, 300, "text indexed (log scale)", "build wall time (log scale)",
                  [0.5, 1, 10, 100, 1000, 2000], [10, 60, 600, 3600, 36000, 86400], gfmt, tfmt,
                  "Build wall time against text size for infini-gram mini and fsx")

    # ---------------- Table 2: count latency at fw-46g
    rows2 = []
    sp = {m: [] for m in ("ram", "mmap", "cold")}
    for L in LENS:
        cells = []
        for m in ("ram", "mmap", "cold"):
            a, b = lat(PI, "fw-46g", m, "count", L), lat(PF, "fw-46g", m, "count", L)
            if a and b:
                sp[m].append(a / b)
            cells.append(f"<td>{ms(a)}</td><td>{ms(b)}{speed(a, b)}</td>")
        rows2.append(f"<tr><td class=l>{L}</td>{''.join(cells)}</tr>")
    rows2.append("<tr class=mean><td class=l>geo. mean speedup</td>" +
                 "".join(f'<td></td><td>{gmean(sp[m]):.1f}x</td>' if sp[m] else "<td></td><td></td>" for m in ("ram", "mmap", "cold")) + "</tr>")

    # ---------------- Fig 2: count latency vs length (ram | cold)
    def lat_series(e, s, m, name, col, dash=""):
        pts = [(int(L), lat(e, s, m, "count", L), f"{name}, {int(L)} bytes: {ms(lat(e, s, m, 'count', L))} ms") for L in LENS]
        return (name, col, dash, pts)
    q1t_e = "fsx_g3" if ("fsx_g3", "fw-1t", "mmap") in Q else "fsx_g2v3" if ("fsx_g2v3", "fw-1t", "mmap") in Q else "fsx_g2"
    panels = []
    for m, title in (("ram", "warm: index in RAM (1 TB: mmap, warm)"), ("cold", "cold: page cache dropped before each query")):
        ser = [lat_series(PI, "fw-46g", m, "infini-gram mini, 46 GB", C_IGM), lat_series(PF, "fw-46g", m, "fsx, 46 GB", C_FSX)]
        m1 = "mmap" if m == "ram" else m
        if (q1t_e, "fw-1t", m1) in Q:
            ser.append(lat_series(q1t_e, "fw-1t", m1, "fsx, 1 TB", C_FSX2))
        yt = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 2000] if m == "cold" else [0.0001, 0.001, 0.01, 0.1, 1, 10]
        panels.append(f'<div><div class=ptitle>{title}</div>' +
                      loglog(ser, 460, 270, "query length in bytes (log scale)", "mean count latency", [1, 10, 100, 1000], yt,
                             lambda x: f"{x:g}", lfmt, f"Count latency against query length, {m}", legend=True) + "</div>")
    fig2 = '<div class=two>' + "".join(panels) + "</div>"

    # ---------------- Table 3: geometric-mean speedups per set
    rows3 = []
    for s in SETS[:3]:
        ie = "igm_cmp" if s == "fw-46g" and cmp_ok else "igm"
        fe = PF if s == "fw-46g" else "fsx_s1"
        cells = []
        for m in ("ram", "mmap", "cold"):
            for kind, keys in (("count", LENS), ("snippet", SNIPS), ("snip10", ["5", "10", "20", "50", "100"])):
                r = [lat(ie, s, m, kind, k) / lat(fe, s, m, kind, k) for k in keys
                     if lat(ie, s, m, kind, k) and lat(fe, s, m, kind, k)]
                cells.append(f"<td>{gmean(r):.1f}x</td>" if r else "<td>&ndash;</td>")
        rows3.append(f"<tr><td class=l>{s}</td><td class=l>{fe}</td>{''.join(cells)}</tr>")

    # ---------------- Table 4: snippets at fw-46g
    rows4 = []
    for k in SNIPS + ["s10_" + x for x in ("5", "10", "20", "50", "100")]:
        kind, key = ("snip10", k[4:]) if k.startswith("s10_") else ("snippet", k)
        lab = (f"10 snippets, {key}-byte query, &plusmn;100 bytes" if kind == "snip10" else
               f"1 snippet, {key.split('_')[0]}-byte query, &plusmn;{key.split('_')[1]} bytes")
        cells = []
        for m in ("ram", "mmap", "cold"):
            a, b = lat(PI, "fw-46g", m, kind, key), lat(PF, "fw-46g", m, kind, key)
            cells.append(f"<td>{ms(a)}</td><td>{ms(b)}{speed(a, b)}</td>")
        sep = ' class="gap"' if k in ("s10_5", "5_500") else ""
        rows4.append(f"<tr{sep}><td class=l>{lab}</td>{''.join(cells)}</tr>")

    # ---------------- Table 5: throughput
    rows5 = []
    tps = []
    for (e, s, m), d in sorted(TP.items(), key=lambda kv: (SETS.index(kv[0][1]), kv[0][2], kv[0][0])):
        tps.append((e, s, m, d))
    igm_ref = {}
    for e, s, m, d in tps:
        if e.startswith("igm"):
            igm_ref[(s, m)] = d["qps"]
    TH = sorted({t for *_, d in tps for t in d["qps"]}, key=int)
    for e, s, m, d in tps:
        ref = igm_ref.get((s, m))
        name = "infini-gram mini" if e.startswith("igm") else f"fsx ({e[4:]}), one search at a time"
        cells = "".join(f"<td>{d['qps'].get(t, 0):,.0f}{speed(ref.get(t), d['qps'].get(t), False) if ref and not e.startswith('igm') and ref.get(t) else ''}</td>"
                        if t in d["qps"] else "<td>&ndash;</td>" for t in TH)
        rows5.append(f"<tr><td class=l>{s}</td><td class=l>{m}</td><td class=l>{name}</td>{cells}<td>{et(d['date'])}</td></tr>")
        if "qps_il" in d:
            cells = "".join(f"<td>{d['qps_il'][t]:,.0f}{speed(d['qps'][t], d['qps_il'][t], False)}</td>" if t in d["qps_il"] else "<td>&ndash;</td>"
                            for t in TH)
            rows5.append(f"<tr><td class=l>{s}</td><td class=l>{m}</td><td class=l>fsx ({e[4:]}), 16 interleaved searches per thread</td>{cells}<td>{et(d['date'])}</td></tr>")

    # ---------------- Table 6: 1 TB
    rows6 = []
    for e, name in (("fsx_g2", "v2: text copied"), ("fsx_g3", "v3: text in place")):
        d = B.get((e, "fw-1t"))
        if not d:
            continue
        stp = d["steps_sum_over_shards"]
        sa = next(v for k, v in stp.items() if k.startswith("suffix"))
        rows6.append(f"<tr><td class=l>{name}</td><td>{d['gpus']}</td><td>{d['shards']}</td><td>{secs(d['prepare_s'])}</td><td>{secs(d['build_s'])}</td>"
                     f"<td>{secs(d['wall_s'])}</td><td>{sa / 3600:.2f}</td><td>{stp['wavelet tree'] / 3600:.2f}</td>"
                     f"<td>{stp['write'] / 3600:.2f}</td><td>{d.get('gpu_util_mean_pct', 0):.0f}%</td><td>{fsx_index_bytes(d, False) / 1e12:.2f}</td>"
                     f"<td>{fsx_index_bytes(d) / 1e12:.2f}</td></tr>")
    rows7 = []
    for L in ["1", "5", "10", "20", "50", "100", "1000"]:
        cells = []
        for e in ("fsx_g2v3", "fsx_g3"):
            for m in ("mmap", "cold"):
                cells.append(f"<td>{ms(lat(e, 'fw-1t', m, 'count', L))}</td>")
        rows7.append(f"<tr><td class=l>{L}</td>{''.join(cells)}</tr>")
    for key in ("5_50", "20_500", "100_500"):
        cells = []
        for e in ("fsx_g2v3", "fsx_g3"):
            for m in ("mmap", "cold"):
                cells.append(f"<td>{ms(lat(e, 'fw-1t', m, 'snippet', key))}</td>")
        a, c = key.split("_")
        rows7.append(f"<tr{' class=gap' if key == '5_50' else ''}><td class=l>snippet, {a} bytes &plusmn;{c}</td>{''.join(cells)}</tr>")

    host_v2 = Q[("fsx_g2v3", "fw-1t", "mmap")]["host"].split(".")[0] if ("fsx_g2v3", "fw-1t", "mmap") in Q else "?"
    host_v3 = Q[("fsx_g3", "fw-1t", "mmap")]["host"].split(".")[0] if ("fsx_g3", "fw-1t", "mmap") in Q else "?"
    nq_cold = next((Q[k].get("nq", 100) for k in (("fsx_g3", "fw-1t", "cold"), ("fsx_g2v3", "fw-1t", "cold")) if k in Q), 20)

    # ---------------- cost
    nh = sum(j["hours"] for j in jobs)
    gh = sum(j["hours"] * j["gpus"] for j in jobs)
    jrows = "".join(f"<tr><td>{j['id']}</td><td>{E(j['name'])}</td><td>{j['node'].replace('voyage-', '')}</td><td>{j['state'].lower()}</td>"
                    f"<td>{j['start'].replace('T', ' ')[:16]}</td><td>{j['hours']:.2f}</td><td>{j['cpus']}</td><td>{j['gpus']}</td></tr>" for j in jobs)

    # ---------------- headline numbers
    def r(a, b):
        return a / b if a and b else float("nan")
    cb46 = best(["fsx_s1", "fsx_k8", "fsx_k2", "fsx_c2", "fsx_c3"], "fw-46g")  # fastest CPU build at 46 GB
    g46s = r(ig46["wall_s"], g46["wall_s"]) if ig46 and g46 else float("nan")
    c46s = r(ig46["wall_s"], cb46["wall_s"]) if ig46 and cb46 else float("nan")
    cnt_ram, cnt_cold = gmean(sp["ram"]), gmean(sp["cold"])
    snip_ram = gmean([lat(PI, "fw-46g", "ram", "snippet", k) / lat(PF, "fw-46g", "ram", "snippet", k) for k in SNIPS
                      if lat(PI, "fw-46g", "ram", "snippet", k) and lat(PF, "fw-46g", "ram", "snippet", k)])
    igsize = igm_index_bytes(ig46) / ig46["text_bytes"] if ig46 else float("nan")
    fxsize = fsx_index_bytes(g46) / g46["text_bytes"] if g46 else float("nan")
    q1 = Q.get((q1t_e, "fw-1t", "cold"))
    tp46 = TP.get(("fsx_c3", "fw-46g", "ram")) or TP.get(("fsx_g2", "fw-46g", "ram"))
    tpi = TP.get(("igm_cmp", "fw-46g", "ram"))
    il1 = (tp46["qps_il"]["1"] / tp46["qps"]["1"]) if tp46 and "qps_il" in tp46 else None
    il16 = (tp46["qps_il"]["16"] / tp46["qps"]["16"]) if tp46 and "qps_il" in tp46 else None
    tp_igm1 = tpi["qps"]["1"] if tpi else None
    q1w = Q.get((q1t_e, "fw-1t", "mmap"))
    one_tb_q = (f" On the 1 TB index (memory-mapped, warm) a count takes {q1w['count']['10']['mean'] * 1e3:.2f} ms for 10 bytes and "
                f"{q1w['count']['1000']['mean'] * 1e3:.1f} ms for 1000 bytes, and {q1['count']['10']['mean'] * 1e3:,.0f} ms for 10 bytes from a cold page cache."
                if q1w and q1 else "")

    one_tb = (f"At 1 TB ({best1t['text_bytes'] / 1e12:.2f} TB of text, {best1t['shards']} shards) fsx builds in {secs(best1t['wall_s'])} on one node with "
              f"{best1t['gpus']} H100s, of which {secs(best1t['prepare_s'])} is reading the parquet files; infini-gram mini would take about "
              f"{secs(igm_1t_est)} on one such node by linear extrapolation from 46 GB." if best1t and igm_1t_est else "")

    summary = (f"infini-gram mini (<a href=\"https://arxiv.org/abs/2506.12229\">Xu et al., 2025</a>) was run from its code on FineWeb text "
               f"(1, 8.5 and 46 GB) and compared with fsx, a byte-level FM-index with a GPU build path written here to find large speedups. "
               f"At 46 GB the infini-gram mini build takes {secs(ig46['wall_s'])} on 128 CPU cores; fsx takes {secs(cb46['wall_s'])} on 128 cores "
               f"of the same node type ({c46s:.0f}x faster) and {secs(g46['wall_s'])} with 6 H100s ({g46s:.0f}x). {one_tb} "
               f"Counting at 46 GB is {cnt_ram:.0f}x faster with the index in RAM and {cnt_cold:.1f}x faster from a cold page cache "
               f"(geometric mean over query lengths 1-1000 bytes), and fetching a snippet around a match is {snip_ram:.0f}x faster, because fsx keeps the raw "
               f"text next to the index.{one_tb_q} The cost is size: fsx takes {fxsize:.1f}x the text on disk against {igsize:.2f}x for infini-gram mini. "
               f"{agree_txt} Generated {now} ET.") if ig46 and g46 and cb46 else f"Partial results. Generated {now} ET."

    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Fast corpus search: infini-gram mini and fsx</title><link rel=stylesheet href="../../compress_v1/reports/theme.css">
<style>.wide{{overflow-x:auto}} .dd{{font-size:.68rem;color:var(--text-2);font-weight:400}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}}
.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:12px}} .ptitle{{font-size:.8rem;color:var(--text-2);margin:4px 0 0 62px}}
table td, table th{{white-space:nowrap}} td.l, th.l, tr:first-child th:first-child{{text-align:left}} tr.gap td{{border-top:2px solid var(--border)}} tr.mean td{{font-weight:600}} pre{{white-space:pre-wrap}}</style>
<script>function openTo(h){{const el=h&&document.getElementById(h.slice(1));if(!el)return;for(let d=el.closest("details");d;d=d.parentElement.closest("details"))d.open=true;el.scrollIntoView();}}
addEventListener("hashchange",()=>openTo(location.hash));addEventListener("DOMContentLoaded",()=>openTo(location.hash));
document.addEventListener("click",e=>{{const a=e.target.closest('a[href^="#"]');if(a)setTimeout(()=>openTo(a.getAttribute("href")),0);}});</script></head><body>
<nav class=topnav><a href="../../compress_v1/reports/index.html">&larr; All reports</a></nav>
<h1>01. Fast corpus search: infini-gram mini and a faster FM-index on up to 1 TB of FineWeb</h1>
<p class=box><b>Summary.</b> {summary}</p>
<ul class=lead>
<li><b>Goal</b>: search a large text corpus for any byte string, returning its count and the text around each match, as <a href="https://infini-gram-mini.io/">infini-gram-mini.io</a> does; measure infini-gram mini's build and query times at small scale, then find and test large speedups.</li>
<li><b>Data</b>: <a href="https://huggingface.co/datasets/HuggingFaceFW/fineweb">FineWeb</a> sample-10BT (46.1 GB of text, 14.9M documents) in subsets of 1, 10 and all 57 one-GB jsonl chunks (sets fw-1g, fw-10g, fw-46g; set names count jsonl bytes, so fw-10g holds {tg['fw-10g'] or 0:.1f} GB of text), and the first 320 parquet files of sample-350BT for fw-1t ({tg['fw-1t'] or 0:,.0f} GB of text).</li>
<li><b>Engines</b>: infini-gram mini at commit e628b09 (Rust suffix arrays, sdsl <code>csa_wt</code> FM-index); fsx, written here (<code>fsx/</code>; <a href="#sec-2">Sec. 2</a>).</li>
<li><b>Result</b>: builds are {c46s:.0f}x (CPU) to {g46s:.0f}x (GPU) faster (<a href="#tab-1">Table 1</a>, <a href="#fig-1">Fig. 1</a>), counts {cnt_ram:.0f}x faster warm and {cnt_cold:.1f}x cold (<a href="#tab-2">Table 2</a>, <a href="#fig-2">Fig. 2</a>), snippets {snip_ram:.0f}x faster (<a href="#tab-4">Table 4</a>); the index is {fxsize / igsize:.1f}x larger.</li>
<li><b>Hardware</b>: one voyage-gpu node per job (2 &times; Intel Xeon Platinum 8468V, 944 GB RAM, 8 H100 80 GB, local 7 TB scratch disk); 128 CPU threads unless stated.</li>
</ul>

<h2 id=sec-1>1. Background</h2>
<p>infini-gram mini indexes text with an FM-index: the Burrows-Wheeler transform (BWT) of the corpus stored in a wavelet tree, plus samples of the suffix array (SA) to turn matches into text positions. Counting a pattern of m bytes takes m backward-search steps, each a few rank queries on the wavelet tree, so it does not depend on the corpus size. The index is compressed to about 0.44x the text, and the text itself is not stored: a snippet around a match is decoded from the index one byte at a time. The paper indexes 83 TB in 99 node-days on 128-vCPU, 2 TiB nodes (about 0.84 TB per node-day) in shards of up to 700 GB, and reports 0.1-0.4 s per count and up to 2 s per snippet with the index on disk.</p>
<p>Two parts of that pipeline are slow: building the suffix array on CPUs, and decoding snippets through the index. Both can be changed if disk space is traded for time.</p>

<h2 id=sec-2>2. Experiment design</h2>
<ul>
<li><b>infini-gram mini</b>: the repo's pipeline unchanged (Python prepare, <code>rust_indexing</code> make-part / merge / concat, <code>cpp_indexing</code> with sdsl, SA sampling 32, ISA sampling 64), one shard per set, run by <code>scripts/run_set.sbatch</code>. Its pybind engine is used for queries.</li>
<li><b>fsx</b> (<code>fsx/fsx.hpp</code>, <code>fsx/build2.cpp</code>, <code>fsx/cubwt_ext.cu</code>, Python module <code>fsx/py.cpp</code>), versions:
<ul>
<li>v1: libsais suffix array on CPU, one process per shard; Huffman-shaped wavelet tree whose bitvectors are stored as 64-byte lines (one 64-bit count plus 448 bits), so one rank query touches one cache line; SA sampled every 32 rows; the raw text and metadata stored next to the index, so a snippet is a direct read.</li>
<li>v2: shards of at most 2.2 GB; on GPU the suffix array comes from libcubwt 1.0 (<code>libcubwt_sa</code>) and the BWT and SA samples are computed on the device, so only the BWT (n bytes) and samples (n/4 bytes) cross PCIe; one process per GPU, with a pipeline that reads the next shard while the GPU works. Queries verify long patterns early: once at most 4 rows match and enough pattern remains, the rows are located and the rest of the pattern is compared against the stored text.</li>
<li>v3 (query): one thread runs 16 searches (different queries or shards) in lockstep, prefetching the two cache lines each needs next, so their memory misses overlap; the range for the last query byte comes straight from the C array. v3 (build): shards point at the prepare output (<code>parts.txt</code>) instead of copying text and metadata into the index.</li>
</ul></li>
<li><b>Queries</b> (<code>scripts/make_queries.py</code>): 100 per length in 1, 2, 5, ..., 1000 bytes, cut at word boundaries from the first 200k documents of chunk_00_00 (so all occur at least once), with no bytes below 0x20 (<a href="#sec-4">Sec. 4</a>). Count: mean latency per query. Snippet: the first match of a 5-100 byte query with &plusmn;50 or &plusmn;500 bytes of context, and 10 matches with &plusmn;100 bytes.</li>
<li><b>Modes</b> (<code>scripts/bench_query.py</code>): <i>ram</i> (index read into memory), <i>mmap</i> (memory-mapped, page cache warm), <i>cold</i> (before every query the index pages are dropped with <code>madvise(MADV_DONTNEED)</code> on the mappings and <code>posix_fadvise(DONTNEED)</code> on the files, so each query reads the local disk).</li>
<li><b>Throughput</b> (<code>scripts/bench_throughput.py</code>): 10,000 substrings of 5-50 bytes counted with 1, 16 and 128 threads.</li>
<li><b>Correctness</b>: on sets up to 2 GB, <code>tests/test_fsx.py</code> checks fsx counts against brute-force counting in the text, and on larger sets checks located positions and snippets against the text; infini-gram mini and fsx counts are compared on every query.</li>
</ul>

<h2 id=sec-3>3. Results</h2>
<div class=wide><table id=tab-1><caption><b>Table 1.</b> Index build per set (one node). Wall time includes prepare (reading jsonl or parquet into text and offsets); speedup against infini-gram mini on the same set in parentheses (blue = faster). Rate = GB of text per node-hour. RAM = peak resident memory in GB (fsx: the largest single process; up to 6 run at once). Disk = peak scratch use (GB, infini-gram mini only). Size columns are bytes per text byte: "search" is the index without text (infini-gram mini: data.fm9 + meta.fm9; fsx: wavelet tree + SA samples + offsets), "total" adds what is needed to print snippets (fsx: raw text and metadata). Hover a time for its steps. The 1 TB infini-gram mini row (italics) is the 46 GB rate extrapolated linearly, not a run.</caption>
<tr><th>set</th><th>method</th><th>text GB</th><th>wall</th><th>GB/h</th><th>GPUs</th><th>RAM</th><th>disk</th><th>search size</th><th>total size</th><th>shards</th></tr>
{''.join(rows1)}</table></div>
<figure id=fig-1>{fig1}<figcaption><b>Fig. 1.</b> Build wall time against text size, one point per set (fastest fsx configuration per set; hover a point). The dashed line is the infini-gram mini 46 GB rate extended to 1 TB.<div class=sub>Data: results/build/*.json. Both axes log scale.</div></figcaption></figure>

<div class=wide><table id=tab-2><caption><b>Table 2.</b> Count latency on fw-46g (mean ms over 100 queries per length), infini-gram mini against fsx ({PF}), with the speedup of fsx in parentheses (blue = faster). Last row: geometric mean of the speedups. A 1-byte count needs no index access in fsx (its range is read from the in-memory C array of each shard), hence the large first row. Runs: {pair_note}.</caption>
<tr><th rowspan=2>query bytes</th><th colspan=2>ram</th><th colspan=2>mmap (warm)</th><th colspan=2>cold</th></tr>
<tr><th>infini-gram mini</th><th>fsx</th><th>infini-gram mini</th><th>fsx</th><th>infini-gram mini</th><th>fsx</th></tr>
{''.join(rows2)}</table></div>
<figure id=fig-2>{fig2}<figcaption><b>Fig. 2.</b> Mean count latency against query length on fw-46g for both engines and on fw-1t for fsx ({q1t_e}; 1 TB is memory-mapped since the index does not fit in RAM). Hover a point for its value.<div class=sub>Data: results/query/*_count. Both axes log scale.</div></figcaption></figure>

<div class=wide><table id=tab-3><caption><b>Table 3.</b> Speedup of fsx over infini-gram mini per set: geometric mean over query lengths of the latency ratio, for counting, one snippet and ten snippets. fw-1g and fw-10g: both engines in the same job (run_set.sbatch, fsx v1 code); fw-46g as in <a href="#tab-2">Table 2</a>.</caption>
<tr><th rowspan=2>set</th><th rowspan=2>fsx run</th><th colspan=3>ram</th><th colspan=3>mmap</th><th colspan=3>cold</th></tr>
<tr><th>count</th><th>snippet</th><th>10 snippets</th><th>count</th><th>snippet</th><th>10 snippets</th><th>count</th><th>snippet</th><th>10 snippets</th></tr>
{''.join(rows3)}</table></div>

<div class=wide><table id=tab-4><caption><b>Table 4.</b> Snippet latency on fw-46g (mean ms): the first match of the query with the given context on each side, or the first 10 matches with &plusmn;100 bytes, including the count. Speedup of fsx in parentheses. Runs as in <a href="#tab-2">Table 2</a>.</caption>
<tr><th rowspan=2>request</th><th colspan=2>ram</th><th colspan=2>mmap (warm)</th><th colspan=2>cold</th></tr>
<tr><th>infini-gram mini</th><th>fsx</th><th>infini-gram mini</th><th>fsx</th><th>infini-gram mini</th><th>fsx</th></tr>
{''.join(rows4)}</table></div>

<div class=wide><table id=tab-5><caption><b>Table 5.</b> Batch counting throughput (queries per second, 10,000 queries of 5-50 bytes) by number of threads (fw-1t: 64 CPUs were free, so 64 threads). For fsx single-search rows, parentheses give the gain over infini-gram mini measured in the same job (blue = more); for interleaved rows, the gain over fsx searching one query at a time. Date in ET.</caption>
<tr><th>set</th><th>mode</th><th>method</th>{''.join(f"<th>{t} thread{'s' if t != '1' else ''}</th>" for t in TH)}<th>run</th></tr>
{''.join(rows5)}</table></div>

<h3 id=sec-3-1>3.1 One terabyte</h3>
<div class=wide><table id=tab-6><caption><b>Table 6.</b> fsx build on fw-1t, one node. Prepare reads the 320 parquet files ({secs(g1t['prepare_s']) if g1t else ''} with 48 processes in the v2 run). Step columns are process-hours summed over shards (processes run concurrently, one per GPU): SA = suffix array, BWT and samples; tree = wavelet tree; write = writing index files (v2: also the text); GPU util is the mean nvidia-smi utilization during the build. Sizes in TB: search structures, and the total with text and metadata (for v3, the prepare parts it reads in place).</caption>
<tr><th class=l>index</th><th>GPUs</th><th>shards</th><th>prepare</th><th>build</th><th>wall</th><th>SA h</th><th>tree h</th><th>write h</th><th>GPU util</th><th>search TB</th><th>total TB</th></tr>
{''.join(rows6)}</table></div>
<div class=wide><table id=tab-7><caption><b>Table 7.</b> fsx query latency on fw-1t (mean ms; {best1t['shards'] if best1t else 640} shards; v3 query code, which searches the shards of one query interleaved in up to 32 threads). mmap: memory-mapped and warm, 100 queries per length; cold: page cache dropped before each query, first {nq_cold} queries per length. The v2 index ran on {host_v2} (16 CPUs, node shared with other jobs), the v3 index on {host_v3} (64 CPUs); the two indexes differ only in where the text is stored, so the gap between the warm columns comes mostly from the nodes. infini-gram mini was not run at 1 TB.</caption>
<tr><th rowspan=2>query</th><th colspan=2>v2 index (text copied)</th><th colspan=2>v3 index (text in place)</th></tr>
<tr><th>mmap</th><th>cold</th><th>mmap</th><th>cold</th></tr>
{''.join(rows7)}</table></div>

<h2 id=sec-4>4. Analysis</h2>
<ol>
<li><b>Where the build time goes.</b> infini-gram mini spends about half its time building suffix arrays in parts and merging them (Rust) and the other half in sdsl building the compressed index from the BWT (<a href="#tab-1">Table 1</a>, hover the times). It also writes about {ig46['peak_disk_gb'] / gb(ig46['text_bytes']):.0f} bytes of scratch per byte of text (peak {ig46['peak_disk_gb']:,.0f} GB at 46 GB). fsx v1 already beats it on CPU through libsais and a parallel wavelet-tree build; the suffix array is still {c46['steps_sum_over_shards'][next(k for k in c46['steps_sum_over_shards'] if k.startswith('suffix'))] / c46['steps_sum_over_shards']['total']:.0%} of the CPU build. On GPU, libcubwt computes a 2 GB suffix array in about 3 s, against about 38 s for 16-thread libsais.</li>
<li><b>The GPU build is now bound by IO and CPU work.</b> Mean GPU utilization was {g46.get('gpu_util_mean_pct', 0):.0f}% at 46 GB and {(g1t or {{}}).get('gpu_util_mean_pct', 0):.0f}% (v2) and {(g31t or {{}}).get('gpu_util_mean_pct', 0):.0f}% (v3) at 1 TB. In the v2 1 TB build, writing the index took {g1t['steps_sum_over_shards']['write'] / g1t['steps_sum_over_shards']['total']:.0%} of process time, most of it copying 1.2 TB of text and metadata that already sat on disk in the prepare parts. v3 reads the parts in place: write time fell from {g1t['steps_sum_over_shards']['write'] / 3600:.2f} to {g31t['steps_sum_over_shards']['write'] / 3600:.2f} process-hours and the build step from {secs(g1t['build_s'])} to {secs(g31t['build_s'])}, with {g31t['gpus']} GPUs instead of {g1t['gpus']} (<a href="#tab-6">Table 6</a>). Prepare (reading parquet, {secs(g31t['prepare_s'])}) is now the larger part of the 1 TB wall time.</li>
<li><b>Why queries are faster.</b> A count is m backward-search steps. In sdsl's <code>wt_huff&lt;rrr_vector&gt;</code> each rank decodes RRR blocks and walks several cache lines; in fsx it reads one 64-byte line. With the index in RAM this gives a {cnt_ram:.0f}x faster count. From a cold cache both engines pay one disk read per wavelet-tree level and step, so the gain shrinks to {cnt_cold:.1f}x and comes from the smaller number of distinct pages fsx touches and from early verification on long queries, which replaces hundreds of steps with one text read (<a href="#fig-2">Fig. 2</a>). Snippets are the largest gain because infini-gram mini decodes each context byte with an LF step, while fsx reads the bytes directly.</li>
<li><b>Shards cost throughput; interleaving wins it back.</b> fsx splits 46 GB into {c46['shards'] if c46 else 28} shards (the GPU suffix array fits 2.2 GB), so every query runs {c46['shards'] if c46 else 28} searches where infini-gram mini runs one. Searching them one after another, a single fsx thread counts {tp46['qps']['1'] if tp46 else 0:,.0f} queries/s against {tp_igm1 or 0:,.0f} for infini-gram mini. Keeping 16 searches in flight per thread and prefetching their next lines overlaps the memory misses: {il1 or 0:.1f}x more on 1 thread and {il16 or 0:.1f}x on 16 (<a href="#tab-5">Table 5</a>). At 128 threads both fsx modes reach about the same rate, likely the memory system's limit, {tp46['qps']['128'] / tpi['qps']['128'] if tp46 and tpi else 0:.0f}x that of infini-gram mini, which stops scaling beyond 16 threads. A single query spreads its shards over up to 32 threads and interleaves the rest, which matters at 1 TB with {best1t['shards'] if best1t else 640} shards (<a href="#tab-7">Table 7</a>).</li>
<li><b>Counts agree</b> between the engines on {sum(a[3] for a in agree):,} of {n_cmp:,} comparisons (all sets and modes where both ran){'' if agree_all else '; those runs used an earlier query set that contained newlines'}. While setting this up it turned out that infini-gram mini returns 0 for any query containing a newline, tab or carriage return: its prepare step stores those bytes as 0 (on fw-1g, its count for the byte 0x00 equals the fsx count for newline, 4,786,439). The query set therefore has no bytes below 0x20; fsx indexes all bytes.</li>
<li><b>The cost is disk space.</b> fsx stores uncompressed bitvectors (about 0.67 bytes per text byte for the Huffman-shaped tree) and the raw text, {fxsize:.1f}x the text in total against {igsize:.2f}x. At 1 TB that is {fsx_index_bytes(best1t) / 1e12 if best1t else 0:.1f} TB. If the text is kept anyway, as in v3, the search structures alone are {fsx_index_bytes(g46, False) / g46['text_bytes']:.2f}x.</li>
</ol>
<details class="more fail" id=sec-4-1><summary>Unsuccessful: approaches that were tried and replaced (one-line results in each item)</summary>
<ul>
<li><b>BWT with auxiliary indexes from libcubwt 1.6</b> (<code>libcubwt_bwt_aux</code>) to get SA samples without the full suffix array: it allows at most 255 auxiliary indexes, too few for sampling every 32 rows. Replaced by libcubwt 1.0's <code>libcubwt_sa</code> with BWT and sampling kernels on the device.</li>
<li><b>Copying the suffix array to the host</b> to build the BWT and samples there: 10.6 s per 2 GB shard, against 3.3 s with both computed on the GPU.</li>
<li><b>3 GB shards on GPU</b>: out of memory on an 80 GB H100 (libcubwt needs about 30 bytes per text byte), so shards are capped at 2.2 GB.</li>
<li><b>A looser early-verification trigger</b> (verify when few rows remain, regardless of how much pattern is left): absent 1000-byte queries became 8x slower (0.156 against 0.019 ms on fw-1g), because many rows were located before the search would have ended on its own. The trigger now requires at most 4 rows and at least 2 &times; rows &times; 32 remaining bytes.</li>
<li><b>An OpenMP team for every multi-shard query</b> in the first version: about 12 ms per query from starting the threads. v2 searches up to 8 shards in sequence; v3 again spreads the shards of one query over threads (needed for cold reads, <a href="#tab-2">Table 2</a>), which costs a few hundredths of a millisecond on warm short queries.</li>
<li><b>Cold mode with <code>posix_fadvise</code> alone</b> left mapped pages resident, so the first cold numbers were warm ones; they were rerun with <code>madvise(MADV_DONTNEED)</code> on the mappings as well.</li>
<li><b>Interleaving 16 shards per thread for a single query</b>: on fw-46g (28 shards) this used only 2 threads, and the count got slower than v2's one thread per shard (1000-byte queries 0.835 against 0.257 ms warm; 10-byte queries 65 against 20 ms cold, since a page fault stalls its whole thread). Shards are now spread over up to 32 threads first and interleaved only beyond that.</li>
<li><b>Resuming an interrupted prepare</b>: prepare treated an input file as done when its first part existed, so after a cancelled start, 46 parquet files lost their second part and the first v3 1 TB index held 937 instead of 1,041 GB of text. Prepare now writes a marker per finished file and redoes the rest from scratch; the v3 1 TB build was rerun from a clean directory.</li>
<li><b>Testing the 1 TB index in RAM mode</b>: the test process was killed for lack of memory (the index is about twice the 944 GB of RAM), which ended job 2711297 before its query benchmarks; they were rerun memory-mapped (job 2711357).</li>
</ul></details>

<h2 id=sec-5>5. Next steps</h2>
<ul>
<li><b>Smaller index</b>: compress the stored text in independently decodable blocks (zstd, about 0.3x), and use compressed bitvectors only in the large lower levels of the wavelet tree; both keep snippets as direct reads.</li>
<li><b>Fewer, larger shards</b>: 640 shards per TB cost one search each per query. Merging 2.2 GB GPU suffix arrays into larger shards on the CPU, or a GPU suffix array that spills to host memory, would cut per-query work at 1 TB and above.</li>
<li><b>GPU wavelet tree and direct writes</b>: the GPU sits idle most of the build; moving the wavelet-tree build to the device and writing with O_DIRECT would bring the build closer to the disk bandwidth.</li>
<li><b>Serving</b>: a long-running server holding the shards mapped, batching concurrent requests through the interleaved search, and a document-level view (all matches of one document, with metadata) as on infini-gram-mini.io.</li>
</ul>

<details id=sec-cost><summary>Computational cost</summary>
<p>{len(jobs)} Slurm jobs, {nh:.1f} node-hours in total, {gh:.1f} H100 GPU-hours. CPU jobs held one node's CPUs and no GPUs; GPU utilization of the build jobs is in <a href="#tab-6">Table 6</a>. The 1 TB download (641 GB of parquet) ran on the login node. Throughput: fsx builds {(g46['text_bytes'] / 1e9) / (g46['wall_s'] / 3600):,.0f} GB of text per node-hour with GPUs at 46 GB, infini-gram mini {(ig46['text_bytes'] / 1e9) / (ig46['wall_s'] / 3600):,.0f}. Times in ET.</p>
<div class=wide><table><tr><th>job</th><th>name</th><th>node</th><th>state</th><th>start</th><th>hours</th><th>CPUs</th><th>GPUs</th></tr>{jrows}</table></div>
</details>
<details id=sec-repro><summary>Reproducibility</summary>
<pre>
cd ~/misc/ilogs/research/fast-search     # data_root -> /data20/chandan.singh/fast-search (sources, data, venv); .venv -> data_root/.venv (uv, Python 3.11)
# data: FineWeb sample-10BT (15 parquet) and sample-350BT (first 320 parquet) into data_root/data/fineweb_raw
.venv/bin/python scripts/download_fineweb.py --sample 10BT && .venv/bin/python scripts/download_fineweb.py --sample 350BT --files 320
.venv/bin/python scripts/make_jsonl.py && .venv/bin/python scripts/make_queries.py
make -C fsx B=build_dev4                 # fsx binaries + Python module (needs libsais, libcubwt v1.0.0 in data_root/src, CUDA 12); jobs pick it with FSX_BUILD=build_dev4
sbatch -J ilfs01-fw-1g  scripts/run_set.sbatch fw-1g  "_s1:1:1"            # infini-gram mini build + queries, fsx v1 (also fw-10g, fw-46g)
sbatch -J ilfs01-v2-fw-46g --gres=gpu:6 --export=ALL,CPU_TOO=1 scripts/run_v2.sbatch fw-46g data_root/data/fw10bt_jsonl/fw-46g
sbatch -J ilfs01-cmp-fw-46g --export=ALL,FSX_BUILD=build_dev4 scripts/run_cmp.sbatch fw-46g data_root/data/fw10bt_jsonl/fw-46g
sbatch -J ilfs01-v2-fw-1t --gres=gpu:6 --export=ALL,RAM=0,PREP_PROCS=48 scripts/run_v2.sbatch fw-1t data_root/data/fineweb_raw/sample/350BT
sbatch -J ilfs01-v3-fw-1t-build --gres=gpu:4 --export=ALL,RAM=0,PREP_PROCS=48,NQ_COLD=20,FSX_BUILD=build_dev3,FRESH=1,CHAIN_BENCH=1,PHASE=build scripts/run_v3.sbatch fw-1t data_root/data/fineweb_raw/sample/350BT   # submits PHASE=bench on the same node
# v3 query code on the v2 index: PHASE=old on the node holding the v2 run's scratch (run_v2.sbatch stops before deleting it if a step fails)
.venv/bin/python scripts/job_costs.py && .venv/bin/python report_01.py
</pre>
<p>Prompt for a coding agent: "In ~/misc/ilogs/research/fast-search, compare infini-gram mini (github.com/xuhaoxh/infini-gram-mini, commit e628b09) with
fsx (fsx/: byte-level FM-index, Huffman-shaped wavelet tree in 64-byte rank lines, SA samples every 32 rows, raw text stored for snippets, GPU suffix
arrays with libcubwt 1.0 in shards of at most 2.2 GB, early verification for long patterns, interleaved prefetching searches) on FineWeb text: subsets of
1, 10 and 57 one-GB jsonl chunks of sample-10BT and the first 320 parquet files of sample-350BT (about 1 TB of text). For each set record build wall
time, steps, peak memory and disk, and index size; query latency for counting (100 queries per length 1-1000 bytes, no bytes below 0x20) and snippets
(&plusmn;50 / &plusmn;500 bytes, 10 snippets &plusmn;100) with the index in RAM, memory-mapped and with a cold page cache; and counting throughput with 1, 16
and 128 threads. Check counts against brute force and between engines. Keep large files in /data20/chandan.singh/fast-search, run jobs with the
scripts in scripts/, and render reports/01_infinigram_mini_fsx.html with report_01.py."</p>
</details>
</body></html>
"""


def number_links(h):
    """Cross-references link only the number, as in compress_v1: 'Table <a>1</a>', 'Sec. <a>2</a>'."""
    return re.sub(r'<a href="#((?:fig|tab|sec)-[\w-]+)">(Fig\.|Table|Sec\.) (\d+(?:\.\d+)*)([^<]*)</a>',
                  lambda m: f'{m.group(2)} <a href="#{m.group(1)}">{m.group(3)}</a>{m.group(4)}', h)


def green(h):
    """Main color = compress_v1's dark green (wp_post.recolor, read-only import); links and gains stay blue."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("wp_post", os.path.join(HERE, "..", "compress_v1", "ilogs_research", "wp_post.py"))
    wp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wp)
    h = wp.recolor(h)
    keep_blue = "<style>a{color:#1864ab} a:hover{color:#145591} .dd.pos{color:#1c7ed6}</style>"
    return h.replace("</head>", keep_blue + "</head>", 1)


def main():
    B, Q, TP, jobs = load()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(green(number_links(render(B, Q, TP, jobs))))
    print("wrote", OUT)
    subprocess.run([sys.executable, os.path.join(HERE, "..", "compress_v1", "reports", "make_index.py")], check=True)


if __name__ == "__main__":
    main()
