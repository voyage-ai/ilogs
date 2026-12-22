"""Render research/search/reports/01_infinigram_mini_fsx.html: infini-gram mini against fsx (this folder's FM-index) on
FineWeb-Edu sample-10BT (46 GB of text), CPU only. Three metrics per index: size on disk, fit time (build wall time) and
inference time (query latency), then the iterations that changed fsx, inference speed first.

Inputs (research/search/results/): build/<engine>_fwe.json (scripts/fsx_build.py, scripts/parse_build.py),
query/<engine>_fwe_<mode>.json (scripts/bench_query.py), throughput/<engine>_fwe_ram.json (scripts/bench_throughput.py),
jobs.json (scripts/job_costs.py). The rows shown are listed in ROWS; missing files are skipped. Rebuilds the reports index.
  .venv/bin/python report_01.py
"""
import html, json, math, os, re, subprocess, sys
from datetime import datetime
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "reports", "01_infinigram_mini_fsx.html")
SET = "fwe"
ET = ZoneInfo("America/New_York")
E = html.escape
LENS = ["5", "10", "20", "50", "100", "200", "500", "1000"]      # inference time = mean count latency over these lengths
SNIP = ["5_500", "10_500", "20_500", "50_500", "100_500"]        # one snippet, +-500 bytes of context
C_IGM, C_START, C_BEST = "#f47230", "#257de0", "#00b894"         # dataviz default slots (validated on the light surface)

# rows (results/report01_rows.json): {"eng": engine tag, "name": short name, "change": what changed against the row above};
# the first row is the reference (infini-gram mini), the second the fsx start, the last the best fsx


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def metrics(eng, q_eng=None):
    b = jl(f"{RES}/build/{eng}_{SET}.json")
    q = {m: jl(f"{RES}/query/{q_eng or eng}_{SET}_{m}.json") for m in ("ram", "cold")}
    tp = jl(f"{RES}/throughput/{eng}_{SET}_ram.json")
    r = {"eng": eng, "b": b, "q": q}
    text = 45984030010  # bytes of document text (fsx prepare count, as infini-gram mini's)
    if b:
        r["fit_s"] = b["wall_s"]
    if q["ram"]:
        r["size"] = q["ram"]["index_bytes"] / text
        r["gb"] = q["ram"]["index_bytes"] / 1e9
    for m in ("ram", "cold"):
        if q[m]:
            ls = [L for L in LENS if L in q[m]["count"]]
            r[f"count_{m}"] = sum(q[m]["count"][L]["mean"] for L in ls) / len(ls) * 1e3
            r[f"snip_{m}"] = sum(q[m]["snippet"][k]["mean"] for k in SNIP if k in q[m]["snippet"]) / len(SNIP) * 1e3
    if tp:
        r["qps"] = (tp.get("qps_il") or tp["qps"])["128"]
    return r


def ms(x):
    if x is None:
        return "&ndash;"
    return f"{x:,.0f}" if x >= 100 else f"{x:.1f}" if x >= 10 else f"{x:.2f}" if x >= 1 else f"{x:.3f}"


def us(x):  # ms -> microseconds text
    return "&ndash;" if x is None else f"{x * 1e3:,.0f} &micro;s" if x < 1 else f"{x:.1f} ms"


def fmt_t(s):
    return "&ndash;" if s is None else f"{s / 60:.1f} min" if s >= 90 else f"{s:.0f} s"


def ratio(ref, x, low_better=True):
    if not ref or not x:
        return ""
    r = ref / x if low_better else x / ref
    cls = "pos" if r > 1.0001 else "neg" if r < 0.9999 else ""
    s = f"{r:.0f}x" if r >= 10 else f"{r:.1f}x" if r >= 1 else f"{r:.2f}x"
    return f' <span class="dd {cls}">({s})</span>'


def loglog(series, W, H, xlab, ylab, xticks, yticks, xfmt, yfmt, aria):
    """series: [(name, color, [(x, y, tip)])]; log-log axes; legend on top; hover = <title> on a large hit circle"""
    L, R, T, Bm = 62, 14, 34, 44
    lx0, lx1, ly0, ly1 = (math.log10(v) for v in (xticks[0], xticks[-1], yticks[0], yticks[-1]))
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
    lx = L
    for name, col, _ in series:
        o.append(f'<line x1="{lx}" y1="12" x2="{lx + 18}" y2="12" stroke="{col}" stroke-width="2"/>'
                 f'<circle cx="{lx + 9}" cy="12" r="4" fill="{col}" stroke="var(--surface-0)" stroke-width="2"/>'
                 f'<text x="{lx + 24}" y="16" fill="var(--text-2)">{E(name)}</text>')
        lx += 30 + 6.3 * len(name)
    for name, col, pts in series:
        pts = [p for p in pts if p[1]]
        o.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="' + " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y, _ in pts) + '"/>')
        for x, y, tip in pts:
            o.append(f'<g><title>{E(tip)}</title><circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4.5" fill="{col}" stroke="var(--surface-0)" stroke-width="2"/>'
                     f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="11" fill="transparent"/></g>')
    o.append("</svg>")
    return "".join(o)


def lfmt(y):
    return f"{y * 1000:g} &micro;s" if y < 1 else f"{y:g} ms" if y < 1000 else f"{y / 1000:g} s"


AG = os.path.join(RES, "agent")
AGENT_ROWS = [("report_old", "fsx v10 (as tuned on web text)"), ("report_new", "+ common blocks skipped by galloping"),
              ("report_ht", "+ cost model, heavy-string tree"), ("report_seg", "+ six segments built in parallel")]


def qps_text():
    q = {e: (jl(f"{AG}/qps_{e}.json") or {}).get("qps") for e in ("interleave", "pair0", "pair1")}
    if not all(q.values()):
        return ""
    m = lambda x: f"{x / 1e6:.1f}"
    i = q["interleave"]
    return (f"<p><b>Throughput</b> (one segment, 460,000 distinct queries, engine time only). One thread answers {i['one_1'] / 1e3:.0f},000 counts per "
            f"second, or {i['batch8_1'] / 1e3:.0f},000 when it works on 8 queries at once, so that waits for memory overlap. With 64 threads on both "
            f"sockets: {m(i['one_64'])} and {m(i['batch8_64'])} million. A copy of the index for each socket (twice the RAM), each with 64 threads and "
            f"running at the same time: {m(q['pair0']['one_64'] + q['pair1']['one_64'])} and {m(q['pair0']['batch8_64'] + q['pair1']['batch8_64'])} million "
            f"together. These runs last only 0.1 to 0.2 s each, so take them as approximate.</p>")


def agent_section():
    """Agent logs: held-out queries (scripts/agent_queries.py --seed 2), one row per version; per-query rows in results/agent/."""
    c = jl(f"{AG}/corpus.json")
    ig = jl(f"{AG}/igm_ram.json")
    fit = (jl(f"{AG}/fsx_fit.json") or {}).get("fsx_fit_s")
    ht = jl(f"{AG}/htree_256.json")
    seg, seg12 = jl(f"{AG}/pseg6_fit.json"), jl(f"{AG}/pseg12_fit.json")
    rows = ([("igm", "infini-gram mini")] if ig else []) + AGENT_ROWS
    st = lambda v: (sum(v) / len(v) * 1e6, sorted(v)[len(v) // 2] * 1e6, sorted(v)[int(.99 * len(v))] * 1e6)
    f = lambda x: f"{x:,.0f}" if x >= 100 else f"{x:.1f}"
    tr = []
    for e, name in rows:
        d, cold = jl(f"{AG}/{e}_ram.json" if e == "igm" else f"{AG}/{e}.json"), jl(f"{AG}/{e}_cold.json")
        r = d["rows"]
        a = st([x["s"] for x in r])
        ft = (jl(f"{AG}/igm_fit.json") or {}).get("igm_fit_s") if e == "igm" else seg["index_s"] + seg["tables_s"] if e == "report_seg" else fit + (ht["seconds"] if e == "report_ht" else 0)
        g = lambda k: st([x["s"] for x in r if k(x)])[1]
        cm = st([x["s"] for x in cold["rows"]]) if cold else None
        tr.append(f"<tr{' class=ref' if e == 'igm' else ''}><td class=l>{E(name)}</td><td>{d['index_bytes'] / c['bytes']:.2f}x</td><td>{fmt_t(ft)}</td>"
                  f"<td>{f(a[0])}</td><td>{f(a[1])}</td><td>{f(a[2])}</td><td>{f(g(lambda x: x['len'] < 47))}</td>"
                  f"<td>{f(g(lambda x: x['len'] >= 47 and 1 <= x['count'] <= 10))}</td><td>{f(g(lambda x: x['len'] >= 47 and x['count'] > 1000))}</td>"
                  f"<td>{'&ndash;' if not cm else f'{cm[0] / 1e3:.1f}'}</td></tr>")
    ratio_c = lambda e: sum(x["s"] for x in jl(f"{AG}/igm_cold.json")["rows"]) / sum(x["s"] for x in jl(f"{AG}/{e}_cold.json")["rows"])
    vs = (f" Against infini-gram mini on the same queries the one-segment index is {st([x['s'] for x in ig['rows']])[0] / st([x['s'] for x in jl(f'{AG}/report_ht.json')['rows']])[0]:.0f}x "
          f"faster in RAM and {ratio_c('report_ht'):.0f}x cold.") if ig else ""
    o, n = (st([x["s"] for x in jl(f"{AG}/{e}.json")["rows"]]) for e in ("report_old", "report_ht"))
    return f"""<h2 id=sec-6>6. Agent logs</h2>
<p>The versions above were tuned on web text, where a long string usually occurs once. Agent logs repeat system prompts, tool output and
runs of spaces. {c['bytes'] / 1e9:.1f} GB of logs from {len(c['per_source'])} agent sources ({c['docs'] / 1e6:.0f}M events, one document per
event; sessions with a detected credential left out) were indexed with v10 unchanged. A mean count took {f(o[0])} &micro;s, against about
6 &micro;s on web text (<a href="#tab-3">Table 3</a>). Two changes brought it to {f(n[0])} &micro;s.{vs}</p>
<ul>
<li><b>Common blocks.</b> The 24-byte table stepped through every entry of a block, and some blocks occur very often. It now jumps over them,
and leaves a pattern to the FM-index when an estimate says that is faster.</li>
<li><b>Heavy-string tree.</b> Every string with at least 256 occurrences belongs to one node of a suffix tree of {ht['ht_nodes'] / 1e6:.0f}M nodes,
found by hashing prefixes of the pattern (about log2 of its length in lookups) and confirmed with one comparison with the text. It costs
{ht['bytes'] / 1e9:.1f} GB and {ht['seconds']:.0f} s of fit time.</li>
<li><b>Segments.</b> Six indexes over a sixth of the text each, built at the same time, cut fit time from {fmt_t(fit + ht['seconds'])} to
{fmt_t(seg['index_s'] + seg['tables_s'])} ({fmt_t(seg12['index_s'] + seg12['tables_s'])} with twelve). A query searches them on one thread each,
which keeps its latency but uses six threads: on one thread it takes {f(st([x['s'] for x in jl(f'{AG}/tune/seg_t1.json')['rows']])[0])} &micro;s
(tuning queries). New logs can be added as a new segment.</li>
</ul>
<table id=tab-3><caption><b>Table 3.</b> {c['bytes'] / 1e9:.1f} GB of agent logs: size (x the text), fit time (one build), and latency of one count in &micro;s
(cold in ms) on 6,000 queries used for no tuning: strings of 5-1000 bytes cut at random positions, paths, error lines, identifiers, and
strings with one letter changed. The three medians on the right are for strings under 47 bytes, and of 47 bytes or more with 1-10 and with
over 1,000 matches. Cold: 600 of the queries. Fit times are single builds on different nodes of the same type. All runs bound to one CPU socket.{'' if ig else ' infini-gram mini on this corpus is still being built.'}</caption>
<tr><th class=l>index</th><th>size</th><th>fit</th><th>mean</th><th>median</th><th>p99</th><th>&lt;47 B</th><th>47+ B, 1-10</th><th>47+ B, &gt;1,000</th><th>cold mean, ms</th></tr>
{''.join(tr)}</table>
{qps_text()}
<p>All rows returned the same counts. infini-gram mini cannot find the smallest byte of its corpus; in these logs that is the space, so one
document holding a newline was added for both engines. Latency varies by about 10% between identical runs. Queries are not in the
repository because they quote the logs.</p>
"""


def render(rows, jobs):
    ref, start, best = rows[0], rows[1], rows[-1]
    now = datetime.now(ET).strftime("%Y-%m-%d %H:%M")
    stats = jl(os.path.join(HERE, "data_root", "data", "fwe_jsonl", "stats.json")) or {}
    docs = stats.get("docs", 9672101)

    # Table 1: the three metrics per row; diffs against infini-gram mini
    t1 = []
    for i, r in enumerate(rows):
        cls = ' class="ref"' if i == 0 else ' class="gap"' if i == 1 else ""
        d = (lambda k, lb=True: ratio(ref.get(k), r.get(k), lb)) if i else (lambda k, lb=True: "")
        t1.append(f"<tr{cls}><td class=l>{E(r['name'])}</td><td>{r['size']:.2f}x{d('size')}</td><td>{fmt_t(r.get('fit_s'))}{'*' if r.get('fit_reused') else ''}{d('fit_s')}</td>"
                  f"<td>{ms(r.get('count_ram'))}{d('count_ram')}</td><td>{ms(r.get('count_cold'))}{d('count_cold')}</td>"
                  f"<td>{ms(r.get('snip_ram'))}{d('snip_ram')}</td><td>{ms(r.get('snip_cold'))}{d('snip_cold')}</td></tr>")
    # Table 2: iteration log; diffs against the row above
    t2 = []
    for i, r in enumerate(rows[1:], 1):
        p = rows[i - 1] if i > 1 else None
        d = (lambda k: ratio(p.get(k), r.get(k))) if p else (lambda k: "")
        t2.append(f"<tr><td class=l>{i - 1 if i > 1 else 'start'}</td><td class=l>{E(r['name'])}</td><td class=l style='white-space:normal'>{r['change']}</td>"
                  f"<td>{r['size']:.2f}x</td><td>{fmt_t(r.get('fit_s'))}</td><td>{ms(r.get('count_ram'))}{d('count_ram')}</td><td>{ms(r.get('count_cold'))}{d('count_cold')}</td></tr>")
    # Fig. 1: count latency against length, reference / start / best, warm and cold
    panels = []
    for m, title in (("ram", "index in RAM"), ("cold", "cold: page cache dropped before each query")):
        ser = []
        for r, col in ((ref, C_IGM), (start, C_START), (best, C_BEST)):
            q = r["q"][m]
            if q:
                ser.append((r["name"], col, [(int(L), q["count"][L]["mean"] * 1e3, f"{r['name']}, {L} bytes: {ms(q['count'][L]['mean'] * 1e3)} ms")
                                             for L in ["2"] + LENS if L in q["count"]]))
        yt = [0.1, 1, 10, 100, 1000, 3000] if m == "cold" else [0.001, 0.01, 0.1, 1, 3]
        panels.append(f'<div><div class=ptitle>{title}</div>' + loglog(ser, 460, 270, "query length in bytes (log scale)", "mean count latency",
                                                                       [2, 10, 100, 1000], yt, lambda x: f"{x:g}", lfmt, f"count latency, {m}") + "</div>")
    nh = sum(j["hours"] for j in jobs)
    jrows = "".join(f"<tr><td>{j['id']}</td><td class=l>{E(j['name'])}</td><td class=l>{E(j['node'])}</td><td>{j['start']}</td>"
                    f"<td>{j['hours']:.2f}</td><td>{j['cpus']}</td></tr>" for j in jobs)
    sp = lambda k: ref[k] / best[k]
    hq = {e: metrics(e, e) for e in ("igm_held", "fsx_held")}
    held = lambda k: hq["igm_held"][k] / hq["fsx_held"][k]
    fair = (f"<p>Checks. The versions were tuned with the queries of <a href=\"#tab-1\">Table 1</a>, so v10 and infini-gram mini were also run on "
            f"queries cut from another part of the corpus and used for nothing else (100 per length in RAM, 50 cold): counts "
            f"{ms(hq['fsx_held']['count_ram'])} against {ms(hq['igm_held']['count_ram'])} ms in RAM ({held('count_ram'):.0f}x) and "
            f"{ms(hq['fsx_held']['count_cold'])} against {ms(hq['igm_held']['count_cold'])} ms cold ({held('count_cold'):.0f}x). On the same queries "
            f"with one letter changed (72% of them do not occur) fsx takes {ms(metrics('fsx_miss', 'fsx_miss')['count_ram'])} ms and infini-gram mini "
            f"{ms(metrics('igm_miss', 'igm_miss')['count_ram'])} ms. The two engines returned the same count for all 3,000 queries. "
            f"An earlier version of this page gave 167x in RAM: infini-gram mini had not been bound to one socket, which makes it "
            f"{metrics('igm_unbound', 'igm_unbound')['count_ram'] / ref['count_ram']:.2f}x faster.</p>")
    summary = (f"We index FineWeb-Edu (46.0 GB of text, {docs / 1e6:.1f}M documents) on one CPU node (128 hardware threads), no GPU, and measure three "
               f"things: index size, fit time and inference time (count latency, mean over query lengths 5-1000 bytes). "
               f"infini-gram mini: {ref['size']:.2f}x the text, fit {fmt_t(ref['fit_s'])}, count {ms(ref['count_ram'])} ms in RAM and "
               f"{ms(ref['count_cold'])} ms from a cold disk. Best fsx ({E(best['name'])}): {best['size']:.2f}x the text, fit {fmt_t(best.get('fit_s'))}, "
               f"count {ms(best['count_ram'])} ms in RAM ({sp('count_ram'):.0f}x faster) and {ms(best['count_cold'])} ms cold ({sp('count_cold'):.0f}x), "
               f"snippets {sp('snip_ram'):.0f}x faster in RAM. fsx pays for speed with size: it keeps the raw text next to the index. "
               f"On agent logs, which repeat far more, it needed two further changes (<a href=\"#sec-6\">Sec. 6</a>). Generated {now} ET.")
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Fast corpus search on CPU: infini-gram mini and fsx</title><link rel=stylesheet href="../../compress/reports/theme.css">
<style>.dd{{font-size:.68rem;color:var(--text-2);font-weight:400}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}}
.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:12px}} .ptitle{{font-size:.8rem;color:var(--text-2);margin:4px 0 0 62px}}
table td, table th{{white-space:nowrap}} td.l, th.l{{text-align:left}} tr.gap td{{border-top:2px solid var(--border)}} pre{{white-space:pre-wrap}}</style>
<script>function openTo(h){{const el=h&&document.getElementById(h.slice(1));if(!el)return;for(let d=el.closest("details");d;d=d.parentElement.closest("details"))d.open=true;el.scrollIntoView();}}
addEventListener("hashchange",()=>openTo(location.hash));addEventListener("DOMContentLoaded",()=>openTo(location.hash));
document.addEventListener("click",e=>{{const a=e.target.closest('a[href^="#"]');if(a)setTimeout(()=>openTo(a.getAttribute("href")),0);}});</script></head><body>
<nav class=topnav><a href="../../compress/reports/index.html">&larr; All reports</a></nav>
<h1>01. Fast corpus search on CPU: infini-gram mini and fsx</h1>
<table id=tab-1><caption><b>Table 1.</b> Key results, one row per version (each new iteration adds a row): size (index, text and metadata on
disk, x the 46.0 GB of text), fit time (jsonl to usable index, 128 hardware threads) and inference time (ms, one query at a time; mean over query
lengths 5-1000 bytes for counts and 5-100 bytes for snippets; RAM = index in memory, cold = page cache dropped before every query) of
infini-gram mini (shaded baseline) and fsx, all on the same CPU node type, no GPU. In parentheses: how many times better than
infini-gram mini (blue better, red worse). infini-gram mini and v6-v10 run bound to one CPU socket, v0-v5 unbound. Fit times are
single runs and vary: the same 46 GB suffix array took 830 to 1,280 s, so v4-v10 do not differ in fit time beyond noise; * = the index build
of the row above reused, plus its new tables timed separately. Changes per row in <a href="#tab-2">Table 2</a>; metric details in <a href="#sec-2">Sec. 2</a>.</caption>
<tr><th class=l>index</th><th>size</th><th>fit time</th><th>count, RAM</th><th>count, cold</th><th>snippet, RAM</th><th>snippet, cold</th></tr>
{''.join(t1)}</table>
<p class=box><b>Summary.</b> {summary}</p>
<ul class=lead>
<li><b>Goal:</b> count any byte string in a large corpus and return the text around its matches, as fast as possible, on CPU.</li>
<li><b>Data:</b> FineWeb-Edu sample-10BT (<a href="#sec-1">Sec. 1</a>).</li>
<li><b>Metrics:</b> size, fit time, inference time (<a href="#sec-2">Sec. 2</a>); results in <a href="#tab-1">Table 1</a>, iterations in <a href="#tab-2">Table 2</a>.</li>
<li><b>Hardware:</b> one node with two Intel Xeon Platinum 8468V (88 physical cores, 176 hardware threads; jobs get 128 threads), 944 GB RAM, local NVMe; no GPU.</li>
</ul>

<h2 id=sec-1>1. Data</h2>
<p><a href="https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu">FineWeb-Edu</a> sample-10BT: {docs:,} English web documents that an
educational-quality classifier scored 3 or higher, 46.0 GB of UTF-8 text (14 parquet files, 27 GB compressed; the copy the ilogs
compression project downloaded). Each document keeps its metadata (url, id, quality score), returned with every snippet.
Queries are byte strings cut at random from the first 200,000 documents: 100 per length of 1, 2, 5, 10, 20, 50, 100, 200, 500 and
1000 bytes, starting at a word boundary, without newlines or tabs (infini-gram mini cannot match those).</p>

<h2 id=sec-2>2. Metrics</h2>
<ul>
<li><b>Size</b>: bytes on disk of everything a query reads (index, text and metadata), divided by the 46.0 GB of text.</li>
<li><b>Fit time</b>: wall time from the jsonl files to a usable index, on 128 hardware threads.</li>
<li><b>Inference time</b>: mean latency of one count query (number of occurrences), over the query lengths 5-1000 bytes, with the index
in RAM and from a cold disk (page cache dropped before every query; 20 queries per length). Also the latency of one snippet (the match
with 500 bytes of context on each side, plus the document's metadata). One query at a time, from Python.</li>
</ul>

<h2 id=sec-3>3. Results</h2>
<p><a href="#tab-1">Table 1</a> (top of the page) has the key numbers; <a href="#fig-1">Fig. 1</a> breaks count latency down by query length.</p>
<figure id=fig-1>{''.join(['<div class=two>'] + panels + ['</div>'])}
<figcaption><b>Fig. 1.</b> Count latency against query length for infini-gram mini, the fsx start and the best fsx, in RAM (left) and from a
cold disk (right). <span class=sub>Mean of 100 queries per length (20 cold), one query at a time; log-log axes; hover for values.</span></figcaption></figure>

{fair}

<h2 id=sec-4>4. Iterations</h2>
<p>Each step changed one thing and kept it only if inference got faster without a large cost elsewhere; inference speed came first.</p>
<table id=tab-2><caption><b>Table 2.</b> fsx iterations in order. Size, fit time and count latency (ms, as in <a href="#tab-1">Table 1</a>);
in parentheses the speedup over the row above (blue faster, red slower).</caption>
<tr><th class=l>step</th><th class=l>index</th><th class=l>change</th><th>size</th><th>fit time</th><th>count, RAM</th><th>count, cold</th></tr>
{''.join(t2)}</table>
<details class="more"><summary>Settings explored and not kept (dev runs; numbers from repeated or fresh queries as stated)</summary>
<ul>{''.join(f'<li>{E(x)}</li>' for x in EXPLORED)}</ul></details>

<h2 id=sec-5>5. Next steps</h2>
<ul>{''.join(f'<li>{x}</li>' for x in NEXT)}</ul>

{agent_section()}
<details id=sec-cost><summary>Computational cost</summary>
<p>{len(jobs)} Slurm jobs, {nh:.1f} node-hours, all CPU (no GPU). Times in ET.</p>
<table><tr><th>job</th><th class=l>name</th><th class=l>node</th><th>start</th><th>hours</th><th>CPUs</th></tr>{jrows}</table>
</details>
<details id=sec-repro><summary>Reproducibility</summary>
<pre>{E(REPRO)}</pre>
</details>
</body></html>"""


NEXT, EXPLORED = [], []  # set from report01_rows.json
REPRO = """In ~/misc/ilogs/research/search (README.md; data_root -> /data20/chandan.singh/fast-search, .venv -> data_root/.venv),
compare infini-gram mini (github.com/xuhaoxh/infini-gram-mini, commit e628b09, data_root/src) with fsx (fsx/: FM-index with a
Huffman-shaped wavelet tree and the raw text kept for snippets) on FineWeb-Edu sample-10BT
(/data20/chandan.singh/data/agent_logs/raw/fineweb_edu/sample/10BT, read-only), CPU only (one node, 128 hardware threads, --gres=gpu:0, P4).
1. scripts/make_jsonl.py --raw <that dir> --out data_root/data/fwe_jsonl --subsets all; scripts/make_queries.py --src
   data_root/data/fwe_jsonl/chunks/chunk_00_00.jsonl --out results/queries_fwe.json.
2. infini-gram mini build and benchmarks: scripts/run_fwe.sbatch (sbatch -J ilfs01-fwe; SKIP_IGM unset).
3. fsx: make -C fsx B=build_final; scripts/run_final.sbatch builds the rows of results/report01_rows.json
   (scripts/fsx_build.py with the shard size, sampling mode and rate given there) and benchmarks them with scripts/bench_query.py
   (ram, cold with 20 queries per length) on the same node as infini-gram mini's benchmarks.
4. scripts/job_costs.py, then .venv/bin/python report_01.py.
Metrics: size = index_bytes of bench_query (every file a query maps) / 45,984,030,010 text bytes; fit = build wall time end to end;
inference = mean count latency over lengths 5-1000 bytes (snippets 5-100 bytes, 500 bytes of context)."""


def number_links(h):
    return re.sub(r'<a href="#((?:fig|tab|sec)-[\w-]+)">(Fig\.|Table|Sec\.) (\d+(?:\.\d+)*)([^<]*)</a>',
                  lambda m: f'{m.group(2)} <a href="#{m.group(1)}">{m.group(3)}</a>{m.group(4)}', h)


def green(h):
    """Main color = compress's dark green (wp_post.recolor, read-only import); links and gains stay blue."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("wp_post", os.path.join(HERE, "..", "compress", "ilogs_research", "wp_post.py"))
    wp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wp)
    return wp.recolor(h).replace("</head>", "<style>a{color:#1864ab} a:hover{color:#145591} .dd.pos{color:#1c7ed6}</style></head>", 1)


def main():
    global NEXT, EXPLORED
    cfg = json.load(open(os.path.join(RES, "report01_rows.json")))
    NEXT, EXPLORED = [E(x) for x in cfg["next"]], cfg.get("explored", [])
    rows = []
    for r in cfg["rows"]:
        m = metrics(r["eng"], r.get("q_eng"))
        m.update(r)
        if m.get("count_ram") is not None and m.get("count_cold") is not None:  # rows still being measured are left out
            rows.append(m)
    jobs = [j for j in (jl(f"{RES}/jobs.json") or []) if j["name"] in cfg.get("jobs", []) or str(j["id"]) in map(str, cfg.get("job_ids", []))]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(green(number_links(render(rows, jobs))))
    print("wrote", OUT)
    subprocess.run([sys.executable, os.path.join(HERE, "..", "compress", "reports", "make_index.py")], check=True)


if __name__ == "__main__":
    main()
