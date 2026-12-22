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
              ("report_ht", "+ cost model, heavy-string tree"), ("report_seg", "same, six segments built in parallel"),
              ("report_f1_1", "+ BWT as runs, compact tables, anchor table"), ("report_f1_6", "same, six segments built in parallel"),
              ("report_f2_1", "+ events, sessions, newest 10 of common strings"), ("report_f2_6", "same, six segments built in parallel")]


def qps_text():
    q, b = (jl(f"{AG}/f1_qps_{e}.json") for e in ("interleave", "bind"))
    if not q or not b:
        return ""
    q, b, m = q["qps"], b["qps"], lambda x: f"{x / 1e6:.1f}"
    old, new = ([sum(x["s"] for x in jl(f"{AG}/{e}.json")["rows"]) / 6000 * 1e6 for e in es] for es in (("f1_old_same_node", "f1_old_same_node_again"), ("report_f1_1", "f1_new_again")))
    return (f"<p><b>Same node.</b> Rows of <a href=\"#tab-1\">Table 1</a> ran on different nodes. On one node, two runs each, the version before the last change takes {old[0]:.1f} and {old[1]:.1f} &micro;s per count and the last one "
            f"{new[0]:.1f} and {new[1]:.1f}.</p><p><b>Throughput</b> (one segment, 460,000 distinct queries, engine time only). One thread answers {q['one_1'] / 1e3:.0f},000 counts per second, or {q['batch8_1'] / 1e3:.0f},000 when it works on 8 "
            f"queries at once. With 64 threads: {m(q['one_64'])} and {m(q['batch8_64'])} million on both sockets, {m(b['one_64'])} and {m(b['batch8_64'])} million on one socket with its own memory. These runs last under 0.1 s, "
            f"so take them as approximate.</p>")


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
        if e != "igm" and not (jl(f"{AG}/{e}.json") and jl(f"{AG}/{e}_cold.json")):
            continue  # still being measured
        d, cold = jl(f"{AG}/{e}_ram.json" if e == "igm" else f"{AG}/{e}.json"), jl(f"{AG}/{e}_cold.json")
        r = d["rows"]
        a = st([x["s"] for x in r])
        ft = (jl(f"{AG}/igm_fit.json") or {}).get("igm_fit_s") if e == "igm" else sum((jl(f"{AG}/{e[7:]}_fit.json") or {})[k] for k in ("index_s", "tables_s")) if e.startswith(("report_f1", "report_f2")) else seg["index_s"] + seg["tables_s"] if e == "report_seg" else fit + (ht["seconds"] if e == "report_ht" else 0)
        g = lambda k: st([x["s"] for x in r if k(x)])[1]
        cm = st([x["s"] for x in cold["rows"]]) if cold else None
        tr.append(f"<tr{' class=ref' if e == 'igm' else ''}><td class=l>{E(name)}</td><td>{d['index_bytes'] / c['bytes']:.2f}x</td><td>{fmt_t(ft)}</td>"
                  f"<td>{f(a[0])}</td><td>{f(a[1])}</td><td>{f(a[2])}</td><td>{f(g(lambda x: x['len'] < 47))}</td>"
                  f"<td>{f(g(lambda x: x['len'] >= 47 and 1 <= x['count'] <= 10))}</td><td>{f(g(lambda x: x['len'] >= 47 and x['count'] > 1000))}</td>"
                  f"<td>{'&ndash;' if not cm else f'{cm[0] / 1e3:.1f}'}</td></tr>")
    ratio_c = lambda e: sum(x["s"] for x in jl(f"{AG}/igm_cold.json")["rows"]) / sum(x["s"] for x in jl(f"{AG}/{e}_cold.json")["rows"])
    vs = (f" Against infini-gram mini on the same queries the one-segment index is {st([x['s'] for x in ig['rows']])[0] / st([x['s'] for x in jl(f'{AG}/report_ht.json')['rows']])[0]:.0f}x "
          f"faster in RAM and {ratio_c('report_ht'):.0f}x cold.") if ig else ""
    bf, af, Qs = jl(f"{AG}/base/fsx.json"), jl(f"{AG}/base/fsx_f2_1.json") or jl(f"{AG}/base/fsx_ev.json"), jl(f"{AG}/base/sets.json")
    pk = lambda d, p: sorted(x["events_s"] for x, y in zip(d["rows"], Qs) if y == "agent searches")[int(p * Qs.count("agent searches"))]
    tx = lambda x: f"{x * 1e6:.1f} &micro;s" if x < 1e-5 else f"{x * 1e6:,.0f} &micro;s" if x < 1e-3 else f"{x * 1e3:.1f} ms"
    evb, eva, evc = tx(pk(bf, .5)), tx(pk(af, .5)), tx(pk(af, .99))
    o, n = (st([x["s"] for x in jl(f"{AG}/{e}.json")["rows"]]) for e in ("report_old", "report_ht"))
    top = f"""<table id=tab-1><caption><b>Table 1.</b> {c['bytes'] / 1e9:.1f} GB of agent logs: size (x the text), fit time (one build), and latency of one count in &micro;s
(cold in ms) on 6,000 queries used for no tuning: strings of 5-1000 bytes cut at random positions, paths, error lines, identifiers, and
strings with one letter changed. The three medians on the right are for strings under 47 bytes, and of 47 bytes or more with 1-10 and with
over 1,000 matches. Cold: 600 of the queries. Fit times are single builds on different nodes of the same type. All runs bound to one CPU socket.{'' if ig else ' infini-gram mini on this corpus is still being built.'}</caption>
<tr><th class=l>index</th><th>size</th><th>fit</th><th>mean</th><th>median</th><th>p99</th><th>&lt;47 B</th><th>47+ B, 1-10</th><th>47+ B, &gt;1,000</th><th>cold mean, ms</th></tr>
{''.join(tr)}</table>"""
    return top, f"""<h2 id=sec-6>6. Agent logs</h2>
<p>The versions above were tuned on web text, where a long string usually occurs once. Agent logs repeat system prompts, tool output and
runs of spaces. {c['bytes'] / 1e9:.1f} GB of logs from {len(c['per_source'])} agent sources ({c['docs'] / 1e6:.0f}M events, one document per
event; sessions with a detected credential left out) were indexed with v10 unchanged. A mean count took {f(o[0])} &micro;s, against about
6 &micro;s on web text (<a href="#tab-1">Table 1</a>). Two changes, the first two below, brought it to {f(n[0])} &micro;s.{vs}</p>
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
<li><b>Runs.</b> The BWT of logs is a sequence of runs of equal bytes (7.3 bytes per run). Stored as runs in blocks of 1,024 rows it takes 18.6 GB instead of 54.2, at no measurable cost in time. Denser hash
tables, compact marks and compressed metadata save another 15 GB or so.</li>
<li><b>Anchor table.</b> The 24-byte table stored every 24th position, so a string had to be looked up at 24 alignments. The new table stores positions that the text itself selects (minimizers: in every 24
neighboring strings of 24 bytes, the one with the smallest hash). A string of 47 bytes or more selects the same positions wherever it occurs, so a few lookups find all its matches. On one node and the tuning
queries this took the mean from 13 to 8.4 &micro;s, for 9.5 GB more. Searches that agents run are rarely that long (<a href="00_plan.html">report 00</a>).</li>
<li><b>Events of common strings.</b> A search needs the matching events, newest first, and the matches of a string in an FM-index are not in order of time, so all of them had to be located: {evb} for the
median of the searches that agents ran in these logs, seconds for common strings, and no answer beyond a million matches. Now every node of the common-string tree stores the number of events and of sessions that
hold its string and its newest 10 events (10.9 GB). The median is {eva}, 99% take less than {evc}, and every string is answered exactly.</li>
<li><b>Tried and dropped.</b> The text as 2-byte codes of a dictionary of 65,536 strings, with pointers for blocks that occur earlier, takes 16.5 GB instead of 49.7 and brought the index to 1.0x the text, but
counts were 37% slower, and speed comes first.</li>
</ul>
{qps_text()}
<p>All rows returned the same counts. infini-gram mini cannot find the smallest byte of its corpus; in these logs that is the space, so one
document holding a newline was added for both engines. Latency varies by about 10% between identical runs. Queries are not in the
repository because they quote the logs.</p>
"""


BASE = [("fsx", "fsx (this work), 1 thread", "any string"), ("sa", "suffix array *, 1 thread", "any string"), ("tantivy", "tantivy 0.27, 1 thread", "whole words, any case"), ("trigram", "trigram index *, 1 thread", "any string of 3+ bytes"),
        ("scan", "scan with memmem *, 128 threads", "any string"), ("rg", "ripgrep 13, 128 threads", "any string"), ("grep", "grep, one process", "any string"), ("duckdb", "DuckDB 2.0, 128 threads", "any string")]


def base_table():
    """Other engines on the same strings: matching events and the newest 10 (results/agent/base/, scripts/run_base.sbatch)."""
    B, c = f"{AG}/base", jl(f"{AG}/corpus.json")
    Q = jl(f"{B}/sets.json")
    me = next((x for x in ("fsx_f2_1", "fsx_ev") if jl(f"{B}/{x}.json")), None)
    if not Q or not me:
        return ""
    ref, t, tb = jl(f"{B}/{me}.json")["rows"], [], c["bytes"]
    pg = sorted(r["k100_t16"] * 1e3 for r in jl(f"{AG}/pages.json"))
    p16, p99 = f"{pg[len(pg) // 2]:.1f} ms", f"{pg[int(.99 * len(pg))]:.0f} ms"
    INF = float("inf")
    no = {}
    lt = lambda x: "&ndash;" if x is None else "not answered" if x == INF else f"{x * 1e6:.1f} &micro;s" if x < 1e-5 else f"{x * 1e6:,.0f} &micro;s" if x < 1e-3 else f"{x * 1e3:,.1f} ms" if x < 1 else f"{x:.1f} s"
    q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else None
    for e, name, what in BASE:
        row = e
        e = me if e == "fsx" else e
        if os.path.exists(f"{B}/{e}.jsonl"):
            r, m = [json.loads(l) for l in open(f"{B}/{e}.jsonl")], jl(f"{B}/{e}.build.json")
        elif jl(f"{B}/{e}.json"):
            m = jl(f"{B}/{e}.json"); r = m["rows"]
        else:
            continue
        fit = m.get("build_s")
        if row == "fsx":
            k = jl(f"{AG}/{'f2_1' if jl(f'{AG}/f2_1_fit.json') else 'f1_1'}_fit.json"); fit = k["index_s"] + k["tables_s"]
        if e in ("sa", "trigram", "scan"):
            m["bytes"] = m["bytes"]
        size = m.get("bytes")
        cells = []
        for st in ("agent searches", "test strings"):
            v = [x["events_s"] if x["events"] >= 0 else INF for x, y in zip(r, Q) if y == st and x["events_s"] is not None and x["events"] is not None]
            cells += [lt(q(v, .5)), lt(q(v, .99))]
            no[e, st] = sum(x == INF for x in v) / max(1, len(v))
        nw = [x["newest_s"] for x, y in zip(r, Q) if y == "agent searches" and x.get("newest_s", -1) >= 0]
        both = [(a, b) for a, b in zip(ref, r) if b["events"] is not None and b["events"] >= 0 and a["events"] >= 0]
        same = sum(a["events"] == b["events"] for a, b in both) / len(both)
        t.append(f"<tr{' class=ref' if row == 'fsx' else ''}><td class=l>{name}<div class=op>{what}</div></td><td>{'&ndash;' if not size else f'{size / tb:.2f}x'}</td><td>{'none' if not fit else fmt_t(fit)}</td>"
                 f"<td>{cells[0]}</td><td>{cells[1]}</td><td>{lt(q(nw, .5))}</td><td>{cells[2]}</td><td>{cells[3]}</td><td>{same * 100:.0f}%</td></tr>")
    return ("<table id=tab-5 class=base><caption><b>Table 5.</b> Other engines on the same logs, nodes of one type, everything in memory: time to find all matching events and the newest 10. 1,000 plain searches that agents ran in these logs and 1,000 of our test "
            "strings (100 in all for the engines that read the whole text, 40 for grep). grep and ripgrep only count the matching events; their time to the newest 10 would be longer. Size includes the text except for tantivy, which does not store it. &ldquo;Newest 10 only&rdquo;: stops at the tenth match, where the engine can. Same answer: share of strings with the number of events fsx finds. "
            "* written for this comparison; the trigram index follows the published design of Google Code Search and zoekt, which turbopuffer's globs and expressions also use. "
            f"fsx reads the answer for strings with 256 or more matches from its common-string tree and locates the matches of the others; it stores the newest 10 only: the newest 100 of a common string take {p16} (median) and {p99} (p99) on 16 threads. Strings with over 20 million matches are left "
            "unanswered by the suffix array.</caption>"
            "<tr><th class=l>engine</th><th>size</th><th>fit</th><th>agent searches,<br>median</th><th>p99</th><th>newest 10 only,<br>median</th><th>test strings,<br>median</th><th>p99</th><th>same<br>answer</th></tr>" + "".join(t) + "</table>")


def query_table():
    from query_types import Q
    tr = "".join(f"<tr><td class=l><b>{a}</b><div class=op>{b}</div></td><td class=l>{ex}</td><td class=l>{st}</td><td class=l>{out}</td></tr>" for a, b, ex, st, out, *_ in Q)
    return ("<table id=tab-2 class=q><caption><b>Table 2.</b> Queries of turbopuffer that we want to support (operator names from its docs), most useful for agent logs first, and how well we expect them to work. "
            "Expectations are guesses except where the prototype is mentioned; the plan with times, sizes and risks is <a href=\"00_plan.html\">report 00</a>.</caption>"
            f"<tr><th class=l>query</th><th class=l>example on agent logs</th><th class=l>today</th><th class=l>expectation</th></tr>{tr}</table>")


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
    agent_top, agent_text = agent_section()
    nh = sum(j["hours"] for j in jobs)
    jrows = "".join(f"<tr><td>{j['id']}</td><td class=l>{E(j['name'])}</td><td class=l>{E(j['node'])}</td><td>{j['start']}</td>"
                    f"<td>{j['hours']:.2f}</td><td>{j['cpus']}</td></tr>" for j in jobs)
    sp = lambda k: ref[k] / best[k]
    hq = {e: metrics(e, e) for e in ("igm_held", "fsx_held")}
    held = lambda k: hq["igm_held"][k] / hq["fsx_held"][k]
    fair = (f"<p>Checks. The versions were tuned with the queries of <a href=\"#tab-3\">Table 3</a>, so v10 and infini-gram mini were also run on "
            f"queries cut from another part of the corpus and used for nothing else (100 per length in RAM, 50 cold): counts "
            f"{ms(hq['fsx_held']['count_ram'])} against {ms(hq['igm_held']['count_ram'])} ms in RAM ({held('count_ram'):.0f}x) and "
            f"{ms(hq['fsx_held']['count_cold'])} against {ms(hq['igm_held']['count_cold'])} ms cold ({held('count_cold'):.0f}x). On the same queries "
            f"with one letter changed (72% of them do not occur) fsx takes {ms(metrics('fsx_miss', 'fsx_miss')['count_ram'])} ms and infini-gram mini "
            f"{ms(metrics('igm_miss', 'igm_miss')['count_ram'])} ms. The two engines returned the same count for all 3,000 queries. "
            f"An earlier version of this page gave 167x in RAM: infini-gram mini had not been bound to one socket, which makes it "
            f"{metrics('igm_unbound', 'igm_unbound')['count_ram'] / ref['count_ram']:.2f}x faster.</p>")
    ar = {e: jl(f"{AG}/{e}.json") for e in ("igm_ram", "igm_cold", "report_ht", "report_ht_cold", "report_f1_1", "report_f1_1_cold")}
    ac = jl(f"{AG}/corpus.json")
    now_e = "report_f1_1" if ar["report_f1_1"] and ar["report_f1_1_cold"] else "report_ht"
    am = lambda e: sum(x["s"] for x in ar[e]["rows"]) / len(ar[e]["rows"])
    gr, wd = jl(f"{AG}/greps.json"), jl(f"{AG}/words.json")
    summary = (f"fsx is an index for exact search in agent logs, on CPU. In {ac['bytes'] / 1e9:.0f} GB of logs it counts the matches of a string in {am(now_e) * 1e6:.1f} &micro;s on average from RAM and "
               f"{am(now_e + '_cold') * 1e3:.1f} ms from a cold disk, {am('igm_ram') / am(now_e):.0f}x and {am('igm_cold') / am(now_e + '_cold'):.0f}x faster than infini-gram mini, with the same counts (<a href=\"#tab-1\">Table 1</a>). "
               f"It pays with size: {ar[now_e]['index_bytes'] / ac['bytes']:.2f}x the text against {ar['igm_ram']['index_bytes'] / ac['bytes']:.2f}x. On {ref['size'] and 46.0:.0f} GB of web text the last measured version was {sp('count_ram'):.0f}x faster in RAM "
               f"(<a href=\"#tab-3\">Table 3</a>). It only counts and shows matches so far; <a href=\"#tab-2\">Table 2</a> lists the queries to add. The searches that agents run in these logs are short (median {gr['median_length']} bytes) and "
               f"{wd['pieces']['one whole word'] * 100:.0f}% of their pieces are one whole word, while our test strings are longer, so short strings and whole answers come next. Generated {now} ET.")
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Fast corpus search on CPU: infini-gram mini and fsx</title><link rel=stylesheet href="../../compress/reports/theme.css">
<style>.dd{{font-size:.68rem;color:var(--text-2);font-weight:400}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}}
.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:12px}} .ptitle{{font-size:.8rem;color:var(--text-2);margin:4px 0 0 62px}}
table td, table th{{white-space:nowrap}} table.q td{{white-space:normal;vertical-align:top}} .op{{font-size:.7rem;color:var(--text-2)}} td.l, th.l{{text-align:left}} tr.gap td{{border-top:2px solid var(--border)}} pre{{white-space:pre-wrap}}</style>
<script>function openTo(h){{const el=h&&document.getElementById(h.slice(1));if(!el)return;for(let d=el.closest("details");d;d=d.parentElement.closest("details"))d.open=true;el.scrollIntoView();}}
addEventListener("hashchange",()=>openTo(location.hash));addEventListener("DOMContentLoaded",()=>openTo(location.hash));
document.addEventListener("click",e=>{{const a=e.target.closest('a[href^="#"]');if(a)setTimeout(()=>openTo(a.getAttribute("href")),0);}});</script></head><body>
<nav class=topnav><a href="../../compress/reports/index.html">&larr; All reports</a></nav>
<h1>01. Fast search on CPU: infini-gram mini and fsx</h1>
{agent_top}
{query_table()}
{base_table()}
<p class=box><b>Summary.</b> {summary}</p>
<ul class=lead>
<li><b>Goal:</b> count any byte string in a large corpus and return the text around its matches, as fast as possible, on CPU.</li>
<li><b>Data:</b> agent logs, the target (<a href="#sec-6">Sec. 6</a>), and FineWeb-Edu, web text (<a href="#sec-1">Sec. 1</a>).</li>
<li><b>Metrics:</b> size, fit time, inference time (<a href="#sec-2">Sec. 2</a>); results on agent logs in <a href="#tab-1">Table 1</a>, on web text in <a href="#tab-3">Table 3</a>, its iterations in <a href="#tab-4">Table 4</a>.</li>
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
<table id=tab-3><caption><b>Table 3.</b> FineWeb-Edu (web text), one row per version: size (index, text and metadata on
disk, x the 46.0 GB of text), fit time (jsonl to usable index, 128 hardware threads) and inference time (ms, one query at a time; mean over query
lengths 5-1000 bytes for counts and 5-100 bytes for snippets; RAM = index in memory, cold = page cache dropped before every query) of
infini-gram mini (shaded baseline) and fsx, all on the same CPU node type, no GPU. In parentheses: how many times better than
infini-gram mini (blue better, red worse). infini-gram mini and v6-v10 run bound to one CPU socket, v0-v5 unbound. Fit times are
single runs and vary: the same 46 GB suffix array took 830 to 1,280 s, so v4-v10 do not differ in fit time beyond noise; * = the index build
of the row above reused, plus its new tables timed separately. Changes per row in <a href="#tab-4">Table 4</a>; metric details in <a href="#sec-2">Sec. 2</a>.</caption>
<tr><th class=l>index</th><th>size</th><th>fit time</th><th>count, RAM</th><th>count, cold</th><th>snippet, RAM</th><th>snippet, cold</th></tr>
{''.join(t1)}</table>
<p><a href="#fig-1">Fig. 1</a> breaks count latency on web text down by query length. The results on agent logs are in <a href="#tab-1">Table 1</a>.</p>
<figure id=fig-1>{''.join(['<div class=two>'] + panels + ['</div>'])}
<figcaption><b>Fig. 1.</b> Count latency against query length for infini-gram mini, the fsx start and the best fsx, in RAM (left) and from a
cold disk (right). <span class=sub>Mean of 100 queries per length (20 cold), one query at a time; log-log axes; hover for values.</span></figcaption></figure>

{fair}

<h2 id=sec-4>4. Iterations</h2>
<p>Each step changed one thing and kept it only if inference got faster without a large cost elsewhere; inference speed came first.</p>
<table id=tab-4><caption><b>Table 4.</b> fsx iterations in order. Size, fit time and count latency (ms, as in <a href="#tab-3">Table 3</a>);
in parentheses the speedup over the row above (blue faster, red slower).</caption>
<tr><th class=l>step</th><th class=l>index</th><th class=l>change</th><th>size</th><th>fit time</th><th>count, RAM</th><th>count, cold</th></tr>
{''.join(t2)}</table>
<details class="more"><summary>Settings explored and not kept (dev runs; numbers from repeated or fresh queries as stated)</summary>
<ul>{''.join(f'<li>{E(x)}</li>' for x in EXPLORED)}</ul></details>

<h2 id=sec-5>5. Next steps</h2>
<ul>{''.join(f'<li>{x}</li>' for x in NEXT)}</ul>

{agent_text}
<details id=sec-cost><summary>Computational cost</summary>
<p>{len(jobs)} Slurm jobs, {nh:.1f} node-hours, all CPU (no GPU). Times in ET.</p>
<table><tr><th>job</th><th class=l>name</th><th class=l>node</th><th>start</th><th>hours</th><th>CPUs</th></tr>{jrows}</table>
</details>
<details id=sec-repro><summary>Reproducibility</summary>
<pre>{E(REPRO)}</pre>
</details>
</body></html>"""


NEXT, EXPLORED = [], []  # set from report01_rows.json
REPRO = """In /misc/ilogs/research/search (README.md; data_root -> /data20/chandan.singh/fast-search, .venv -> data_root/.venv),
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


def renumber(h):
    """Tables numbered in reading order, whatever their ids were when written."""
    import re
    m = {o: str(i) for i, o in enumerate(re.findall(r"<table id=tab-(\d+)", h), 1)}
    h = re.sub(r"(<table id=tab-|href=\"#tab-|#tab-)(\d+)", lambda x: x.group(1) + "~" + m.get(x.group(2), x.group(2)), h)
    h = re.sub(r"(<b>Table |\">Table )(\d+)", lambda x: x.group(1) + m.get(x.group(2), x.group(2)), h)
    return h.replace("~", "")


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
    NEXT, EXPLORED = cfg["next"], cfg.get("explored", [])
    rows = []
    for r in cfg["rows"]:
        m = metrics(r["eng"], r.get("q_eng"))
        m.update(r)
        if m.get("count_ram") is not None and m.get("count_cold") is not None:  # rows still being measured are left out
            rows.append(m)
    jobs = [j for j in (jl(f"{RES}/jobs.json") or []) if j["name"] in cfg.get("jobs", []) or str(j["id"]) in map(str, cfg.get("job_ids", []))]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(green(number_links(renumber(render(rows, jobs)))))
    print("wrote", OUT)
    subprocess.run([sys.executable, os.path.join(HERE, "..", "compress", "reports", "make_index.py")], check=True)


if __name__ == "__main__":
    main()
