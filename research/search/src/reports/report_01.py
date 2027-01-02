"""Render research/search/reports/01_exact_search.html: exact search in agent logs, all engines and all ilogs versions in one table. Everything is read from
results/agent/ (scripts/run_agent*.sbatch, run_f1/f2/f3.sbatch, run_base*.sbatch, run_grep/rg/duckdb.sbatch). Rebuilds the reports index.
  .venv/bin/python report_01.py
"""

import html, json, os, re, subprocess, sys
from datetime import datetime
from dual_summary import socket_trials
import development
from paired_release import network_release
from release19 import paired19
from release18 import full_ingest18, dual18, stage18, paired18, network18, cold18, archive18, archive_transfer18, flat18, words18
from release_summary import comparison, heldout
from paired_release import paired_release, standard
from large_data import infini_trial, build_trials, distributed_search, scale_trial, archive_trial, dictionary, pilots, reference_runs, snapshot, terabyte
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # research/search
RES = os.path.join(HERE, "results")
AG = os.path.join(RES, "agent")
OUT = os.path.join(HERE, "reports", "01_exact_search.html")
ET = ZoneInfo("America/New_York")
E = html.escape
INF = float("inf")


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def fmt_t(s):
    return "&ndash;" if s is None else f"{s / 60:.1f} min" if s >= 90 else f"{s:.0f} s"


def ratio(ref, x):
    """How many times better than ref, colored; two digits, since times vary by 10%."""
    if not ref or not x:
        return ""
    r = ref / x

    def f(v):
        if v >= 10:
            v = float(f"{v:.2g}")
        return (
            f"{v / 1e6:,.0f}M"
            if v >= 1e7
            else f"{v / 1e6:.1f}M"
            if v >= 1e6
            else f"{v:,.0f}"
            if v >= 10
            else f"{v:.1f}"
        )

    cls = "pos" if r > 1.0001 else "neg" if r < 0.9999 else ""
    return (
        f' <span class="dd {cls}">({f(r)}x)</span>'
        if r >= 1
        else f' <span class="dd {cls}">({r:.2f}x)</span>'
        if r >= 0.1
        else f' <span class="dd {cls}">(1/{f(1 / r)}x)</span>'
    )


def renumber(h):
    """Tables numbered in reading order, whatever their ids were when written."""
    import re

    m = {o: str(i) for i, o in enumerate(re.findall(r"<table id=tab-(\d+)", h), 1)}
    h = re.sub(
        r"(<table id=tab-|href=\"#tab-|#tab-)(\d+)", lambda x: x.group(1) + "~" + m.get(x.group(2), x.group(2)), h
    )
    h = re.sub(r"(<b>Table |\">Table )(\d+)", lambda x: x.group(1) + m.get(x.group(2), x.group(2)), h)
    return h.replace("~", "")


def number_links(h):
    return re.sub(
        r'<a href="#((?:fig|tab|sec)-[\w-]+)">(Fig\.|Table|Sec\.) (\d+(?:\.\d+)*)([^<]*)</a>',
        lambda m: f'{m.group(2)} <a href="#{m.group(1)}">{m.group(3)}</a>{m.group(4)}',
        h,
    )


def green(h):
    """Main color = compress's dark green (wp_post.recolor, read-only import); links and gains stay blue."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "wp_post", os.path.join(HERE, "..", "compress", "ilogs_research", "wp_post.py")
    )
    wp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wp)
    return wp.recolor(h).replace(
        "</head>", "<style>a{color:#1864ab} a:hover{color:#145591} .dd.pos{color:#1c7ed6}</style></head>", 1
    )


# id, name, note
BASELINES = [
    ("igm", "infini-gram mini", "FM-index, 1 thread"),
    ("infinigram", "infini-gram 2.6", "whole tokens only, 1 thread"),
    ("grep", "grep", "no index, 1 process"),
    ("rg", "ripgrep 13", "no index, 128 threads"),
    ("scan", "scan in memory *", "no index, 128 threads"),
    ("duckdb", "DuckDB 2.0", "table in memory, 128 threads"),
    ("trigram", "trigram index *", "1 thread"),
    ("sa", "suffix array *", "1 thread"),
    ("tantivy", "tantivy 0.27", "whole words only, 1 thread"),
]
# count results, events results, fit, name, note
VERSIONS = [
    ("report_old", None, None, "v1: first version on logs", "tuned on web text"),
    ("report_new", None, None, "v2: + common blocks skipped", "in long searches"),
    ("report_ht", None, None, "v3: + common-string tree", "strings with 256+ matches"),
    ("report_f1_1", "fsx", "f1_1", "v4: + runs, anchor table", "text index 3x smaller"),
    ("report_f2_1", "fsx_f2_1", "f2_1", "v5: + stored events", "number and newest 10"),
    ("report_f3_1", "fsx_f3_1", "f3_1", "v6: + faster rare strings", "positions every 16 bytes"),
    ("v7/report", "../v7/agents", "f3_1", "v7: + fields, words, classifiers", "more kinds of queries"),
    ("v8/report", "../v8/agents", "f3_1", "v8: + stored event sets, shapes", "slow queries made fast"),
    ("v9/report", "../v9/agents", "f3_1", "v9: smaller tables, faster build", "steps side by side"),
    ("v10/report", "../v10/agents", "f3_1", "v10: made for many segments", "less work per segment"),
    ("v11/report", "../v11/agents", "f3_1", "v11: a third of the work to build", "only distinct phrases sorted"),
    ("v12/report", "../v12/agents", "f3_1", "v12: faster build, many segments", "servers, rankings"),
    ("v13/report", "../v13/agents", "f3_1", "v13: fewer reads from a disk", "strings in order"),
    ("v14/report", "../v14/agents", "f3_1", "v14: two strings, typos, filters", "reads asked for together"),
    ("v15/report", "../v15/agents", "f3_1", "v15: faster build, smaller index", "checked files"),
    ("v16/report", "../v16/agents", "f3_1", "v16: compact rows and smaller tables", "format 5"),
    ("v17/report", "../v17/agents", "f3_1", "v17: shared blocks and packed offsets", "format 6"),
    ("v18/report", "../v18/agents", "f3_1", "v18: shared rows and trigram lists", "format 7"),
    ("report_f3_6", "fsx_f3_6", "f3_6", "v6 in six segments", "built side by side, 6 threads"),
]


NEW = "v18/report"


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else None


def t(x):
    if x is None:
        return "&ndash;"
    if x == INF:
        return "over 20 s"
    return (
        f"{x * 1e6:.1f} &micro;s"
        if x < 1e-5
        else f"{x * 1e6:,.0f} &micro;s"
        if x < 1e-3
        else f"{x * 1e3:.1f} ms"
        if x < 1e-2
        else f"{x * 1e3:,.0f} ms"
        if x < 1
        else f"{x:.1f} s"
    )


def load():
    """One dict per row: size, fit, count (median, p99), cold (median), events (median, p99); seconds. The strings are the same for every engine: 1,000 test strings
    for counts and 1,000 searches of agents for events (the first of them for the slow engines: 100 in all, 40 for grep)."""
    B, tb = f"{AG}/base", jl(f"{AG}/corpus.json")["bytes"]
    sets, idx = (
        jl(f"{B}/sets.json"),
        jl(f"{B}/count_index.json"),
    )  # count_index: place of each test string in queries_report.json (scripts/bench_base.py index)
    rows = {}
    med = lambda v: (q(v, 0.5), q(v, 0.99))
    ev = lambda r: med(
        [
            x["events_s"] if x["events"] >= 0 else INF
            for x, s in zip(r, sets)
            if s == "agent searches" and x.get("events_s") is not None and x["events"] is not None
        ]
    )
    cold = jl(f"{B}/cold.json") or {}
    for e, name, note in BASELINES:
        if e in ("igm", "infinigram"):
            d, b = jl(f"{AG}/{e}_ram.json"), jl(f"{B}/{e}.json")
            rows[e] = dict(
                size=d["index_bytes"] / tb,
                fit=jl(f"{AG}/{e}_fit.json")[f"{e}_fit_s"],
                count=med([d["rows"][i]["s"] for i in idx]),
                cold=q([x["s"] for x in jl(f"{AG}/{e}_cold.json")["rows"]], 0.5),
                events=ev(b["rows"]) if b else (None, None),
            )
        else:
            if os.path.exists(f"{B}/{e}.jsonl"):
                r, m = [json.loads(x) for x in open(f"{B}/{e}.jsonl")], jl(f"{B}/{e}.build.json")
            else:
                m = jl(f"{B}/{e}.json")
                r = m["rows"]
            c = [
                x["count_s"] if x.get("count_s", -1) >= 0 else x["events_s"]
                for x, s in zip(r, sets)
                if s == "test strings" and x.get("events_s") is not None
            ]
            cs = q(cold[e], 0.5) if e in cold else q(m["cold_s"], 0.5) if m.get("cold_s") else None
            rows[e] = dict(
                size=m.get("bytes") / tb if m.get("bytes") else None,
                fit=m.get("build_s") or None,
                count=med(c),
                cold=cs,
                events=ev(r),
            )
        rows[e].update(name=name, note=note)
    seg = lambda f: (lambda k: k["index_s"] + k["tables_s"])(jl(f"{AG}/{f}_fit.json"))
    first = jl(f"{AG}/fsx_fit.json")["fsx_fit_s"]
    fits = {"report_old": first, "report_new": first, "report_ht": first + jl(f"{AG}/htree_256.json")["seconds"]}
    added = jl(f"{AG}/v7/fit_added.json")
    fits["v7/report"] = seg("f3_1") + sum(added.values())
    fits["v8/report"] = jl(f"{AG}/v8/fit.json")["all"]
    for v in ("v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18"):
        fits[v + "/report"] = jl(f"{AG}/{v}/fit.json")["all"]
    for c, e, f, name, note in VERSIONS:
        d, b = jl(f"{AG}/{c}.json"), jl(f"{B}/{e}.json") if e else None
        rows[c] = dict(
            size=d["index_bytes"] / tb,
            fit=fits.get(c) or seg(f),
            count=med([d["rows"][i]["s"] for i in idx]),
            cold=q([x["s"] for x in jl(f"{AG}/{c}_cold.json")["rows"]], 0.5),
            events=ev(b["rows"]) if b else (None, None),
            name=name,
            note=note,
        )
    for v in ("v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18"):
        rows[v + "/report"]["size"] = sum(int(l.split()[1]) for l in open(f"{AG}/{v}/files.txt")) / tb
    return rows


def the_table(R):
    ref = {k: R["igm"] for k in ("size", "fit", "count", "cold")} | {
        "events": R["grep"]
    }  # infini-gram mini did not finish the median search

    def cells(k0, r):
        def d(k, i=None):
            a, b = (ref[k][k], r[k]) if i is None else (ref[k][k][i], r[k][i])
            return "" if ref[k] is r or a is None or b is None or INF in (a, b) else ratio(a, b)

        t_ = lambda x: ("over 20 s" if k0 in ("igm", "infinigram") else "not answered") if x == INF else t(x)
        size = "&ndash;" if r["size"] is None else f"{r['size']:.2f}x{d('size')}"
        return (
            f"<td>{size}</td><td>{'none' if not r['fit'] else fmt_t(r['fit']) + d('fit')}</td><td>{t(r['count'][0])}{d('count', 0)}</td><td>{t(r['count'][1])}{d('count', 1)}</td><td>{t(r['cold'])}{d('cold')}</td>"
            f"<td>{t_(r['events'][0])}{d('events', 0)}</td><td>{t_(r['events'][1])}{d('events', 1)}</td>"
        )

    row = lambda k, cls="": (
        f"<tr{cls}><td class=l>{E(R[k]['name'])}<div class=op>{R[k]['note']}</div></td>{cells(k, R[k])}</tr>"
    )
    sec = lambda x: f"<tr class=sec><td class=l colspan=8>{x}</td></tr>"
    return (
        "<tr><th class=l rowspan=2>engine</th><th rowspan=2>size</th><th rowspan=2>fit time</th><th colspan=3 class=c>count the matches of a string</th><th colspan=2 class=c>find the events, newest 10 first</th></tr>"
        "<tr><th>median</th><th>slowest 1%</th><th>cold disk</th><th>median</th><th>slowest 1%</th></tr>"
        + sec("Baselines")
        + "".join(row(k, " class=ref" if k in ("igm", "grep") else "") for k, *_ in BASELINES)
        + sec("ilogs (this work), one row per version")
        + "".join(row(v[0], " class=best" if v[0] == NEW else "") for v in VERSIONS)
        + sec("ilogs v9 on larger data, times with the network")
        + "".join(large_row(*x) for x in LARGE)
    )


LARGE = [
    ("agent_logs", "agent logs, {tb:.2f} TB", "21 segments on 8 nodes", "8"),
    ("fineweb", "web pages (FineWeb), {tb:.2f} TB", "18 segments on 6 nodes", "6"),
]


def large(f):
    """one of the tests with about 1 TB: sums over its segments, and the times of searches"""
    r = jl(f"{AG}/tb/{f}.json")
    s = r["segments"]
    r["text"], r["n"] = sum(x["text"] for x in s), len(s)
    r["events"] = sum(x["events"] for x in s)
    r["size"] = sum(x["v9"] for x in s) / r["text"]
    r["filter"] = sum(x["filter"] for x in s) / r["text"]
    r["fit"] = [f(x["fit_s"] for x in s) for f in (min, max)]
    return r


def large_row(f, name, note, nodes):
    r = large(f)
    c, e, cold = (r["ask"][k] for k in (f"{nodes} count", f"{nodes} events", "cold count"))
    fit = f"{r['fit'][0] / 60:.0f} to {r['fit'][1] / 60:.0f} min<div class=op>per segment</div>"
    return (
        f"<tr><td class=l>{name.format(tb=r['text'] / 1e12)}<div class=op>{note}</div></td><td>{r['size']:.2f}x</td><td>{fit}</td>"
        f"<td>{t(c[0])}</td><td>{t(c[1])}</td><td>{t(cold[0])}</td><td>{t(e[0])}</td><td>{t(e[1])}</td></tr>"
    )


def query_table():
    from query_types import Q, times
    from report_00 import us

    st = {"yes": "works", "partly": "partly", "no": "not yet"}
    rows = "".join(
        f"<tr><td class=l><b>{a}</b><div class=op>{b}</div></td><td class=l>{ex}</td><td class=l>{st[s]}</td><td class=l>{times(tr, us)}</td><td class=l>{lim}</td></tr>"
        for a, b, ex, s, tr, how, lim in Q
    )
    return (
        "<table id=tab-2 class=q><caption><b>Table 2.</b> Query types to support, after turbopuffer (its operators in small print). Time: median / slowest 1% for the first 10 results on one thread, or for exact counts on 16 threads. How each works is in "
        f'<a href="00_plan.html">report 00</a>.</caption><tr><th class=l>query</th><th class=l>example on agent logs</th><th class=l>today</th><th class=l>time</th><th class=l>what limits it</th></tr>{rows}</table>'
    )


def render():
    R, now = load(), datetime.now(ET).strftime("%Y-%m-%d %H:%M")
    c, g, w = jl(f"{AG}/corpus.json"), jl(f"{AG}/greps.json"), jl(f"{AG}/words.json")
    jobs = [j for j in jl(f"{RES}/jobs.json") if j["name"].startswith("ilal02")]
    b, gm, first = R[NEW], R["igm"], R["report_old"]
    seg, pg = R["report_f3_6"], jl(f"{AG}/pages3/pages.json")
    pk = lambda k, p: t(q([x[k] for x in pg], p))
    x = lambda a, z: f"{a / z:,.0f}x"
    slow = ">20 s" if gm["events"][0] == INF else t(gm["events"][0])
    sizes = dict(l.split() for l in open(f"{AG}/v8/files.txt"))
    gbf = lambda f: f"{int(sizes[f]) / 1e9:.1f} GB"
    new = dict(l.split() for l in open(f"{AG}/v9/files.txt"))
    cut = lambda f: f"{int(sizes[f]) / 1e9:.1f} to {int(new[f]) / 1e9:.1f} GB"
    al, fw = large("agent_logs"), large("fineweb")
    ty3 = lambda k, i: t(al["types"][k]["new1"][i])
    v8, v9, v9r = R["v8/report"], jl(f"{AG}/v9/fit.json"), R["v9/report"]
    v10 = jl(f"{AG}/v10/fit.json")
    new10 = dict(l.split() for l in open(f"{AG}/v10/files.txt"))
    cut10 = lambda *f: f"{sum(int(new[x]) for x in f) / 1e9:.1f} to {sum(int(new10[x]) for x in f) / 1e9:.1f} GB"
    s3 = jl(f"{AG}/v10/segments3.json")
    was = lambda k, x="new1": f"{t(s3['v9'][k][x])} to {t(s3['v10'][k][x])}"
    v9a = [
        q(
            [
                x["events_s"]
                for x, y in zip(jl(f"{AG}/v10/v9_again_agents.json")["rows"], jl(f"{AG}/base/sets.json"))
                if y == "agent searches"
            ],
            p,
        )
        for p in (0.5, 0.99)
    ]
    size_of = lambda v: sum(int(l.split()[1]) for l in open(f"{AG}/{v}/files.txt"))  # bytes of an index of 50 GB
    one = size_of("v13")
    s13, p13 = jl(f"{AG}/v13/singles.json"), jl(f"{AG}/v13/pair.json")  # "from" says how each was measured
    m13 = lambda v, k: sum(x[k] for x in p13[v]) / len(p13[v])
    disk = lambda k, i=0: [s13["cold"][k][v][i] for v in ("v12", "v13")]
    node = {k: 4 * s13["node"][k][1] / 1e9 / s13["node"][k][0] * 3600 for k in ("usual", "short")}  # GB per hour
    ev13 = [
        q(
            [
                x["events_s"]
                for x, y in zip(jl(f"{AG}/v13/{f}.json")["rows"], jl(f"{AG}/base/sets.json"))
                if y == "agent searches"
            ],
            p,
        )
        for f in ("v12_again_agents", "agents")
        for p in (0.5, 0.99)
    ]
    s14, p14 = jl(f"{AG}/v14/singles.json"), jl(f"{AG}/v14/pair.json")
    m14 = lambda v, k: sum(x[k] for x in p14[v]) / len(p14[v])
    d14 = lambda k, i=0: [s14["cold"][k][v][i] for v in ("v13", "v14")]
    k14 = lambda kind, key="new1": [
        q([x[key] for x in jl(f"{AG}/v14/{f}types.json")[kind]], 0.5) for f in ("v13_again_", "")
    ]
    ct14 = [
        q([jl(f"{AG}/v14/{f}report.json")["rows"][i]["s"] for i in jl(f"{AG}/base/count_index.json")], 0.5)
        for f in ("v13_again_", "")
    ]
    ev14 = [
        q(
            [
                x["events_s"]
                for x, y in zip(jl(f"{AG}/v14/{f}agents.json")["rows"], jl(f"{AG}/base/sets.json"))
                if y == "agent searches"
            ],
            p,
        )
        for f in ("v13_again_", "")
        for p in (0.5, 0.99)
    ]
    s15, p15 = jl(f"{AG}/v15/singles.json"), jl(f"{AG}/v15/pair.json")
    m15 = lambda v, k: sum(x[k] for x in p15[v]) / len(p15[v])
    d15 = lambda k, i=0: [s15["cold"][k][v][i] for v in ("v14", "v15")]
    o15 = lambda how, i: [s15["opening"][v][how][i] for v in ("v14", "v15")]
    ct15 = [
        q([jl(f"{AG}/v15/{f}report.json")["rows"][i]["s"] for i in jl(f"{AG}/base/count_index.json")], 0.5)
        for f in ("v14_again_", "")
    ]
    ev15 = [
        q(
            [
                x["events_s"]
                for x, y in zip(jl(f"{AG}/v15/{f}agents.json")["rows"], jl(f"{AG}/base/sets.json"))
                if y == "agent searches"
            ],
            p,
        )
        for f in ("v14_again_", "")
        for p in (0.5, 0.99)
    ]
    r8 = jl(f"{AG}/v12/round8.json")  # tests of single changes of v12; "from" says which
    p12, sh = jl(f"{AG}/v12/pair.json"), jl(f"{AG}/v12/short_events.json")
    m12 = lambda v, k: sum(x[k] for x in p12[v]) / len(p12[v])
    kinds = jl(f"{AG}/base/sets.json")
    v12 = [
        q([x["events_s"] for x, y in zip(jl(f"{AG}/v12/{f}.json")["rows"], kinds) if y == "agent searches"], p)
        for f in ("v11_again_agents", "agents")
        for p in (0.5, 0.99)
    ]
    ct = [q([x["s"] for x in jl(f"{AG}/v12/{f}report.json")["rows"]], 0.5) for f in ("v11_again_", "")]
    per_h = lambda v: [
        c["bytes"] / 1e9 / m12(v, "all") * 3600,
        sh["text"] / 1e9 / sh[v]["all"] * 3600,
    ]  # GB of logs per hour, one build at a time: usual logs, short events
    days = {v: sorted(1e6 / x / 24 for x in per_h(v)) for v in ("v11", "v12")}
    rx8, srv, arr, rk = r8["regex"], r8["server"], r8["arrive"], r8["rank"]
    r7 = jl(
        f"{AG}/v11/round7.json"
    )  # what was measured for v11 outside of scripts/old/run_v11.sbatch; "from" says where
    pair = jl(f"{AG}/v11/pair.json")  # v10 and v11 built in turns on one node
    mean = lambda v, k: sum(x[k] for x in pair[v]) / len(pair[v])
    v11 = [
        q(
            [
                x["events_s"]
                for x, y in zip(jl(f"{AG}/v11/{f}agents.json")["rows"], jl(f"{AG}/base/sets.json"))
                if y == "agent searches"
            ],
            p,
        )
        for f in ("v10_again_", "")
        for p in (0.5, 0.99)
    ]
    rate = r7["node"]["segments"] * r7["node"]["gb"] / r7["node"]["seconds"] * 3600  # GB per hour and node
    rx, sv = r7["regex"], r7["servers"]
    qs = jl(f"{AG}/f3_qps_interleave.json")
    qps = (
        f"<li><b>Many searches at once.</b> One thread answers {qs['qps']['one_1'] / 1e3:.0f},000 counts per second and 64 threads {qs['qps']['one_64'] / 1e6:.1f} million (460,000 distinct strings; runs of about 0.1 s, so approximate).</li>"
        if qs
        else ""
    )
    tb18_all = jl(f"{AG}/v18/tb.json")["all"]
    h19 = jl(f"{AG}/v19/tb.json")["held"]
    summary = (
        f"ilogs search is an index for exact search in agent logs, on CPU. In {c['bytes'] / 1e9:.0f} GB of logs it finds the events of a typical search that agents ran, newest first, in {t(b['events'][0])}; 99% take less than {t(b['events'][1])}. "
        f"grep needs {t(R['grep']['events'][0])}, ripgrep on 128 threads {t(R['rg']['events'][0])}, and infini-gram mini {'more than 20 s' if gm['events'][0] == INF else t(gm['events'][0])}. Counting a string takes {t(b['count'][0])}, {x(gm['count'][0], b['count'][0])} faster than infini-gram mini. "
        f'It pays with size: {b["size"]:.2f}x the text against {gm["size"]:.2f}x. Six other engines for exact strings confirm the answers (<a href="#tab-1">Table 1</a>). On <a href="#tb-v18">1 TB</a>, v18 used {tb18_all["bytes"]["total"][1]/1e12:.2f} TB, {1-tb18_all["bytes"]["total"][1]/tb18_all["bytes"]["total"][0]:.1%} less than v17, with no clear change in build time. The newest version, v19, builds in {1-h19["wall_s"][1]/h19["wall_s"][0]:.0%} less time than v18 and is {1-h19["bytes"][1]/h19["bytes"][0]:.1%} smaller on 12 segments that were not used to make it (<a href="#tb-v19">Sec. 4</a>). Table 1 and the 28.5 GB tables still show v18. Generated {now} ET.'
    )
    tree = jl(f"{AG}/htree_256.json")
    ci = jl(f"{AG}/base/count_index.json")
    ab = [
        (lambda v: f"{min(v) * 1e6:.1f} to {max(v) * 1e6:.1f} &micro;s")(
            [q([jl_[j]["s"] for j in ci], 0.5) for jl_ in (jl(f"{AG}/v7/ab/{b_}.{i}.json")["rows"] for i in (1, 2, 3))]
        )
        for b_ in ("build_r6", "build_g13")
    ]
    fr = jl(f"{AG}/v7/agents.json")["rows"]
    done = lambda e: [
        (y, z) for y, z in zip(jl(f"{AG}/base/{e}.json")["rows"], fr) if y["events"] is not None and y["events"] >= 0
    ]
    igd = (sum(y["events"] != z["events"] for y, z in done("igm")), len(done("igm")))
    pairs = [
        (y, z, s)
        for y, z, s in zip(
            jl(f"{AG}/base/infinigram.json")["rows"], jl(f"{AG}/base/fsx.json")["rows"], jl(f"{AG}/base/sets.json")
        )
        if z["occ"]
    ]
    igt, igs = (
        100 * sum(y["occ"] == z["occ"] for y, z, s in pairs if s == k) / sum(s == k for _, _, s in pairs)
        for k in ("test strings", "agent searches")
    )
    tag = 100 * sum(y["events"] == z["events"] for y, z in done("tantivy")) / len(done("tantivy"))
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Fast exact search in agent logs</title><link rel=stylesheet href="../../compress/reports/theme.css">
<style>.dd{{font-size:.68rem;color:var(--text-2);font-weight:400}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}} .op{{font-size:.7rem;color:var(--text-2);font-weight:400}}
#tab-1{{font-size:.755rem;width:100%}} #tab-1 td, #tab-1 th{{padding-left:5px;padding-right:5px}} #tab-1 .dd{{font-size:.63rem}} #tab-1 .op{{font-size:.63rem}} table td, table th{{white-space:nowrap}} td.l, th.l{{text-align:left}} th.c{{text-align:center;border-bottom:1px solid var(--border)}} tr.sec td{{font-weight:600;padding-top:12px;border-bottom:2px solid var(--border);background:none}}
tr.best td{{font-weight:600}} tr.best .dd, tr.best .op{{font-weight:400}} table.q{{font-size:.755rem}} table.q td{{white-space:normal;vertical-align:top;padding:3px 7px}} table.q td:nth-child(3), table.q td:nth-child(4){{white-space:nowrap}} #tab-3 td:nth-child(3){{white-space:normal}} #tab-3 td:nth-child(2){{white-space:nowrap}} pre{{white-space:pre-wrap;overflow-wrap:anywhere}}
@media(max-width:1100px){{body{{overflow-wrap:anywhere}} #tab-1, #tab-2, #tab-3{{display:block;max-width:100%;overflow-x:auto}} table caption{{white-space:normal;text-align:left}}}}</style>
{development.STYLE}
<script>function openTo(h){{const el=h&&document.getElementById(h.slice(1));if(!el)return;for(let d=el.closest("details");d;d=d.parentElement.closest("details"))d.open=true;el.scrollIntoView();}}
addEventListener("hashchange",()=>openTo(location.hash));addEventListener("DOMContentLoaded",()=>openTo(location.hash));</script></head><body>
<nav class=topnav><a href="../../compress/reports/index.html">&larr; All reports</a></nav>
<h1>01. Fast exact search in agent logs</h1>
<table id=tab-1><caption><b>Table 1.</b> {c["bytes"] / 1e9:.1f} GB of agent logs: index size (x the text, text included except for tantivy), fit time, and time per search. In parentheses: how many times better (blue) or worse (red) than infini-gram mini, and in the two columns on the right than grep, because infini-gram mini did not finish half of those searches in 20 s. The last two rows are other, larger data (<a href="#sec-4">Sec. 4</a>).
Counts: 1,000 test strings; events: 1,000 searches that agents ran (100 of both kinds for engines that read the whole text or stop at 20 s, 40 for grep). Everything in memory except the column for a cold disk. * written for this comparison. Details in <a href="#sec-2">Sec. 2</a>.</caption>
{the_table(R)}</table>
{query_table()}
<p class=box><b>Summary.</b> {summary}</p>
<ul class=lead>
<li><b>Goal:</b> find any string in agent logs on CPUs. For large collections we prioritize a smaller index and faster builds while tracking both median and tail search latency.</li>
<li><b>Data:</b> logs of {len(c["per_source"])} agent sources (<a href="#sec-1">Sec. 1</a>).</li>
<li><b>Hardware:</b> one node with two Intel Xeon Platinum 8468V (88 physical cores; 128 of 176 hardware threads for the main 50 GB comparison), 944 GB RAM, local NVMe; no GPU.</li>
</ul>

<p>For the full list of experiments, including changes we dropped, <a href="#sec-7">search the development results</a>.</p>
<h2 id=sec-1>1. Data</h2>
<p>{c["bytes"] / 1e9:.1f} GB of text: {c["docs"] / 1e6:.0f} million events in {c["sessions"]:,} sessions, one document per event, with its source, session and line as metadata. Sessions with a detected credential were left out. The searches come from the logs themselves:
the agents ran grep, rg and search tools {g["patterns"]:,} times in a 12 GB sample. Their median length is {g["median_length"]} bytes, {g["share"]["alternation"] * 100:.0f}% are alternatives such as a|b|c, and {w["pieces"]["one whole word"] * 100:.0f}% of the pieces are one whole word. The strings are not in the repository because they quote the logs.</p>

<h2 id=sec-2>2. How it is measured</h2>
<ul>
<li><b>Count.</b> Matches of 1,000 strings that were not used for tuning: 5 to 1,000 bytes cut at random places, paths, error lines and identifiers. grep, ripgrep, the scan, the trigram index and tantivy count matching events instead of matches, which is the same work.</li>
<li><b>Find the events.</b> The number of matching events and the newest 10, for 1,000 plain searches of agents. grep and ripgrep only count the events; the newest 10 would take them longer. Both infini-grams return matches one at a time and in no order of time, so all of them are fetched, for at most
20 s per string. ilogs v1 to v3 only counted; v4 gave up on strings with more than a million matches, and the suffix array on more than 20 million; they count as slower than all others.</li>
<li><b>Cold disk.</b> Files dropped from memory before every search, local NVMe: 600 strings for both infini-grams and ilogs, 100 for tantivy, 20 for ripgrep, 5 for grep. The other engines only work in memory.</li>
<li><b>Fit time.</b> From the log files to a usable index on 128 threads. The v16 through v18 rows each average two builds. Paired comparisons below use fresh controls. The same step can take 1.5 times as long on another node, so small differences mean nothing. Times of searches vary by about 10%.</li>
<li><b>Written here.</b> The trigram index follows the published design of Google Code Search and zoekt, on which turbopuffer's globs and regular expressions also rest; it stops at the tenth match in {t(q([y["newest_s"] for y, s in zip([json.loads(l) for l in open(f"{AG}/base/trigram.jsonl")], jl(f"{AG}/base/sets.json")) if s == "agent searches"], 0.5))} (median) when only the
newest 10 are wanted. The suffix array takes 5 bytes per byte of text. Neither is as refined as a product would be. The suffix array and trigram index are timed inside C++, the others from Python or as a command, which adds about 1 &micro;s to ilogs and infini-gram mini.</li>
<li><b>Same answers.</b> ilogs, the trigram index, the suffix array, the scan, ripgrep, grep and DuckDB found the same number of events for every string they finished. infini-gram mini counted the matches of all 2,000 strings alike,
but reported slightly fewer events for {igd[0]} of the {igd[1]} strings it finished; in the one we traced it placed two matches in the same event that lie in two (cause not found). tantivy matches whole words in any case, and agreed on {tag:.0f}% of the strings. infini-gram searches tokens (GPT-2, one of its own settings), so it misses a string wherever the logs cut it into other tokens: it counted all matches of {igt:.0f}% of the 1,000 test strings that occur and of {igs:.0f}% of the searches of agents. Its times are for the fewer matches it finds, so they flatter it. Making the tokens of a search is not in its times, and its size is without the metadata of the events. infini-gram mini also cannot find the smallest byte of its text, here the space, so one document with a newline was added for all.</li>
</ul>

<h2 id=sec-3>3. What made it faster</h2>
<ul>
<li><b>v2, common blocks.</b> A table of 24-byte strings leads long searches to their matches. It stepped through every entry of a string, and in logs some occur very often; now it jumps over them.</li>
<li><b>v3, common-string tree.</b> Every string with 256 or more matches belongs to one of {tree["ht_nodes"] / 1e6:.0f} million nodes of a suffix tree, found with a few lookups in a hash table and confirmed with one comparison with the text.</li>
<li><b>v4, runs and anchors.</b> The text index stores runs of equal bytes, which makes it 3 times smaller on logs at the same speed. The 24-byte table now holds positions chosen by the text itself instead of every 24th one, so a search needs a few lookups instead of 24 or more.</li>
<li><b>v5, stored events.</b> The matches of a string are not in order of time in the index, so finding the newest meant locating all of them. Every node of the tree now holds the number of events and sessions with its string and its newest 10 events.</li>
<li><b>v6, faster lookups of rare strings.</b> Their matches, up to 255, are still located one by one. Positions are stored every 16 bytes instead of 32, next to the data that is read anyway, and matches with the same text before them are followed together. More than ten results: the newest event of every
64 entries is stored, so the newest 100 events of a common string take {pk("k100_t1", 0.5)} (median) and {pk("k100_t1", 0.99)} (slowest 1%) on one thread, {pk("k100_t16", 0.5)} and {pk("k100_t16", 0.99)} on 16.</li>
<li><b>v7, more kinds of queries.</b> Fields of the events, lists of events for frequent words, and one byte per classifier add {fmt_t(R["v7/report"]["fit"] - R["report_f3_1"]["fit"])} of fit time and 0.12x of size. In return, records of newest events that are equal are stored once (56% of them were copies), which saves 0.11x.
Counts and plain searches take as long as before: in three rounds in turns on one node, the median count took {ab[0]} with v6 and {ab[1]} with v7.</li>
<li><b>v8, slow queries made fast.</b> The slowest filters, regular expressions, typos and groups took from 0.1 to 100 seconds with v7, because they read many events. Now more answers are stored: the event of every row of the text index ({gbf("rows.bin")}), the events of every
piece of 3 bytes ({gbf("grams.bin")}), the exact set of events of each very common string ({gbf("sets.bin")}), the newest events per value of a field ({gbf("near.bin")}), and the events of each shape of word, such as a date or an id ({gbf("shapes.bin")}). A query estimates what each way costs, and takes several ways in turns when it cannot tell.
The price is size, {v8["size"]:.1f}x the logs instead of {R["v7/report"]["size"]:.1f}x, and a fit time of {fmt_t(v8["fit"])} instead of {fmt_t(R["v7/report"]["fit"])}, {fmt_t(jl(f"{AG}/v8/fit.json")["index"])} of it for sorting the text.</li>
<li><b>v9, the same answers from less space.</b> The newest events per value of a field are only stored where there are any ({cut("near.bin")}). In the table for long strings, those that always occur at the same distance from each other share one list of places ({cut("an.bin")}). The table with the first steps of a search has slots of 12 bytes instead of 16
({cut("starts.bin")}), and middle-sized event sets take one byte per event ({cut("sets.bin")}). Speeds are those of v8 or a little better, measured in turns on one node. The build runs its steps side by side while the text is being sorted, so it takes {fmt_t(v9r["fit"])} instead of {fmt_t(v8["fit"])}; the sorting is now {100 * v9["index"] / v9["all"]:.0f}% of it.
Expressions that repeat a part of their own match, such as <code>(\\w+)=\\1</code>, no longer give up early and miss events. Role and result are now also read from Codex logs, so searches limited to them find more events than with v8.</li>
<li><b>v10, made for many segments.</b> Work that grew with the number of segments or events is now stored or skipped. The best events by a classifier score are stored for the common values of each field (a few MB), a ranking stops at events that cannot reach the first ten, and time ranges use what is known about each block of events.
Sorting the text is split into 128 parts that are merged, so the index is built in {fmt_t(v10["all"])} instead of {fmt_t(v9r["fit"])} (on different nodes of the same kind); this needs up to 792 GB of memory. The lists for pieces of 3 bytes are smaller ({cut10("grams.bin", "best.bin")}). With the files on disk, all reads that a search already knows it needs are asked for at once:
counting a string takes {t(R["v10/report"]["cold"])} from a cold disk instead of {t(q([x["s"] for x in jl(f"{AG}/v10/v9_again_report_cold.json")["rows"]], 0.5))}, on the same node. Plain searches in memory take as long as with v9 there: finding events took {t(v9a[0])} with v9 and {t(R["v10/report"]["events"][0])} with v10 (median), and {t(v9a[1])} and {t(R["v10/report"]["events"][1])} for the slowest 1%. <a href="#sec-5">Sec. 5</a> has the effects on several segments.</li>
<li><b>v11, a third of the work to build.</b> Building the index took {mean("v11", "cpu_seconds"):,.0f} CPU seconds instead of {mean("v10", "cpu_seconds"):,.0f}, {mean("v11", "all") / 60:.0f} minutes instead of {mean("v10", "all") / 60:.0f}, and {mean("v11", "peak_gb"):.0f} GB of memory at the peak instead of {mean("v10", "peak_gb"):.0f} (means of {len(pair["v11"])} builds each, in turns on one node).
Agent logs repeat themselves, and only {r7["distinct"]:.0%} of the text is new. The text is now cut into phrases at places that its own bytes decide, and only the distinct phrases are sorted (<a href="https://doi.org/10.1186/s13015-019-0148-5">prefix-free parsing</a>). The event of every row follows from that order without reading the text again, one pass over the rows makes the lists and counts of frequent strings instead of four, and one table holds the pieces of words of all nine classifiers.
The files stay the same: 34 of 40 are identical to those of v10, and the other six have the same sizes; they are tables whose entries can stand in another order. Counting the {rx["n"]:,} regular expressions that agents typed takes {1 - rx["new_s"] / rx["old_s"]:.0%} less time in all: about 1 in 100 expressions gains, the slowest most. Plain searches are as fast as before: on one node, finding events took {t(v11[0])} with v10 and {t(v11[2])} with v11 (median), and {t(v11[1])} and {t(v11[3])} for the slowest 1%.</li>
<li><b>v12, a faster build, and servers with many segments.</b> Building the index took {m12("v12", "all") / 60:.1f} minutes instead of {m12("v11", "all") / 60:.1f}, {m12("v12", "cpu_seconds"):,.0f} CPU seconds instead of {m12("v11", "cpu_seconds"):,.0f}, and {m12("v12", "peak_gb"):.0f} GB of memory at the peak instead of {m12("v11", "peak_gb"):.0f} (means of {len(p12["v12"])} builds each, in turns on one node).
Other agent logs with {sh["events"] / 1e6:.0f} million short events in {sh["text"] / 1e9:.0f} GB gain more: {sh["v12"]["all"] / 60:.1f} minutes instead of {sh["v11"]["all"] / 60:.1f} (one build each). Sorting now reads each group of rows while it is still in the cache of the processor, and finds the order of a repeated passage only once.
Counting an expression that agents typed takes {rx8["new_ms"]:.0f} ms of CPU instead of {rx8["old_ms"]:.0f} (mean of {rx8["n"]:,}); the slowest 1% take {rx8["p99_new_s"]} s on average instead of {rx8["p99_old_s"]} s. Expressions that refer to their own match had 2 seconds of effort before, so the number of events depended on the load of the node. Now steps are counted instead of time: <code>(\\w+).*\\1</code> finds all {r8["back"]["events"]:,} events in {r8["back"]["new_s"]} s instead of about 95% of them in {r8["back"]["old_s"]} s.
The index is {size_of("v12") / 1e9:.0f} GB instead of {size_of("v11") / 1e9:.0f} GB, for opening segments quickly and for searches over many of them. Plain searches take about as long as before: on one node, finding events took {t(v12[0])} with v11 and {t(v12[2])} with v12 (median), and {t(v12[1])} and {t(v12[3])} for the slowest 1%. Counts were 2 to 5% slower in this test and equally fast in another one. <a href="#sec-5">Sec. 5</a> has the effects on many segments.</li>
<li><b>Faults found while making v12.</b> v11 could hang when a Python program forked while other threads were searching (in {r8["forks"]["runs"]} of {r8["forks"]["runs"]} tests, after {r8["forks"]["hung_after"][0]} to {r8["forks"]["hung_after"][1]} forks). A ranking by words with a filter and an expression could omit events of one or two bytes or with line breaks. Files over 25 GB could be added out of order, and a full disk could lose segments added before. All of these are fixed and have tests.</li>
<li><b>v13, fewer reads from a disk, and builds that cope with unusual logs.</b> A new file holds the frequent strings in alphabetical order, so one page of it has the count of a string and where its newest events are. With nothing in memory, counting a string that agents searched for takes {disk("count")[1]:.2f} ms instead of {disk("count")[0]:.2f} and reads {disk("count", 1)[1]:.0f} page instead of {disk("count", 1)[0]:.0f}; the newest 10 events take {disk("newest")[1]:.2f} ms instead of {disk("newest")[0]:.2f}, and those of one of several strings {disk("any")[1]:.2f} ms instead of {disk("any")[0]:.2f} (medians of 300 on a local disk).
Rare strings, two strings together and filters gain less: the newest events of a tool take {disk("newest, tool")[1]:.1f} ms instead of {disk("newest, tool")[0]:.1f}, and the test strings of <a href="#tab-1">Table 1</a>, which are mostly rare, about 5% less. The index is {one / 1e9:.0f} GB instead of {size_of("v12") / 1e9:.0f} GB, and building it takes {m13("v13", "cpu_seconds") / m13("v12", "cpu_seconds") - 1:.0%} more CPU time, {m13("v13", "all") / 60:.1f} minutes as before (means of {len(p13["v13"])} builds each, in turns on one node). In memory nothing changes: finding events took {t(ev13[0])} with v12 and {t(ev13[2])} with v13 (median), and {t(ev13[1])} and {t(ev13[3])} for the slowest 1%.
One event with 40 MB of the same character made the build of 50 GB need {s13["run"]["v12"]["peak_gb"]} GB of memory; now it needs {s13["run"]["v13"]["peak_gb"]} GB. {s13["tiny"]["from"].split(",")[0]} take {s13["tiny"]["v13"]} GB instead of {s13["tiny"]["v12"]} GB, and a segment can hold more than 268 million events. Counting an expression that agents typed takes {s13["regex"]["v13"]} ms instead of {s13["regex"]["v12"]} (mean, one thread).</li>
<li><b>Wrong counts in v11 and v12.</b> Counts of some regular expressions with a filter were too low, such as a line that holds only a hash: {s13["taken"]["worst"][0]} instead of {s13["taken"]["worst"][1]:,} in the worst case found. A test made for such expressions got {s13["taken"]["v12"]} of {s13["taken"]["answers"]:,} answers wrong with v12 and {s13["taken"]["v11"]} with v11. The searches of agents that we test with contain no such expression, so the tests had not shown it. It is fixed, and the test now runs with the others.</li>
<li><b>v14, faster filters from a disk, two strings and typos.</b> Reads that do not wait for each other are asked for together. With nothing in memory, the newest 10 events of a tool take {d14("newest, tool")[1]:.2f} ms instead of {d14("newest, tool")[0]:.2f}, those of events with errors {d14("newest, error")[1]:.2f} ms instead of {d14("newest, error")[0]:.2f}, and the count of a string that does not occur {d14("absent count")[1]:.2f} ms instead of {d14("absent count")[0]:.2f} (medians of 300 on a local disk).
In memory, the newest 10 events with two strings take {k14("two strings")[1] * 1e6:.0f} &micro;s instead of {k14("two strings")[0] * 1e6:.0f}, and those with one typo {k14("one typo")[1] * 1e6:.0f} &micro;s instead of {k14("one typo")[0] * 1e6:.0f} (medians, one thread); the slow ones gain less or nothing. Most other searches take as long as before. In turns on one node, counting a string took {t(ct14[0])} with v13 and {t(ct14[1])} with v14 (median; the rows of Table 1 come from different nodes); finding events took {t(ev14[0])} with v13 and {t(ev14[2])} with v14 (median), and {t(ev14[1])} and {t(ev14[3])} for the slowest 1%.
The size ({size_of("v14") / 1e9:.0f} GB) and the build ({m14("v14", "all") / 60:.1f} minutes against {m14("v13", "all") / 60:.1f} with v13, in turns on one node) change little. An index of v13 has to be built again.</li>
<li><b>Faults found while making v14.</b> An independent check of answers against PCRE2 and Python's <code>re</code>, and tests with many small segments, found nine faults of earlier versions. All are fixed and have tests. In the final version, {s14["checks"]["referee"]["compared"]:,} answers were compared without a difference. Events added or deleted while segments were merged could be lost. An expression with a ranking could miss events in segments with more than 26 million events (v11 to v13). Expressions could take practically forever on events of many MB (v9 to v13).
And an expression that ends with the end of an event could miss a match in a ranking when time for planning was short; that was only seen with a test switch. For expressions that match only events with line breaks, the number of events could be the limit of the search instead of unknown. An expression with 46 or more fixed bytes before <code>$</code> did not find the last event of a segment. After segments were merged, a hit could show the source and session of another event until the process was started again. A search during a merge that drops deleted events, run by another thread, could return other events. A filter for scores above 0 left out the events with the lowest score. On logs of {s14["checks"]["heldout"]["sources"]} sources that were kept apart until then, {s14["checks"]["heldout"]["searches"]:,} searches gave no wrong answer.</li>
<li><b>Faults found after v14 was published.</b> They are fixed since 30 December 2026, and the index files are the same. Searches with a string and an expression missed events with line breaks when the match needs a line break (<code>$</code>, <code>^</code>, <code>\\s</code>) and the segment has 1 to 1,000 of them; v13 has this fault too. Counts of <code>\\b$</code> and of expressions that only add something optional before it, such as <code>\\w*\\b$</code>, were 0 in segments with more than 50,000 events. Strings before <code>\\Z</code> were found before every line break, as with <code>$</code>. Expressions that Python's parser refuses and PCRE2 takes, such as <code>(?-i)a</code> and <code>(?&lt;=^|\\s)foo</code>, were read as plain <code>grep</code> reads them and found nothing. A lookbehind before <code>\\A</code> with a second lookaround found too much. After more than one <code>delete()</code>, or after <code>add()</code> or <code>merge()</code>, an open <code>Search</code> could find deleted events again with an expression, or end the program, when the index has an event with a line break; what is on the disk was right, and an index opened again was too. Counts by a field could come from a table of counts (<code>tabulate()</code>) that no longer fits: when all events of an added log were deleted, the segments merged, and the same log added again with another value of the same length, such as a corrected host name. A merge now gives such a table up, and most old ones are noticed when an index is opened; <code>tabulate(new=True)</code> makes a new one. A log whose last event is empty could not be indexed at some sizes: the build ended with an error. Two rare forms of expression were answered wrongly: a choice that contains the start of a line directly after another start and before a condition, as in <code>^(?:^|x)(?!.*bad)foo</code>, missed events, and a line start or end in the middle next to <code>.*</code>, as in <code>foo[&#92;s&#92;S]*^.*bar</code>, found too many. Most important: a search for the newest events with two or more conditions on the text, more than one thread and no count could leave out events of a stretch of at most 4,096 when it took longer than 1.5 ms, and list older ones instead. A field that only some of the added logs have was not treated as empty in the others, so that filters and counts by it were wrong until a merge. An open index took the table of counts of one log for a second one that looks the same, such as the log of another host. Expressions with a back reference to two repeats next to each other, as in <code>([a-z]+&#92;w*) .*&#92;1</code>, missed events where one character is repeated, and one way to count words of more than 165 bytes missed some. A search with two typos could give a wrong event for the right one when the last event of a segment is short or ends like the string. A disk that was full while an index was built could leave a cut file without an error. A merge on a network drive ended with an error after it was done, and one while the same program added logs could be refused. When two programs changed one index, the change of the first was lost without an error; now the second gets the error <code>Changed</code>. After <code>add</code>, <code>merge</code>, <code>delete</code> or <code>tabulate</code> had failed, as on a full disk, later changes by the same program could go wrong. In logs with forked sessions, <code>near</code> with only a filter and patterns against the rest counted copied events. A text that is null in a parquet file ended the build. What a killed <code>add</code> leaves is now removed by the next one.
Four faults concerned servers only. A ranking by words (<code>rank_raw</code>) could miss events with almost the score of the last one shown, once logs were added to a piece (6 of 101,000 rankings while logs were added or merged, none of 361,000 otherwise). Copies of a piece in different states, as after adding logs to one of them, gave wrong answers without a sign; plans now hold the state of each piece (<code>serve.with_states</code>), and a server does not serve a piece that has changed. A search that stopped early without <code>count</code> gave a number of events that was too small; it is now -1, for unknown. And the reason named for a missing piece could be the wrong one.
Two faults concerned the audit tools on logs with forked sessions. The survey of the whole index (<code>outline</code>) counted copied events in its totals and kinds of failures. And where a fork was forked again, events that a session made itself could be taken for copies and left out, in logs of Claude Code that name the copied event. For an index built before, <code>builders/forks.py</code> writes the file about copies again for each segment (18 to 31 seconds for 50 GB of logs). In 28,800 invented families of sessions no session lost an event of its own any more; in an index of 39 million real events nothing changed. Three limits stay. When a whole session was copied without a marker and did not go on, its events count once, but for the fork. <code>outline(session)</code> can name another fork of the same session as the origin. And when the log of the original session is missing, its copied events count nowhere unless <code>own=False</code> is given.</li>
<li><b>v15, faster builds and a smaller index.</b> In turns on one node, building the index of 50 GB takes {m15("v15", "all") / 60:.1f} minutes instead of {m15("v14", "all") / 60:.1f}, with {m15("v15", "cpu_seconds") / 3600:.1f} hours of CPU time instead of {m15("v14", "cpu_seconds") / 3600:.1f}. The index is {s15["size"]["v15"] / 1e9:.0f} GB instead of {s15["size"]["v14"] / 1e9:.0f}, and the build needs {m15("v15", "peak_gb"):.0f} GB of memory (v14: {m15("v14", "peak_gb"):.0f}). Two builds at a time, one per socket, are done after {s15["sockets"]["v15"]["both"] / 60:.1f} minutes instead of {s15["sockets"]["v14"]["both"] / 60:.1f}.
The slowest expressions gain most: 950 that agents wrote take 20 ms on average instead of 490, nearly all of it from the 10 slowest, and 0.88 ms instead of 0.93 in the median. Other searches take about as long as with v14: counting a string {t(ct15[0])} with v14 and {t(ct15[1])} with v15 (median), finding events {t(ev15[0])} and {t(ev15[2])} (median), and {t(ev15[1])} and {t(ev15[3])} for the slowest 1%. With nothing in memory, the newest 10 events of a session take {d15("newest, session")[1]:.2f} ms instead of {d15("newest, session")[0]:.2f}, and {d15("newest, session", 1)[1]:.0f} pages are read instead of {d15("newest, session", 1)[0]:.0f} (medians of 300).
Opening an index costs more: it is now checked for damage, which takes {o15("cached", 0)[1]:.2f} s instead of {o15("cached", 0)[0]:.2f} when its files are in memory, and {o15("cached", 2)[1]:.1f} s of CPU time instead of {o15("cached", 2)[0]:.1f}. A program that opens the index for every search should keep it open or use a server. An index of v14 has to be built again.</li>
<li><b>Answers that change with v15.</b> With <code>ignore_case</code>, the strings of <code>none</code> ignore case too, so such searches find less. <code>floor</code> keeps only events with a higher score. A filter <code>NotEq</code> on scores leaves out events without a score. <code>near(within=N)</code> counts the events of the session, not those of others in between, and <code>near(seconds=0)</code> means the same second. Servers raise the error <code>Missing</code> when a piece does not answer, unless told otherwise.</li>
<li><b>Faults found while making v15.</b> A second reader of the logs, written without code of ours, compared the answers of the audit tools. In v14 they are wrong in logs in which several sessions take turns, or in which an agent makes several calls at once: <code>near</code> and the survey could name an event of another session, a failure could be given to the wrong call, copied events of forks were missed, and links between agents could name the wrong start when agents name it on every event. <code>rule</code> missed kinds of events that occur once or twice in an added log, and <code>storms</code> tries whose result came in a later log. A ranking ignored a phrase that occurs more than 5 million times. An expression with a long counted repeat could take many GB of memory on one long event, and a damaged file next to a good one in memory could make a server report errors for the good one.
All are fixed and have tests. On the final version, {s15["checks"]["referee"]["compared"]:,} answers of searches were compared with PCRE2 and plain programs, {s15["checks"]["referee"]["different"]} different, and {s15["checks"]["audit"]["compared"]:,} values of the audit tools on {s15["checks"]["audit"]["logs"]} invented logs, {s15["checks"]["audit"]["different"]} different: some files that two sessions overwrote are left out in logs without times, with a note that the order is unknown, and some events are marked as in the same second because only 512 texts are read for finer times. On files that we had not used before, from {s15["checks"]["heldout"]["sources"]} of our sources, {s15["checks"]["heldout"]["python"]} searches were compared with Python over all bytes, {s15["checks"]["heldout"]["wrong"]} wrong, and {s15["checks"]["heldout"]["searches"]:,} answers were the same as before the repair.</li>
<li><b>A fault found just before publishing.</b> The files that we had not used before showed that some counts of expressions took up to 5 times longer than with v14. A search chose its way after timing one text. It now times every text of its first 2 ms and then lets both ways take turns. The last check used newly drawn searches, but the same logs, so they are no longer unseen.</li>
<li><b>Limits of v15.</b> Expressions with long counted gaps are still slow on events of many MB: <code>a[^x]{{900}}bq1</code> takes 0.2 to 5 s per MB, depending on the text. Two ways to run an expression take turns after 2 ms, and the losing one gets at most 1/16 of the time. For made-up texts the largest loss is 49 ms on 8 threads against 10 ms for the better way alone, and one of six real searches timed again now takes 16 ms instead of 6. Opening the 50 GB index in 16 processes at once takes 19 s each (v14: 5.7), and 6 to 8 s with <code>ram=False</code> (v14: 0.6 to 0.8). Most of that is CPU time of the operating system, and searches of other processes wait meanwhile: 51 of 5,700 calls of expressions took over 3 times and 50 ms longer than the median of v14, and 8 of 1,900 with v14 itself. None did when all processes first waited until every index was open. So open the index once and share it, or use a server. Building is far too slow when many events are pieces of the same short text, cut at different places: 12 MB took 109 s, also with v14. A session that goes on in an added log is two parts for <code>near</code>, <code>read</code> and <code>sessions</code> until the logs are merged.</li>
<li><b>v16 stores fewer event IDs.</b> When one backward step in the text index recovers an event ID, the row can point to that answer. The builder checks all row blocks as it builds the prefix tree. Packing the lookup counters and sharing common prefixes also save space. The builder sorts bounded ranges and releases temporary copies earlier. Format 5 requires rebuilding older indexes. Its index includes the text, compact startup tables and cached word scores.
{comparison(lambda key: jl(f"{AG}/v16/{key}.json"))}
{heldout(jl(f"{AG}/v16/heldout.json"))}</li>
<li><b>v17 shares more index entries.</b> Event IDs in the same block can share their high bits. Identical events can share entries in the ranked index. Unpacking the columns adds work when an index opens. Format 6 requires a rebuild.
{standard(lambda key: jl(f"{AG}/v17/{key}.json"))}</li>
<li><b>v18 reuses blocks of event IDs and lists of three-byte strings.</b> One pointer can describe a repeated block even when the copy skips a gap. The index retains a separate ID for every event. Format 7 requires a rebuild.
{standard(lambda key: jl(f"{AG}/v18/{key}.json"), ("v17", "v18"))}
{cold18(jl(f"{AG}/v18/cold.json"))}</li>
<li><b>Six segments</b> (measured with v6) are built side by side in {fmt_t(seg["fit"])} instead of {fmt_t(R["report_f3_1"]["fit"])}, and new logs can be added as a new segment. A search has to ask all of them.</li>
{qps}
</ul>
<details><summary>Tried and dropped</summary><ul>
<li>The text as 2-byte codes of a dictionary of 65,536 strings, with pointers to earlier copies: 3 times smaller text and an index of 1.0x the text, but counts took 37% longer.</li>
<li>A smaller tree (strings with 1,024 or more matches): 4 GB less, 10% slower. Long strings searched in pieces: slower. More threads for one search: waking them costs more than most searches take, so they are only used when much work is left.</li>
<li>While making v12. Storing each repeated long passage only once: 6% smaller, but plain searches took 11% longer. Putting sessions of one project into the same segment: 1 to 3% less work to build. Segments of 100 GB instead of 50 GB: at least {r8["size100"]["cpu"] - 1:.0%} more CPU time to build and no faster to search. Rows only where a word starts: about 1.4 times smaller (calculated), but nearly every search then has several places to look, because "error" also occurs inside "TypeError".
Building tables from the distinct words instead of the text: 1.1 times less work for the whole build at best (calculated). Tables with counts for groups of segments: at most 1.6 times fewer segments to ask, and almost no less CPU time (calculated).</li>
<li>Earlier versions were developed on web text (46 GB of FineWeb-Edu), where v1 counted 138 times faster than infini-gram mini; those runs are in the history of this file.</li></ul></details>

<h2 id=sec-4>4. Larger data</h2>
{paired19(jl(f"{AG}/v19/tb.json"))}
{paired18(jl(f"{AG}/v18/tb.json"), jl(f"{AG}/v18/audit.json"))}
{network18(jl(f"{AG}/v17/network.json"), jl(f"{AG}/v18/network.json"))}
{dual18(jl(f"{AG}/v18/dual.json"))}
{stage18(jl(f"{AG}/v18/stage.json"))}
{full_ingest18(jl(f"{AG}/v18/stage_full.json"))}
{flat18(jl(f"{AG}/v18/flat.json"))}
{words18(jl(f"{AG}/v18/words.json"))}
{archive18(jl(f"{AG}/v18/archive.json"))}
{archive_transfer18(jl(f"{AG}/v18/archive_full.json"))}
{paired_release(jl(f"{AG}/v17/tb.json"), jl(f"{AG}/v17/tiles.json"))}
{network_release(jl(f"{AG}/v16/network.json"), jl(f"{AG}/v17/network.json"))}
{socket_trials(jl(f"{AG}/v17/dual.json"), "v16", "v17")}
{terabyte(jl(f"{AG}/v16/tb.json"))}
{distributed_search(jl(f"{AG}/v16/network.json"))}
{reference_runs(jl(f"{AG}/v16/tb_baselines.json"), jl(f"{AG}/v16/tb.json"))}
{infini_trial(jl(f"{AG}/v16/infini.json"))}
{pilots(jl(f"{AG}/v16/pilots.json"))}
{archive_trial(jl(f"{AG}/v16/archive.json"))}
{scale_trial(jl(f"{AG}/v16/scale.json"))}
{build_trials(jl(f"{AG}/v17/builds.json"))}
{dictionary(jl(f"{AG}/v16/dictionary.json"))}
{snapshot(jl(f"{AG}/v16/snapshot.json"))}
<h3>Earlier distributed tests with v9</h3>
<p>Two tests of v9 at about 1 TB: more agent logs ({al["events"] / 1e9:.2f} billion events) and web pages from FineWeb ({fw["events"] / 1e6:.0f} million). Every node holds two or three segments of about 50 GB and searches them on one thread; a client asks all nodes at once and merges the answers. The last rows of <a href="#tab-1">Table 1</a> give the time that the client waits, in the third pass over the same 2,000 searches; the first pass, before the parts they need were in memory, took about 1 ms (median).</p>
<ul>
<li><b>Searches stay fast.</b> Finding events in the agent logs takes {t(al["ask"]["8 events"][0])} (median), of which the slowest node searches for {t(al["ask"]["8 events"][2])}; in one segment of 50 GB, a search takes {t(al["ask"]["first events"][2])}. The rest is the network and the merging. ripgrep on 112 threads per node takes {t(al["rg_s"])}. In each test, 50 of 50 searches found as many events as ripgrep on every node.</li>
<li><b>Size depends on the data.</b> Logs with many short events take more space per byte, and so does web text, which repeats less ({fw["size"]:.2f}x). The filter that lets a search skip segments is not in the sizes; it adds {al["filter"]:.2f}x.</li>
<li><b>Some kinds of search slow down.</b> From one segment to three on one node (3 times the text, 11 times the events), most medians grow up to 4 times. The best classifier scores with a filter on the tool go from {ty3("highest score, tool = Bash", 0)} to {ty3("highest score, tool = Bash", 2)}, ranking by three words from {ty3("ranking by 3 words", 0)} to {ty3("ranking by 3 words", 2)}, and a string in the last 30 days from {ty3("text, last 30 days of the data", 0)} to {ty3("text, last 30 days of the data", 2)}.</li>
<li><b>Limits of these tests.</b> The agent logs were built with the code before v9 and then converted, so their fit times are not those of v9; the web pages were built with v9. The three segments of web pages per node slightly exceed its memory. Three further segments of web pages were lost when their node was taken for another job.</li>
<li><b>A bug that only large data showed.</b> The build never ended on a damaged JSON event with a closing brace inside an array. This is fixed and tested.</li>
</ul>

<h2 id=sec-5>5. Towards a petabyte</h2>
<p>The following experiments used earlier versions. For v18, scaling the 21 measured segments linearly to 1 PB of similar logs gives {tb18_all["bytes"]["total"][1]/tb18_all["source"]:.2f} PB of index for one copy. See the <a href="#tb-v18">1 TB measurements and 100 TB estimates</a> for the assumptions. We have not tested a petabyte.</p>
<ul>
<li><b>Build rate.</b> One build at a time on 128 threads turns {per_h("v12")[0]:.0f} GB of the usual logs into an index per hour, or {per_h("v12")[1]:.0f} GB of logs with many short events; v11 reached {per_h("v11")[0]:.0f} and {per_h("v11")[1]:.0f} GB. Two builds fit on a node, one per socket: four segments took {s13["node"]["usual"][0] / 60:.0f} minutes that way on 176 threads, or {node["usual"]:.0f} GB per hour ({rate:.0f} with v11), and {s13["node"]["short"][0] / 60:.0f} minutes or {node["short"]:.0f} GB per hour with many short events. Memory reached {s13["node"]["short"][2]} GB. These are single runs of v12; v13 needs {m13("v13", "cpu_seconds") / m13("v12", "cpu_seconds") - 1:.0%} more CPU time. A script builds a list of segments and goes on after a stop.</li>
<li><b>Many segments on one server.</b> The segments of a server now share its worker threads, and what a segment needs in memory is read from a file when it is used. With {srv["segments"]} small segments on {srv["cpus"]} CPUs, a server answers {srv["text_new"][0]},000 to {srv["text_new"][1]},000 searches for a string per second instead of {srv["text_old"] * 1000:.0f}, and {srv["count_new"][0]},000 to {srv["count_new"][1]},000 counts instead of {srv["count_old"] * 1000:.0f} ({srv["disk_count_new"][0]},000 to {srv["disk_count_new"][1]},000 from disk). Each further segment of 50 GB takes {srv["mb_new"]} MB of memory instead of {srv["mb_old"]} MB.
In ten minutes with 22 million searches, 1,360 workers were stopped on purpose, and no result was missing. This was one machine without a real network. In a simulation of 256 servers, counts were 5 to 8% slower than with v11, and with 1% slow servers the slowest 1% took 1 to 2 ms instead of 0.7 ms.</li>
<li><b>Rankings over many segments.</b> A table with the best score that a word can reach in each segment lets a ranking open only a few of them. Ranking by three words takes {rk["seg200"][1]:.2f} ms instead of {rk["seg200"][0]:.2f} ms with 200 small segments and {rk["seg1000"][1]:.2f} ms instead of {rk["seg1000"][0]:.1f} ms with 1,000; events like one event take {rk["like200"][1]} ms instead of {rk["like200"][0]} ms with 200. This is not measured on many segments of 50 GB.</li>
<li><b>Measured on three segments of 50 GB</b> (417 million events, one node, medians of the best of three passes each with v9 and v10 in turns). The best scores with a filter on the tool went from {was("highest score, tool = Bash")}, ranking by three words from {was("ranking by 3 words")}, the newest events of the last 30 days from {was("text, last 30 days of the data")}, and counting a string within Bash calls from {was("text, tool = Bash", "count16")}.
Regular expressions and typos take about as long as before. Other jobs ran on the node, so differences under 20% mean little.</li>
<li><b>Skipping segments.</b> A file of 1 to 2 GB per segment tells which segments can hold a string, a session or a high score. The bits of many segments lie side by side, so one lookup covers all of them: 12 &micro;s for 20,000 entries in memory. This finds the segments of an identifier or a path. v12 also stores shorter pieces and the tool, role and result they occur with, but that helps little at this size: 78% of large mixed segments really hold the string that an agent looked for. Bits per hour and day do the same for time: of 200 small segments, a search in one day now asks {r7["day"][1]:.0f} instead of {r7["day"][0]:.0f}.</li>
<li><b>Counting without the segments.</b> A table with the exact counts of frequent strings per tool, role, day and other fields answers 25% of the counts that agents asked for, without opening a segment. For three segments it takes 17.6 GB, and it grew by 2.4 GB per segment.</li>
<li><b>Many servers.</b> Servers ask each other in groups and merge the answers, starting with the newest segments. With 1,000 simulated servers on one node, the newest 10 events of a common string took 0.17 ms instead of 14.6 ms, and a count 1.7 ms instead of 13.8 ms. Segments that no server answered for are named in the result. With 8 servers this is 2 to 3 times slower than asking all of them directly.</li>
<li><b>Real machines, files on disk.</b> Four nodes served 12 segments of 4 GB of logs, two copies of each, from their disks. One at a time, finding a string took {sv["text"][0]} ms (median) and {sv["text"][1]} ms (slowest 1%), a regular expression {sv["regex"][0]} and {sv["regex"][1]} ms. At 8,000 searches per second the slowest 1% took {sv["load"][0]} to {sv["load"][1]} ms, as with v10. When a server went silent, they took {sv["silent"][1]} ms instead of {sv["silent"][0]} ms, as another copy is now asked after 20 ms.
Each server passes on up to about 4,000 searches per second; beyond that, one process is the limit. On one segment of 50 GB read from disk, the slowest 1% of rankings went from {sv["rank50"][0]} to {sv["rank50"][1]} ms and of searches for two strings from {sv["two50"][0]} to {sv["two50"][1]} ms.</li>
<li><b>Logs that keep arriving.</b> Making one segment of 50 GB from ten of 5 GB without sorting them again was built and dropped: it took {r7["merge_cpu"]:,} CPU seconds, more than a new build. What costs most is how often the same logs are built again, so few steps between small and large segments are best. With v12, 1 MB of new logs can be searched after {arr["mb1_new"]} s instead of {arr["mb1_old"]} s and 10 MB after {arr["mb10_new"]} s instead of {arr["mb10_old"]} s, and going from batches of 10 MB to a segment of 4.5 GB takes {arr["cpu"]} times less CPU time.</li>
</ul>
<table id=tab-3 class=q><caption><b>Table 3.</b> Earlier estimates for 1 PB, based on tests of one to three segments before v18. It assumes 20,000 segments that all behave like the tested ones, one copy of each, and searches that ask every segment unless noted.</caption>
<tr><th class=l>part</th><th class=l>estimate</th><th class=l>from</th></tr>
<tr><td class=l>Index on disk</td><td class=l>{one * 2e4 / 1e15:.1f} PB</td><td class=l>{one / 1e9:.0f} GB per segment; logs with shorter events take about 10% more (<a href="#sec-4">Sec. 4</a>)</td></tr>
<tr><td class=l>Build</td><td class=l>{1e6 / node["usual"] / 24:.0f} to {1e6 / node["short"] / 24:.0f} days on one node</td><td class=l>the usual logs, and logs with many short events; two builds at a time, measured with v12 (80 days with v11 for the usual logs; one build at a time takes {days["v12"][0]:.0f} to {days["v12"][1]:.0f} days). Nodes work independently</td></tr>
<tr><td class=l>Copying the segments to servers, two copies</td><td class=l>{2e4 * 2 * sv["copy_s"] / 86400:.0f} server days</td><td class=l>{sv["copy_s"]} s per segment, limited by the disk; hardly any CPU</td></tr>
<tr><td class=l>Memory with the files on disk</td><td class=l>{2e4 * (srv["mb_new"] + s13["listed_mb"]) / 1e6:.1f} TB</td><td class=l>{srv["mb_new"]} MB per further segment on a server (measured with v12) and {s13["listed_mb"]} MB for the new file of v13; 24 TB with v11</td></tr>
<tr><td class=l>Bits for skipping segments</td><td class=l>22 to 43 TB</td><td class=l>1.1 to 2.2 GB per segment</td></tr>
<tr><td class=l>Table of counts</td><td class=l>up to 48 TB</td><td class=l>if it keeps growing by 2.4 GB per segment; with small segments the growth slowed down</td></tr>
<tr><td class=l>Newest 10 events of a string, last 30 days</td><td class=l>0.6 CPU seconds</td><td class=l>if every segment is asked, in memory</td></tr>
<tr><td class=l>Counting a regular expression</td><td class=l>{2e4 * rx8["asked"] * rx8["new_ms"] / 1e3:,.0f} CPU seconds (mean), {2e4 * rx8["asked"] * rx8["median_ms"] / 1e3:.0f} (median)</td><td class=l>expressions that agents typed; a few slow ones make the mean ({2e4 * rx["asked"] * rx8["old_ms"] / 1e3:,.0f} with v11)</td></tr>
</table>
<p>The hard cases at this size are regular expressions without a fixed string of 8 bytes, common words, and rankings, because no segment can be skipped for them.</p>

<h2 id=sec-6>6. Next steps</h2>
<ul><li>Repeat the <a href="#tb18-network">four-host comparison</a> under concurrent client load. The current 1 TB measurements used one request at a time.</li><li>Fewer reads from disk for searches with a filter, two strings or a rare string: at 1 PB nearly the whole index lies on disk. In a simulation where every read takes 30 ms, a count takes {s13["delay30"]["count"][1]} ms instead of {s13["delay30"]["count"][0]}, but the newest events of a tool still {s13["delay30"]["newest, tool"][1]} ms instead of {s13["delay30"]["newest, tool"][0]:,} (means). Real object storage is untested.</li><li>Slow regular expressions: with searches for one of several strings, they take almost all CPU time of the counts that agents ask for.</li><li>Memory of builds: logs that consist mostly of long runs of one character can need more than a node has.</li><li>The table of counts built in steps: for three segments it needed 651 GB of memory.</li><li>Known faults that are left: an index file that was cut short can crash a search, and a build with a full disk only warns when the classifier scores are missing.</li><li>A smaller index at the same speed. Details and order in <a href="00_plan.html">report 00</a>.</li></ul>

{development.section(lambda key: jl(f"{AG}/v18/{key}.json"))}
<details id=sec-cost><summary>Computational cost</summary>
<p>{len(jobs)} Slurm jobs in the earlier agent-log accounting snapshot, {sum(j["hours"] for j in jobs):.1f} node-hours, one node each, no GPU. This excludes the later 1 TB campaigns. The paired development records list CPU seconds for the builders. Complete allocation costs for all early prototypes were not recorded.</p></details>
<details id=sec-repro><summary>Reproducibility</summary>
<pre>{E(REPRO)}</pre></details>
</body></html>"""


REPRO = """In $HOME/misc/ilogs/research/search/src (data_root -> /data20/chandan.singh/fast-search, .venv -> data_root/.venv), compare engines for exact search on 50 GB of agent logs, CPU only.
1. Corpus and strings: scripts/run_agent.sbatch (scripts/agent_corpus.py, agent_queries.py --seed 2); searches of agents: scripts/agent_greps.py --queries.
2. ilogs (folder ilogs_search): make -C ilogs_search B=build_r6 (and build_r7 for results after the 10th); scripts/old/run_f3.sbatch builds v6 from scratch as six segments and one index and times counts, events, cold counts and throughput;
   scripts/old/dev_pages3.sbatch times the newest 100 and 1,000. Earlier versions: run_agent, dev_run, dev_htree, run_f1, run_f2 (.sbatch).
3. Baselines: scripts/run_agent_igm.sbatch (infini-gram mini build), run_infinigram.sbatch (infini-gram), run_base.sbatch (trigram index, scan, suffix array: ilogs_search/builders/base.cpp), run_grep.sbatch, run_rg.sbatch, run_duckdb.sbatch, run_base2.sbatch (infini-gram mini events,
   cold runs, tantivy, size of DuckDB). All use the 2,000 strings of scripts/bench_base.py queries.
4. scripts/job_costs.py, scripts/bench_base.py index, then .venv/bin/python reports/report_01.py.
v7: ilogs_search/builders/fields.py, ilogs_search/builders/words.cpp, ilogs_search/builders/scores.py, ilogs_search/builders/evunique.cpp on the index of v6, times in scripts/old/run_v7.sbatch; query types: scripts/old/dev_types.sbatch, search.py.
v8: scripts/old/run_v8.sbatch builds the whole index with ilogs_search/builders/add.py from the log files and measures everything in the tables, query types included.
v9: scripts/old/run_v9.sbatch does the same, then times v8 on the same node.
v10: scripts/old/run_v10.sbatch, the same with v9. The build (KEEP=.., TIMES=0) and the times (INDEX=..) ran as two jobs. Several segments (Sec. 5): ilogs_route, ilogs_grams, ilogs_peaks and ilogs_totals add the new files to segments of v9; scripts/bench_types.py times them, scripts/bench_serve.py the servers.
v11: scripts/old/run_v11.sbatch with OLD_CODE= a checkout of v10 (commit 222a6157) for the times. pair.json and fit.json: ilogs_search/builders/add.py of both versions in turns on 128 threads, after a fault was removed that made builds slow (the builders asked for pages that were in memory). round7.json: several segments on one node (ilogs_search/builders/segments.py), servers (serve.py) and regular expressions.
v12: CODE=. OLD_CODE= a checkout of v11 (commit a14d2405) RESULTS=.. scripts/old/run_v12.sbatch: builds and all searches of both versions in turns (first round in the tables). round8.json: tests of single changes. short_events.json: a second segment of other logs.
v13: the same with a checkout of v12 (commit 56944909) and scripts/run_v13.sbatch, which also runs scripts/bench_cold.py (12 kinds of searches with nothing in memory) and scripts/bench_rx.py (expressions). singles.json: tests of single changes. Cold times of versions before v13 use ILOGS_HT=2; v13 uses the default, as ILOGS_HT=2 does not use its new file.
v18 at b0efd617 uses src/scripts/run_v18.sbatch with 128 CPUs, v17 at 71d8e465, ROUNDS=2 and STEPS="build memory disk". Use src/scripts/results_v18.py RAW DEST to check both rounds and src/scripts/results_cold18.py RAW for the cold search families. Each paired comparison has its own fresh controls.
Use scripts/results_schedules18.py PARALLEL_FIRST SERIAL_FIRST TRANSFER_SERIAL_FIRST to check the three comparisons with 112 logical CPUs.
The development appendix is generated by src/reports/development.py from results/agent/v18/development.json and trials_{rows,tables,sort,system}.json. Rebuild the report from these files with the same report_01.py command. The four trial files summarize measured experiments, estimates and validation notes. Recheck the comparisons against the private measurements, if available, from research/search with python3 src/scripts/results_development.py src/data_root/exp/build12-results/.build12. Compare stdout with results/agent/v18/development.json. The raw measurements include private queries and are excluded from Git.
For expansion and preparation on six complete segments, use scripts/results_stage18.py ROOT stage19 stage19b. It checks all six orders, file digests, event totals and memory samples. Use scripts/results_stagefull18.py ROOT for the two 88-CPU pairs that timed expansion and the complete build.
Separate development tests use scripts/results_flat18.py FOLDER for the temporary array, scripts/results_words18.py ROOT JOB_A JOB_B REVERSE for the word index and scripts/results_archive18.py ROOT for the compressed text layouts. Add --full for the two complete segments with batched reads. These read the paired trial outputs and export aggregates.
v17 uses src/scripts/run_v17.sbatch with 128 CPUs, v16 at 8587513c, ROUNDS=2 and STEPS="build memory disk". Use src/scripts/results_v17.py RAW DEST to check and aggregate both rounds. The v16 row in Table 1 is historical. The v17 comparison uses fresh v16 builds.
v16 uses src/scripts/run_v16.sbatch and v15 at 3f5ffa97 with 128 CPUs, ROUNDS=2 and STEPS="build memory disk". Use src/scripts/results_v16.py RAW DEST to aggregate the two rounds. The v15 row in Table 1 is historical. The v16 comparison uses fresh v15 controls. For the separate validation on new logs, scripts/heldout16.py exports the aggregate results of two v15 builds and a v16 build on each sample.
v15: the same with a checkout of v14 (commit cba7a984) and src/scripts/run_v15.sbatch, 2 or 3 rounds in turns, the medians in the tables.
v14: the same with a checkout of v13 (commit 24678cf5) and src/scripts/run_v14.sbatch. The comparisons on the agents' own searches (kept apart from those used for development) need the searches themselves, which are not in the repository. singles.json: tests of single changes and the checks. Up to v13 all code was in the folder above src/.
v19 against v18 (Sec. 4). Build each segment with src/scripts/build_watch.py of both versions on the same 88 CPUs, v18 first on even segments. Before each of the three search comparisons drop the files of both indexes from memory and read them again, once with v18 first and once with v19 first. For the whole node run src/ilogs_search/builders/segments.py on segments 0 to 5, 7 and 8 with v19, v18 and v19. Summarize with src/scripts/results_tb19.py OUT_DIR NODE_LOG AGAIN_DIR > results/agent/v19/tb.json. The raw measurements are not in Git.
1 TB (Sec. 4), v18 against v17. Use the same schedule as for v17 below, with v18 first on even segments. Check all 21 pairs with scripts/results_tb18.py ROOT rc18. In addition to the mixed and frequency tests, use 40 strings per segment with nine result limits and four timed rounds in each mode. Use scripts/results_net18.py RUN_DIR rc18 for the four-host experiment.
1 TB (Sec. 4), v17 against v16 at 8587513c. Use the same 21 segments as for v16. For each pair, run both versions on the same 88 CPUs, v17 first for even segment numbers and second for odd numbers. Compare the 2,000 strings twice per segment and version, reversing order in the second round. For the mixed searches and the searches near thresholds use alternating blocks of 32 and four measured rounds. Run scripts/results_tb17.py ROOT rc17 to check all 21 pairs. Use scripts/results_tiles.py TILE_DIR for the two compressed text trials. For the v17 four-host run, use scripts/results_net17.py RUN_DIR rc17 to check all three passes against the individual segment answers and the paired index sizes. For two concurrent builds use segments 1–2 and 3–4. Time the complete pair with segments.py on two sockets or build_watch.py sequentially with 128 threads. Run scripts/results_dual17.py from the benchmark directory to verify the three schedules.
1 TB (Sec. 4), v16 against v15 at 3f5ffa97. Use the original 21 agent-log segments in numerical order. Include the extra newline event on segment zero and a one-byte separator per event in the physical byte counts. Use scripts/build_watch.py on each pair with 128 CPUs. Build v16 first on even-numbered segments, then reverse that order on odd segments. Use scripts/bench_base.py with the same 2,000 strings on every segment, once in build order and once in reverse. scripts/results_tb16.py summarizes the verified pairs.
1 TB (Sec. 4), with the code of v9 (commit 38da4258): scripts/tb/: tb.sbatch and fw.sbatch build the segments, conv.sh converts the agent logs to v9, full.sh and full_fw.sh time and check them, types2.sh times the other query types, collect.py and collect_fw.py write results/agent/tb/. scripts/bench_turns.py times two versions in turns.
v6 and v7 in turns: scripts/old/dev_ab.sbatch. The code and scripts of v1 to v3 are in commit 5321efe3. Up to commit 724b869b the folder ilogs_search was called fsx, its programs fsx_* and its switches FSX_*.
Tests against brute force: tests/test_query.py, test_words.py, test_regex.py, test_add.py, test_text_index.py, test_events.py, test_anchor.py, test_batch.py, test_ranked.py, test_routes.py, test_totals.py, test_together.py, test_serve.py, test_segments.py, test_rare.py, test_ranks.py, test_forks.py, test_exact.py, test_gaps.py, test_taken.py, test_listed.py, test_long.py."""


def main():
    page = green(number_links(renumber(render())))  # before the file is opened: an error must not leave an empty page
    open(OUT, "w").write(page)
    print("wrote", OUT)
    subprocess.run([sys.executable, os.path.join(HERE, "..", "compress", "reports", "make_index.py")], check=True)


if __name__ == "__main__":
    main()
