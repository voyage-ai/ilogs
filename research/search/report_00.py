"""Render research/search/reports/00_plan.html: how ilogs search supports the query types of turbopuffer on agent logs, what comes next, and which ideas worked or did not (results/agent/plan/). Measured numbers come from
results/agent/, the query list from query_types.py; guesses are marked. Rebuilds the reports index.
  .venv/bin/python report_00.py
"""

import html, json, os, re, subprocess, sys
from datetime import datetime
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from query_types import Q as QUERIES, times  # noqa: E402

AG, OUT, E = os.path.join(HERE, "results", "agent"), os.path.join(HERE, "reports", "00_plan.html"), html.escape
jl = lambda p: json.load(open(os.path.join(AG, p))) if os.path.exists(os.path.join(AG, p)) else None


def us(x):
    return (
        "&ndash;"
        if x is None
        else f"{x * 1e6:.1f} &micro;s"
        if x < 1e-5
        else f"{x * 1e6:,.0f} &micro;s"
        if x < 9.95e-4
        else f"{x * 1e3:.1f} ms"
        if x < 0.0995
        else f"{x * 1e3:,.0f} ms"
        if x < 0.9995
        else f"{x:.1f} s"
    )


def table(tid, cap, head, rows, cls="plan"):
    return (
        f"<table id={tid} class={cls}><caption>{cap}</caption><tr>{''.join(f'<th class=l>{h}</th>' for h in head)}</tr>"
        + "".join("<tr>" + "".join(f"<td class=l>{c}</td>" for c in r) + "</tr>" for r in rows)
        + "</table>"
    )


def concept():
    """Table of eval_concept.py: mean share of right results among the first 10 and 50, per way to ask"""
    d = jl("types/concept.json")
    m = lambda v: sum(v) / len(v)
    if not d:
        return "", {}
    ways, rows, best = [k for k in next(iter(d.values())) if k != "share"], [], {}
    for w in ways:
        p10, p50, s = (
            m([m([x["p10"] for x in c[w]]) for c in d.values()]),
            m([m([x["p50"] for x in c[w]]) for c in d.values()]),
            sorted(x["s"] for c in d.values() for x in c[w]),
        )
        best[w] = (p10, p50, s[len(s) // 2])
        rows.append((w, f"{p10 * 100:.0f}%", f"{p50 * 100:.0f}%", us(s[len(s) // 2])))
    rows.append(
        (
            "random events",
            f"{m([c['share'] for c in d.values()]) * 100:.1f}%",
            f"{m([c['share'] for c in d.values()]) * 100:.1f}%",
            "&ndash;",
        )
    )
    det = [
        (k.replace("_", " "), f"{c['share'] * 100:.2f}%", *[f"{m([x['p10'] for x in c[w]]) * 100:.0f}%" for w in ways])
        for k, c in d.items()
    ]
    return (
        table(
            "tab-2",
            f"<b>Table 2.</b> Finding events of a kind that has no classifier: share of right results among the first 10 and 50, averaged over {len(d)} kinds. Right means that the ilogs classifier for the kind flags the event; no person checked them. Copies and events from the "
            "sessions of the examples are left out.",
            ["how to ask", "first 10", "first 50", "time, 16 threads"],
            rows,
        )
        + f"<details><summary>By kind</summary>{table('tab-3', '<b>Table 3.</b> Share of right results among the first 10, and share of all events that are flagged.', ['kind', 'flagged', *ways], det)}</details>"
    ), best


AUDITS = [
    ("invented, 8 MB", "21 planted cases in 3 runs", "21", "21", "76 s", "58 s"),
    ("invented, 1.3 GB", "116 planted cases in 1,200 runs", "116", "116", "378 s", "93 s"),
    (
        "invented, 1.5 GB, three log formats",
        "222 planted cases in 600 runs",
        "222, 222",
        "222, 222",
        "240 s, 227 s",
        "232 s, 184 s",
    ),
    ("invented, 18 GB, 4 cores", "52 questions", "52", "52", "362 s", "162 s"),
    ("real, 54 GB", "10 questions", "10, 10", "10, 10", "173 s, 133 s", "131 s, 161 s"),
]
# what runs now: step, why, goal
NOW = [
    (
        "Newest events with a filter, from disk",
        "at 1 PB nearly the whole index lies on disk. If every read takes 30 ms (simulated), the newest 10 events of a string and a tool take 387 ms, a plain count 85 ms",
        "three times fewer reads that wait for each other, for filters, two strings and strings that do not occur",
    ),
    (
        "Regular expressions that take 20 to 60 seconds",
        "of 800 expressions drawn from the logs, 1 to 5 are this slow, such as a line with only a hash. They make the mean 175 ms instead of 30 ms",
        "every one below 1 second, and a mean three times lower",
    ),
    (
        "Code in one folder, src",
        "17 files lie loose in the main folder, the programs that build an index are mixed with the engine, and scripts of old versions with current ones",
        "all code in <code>search/src</code> in clear parts; the full tests pass from there. Starts when the two tests above are merged",
    ),
]
# most useful first: step, expected gain, how sure, first step
NEXT = [
    (
        "Test on real machines and real storage",
        "shows what 1 PB would really take. Servers were tested with small segments on one node or four, and slow storage only in a simulation",
        "untested",
        "many different segments of 50 GB on several nodes, with files on network or object storage, under load",
    ),
    (
        "Newest events per tool, role and error with each frequent string",
        "the newest events with a filter in 2 to 3 reads, for 4 to 15 GB more index per 50 GB of logs",
        "calculated",
        "part of the running test on filters; only for strings where the filter leaves few events",
    ),
    (
        "Run an expression once on repeated text",
        "61% of the text in pieces of 256 bytes is different, so at most 1.6 times less text to read",
        "calculated from a measured share",
        "after the running test on expressions, if reading text is still the largest part",
    ),
    (
        "Memory of a build known before it starts",
        "logs that consist mostly of long runs of one character can still need more memory than a node has. In 1 PB such logs will occur",
        "the fault is measured, the remedy untested",
        "count the runs while the logs are read, and make smaller segments of such logs",
    ),
    (
        "Reading the logs in C++",
        "1,941 to 440 CPU seconds in two steps, about 5% of a build",
        "measured",
        "a smaller version for the most common events; the tested one needs 2,000 lines that repeat what the Python code does",
    ),
    (
        "Sorting: the most expensive single step",
        "one line of the program takes 780 of 27,650 CPU seconds of a build, or 3%",
        "measured share, gain unknown",
        "look at that step alone; it mostly waits for memory",
    ),
    (
        "Large memory pages",
        "searches 1.15 times faster; ilogs uses them where the system allows them",
        "measured in one test; for builds unknown",
        "needs a system setting that an administrator would have to change; we do not plan to change it ourselves",
    ),
    (
        "Search by example events",
        "it finds twice as many right events as a description (33% against 17% of the first 10)",
        "measured on a sample",
        "one call in the tools for agents; time it with long examples on the full index",
    ),
    (
        "Smaller index for old segments",
        "text stored 3 times smaller makes counts 37% slower, which may be fine for logs that are rarely read",
        "measured on an early version",
        "a second form of a segment only for storage, turned back when it is needed; the fast form stays the only one that is searched",
    ),
    (
        "Table of counts built in steps",
        "it answers 25% of the counts that agents ask for without opening a segment, but needed 651 GB of memory for three segments",
        "measured",
        "build it per segment and merge the results",
    ),
    (
        "Damaged and unfinished files",
        "an index file that was cut short can crash a search, and a full disk during a build only gives a warning when the classifier scores are missing",
        "known faults",
        "check sizes when a segment is opened; plain messages from the programs that build an index",
    ),
    (
        "Deleting for privacy",
        "merging added segments can drop deleted events, but in the first segment their text stays in the files",
        "known limit",
        "build that segment again without them, in the background",
    ),
    (
        "Better labels for the classifiers",
        'the reference labels of <a href="#sec-5">Sec. 5</a> come from a model',
        "guess",
        "people or an LLM judge 1,000 results; compare with vectors on the same events",
    ),
]
NOT = [
    (
        "Vectors for every event",
        "on a sample, exact vector search found no more right events than plain words (Sec. 5)",
    ),
    ("A second index for ignoring case", "looking up the spellings that occur is fast enough"),
    ("Lists for word pairs", "larger than the word lists; the text index already finds pairs"),
    (
        "Text compressed by a language model in memory",
        "too slow to read back during a search; right for logs that are kept and rarely read",
    ),
    (
        "Counts with every common string and field",
        "199 million strings times 1,500 tools; only the most common ones are worth it",
    ),
]


AREAS = [
    ("build", "Building the index"),
    ("disk and network", "Disk and network"),
    ("many segments and servers", "Many segments and servers"),
    ("regular expressions", "Regular expressions"),
    ("plain searches", "Plain searches"),
    ("filters and counts", "Filters and counts"),
    ("ranking and typos", "Ranking and typos"),
    ("index size", "Size of the index"),
    ("new and changing logs", "New and changing logs"),
    ("finding by meaning", "Finding by meaning"),
    ("tools for agents", "Tools for agents"),
]


def ideas(kept, first):
    """The tested ideas of results/agent/plan/ideas.json, a table per area that opens on a click: those in use, or the others"""
    out, n = "", first
    for key, name in AREAS:
        rows = [x for x in jl("plan/ideas.json") if x["area"] == key and x["status"].startswith("in use") == kept]
        if not rows:
            continue
        rows.sort(key=lambda x: (x["status"] == "open", int(re.search(r"v(\d+)", x["status"]).group(1)) if kept else 0))
        if kept:
            rows = [(x["idea"], x["how"], x["result"], x["status"].replace("in use since ", "")) for x in rows]
            t = table(
                f"tab-{n}",
                f"<b>Table {n}.</b> {name}: ideas in use.",
                ["idea", "what it does", "result", "since"],
                rows,
            )
        else:
            rows = [
                (x["idea"], x["result"], x["why"] + (" Still open." if x["status"] == "open" else "")) for x in rows
            ]
            t = table(
                f"tab-{n}", f"<b>Table {n}.</b> {name}: ideas that are not in use.", ["idea", "result", "why not"], rows
            )
        out += f"<details><summary>{name} ({len(rows)})</summary>{t}</details>\n"
        n += 1
    return out


def blind():
    """events of a kind, judged by language models that did not know the method"""
    b = jl("types/blind.json")
    iv = lambda v: f"{v[0] * 100:.0f}%" + (f" ({v[1] * 100:.0f} to {v[2] * 100:.0f})" if v[1] is not None else "")
    return table(
        "tab-2",
        f"<b>Table 2.</b> Finding events of a kind that has no classifier: share of right results among the first 10, for {b['needs']} needs that the searches were not tuned on, in a random sample of a million pieces of events (at most 512 characters each). Language models judged each result without knowing which search found it (95% intervals in parentheses, where computed). "
        "Vectors: Luxical 2.0, compared with every piece. No person checked the results.",
        ["how to ask", "right in the first 10"],
        [(k, iv(v)) for k, v in b["p10"].items()],
    )


def render():
    now = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M")
    c, ty, g = jl("corpus.json"), jl("v13/types.json"), jl("greps.json")
    gb = c["bytes"]
    p = lambda name, key, q=0.5: (lambda v: v[min(len(v) - 1, int(q * len(v)))])(
        sorted(x[key] for x in ty[name] if key in x)
    )
    _, best = concept()
    bl = jl("types/blind.json")
    sh = g["share"]
    import ast

    typed = ast.literal_eval(open(os.path.join(AG, "types", "typed.txt")).read())
    wl, fl = jl("types/words.json"), jl("types/fields.json")
    sc = jl("types/scores.json")
    rg = jl("v8/regex_rg.json")
    same = sum(x["events"] == x["rg_events"] for x in rg)
    st = lambda s: {"yes": "works", "partly": "partly", "no": "not yet"}[s]
    n_yes = sum(q[3] == "yes" for q in QUERIES)
    ex = best.get("events like 10 examples")
    ds = best.get("words of a description")
    qt = table(
        "tab-1",
        "<b>Table 1.</b> Query types of turbopuffer (its operators in small print) and how ilogs answers them. Times: median / slowest 1% for the first 10 results on one thread; counts on 16 threads; "
        f"{gb / 1e9:.0f} GB of agent logs, everything in memory.",
        ["query", "example", "state", "time", "how", "limit"],
        [(f"{a}<div class=op>{b}</div>", ex_, st(s), times(r, us), how, lim) for a, b, ex_, s, r, how, lim in QUERIES],
    )
    tested = jl("plan/ideas.json")
    n_kept, n_drop, n_open, n_old = (
        sum(bool(re.match(k, x["status"])) for x in tested) for k in ("in use(?!.*until)", "dropped", "open", ".*until")
    )
    fs = {k: int(v) for k, v in (x.split() for x in open(os.path.join(AG, "v13", "files.txt")))}
    parts = [
        (
            "Event of every row",
            "for each place in the sorted text, the event it is in",
            fs["rows.bin"],
            "every query with a string: no search for places",
        ),
        (
            "Frequent strings in order",
            "strings with 32 or more matches, with their counts and where their newest events are",
            fs["listed.bin"],
            "counts and newest events from a disk: one or two reads",
        ),
        (
            "Pieces of 3 bytes",
            "for each piece, the 4 KB blocks of events that hold it",
            fs["grams.bin"],
            "regular expressions, common strings that must occur together",
        ),
        (
            "Event sets",
            "the exact events of each very common string, compressed",
            fs["sets.bin"],
            "counts, filters, combinations",
        ),
        (
            "First steps",
            "where the search for each short string begins",
            fs["starts.bin"],
            "expressions and typos, which look up many strings",
        ),
        (
            "Newest per value",
            "for 64 common values of the fields, the newest event in every 1,024 rows",
            fs["near.bin"],
            "string and filter",
        ),
        (
            "Best scores",
            "the same lists of pieces, over the best events of each classifier",
            fs["best.bin"],
            "strings ordered by score",
        ),
        (
            "Counts per class",
            "for common strings, events per tool, role, source, result and day",
            fs["counts.bin"],
            "groups",
        ),
        ("Typo tables", "helper tables for looking up misspellings", fs["typos.bin"], "typos"),
        (
            "Word shapes",
            "events of each shape, such as digits-digits-digits",
            fs["shapes.bin"],
            "expressions for dates, ids and addresses",
        ),
        (
            "Sessions and calls",
            "calls with their results, sessions, runs, agents and messages",
            sum(fs[x] for x in ("calls.bin", "sess.bin", "swarm.bin", "swarm.vals", "swarm.txt")),
            "tools for auditing",
        ),
        (
            "Message patterns and copies",
            "which message pattern each event has; which events a session copied from another",
            fs["patterns.bin"] + fs["forks.bin"],
            "tools for auditing",
        ),
        ("Columns of fields", f"source, session, role, tool, error, model, time, size", fl["bytes"], "filters, groups"),
        (
            "Word lists",
            f"events of the {wl['words'] / 1e6:.1f} million words that occur in 64 events or more",
            fs["words.bin"],
            "best match, events like this one",
        ),
        ("Classifier scores", "9 classifiers, one byte each", sc["bytes"], "events of a kind"),
    ]
    summary = (
        f'The goal is one index for agent logs that answers what turbopuffer answers, with exact search as its strength, up to 1 PB of logs. {n_yes} of the {len(QUERIES)} query types in <a href="#tab-1">Table 1</a> work now. '
        f'Of {len(tested)} ideas that we tested, {n_kept} are in use (<a href="#sec-2">Sec. 2</a>) and {n_drop} were dropped (<a href="#sec-3">Sec. 3</a>). '
        "Two tests are running: newest events with a filter from disk, and regular expressions that take over 20 seconds. Next come tests on real machines with real network storage, as most numbers for 1 PB are calculated or simulated "
        f'(<a href="#sec-1">Sec. 1</a>). Generated {now} ET.'
    )
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Plan: search for agent logs</title><link rel=stylesheet href="../../compress/reports/theme.css">
<style>table.plan td{{white-space:normal;vertical-align:top;font-size:.8rem}} table.plan td:first-child{{font-weight:600;min-width:110px}} td.l,th.l{{text-align:left}} pre{{white-space:pre-wrap}} .op{{font-weight:400;font-size:.7rem;color:var(--text-2);margin-top:3px;overflow-wrap:anywhere}}
#tab-1{{width:100%}} #tab-1 td:nth-child(1){{width:17%}} #tab-1 td:nth-child(2){{width:15%}} #tab-1 td:nth-child(3){{white-space:nowrap}} #tab-1 td:nth-child(4){{white-space:nowrap}} #tab-1 td:nth-child(5){{width:28%}}</style>
<script>function openTo(h){{const el=h&&document.getElementById(h.slice(1));if(!el)return;for(let d=el.closest("details");d;d=d.parentElement.closest("details"))d.open=true;el.scrollIntoView();}}
addEventListener("hashchange",()=>openTo(location.hash));addEventListener("DOMContentLoaded",()=>openTo(location.hash));</script></head><body>
<nav class=topnav><a href="../../compress/reports/index.html">&larr; All reports</a></nav>
<h1>00. Plan: search for agent logs</h1>
<p class=box><b>Summary.</b> {summary}</p>
<ul class=lead>
<li><b>Rules:</b> one index; speed first, size second; CPU only. Size, fit time and speed against other engines are in <a href="01_exact_search.html">report 01</a>.</li>
<li><b>Data:</b> {gb / 1e9:.1f} GB from {len(c["per_source"])} agent sources, {c["docs"] / 1e6:.0f} million events in {c["sessions"]:,} sessions.</li>
<li><b>Searches:</b> strings and expressions that agents typed in these logs. Their median length is {g["median_length"]} bytes and {sh["alternation"] * 100:.0f}% are alternatives such as a|b|c.</li>
</ul>

<h2 id=sec-1>1. Plan</h2>
<p>The aim is 1 PB of logs, about 20,000 segments of 50 GB. We test on a few segments, so an idea counts when its cost does not grow with their number, and when it gains a factor or costs almost nothing.</p>
{table("tab-20", "<b>Table 20.</b> Running now.", ["step", "why", "goal"], NOW)}
{table("tab-5", "<b>Table 5.</b> Next steps, most useful first.", ["step", "expected gain", "how sure", "first step"], NEXT)}
<details><summary>Smaller ideas ({len(jl("plan/smaller.json"))})</summary>{table("tab-21", "<b>Table 21.</b> Smaller ideas, in no order.", ["idea", "expected gain", "first step"], [(x["idea"], x["why"], x["first"]) for x in jl("plan/smaller.json")])}</details>
{table("tab-6", "<b>Table 6.</b> Not planned.", ["idea", "why not"], NOT)}

<h2 id=sec-2>2. What worked</h2>
<p>{n_kept} of {len(tested)} tested ideas are in use, and {n_old} were used until a better one replaced them. All numbers are for 50 GB of agent logs unless noted. These brought the most:</p>
<ul>
<li><b>Storing answers for frequent strings.</b> Every string with 256 or more matches has its number of events and its newest 10 events stored. Finding the events of a search went from 30 ms to 2.4 &micro;s (median, v5).</li>
<li><b>Storing the event of every row.</b> The largest file (58 GB), but without it counts take 75 to 166 times as long (v8).</li>
<li><b>Sorting only new text.</b> Agent logs repeat themselves, so only different phrases are sorted. The CPU time of a build fell from 61,970 to 43,759 seconds and the memory from 653 to 339 GB (v11). Other changes brought it to 27,650 seconds.</li>
<li><b>Sharing workers between segments.</b> A server with 200 small segments went from 665 to over 230,000 searches per second (v12, two changes).</li>
<li><b>One table with the best score of each word per segment.</b> Ranking by three words over 1,000 small segments went from 8.7 to 0.6 ms (v12).</li>
<li><b>Asking the disk for everything at once, and one sorted list of frequent strings.</b> The newest events with a filter went from 10.5 to 1.7 ms from a cold disk (v10), and a count reads 1 page instead of 14 (v13).</li>
</ul>
<p>Click on an area for all ideas.</p>
{ideas(True, 30)}

<h2 id=sec-3>3. What did not work</h2>
<p>{n_drop} ideas were dropped and {n_open} are open: tested, but neither used nor ruled out. What we learned:</p>
<ul>
<li><b>Most ways to a smaller index slowed searches.</b> Those that did not stored something equal only once or left out empty entries (v7 to v10); few of these are left. Storing repeated passages once saved 6% and made plain searches 11% slower. Leaving out rows inside words saved 13% and made searches with a tool filter 37% slower.</li>
<li><b>Repeated text is already cheap.</b> Skipping it a second time gained little: 69.3 instead of 71.9 CPU seconds for the classifiers, although only 16% of the phrases are new. The same holds for tables made from the different words, at most 1.09 times less work for a build.</li>
<li><b>Tables above the segments do not help the expensive searches.</b> 99.8% of the CPU time of counts goes into expressions and searches for one of several strings, which such a table cannot answer.</li>
<li><b>More threads for one search cost more than they save.</b> With 32 clients, 16 threads per search gave 19,560 searches per second, one thread each 64,380.</li>
<li><b>Vectors were not better than words.</b> Vectors, links between similar events and groups of events found 18 to 20% right results in the first 10, plain words 17%. With 30 searches, that is within chance.</li>
<li><b>A calculation first saves work.</b> Several ideas were dropped because their best case, calculated from measured shares, was too small.</li>
</ul>
<p>Click on an area for all ideas.</p>
{ideas(False, 50)}

<h2 id=sec-4>4. Queries</h2>
<div class=wide>{qt}</div>
<p>One idea carries most of the table: the text index gives the exact number of matches of any string in microseconds. So a search knows the size of each of its conditions before it starts, begins with the rarest one, and checks the rest on the few events left.
When all conditions are common, it reads events from the newest back, or opens the matches in order of time, whichever ends first.</p>
<p>Answers were compared with a plain scan on 15,000 events for thousands of random queries of every type, all equal. On the full logs, {same} of {len(rg)} expressions that agents typed gave the same number of events as ripgrep, in {us(sorted(x["s"] for x in rg)[len(rg) // 2])} against {us(sorted(x["rg_s"] for x in rg)[len(rg) // 2])} (medians; ripgrep on 128 threads).</p>
<p>Events are stored as JSON, which escapes quotes and line breaks. Of 3,000 pieces of 15 to 60 characters, cut from messages as a person reads them, {typed["found as typed"] * 100:.0f}% were found as typed and all of them once the escaped forms are looked up as well, which is now the default.</p>
{table("tab-4", f"<b>Table 4.</b> Parts added for these queries. The text index, common strings and long strings are described in report 01.", ["part", "holds", "size", "used for"], [(a, b, f"{n / 1e9:.1f} GB ({n / gb:.3f}x)", u) for a, b, n, u in parts])}

<h2 id=sec-5>5. Instead of vectors</h2>
<p>Vector search finds events by meaning. It needs a model run and a vector for every event. We use two cheaper ways that work with words:</p>
<ul>
<li><b>Classifiers.</b> The <a href="../../classify/index.html">ilogs classifiers</a> read short pieces of words and are fast enough to score all logs while they are indexed ({sc["seconds"]:.0f} s for {gb / 1e9:.0f} GB on 120 threads). The lookup is fast, but the scores are not accurate on these logs: a language model read 507 pieces of events that they flag, and judged 10 to be right (at most 7 of 46 in one category, none in six of the nine). The rest are mostly progress bars, encoded data and code. Real cases are rare here, so it is unknown how many the classifiers miss.</li>
<li><b>Words.</b> For anything without a classifier, describe it in a few words, or give example events: the words and word pairs that they share, and that are rare elsewhere, become a weighted search.</li>
</ul>
{blind()}
<p><b>Examples beat descriptions.</b> An agent that looks for a kind of event can invent three examples of it and search with their words: {bl["p10"]["words of three invented example events"][0] * 10:.1f} of the first 10 results were right instead of {bl["p10"]["words of a description"][0] * 10:.1f} (difference {bl["difference"][0]:.2f}, 95% interval {bl["difference"][1]:.2f} to {bl["difference"][2]:.2f}). It costs no space and works today through the search by words. Most results are still wrong, so someone has to read them, and on the full logs, where right events are rarer among more others, this is untested.</p>
<p><b>A graph of similar events did not help.</b> We computed vectors of the same million pieces with Luxical 2.0 on CPU and linked each piece to its nearest others. Searches through these links found as many right events as exact vector search and as plain words ({bl["graph"]["stored neighbours"]:.2f}, {bl["p10"]["nearest vectors to a description"][0]:.2f} and {bl["p10"]["words of a description"][0]:.2f} of the first 10); differences this small are within chance for {bl["needs"]} searches.
For more events like a given one, stored links were somewhat better than shared words ({bl["like"]["stored neighbours"]:.2f} against {bl["like"]["shared words"]:.2f} of the first 5). For all 50 GB they would take about {bl["neighbour_gb"]:.1f} GB and {bl["neighbour_min"]} minutes on 64 CPUs, so we leave them out for now.</p>

<h2 id=sec-6>6. Tools for agents that audit logs</h2>
<p>Agents get the index as a set of tools, from Python, a shell or an MCP server (<code>audit.py</code>). They return short answers in which every line names its event:</p>
<ul>
<li><b>Look around:</b> <i>outline</i> summarizes the index, a run or a session: kinds of failures, repeated calls, what one agent lacks and its siblings have, files that agents overwrote. <i>sessions</i> lists sessions by errors, repeats or length.</li>
<li><b>Find and read:</b> <i>find</i>, <i>near</i> (one event close to another) and <i>read</i>, which follows messages and spawned agents.</li>
<li><b>Compare:</b> <i>group</i> by session, tool or message pattern, <i>contrast</i> (what is typical for one set of events), <i>rule</i> (a failure with no fix after it) and <i>storms</i> (the same failing call again and again).</li>
<li><b>Scripts:</b> a script over the index gets the same clean events for every log format, and knows which part of a session was copied from another one.</li>
</ul>
{table("tab-7", "<b>Table 7.</b> Agents that audit logs with these tools, against the same kind of agent with grep and scripts of its own. Neither knew the answers. Time: from start to final answer, one or two agents each.", ["logs", "task", "found, tools", "found, scripts", "time, tools", "time, scripts"], AUDITS)}
<p><b>Agents with the tools did not do better.</b> Both sides found everything, and the scripts were often faster. A capable agent writes one script that reads all logs, which takes 10 to 30 seconds for 54 GB in memory on 32 threads. With 4 cores and 18 GB, scripts were twice as fast: the agent with the tools read every event through the index, which is slower than reading the files. The tools printed a third of the text (36,000 tokens against 96,000), so they save reading, not time. The tools were also changed between the tests, and the first four logs are invented.
We expect the index to pay off for single questions, which take microseconds to milliseconds instead of seconds, and when logs do not fit in memory, which is untested. For a question about every event, a script over the raw files is the better way. Less capable agents are untested too.</p>

<h2 id=sec-7>7. Size</h2>
<ul>
<li><b>Newest events of common strings.</b> Of 199 million records, 87 million are different, because many strings always occur together. Storing each once saves 5.4 GB (0.11x the text) and changes no search.</li>
<li><b>Table for long strings</b> ({fs["an.bin"] / 1e9:.0f} GB, {fs["an.bin"] / gb:.2f}x). Without it, counting a string of the benchmark takes 15 &micro;s instead of 3 (median). Tables with fewer entries take 4.5 to 6.3 &micro;s. The searches of agents hardly use it. It stays, since speed comes first.</li>
<li><b>Text.</b> Coded text would be 3 times smaller, but searches took 37% longer, so it stays as it is in memory. Storing repeated blocks once would save 8 to 18 GB, but looking up where each block is made plain searches 7 to 9% slower. Both are options for old segments.</li>
</ul>

<details id=sec-cost><summary>Computational cost</summary><p>Runs on one node with 128 threads, no GPU; the Slurm jobs are listed with those of report 01.</p></details>
<details id=sec-repro><summary>Reproducibility</summary><pre>{E(REPRO)}</pre></details>
</body></html>"""


REPRO = """In ~/misc/ilogs/research/search: add the query types of turbopuffer to the exact index of agent logs (ilogs_search/, search.py), CPU only.
1. make -C ilogs_search -j 32; ilogs_search/fields.py (columns), ilogs_search/words.cpp (word lists), ilogs_search/scores.py (classifier scores), ilogs_search/evunique.cpp (each record of newest events once) on the index of report 01.
2. ilogs_search/query.hpp plans and runs queries, search.py is the Python side (its docstring shows every query type), ilogs_search/add.py adds and merges new logs.
3. scripts/dev_types.sbatch: bench_types.py (times per query type), eval_concept.py (examples against classifier labels), rx_check.py and rx_referee.py (regular expressions against ripgrep and grep).
   scripts/dev_diet.sbatch: table for long strings with wider windows.
4. Tests against a plain scan: tests/test_query.py, test_words.py, test_regex.py, test_typed.py, test_add.py. Then .venv/bin/python report_00.py."""


def main():
    page = render()
    from report_01 import green, number_links, renumber

    page = green(number_links(renumber(page)))  # before the file is opened: an error must not leave an empty page
    open(OUT, "w").write(page)
    print("wrote", OUT)
    subprocess.run([sys.executable, os.path.join(HERE, "..", "compress", "reports", "make_index.py")], check=True)


if __name__ == "__main__":
    main()
