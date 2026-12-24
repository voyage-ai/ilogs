"""Render research/search/reports/00_plan.html: how ilogs search supports the query types of turbopuffer on agent logs, what was built, what comes next. Measured numbers come from
results/agent/, the query list from query_types.py; guesses are marked. Rebuilds the reports index.
  .venv/bin/python report_00.py
"""

import html, json, os, subprocess, sys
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
    ("invented, 1.5 GB, three log formats", "222 planted cases in 600 runs", "222, 222", "222, 222", "240 s, 227 s", "232 s, 184 s"),
    ("real, 54 GB", "10 questions", "10, 10", "10, 10", "173 s, 133 s", "131 s, 161 s"),
]
NEXT = [
    (
        "Audits where scripts are weak",
        "agents with the tools were no better than agents with scripts",
        "test logs on disk, few cores, many small questions and smaller models; keep only the tools that help there",
        "2",
    ),
    (
        "Smaller at the same speed",
        "the index takes 5.2x the logs, twice as much as before the slow queries were fixed",
        "drop the event of rows that the stored sets already answer; measure each part by what it saves per GB",
        "3",
    ),
    (
        "Many segments",
        "counts and searches ask every segment",
        "skip segments that cannot hold a string or a time; test 1 TB in 20 segments",
        "3",
    ),
    (
        "Expressions that refer to their own match",
        "the same word twice in a row takes seconds to count",
        "find candidates from the word lists instead of reading events",
        "2",
    ),
    (
        "Logs on disk",
        "today everything is in memory",
        "keep the newest segments in memory and the rest on local disk; compress the text of old segments with ilogs compress",
        "5",
    ),
    (
        "Deleting for privacy",
        "the text of deleted events stays in the files",
        "build the segment again without them, in the background",
        "2",
    ),
    (
        "Better labels",
        "the reference labels of Sec. 2 come from a model",
        "people or an LLM judge 1,000 results; compare with vectors on the same events",
        "2",
    ),
]
NOT = [
    (
        "Vectors for every event",
        "a guess: on CPU, computing them would take longer than all other steps, and they would take about as much space as the text; classifiers and examples cover the cases we could name",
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


def render():
    now = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M")
    c, ty, g = jl("corpus.json"), jl("v8/types.json"), jl("greps.json")
    gb = c["bytes"]
    p = lambda name, key, q=0.5: (lambda v: v[min(len(v) - 1, int(q * len(v)))])(
        sorted(x[key] for x in ty[name] if key in x)
    )
    con, best = concept()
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
    fs = {k: int(v) for k, v in (x.split() for x in open(os.path.join(AG, "v8", "files.txt")))}
    parts = [
        ("Event of every row", "for each place in the sorted text, the event it is in", fs["rows.bin"], "every query with a string: no search for places"),
        ("Pieces of 3 bytes", "for each piece, the 4 KB blocks of events that hold it", fs["grams.bin"], "regular expressions, common strings that must occur together"),
        ("Event sets", "the exact events of each very common string, compressed", fs["sets.bin"], "counts, filters, combinations"),
        ("First steps", "where the search for each short string begins", fs["starts.bin"], "expressions and typos, which look up many strings"),
        ("Newest per value", "for 64 common values of the fields, the newest event in every 1,024 rows", fs["near.bin"], "string and filter"),
        ("Best scores", "the same lists of pieces, over the best events of each classifier", fs["best.bin"], "strings ordered by score"),
        ("Counts per class", "for common strings, events per tool, role, source, result and day", fs["counts.bin"], "groups"),
        ("Typo tables", "helper tables for looking up misspellings", fs["typos.bin"], "typos"),
        ("Word shapes", "events of each shape, such as digits-digits-digits", fs["shapes.bin"], "expressions for dates, ids and addresses"),
        ("Sessions and calls", "calls with their results, sessions, runs, agents and messages", sum(fs[x] for x in ("calls.bin", "sess.bin", "swarm.bin", "swarm.vals", "swarm.txt")), "tools for auditing"),
        ("Message patterns and copies", "which message pattern each event has; which events a session copied from another. Added after the size in report 01 was measured", 283015902 + 8078888, "tools for auditing"),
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
        f'The goal is one index for agent logs that answers what turbopuffer answers, with exact search as its strength. {n_yes} of the {len(QUERIES)} query types in <a href="#tab-1">Table 1</a> work now, all on one index. '
        f"With a filter on the tool, the newest 10 events with a string take {us(p('text, tool = Bash', 'new1'))} (median); a regular expression that agents typed takes {us(p('regular expression as typed', 'new1'))}, and the best matches for three words {us(p('ranking by 3 words', 'new1'))}. "
        f"The parts added for this take {sum(x[2] for x in parts) / gb:.1f}x the text. Instead of vectors, ilogs ranks by classifier scores, or by the words of a description or of example events"
        + (
            '. The classifier scores are not accurate on these logs (<a href="#sec-2">Sec. 2</a>)'
            if ex
            else ""
        )
        + f". Generated {now} ET."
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

<h2 id=sec-1>1. Queries</h2>
<div class=wide>{qt}</div>
<p>One idea carries most of the table: the text index gives the exact number of matches of any string in microseconds. So a search knows the size of each of its conditions before it starts, begins with the rarest one, and checks the rest on the few events left.
When all conditions are common, it reads events from the newest back, or opens the matches in order of time, whichever ends first.</p>
<p>Answers were compared with a plain scan on 15,000 events for thousands of random queries of every type, all equal. On the full logs, {same} of {len(rg)} expressions that agents typed gave the same number of events as ripgrep, in {us(sorted(x["s"] for x in rg)[len(rg) // 2])} against {us(sorted(x["rg_s"] for x in rg)[len(rg) // 2])} (medians; ripgrep on 128 threads).</p>
<p>Events are stored as JSON, which escapes quotes and line breaks. Of 3,000 pieces of 15 to 60 characters, cut from messages as a person reads them, {typed["found as typed"] * 100:.0f}% were found as typed and all of them once the escaped forms are looked up as well, which is now the default.</p>
{table("tab-4", f"<b>Table 4.</b> Parts added for these queries. The text index, common strings and long strings are described in report 01.", ["part", "holds", "size", "used for"], [(a, b, f"{n / 1e9:.1f} GB ({n / gb:.3f}x)", u) for a, b, n, u in parts])}

<h2 id=sec-2>2. Instead of vectors</h2>
<p>Vector search finds events by meaning. It needs a model run and a vector for every event. We use two cheaper ways that work with words:</p>
<ul>
<li><b>Classifiers.</b> The <a href="../../classify/index.html">ilogs classifiers</a> read short pieces of words and are fast enough to score all logs while they are indexed ({sc["seconds"]:.0f} s for {gb / 1e9:.0f} GB on 120 threads). The lookup is fast, but the scores are not accurate on these logs: a language model read 507 pieces of events that they flag, and judged 10 to be right (at most 7 of 46 in one category, none in six of the nine). The rest are mostly progress bars, encoded data and code. Real cases are rare here, so it is unknown how many the classifiers miss.</li>
<li><b>Words.</b> For anything without a classifier, describe it in a few words, or give example events: the words and word pairs that they share, and that are rare elsewhere, become a weighted search.</li>
</ul>
<p><b>The shares in this table are not a measure of quality.</b> They were scored with the classifiers above, before those were checked.</p>
{con}
<p>A short description beats examples for most kinds, probably because an example event is long and mostly about something else. It fails where there are no typical words: none of the first 10 results for jailbreaks were right, and 30% for personal data, where examples do better.
The numbers favor words, because the classifiers that serve as reference read pieces of words too, and we wrote one description per kind. All of this finds wording, not meaning. Labels from people are still missing; a comparison with vectors is under way.</p>

<h2 id=sec-3>3. Tools for agents that audit logs</h2>
<p>Agents get the index as a set of tools, from Python, a shell or an MCP server (<code>audit.py</code>). They return short answers in which every line names its event:</p>
<ul>
<li><b>Look around:</b> <i>outline</i> summarizes the index, a run or a session: kinds of failures, repeated calls, what one agent lacks and its siblings have, files that agents overwrote. <i>sessions</i> lists sessions by errors, repeats or length.</li>
<li><b>Find and read:</b> <i>find</i>, <i>near</i> (one event close to another) and <i>read</i>, which follows messages and spawned agents.</li>
<li><b>Compare:</b> <i>group</i> by session, tool or message pattern, <i>contrast</i> (what is typical for one set of events), <i>rule</i> (a failure with no fix after it) and <i>storms</i> (the same failing call again and again).</li>
<li><b>Scripts:</b> a script over the index gets the same clean events for every log format, and knows which part of a session was copied from another one.</li>
</ul>
{table("tab-7", "<b>Table 7.</b> Agents that audit logs with these tools, against the same kind of agent with grep and scripts of its own. Neither knew the answers. Time: from start to final answer, one or two agents each.", ["logs", "task", "found, tools", "found, scripts", "time, tools", "time, scripts"], AUDITS)}
<p><b>Agents with the tools did not do better.</b> Both sides found everything, and took about as long. A capable agent writes one script that reads all logs, which takes 10 to 30 seconds for 54 GB in memory on 32 threads. The tools were also changed between the tests, and the first three logs are invented.
We expect the index to pay off for single questions, which take microseconds to milliseconds instead of seconds, and when logs do not fit in memory or there are few cores; the second part is untested. Less capable agents are untested too.</p>

<h2 id=sec-4>4. Size</h2>
<ul>
<li><b>Newest events of common strings.</b> Of 199 million records, 87 million are different, because many strings always occur together. Storing each once saves 5.4 GB (0.11x the text) and changes no search.</li>
<li><b>Table for long strings</b> (22 GB, 0.44x). Without it, counting a string of the benchmark takes 15 &micro;s instead of 3 (median). Thinner tables of 4 to 15 GB take 4.5 to 6.3 &micro;s. The searches of agents hardly use it. It stays, since speed comes first; the thinnest one would make the index 0.35x smaller.</li>
<li><b>Text.</b> Coded text would be 3 times smaller, but searches took 37% longer, so it stays as it is in memory. It is an option for old segments.</li>
</ul>

<h2 id=sec-5>5. Next</h2>
{table("tab-5", "<b>Table 5.</b> Next steps, most useful first. Days are guesses.", ["step", "why", "how", "days"], NEXT)}
{table("tab-6", "<b>Table 6.</b> Not planned.", ["idea", "why not"], NOT)}
<p>Beyond one machine: about 1 TB of logs fits in the memory of three nodes at today's size. Above that, older segments have to go to disk or object storage, and a small summary per segment has to tell which ones can be skipped. None of this is tested.</p>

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
