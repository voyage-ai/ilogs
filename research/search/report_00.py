"""Render research/search/reports/00_plan.html: the plan for a search engine for agent logs with the query types of turbopuffer. Measured numbers come from
results/ (report 01 runs, results/agent/), the query list from query_types.py; estimates are marked. Rebuilds the reports index.
  .venv/bin/python report_00.py
"""
import html, json, os, subprocess, sys
from datetime import datetime
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from query_types import Q as QUERIES  # noqa: E402
from report_01 import green, number_links, renumber  # noqa: E402

AG = os.path.join(HERE, "results", "agent")
OUT = os.path.join(HERE, "reports", "00_plan.html")
ET = ZoneInfo("America/New_York")
E = html.escape


def jl(p):
    p = os.path.join(AG, p)
    return json.load(open(p)) if os.path.exists(p) else None


def q50(v, p=.5):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else None


def us(x):
    return "&ndash;" if x is None else f"{x * 1e6:.1f} &micro;s" if x < 1e-5 else f"{x * 1e6:,.0f} &micro;s" if x < 1e-3 else f"{x * 1e3:.1f} ms" if x < 1 else f"{x:.1f} s"


def kinds():
    """Measured medians and p99 of the prototypes (scripts/bench_kinds.py), filled into the query list; dashes while missing."""
    r, bs, st = jl("kinds.json"), jl("base/fsx_f3_1.json"), jl("base/sets.json")
    if not r or not bs:
        return {k: "to be measured" for k in ("sub", "ev", "nw", "ic")}
    f = lambda k, sel: (lambda v: f"measured: median {us(q50(v))}, p99 {us(q50(v, .99))}")([x[k] for x in r if x[k] is not None and sel(x)])
    v = [x["events_s"] for x, y in zip(bs["rows"], st) if y == "agent searches"]
    evt = f"measured on searches of agents: median {us(q50(v))}, p99 {us(q50(v, .99))}"
    return {"sub": f("count_s", lambda x: 1), "ev": evt, "nw": evt,
            "ic": f("icount_s", lambda x: x["steps"] <= 300000)}


ARCH = [  # (x, y, w, h, title, lines, tooltip)
    (10, 40, 150, 70, "Agents", ["JSONL events"], "Agent runs write events (messages, tool calls, tool results) to the write API."),
    (190, 40, 170, 70, "Write path", ["group commit to WAL", "decode JSON, fields"], "Writes are batched every ~100 ms into the namespace WAL; "
     "JSON strings are decoded once, fields become columns; ilogs-classifier can add labels."),
    (390, 10, 200, 130, "Object storage", ["WAL", "manifests", "segments:", "  text indexes, columns,", "  counts per segment"],
     "Source of truth. Immutable segments per namespace, time and label partition; a manifest lists them."),
    (620, 40, 160, 70, "Segment builder", ["minutes per segment", "on CPU"], "Builds each segment once at its final size, in time order. There is no cheap merge of an FM-index: a merge is a rebuild."),
    (390, 190, 200, 110, "Query nodes", ["RAM: newest segments", "NVMe: older segments", "router: which segments", "+ table of newest data"],
     "Caches that can be lost and refilled. A router keeps a small summary of every segment and skips those that cannot match."),
    (190, 210, 170, 70, "Query API", ["substring, regex, filters,", "ranking, aggregations"], "turbopuffer-shaped JSON plus count, substring, "
     "regex and snippet operators."),
    (10, 210, 150, 70, "Users, agents", ["search, count,", "read context"], "People and agents query the logs."),
]
ARROWS = [(160, 75, 190, 75), (360, 75, 390, 75), (590, 60, 620, 60), (620, 90, 590, 90), (490, 140, 490, 190), (360, 245, 390, 245),
          (160, 245, 190, 245)]


def arch_svg():
    o = ['<svg viewBox="0 0 790 310" width="100%" role="img" aria-label="Architecture" style="max-width:790px;font:11px system-ui,sans-serif">',
         '<defs><marker id=ah viewBox="0 0 10 10" refX=9 refY=5 markerWidth=6 markerHeight=6 orient=auto>'
         '<path d="M0,0L10,5L0,10z" fill="var(--text-3)"/></marker></defs>']
    for x1, y1, x2, y2 in ARROWS:
        o.append(f'<line x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--text-3)" stroke-width=1.5 marker-end="url(#ah)"/>')
    for x, y, w, h, t, lines, tip in ARCH:
        o.append(f'<g><title>{E(tip)}</title><rect x={x} y={y} width={w} height={h} rx=6 fill="var(--surface-1)" stroke="var(--border)"/>'
                 f'<text x={x + 8} y={y + 17} font-weight=600 fill="var(--text-1)">{E(t)}</text>' +
                 "".join(f'<text x={x + 8} y={y + 33 + 14 * i} fill="var(--text-2)" xml:space="preserve">{E(l)}</text>' for i, l in enumerate(lines)) + "</g>")
    o.append("</svg>")
    return "".join(o)


def table(tid, cap, head, rows, cls="plan"):
    th = "".join(f"<th class=l>{h}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td class=l>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table id={tid} class={cls}><caption>{cap}</caption><tr>{th}</tr>{tr}</table>"


LOGS = [  # property of agent logs, what it breaks or allows, idea, evidence or test
    ("Stored bytes are not what a person types", "Events are JSON lines: a newline is stored as \\n, a quote as \\&quot;, and a tool result inside a message is escaped twice. A typed "
     "error message with a quote or a line break finds nothing.", "Index the decoded strings and keep a map back to the raw line. Until then, search the raw, once escaped and twice "
     "escaped forms and add the counts.", "Take 200 multi-line and quoted strings from real events, search them as typed, and count the misses."),
    ("Events belong to sessions and turns", "The useful unit of an answer is an event or a session, not an occurrence.", "Order events by session and turn inside each segment, so a session "
     "is one range of document numbers. Store event and session counts in the nodes of the common-string tree.", "Count both for 1,000 strings against brute force; size under 5% of the text."),
    ("Known fields", "Role, tool name, exit status, repo, model, user, time, parent call. JSON keys repeat in every event.", "Take them out of the text into columns; answer &quot;tool = Bash&quot; from a "
     "bitmap instead of a string search.", "Bytes and number of values per field on the 17 sources."),
    ("History is sent again on every turn", "When the log is of raw API requests, each turn repeats all earlier turns, so size grows with the square of the turns.", "Store only the new part of "
     "each turn and point to the rest.", "In our corpus 95% of the bytes are in events that are not exact copies, so this matters for raw API logs only; measure it there."),
    ("Repeated text", "System prompts, file contents, tool output.", "Already used: the BWT is stored as runs (a third of its former size), and frequent strings are answered from the "
     "common-string tree.", "Distinct chunks of about 140, 450 and 900 bytes hold 57%, 68% and 78% of the bytes: not enough repetition to index only distinct text first."),
    ("Paths, hashes and ids", "Short strings with few matches, the slowest kind for the current index.", "A word index (Sec. 4) and, per segment, a small filter of the ids it holds, "
     "so that a search for one id skips the other segments.", "Latency by class and number of matches (Sec. 4)."),
    ("Arrival in time order, no edits", "New data is searched most.", "Segments follow time; retention drops whole segments; the newest data stays in RAM.", "Share of searches answered by the newest 10% of segments."),
    ("Agents are the users", "They send many searches at once, repeat them, and search for things that do not exist.", "A batch call; a cache of recent answers; a fast &quot;not present&quot;.", "Replay the searches found in the logs."),
]

NEW = [  # queries turbopuffer has no operator for
    ("First and last time seen", "when did this error start?", "lowest and highest document number stored per tree node; rare strings from their positions", "microseconds", "2"),
    ("What usually follows", "the most common endings of &quot;ModuleNotFoundError: No module named&quot;", "children of a tree node with their counts; needs the row range of each node", "0.1-1 ms", "2"),
    ("Strings that mark failure", "text more common in failed than in passed sessions", "session counts per label in every tree node, then a scan of the nodes", "seconds, offline", "4"),
    ("Order of steps", "Read, then Edit, then a failing Bash within 5 turns", "a second small text index over the sequence of tool names and results of each session", "under 1 ms", "4"),
    ("The call behind a result", "the command that produced this output", "parent call id as a column", "microseconds after the search", "1"),
    ("Seen before?", "longest earlier copy of a new tool output", "anchors of the output looked up, matches extended in the text", "0.1-1 ms", "2"),
    ("One hit per session", "distinct sessions, newest first", "documents ordered by session; skip to the next session", "as newest first", "1"),
]

LIMITS = [
    ("Common-string tree, anchor positions", "36-bit text positions; fewer than 2^32 anchors", "about 64 GB of text per segment", "keep segments at 8 to 16 GB; the limits then never matter"),
    ("Build memory", "about 10 bytes of RAM per byte of text (measured: 467 GB for 46 GB)", "one 50 GB segment per 512 GB node", "segments of 8 to 16 GB need 80 to 160 GB each, and several build at once"),
    ("RAM for the whole index", "{size} x the text", "1 TB of logs: {ram1} TB of RAM, 3 nodes; 10 TB: {ram10} TB", "from 10 TB on, only the newest part in RAM"),
    ("Search of every segment", "about {seg} &micro;s per segment on one thread", "64 segments of 16 GB: {fan} ms of work per query", "skip segments: time, fields, and a filter per segment; the rest in parallel"),
    ("Merging", "two FM-indexes cannot be merged cheaply", "a merge costs a rebuild", "build each segment once at its final size; never merge"),
    ("Small data sets", "the 3-byte table takes 270 MB per segment whatever its size", "thousands of small namespaces", "no index under about 100 MB: scan"),
]

SCALE = [
    ("Segments of 16 GB", "3", "64", "640", "6,400"),
    ("In RAM", "all", "all ({ram1} TB, 3 nodes)", "newest 10%, filters, fields", "filters, fields, newest 1%"),
    ("On NVMe", "&ndash;", "copy", "the rest", "about the last month"),
    ("On object storage", "copy", "copy", "copy", "the rest, with a coarser index (which 64 KB block holds which piece)"),
    ("Rare string, time range or id known", "10-20 &micro;s", "10-50 &micro;s", "0.05-3 ms", "3-250 ms"),
    ("Rare string, anywhere", "15-40 &micro;s", "0.1-0.3 ms", "1-30 ms", "0.03-3 s"),
    ("String that does not occur", "5-20 &micro;s", "0.05-0.3 ms", "0.5-10 ms with filters", "10-500 ms with filters"),
    ("Common string, newest 10", "10-50 &micro;s", "10-50 &micro;s", "10-50 &micro;s", "10-50 &micro;s"),
    ("Common string, exact count", "2-10 &micro;s", "50-200 &micro;s", "0.5-2 ms (counts kept in RAM)", "5-50 ms (counts kept per segment)"),
    ("Build, one node at 122 MB/s", "7 min", "2.3 h", "23 h (10 nodes: 2.3 h)", "10 days (100 nodes: 2.3 h)"),
]

SHORT = [
    ("Events stored with common strings", "every node of the common-string tree (256 matches or more) holds the number of events and sessions of its string and its newest 10 events", "every search for a common string, of any length",
     "measured: median of the searches of agents from 30 ms (unanswered ones counted as slowest) to 2.4 &micro;s; +0.22x", "&ndash;", "done"),
("More than ten results", "the newest event of every 64 index entries is stored, so only entries that can hold a newer event are opened; in turns with reading back through the newest text", "the second page of results", "measured, newest 100 of a common string: median {p1} on one thread, {p16} on 16; slowest 1% {p99} on 16; +0.06x", "&ndash;", "done"),
    ("Word index", "for each distinct word the list of events that hold it. {oneword} of the pieces agents search for are one whole word", "ranking, sets of words, typo tolerance; no longer needed for plain searches",
     "lists {lists}x and dictionary {dic}x the text, measured on {wgb} GB", "4", "with ranking"),
    ("Several words, or words with punctuation", "take the shortest lists, intersect, compare the text of the events left", "{several} of the pieces have several words", "2-50 &micro;s (guess)", "2", "with the word index"),
    ("Parts of an alternation together", "their searches advance in turn, so waits for memory overlap", "{alt} of real searches", "1.3x measured on one thread for separate queries; 2x hoped for", "1", "second"),
    ("Backward search that starts after the frequent part", "store the row range of frequent strings, found by their ending (today's tree finds them by their beginning), and pay one step per byte only for the rare rest", "pieces that cut through words",
     "perhaps 4 to 14 &micro;s down to 2 to 6 (guess); needs a second key per tree node", "3", "third"),
    ("Lower threshold of the short-string table", "ranges for strings of 4 to 8 bytes from 16 matches instead of 4,096", "the first 8 bytes of rare strings", "saves 1 to 3 steps; about 0.05x", "0.5", "cheap test"),
    ("Anchor table for short strings", "8-byte strings in windows of 4", "strings of 11 bytes or more", "2.8x the text: larger than the text itself", "&ndash;", "rejected"),
]

EXP = [
    ("1", "Events instead of counts", "Finding the events costs far more than the count", "Done: 180 times the count before, now {evs} (median of plain searches of agents). Left: fetching text and fields", "met; events are now stored with common strings", "done"),
    ("2", "Results 11 and on", "The next page of a common string costs under 1 ms", "Done: newest event stored for every 64 entries, and reading back through the text, in turns with growing budgets", "newest 100: median {p1} on one thread; slowest 1% {p99} on 16. Good enough for now", "done"),
    ("3", "Alternations together, and the start after the frequent part", "Short strings under 6 &micro;s; three alternatives for 1.5x the time of one", "count_batch on the 807 real alternations; tree keyed by endings on a small index", "either goal missed: keep the current search", "3"),
    ("4", "RAM for a quarter of the index", "Median under 1 ms, p99 under 10 ms with the rest on NVMe", "Memory limit on the six segments, searches skewed to new data", "missed: page-sized blocks and parallel reads before any work at 10 TB", "2"),
    ("5", "Word index", "Ranking and sets of words in 1 to 10 ms; under 0.15x the text at full size", "Lists and dictionary on one 8 GB segment against tantivy", "at least as fast as tantivy at the same size: build; else use tantivy", "4"),
    ("6", "Typed text against stored text", "One in ten searches with a quote or line break misses because of escaping", "200 strings, as typed and as stored", "over 5% misses: index decoded strings", "1"),
    ("7", "Many segments", "The dictionary of words tells which segments can hold a word, so an id skips nearly all of them", "The same 50 GB as 96 segments", "10x fewer segments searched for ids and paths", "3"),
    ("8", "Filter and substring", "The exact count is enough to choose the plan", "Bitmaps on source and session, both plans timed", "within 2x of the better plan in 95% of cases", "4"),
    ("9", "Regular expressions", "Nine in ten have a literal that leaves few events", "The 1,041 real expressions, literals taken out, RE2 on the events left", "median under 1 ms", "4"),
    ("10", "Newest data", "Words and anchors of the newest 256 MB can be kept in memory as data arrives", "Prototype at 50 MB/s", "p99 of the added time under 1 ms", "4"),
    ("11", "Compressed text for old segments", "Coded text is 3x smaller and 37% slower: right for segments that would otherwise leave RAM", "Experiment 4 with coded text in the older segments", "faster than raw text on NVMe: use it by age", "1"),
    ("12", "Is the anchor table worth 0.44x?", "It serves 0.4% of the real searches, but makes long pasted strings 1.6x faster", "Share of long strings once people search logs with the tool", "under 1%: remove it or thin it out", "0.5"),
]

DONE = [
    ("Runs instead of a plain BWT", "index 3.15x to 2.07x the text", "no measurable slowdown", "kept"),
    ("Anchor table for 47+ bytes", "13 to 8.5 &micro;s mean on our benchmark, +0.19x", "serves 0.4% of real searches", "kept for now; must be extended to short strings or shrunk"),
    ("Common-string tree", "common strings from 110 to 2 &micro;s", "0.11x", "kept"),
    ("Events, sessions and newest 10 in the tree", "newest events of agents&rsquo; searches from 30 ms to 2.4 &micro;s", "0.22x, 6 min of fit time (3 with six segments)", "kept"),
    ("Faster lookups of rare strings", "slowest 1% of agents&rsquo; searches from 0.9 to 0.2 ms; positions every 16 bytes, next to the data read anyway, neighbors followed together", "0.16x", "kept"),
    ("Newest event of every 64 entries", "newest 100 events of a common string, slowest 1% on one thread: from 1.3 s to 28 ms", "0.06x", "kept"),
    ("Parallel segments", "fit 19.5 to 6.8 min", "one thread per segment and query", "kept"),
    ("Text as codes of a 65,536-string dictionary with pointers to earlier copies", "text 3.0x smaller", "37% slower counts", "not used in RAM; candidate for old segments"),
    ("Smaller tree (from 1,024 matches)", "-4 GB", "10% slower", "dropped"),
    ("Long candidate lists (8,192)", "few more queries answered", "30% slower", "dropped"),
    ("Chunked search of long strings", "&ndash;", "slower in RAM and cold", "dropped"),
    ("Batches of queries per thread", "1.3x on one thread, 1.1x on 64", "&ndash;", "kept as an option"),
]

OPEN = [
    "Common strings store their newest 10 events. How should results 11 and on be found: a structure over the rows, longer lists for the most common strings, or a word index?",
    "Should the anchor table (22 GB, 0.4% of real searches, but 1.6x faster on long strings) stay, be thinned out, or go?",
    "What should the default count be: occurrences, events or sessions? They differ most when history is sent again.",
    "Is 8 to 16 GB the right segment size, given that every segment costs a lookup and small ones build and drop easily?",
    "At 10 TB, is compressed text in RAM better than raw text on NVMe?",
    "Which turbopuffer query types would users of agent logs miss first if we left them out? Vectors and typo tolerance are our guess for the last places.",
    "Our real searches come from agents working on code. What do people and agents type when the target is a log?",
]


def render():
    now = datetime.now(ET).strftime("%Y-%m-%d %H:%M")
    k, g, gb, kd = kinds(), jl("greps.json"), jl("greps_bench_ev.json") or jl("greps_bench.json"), jl("kinds.json")
    rep, c = jl("report_f3_1.json") or jl("report_f2_1.json") or jl("report_f1_1.json") or jl("report_ht.json"), jl("corpus.json")
    size = rep["index_bytes"] / c["bytes"]
    mean = sum(r["s"] for r in rep["rows"]) / len(rep["rows"])
    sh = g["share"]
    pc = lambda x: f"{x * 100:.0f}%" if x >= .01 else f"{x * 100:.1f}%"
    seg = jl("tune/seg_t1.json")
    segus = sum(r["s"] for r in seg["rows"]) / len(seg["rows"]) / 6 * 1e6
    fill = dict(size=f"{size:.2f}", ram1=f"{size:.1f}", ram10=f"{size * 10:.0f}", seg=f"{segus:.0f}", fan=f"{segus * 64 / 1e3:.1f}")
    greps = ""
    grepres = "being measured"
    if gb:
        rows = []
        for name, sel in (("plain strings", lambda r: r["cls"] == "plain"), ("alternatives (all parts, one after another)", lambda r: r["cls"] == "alternatives")):
            v = [r for r in gb if sel(r)]
            ev = [r for r in v if r["events"] >= 0]
            rows.append((name, f"{len(v):,}", f"{q50([r['len'] for r in v])}", f"{sum(r['count'] == 0 for r in v) / len(v) * 100:.0f}%", us(q50([r["s"] for r in v])), us(q50([r["s"] for r in v], .99)),
                         us(q50([r["events_s"] for r in ev])), us(q50([r["events_s"] for r in ev], .99)), us(q50([r["icount_s"] for r in v])), us(q50([r["icount_s"] for r in v], .99))))
        v = [r["s"] for r in gb]
        grepres = f"median {us(q50(v))}, p99 {us(q50(v, .99))}; our benchmark: median {us(q50([r['s'] for r in rep['rows']]))}"
        greps = table("tab-2", f"<b>Table 2.</b> {len(gb):,} searches of agents replayed on {c['bytes'] / 1e9:.0f} GB of agent logs (one thread, index in RAM; expressions with wildcards left out). "
                      "Events: distinct matching events and the newest 10, for strings with at most 100,000 matches.",
                      ["searches", "number", "median bytes", "no match", "count, median", "count, p99", "events, median", "events, p99", "ignoring case, median", "p99"], rows)
    grid = ""
    if kd:
        bins = [(0, 0, "0"), (1, 1, "1"), (2, 255, "2-255"), (256, 100000, "256-100,000"), (100001, 1e15, "more")]
        cls = [("strings of 5-20 bytes", lambda r: r["cls"] == "span" and r["len"] <= 20), ("strings of 50+ bytes", lambda r: r["cls"] == "span" and r["len"] > 46), ("identifiers", lambda r: r["cls"] == "ident"),
               ("paths", lambda r: r["cls"] == "path"), ("error lines", lambda r: r["cls"] == "error")]
        rows = []
        for n, f in cls:
            row = [n]
            for a, b, _ in bins:
                v = [r["count_s"] for r in kd if f(r) and a <= r["count"] <= b]
                row.append(f"{us(q50(v))} <span class=dd>/ {us(q50(v, .99))} ({len(v)})</span>" if len(v) >= 5 else "&ndash;")
            rows.append(tuple(row))
        grid = table("tab-4", "<b>Table 4.</b> Time of one exact count by kind of string and number of matches: median / p99 (queries). Same index; cells with fewer than 5 queries are left out.",
                     ["kind"] + [f"{b[2]} matches" for b in bins], rows)
    qt = table("tab-1", "<b>Table 1.</b> Query types of turbopuffer (operator names from its docs, December 2026) and how each would work here, most useful for agent logs first. Times are "
               "for an index in RAM and are guesses unless marked as measured (one thread).", ["query", "example on agent logs", "today", "how it would work here", "50 GB", "1 TB", "days", "main risk"],
               [(f"{a}<div class=op>{b}</div>", ex, st, how, l50.format(**k), l1, d, risk) for a, b, ex, st, out, how, l50, l1, d, risk in QUERIES])
    bs, st = jl("base/fsx_f3_1.json"), jl("base/sets.json")
    evs = us(q50([x["events_s"] for x, y in zip(bs["rows"], st) if y == "agent searches"])) if bs else "&ndash;"
    summary = (f"The goal is one search engine for agent logs that answers what turbopuffer answers, with exact search of any string as its strength and speed first. Today fsx counts any string in "
               f"{c['bytes'] / 1e9:.0f} GB of agent logs in {mean * 1e6:.0f} &micro;s on average ({size:.1f}x the text, CPU only), and finds and shows matching events, but little else: no filters, no regular expressions, no ranking, no writes. "
               f"Three findings set the plan. (1) {g['patterns']:,} searches that agents ran inside these logs have a median length of {g['median_length']} bytes, {pc(sh['alternation'])} are alternatives (a|b|c), and only "
               f"{pc(sh['literal >= 47'])} have a piece of 47 bytes or more, the length our newest table needs; {pc(jl('words.json')['pieces']['one whole word'])} of the pieces are one whole word. So the work moved to short strings and to answers: the newest matching events of those searches now take {evs} (median), from 30 ms (<a href=\"#sec-4\">Sec. 4</a>). "
               f"(2) The design holds to about 1 TB in RAM, needs older data on NVMe at 10 TB, and needs a coarser index on object storage at 100 TB (<a href=\"#sec-5\">Sec. 5</a>). (3) Most of turbopuffer's query types are "
               f"standard parts next to an index that makes exact counts almost free, which also tells a planner what to do first (<a href=\"#tab-1\">Table 1</a>). This plan was reviewed by a Fable agent; "
               f"questions for the next reviewer are in <a href=\"#sec-8\">Sec. 8</a>. Generated {now} ET.")
    cls, w = pc(sh["class or \\w"]), jl("words.json")
    fill.update(oneword=pc(w["pieces"]["one whole word"]), several=pc(w["pieces"]["several words"]), lists=f"{w['list_bytes_per_text_byte']:.2f}", dic=f"{w['dictionary_bytes_per_text_byte']:.2f}", wgb=f"{w['sample_gb']:.0f}", alt=pc(sh["alternation"]))
    pl = [r for r in gb or [] if r["cls"] == "plain"]
    fill.update(evs=evs)
    pg = jl("pages3/pages.json")
    fill.update(p1=us(q50([r["k100_t1"] for r in pg])), p16=us(q50([r["k100_t16"] for r in pg])), p99=us(q50([r["k100_t16"] for r in pg], .99)))
    F = lambda rows: [tuple(x.format(**fill, grepres=grepres) if "{" in x else x for x in r) for r in rows]
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Plan: search for agent logs</title><link rel=stylesheet href="../../compress/reports/theme.css">
<style>table.plan td{{white-space:normal;vertical-align:top;font-size:.8rem}} table.plan td:first-child{{font-weight:600;min-width:120px}} td.l,th.l{{text-align:left}} .dd{{font-size:.68rem;color:var(--text-2)}} pre{{white-space:pre-wrap}}
.op{{font-weight:400;font-size:.7rem;color:var(--text-2);margin-top:3px;overflow-wrap:anywhere}} #tab-1 td:nth-child(1){{width:19%}} #tab-1 td:nth-child(2){{width:14%}} #tab-1 td:nth-child(4){{width:27%}} #tab-1 td:nth-child(8){{width:17%}} #tab-1{{width:100%}}</style>
<script>function openTo(h){{const el=h&&document.getElementById(h.slice(1));if(!el)return;for(let d=el.closest("details");d;d=d.parentElement.closest("details"))d.open=true;el.scrollIntoView();}}
addEventListener("hashchange",()=>openTo(location.hash));addEventListener("DOMContentLoaded",()=>openTo(location.hash));</script></head><body>
<nav class=topnav><a href="../../compress/reports/index.html">&larr; All reports</a></nav>
<h1>00. Plan: search for agent logs</h1>
<p class=box><b>Summary.</b> {summary}</p>
<ul class=lead>
<li><b>Rules:</b> one index, not two; query speed first, size second; CPU only; every version reports size, fit time and search time (<a href="01_infinigram_mini_fsx.html">report 01</a>).</li>
<li><b>Data:</b> {c['bytes'] / 1e9:.1f} GB of logs from {len(c['per_source'])} agent sources, {c['docs'] / 1e6:.0f} million events in {c['sessions']:,} sessions.</li>
<li><b>Contents:</b> query types (<a href="#sec-1">Sec. 1</a>), what agents search for and how logs are built (<a href="#sec-2">Sec. 2</a>), design (<a href="#sec-3">Sec. 3</a>), short strings (<a href="#sec-4">Sec. 4</a>), scale (<a href="#sec-5">Sec. 5</a>), experiments (<a href="#sec-6">Sec. 6</a>), what we may have tuned too narrowly (<a href="#sec-7">Sec. 7</a>), open questions (<a href="#sec-8">Sec. 8</a>).</li>
</ul>

<h2 id=sec-1>1. Queries to support</h2>
<p>turbopuffer answers filters, regular expressions and globs from an index of three-letter pieces and checks the candidates; its docs call a search for *term* in the middle of a value its most expensive kind. That is
what an agent does with every grep, and what fsx is built for. The rest of <a href="#tab-1">Table 1</a> is work to do.</p>
<div class=wide>{qt}</div>
<p>Four uses of what we have are easy to miss. An exact count costs microseconds, so a planner knows the size of each part of a query before it starts. Phrases can be checked in the text, so a word index needs no word
positions, usually its largest part. The matches of a string are a contiguous range of rows, so a random sample of them is cheap and gives group counts with an error bar. And event counts stored for frequent strings are
the document frequencies that relevance ranking needs.</p>
{table("tab-7", "<b>Table 7.</b> Questions about agent logs that turbopuffer has no operator for. Times and days are guesses.", ["query", "example", "how", "time on 50 GB", "days"], NEW)}

<h2 id=sec-2>2. The target: agent logs</h2>
<h3 id=sec-2-1>2.1 What agents search for</h3>
<p>The logs hold the searches that agents ran themselves (grep, rg and search tools): {g['patterns']:,} in a 12 GB sample. The median pattern has {g['median_length']} bytes; {pc(sh['plain string'])} are plain strings, {pc(sh['alternation'])}
are alternatives, {pc(sh['has .*'])} contain .*, {cls} a character class, and {pc(sh['ignore case'])} ask to ignore case. Every alternative has a literal piece of at least 4 bytes in {pc(sh['literal >= 4'])} of them, at least 12 bytes in
{pc(sh['literal >= 12'])} and at least 47 bytes in {pc(sh['literal >= 47'])}. They search mostly source files, so they are a guide to how people and agents type, not to what they would ask of a log.</p>
{greps}
<h3 id=sec-2-2>2.2 How agent logs are built, and what to do with it</h3>
<div class=wide>{table("tab-3", "<b>Table 3.</b> Properties of agent logs, the idea each suggests, and the evidence or the test.", ["property", "consequence", "idea", "evidence or test"], LOGS)}</div>

<h2 id=sec-3>3. Design</h2>
<figure id=fig-1>{arch_svg()}<figcaption><b>Fig. 1.</b> Parts of the system. Only the segment builder and the text search inside the query nodes exist today. <span class=sub>Hover a box for details.</span></figcaption></figure>
<ul>
<li><b>Unit of search and answer:</b> a document is one event; its session, turn, role, tool, time and user are fields. Counts name their unit: occurrences, events or sessions.</li>
<li><b>Segments:</b> 8 to 16 GB of text, in time order, built once and never merged, dropped whole when they expire. They hold the text, its indexes, the fields as columns, and stored counts.</li>
<li><b>Planner:</b> (1) skip segments by time, fields and their filters; (2) take exact counts of the literals; (3) start from the rarest condition; (4) check the rest on those events only; (5) stop at the k newest or best.</li>
<li><b>Newest data:</b> a log on object storage makes writes durable; the last few hundred MB are searched through a table in memory that only needs insertions, so a query sees them without a scan.</li>
<li><b>Deletes:</b> a deleted event is indexed again in a small index of deletions and its counts are subtracted, which keeps counts exact; a deletion for privacy rebuilds the segment.</li>
<li><b>Language:</b> the C++ core stays, since its time is spent waiting for memory; the server, columns, ranking and object storage use Rust libraries (tantivy, arrow, object_store), with Python bindings.</li>
<li><b>Meaning:</b> vectors for sessions and distinct messages only, as a later step. The earlier idea of walking a graph of n-grams from the words of the query stays an experiment: it needs the word index first.</li>
</ul>

<h2 id=sec-4>4. Next: short strings and alternatives</h2>
<p>A person or agent who searches wants the newest matching events, not a number. The matches of a string in an FM-index are sorted by what follows the string, not by time, so all of them had to be located. Storing the
answer with every common string removed that: report 01 compares it with a trigram index, a word index, a suffix array and grep. Strings of 47 bytes or more use the anchor table, and strings with 256 matches or more the tree. What is left, 9 to 46 bytes with few matches, is searched one byte at a time (<a href="#tab-4">Table 4</a>), and it is the most common real search.</p>
{grid}
<div class=wide>{table("tab-5", "<b>Table 5.</b> Ideas for short strings and alternatives. Gains are guesses unless marked as measured.", ["idea", "how", "helps", "gain and cost", "days", "order"], F(SHORT))}</div>

<h2 id=sec-5>5. Scale</h2>
<p>The microseconds of report 01 come from random reads into an index that is fully in RAM, on one node. <a href="#tab-6">Table 6</a> lists what stops that from growing, and <a href="#tab-8">Table 8</a> a layout per size. The largest risk is not the
FM-index but the raw text and the anchor table, two thirds of the index: they have no compressed form that is as fast, and no layout for NVMe yet.</p>
{table("tab-6", "<b>Table 6.</b> What limits growth. Measured on agent logs unless stated.", ["part", "cost or limit", "where it bites", "answer"], F(LIMITS))}
{table("tab-8", "<b>Table 8.</b> Layout and expected times by amount of logs (guesses, except for the build rate, measured with six segments).", ["", "50 GB", "1 TB", "10 TB", "100 TB"], F(SCALE))}
<p>An exact count over everything has to ask every segment that may hold the string, so it can be spread over threads and nodes or answered from stored counts, but not skipped. The newest ten matches stop at the first segments. Strings that do
not occur are the worst case for a search and common for agents, which look for names that do not exist; the filter per segment is there for them.</p>

<h2 id=sec-6>6. Experiments</h2>
<div class=wide>{table("tab-9", "<b>Table 9.</b> Experiments in order. Each has a test that can stop it early.", ["no.", "experiment", "we expect", "cheapest test", "decision", "days"], F(EXP))}</div>
<p>Phases: first the short strings and event answers on one node (1 to 5), then many segments and older data on NVMe (6, 7, 12), then fields, regular expressions and the newest data (8 to 11), and last ranking, aggregations over fields, namespaces, and vectors.</p>

<h2 id=sec-7>7. What we may have tuned too narrowly</h2>
<ul>
<li><b>Random strings of 5 to 1,000 bytes.</b> They always exist, match the stored bytes exactly, and are long. Real searches are short, often have no match, and are typed without escapes.</li>
<li><b>One corpus.</b> Thresholds (256 matches, 24 bytes, 1,024 entries) were chosen on one 50 GB mix of 17 sources. One user's logs repeat more; web text repeats less.</li>
<li><b>One query at a time, warm, nothing else running.</b> No measurements yet during a build, under load, or with part of the index on disk.</li>
<li><b>Counts.</b> An answer needs events, their text and their fields, and those cost more than the count.</li>
</ul>
<p>The benchmark from now on: kind of string by number of matches by operation (count, events, newest 10 with text) by state (RAM, NVMe, during a build), at 1, 6 and 96 segments, with the real searches as a separate row.</p>

<h2 id=sec-8>8. Open questions for review</h2>
<ol>{"".join(f"<li>{x}</li>" for x in OPEN)}</ol>

<details id=sec-done><summary>Ideas already tried and what came of them</summary>
{table("tab-10", "<b>Table 10.</b> Results on 50 GB of agent logs, compared on one node (report 01).", ["idea", "gain", "cost", "decision"], DONE)}
</details>
<details id=sec-cost><summary>Computational cost</summary><p>The plan reuses the runs of report 01, which lists its Slurm jobs. The two measurements made for it (<a href="#tab-2">Table 2</a>, <a href="#tab-4">Table 4</a>) took under 0.2 node-hours, CPU only.</p></details>
<details id=sec-repro><summary>Reproducibility</summary>
<pre>{E('''In ~/misc/ilogs/research/search: read turbopuffer's docs (query, filtering, fts, vector, limits, tradeoffs, write) and list every query type in query_types.py with an example on agent logs, how fsx would
answer it, expected time on 50 GB and 1 TB, days and risk. Measure what can be measured on the agent-log index: scripts/agent_greps.py (shape of the searches agents ran in the logs; aggregates only, searches stay on
/data20), scripts/bench_greps.py (those searches replayed), scripts/bench_kinds.py (count, events and newest 10, count ignoring case, by class and number of matches; --check compares with brute force). Have a second model
review scale (1, 10, 100 TB) and query coverage. Write the plan with report_00.py: queries, agent logs, design, short strings, scale, experiments with stopping rules, narrow tuning, open questions.''')}</pre></details>
</body></html>"""


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(green(number_links(renumber(render()))))
    print("wrote", OUT)
    subprocess.run([sys.executable, os.path.join(HERE, "..", "compress", "reports", "make_index.py")], check=True)


if __name__ == "__main__":
    main()
