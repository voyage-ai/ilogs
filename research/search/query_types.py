"""Query types to support, from turbopuffer's docs (query, filtering, fts, vector, limits; read December 2026), how ilogs answers them on agent logs, and what was measured.
Read by report_00.py (all fields) and report_01.py (short table). Times come from results/agent/types/types.json (scripts/bench_types.py, full index in RAM): the newest or best 10
results on one thread, or the exact count on 16 threads ("count" keys).
Fields: name, turbopuffer operators, example on agent logs, state (yes / partly / no), rows of types.json, how, what limits it"""

import json, os

AG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "agent")
Q = [
    (
        "Exact string, newest first",
        "Glob *term*, order_by, limit",
        "every event with a commit hash, a path or an error message",
        "yes",
        [("", "text as typed", "new1")],
        "text index; the newest 10 events are stored with every string that has 256 matches or more",
        "quotes and line breaks are escaped in the logs, so up to five forms of the string are looked up",
    ),
    (
        "Filters",
        "Eq, NotEq, In, NotIn, Lt, Gt, And, Or, Not",
        "tool = Bash, last 7 days",
        "yes",
        [("", "filter only, tool = Bash", "new1")],
        "source, session, role, tool, error, model, time and size of each event in columns, with the range of values in every 4,096 events, so that most are skipped",
        "only fields that the logs name; a third of the events have a time, and most plain terminal lines have no role",
    ),
    (
        "String and filter",
        "Glob or Regex inside And",
        "this path, in Bash calls only",
        "yes",
        [("tool = Bash", "text, tool = Bash", "new1"), ("one session", "text, one session", "new1")],
        "the exact number of matches is known first: start from the rarer condition and check the other on those events",
        "a common string whose events rarely pass the filter",
    ),
    (
        "Several strings, either, or without",
        "And, Or, Not",
        "docker and build, without retry",
        "yes",
        [
            ("both", "two strings", "new1"),
            ("either", "one of several strings", "new1"),
            ("without", "text without another", "new1"),
        ],
        "the same: the rarest string first",
        "two common strings that are rarely in the same event",
    ),
    (
        "Regular expressions",
        "Regex, Glob",
        'File "[^"]+", line \\d+',
        "yes",
        [("", "regular expression as typed", "new1")],
        "the pieces that every match must hold are looked up, with the bytes that occur in place of . or [0-9]; the full expression runs on those events only",
        "expressions without a plain piece read the logs until they have 10 results",
    ),
    (
        "Exact counts and groups",
        "aggregate_by Count, group_by",
        "errors per tool, per session or per day",
        "yes",
        [("count", "text", "count16"), ("per tool", "text", "tools16")],
        "stored with common strings; otherwise every match is visited and its field read",
        "groups of a string with millions of matches",
    ),
    (
        "Ignoring case",
        "IGlob",
        "TimeoutError in any case",
        "yes",
        [("", "ignoring case", "new1")],
        "every spelling that occurs is looked up in the text index",
        "short words in common letters",
    ),
    (
        "Typos",
        "Fuzzy",
        "recieve_message",
        "yes",
        [("1 typo", "one typo", "new1"), ("2 typos", "two typos", "new1")],
        "the text index lists the misspellings that occur, and these are looked up",
        "two typos in a short string: very many misspellings occur",
    ),
    (
        "Best match for words",
        "BM25",
        "flaky database tests",
        "yes",
        [("", "ranking by 3 words", "new1")],
        "lists of events for words in 64 events or more; the text index finds the rest; groups of 4,096 events whose best possible score is too low are skipped",
        "very common words only",
    ),
    (
        "Events like this one",
        "ANN, kNN",
        "other runs that failed the same way",
        "yes",
        [("", "events like one event", "new1")],
        "the rarest words and word pairs of one or several events become a weighted search",
        "finds similar wording, not the same meaning in other words",
    ),
    (
        "Events of a kind",
        "ANN, kNN",
        "the most phishing-like Bash calls",
        "yes",
        [("", "highest classifier score", "new1"), ("tool = Bash", "highest score, tool = Bash", "new1")],
        'one byte per event and classifier, written when the logs are indexed (<a href="../../classify/index.html">ilogs classifiers</a>); usable as a filter and to rank',
        "a new classifier has to read all logs once",
    ),
    (
        "New logs",
        "upsert, strong consistency",
        "the session that is running now",
        "yes",
        [],
        "a batch becomes a small segment of the open index in about a second; segments are merged later by building them again",
        "a batch counts once its segment is built; no replicas",
    ),
    (
        "Delete, change",
        "delete, patch",
        "remove a user's session",
        "yes",
        [],
        "a list of deleted events that every search skips; stored counts are corrected by looking at the deleted events",
        "the text stays in the files until the segment is built again; slower counts from 20,000 deleted events per segment",
    ),
    (
        "Several searches in one",
        "RRF, rerank_by",
        "exact error text plus similar wording",
        "yes",
        [],
        "each search gives its best 100, and events high in several lists come first",
        "as slow as the sum of its parts",
    ),
    (
        "Many separate data sets",
        "namespaces",
        "one per user or team",
        "partly",
        [],
        "one index each, or a filter on a field",
        "thousands of small indexes in one process are untested",
    ),
]


def times(rows, us):
    """'label: median / slowest 1%' lines for the rows of types.json that exist"""
    p = os.path.join(AG, "types", "types.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    o = []
    if os.path.exists(p.replace("types.json", "types_part.json")):
        d.update(json.load(open(p.replace("types.json", "types_part.json"))))  # rows measured again later
    for label, name, key in rows:
        v = sorted(x[key] for x in d.get(name, []) if key in x)
        if v:
            o.append(
                (f"{label}: " if label else "") + f"{us(v[len(v) // 2])} / {us(v[min(len(v) - 1, int(0.99 * len(v)))])}"
            )
    return "<br>".join(o) or "&ndash;"
