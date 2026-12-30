"""Times of the audit tools on the full index, next to a plain search. Queries are invented, generic strings.

  ../on9f.sh search/eval/time_tools.py SEARCH_FOLDER OUT.json

SEARCH_FOLDER: the folder with audit.py to measure (this one, or a copy of an earlier state). A call that the folder
does not have yet is left out. Times are medians in milliseconds; "first" clears the events that Audit keeps of the
last queries, "again" does not."""

import json
import os
import random
import statistics
import sys
import time

sys.path[:0] = [sys.argv[1], sys.argv[1] + "/ilogs_search/builders"]
from audit import Audit, format  # noqa: E402
from search import Search  # noqa: E402

QUERIES = [
    "Traceback",
    "connection refused",
    "No such file or directory",
    "permission denied",
    "all tests pass",
    "git push",
    "timeout",
]
ERROR = {"where": ["error", "Eq", "error"]}
ASSISTANT = {"where": ["role", "Eq", "assistant"]}


def ms(call, repeats=7, first=None):
    """(median ms, last answer); None when this folder has no such call."""
    try:
        call()
        times = []
        for _ in range(repeats):
            if first is not None:
                first._recent.clear()
            start = time.perf_counter()
            answer = call()
            times.append((time.perf_counter() - start) * 1e3)
        return statistics.median(times), answer
    except (TypeError, AttributeError, KeyError, ValueError) as e:
        return None, str(e)[:80]


def spread(values):
    values = sorted(v for v in values if v is not None)
    return None if not values else [round(values[0], 3), round(values[len(values) // 2], 3), round(values[-1], 3)]


def main():
    start = time.perf_counter()
    search = Search(os.environ["FULL"], threads=16)
    audit = Audit(search, threads=16)
    out = {"events": search.ix.ndocs(), "open_s": round(time.perf_counter() - start, 2), "rows": {}}
    rows = out["rows"]

    def many(name, calls, sized=True, **kw):
        """one row: smallest, median and largest of the medians of several calls, and of the answers in tokens"""
        got = [ms(call, **kw) for call in calls]
        rows[name] = spread([g[0] for g in got])
        if sized:
            rows[name + " tokens"] = spread([len(format(g[1])) // 4 for g in got if g[0] is not None])
        print(name, rows[name], "tokens", rows.get(name + " tokens"), flush=True)

    many(
        "search: 10 hits with snippets",
        [lambda q=q: search.search(q, limit=10, count=True) for q in QUERIES],
        sized=False,
    )
    many(
        "search: count by session",
        [lambda q=q: search.raw(q, limit=0, count=True, by="session", typed=True) for q in QUERIES],
        sized=False,
    )
    many("find, 10 newest", [lambda q=q: audit.find(q) for q in QUERIES])
    many("find per=1", [lambda q=q: audit.find(q, per=1) for q in QUERIES])
    many("find order=time, first", [lambda q=q: audit.find(q, order="time") for q in QUERIES], first=audit)
    many("find order=time, again", [lambda q=q: audit.find(q, order="time") for q in QUERIES])
    many(
        "group by session, first",
        [lambda q=q: audit.group(q, by="session", order="first") for q in QUERIES],
        first=audit,
    )
    many("group by session, again", [lambda q=q: audit.group(q, by="session", order="first") for q in QUERIES])
    many("group by tool, again", [lambda q=q: audit.group(q, by="tool") for q in QUERIES])
    many("group by agent, again", [lambda q=q: audit.group(q, by="agent") for q in QUERIES])
    many(
        "group by session order=time, again", [lambda q=q: audit.group(q, by="session", order="time") for q in QUERIES]
    )
    many("group by kind, first", [lambda q=q: audit.group(q, by="kind") for q in QUERIES[:4]], first=audit, repeats=3)
    capture = {"regex": r"exit code (\d+)"}
    many("group by capture, again", [lambda: audit.group(capture, by="capture")], repeats=3)
    many(
        "group by capture without=, again",
        [lambda: audit.group(capture, by="capture", without={"regex": r"exit code (\d)\b"})],
        repeats=3,
    )
    near = [
        ("Traceback", ASSISTANT, dict(within=2, absent=True)),
        ({"text": "all tests pass", **ASSISTANT}, ERROR, dict(within=3, order="before")),
        ("permission denied", "sudo", dict(within=3)),
    ]
    many("near, first", [lambda a=a, b=b, kw=kw: audit.near(a, b, **kw) for a, b, kw in near], first=audit)
    many("near, again", [lambda a=a, b=b, kw=kw: audit.near(a, b, **kw) for a, b, kw in near])
    many("contrast, again", [lambda: audit.contrast({"text": "pytest", **ERROR}, "pytest")], repeats=3)

    start = time.perf_counter()
    audit.sessions()
    rows["sessions, first call"] = round((time.perf_counter() - start) * 1e3, 1)
    many(
        "sessions, again",
        [
            lambda: audit.sessions(where=["errors", "Gte", 20], order="errors"),
            lambda: audit.sessions(order="failed_repeat"),
        ],
    )
    table = audit._session_table()
    rows["sessions in the table"] = len(table["names"])
    r = random.Random(5)
    picks = r.sample(range(len(table["names"])), 300)
    firsts = [f"e{int(table['first'][i])}" for i in picks]
    for budget in (500, 1500):
        many(
            f"outline of a session, budget {budget}",
            [lambda e=e: audit.outline(e, budget=budget) for e in firsts],
            repeats=1,
        )
    events = [int(table["first"][i]) + r.randrange(int(table["events"][i])) for i in picks]
    many("read one event", [lambda e=e: audit.read(f"e{e}") for e in events], repeats=1)
    many(
        "read with 3 before and after", [lambda e=e: audit.read(f"e{e}", before=3, after=3) for e in events], repeats=1
    )
    many("read with links", [lambda e=e: audit.read(f"e{e}", links=True) for e in events], repeats=1)

    start = time.perf_counter()
    got = ms(lambda: audit.outline(), repeats=1)
    rows["outline of the whole index"] = got[0] and round(got[0], 1)
    rows["outline of the whole index tokens"] = got[0] and len(format(got[1])) // 4
    print("outline of the whole index", rows["outline of the whole index"], flush=True)
    if "run" in table:
        runs = [x for x in dict.fromkeys(table["run"].tolist()) if x][:40]
        many("outline of a run", [lambda x=x: audit.outline(where=["run", "Eq", x]) for x in runs], repeats=1)
    json.dump(out, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
