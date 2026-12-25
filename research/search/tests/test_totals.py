"""Counts from tables over groups of segments (ilogs_totals, python/totals.hpp) against brute force: one string or none,
filters, numbers per value and per day, deleted events, segments without a table, a table that later segments were added
to. python tests/test_totals.py INDEX WORK SEGMENTS [n]: SEGMENTS, a comma list: how many segments, from the oldest, the
first table covers, then how many more are added to it (0: none)"""

import os, subprocess, sys

H = os.path.dirname(os.path.abspath(__file__))
a = open(H + "/test_query.py").read()
WORK, (first, more) = sys.argv[2], map(int, sys.argv[3].split(","))
sys.argv[2:] = sys.argv[4:]
exec(a[: a.index("for n in range(N):")])

BIN = f"{H}/../ilogs_search/{os.environ.get('ILOGS_BIN', 'build')}/ilogs_totals"
os.makedirs(WORK, exist_ok=True)
T = f"{WORK}/totals_{os.getpid()}"
env = dict(os.environ, TOTALS_ROWS=os.environ.get("TOTALS_ROWS", "256"))
dirs = S.ix.dirs
subprocess.run([BIN, T, "8", *dirs[:first]], check=True, env=env, stdout=subprocess.DEVNULL)
if more:
    subprocess.run([BIN, T + "b", "8", "--add", T, *dirs[first : first + more]], check=True, stdout=subprocess.DEVNULL)
    os.replace(T + "b", T)
plain = S.ix
S.ix = S.ix.with_tables([T])
assert [x[1:] for x in S.ix.tables] == [(0, first + more)], S.ix.tables
if GONE:  # the same tables after events are deleted, in either order
    S.ix = r.choice([S.ix, plain.with_tables([T]).without(sorted(GONE))])
DAY = 86400


def when():  # a range of times, mostly whole days
    u, v = sorted(r.choice(F)["time"] for _ in range(2))
    if r.random() < 0.8:
        u, v = u // DAY * DAY, v // DAY * DAY + DAY
    return ["And", [["time", "Gte", u], ["time", "Lt", v]]] if r.random() < 0.7 else ["time", "Gte", u]


for n in range(N):
    q = min((cut(1, 12) for _ in range(3)), key=lambda q: -sum(q in d for d in docs[::97]))
    x = r.random()
    kw = {}
    if x < 0.1:
        one, m = [], range(len(docs))
    elif x < 0.2:
        q = q.decode("utf-8", "ignore").encode() or b"e"  # an expression is text
        esc = b"".join(b"\\" + bytes([c]) if chr(c) in r"\.^$*+?{}[]()|" else bytes([c]) for c in q)
        kw["regex"], one, m = esc, [], [i for i, d in enumerate(docs) if q in d]
    elif x < 0.3:
        one, m = [], [i for i, d in enumerate(docs) if q in d]
        kw["any"] = [q, q + cut(1, 4)]
    else:
        one, m = [q], [i for i, d in enumerate(docs) if q in d]
    f = r.choice([None, None, filt(), when(), leaf()])
    by, step = r.choice(
        [("", 1)] * 3
        + [(k, 1) for k in ("tool", "role", "error", "model", "source", "session")]
        + [("time", DAY), ("time", 7 * DAY), ("time", 3600)]
    )
    m = [i for i in m if i not in GONE and (f is None or ev(f, F[i]))]
    k = r.choice([0, 0, 0, 5])
    a = S.raw(one, limit=k, count=True, where=f, by=by, step=step, threads=r.choice([1, 4]), **kw)
    assert a["events"] == len(m), ("count", n, one, kw, f, by, a["plan"], a["events"], len(m))
    assert list(a["top"]) == m[::-1][:k], ("newest", n, one, kw, f, a["plan"])
    if by:
        g = collections.Counter(F[i]["time"] // step * step if by == "time" else F[i][by] for i in m)
        assert a["groups"] == dict(g), ("groups", n, one, kw, f, by, a["plan"], a["groups"], dict(g))
    plans["table" if "table" in a["plan"] else "segments"] += 1
    hits += bool(m)
os.remove(T)
print("ok", N, "queries,", hits, "with matches; answered by", dict(plans))
