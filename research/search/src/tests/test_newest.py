"""The newest events and the counts of one or several strings under filters, against the same from all events of each
string and the events of each value: what the full records of counts.bin answer (query/record.hpp), and what they leave
to the other ways. In memory and on a disk, with deleted events too. DISK=0: only in memory, as an index on a disk makes
the others in the process take its ways.
  ILOGS_BUILD=... python tests/test_newest.py INDEX [n]"""

import collections, os, random, sys, tempfile

import common  # noqa: F401 (the paths)
import numpy as np
from search import Search

d, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2000
r = random.Random(int(os.environ.get("SEED", 1)))
memory, disk = [Search(d, ram=ram, new_dir=tempfile.mkdtemp()) for ram in (True, os.environ.get("DISK") == "0")]
N = memory.ix.ndocs()
FIELDS = ("tool", "role", "error", "source", "model", "session")


def mask(events):
    x = np.zeros(N, bool)
    x[np.array(events, np.int64)] = True
    return x


def everything(**q):
    return memory.raw(limit=N, threads=16, **q)["top"]


has = {}  # field -> value -> its events
for f in FIELDS:
    has[f] = {v: mask(everything(where=[f, "Eq", v])) for v in list(memory.count(by=f))[:40]}
times = sorted(t for t in memory.count(by="time", step=3600) if t)
later = {}


def leaf():
    if r.random() < 0.35 and times:
        t = r.choice(times) if r.random() < 0.5 else r.choice(times[-20:])
        op = r.choice(["Gte", "Lte"])
        if (op, t) not in later:
            later[op, t] = mask(everything(where=["time", op, t]))
        return ["time", op, t], later[op, t]
    f = r.choice([f for f in FIELDS if has[f]])
    v = r.choice(list(has[f]))
    if r.random() < 0.2:
        w = r.choice(list(has[f]))
        return [f, "In", [v, w]], has[f][v] | has[f][w]
    return [f, "Eq", v], has[f][v]


def where(deep=0):
    x = r.random()
    if deep > 1 or x < 0.5:
        return leaf()
    if x < 0.65:
        f, m = where(deep + 1)
        return ["Not", f], ~m
    v = [where(deep + 1) for _ in range(r.choice([2, 2, 3]))]
    both = x < 0.85
    masks = [m for _, m in v]
    return ["And" if both else "Or", [f for f, _ in v]], np.all(masks, axis=0) if both else np.any(masks, axis=0)


def text():
    rows = memory.ix.shard_n(0) - 1
    while True:
        m = r.choice([2, 3, 4, 5, 6, 8, 12, 20])
        q = memory.ix.text_slice(0, r.randrange(1, rows - m), m)
        if b"\xff" not in q and b"\xfa" not in q:
            try:
                return q.decode()
            except UnicodeDecodeError:
                pass


plans, sizes, wrong = collections.Counter(), collections.Counter(), 0
gone = np.zeros(N, bool)
of = {}
for i in range(n):
    if i == n * 3 // 4:  # from here on without some events
        events = r.sample(range(N), min(N // 10, 5000))
        gone = mask(events)
        for s in (memory, disk):
            s.delete(events)
    strings = [text() for _ in range(r.choice([1, 1, 1, 2]))]
    f, m = where()
    m = m & ~gone
    any_of = np.zeros(N, bool)
    for q in strings:
        any_of |= mask(memory.ix.events(q.encode(), 10**9, N)[2])
    want = np.flatnonzero(any_of & m)[::-1]
    k = r.choice([1, 10, 10, 10, 30])
    q = dict(text=strings[0]) if len(strings) == 1 else dict(any=strings)
    sizes["none" if not len(want) else "under 10" if len(want) < 10 else "more"] += 1
    for s in (memory, disk):
        a = s.raw(where=f, limit=k, threads=1, **q)
        plans[a["plan"].split("+")[0]] += 1
        c = s.raw(where=f, limit=r.choice([0, k]), count=True, threads=1, **q)
        if list(a["top"]) != want[:k].tolist() or c["events"] != len(want):
            wrong += 1
            print("wrong", i, "memory" if s is memory else "disk", f, k, a["plan"], len(want), c["events"], c["plan"])
print("wrong" if wrong else "ok", wrong, "of", n, dict(sizes), dict(plans))
sys.exit(bool(wrong))
