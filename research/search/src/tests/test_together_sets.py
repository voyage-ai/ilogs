"""Several strings at once against brute force: must occur, must not, one of several, with strings of the text from 1 byte
(in most events) to 40 (in one), parts of each other among them, under filters that leave all, some or hardly any events;
the newest k and counts; one and several threads. python tests/test_together_sets.py INDEX [n]; SEED, DELETE=n, ILOGS_*"""

import bisect, collections, json, os, random, sys

H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H + "/..", H + "/../ilogs_search/builders"]
from search import Search

S = Search(sys.argv[1])
ix = S.ix
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
r = random.Random(int(os.environ.get("SEED", 7)))
docs = []
for s in range(ix.num_shards):
    docs += ix.text_slice(s, 0, ix.shard_n(s) - 1).split(b"\xff")[1:]
session = [json.loads(ix.meta_line(i))["metadata"]["session"] for i in range(len(docs))]
size = [len(d) for d in docs]
by_size = sorted(size)
gone = set(r.sample(range(len(docs)), int(os.environ.get("DELETE", 0))))
if gone:
    gone |= set(range(len(docs) - 30, len(docs)))
    S.ix = ix.without(sorted(gone))


def piece(d):
    while True:
        n = r.choice([1, 2, 3, 3, 4, 5, 6, 8, 12, 20, 40])
        i = r.randrange(max(1, len(d)))
        if q := d[i : i + n]:
            return q


def some():
    """one string, or a part of it too: every event of the long one has the short one"""
    x = piece(r.choice(docs))
    return x if r.random() < 0.8 else x[: r.randrange(1, len(x) + 1)]


def where():
    """a filter, and which events pass it"""
    x = r.random()
    if x < 0.4:
        return None, None
    if x < 0.6:
        s = r.choice(session)
        return ["session", "Eq", s], [i for i, y in enumerate(session) if y == s]
    if x < 0.8:  # a few of the longest or of the shortest, or many
        b = by_size[r.choice([3, 40, len(docs) // 50, len(docs) // 2])]
        return ["bytes", "Lte", b], [i for i, y in enumerate(size) if y <= b]
    b = by_size[-r.choice([1, 5, 60, len(docs) // 40, len(docs) // 2])]
    s = r.choice(session)
    return ["Or", [["bytes", "Gte", b], ["session", "Eq", s]]], [
        i for i in range(len(docs)) if size[i] >= b or session[i] == s
    ]


plans = collections.Counter()
found = 0
for n in range(N):
    d = r.choice(docs)
    near = r.random() < 0.6  # strings of one event, so that they are together at least there
    p = lambda: piece(d) if near else some()
    one = [p() for _ in range(r.choice([0, 1, 1, 2, 2, 2, 3, 4]))]
    any_ = [some() for _ in range(r.randrange(2, 7))] if not one or r.random() < 0.3 else []
    if any_ and r.random() < 0.3:
        any_.append(any_[0][:-1] or any_[0])
    none = [some() for _ in range(r.choice([0, 0, 1, 1, 2, 3]))]
    if one and r.random() < 0.1:
        one.append(one[0][1:] or one[0])
    f, pas = where()
    m = [
        i
        for i in (range(len(docs)) if pas is None else pas)
        if i not in gone
        and all(x in docs[i] for x in one)
        and (not any_ or any(x in docs[i] for x in any_))
        and not any(x in docs[i] for x in none)
    ]
    found += bool(m)
    k = r.choice([1, 10, 10, 40, 1000])
    for T in (1, 4):
        q = dict(any=any_, none=none, where=f, threads=T)
        a = S.raw(one, limit=k, count=False, **q)
        assert list(a["top"]) == m[::-1][:k], ("newest", n, T, k, q, one, a["plan"], len(a["top"]), len(m))
        plans["new " + a["plan"].split(";")[0]] += 1
        a = S.raw(one, limit=0, count=True, **q)
        assert a["events"] == len(m), ("count", n, T, q, one, a["plan"], a["events"], len(m))
        plans["count " + a["plan"].split(";")[0]] += 1
    a = S.raw(one, limit=k, count=True, **q)
    assert list(a["top"]) == m[::-1][:k] and a["events"] == len(m), ("both", n, q, one, a["plan"], a["events"], len(m))
print("ok", N, "searches,", found, "with events; plans", dict(plans.most_common(40)))
