"""Search.add and merge: batches of new logs attached to an open index while other threads search; answers against brute force. python tests/test_add.py INDEX NEW.jsonl WORK [batches]"""

import json, os, random, re, sys, threading, time

H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H + "/.."]
from search import Search

W = sys.argv[3]
os.makedirs(W, exist_ok=True)
S = Search(sys.argv[1], new_dir=W + "/new")
r = random.Random(int(os.environ.get("SEED", 3)))
docs = []


def texts(ix, a=0):
    o = []
    for s in range(a, ix.num_shards):
        o += ix.text_slice(s, 0, ix.shard_n(s) - 1).split(b"\xff")[1:]
    return o


docs = texts(S.ix)
T0 = S.ix.num_shards
new = open(sys.argv[2], "rb").read().splitlines(keepends=True)
B = int(sys.argv[4]) if len(sys.argv) > 4 else 3
bad, stop, done = [], False, [0]


def check(n):
    for _ in range(n):
        d = r.choice(docs[-3000:] if r.random() < 0.5 else docs)
        if not d:
            continue
        p = r.randrange(len(d))
        q = d[p : p + r.randrange(2, 30)]
        m = [i for i, x in enumerate(docs) if q in x]
        a = S.raw(q, limit=20, count=True)
        assert list(a["top"]) == m[::-1][:20] and a["events"] == len(m), (q, a["events"], len(m))
        b = S.rank_raw(re.findall(rb"\w\w+", d[:200])[:3] or [b"error"], limit=5)
        assert len(b["top"]) or not re.findall(rb"\w\w+", d[:200])


base = len(docs)


def busy():  # one string of the first index keeps being found with at least its old count
    q = docs[5][:12]
    n = S.raw(q, limit=5, count=True)["events"]
    while not stop:
        if S.raw(q, limit=5, count=True)["events"] < n - 300:
            bad.append(1)
        done[0] += 1


T = [threading.Thread(target=busy, daemon=True) for _ in range(4)]
[t.start() for t in T]
for b in range(B):
    f = f"{W}/batch{b}.jsonl"
    part = new[len(new) * b // B : len(new) * (b + 1) // B]
    open(f, "wb").writelines(part)
    t = S.add(f)
    if b == 0:  # a helper that ended meanwhile is replaced
        from add import Helper

        assert Helper.idle
        for h in [h for free in Helper.idle.values() for h in free]:
            h.p.kill()
            h.p.wait()
    docs += [x for x in (json.loads(l)["text"].encode() for l in part)]
    print(f"batch {b}: {len(part)} events, {os.path.getsize(f) / 1e6:.1f} MB, {t}", flush=True)
    assert len(docs) == S.ix.ndocs() and texts(S.ix) == docs
    check(60)
    S.tabulate(4)  # the second time: the new segment is added to the table
    assert S.ix.tables[0][1:] == (0, S.ix.num_shards)
    check(60)
open(W + "/empty.jsonl", "w").close()
try:
    S.add(W + "/empty.jsonl")
    raise AssertionError("an empty file was added")
except ValueError as e:
    assert "no events" in str(e) and texts(S.ix) == docs
import add

most, add.MOST = add.MOST, 1000
try:
    S.add(W + "/batch0.jsonl")
    raise AssertionError("more text than fits into a segment was added")
except ValueError as e:
    assert "too much" in str(e) and texts(S.ix) == docs
add.MOST = most
gone = set(r.sample(range(len(docs)), 300))
assert S.delete(gone) == 300 and S.delete(list(gone)[:5]) == 0


def count(X, q):
    return X.raw(q, limit=0, count=True)["events"]


def gone_ok(X):
    for _ in range(60):
        d = r.choice(docs)
        q = d[: r.randrange(3, 25)]
        m = [i for i, x in enumerate(docs) if q in x and i not in gone]
        a = X.raw(q, limit=20, count=True)
        assert list(a["top"]) == m[::-1][:20] and a["events"] == len(m), q
        b = X.rank_raw(["error", "file"], limit=50)["top"]
        assert not gone & set(b)


gone_ok(S)
for last in [2, 0] if B > 2 else [0]:  # the newest two, then all
    first = base + (len(new) * (B - last) // B if last else 0)
    drop = r.random() < 0.5
    t = S.merge(last=last, drop=drop)
    if drop:  # the deleted events of the merged segments are gone, the others are left out as before
        keep = [i for i in range(len(docs)) if i < first or i not in gone]
        docs, gone = [docs[i] for i in keep], {i for i in gone if i < first}
    assert texts(S.ix) == docs and S.dead == gone and S.ix.num_shards == T0 + (B - last + 1 if last else 1)
    if last:
        gone_ok(S)
gone_ok(S)
assert not S.ix.tables  # its segments are not all there any more
S.tabulate(4)
gone_ok(S)
print("merged", t["all"], "s, segments", S.ix.num_shards)
stop = True
[t.join() for t in T]
assert not bad
Y = Search(sys.argv[1], new_dir=W + "/new")
assert Y.ix.tables == S.ix.tables and Y.ix.num_shards == S.ix.num_shards and Y.dead == gone and texts(Y.ix) == docs
gone_ok(Y)
src = json.loads(Y.ix.meta_line(5))["metadata"]["session"]
n = count(Y, docs[5][:4])
Y.delete(where=["session", "Eq", src])
assert not Y.raw(where=["session", "Eq", src])["top"]
f = [h["id"] for h in Y.fuse(("search", "error", {}), ("rank", "error file", {}), limit=20)["hits"]]
assert len(f) == len(set(f)) == 20
print(
    "ok, deleted, merged, dropped" if drop else "ok, deleted, merged, kept",
    "opened again;",
    done[0],
    "searches meanwhile",
)
