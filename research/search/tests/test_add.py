"""Search.add and merge: batches of new logs attached to an open index while other threads search; answers against brute force. python tests/test_add.py INDEX NEW.jsonl WORK [batches]"""
import json, os, random, re, sys, threading, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/.."]
from search import Search
W = sys.argv[3]; os.makedirs(W, exist_ok=True); S = Search(sys.argv[1], new_dir=W + "/new"); r = random.Random(3); docs = []
def texts(ix, a=0):
    o = []
    for s in range(a, ix.num_shards): o += ix.text_slice(s, 0, ix.shard_n(s) - 1).split(b"\xff")[1:]
    return o
docs = texts(S.ix); new = open(sys.argv[2], "rb").read().splitlines(keepends=True); B = int(sys.argv[4]) if len(sys.argv) > 4 else 3; bad, stop, done = [], False, [0]
def check(n):
    for _ in range(n):
        d = r.choice(docs[-3000:] if r.random() < .5 else docs)
        if not d: continue
        p = r.randrange(len(d)); q = d[p:p + r.randrange(2, 30)]; m = [i for i, x in enumerate(docs) if q in x]; a = S.raw(q, limit=20, count=True)
        assert list(a["top"]) == m[::-1][:20] and a["events"] == len(m), (q, a["events"], len(m))
        b = S.rank_raw(re.findall(rb"\w\w+", d[:200])[:3] or [b"error"], limit=5); assert len(b["top"]) or not re.findall(rb"\w\w+", d[:200])
base = len(docs)
def busy():  # one string of the first index keeps being found with at least its old count
    q = docs[5][:12]; n = S.raw(q, limit=5, count=True)["events"]
    while not stop:
        if S.raw(q, limit=5, count=True)["events"] < n: bad.append(1)
        done[0] += 1
T = [threading.Thread(target=busy) for _ in range(4)]; [t.start() for t in T]
for b in range(B):
    f = f"{W}/batch{b}.jsonl"; part = new[len(new) * b // B: len(new) * (b + 1) // B]; open(f, "wb").writelines(part); t = S.add(f); docs += [x for x in (json.loads(l)["text"].encode() for l in part)]
    print(f"batch {b}: {len(part)} events, {os.path.getsize(f) / 1e6:.1f} MB, {t}", flush=True); assert len(docs) == S.ix.ndocs() and texts(S.ix) == docs; check(60)
t = S.merge(); assert texts(S.ix) == docs; check(100); print("merged", t["all"], "s, segments", S.ix.num_shards); stop = True; [t.join() for t in T]; assert not bad; print("ok,", done[0], "searches meanwhile")
