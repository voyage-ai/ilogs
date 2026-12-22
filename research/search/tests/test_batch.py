"""count_batch against count_many and brute force on a small index: python tests/test_batch.py INDEX [n]"""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fsx", os.environ.get("FSX_BUILD", "build")))
import fsx
ix = fsx.Index(sys.argv[1], True); r = random.Random(4); ts = [ix.text_slice(s, 0, ix.shard_n(s) - 1) for s in range(ix.num_shards)]
def cut():
    t = r.choice(ts); L = r.choice([0, 1, 2, 3, 7, 8, 9, 15, 30, 46, 47, 48, 80, 200, 700, 3000, 5000]); p = r.randrange(max(1, len(t) - L)); q = t[p:p + L]
    return q[:L // 2] + b"\x07" + q[L // 2 + 1:] if L and r.random() < .15 else q
qs = [cut() for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 20000)]
a = ix.count_many(qs, 8)
for G, B in ((1, 1), (4, 64), (16, 256), (64, 100)): assert ix.count_batch(qs, 8, G, B) == a, (G, B)
def brute(q): 
    c = 0
    for t in ts:
        i = t.find(q)
        while i >= 0: c += 1; i = t.find(q, i + 1)
    return c
for q, c in list(zip(qs, a))[:60]:
    if len(q) > 2: assert brute(q) == c, (len(q), c)
print("ok", len(qs), "queries")
