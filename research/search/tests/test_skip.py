"""Expressions of the form acb[^c]*d, where a match can begin just before a byte that ends another: test_skip.py INDEX SEED N, against Python"""
import sys, os, re, random; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/.."); from search import Search
S = Search(sys.argv[1]); ix = S.ix; r = random.Random(int(sys.argv[2])); docs = [d for s in range(ix.num_shards) for d in ix.text_slice(s, 0, ix.shard_n(s) - 1).split(b"\xff")[1:]]
def word(n):
    while True:
        d = r.choice(docs)
        if len(d) < 13: continue
        p = r.randrange(len(d) - 9); q = d[p:p + n]
        if q.isalnum(): return q.decode()
ok = bad = less = 0
for i in range(int(sys.argv[3])):
    x = word(r.choice([3, 4, 5, 6])); p = f"{x}[^{x[r.randrange(1, len(x))]}]*" + word(r.choice([1, 2, 3])); R = re.compile(p.encode())
    a = S.raw(regex=p, count=True, limit=0)["events"]; b = sum(R.search(d) is not None for d in docs); ok += a == b; bad += a != b; less += a < b
print("ok", ok, "different", bad, "too few", less)
sys.exit(bad > 0)
