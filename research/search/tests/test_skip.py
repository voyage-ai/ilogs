"""Expressions of the form acb[^c]*d, where a match can begin just before a byte that ends another: test_skip.py INDEX SEED N, against Python"""

import sys, os, re, random

import common
from search import Search

S = Search(sys.argv[1])
ix = S.ix
r = random.Random(int(sys.argv[2]))
docs = common.events(ix)


def word(n):
    while True:
        d = r.choice(docs)
        if len(d) < 13:
            continue
        p = r.randrange(len(d) - 9)
        q = d[p : p + n]
        if q.isalnum():
            return q.decode()


ok = bad = less = 0
for i in range(int(sys.argv[3])):
    x = word(r.choice([3, 4, 5, 6]))
    p = f"{x}[^{x[r.randrange(1, len(x))]}]*" + word(r.choice([1, 2, 3]))
    R = re.compile(p.encode())
    a = S.raw(regex=p, count=True, limit=0)["events"]
    b = sum(R.search(d) is not None for d in docs)
    ok += a == b
    bad += a != b
    less += a < b
print("ok", ok, "different", bad, "too few", less)
sys.exit(bad > 0)
