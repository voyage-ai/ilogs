"""Strings that are only in long repeated passages (copied files or histories, longer than the deepest node of ht.bin)
are frequent strings like any other: listed.bin and ht.bin have them, with the numbers and newest events of the text.
  python tests/test_long_repeats.py WORK"""

import json, os, random, shutil, sys

import common  # noqa: F401 (the paths)

sys.path.insert(0, os.path.join(common.HERE, "..", "ilogs_search", "builders"))
import ilogs_search
from add import build

W = sys.argv[1]
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)
r = random.Random(int(os.environ.get("SEED", 1)))
DEEPEST = 4096


def words(n):
    return "".join(r.choice("abcdefghijklmnopqrstuvwxyz ") for _ in range(n))


# (passage, events with it): around the greatest depth, far longer, and with fewer rows than a node of ht.bin has
sizes = ((DEEPEST - 1, 300), (DEEPEST, 300), (DEEPEST + 1, 300), (20000, 300), (9000, 100))
passages = [(words(n), k) for n, k in sizes]
texts = [words(r.randrange(40)) + "#" + p + "#" + words(r.randrange(40)) for p, k in passages for _ in range(k)]
# a part of a long passage that goes on in two ways, both of them long
split = words(5000)
ways = ["0" + passages[3][0], "1" + passages[4][0]] * 280
texts += [split + x + words(6000 if i % 2 else 10) for i, x in enumerate(ways)]
r.shuffle(texts)
with open(W + "/a.jsonl", "w") as f:
    for i, x in enumerate(texts):
        f.write(json.dumps(dict(id=str(i), text=x, session=str(i % 7), time=1700000000 + i)) + "\n")
build([W + "/a.jsonl"], W + "/index", 8, several=True)
indexes = [ilogs_search.Index(W + "/index", ram) for ram in (True, False)]
docs = [d.decode() for d in common.events(indexes[0])]
assert len(docs) == len(texts)
seen = [0, 0]
for p, _ in passages + [(split, 0)]:
    for n in [*range(4, 48), 48, 100, 1000, DEEPEST - 1, DEEPEST, DEEPEST + 1] * 2:
        if n > len(p):
            continue
        a = r.choice([0, len(p) - n, r.randrange(len(p) - n + 1)])
        q = p[a : a + n]
        rows, has = sum(d.count(q) for d in docs) if n > 6 else None, [i for i, d in enumerate(docs) if q in d][::-1]
        b = q.encode()
        for ix in indexes:
            lo, hi = ilogs_search.find_rows(ix, b)
            assert rows in (None, hi - lo), (n, rows, hi - lo)
            y = ix.events(b, 10**9, 15)
            assert (y[0], y[1], list(y[2])) == (hi - lo, len(has), has[:15]), (n, y[:2], hi - lo, len(has))
            if n < 48:
                x = ilogs_search.listed(ix, b)
                assert x[0] == (hi - lo >= (32 if n <= 32 else 256)), (n, hi - lo, x[:3])
                assert not x[0] or x[1:4] == (lo, hi, len(has)), (n, x)
            else:
                known = hi - lo if hi - lo >= 256 and n <= DEEPEST else -1
                assert ilogs_search.ht_count(ix, b) == known, (n, hi - lo)
            seen[n > 47] += 1
shutil.rmtree(W)
print(f"ok {seen[0]} short and {seen[1]} longer strings of long repeated passages")
