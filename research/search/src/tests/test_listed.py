"""listed.bin (the frequent strings) against the text itself: rows, events, newest events; and the rows that a string which
is not listed can only be in. The same for an index on a disk, which asks it in another way.
  ILOGS_BUILD=... python tests/test_listed.py INDEX [n]
Of an index with several segments only the answers are compared; give one segment for the rest"""

import glob, os, random, sys

import common  # noqa: F401 (the paths)
import ilogs_search
import numpy as np

d, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5000
disk, memory = ilogs_search.Index(d, False), ilogs_search.Index(d, True)
N = memory.shard_n(0) - 1
one = len(glob.glob(d + "/shard_*")) < 2
r = random.Random(int(os.environ.get("SEED", 1)))
assert ilogs_search.listed(memory, b"a") and ilogs_search.listed(disk, b"a")
text = memory.text_slice(0, 0, N) if one else b""
events = np.flatnonzero(np.frombuffer(text, np.uint8) == 0xFF)  # an event starts after this byte


def brute(q, most=20000):
    """places of q in the text, or None: too many"""
    v, a = [], text.find(q)
    while a >= 0 and len(v) <= most:
        v.append(a)
        a = text.find(q, a + 1)
    return v if len(v) <= most else None


listed = few = none = 0
for _ in range(n):
    m = r.randrange(1, 48)
    p = r.randrange(max(1, N - m))
    q = memory.text_slice(0, p, m)
    if r.random() < 0.3:  # mostly strings that do not occur, or seldom
        i = r.randrange(m)
        q = q[:i] + bytes([r.choice(q) if r.random() < 0.5 else r.randrange(1, 250)]) + q[i + 1 :]
    assert tuple(disk.events(q, 10**9, 10)[:3]) == tuple(memory.events(q, 10**9, 10)[:3])
    if not one:
        continue
    x = ilogs_search.listed(disk, q)
    assert x == ilogs_search.listed(memory, q)
    if b"\xff" in q or b"\xfa" in q:
        assert x is None
        continue
    lo, hi = ilogs_search.find_rows(memory, q)
    v = brute(q)
    assert v is None or len(v) == hi - lo, (m, len(v), lo, hi)
    found, a, b, docs, top = x
    if found:
        listed += 1
        assert (a, b) == (lo, hi) and (top is not None) == (hi - lo >= 256), (m, a, b, lo, hi)
        if v is not None:
            e = np.unique(np.searchsorted(events, v))[::-1] - 1
            assert docs == len(e) and (top is None or list(top) == list(e[:10])), (m, docs, len(e))
    else:
        assert hi - lo < (32 if m <= 32 else 256), (m, hi - lo)
        assert lo == hi or a <= lo < hi <= b, (m, a, b, lo, hi)
        few += hi > lo
        none += a == b
    assert ilogs_search.find_rows(disk, q) == (lo, hi)
if one:
    assert min(listed, few, none) >= n // 100, f"hardly tested: {listed} listed, {few} with fewer rows, {none} nowhere"
    print(f"ok {listed} strings listed, {few} with fewer rows, {none} known to be nowhere")
else:
    print(f"ok {n} strings, only the answers (several segments)")
