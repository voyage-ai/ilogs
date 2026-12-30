"""Heavy-string tree against brute force: every substring sampled from the text must get its exact count from the tree when it has
>= T occurrences (and length <= the depth cap), and "not found" (-1) otherwise; never a wrong count. Also the full count path.
  ILOGS_BUILD=... python tests/test_htree.py SHARD_DIR T [n]"""

import os, random, sys

import common  # noqa: F401 (the paths)
import ilogs_search

d, T = sys.argv[1], int(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
ix = ilogs_search.Index(d, True)
N = ix.shard_n(0) - 1
t = ix.text_slice(0, 0, N)
r = random.Random(1)


def brute(q):
    c = i = 0
    while (i := t.find(q, i)) >= 0:
        c += 1
        i += 1
    return c


heavy = missed = wrong = path = 0
for _ in range(n):
    L = r.choice([2, 3, 5, 8, 9, 12, 17, 24, 33, 47, 64, 65, 100, 128, 200, 300, 500])
    p = r.randrange(max(1, N - L))
    q = t[p : p + L]
    if r.random() < 0.2 and L > 3:
        q = q[: L // 2] + bytes([r.randrange(32, 127)]) + q[L // 2 + 1 :]
    b, c = brute(q), ilogs_search.ht_count(ix, q)
    heavy += b >= T
    missed += b >= T and c < 0
    wrong += c >= 0 and c != b
    for m in (0, 1, 2):
        ilogs_search.set_param("ht", m)
        path += ix.count_il(q) != b
    ilogs_search.set_param("ht", 1)
    s = ix.snippets(q, 1, 20)
    path += s[0] != b or (b > 0 and q not in s[1][0][1] and b"\xff" not in q)
print(
    f"{'ok' if not (missed or wrong or path) else 'FAIL'}: {n} strings, {heavy} heavy, missed {missed}, wrong {wrong}, count path wrong {path}"
)
