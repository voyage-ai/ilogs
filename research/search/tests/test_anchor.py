"""Anchor table against brute force: long patterns cut from the text (many across 4 MB borders of the builder) and altered ones, with the heavy-string tree on
and off and with different limits. ILOGS_BUILD=... python tests/test_anchor.py INDEX [n]"""

import os, random, sys

import common  # noqa: F401 (the paths)
import ilogs_search

ix = ilogs_search.Index(sys.argv[1], True)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
r = random.Random(11)
ts = [ix.text_slice(s, 0, ix.shard_n(s) - 1) for s in range(ix.num_shards)]
bad = used = 0


def brute(q):
    c = 0
    for t in ts:
        i = t.find(q)
        while i >= 0:
            c += 1
            i = t.find(q, i + 1)
    return c


for _ in range(n):
    t = r.choice(ts)
    L = r.choice([40, 46, 47, 48, 51, 60, 80, 120, 200, 511, 513, 900])
    B = 1 << 22
    p = (
        r.randrange(1, max(2, len(t) // B + 1)) * B - r.randrange(L)
        if r.random() < 0.3 and len(t) > B + L
        else r.randrange(max(1, len(t) - L))
    )
    q = t[p : p + L]
    if r.random() < 0.2:
        q = q[: L // 2] + b"~" + q[L // 2 + 1 :]
    b = brute(q)
    for ht in (0, 1):
        for few in (0, 24, 5000):
            ilogs_search.set_param("ht", ht)
            ilogs_search.set_param("an_few", few)
            ilogs_search.last_lookup()
            c = ix.count_il(q)
            used += ilogs_search.last_lookup()[0] == 1
            if c != b:
                bad += 1
                print("WRONG", len(q), ht, few, c, b)
    ilogs_search.set_param("ht", 1)
    ilogs_search.set_param("an_few", 24)
    s = ix.snippets(q, 3, 20)
    bad += s[0] != b or len(s[1]) != min(3, b)
print(
    "ok" if not bad and used else "FAIL", n, "patterns, wrong", bad, ", answered by the anchor table", used, "of", 6 * n
)
