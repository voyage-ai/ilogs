"""Correctness of an fsx index against brute force on its own text.bin: counts (overlapping occurrences) for random
substrings and absent strings, every located occurrence matches the query, snippets have the needle at needle_offset and
stay inside one document, and the metadata line parses; count_fast (early verification), snippets(), count_il and count_many_il agree. Brute-force counts only for texts up to 2 GB. Usage: python tests/test_fsx.py INDEX_DIR [n_queries]"""
import json, mmap, os, random, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fsx", os.environ.get("FSX_BUILD", "build")))
import fsx  # noqa: E402


def brute(t, q):
    c, i = 0, t.find(q)
    while i >= 0:
        c += 1
        i = t.find(q, i + 1)
    return c


def main():
    d = sys.argv[1]
    nq = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    shards = sorted(os.path.join(d, x) for x in os.listdir(d) if x.startswith("shard_")) or [d]
    ix0 = fsx.Index(d, False)

    class Parts:  # text of a shard kept in prepare parts (parts.txt): slices through the index
        def __init__(self, s):
            self.s, self.n = s, ix0.shard_n(s) - 1

        def __len__(self):
            return self.n

        def __getitem__(self, sl):
            return ix0.text_slice(self.s, sl.start, sl.stop - sl.start)

    texts = [mmap.mmap(os.open(os.path.join(s, "text.bin"), os.O_RDONLY), 0, prot=mmap.PROT_READ)
             if os.path.exists(os.path.join(s, "text.bin")) else Parts(i) for i, s in enumerate(shards)]
    brute_ok = sum(len(t) for t in texts) <= 2e9  # larger sets: counts are checked against infini-gram mini instead
    if brute_ok:
        texts = [t if not isinstance(t, Parts) else t[0:len(t)] for t in texts]
    for ram in ((False,) if os.environ.get("TEST_MMAP_ONLY") else (True, False)):  # 1 TB: the index does not fit in RAM
        ix = fsx.Index(d, ram)
        rng = random.Random(1)
        for k in range(nq):
            t = rng.choice(texts)
            L = rng.choice([1, 2, 3, 5, 8, 13, 30, 100, 300, 1000])
            if k % 10 == 0:
                q = bytes(rng.randrange(256) for _ in range(L)) + b"\xfe\xfdzz"  # almost surely absent
            else:
                i = rng.randrange(len(t) - L - 1)
                q = t[i:i + L]
            got = ix.count(q)
            if brute_ok:
                want = sum(brute(x, q) for x in texts)
                assert got == want, (q, got, want)
            elif k % 10:
                assert got >= 1, q
            if hasattr(ix, "count_fast"):  # early-verification search and the snippets API
                assert ix.count_fast(q) == got, (q, ix.count_fast(q), got)
            if hasattr(ix, "count_il"):  # interleaved searches (lockstep with prefetching)
                assert ix.count_il(q) == got, (q, ix.count_il(q), got)
                assert ix.count_many_il([q, q[:1], b""], 2, 4) == [got, ix.count(q[:1]), ix.n], q
                tot, sn = ix.snippets(q, 5, 30)
                assert tot == got and len(sn) == min(5, got), (q, tot, got, len(sn))
                for doc, txt, off, meta in sn:
                    if b"\xff" not in q and b"\xfa" not in q:
                        assert txt[off:off + len(q)] == q
            segs = list(enumerate(ix.find(q)))
            if len(segs) > 16:  # many shards (1 TB: 640): locate and snippet checks in 8 random shards per query
                segs = rng.sample(segs, 8)
            for s, (lo, hi) in segs:
                for r in list(range(lo, min(hi, lo + 3))) + ([hi - 1] if hi > lo else []):
                    pos = ix.locate(s, r)
                    assert texts[s][pos:pos + len(q)] == q, (q, s, r, pos)
                    doc, txt, off, meta = ix.snippet(s, r, len(q), 40)
                    if b"\xff" not in q and b"\xfa" not in q:
                        assert txt[off:off + len(q)] == q, (q, txt, off)
                        assert b"\xff" not in txt
                    json.loads(meta)
        print("ok", "ram" if ram else "mmap", nq, "queries, n =", ix.n, "shards", ix.num_shards)


if __name__ == "__main__":
    main()
