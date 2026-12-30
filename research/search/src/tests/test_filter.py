"""One typo, and ignoring case, against brute force, for strings of 6 to 60 bytes cut from the events and changed. Small
indexes have no typos.bin: write it first (ilogs_typos INDEX/shard_NNN THREADS), else only the old way is tested.
SEED, ILOGS_TYPO_WAY=1 (the old way). python tests/test_filter.py INDEX [searches of each kind]"""

import glob, os, random, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from search import Search

S = Search(sys.argv[1])
N = int(sys.argv[2]) if len(sys.argv) > 2 else 300
assert glob.glob(sys.argv[1] + "/shard_*/typos.bin"), "no typos.bin"
docs = []
for s in range(S.ix.num_shards):
    docs += S.ix.text_slice(s, 0, S.ix.shard_n(s) - 1).split(b"\xff")[1:]
low = [d.lower() for d in docs]
r = random.Random(int(os.environ.get("SEED", 1)))


def cut(lo, hi):
    while True:
        d, n = r.choice(docs), r.randrange(lo, hi)
        p = r.randrange(max(1, len(d) - n))
        if len(d) >= lo + p and b"\xfa" not in d[p : p + n]:
            return d[p : p + n]


def near(q):
    """what an event holds that has a match with one typo: q without a byte, or with any byte in place of one or between"""
    e = re.escape
    v = [e(q[:i]) + e(q[i + 1 :]) for i in range(len(q))]
    v += [e(q[:i]) + b"[^\xfa]" + e(q[i + 1 :]) for i in range(1, len(q) - 1)]
    v += [e(q[:i]) + b"[^\xfa]" + e(q[i:]) for i in range(1, len(q))]
    pieces = q[: len(q) // 2], q[len(q) // 2 :]  # one of them is unchanged
    R = re.compile(b"|".join(v), re.S)
    return [i for i, d in enumerate(docs) if any(x in d for x in pieces) and R.search(d)]


def check(kind, m, q, **kw):
    for T in (1, 4):
        a = S.raw(**kw, threads=T)
        assert list(a["top"]) == m[::-1][:10], (kind, len(q), a["plan"], list(a["top"])[:4], m[::-1][:4])
        a = S.raw(**kw, threads=T, limit=0, count=True)
        assert a["events"] == len(m), (kind, len(q), a["plan"], a["events"], len(m))


some = [0, 0]
for n in range(N):
    q = bytearray(cut(6, 60))
    if n % 4:  # as in the logs, or changed
        i, w = r.randrange(len(q)), r.randrange(3)
        q[i : i + (w < 2)] = b"" if w == 0 else bytes([r.choice(b"etaoxz019_ ")])
    q = bytes(q)
    if len(q) >= 6:
        m = near(q)
        some[0] += bool(m)
        check("typo", m, q, fuzzy=q, typos=1)
    q = cut(6, 60)
    q = bytes(c ^ 32 if chr(c).isalpha() and c < 128 and r.random() < (n % 3) / 2 else c for c in q)
    m = [i for i, d in enumerate(low) if q.lower() in d]
    some[1] += bool(m)
    check("case", m, q, text=[q], ignore_case=True)
print("ok", N, "searches with a typo,", some[0], "with matches;", N, "ignoring case,", some[1], "with matches")
