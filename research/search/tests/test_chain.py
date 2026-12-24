"""Pieces with gaps between them (A.*B, A.{3,}B\\b.*C, ..) against Python's re on all events of a small index: test_chain.py INDEX [n]. SEED; ILOGS_PLAN=7 counts through the sets of rows,
ILOGS_RX_WAY=1..4 forces a way to read an event (rxk.hpp)"""

import collections, os, random, re, signal, sys

import common
from search import Search

S = Search(sys.argv[1])
ix = S.ix
docs = common.events(ix)
r = random.Random(int(os.environ.get("SEED", 1)))
plans = collections.Counter()
ok = bad = hits = 0


def late(*a):
    raise TimeoutError


signal.signal(signal.SIGALRM, late)


def piece(d, common):
    k = r.choice([1, 2, 2, 3, 3, 4, 5, 6, 8, 12]) if not common else r.choice([1, 2, 3, 3, 4])
    p = r.randrange(max(1, len(d) - k))
    x = bytes(c for c in d[p : p + k] if c < 128 and c != 10) or b"e"
    o = []
    for c in x.decode():
        y = r.random()
        o.append(
            re.escape(c)
            if y < 0.9 or not c.isalnum()
            else r"\w"
            if y < 0.93
            else r"\d"
            if c.isdigit()
            else f"[{c}{c.swapcase()}]"
            if y < 0.97
            else "[a-z]"
            if c.islower()
            else re.escape(c)
        )
    a = r.choice([""] * 6 + [r"\b", r"\B", "^"])
    z = r.choice([""] * 6 + [r"\b", r"\B", "$", r"\d+", r"\s*x?"])
    return p, a + "".join(o) + z


for n in range(int(sys.argv[2]) if len(sys.argv) > 2 else 200):
    alts = []
    for _ in range(r.choice([1, 1, 1, 2, 3])):
        d = r.choice(docs)
        ps = [
            piece(d if r.random() < 0.8 else r.choice(docs), r.random() < 0.3) for _ in range(r.choice([2, 2, 2, 3, 4]))
        ]
        if r.random() < 0.7:
            ps.sort()
        o = ps[0][1].replace("$", "")
        for i, (_, x) in enumerate(ps[1:]):
            o += r.choice([".*"] * 8 + [".+", ".{3,}", ".*?", ".{70,}", ".{1,9}"]) + x.replace("^", "").replace(
                "$", "" if i + 2 < len(ps) else "$"
            )
        alts.append(o)
    p = "|".join(alts)
    ic = r.random() < 0.2
    R = re.compile(p.encode(), re.M | (re.I if ic else 0))
    signal.alarm(5)
    try:
        m = [i for i, d in enumerate(docs) if R.search(d)]
    except TimeoutError:
        continue
    finally:
        signal.alarm(0)
    k = r.choice([1, 10, 40])
    a = S.raw(regex=p, ignore_case=ic, typed=False, limit=k, count=True, threads=r.choice([1, 4]))
    b = S.raw(regex=p, ignore_case=ic, typed=False, limit=k, threads=r.choice([1, 4]))
    plans[a["plan"]] += 1
    plans[b["plan"]] += 1
    hits += len(m) > 0
    if a["events"] == len(m) and list(a["top"]) == m[::-1][:k] == list(b["top"]):
        ok += 1
    else:
        bad += 1
        print(
            "DIFFERENT",
            a["events"],
            len(m),
            list(a["top"])[:3],
            list(b["top"])[:3],
            m[::-1][:3],
            a["plan"],
            b["plan"],
            len(p),
            ic,
        )
print("ok" if not bad else "FAILED", ok, "different", bad, "with matches", hits, plans.most_common(8))
sys.exit(bad > 0)
