"""Expressions with pieces in order against Python's re on a small index: pieces that repeat (A.*A), overlap themselves, are sets, stand in alternatives; with filters, on 1 and 4 threads.
test_rxorder.py INDEX [n]; ILOGS_RX forces the other routes"""

import collections, os, random, re, signal, sys

import common
from search import Search

S = Search(sys.argv[1])
ix = S.ix
docs = common.events(ix)
r = random.Random(int(os.environ.get("SEED", 7)))
ok = bad = skip = 0
plans = collections.Counter()
WHERE = [None, None, None, ["tool", "Eq", "Bash"], ["bytes", "Gt", 300]]
esc = lambda b: re.escape(b.decode("latin-1"))


def piece():
    x = r.random()
    if x < 0.2:
        return esc(bytes([r.choice(b"aeost=-*#/ 01.")])) * r.randrange(1, 5)  # overlaps itself
    if x < 0.3:
        return r.choice(["abab", "==", "----", "0000", r"\d\d", "[ab][ab]", r"\w\w\w", "[0-9]{3}", "[a-c]{2}"])
    while True:
        d = r.choice(docs)
        if len(d) < 13:
            continue
        p = r.randrange(len(d) - 9)
        q = d[p : p + r.randrange(1, 9)]
        if all(31 < c < 127 for c in q):
            break
    q = esc(q)
    return re.sub("[a-z]$", lambda k: "[" + k[0] + "x]", q) if r.random() < 0.15 and not re.search(r"\\.$", q) else q


def chain():
    n = r.choice([2, 2, 2, 3, 3, 4])
    a = piece()
    return r.choice([".*", ".*", ".*", ".*?", ".+", ".{2,}"]).join(
        [a] * n if r.random() < 0.6 else [piece() if r.random() < 0.7 else a for _ in range(n)]
    )


def late(*a):
    raise TimeoutError


signal.signal(signal.SIGALRM, late)


def expect(R):  # Python needs very long for some
    signal.alarm(5)
    try:
        return [j for j, d in enumerate(docs) if R.search(d)]
    finally:
        signal.alarm(0)


for i in range(int(sys.argv[2]) if len(sys.argv) > 2 else 300):
    p = "|".join(chain() if r.random() < 0.8 else piece() for _ in range(r.choice([1, 1, 1, 2, 3])))
    ic = r.random() < 0.3
    kw = {}
    w = r.choice(WHERE)
    if w:
        kw["where"] = w
    if r.random() < 0.1:
        kw["text"] = [r.choice(["a", "e", "th", "0"])]
    try:
        R = re.compile(p.encode("latin-1"), re.M | (re.I if ic else 0))
        y = [S.raw(regex=p, ignore_case=ic, limit=k, count=True, threads=t, **kw) for k, t in ((5, 4), (0, 4), (0, 1))]
        m = expect(R)
    except (re.error, RuntimeError, ValueError, TimeoutError):
        skip += 1
        continue
    if kw:
        rest = set(S.raw(limit=len(docs), ignore_case=ic, **kw)["top"])
        m = [j for j in m if j in rest]
    for x in y:
        plans[x["plan"].split(";")[-1]] += 1
    if all(x["events"] == len(m) for x in y) and list(y[0]["top"]) == m[::-1][:5]:
        ok += 1
    else:
        bad += 1
        print("DIFFERENT", [x["events"] for x in y], len(m), [x["plan"] for x in y], len(p), ic, kw)
print(plans.most_common(8))
print("ok" if not bad else "FAILED", ok, "different", bad, "skipped", skip)
sys.exit(bad > 0)
