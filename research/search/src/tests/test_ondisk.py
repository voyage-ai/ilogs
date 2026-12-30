"""Expressions on an index that stays on the disk, against Python's re: test_ondisk.py INDEX [n] (a small index). Half of them are
drawn from the last events of the segments, whose texts end differently, and from the longest ones, which are read in parts; with
filters that leave few events. What is read first depends on the time: each is asked 3 times. ILOGS_RX_WAY=1 to 4: one direction"""

import os, random, re, sys

import common
from search import Search

S = Search(sys.argv[1], ram=False)
docs = common.events(S.ix)
r = random.Random(int(os.environ.get("SEED", 1)))
FILTERS = [None, ["bytes", "Gt", 300], ["bytes", "Lte", 300], ["bytes", "Gt", 4000], ["tool", "Eq", "Bash"]]
SETS = [
    set(map(int, S.raw(where=w, limit=len(docs), count=True)["top"])) if w else set(range(len(docs))) for w in FILTERS
]
long = sorted(range(len(docs)), key=lambda i: -len(docs[i]))[:20]
print(len(docs), "events, the longest of", len(docs[long[0]]), "bytes")


def piece(d, a, m):
    return re.sub(rb"[^ -~].*", b"", d[a : a + m], flags=re.S).decode() or "a"


def chain(d, pieces, stop, at_end):
    """the pieces after each other without a byte `stop` between them (re takes minutes for that in long lines)"""
    for l in d.split(stop):
        at = 0
        for x in pieces:
            at = l.find(x, at)
            if at < 0:
                break
            at += len(x)
        if at >= 0 and (
            not at_end or l.endswith(pieces[-1]) and at <= len(l) and l.rfind(pieces[-1]) >= at - len(pieces[-1])
        ):
            return True
    return False


ok = bad = some = 0
for i in range(int(sys.argv[2]) if len(sys.argv) > 2 else 200):
    c = r.random()
    d = docs[-r.randint(1, min(3, len(docs))) if c < 0.25 else r.choice(long) if c < 0.5 else r.randrange(len(docs))]
    a = r.randrange(max(1, len(d)))
    b = r.randrange(a, max(a + 1, len(d)))
    x, y, end = (
        piece(d, a, r.randint(1, 9)),
        piece(d, b, r.randint(1, 9)),
        piece(d, max(0, len(d) - r.randint(1, 9)), 9),
    )
    start = piece(d, 0, r.randint(1, 9))
    X, Y, END, START = map(re.escape, (x, y, end, start))
    if r.random() < 0.5:
        ps = r.choice([[x, y], [x, y, end], [x, end], [start, x, y, end]])
        dollar, stop = r.random() < 0.4, r.choice(["\n", "\n", "z"])
        if stop == "z" and (dollar or "z" in "".join(ps)):
            stop = "\n"
        q = (".*" if stop == "\n" else "[^z]*").join(map(re.escape, ps)) + "$" * dollar
        hit = {j for j, t in enumerate(docs) if chain(t, [p.encode() for p in ps], stop.encode(), dollar)}
    else:
        q = r.choice(
            [f"{X}.{{0,40}}{Y}", f"{END}$", f"({END}|{X})$", rf"\b{X}", rf"{END}\b", f"^{START}", rf"{X}\w*", rf"[a-z]{{5}} {X}",
             rf"{X}\s\S{{1,9}}{Y}", rf"\d+{END}$"]
        )  # fmt: skip
        p = re.compile(q.encode(), re.M)
        hit = {j for j, t in enumerate(docs) if p.search(t)}
    for w, ids in zip(FILTERS, SETS):
        m = sorted(ids & hit)
        some += bool(m)
        for _ in range(3):
            n = S.raw(regex=q, where=w, threads=1, limit=0, count=True)["events"]
            top = sorted(map(int, S.raw(regex=q, where=w, threads=1, limit=10)["top"]))
            if n == len(m) and top == m[-10:]:
                ok += 1
            else:
                bad += 1
                if bad < 13:
                    print("DIFFERENT", i, w, f"{n} events, not {len(m)}; newest right: {top == m[-10:]}")
print("ok", ok, "different", bad, "with matches", some)
sys.exit(bad > 0 or not some)
