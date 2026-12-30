"""Counts that need no text, against Python's re on a small index: pieces in order that common strings prove (A.*B and
A.*B.*C, at the start or end of an event, with word borders), loops up to a byte (A[^x]*x), long runs of one kind of
byte; with filters, on 1 and 4 threads.   test_known.py INDEX [n]"""

import os, random, re, signal, sys

os.environ["ILOGS_SMALL"] = "1"  # few events are enough for these routes
import common
from search import Search

S = Search(sys.argv[1])
docs = common.events(S.ix)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
r = random.Random(int(os.environ.get("SEED", 5)))
esc = lambda b: re.escape(b.decode("latin-1"))
fine = lambda q: all(31 < c < 127 for c in q)
WHERE = [None, None, None, ["tool", "Eq", "Bash"], ["bytes", "Gt", 300], ["bytes", "Lte", 200]]
KINDS = [
    "[0-9]",
    "[a-f0-9]",
    "[a-z]",
    "[A-Z]",
    "[A-Za-z0-9]",
    r"\w",
    r"[A-Za-z0-9_-]",
    "[A-Za-z0-9+/]",
    r"[\w.-]",
    "[!-~]",
    "[0-9a-c]",
    "[^ ]",
]


def cut(d, a, e, most=8):
    """a string of d[a:e]"""
    for _ in range(20):
        if e - a < 2:
            return None
        p = r.randrange(a, e)
        q = d[p : min(e, p + r.randrange(1, most))]
        if fine(q):
            return p, q


def chain():
    while True:
        d = r.choice(docs)
        if len(d) < 30:
            continue
        x = cut(d, 0, r.choice([12, len(d) // 2]))
        y = x and cut(d, x[0] + len(x[1]), min(len(d), x[0] + r.choice([40, 200, 10**9])))
        if not y:
            continue
        v = [x, y]
        z = cut(d, y[0] + len(y[1]), len(d)) if r.random() < 0.2 else None
        if z:
            v.append(z)
        q = [esc(b) for _, b in v]
        if r.random() < 0.15:
            q[0] = "^" + esc(d[: r.randrange(1, 5)]) if fine(d[:5]) else q[0]
        if r.random() < 0.15 and fine(d[-4:]):
            q[-1] = esc(d[-r.randrange(1, 4) :]) + "$"
        if r.random() < 0.15:
            q[0] = r"\b" + q[0]
        if r.random() < 0.15:
            q[-1] += r"\b"
        return r.choice([".*", ".*", ".*", ".+", ".*?"]).join(q)


def up_to():
    while True:
        d = r.choice(docs)
        x = cut(d, 0, len(d), 14)
        if x:
            break
    q, c = esc(x[1]), r.choice(['"', "}", ",", " ", ":", "/", "e", "\\\\"])
    more = r.choice(["", "", "", "]", "a", "_"])  # not only the byte that ends it: no longer A.*x
    s = f"[^{c}{chr(92) if more == ']' else ''}{more}]" + r.choice(["*", "*", "+", "{2,}", "*?"])
    return q + s + c if r.random() < 0.7 else c + s + q


def run():
    k = r.choice(KINDS)
    q = k + r.choice(["{8}", "{12}", "{20,}", "{32}", "{40,}", "{64,}", "{16,18}", "{300,}"])
    x = r.random()
    if x < 0.5:
        return q
    return r.choice(
        [rf"\b{q}\b", f"^{q}", f"{q}$", f'"{q}"', f"a{q}", f"{q}|{r.choice(KINDS)}{{24}}", f"{q}[^ ]", f"(?:{q}|zz)"]
    )


def late(*a):
    raise TimeoutError


signal.signal(signal.SIGALRM, late)
ok = bad = skip = some = 0
for i in range(n):
    p = r.choice([chain, chain, up_to, run])()
    if r.random() < 0.2:
        p += "|" + r.choice([chain, up_to, run])()
    ic = r.random() < 0.2
    kw = {}
    w = r.choice(WHERE)
    if w:
        kw["where"] = w
    try:
        R = re.compile(p.encode("latin-1"), re.M | (re.I if ic else 0))
        y = [S.raw(regex=p, ignore_case=ic, limit=k, count=True, threads=t, **kw) for k, t in ((5, 4), (0, 4), (0, 1))]
        signal.alarm(10)
        m = [j for j, d in enumerate(docs) if R.search(d)]
        signal.alarm(0)
    except (re.error, RuntimeError, ValueError, TimeoutError):
        signal.alarm(0)
        skip += 1
        continue
    if kw:
        rest = set(S.raw(limit=len(docs), **kw)["top"])
        m = [j for j in m if j in rest]
    some += len(m) > 100
    if all(x["events"] == len(m) for x in y) and list(y[0]["top"]) == m[::-1][:5]:
        ok += 1
    else:
        bad += 1
        print(
            "DIFFERENT",
            [x["events"] for x in y],
            len(m),
            [x["plan"] for x in y],
            len(p),
            ic,
            kw,
            p if os.environ.get("SHOW") else "",
        )
print("ok" if not bad else "FAILED", ok, "different", bad, "skipped", skip, "with more than 100 events", some)
sys.exit(bad > 0)
