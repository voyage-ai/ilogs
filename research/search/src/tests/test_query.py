"""search.py / query.hpp against brute force over all events: random strings (rare to very common), several strings, exclusions, regular expressions, ignoring case, filters on every
field, groups; newest k, exact counts; one and several threads. python tests/test_query.py INDEX [n]"""

import collections, json, os, random, re, sys

H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H + "/..", H + "/../ilogs_search/builders"]
from search import Search
from fields import fields

S = Search(sys.argv[1])
ix = S.ix
r = random.Random(int(os.environ.get("SEED", 5)))
docs = []
N = int(sys.argv[2]) if len(sys.argv) > 2 else 600
for s in range(ix.num_shards):
    docs += ix.text_slice(s, 0, ix.shard_n(s) - 1).split(b"\xff")[1:]
F = []
for i, d in enumerate(docs):
    m = json.loads(ix.meta_line(i))["metadata"]
    x = ("", [], "", "", 0)
    if d[:1] == b"{":
        try:
            x = fields(json.loads(d))
        except ValueError:
            pass
    F.append(
        dict(
            source=m["source"],
            session=m["session"],
            role=x[0],
            tools=x[1],
            tool=x[1][0] if x[1] else "",
            error=x[2],
            model=x[3],
            time=x[4],
            bytes=len(d),
        )
    )
import numpy as np

SC = {}  # classifier scores, when the index has them
for s in range(ix.num_shards):
    p = (
        sys.argv[1] + "/" + sorted(x for x in os.listdir(sys.argv[1]) if x.startswith("shard_"))[s]
        if os.path.isdir(sys.argv[1] + "/shard_000") or os.path.isdir(sys.argv[1] + "/shard_00")
        else sys.argv[1]
    )
    if os.path.exists(p + "/scores.txt"):
        from archived import column_data

        scores = column_data(p, "scores")
        for l in open(p + "/scores.txt"):
            nm, ty, off, c, _ = l.split()
            SC.setdefault(nm, []).extend(np.frombuffer(scores, ty, int(c), offset=int(off)).tolist())
RANK = list(SC)
vals = {k: collections.Counter(f[k] for f in F) for k in ("source", "session", "role", "tool", "error", "model")}


def leaf():
    k = r.choice(["source", "session", "role", "tool", "tool", "error", "model", "time", "bytes"])
    if k in ("time", "bytes"):
        return [k, r.choice(["Lt", "Lte", "Gt", "Gte", "Eq"]), r.choice(F)[k]]
    v = lambda: r.choice(F)[k] if r.random() < 0.5 else r.choice(list(vals[k]))
    o = r.choice(["Eq", "Eq", "NotEq", "In", "NotIn"])
    return [k, o, v() if "Eq" in o else [v() for _ in range(r.randrange(1, 4))]]


def filt(d=0):
    x = r.random()
    return (
        leaf()
        if x < 0.55 or d > 1
        else ["Not", filt(d + 1)]
        if x < 0.65
        else [r.choice(["And", "Or"]), [filt(d + 1) for _ in range(r.randrange(1, 4))]]
    )


def ev(f, d):
    if f[0] == "And":
        return all(ev(x, d) for x in f[1])
    if f[0] == "Or":
        return any(ev(x, d) for x in f[1])
    if f[0] == "Not":
        return not ev(f[1], d)
    k, o, v = f
    x = d[k]
    if o in ("NotEq", "NotIn"):
        return not ev([k, "Eq" if o == "NotEq" else "In", v], d)
    if o == "Eq":
        return x == v or (k == "tool" and v in d["tools"])
    if o == "In":
        return x in v or (k == "tool" and any(t in v for t in d["tools"]))
    return {"Lt": x < v, "Lte": x <= v, "Gt": x > v, "Gte": x >= v}[o]


def cut(lo=1, hi=30):
    while True:
        d = r.choice(docs)
        L = r.randrange(lo, hi)
        p = r.randrange(max(1, len(d)))
        q = d[p : p + L]
        if q:
            return q


GONE = set(r.sample(range(len(docs)), int(os.environ.get("DELETE", 0)))) | (
    set(range(len(docs) - 40, len(docs))) if os.environ.get("DELETE") else set()
)
if GONE:
    ix = S.ix = S.ix.without(sorted(GONE))
RX = [
    r"error|failed|timeout",
    r"\w+[:=] ?\w+",
    r"error[: ]+\w+",
    r"\\version|\\value",
    r"[A-Z][a-z]+Error",
    r'"role": ?"(user|tool)"',
    r"def \w+\(",
    r"\b(import|from) \w+",
    r"line \d+",
    r"(?:/\w+){3,}\.py",
    r"git (add|commit|push)",
    r"\d{4}-\d\d-\d\dT0[1-5]",
    r"File \\\"[^\"]+\\\", line",
    r"^\{",
    r"zzz\d",
    r"https?://[^ \"]+",
    r"(cat|ls) .*\.txt",
    r"error|^\{\"type\"",
    r"^\{\"role\": ?\"user|failed",
    r"\}$",
    r"\]\}$|timeout",
    r"^[a-z]",
    r"^\{\"type\":\"(user|system)\"",
    r"^$",
    r"(true|null)\}$",
    r"\bgit\b|^Error",
    r"foo|\bBash\b",
    r"^.{0,40}$",
    r"e^r",
    r"role$x|git",
    r"(^|\W)git",
    r"tool.use",
    r"[a-z]\.py",
    r"line \d+",
    r"v\d+\.\d+",
    r"(?i)ERROR",
    r"e.e|session.id",
    r"[A-Z]{3}",
    r"[[:digit:]]+ files?",
    r"^[[:space:]]*\{",
    r"in.ex|t.st",
    r"\d{4}-\d\d-\d\d",
    r"[^a]rror",
    r"\w+Error",
    r"fil(e|es).name",
    r"a.b.c",
    r"(?s)e.r",
    r"é|—",
    r"[é]",
    r"x+y+",
    r"user.*assistant",
    r"\"(a|b)+\"",
]
plans = collections.Counter()
hits = 0


def close(p, t, k):
    """an occurrence of p in t with at most k edits: the plain table of edit distances, one row of numpy per byte of p;
    only on events with one of k + 1 equal pieces"""
    m = len(p)
    c = [p[m * i // (k + 1) : m * (i + 1) // (k + 1)] for i in range(k + 1)]
    if not any(x in t for x in c):
        return False
    a = np.frombuffer(t, np.uint8)
    D = np.zeros(len(a) + 1, int)
    J = np.arange(len(a) + 1)
    for i, b in enumerate(p):
        E = np.empty(len(a) + 1, int)
        E[0] = i + 1
        E[1:] = np.minimum(D[:-1] + (a != b), D[1:] + 1)
        D = np.minimum.accumulate(E - J) + J
    return bool(D.min() <= k)


for n in range(N):
    kw = dict(limit=r.choice([1, 10, 10, 37, 300]), threads=r.choice([1, 1, 4]), count=r.random() < 0.5)
    cl, no, rx, ic, f = [], [], None, False, None
    x = r.random()
    if x < 0.45:
        cl = [[cut()]]
    elif x < 0.6:
        d = r.choice(docs)
        cl = [[d[p : p + r.randrange(1, 14)]] for p in (r.randrange(max(1, len(d))) for _ in range(r.randrange(2, 4)))]
        cl = [c for c in cl if c[0]]
    elif x < 0.75:
        cl = [[cut(2, 12) for _ in range(r.randrange(2, 6))]]
    elif x < 0.92:
        rx = r.choice(RX)
        cl = [[cut(1, 6)]] if r.random() < 0.2 else []
    fz, ty = b"", 1
    if not rx and r.random() < float(os.environ.get("TYPOS", 0.15)):
        ty = r.choice([1, 1, 2])
        fz = bytearray(cut(3 * ty + 5, 40))
        for _ in range(r.randrange(ty + 2)):
            i = r.randrange(max(1, len(fz)))
            fz[i : i + r.randrange(2)] = r.choice([b"", b"x", b"e"])
        fz = bytes(fz)[:60]
        cl = cl[:1] if r.random() < 0.3 else []
        if len(fz) < 3 * ty + 3:
            fz = b""
    if r.random() < 0.15:
        no = [cut(1, 8)]
    if r.random() < 0.12 and (cl or rx) and not fz:
        ic = True
        cl = [[c[:14] for c in y] for y in cl]
    if r.random() < 0.6:
        f = filt()
    by = r.choice(["", "", "", "source", "role", "tool", "session", "time"])
    step = 3600 if by == "time" else 1
    lo = (lambda b: b.lower()) if ic else (lambda b: b)
    R = (
        re.compile(
            # Python also finds ^ behind a line break that ends the text, PCRE2 and ilogs do not
            re.sub(r"(?<![\\\[])\^", r"(?:\\A|^(?!\\Z))", rx)
            .replace("[[:digit:]]", "[0-9]")
            .replace("[[:space:]]", r"\s")
            .encode(),
            re.M | (re.I if ic else 0),
        )
        if rx
        else None
    )
    m = [
        i
        for i, d in enumerate(docs)
        if i not in GONE
        and (f is None or ev(f, F[i]))
        and all(any(lo(c) in lo(d) for c in y) for y in cl)
        and not any(lo(q) in lo(d) for q in no)
        and (R is None or R.search(d))
        and (not fz or close(fz, d, ty))
    ]
    any_ = [y for y in cl if len(y) > 1]
    one = [y[0] for y in cl if len(y) == 1]
    q = dict(
        any=any_[0] if any_ else (),
        none=no,
        regex=rx,
        fuzzy=fz,
        typos=ty,
        where=f,
        ignore_case=ic,
        by=by,
        step=step,
        **kw,
    )
    a = S.raw(one, **q)
    w = m[::-1][: kw["limit"]]
    assert list(a["top"]) == w, ("newest", n, q, one, a["plan"], len(a["top"]), len(w), list(a["top"])[:4], w[:4])
    rk = r.choice(["time"] + RANK)  # ranked by a number field, newest first among equals
    if n % 3 == 0:
        b = S.raw(one, **{**q, "by": "", "count": False, "rank": rk})
        key = (lambda i: F[i]["time"]) if rk == "time" else (lambda i: int(SC[rk][i]))
        w2 = sorted(m, key=lambda i: (-key(i), -i))[: kw["limit"]]
        assert list(b["top"]) == w2 and list(b["scores"]) == [key(i) for i in w2], (
            "rank",
            rk,
            n,
            q,
            one,
            b["plan"],
            list(b["top"])[:5],
            w2[:5],
        )
    if kw["count"] or by:
        assert a["events"] == len(m), ("count", n, q, one, a["plan"], a["events"], len(m))
    elif a["events"] >= 0:
        assert a["events"] == len(m), ("count given", n, q, one, a["plan"], a["events"], len(m))
    if n % 2:
        z = S.raw(one, **{**q, "limit": 0, "count": True, "by": ""})
        assert z["events"] == len(m), ("only the number", n, q, one, z["plan"], z["events"], len(m))
    f2, t2 = filt(), r.choice([1, 4])
    w3 = sum(ev(f2, F[i]) for i in range(len(docs)) if i not in GONE)
    z = S.raw(where=f2, limit=0, count=True, threads=t2)
    assert z["events"] == w3, ("filter only", n, f2, z["plan"], z["events"], w3)
    plans[z["plan"].split(";")[0]] += 1
    if by:
        g = collections.Counter(F[i]["time"] // step * step if by == "time" else F[i][by] for i in m)
        assert a["groups"] == dict(g), ("groups", n, q, a["plan"])
    plans[a["plan"].split(";")[0]] += 1
    hits += bool(m)
print("ok", N, "queries,", hits, "with matches; plans", dict(plans.most_common()))
