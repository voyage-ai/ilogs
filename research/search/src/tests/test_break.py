"""Everything at once against brute force: every kind of query and their combinations (odd strings, several strings, one of several, excluded ones, regular expressions, typos, filters,
order by score, words, groups with steps, date ranges with no or one event, any limit and number of threads), then the same answers from many Python threads, from forked
processes, with deleted events, and from copies of the index in which optional files are missing. About a minute. python tests/test_break.py INDEX [n]"""

import collections, json, os, random, re, shutil, signal, sys, tempfile, threading, time

H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H + "/..", H + "/../ilogs_search/builders"]
import numpy as np
from search import Search, forms, typed_regex, readable
from fields import fields

P = sys.argv[1].rstrip("/")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 700
r = random.Random(int(os.environ.get("SEED", 5)))
S = Search(P)
ix = S.ix
docs = []
plans = collections.Counter()
T0 = time.time()
for s in range(ix.num_shards):
    docs += ix.text_slice(s, 0, ix.shard_n(s) - 1).split(b"\xff")[1:]
D = len(docs)
IDS = np.arange(D)
LOW = [d.lower() for d in docs]
F = collections.defaultdict(list)
TOOLS = []
for i, d in enumerate(docs):
    m = json.loads(ix.meta_line(i))["metadata"]
    x = ("", [], "", "", 0)
    if d[:1] == b"{":
        try:
            x = fields(json.loads(d))
        except ValueError:
            pass
    TOOLS.append(x[1])
    for k, v in dict(
        source=m["source"],
        session=m["session"],
        role=x[0],
        tool=x[1][0] if x[1] else "",
        error=x[2],
        model=x[3],
        time=x[4],
        bytes=len(d),
    ).items():
        F[k].append(v)
NUM = {k: np.array(F[k], np.int64) for k in ("time", "bytes")}
TXT = {k: np.array(F[k], object) for k in F if k not in NUM}
SC = collections.defaultdict(list)
shards = sorted(x for x in os.listdir(P) if x.startswith("shard_"))
for s in shards:
    if os.path.exists(f"{P}/{s}/scores.txt"):
        for l in open(f"{P}/{s}/scores.txt"):
            nm, ty, off, c, _ = l.split()
            SC[nm] += np.fromfile(f"{P}/{s}/scores.bin", ty, int(c), offset=int(off)).tolist()
for k in SC:
    NUM[k] = np.array(SC[k], np.int64)
W = {k: v for k, v in TXT.items()}
TIMES = np.unique(NUM["time"])
# ---- conditions as sets of events
memo = {}


def has(q, low=False):
    if b"\xff" in q or b"\xfa" in q:
        return np.zeros(D, bool)  # events never hold the bytes that separate them
    if (q, low) not in memo:
        y = q.lower() if low else q
        memo[q, low] = np.fromiter((y in d for d in (LOW if low else docs)), bool, D)
    return memo[q, low]


def rx(p, low, typed):
    if ("rx", p, low, typed) not in memo:
        rx = typed_regex(readable(p)) if typed else readable(p)
        rx = re.sub(r"(?<![\\\[])\^", r"(?:\\A|^(?!\\Z))", rx)  # in PCRE2 no line begins after the last line break
        R = re.compile(rx.encode(), re.M | (re.I if low else 0))
        memo["rx", p, low, typed] = np.fromiter((R.search(d) is not None for d in docs), bool, D)
    return memo["rx", p, low, typed]


def near(p, k):
    """an occurrence of p with at most k edits: the table of edit distances, one row of numpy per byte of p, over the
    events with one of k + 1 pieces"""
    if ("fz", p, k) in memo:
        return memo["fz", p, k]
    m = len(p)
    o = np.zeros(D, bool)
    for i in np.flatnonzero(
        np.logical_or.reduce([has(p[m * i // (k + 1) : m * (i + 1) // (k + 1)]) for i in range(k + 1)])
    ):
        a = np.frombuffer(docs[i], np.uint8)
        J = np.arange(len(a) + 1)
        E = np.zeros(len(a) + 1, int)
        for j, b in enumerate(p):
            X = np.empty(len(a) + 1, int)
            X[0] = j + 1
            X[1:] = np.minimum(E[:-1] + (a != b), E[1:] + 1)
            E = np.minimum.accumulate(X - J) + J
        o[i] = E.min() <= k
    memo["fz", p, k] = o
    return o


def ev(f):
    if f is None:
        return np.ones(D, bool)
    if f[0] in ("And", "Or"):
        return (np.logical_and if f[0] == "And" else np.logical_or).reduce(
            [ev(x) for x in f[1]] + [np.full(D, f[0] == "And")]
        )
    if f[0] == "Not":
        return ~ev(f[1])
    k, o, v = f
    if o in ("NotEq", "NotIn"):
        return ~ev([k, "Eq" if o == "NotEq" else "In", v])
    if k in NUM:
        x = NUM[k]
        return {"Eq": x == v, "Lt": x < v, "Lte": x <= v, "Gt": x > v, "Gte": x >= v}[o]
    v = {v} if o == "Eq" else set(v)
    return np.fromiter((x in v or (k == "tool" and any(t in v for t in TOOLS[i])) for i, x in enumerate(F[k])), bool, D)


def leaf():
    k = r.choice(["source", "session", "role", "tool", "tool", "error", "model", "time", "time", "bytes"])
    if k in NUM:
        return [
            k,
            r.choice(["Lt", "Lte", "Gt", "Gte", "Eq", "NotEq"]),
            r.choice(
                [
                    int(r.choice(NUM[k])),
                    int(r.choice(NUM[k])),
                    0,
                    -1,
                    1,
                    2**31,
                    2**32,
                    2**40,
                    int(NUM[k].max()),
                    int(NUM[k].min()),
                ]
            ),
        ]
    v = lambda: r.choice(F[k]) if r.random() < 0.5 else r.choice(sorted(set(F[k])) + ["no such value"])
    o = r.choice(["Eq", "Eq", "NotEq", "In", "NotIn"])
    return [k, o, v() if "Eq" in o else [v() for _ in range(r.randrange(0, 5))]]


def dates():  # ranges of time with no, one or few events, or the oldest ones
    x = r.random()
    i = r.randrange(len(TIMES))
    t = int(TIMES[i])
    u = int(TIMES[min(len(TIMES) - 1, i + r.choice([0, 1, 3, 50]))])
    if x < 0.2:
        return ["And", [["time", "Gt", t], ["time", "Lt", t + 1]]]
    if x < 0.4:
        return ["time", "Eq", t]
    if x < 0.6:
        return ["time", r.choice(["Lt", "Lte"]), int(TIMES[min(len(TIMES) - 1, r.choice([0, 1, 2, 20]))])]
    if x < 0.7:
        return ["time", r.choice(["Gt", "Gte"]), int(TIMES[-r.choice([1, 2, 3, 20])])]
    return ["And", [["time", "Gte", t], ["time", "Lte", u]]]


def filt(d=0):
    x = r.random()
    return (
        dates()
        if x < 0.3 and not d
        else leaf()
        if x < 0.65 or d > 2
        else ["Not", filt(d + 1)]
        if x < 0.75
        else [r.choice(["And", "Or"]), [filt(d + 1) for _ in range(r.randrange(0, 4))]]
    )


# ---- strings
BYTES = np.argsort(-np.bincount(np.frombuffer(b"".join(docs[:2000]), np.uint8), minlength=256))
HIGH = [i for i in range(D) if not docs[i].isascii()]


def cut(lo, hi, d=None):
    while True:
        d = d if d is not None else r.choice(docs)
        L = r.randrange(lo, hi)
        p = r.randrange(max(1, len(d) - L + 1))
        q = d[p : p + L]
        d = None
        if q:
            return q


def string():
    x = r.random()
    if x < 0.1:
        return bytes([int(BYTES[r.randrange(1, 60)])])
    if x < 0.25:
        return cut(2, 4)
    if x < 0.5:
        return cut(4, 31)
    if x < 0.6:
        return cut(31, 100)
    if x < 0.68:
        return cut(100, 701)
    if x < 0.72:
        d = r.choice(docs)
        return r.choice([d[: r.randrange(1, 60)], d[-r.randrange(1, 60) :], d[:700], d[-700:]]) or b"{"
    if x < 0.78:
        q = bytearray(cut(3, 60))
        q[r.randrange(len(q))] = r.randrange(256)
        return bytes(q)
    if x < 0.84 and HIGH:
        d = docs[r.choice(HIGH)]
        p = r.choice([i for i, c in enumerate(d) if c > 127])
        a = r.randrange(6)
        return d[max(0, p - a) : p + r.randrange(1, 12)]
    if x < 0.89:
        i = r.randrange(D - 1)
        return (
            docs[i][-r.randrange(1, 9) :]
            + r.choice([b"\xff", b"\xfa", b"\n", b"", b"\xff\xff"])
            + docs[i + 1][: r.randrange(0, 9)]
        )
    if x < 0.93:
        return r.choice(
            [
                b"\xff",
                b"\xfa",
                b"\n",
                b"\r\n",
                b"\x00",
                b"\xff\xff",
                b"\xfe",
                b"\x80",
                b"\xc3",
                b"\xff{",
                b"}\xff",
                b"}\xfa",
                b"\\",
                b'"',
                b"\\n",
                b" ",
                b"  ",
                b"\xef\xbf\xbf",
            ]
        )
    if x < 0.96:
        return bytes(r.randrange(256) for _ in range(r.randrange(1, 20)))
    return cut(1, 9) * r.choice([1, 2, 40])


STR = [string() for _ in range(150)]
SOME = lambda lo=1, hi=999: r.choice([x for x in STR if lo <= len(x) < hi])
CASE = [x for x in STR if sum(c < 128 and chr(c).isalpha() for c in x) <= 12]
RX = [
    r"[\w.+-]+@[\w.-]+\.[a-z]{2,}",
    r"(?=.)[\w.+-]+@[\w.-]+\.[a-z]{2,}",
    r"error|failed|timeout",
    r"[A-Z][a-z]+Error",
    r'"role": ?"(user|tool)"',
    r"\b(import|from) \w+",
    r"(?:/\w+){3,}\.py",
    r"git (add|commit|push)",
    r"^\{",
    r"zzz\d",
    r"\}$",
    r"^$",
    r"^.{0,400}$",
    r"$x|git",
    r"(?i)ERROR",
    r"[A-Z]{3}",
    r"(?s)e.r",
    r"é|—",
    r"[é]",
    r"x+y+",
    r"(\w)\1\1",
    r"(\w+) \1\b",
    r"(?<=ab)c",
    r"(?=foo)f",
    r"(?!a)\w{30}",
    r"\xff",
    r"a\xffb|zzzz",
    r"(.)\1\xff",
    r".",
    r".*",
    r"",
    r"a|",
    r"\n",
    r"\s",
    r"[^\n]",
    r"\x00",
    r"\d{17,}",
    r"(a|b)*c",
    r"(foo",
    r"a{2",
    r"\bthe\b.*\bthe\b",
    r"^.*error.*$",
    r"\w+@\w+\.com",
    r"(?:a?){20}b{3}",
]
for _ in range(12):
    q = cut(4, 20)
    RX.append(
        re.escape("".join(chr(c) for c in q if 32 <= c < 127) or "e")
        + r.choice(["", ".*", r"\d", r"\w+", "$", r"\b", ".{0,9}", "|zqz", "|e"])
    )
FZ = []
while len(FZ) < 14:
    k = r.choice([1, 1, 2])
    q = bytearray(cut(3 * k + 3, r.choice([3 * k + 6, 40])))
    for _ in range(r.randrange(k + 2)):
        i = r.randrange(len(q) + 1)
        q[i : i + r.randrange(2)] = r.choice([b"", b"x", b"e"])
    if 3 * k + 3 <= len(q) <= 64:
        FZ.append((bytes(q), k))
GONE = np.zeros(D, bool)
DONE = []
bad = 0


def ask(X, text, q, call="raw"):
    a = getattr(X, call)(text, **q)
    return (a["events"], list(a["top"]), list(a["scores"]), a.get("groups")), a["plan"]


def wrong(*a):
    global bad
    bad += 1
    print("DIFFERENT", *[x if len(repr(x)) < 700 else repr(x)[:700] for x in a], flush=True)


def one(X, keep=True):
    typed = r.random() < 0.2
    ic = r.random() < 0.15
    kind = r.random()
    text, any_, no, reg, fz, k = [], [], [], None, b"", 1
    pick = (lambda: r.choice(CASE)) if ic else SOME
    tf = (lambda x: forms(x)) if typed else (lambda x: [x])
    if kind < 0.35:
        text = [pick()]
    elif kind < 0.5:
        text = [pick() for _ in range(r.randrange(2, 5))]
    elif kind < 0.65:
        any_ = [pick() for _ in range(r.choice([1, 2, 5, 30]))]
        text = [pick()] if r.random() < 0.3 else []
    elif kind < 0.85:
        reg = r.choice(RX)
        text = [pick()] if r.random() < 0.25 else []
        any_ = [pick(), pick()] if r.random() < 0.1 else []
    elif kind < 0.93:
        fz, k = r.choice(FZ)
        ic = False
        text = [SOME()] if r.random() < 0.25 else []
    if r.random() < 0.25:
        no = [SOME(2) for _ in range(r.choice([1, 1, 2, 3]))]
    if reg is None and fz and r.random() < 0.1:
        reg = r.choice(RX)
    f = filt() if r.random() < 0.5 else None
    m = ev(f) & ~GONE
    for x in text:
        m &= np.logical_or.reduce([has(y, ic) for y in tf(x)])
    if any_:
        m &= np.logical_or.reduce([has(y, ic) for x in any_ for y in tf(x)])
    for x in no:
        m &= ~np.logical_or.reduce([has(y, ic) for y in tf(x)])
    if reg is not None:
        m &= rx(reg, ic, typed)
    if fz:
        m &= near(fz, k)
    ids = np.flatnonzero(m)[::-1]
    lim = r.choice([0, 1, 10, 10, 10, 11, 100, 1000, D + 5])
    by = r.choice([""] * 6 + ["source", "role", "tool", "session", "model", "time", "time", *list(SC)[:1]])
    step = r.choice([1, 7, 3600, 86400, 10**9]) if by in NUM else 1
    cnt = r.random() < 0.5
    order = r.choice(["time", *SC]) if r.random() < 0.2 else ""
    if order:
        by, cnt = "", False
    q = dict(
        any=any_,
        none=no,
        regex=reg,
        fuzzy=fz,
        typos=k,
        where=f,
        ignore_case=ic,
        typed=typed,
        limit=lim,
        by=by,
        step=step,
        count=cnt,
        rank=order,
        threads=r.choice([1, 3, 16]),
    )
    try:
        a, plan = ask(X, text, q)
    except Exception as e:
        return wrong("raised", type(e).__name__, str(e)[:200], text, q)
    plans[plan.split(";")[0]] += 1
    sc = []
    if order:
        ids = ids[np.lexsort((-ids, -NUM[order][ids]))]
        sc = NUM[order][ids[:lim]].tolist()
    if a[1] != ids[:lim].tolist():
        wrong("newest", text, q, plan, len(a[1]), min(lim, len(ids)), a[1][:5], ids[:5].tolist())
    elif a[2] != sc:
        wrong("scores", text, q, plan)
    elif (cnt or by or a[0] >= 0) and not order and a[0] != len(ids):
        wrong("count", text, q, plan, a[0], len(ids))
    elif by:
        g = collections.Counter((NUM[by][ids] // step * step).tolist() if by in NUM else TXT[by][ids].tolist())
        if a[3] != dict(g):
            wrong("groups", text, q, plan)
    if keep:
        DONE.append((text, q, a))


def word(X, full={}):  # ranking by words with conditions: what the ranking without them has, in its order
    ws = [w for w in re.findall(rb"[A-Za-z_]{2,20}", cut(30, 90))][: r.randrange(1, 5)] or [b"error"]
    key = tuple(ws)
    f = filt() if r.random() < 0.6 else None
    t = [SOME()] if r.random() < 0.4 else []
    no = [SOME(2)] if r.random() < 0.3 else []
    if key not in full or full[key][0] is not X.ix:
        full[key] = (X.ix, X.rank_raw(ws, limit=D + 1))
    a = full[key][1]
    m = ev(f)
    for x in t:
        m = m & has(x)
    for x in no:
        m = m & ~has(x)
    k = r.choice([0, 1, 10, 100, 1000])
    b = X.rank_raw(ws, text=t, none=no, where=f, limit=k, threads=r.choice([1, 3, 16]))
    w = [(d, s) for d, s in zip(a["top"], a["scores"]) if m[d]][:k]
    plans["words " + b["plan"].split(";")[0]] += 1
    if [d for d, _ in w] != list(b["top"]) or any(abs(s - y) > 1e-9 for (_, s), y in zip(w, b["scores"])):
        wrong("words", ws, t, no, f, k, b["plan"], list(b["top"])[:5], w[:5])
    if GONE[list(a["top"])].any():
        wrong("deleted event in words", ws)


def replay(X, qs, name, out):
    for text, q, a in qs:
        try:
            b, plan = ask(X, text, q)
        except Exception as e:
            out.append((name, "raised", str(e)[:200], text, q))
            continue
        if b[1:] != a[1:] or (b[0] != a[0] and (q["count"] or q["by"] or min(a[0], b[0]) >= 0)):
            out.append((name, text, q, plan, b[0], a[0], b[1][:4], a[1][:4]))


say = lambda *x: print("%5.1f s" % (time.time() - T0), *x, flush=True)


def late(*a):
    print("TOO SLOW, FAILED", flush=True)
    os._exit(1)


signal.signal(signal.SIGALRM, late)
signal.alarm(1800)  # without two of its files an index can need minutes for one expression
for i in range(N):
    one(S)
for i in range(N // 5):
    word(S)
say(
    N, "queries;", sum(bool(a[1]) or a[0] > 0 for _, _, a in DONE), "with matches;", len(plans), "plans; different", bad
)
# ---- bad arguments are refused, or have a clear meaning
q0 = STR[0]
for kw in (
    dict(step=0, by="time"),
    dict(step=-1, by="time"),
    dict(limit=-1),
    dict(fuzzy=b"ab"),
    dict(fuzzy=b"a" * 65),
    dict(fuzzy=b"abcdefgh", typos=0),
    dict(fuzzy=b"abcdefgh", typos=9),
    dict(fuzzy=b"abcdefgh", ignore_case=True),
    dict(by="nothing"),
    dict(rank="nothing"),
    dict(rank="tool"),
    dict(where=["nothing", "Eq", 1]),
    dict(where=["time", "Like", 1]),
    dict(where=["tool", "Lt", "a"]),
    dict(where=["time", "Eq", "a"]),
    dict(where=[]),
    dict(where=["Not"]),
    dict(regex=r"(?P<a>x)(?P=b)", typed=False),
):
    try:
        S.raw(b"e", **kw)
    except (RuntimeError, ValueError, TypeError, IndexError, OverflowError):
        continue
    except Exception as e:
        wrong("raised", type(e).__name__, kw)
        continue
    if "regex" not in kw:
        wrong("accepted", kw)
for kw in (
    dict(threads=0),
    dict(threads=-3),
    dict(threads=100),
    dict(limit=10**12),
    dict(text=()),
    dict(text=b""),
    dict(text=""),
    dict(any=[b"", b"zz"]),
    dict(where=["And", []]),
):
    t = kw.pop("text", b"e")
    n = int((has(t) if t and isinstance(t, bytes) else np.ones(D, bool)).sum())
    a = S.raw(t, count=True, **kw)
    if a["events"] != n:
        wrong("odd arguments", kw, a["events"], n)
for kw, n in ((dict(none=[b""]), 0), (dict(where=["Or", []]), 0), (dict(none=[b"\xff"]), D)):
    a = S.raw(count=True, **kw)
    if a["events"] != n:
        wrong("odd arguments", kw, a["events"], n)
# ---- many Python threads at once
out = []
qs = DONE[:]
r.shuffle(qs)
TH = [threading.Thread(target=replay, args=(S, qs[i::12][:40] + qs[:15], "threads", out)) for i in range(12)]
[t.start() for t in TH]
[t.join() for t in TH]
[wrong(*x) for x in out[:5]]
say("12 threads at once; different", len(out))
# ---- forked processes, while other threads search
stop = []
busy = [
    threading.Thread(
        target=lambda: [replay(S, [x], "busy", out) for x in iter(lambda: None if stop else r.choice(qs), None)]
    )
    for _ in range(2)
]
out = []
kids = []
[t.start() for t in busy]
for i in range(6):
    pid = os.fork()
    if not pid:
        signal.alarm(60)
        o = []
        replay(S, qs[i::7][:30], "fork", o)
        [print(*[repr(y)[:300] for y in x], flush=True) for x in o[:3]]
        os._exit(min(len(o), 100))
    kids.append(pid)
codes = [os.waitpid(p, 0)[1] for p in kids]
stop.append(1)
[t.join() for t in busy]
[wrong(*x) for x in out[:5]]
if any(codes):
    wrong("forked processes", codes)
say("6 forked processes; exit codes", codes)
# ---- optional files missing
OPT = [
    "shapes.bin",
    "typos.bin",
    "near.bin",
    "best.bin",
    "peaks.bin",
    "counts.bin",
    "rows.bin",
    "starts.bin",
    "sets.bin",
    "grams.bin",
    "words.bin",
    "mx.bin",
    "scores.bin",
    "ht.bin",
    "ev.bin",
    "an.bin",
    "q3.bin",
    "q8.bin",
    "cols.bin",
    "scores.txt",
    "cols.txt",
    "open.bin",
    "listed.bin",
]
OLD = "a typos.bin of the old format"  # is ignored
tmp = tempfile.mkdtemp()
for f in [
    *[(x,) for x in OPT],
    (OLD,),
    ("rows.bin", "sets.bin"),
    ("rows.bin", "grams.bin", "sets.bin"),
    ("mx.bin", "grams.bin"),
    tuple(r.sample(OPT[:10], 3)),
    ("scores.bin", "scores.txt"),
    ("cols.bin", "cols.txt", "scores.bin", "scores.txt"),
]:
    if "rows.bin" in f and len(f) > 1 and os.environ.get("ILOGS_PLAN"):
        continue  # a forced route that locates every row one by one takes minutes; the planner itself avoids it
    X = tempfile.mkdtemp(dir=tmp)
    part = r.choice([shards, shards[:1]])
    for s in shards:
        os.makedirs(f"{X}/{s}")
        [
            os.symlink(os.path.realpath(f"{P}/{s}/{y}"), f"{X}/{s}/{y}")
            for y in os.listdir(f"{P}/{s}")
            if y not in f or s not in part
        ]
        if OLD in f and os.path.exists(f"{X}/{s}/typos.bin"):
            b = open(f"{X}/{s}/typos.bin", "rb").read()
            os.remove(f"{X}/{s}/typos.bin")
            open(f"{X}/{s}/typos.bin", "wb").write(b"iltypos1" + b[8:])
    if os.path.exists(P + "/plan"):
        os.symlink(os.path.realpath(P + "/plan"), X + "/plan")
    try:
        Y = Search(X)
    except RuntimeError as e:
        plans["refused without " + "_".join(f)] += 1
        say("without", *f, "refused:", str(e).replace(tmp, "")[:80])
        continue
    nof = {"cols.txt": ["tool", "role", "time", "session", "model", "error", "source"], "scores.txt": list(SC)}
    gone = [y for x in f for y in nof.get(x, [])]
    use = [
        x
        for x in r.sample(DONE, min(len(DONE), 90))
        if not any(f'"{g}"' in json.dumps([x[1]["where"], x[1]["by"], x[1]["rank"]]) for g in gone)
    ]
    out = []
    replay(Y, use, "without " + " ".join(f), out)
    [wrong(*x) for x in out[:3]]
    for y in gone[:1]:
        try:
            got = Y.raw(b"e", rank=y)["top"]
            if (
                part != shards and y in SC
                # as after an add() without classifiers: the events of the segment without scores are left out, and pass no
                # filter on them
            ):
                n0 = S.ix.shard_n(0) and Y.ix.without([]).with_segments(1, []).ndocs()
                full = [x for x in S.raw(b"e", rank=y, limit=D)["top"] if x >= n0][:10]
                if got != full:
                    wrong("rank with a segment without scores", f, got[:4], full[:4])
                a, b = [
                    [x for x in Z.raw(b"e", where=[y, "Gte", 0.2], limit=D)["top"] if x >= n0 or Z is Y] for Z in (S, Y)
                ]
                if a != b:
                    wrong("filter with a segment without scores", f, len(a), len(b))
            else:
                wrong("accepted without", f)
        except RuntimeError:
            pass
    for ws in ([b"error", b"file"], [b"the"]):
        a, b = S.rank_raw(ws, limit=20), Y.rank_raw(ws, limit=20)
        if list(a["top"]) != list(b["top"]):
            wrong("words without", f, ws, b["plan"], list(a["top"])[:4], list(b["top"])[:4])
    say("without", *f, "ok" if not out else "FAILED")
    del Y
shutil.rmtree(tmp)
# ---- deleted events
gone = r.choice(
    [r.sample(range(D), 300), list(range(D - 700, D)), r.sample(range(D), D // 2), list(range(r.randrange(D)))]
)
GONE[gone] = True
S.ix = ix.without(sorted(gone))
for i in range(N // 2):
    one(S, False)
for i in range(N // 12):
    word(S)
GONE[:] = True
S.ix = ix.without(list(range(D)))
for i in range(40):
    one(S, False)
say(len(gone), "deleted, then all; different", bad)
print(plans.most_common(60))
print("ok" if not bad else "FAILED", "different", bad)
sys.exit(bad > 0)
