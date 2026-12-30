"""One open index with random add, delete, merge, tabulate and searches with filters, counts, groups, ranks and limits;
after each step the answers are compared with those of a plain loop over the events. The logs are made up, with borders of
blocks, names that are empty, long or differ in one byte, and fields that only some segments have. Three kinds of runs,
each with random switches of core/switches.hpp:
  normal   small segments
  large    60,000 events and lists of 4,000 strings, with several threads: the ways that a short search does not take
  replaced a segment goes and comes again with other names, and is searched at once: what is kept of the old one shows
  python tests/test_random.py FOLDER [SECONDS=60]
SEED: environment, 0 by default. Exit 1 at a difference; the line of the run names its seed and kind, which
  python tests/test_random.py FOLDER SECONDS KIND SEED
repeats alone, but not always with the same times of threads."""

import bisect, collections, json, os, random, re, shutil, subprocess, sys, time, traceback, warnings

W, SECONDS = os.path.abspath(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 60
KINDS = ["normal", "large", "replaced"]
if len(sys.argv) < 5:  # switches are read once in a process, so every run has its own
    first, bad = 1000 * int(os.environ.get("SEED", 0)), 0
    runs = []
    for n in range(min(24, max(3, os.cpu_count() // 4))):
        kind, seed = KINDS[n % 3], first + n
        args = [sys.executable, __file__, f"{W}_{kind}_{seed}", str(SECONDS), kind, str(seed)]
        runs.append((kind, seed, subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)))
    for kind, seed, p in runs:
        out = p.communicate()[0].decode(errors="replace")
        if p.returncode:
            bad += 1
            print(f"FAILED: kind {kind}, seed {seed}, exit {p.returncode}\n{out[-6000:]}", flush=True)
        else:
            print(out.strip().split("\n")[-1], flush=True)
    print(f"random: {len(runs)} runs, " + (f"{bad} FAILED" if bad else "ok"))
    sys.exit(bad > 0)

KIND, SEED = sys.argv[3], int(sys.argv[4])
C = os.path.dirname(os.path.abspath(__file__)) + "/.."
sys.path[:0] = [C, C + "/ilogs_search/builders", C + "/ilogs_search/builders"]  # builders: up to v14
r = random.Random(SEED)
B = lambda x: r.random() < x
if "FIX" not in os.environ:  # FIX: only the switches of the caller
    os.environ["TOTALS_ROWS"] = str(r.choice([2, 16, 64]))
    for k, p, v in [
        ("ILOGS_SMALL", 0.5, "1"),
        ("ILOGS_EXACT", 0.4, r.choice("01")),
        ("ILOGS_NOROWS", 0.15, "1"),
        ("ILOGS_NOSTARTS", 0.15, "1"),
        ("ILOGS_NONEAR", 0.15, "1"),
        ("ILOGS_NOROUTE", 0.15, "1"),
        ("ILOGS_NOPEAKS", 0.2, "1"),
        ("ILOGS_NOSHELF", 0.2, "1"),
        ("ILOGS_COPY", 0.1, "1"),
        ("ILOGS_CACHE", 0.1, "0"),
        ("ILOGS_PLAN", 0.4, str(r.randrange(1, 8))),
    ]:
        if B(p) and k not in os.environ:
            os.environ[k] = v
ENV = {
    k: v
    for k, v in os.environ.items()
    if k.startswith("ILOGS_")
    and k not in ("ILOGS_PCRE2", "ILOGS_HOME", "ILOGS_PYTHON", "ILOGS_BUILD", "ILOGS_BIN")
    or k == "TOTALS_ROWS"
}
import add, fields
from search import Search

warnings.simplefilter("ignore")
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)
WORDS = [
    "foo",
    "bar",
    "error",
    "Error",
    "timeout",
    "a",
    "b",
    "7",
    "x-1",
    "\u00e9t",
    "zebra",
    "unique",
    "lorem ipsum dolor",
    '"q"',
    "\\n",
    "retry again",
]
STR = WORDS + [
    "fo",
    "o b",
    "error timeout",
    "or",
    "e",
    "role",
    "user",
    " ",
    "ro",
    "nothere",
    "timeout error foo",
    "zzzzzzzz",
    "ipsum",
    "a b",
    "assistant",
    "\n",
    "foo bar error",
    "Bash",
]
TAGS = [f"tag{i:04d}x" for i in range(4000)]
BIG = KIND == "large"  # large base, conditions that take longer than 1.5 ms
if BIG:
    os.environ["SET_TOP"] = "200"
ODD = r.choice([1, 1, 0.05, 0])  # few events with line breaks or of a byte or two: their lists are kept
RX = [
    "^foo",
    "foo$",
    "fo+ ba",
    "err.*foo",
    "[ab]$",
    "^$",
    "\\d+",
    "(?i)error",
    "a|b",
    "zebra|unique",
    "timeout.{0,9}error",
    "\\bfoo\\b",
    "^.$",
    "x-\\d",
    "foo\nbar",
    ".",
]
FOLD = "`none` keeps its case" not in open(C + "/search.py").read()  # up to v14
BASE = r.choice([1767225600, 1767225600 + 86399, 1700000000])


def tame(n):
    return "".join(r.choice(" abcdefgh") for _ in range(n))


class Gen:
    def __init__(s):
        k = r.choice([1, 2, 5, 30, 300])
        s.src = r.choice(
            [
                ["s"],
                ["a", "A", "ab"],
                ["a", "a\0", "a\0b", "", "\u00e9", "x" * 300],
                [f"src{i}" for i in range(k)],
                [f"src{i}" for i in range(40)],
            ]
        )
        s.ses = r.choice([["s"], [f"sess{i}" for i in range(k)], [None], ["", "x", "X", "x\0"]])
        s.tools = r.choice(
            [
                ["Bash"],
                ["Bash", "bash", "Read"],
                ["Bash", "Read", "", "T\0", "\u00e9"],
                [f"tool{i}" for i in range(k + 1)],
            ]
        )
        s.model = r.choice([["m"], ["m1", "m2"], [f"m{i}" for i in range(k)]])
        s.order = r.choice(["up", "same", "down", "none", "mixed", "slow", "holes"])
        s.t = BASE
        s.plain = r.choice([0, 0.3, 0.9, 1])
        s.p_err = r.choice([0, 0.02, 0.5])
        s.run = r.choice([1, 1, 7, 200])
        s.i = 0
        s.long = r.choice([0, 0, 0.01])
        s.empty = r.choice([0, 0.02, 0.3])
        s.words = r.choice([3, 8, 30])
        s.p_run = r.choice([0, 0, 1, 0.1, 0.9])
        s.runs = r.choice([["r1"], ["r1", "r2", "R1"], [f"r{i}" for i in range(40)]])
        s.common = r.choice([None, "foo", "timeout error foo"])

    def event(s):
        if s.i % s.run == 0:
            s.now = r.choice(s.src), r.choice(s.ses), r.choice(s.model)
        s.i += 1
        c = r.random()
        text = " ".join(r.choice(WORDS) for _ in range(r.randrange(1, s.words)))
        if s.common and B(0.97):
            text += " " + s.common
        if B(0.003):
            text += " rare%d" % r.randrange(3)
        if B(0.01 * ODD):
            text = r.choice(["a", "b", "7", "foo\nbar", "ab", "\n", "\u00e9"])
        if BIG:
            if B(0.3):
                text += " " + r.choice(TAGS)
            if B(0.12):
                text += " needle"
            if B(0.3):
                text += " " + " ".join(r.choice(WORDS) for _ in range(r.choice([50, 200])))
        if c < s.empty:
            text = ""
        elif c < s.empty + s.long:
            text += tame(r.choice([300, 5000, 70000]))
        s.t += {"up": r.randrange(100), "same": 0, "down": -r.randrange(100), "slow": B(0.1), "none": 0}.get(s.order, 0)
        t = s.t if s.order not in ("mixed", "holes") else s.t + r.randrange(-90000, 90000)
        t = 0 if s.order == "none" or s.order == "holes" and B(0.3) else t
        d = {"source": s.now[0]}
        if s.now[1] is not None:
            d["session"] = s.now[1]
        if not B(s.plain) and text:
            j = {"role": r.choice(["user", "assistant", "system", "tool"]), "content": text}
            if t:
                j["timestamp"] = t
            if B(0.7):
                j["model"] = s.now[2]
            if B(0.5):
                j["tool_calls"] = [{"function": {"name": r.choice(s.tools)}} for _ in range(r.choice([1, 1, 2, 3]))]
            if B(0.3):
                j["is_error"] = B(s.p_err)
            if B(s.p_run):
                j["run"] = r.choice(s.runs)
                j["agent"] = "ag"
            text = json.dumps(j, ensure_ascii=False)
        d["text"] = text
        return d


docs, dead, sizes, done, nfile = [], set(), [], [], 0


class D:
    pass


def make(d):
    x = D()
    x.b = d["text"].encode()
    x.low = x.b.lower()
    x.tags = set(re.findall(rb"tag\d{4}x", x.b))
    x.source = fields.named(d.get("source"))
    x.session = fields.named(d.get("session"))
    x.role = x.error = x.model = x.tool = ""
    x.time = 0
    x.tools = []
    x.run = ""
    if x.b[:1] == b"{":
        x.run = json.loads(d["text"]).get("run", "")
        x.role, x.tools, x.error, x.model, x.time = fields.fields(json.loads(d["text"]))
        x.tool = x.tools[0] if x.tools else ""
    x.tools = set(x.tools) or {""}
    x.bytes = len(x.b)
    return x


RUNS = B(0.4)  # one segment names runs, others may not
first = True
last_log = None


def log(n):
    global nfile, last_log, first
    nfile += 1
    g = Gen()
    ev = [g.event() for _ in range(n)]
    f = f"{W}/{nfile:03d}.jsonl"
    if last_log and B(0.8 if KIND == "replaced" else 0.3):  # the last one again, its sources named otherwise
        names = sorted({e["source"] for e in last_log})
        to = [x[:-1] + "Q" if x else x for x in names]
        ev = [dict(e, source=dict(zip(names, to))[e["source"]]) for e in last_log]
    last_log = [dict(e) for e in ev]
    if RUNS and first:
        ev[len(ev) // 2]["text"] = json.dumps(dict(role="user", content="foo", run="r1", agent="ag"))
        first = False
    if B(0.2) and len(ev) > 2:
        ev[-1]["text"] = ""
    if B(0.1) and len(ev) > 2:
        ev[0]["text"] = ""
    with open(f, "w") as h:
        h.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in ev)
    return f, [make(e) for e in ev]


SIZE = lambda: r.choice([1, 1, 2, 3, 63, 64, 65, 200, 500, 1000, 4095, 4096, 4097, 5000, 8192])
OPS = {
    "Eq": lambda a, b: a == b,
    "NotEq": lambda a, b: a != b,
    "In": lambda a, b: a in b,
    "NotIn": lambda a, b: a not in b,
    "Lt": lambda a, b: a < b,
    "Lte": lambda a, b: a <= b,
    "Gt": lambda a, b: a > b,
    "Gte": lambda a, b: a >= b,
}


def where(depth=0):
    c = r.random()
    if depth < 3 and c < (0.35 if depth else 0.3):
        k = r.choice(["And", "Or", "Not", "And"])
        if k == "Not":
            return ["Not", where(depth + 1)]
        return [k, [where(depth + 1) for _ in range(r.choice([0, 1, 2, 2, 3] if B(0.1) else [1, 2, 2, 3]))]]
    x = r.choice(docs)
    f = r.choice(["source", "session", "role", "tool", "error", "model", "time", "time", "bytes"] + ["run"] * 4 * RUNS)
    v = getattr(x, f)
    if f in ("time", "bytes"):
        if f == "time" and B(0.4):
            v = v // 86400 * 86400 + r.choice([0, -1, 0, 86400])
        if f == "time" and B(0.2):
            v = v // 3600 * 3600 + r.choice([0, -1])
        v += r.choice([0, 0, 1, -1])
        v = r.choice([v] * 12 + [0, 1, -1, 1 << 32, (1 << 32) - 1, 1 << 40, (1 << 63) - 1])
        return [f, r.choice(["Eq", "NotEq", "Lt", "Lte", "Gt", "Gte", "Gte", "Lt"]), v]
    if f == "tool" and B(0.5):
        v = r.choice(sorted(x.tools))
    if B(0.05):
        v = r.choice(["nope", "", v.upper(), v + "\0", v[:-1]])
    op = r.choice(["Eq", "Eq", "NotEq", "In", "NotIn"])
    if op in ("In", "NotIn"):
        v = [v] + [getattr(r.choice(docs), f) for _ in range(r.randrange(4))] if B(0.95) else []
    return [f, op, v]


def passes(w, x):
    if w is None:
        return True
    if w[0] == "And":
        return all(passes(y, x) for y in w[1])
    if w[0] == "Or":
        return any(passes(y, x) for y in w[1])
    if w[0] == "Not":
        return not passes(w[1], x)
    f, op, v = w
    if f == "tool":
        y = any(t in (v if op in ("In", "NotIn") else [v]) for t in x.tools)
        return y ^ (op in ("NotEq", "NotIn"))
    return OPS[op](getattr(x, f), v)


def query():
    q = {}
    pick = lambda: (
        r.choice(STR)
        if B(0.7)
        else (lambda b: b[(a := r.randrange(len(b))) : a + r.randrange(1, 40)].decode("utf8", "ignore") or "foo")(
            r.choice(docs).b or b"foo"
        )
    )
    c = r.random()
    if c < 0.5:
        q["text"] = [pick() for _ in range(r.choice([1, 1, 1, 2, 3]))]
    elif c < 0.58:
        q["any"] = [pick() for _ in range(r.choice([2, 3]))]
    elif c < 0.75:
        q["regex"] = r.choice(RX)
    if B(0.12):
        q["none"] = [pick() for _ in range(r.choice([1, 2]))]
    if B(0.1):
        q["ignore_case"] = True
    if q.get("ignore_case") and not all(x.isascii() for k in ("text", "any", "none") for x in q.get(k, [])):
        del q["ignore_case"]
    if BIG and B(0.6):
        q = {"text": [r.choice(["needle", "needle", "foo", "error"])], "any": TAGS[: r.choice([3000, 4000, 4000])]}
        if B(0.3):
            q["none"] = ["zzz"]
    if B(0.6 if not BIG else 0.3):
        q["where"] = where()
    c = r.random()
    if c < 0.15:
        q["by"] = r.choice(["source", "role", "tool", "error", "model", "session"] + ["run"] * 4 * RUNS)
    elif c < 0.25:
        q.update(by="time", step=r.choice([1, 60, 3600, 86400, 86400, 7 * 86400, 7000]))
    elif c < 0.37:
        q["rank"] = "time"
    return q


def find(q):
    ic = q.get("ignore_case")
    f = (lambda s: s.encode().lower()) if ic else (lambda s: s.encode())
    T, A, N = (
        [f(x) for x in q.get("text", [])],
        [f(x) for x in q.get("any", [])],
        [(f if FOLD else str.encode)(x) for x in q.get("none", [])],
    )
    R = re.compile(q["regex"].encode(), re.M | (re.I if ic else 0)) if "regex" in q else None
    w = q.get("where")
    many = set(A) if len(A) > 100 else None
    out = []
    for i, x in enumerate(docs):
        if i in dead:
            continue
        b = x.low if ic else x.b
        if (
            all(t in b for t in T)
            and (not A or (many & x.tags if many else any(t in b for t in A)))
            and not any(t in (b if FOLD else x.b) for t in N)
            and (not R or R.search(x.b))
            and passes(w, x)
        ):
            out.append(i)
    return out


bad = 0
asked = 0


def report(what, q, got, want, plan=""):
    global bad
    bad += 1
    print(
        "DIFF",
        what,
        json.dumps({k: v if len(str(v)) < 600 else f"{len(v)} strings from {v[0]!r}" for k, v in q.items()}),
        "got",
        str(got)[:200],
        "want",
        str(want)[:200],
        "plan",
        str(plan)[:200],
        "sizes",
        sizes,
        "dead",
        len(dead),
        "steps",
        done[-6:],
        ENV,
        flush=True,
    )
    if bad > 12:
        finish()


def finish():
    print(f"{KIND} seed {SEED}: {asked} searches, {total} steps, {bad} different, {ENV}", flush=True)
    shutil.rmtree(W, ignore_errors=True)
    os._exit(bad > 0)


def check(S, q, w, tag):
    global asked
    group = {}
    if "by" in q:
        group = dict(
            collections.Counter(
                getattr(docs[i], q["by"]) if q["by"] != "time" else docs[i].time // q["step"] * q["step"] for i in w
            )
        )
    rank = q.get("rank")
    order = sorted(w, key=lambda i: (-docs[i].time, -i)) if rank else w[::-1]
    n = len(w)
    for k, count in r.sample(
        [
            (0, True),
            (1, False),
            (10, False),
            (10, True),
            (n, False),
            (n + 5, True),
            (max(1, n - 1), False),
            (100, False),
            (10**6, True),
            (0, False),
        ],
        3,
    ):
        th = r.choice([1, 8])
        if BIG and B(0.6):
            th, count = 8, False
        asked += 1
        if rank:
            count = False
        a = S.raw(**q, limit=k, count=count, threads=th)
        top = list(map(int, a["top"]))
        if top != order[:k]:
            report(
                tag + f" top limit={k} count={count} threads={th}",
                q,
                (len(top), [x for x in top if x not in set(w)][:5], top[:5]),
                (min(k, n), [x for x in order[:k] if x not in set(top)][:5], order[:5]),
                a["plan"],
            )
        if rank and list(a["scores"]) != [docs[i].time for i in order[:k]]:
            report(tag + " scores", q, a["scores"][:5], [docs[i].time for i in order[:5]], a["plan"])
        if not rank and a["events"] != n and (count or "by" in q or a["events"] >= 0):
            report(tag + f" events limit={k} count={count} threads={th}", q, a["events"], n, a["plan"])
        if "by" in q and not rank:
            G = {x: int(y) for x, y in a["groups"].items()}
            if G != group:
                ks = [x for x in set(G) | set(group) if G.get(x) != group.get(x)]
                report(
                    tag + f" groups limit={k} count={count} threads={th}",
                    q,
                    {x: G.get(x) for x in ks},
                    {x: group.get(x) for x in ks},
                    a["plan"],
                )
    if not rank and "by" not in q:
        if B(0.3):
            x = S.all_events(typed=False, threads=r.choice([1, 8]), **q).tolist()
            if x != w:
                report(tag + " all_events", q, len(x), n)
        if B(0.2):
            k = r.choice([1, 5, max(1, n)])
            x = S.oldest(typed=False, limit=k, threads=r.choice([1, 8]), **q).tolist()
            if x != w[:k]:
                report(tag + f" oldest {k}", q, x[:5], w[:5])


total = 0


def step(S):
    global docs, dead, sizes, total
    total += 1
    what = r.choices(
        ["add", "delete", "merge", "drop", "tabulate", "same", "query", "all", "fail", "twice", "readd"],
        [6, 5, 1, 2, 3, 2, 1, 0.2, 0.5, 3, 1.5] if KIND != "replaced" else [5, 3, 1, 1, 5, 0, 0, 0.1, 0, 3, 8],
    )[0]
    if len(docs) > (90000 if BIG else 25000) and what == "add":
        what = "delete"
    done.append(what)
    if what == "twice":
        q = dict(regex=r.choice(["foo$", "[ab]$", "^foo", "^.$", "foo\nbar", "a|b", "err.*foo"]))
        for _ in range(5):
            w = find(q)
            a = S.raw(**q, limit=5, count=True, threads=1)
            if a["events"] != len(w) or list(map(int, a["top"])) != w[::-1][:5]:
                report("twice", q, (a["events"], a["top"]), (len(w), w[::-1][:5]), a["plan"])
            for x in r.sample(w, min(len(w), 2)):
                S.delete([x])
                dead.add(x)
    if what == "readd" and len(sizes) > 0:  # the last segment goes, and comes again with other names
        n = sizes[-1]
        b = len(docs) - n
        if n > 20:
            if "ILOGS_NOROWS" not in os.environ and B(0.7):
                S.tabulate(threads=4)
            S.delete(range(b, len(docs)))
            S.merge(threads=4, last=1, drop=True)
            g = {d for d in dead if d >= b}
            dead -= g
            del docs[b:]
            sizes.pop()
            f, t = log(n)
            S.add(f, threads=4)
            docs += t
            sizes.append(len(t))
            os.remove(f)
            for q in (
                {"by": "source"},
                {"text": ["error"], "by": "source"},
                {"text": ["a"], "where": ["source", "Eq", docs[-1].source]},
            ):
                check(S, q, find(q), "readd")
    if what == "add":
        f, t = log(SIZE())
        S.add(f, threads=4)
        docs += t
        sizes.append(len(t))
        os.remove(f)
        done[-1] += str(len(t))
    elif what == "delete":
        k = r.choice([1, 1, 5, 200])
        x = {r.randrange(len(docs)) for _ in range(k)}
        if B(0.2):
            x = {len(docs) - 1}
        if B(0.1):
            x = {0}
        if B(0.1) and sizes:
            x = set(range(len(docs) - sizes[-1], len(docs)))
        n = S.delete(x)
        assert n == len(x - dead), ("delete", n)
        dead |= x
    elif what == "query":
        q = query()
        [q.pop(k, 0) for k in ("by", "step", "rank")]
        w = find(q)
        if q and len(w) < len(docs) / 3:
            S.delete(typed=False, **q)
            dead |= set(w)
    elif what == "all" and len(docs) < 9000:
        S.delete(range(len(docs)))
        dead |= set(range(len(docs)))
    elif what == "fail":
        try:
            S.delete([len(docs)])
        except RuntimeError:
            pass
        else:
            assert 0, "deleted"
    elif what in ("merge", "drop"):
        last = r.choice([0, 1, 2, 3])
        m = sizes[-last:] if last else sizes[:]
        begin = len(docs) - sum(m)
        gone = {d for d in dead if d >= begin} if what == "drop" else set()
        S.merge(threads=4, last=last, drop=what == "drop")
        if len(m) > 1 or gone:
            left = sum(m) - len(gone)
            sizes[len(sizes) - len(m) :] = [left] * (left > 0)
            docs = [x for i, x in enumerate(docs) if i not in gone]
            g = sorted(gone)
            dead = {d - bisect.bisect(g, d) for d in dead - gone}
    elif what == "tabulate" and "ILOGS_NOROWS" not in os.environ:
        S.tabulate(threads=4, new=B(0.2))
    assert S.ix.ndocs() == len(docs), ("ndocs", S.ix.ndocs(), len(docs))


end = time.time() + SECONDS
try:
    while time.time() < end:
        first = True
        nfile = 0
        docs, dead, sizes, done = [], set(), [], []
        shutil.rmtree(W)
        os.makedirs(W)
        f, docs = log(60000 if BIG else SIZE())
        add.build([f], W + "/index", 4, several=True)
        done.append(f"base{len(docs)}")
        dirs = dict(new_dir=W + "/new", threads=4)
        S = Search(W + "/index", ram=B(0.5), **dirs)
        old = [query() for _ in range(6)]
        for _ in range(r.choice([3, 25])):
            qs = [r.choice(old) for _ in range(5)] + [query() for _ in range(12)]
            old = (old + qs[-3:])[-30:]
            again = Search(W + "/index", ram=B(0.5), **dirs) if B(0.3) else None
            for q in qs:
                w = find(q)
                check(S, q, w, "open")
                if again:
                    check(again, q, w, "again")
            if B(0.2):
                two = [q for q in qs if "rank" not in q and "by" not in q]
                for q, a in zip(two, S.many([dict(q, count=True, limit=7) for q in two], threads=8, raw=True)):
                    w = find(q)
                    if list(map(int, a["top"])) != w[::-1][:7] or a["events"] != len(w):
                        report("many", q, (a["events"], a["top"]), (len(w), w[::-1][:7]), a["plan"])
            if time.time() > end:
                break
            step(S)
        del S
except Exception as e:
    bad += 1
    print("ERROR", SEED, done, sizes, ENV, repr(e)[:1500])
    traceback.print_exc()
finish()
