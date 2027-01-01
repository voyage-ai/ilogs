"""Every regular expression that agents typed (queries_grep.json, not in the repository) against Python's re on all events of a small index: test_regex.py INDEX QUERIES [n]"""

import json, os, random, re, sys

import common

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ilogs_search", "builders"))
from search import Search, literals, readable, typed_regex

S = Search(sys.argv[1])
ix = S.ix
docs = common.events(ix)
Q = [x for x in json.load(open(sys.argv[2])) if x["cls"] == "regex"]
random.Random(1).shuffle(Q)
ok = bad = skip = 0
for x in Q[: int(sys.argv[3]) if len(sys.argv) > 3 else 300]:
    p = readable(x["q"])
    try:
        R = re.compile(p.encode(), re.M | (re.I if x["ic"] else 0))
        a = S.raw(regex=x["q"], ignore_case=x["ic"], limit=5, count=True)
    except (re.error, RuntimeError) as e:
        skip += 1
        print("skipped", str(e)[:90])
        continue
    m = [i for i, d in enumerate(docs) if R.search(d)]
    if a["events"] == len(m) and list(a["top"]) == m[::-1][:5]:
        ok += 1
    else:
        bad += 1
        print("DIFFERENT", a["events"], len(m), repr(p[:80]), literals(p, ix, x["ic"])[1:])
# with a filter, typed: what it leaves and what it leaves out are all matches together (the plan depends on the filter)
for x in Q[: int(sys.argv[3]) if len(sys.argv) > 3 else 300]:
    n = [
        S.raw(regex=x["q"], ignore_case=x["ic"], typed=True, threads=1, limit=0, count=True, where=w)["events"]
        for w in (None, ["bytes", "Gt", 300], ["bytes", "Lte", 300])
    ]
    ok += n[0] == n[1] + n[2]
    if n[0] != n[1] + n[2]:
        bad += 1
        print("DIFFERENT with a filter", n)
# classes with a name
for name, c in (("cntrl", rb"\x00-\x1f\x7f"), ("print", rb" -~"), ("graph", rb"!-~"), ("alpha", rb"a-zA-Z")):
    for u, v in ((b"[", b"]e"), (b"[^", b"]th"), (b"a[_", b"]+b"), (b"^[^", b"]*er"), (b"x[^y", b"]{2}")):
        m = [i for i, d in enumerate(docs) if re.search(u + c + v, d, re.M)]
        a = S.raw(regex=(u + b"[:" + name.encode() + b":]" + v).decode(), limit=5, count=True)
        if a["events"] == len(m) and list(a["top"]) == m[::-1][:5]:
            ok += 1
        else:
            bad += 1
            print("DIFFERENT class", name, u, v, a["events"], len(m))
# words between the borders of a line, typed: the shapes of words find where they can be
LINES = [
    x.replace("X", c + k)
    for c in ("[0-9a-f]", "[a-f0-9_-]", "[0-9A-Fa-f]", "[A-Z]", r"\d", r"\w", "[a-z0-9.]", "[^ ]")
    for k in ("+", "{1,3}", "{4}", "{8}", "{12}", "{40}", "{64}", "{8}-")
    for x in ("^X$", "^X", "X$", "^X ", "error|^X", r"^\s*X:", "^(X|[A-Z]{2}:)")
]
for q in random.Random(int(os.environ.get("SEED", 1))).sample(LINES, int(os.environ.get("LINES", 40))):
    R = re.compile(typed_regex(q).encode(), re.M)
    m = [i for i, d in enumerate(docs) if R.search(d)]
    a = S.raw(regex=q, typed=True, limit=5, count=True)
    if a["events"] == len(m) and list(a["top"]) == m[::-1][:5]:
        ok += 1
    else:
        bad += 1
        print("DIFFERENT line", q, a["events"], len(m))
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
# random expressions made of pieces of the events, also ignoring case, as typed, with a filter, a string or an excluded
# string next to them; ILOGS_RX=1, 2, 3 forces the other routes
r = random.Random(int(os.environ.get("SEED", 7)))
esc = lambda b: re.escape(b.decode("latin-1"))
BYTES = [["tool", "Eq", "Bash"], ["bytes", "Gt", 300]]


def lit(a, b):
    while True:
        d = r.choice(docs)
        if len(d) > 20:
            p = r.choice([0, 0, len(d) - b, *[r.randrange(len(d))] * 9])
            q = d[max(0, p) : max(0, p) + r.randrange(a, b)]
            break
    return esc(bytes(c for c in q if c < 128) or b"e")


CL = [
    r"\d",
    r"\w",
    r"\s",
    r"\S",
    r"\W",
    ".",
    "[a-z]",
    "[A-Z]",
    "[0-9a-f]",
    r"[^\"]",
    r"[^\\]",
    "[a-zA-Z0-9_.-]",
    "[,:]",
    r'[\\"]',
    "[^a-z]",
]
REP = ["*", "+", "?", "{2}", "{1,3}", "{3,}", "*?", "+?", "{0,2}"]


def piece(d):
    x = r.random()
    if x < 0.45:
        return lit(1, 9)
    if x < 0.6:
        return r.choice(CL)
    if x < 0.75:
        return r.choice(CL) + r.choice(REP)
    if x < 0.8:
        return "(?:" + lit(1, 4) + ")" + r.choice(REP)
    if x < 0.88:
        return ".*"
    if x < 0.92:
        return r.choice([r"\b", r"\b", r"\B", "^", "$", "^", "$", "$$", "(?:^)^", "(?:$){2}", "(?:^|a)^", "(?:$|e$)$"])
    if x < 0.95:
        return r.choice(
            [
                r"(?<=\w)",
                r"(?<=[,:] )",
                r"(?<=\\n)",
                r'(?=")',
                r"(?=[a-z]\d)",
                r"(?!\w)",
                r"(?<!\w)",
                r"(?=\w)",
                r"[a-z]*+",
                r"(?![a-z\"])",
                r"(?<![ ,:])",
            ]
        )
    return (
        "(" + "|".join(chain(d + 1) for _ in range(r.randrange(2, 4))) + ")" + r.choice(["", "", "", "?", "+"])
        if d < 2
        else lit(2, 5)
    )


def chain(d):
    return "".join(piece(d) for _ in range(r.choice([1, 2, 2, 3, 3, 4, 6]) if d == 0 else r.choice([1, 1, 2, 3])))


def around():  # a real place with parts of it replaced, so that long chains match
    while True:
        d = r.choice(docs)
        if len(d) > 60:
            break
    p = r.randrange(len(d) - 40)
    o = ""
    for _ in range(r.randrange(2, 6)):
        n = r.randrange(2, 9)
        o += esc(bytes(d[p : p + n])) if all(c < 128 for c in d[p : p + n]) else "." * n
        p += n
        g = r.choice([0, 0, 1, 5, 200, 3000])
        o += r.choice([".*", ".*?", "[^\\x00]*"]) if g > 5 else "." * g if g < 3 else ".{1,9}"
        p += g
    return o + r.choice(["", "", "$", r"\b"])


import signal, collections

plans = collections.Counter()  # noqa


def late(*a):
    raise TimeoutError


signal.signal(signal.SIGALRM, late)


def expect(R, ds):
    signal.alarm(4)
    try:
        return [i for i, d in enumerate(ds) if R.search(d)]
    finally:
        signal.alarm(0)


for n in range(int(os.environ.get("RND", sys.argv[3] if len(sys.argv) > 3 else 300))):
    p = r.choice(
        [
            lambda: chain(0),
            lambda: chain(0),
            around,
            lambda: "|".join(
                r.choice([lambda: chain(1), around, lambda: lit(3, 9)])() for _ in range(r.randrange(2, 7))
            ),
        ]
    )()
    ic = r.random() < 0.3
    ty = r.random() < 0.3
    kw = {}
    y = r.random()
    if y < 0.15:
        kw["where"] = r.choice(BYTES)
    elif y < 0.25:
        kw["text"] = [re.sub(r"\\(.)", r"\1", lit(1, 4))]
    elif y < 0.3:
        kw["none"] = [re.sub(r"\\(.)", r"\1", lit(2, 5))]
    try:
        q = readable(p)
        R = re.compile((typed_regex(q) if ty else q).encode(), re.M | (re.I if ic else 0))
        k = r.choice([1, 5, 10, 40])
        a = S.raw(regex=p, ignore_case=ic, typed=ty, limit=k, count=True, threads=r.choice([1, 4]), **kw)
        b = S.raw(regex=p, ignore_case=ic, typed=ty, limit=k, threads=r.choice([1, 4]), **kw)
        m = expect(R, docs)
    except (re.error, RuntimeError, TimeoutError, ValueError):
        skip += 1
        continue
    if kw:
        rest = set(S.raw(limit=len(docs), typed=ty, ignore_case=ic, **kw)["top"])
        m = [i for i in m if i in rest]
    plans[a["plan"].split(";")[-1]] += 1
    plans[b["plan"].split(";")[-1]] += 1
    if a["regex_gave_up"] or b["regex_gave_up"]:
        skip += 1
        continue
    if RANK:  # the same in the order of a classifier's score
        c = r.choice(RANK)
        z = S.raw(regex=p, ignore_case=ic, typed=ty, limit=k, rank=c, threads=r.choice([1, 4]), **kw)
        plans["score: " + z["plan"].split(";")[-1]] += 1
        w = sorted(m, key=lambda i: (-int(SC[c][i]), -i))[:k]
        if list(z["top"]) != w or list(z["scores"]) != [int(SC[c][i]) for i in w]:
            bad += 1
            print("DIFFERENT by score", c, len(m), list(z["top"])[:3], w[:3], z["plan"], repr(p[:200]), ic, ty, kw)
            continue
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
            a["regex_gave_up"],
            repr(p[:200]),
            ic,
            ty,
            kw,
        )
print(plans.most_common(12))
print("ok" if not bad else "FAILED", ok, "different", bad, "skipped", skip)
sys.exit(bad > 0)
