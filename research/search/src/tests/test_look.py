"""Expressions with lookarounds of any length, back references, atomic groups, possessive quantifiers and flags in groups, against Python's re on a small index: test_look.py INDEX [n]. ILOGS_RX=5: only the automaton"""

import collections, os, random, re, signal, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from search import Search, readable, typed_regex

S = Search(sys.argv[1])
ix = S.ix
docs = [d for s in range(ix.num_shards) for d in ix.text_slice(s, 0, ix.shard_n(s) - 1).split(b"\xff")[1:]]
r = random.Random(int(os.environ.get("SEED", 7)))
ok = bad = skip = 0
plans = collections.Counter()
N = len(docs)
ROLE = list(S.raw(by="role", limit=0)["groups"])
WHERE = [None, None, None, ["tool", "Eq", "Bash"], ["bytes", "Gt", 300]]


def word():
    while True:
        d = r.choice(docs)
        if len(d) < 13:
            continue
        p = r.randrange(len(d) - 9)
        q = d[p : p + r.choice([1, 2, 3, 4, 5, 6, 8])]
        if all(31 < c < 127 for c in q):
            return re.escape(q.decode())


CL = [r"\d", r"\w", r"\s", "[a-z]", "[0-9a-f]", r"[^\"]", ".", r"\W", r"\b", "^", "$", r"\d\d:\d\d"]


def small():
    return r.choice(
        [
            word,
            word,
            word,
            lambda: r.choice(CL),
            lambda: word() + "|" + word(),
            lambda: word() + r.choice(CL),
            lambda: r.choice(CL) + word(),
            lambda: "(?:" + word() + r")\b",
            lambda: word() + ".*" + word(),
        ]
    )()


def look(d=0):
    return (
        r.choice(["(?=", "(?=", "(?!", "(?!"])
        + r.choice([".*", ".*", ".*", "", "", r"\w*", ".{0,9}", '[^"]*'])
        + "(?:"
        + small()
        + ")"
        + (look(d + 1) if d < 2 and r.random() < 0.2 else "")
        + r.choice(["", "", "", ".*$", r"\b"])
        + ")"
    )


def expr():
    a, b, c = "(?:" + small() + ")", word(), word()
    k = r.randrange(13)
    if r.random() < 0.06:
        return (
            r.choice(["", "^"])
            + f"({r.choice('=!')}.*{b}|.*{small()})".replace("(", "(?", 1)
            + r.choice([look(), f"(?=.*{c})", ".*" + c, ""])
        )
    if r.random() < 0.06:
        x = next((y for y in iter(word, 0) if len(y) > 2 and y.isalnum()))
        return f"{x}[^{x[r.randrange(1, len(x))]}]*" + r.choice([c, a, r"\d\b"])
    if k == 0:
        return "".join(look() for _ in range(r.randrange(1, 4)))
    if k == 1:
        return "^" + "".join(look() for _ in range(r.randrange(1, 4))) + r.choice(["", ".*" + a, a, ".*"])
    if k == 2:
        return (
            "^"
            + "".join(
                r.choice(["(?=.*", "(?!.*"]) + r.choice([word(), word(), small()]) + ")"
                for _ in range(r.randrange(1, 4))
            )
            + r.choice(["", ".*" + b, ".*" + a, ".*$"])
        )
    if k == 3:
        return b + look() + r.choice(["", ".*" + c, r"\w+", a])
    if k == 4:
        return f"^((?!{a}).)*$" if r.random() < 0.5 else f"{b}(?:(?!{a}).)*{c}"
    if k == 5:
        return f"({b}|{c})" + r.choice([r"\W+", ".*", "", " "]) + r"\1" + r.choice(["", a])
    if k == 6:
        return r.choice(
            [r"(\w{3,}) \1", r"(['\"])" + b + r"\1", r"(\w)\1\1", r"(?P<q>\w+)=(?P=q)", f"({b})?{c}" + r"(?(1)\w|\d)"]
        )
    if k == 7:
        return f"(?>{a}|{b}|{c})" + r.choice([r"\s+", r"\w", ""]) + r.choice(["", a])
    if k == 8:
        return (
            b
            + r.choice([r"(?:\s?\w+){0,3}+", r"\w++", r"(?:\w|,)*+", r"\w{2,4}+", "(?:ab?)?+"])
            + r.choice([c, a, r"\s"])
        )
    if k == 9:
        return (
            r.choice(["(?<!", "(?<="])
            + r.choice([b, c, r"\w\w", "[^a-e]" + word(), word() + r"\d"])
            + ")"
            + r.choice([a, b])
            + r.choice(["", look()])
        )
    if k == 10:
        return f"(?i:{a}){c}" if r.random() < 0.5 else f"{b}(?s:.){c}|(?-i:{a}){b}"
    if k == 11:
        return "|".join(
            r.choice([lambda: word() + look(), lambda: look() + word(), word, lambda: "^" + look()])()
            for _ in range(r.randrange(2, 4))
        )
    return f"{a}{r.choice(['.{0,1500}', '.{5,2000}?', '.*?'])}{b}{look()}"


def late(*a):
    raise TimeoutError


signal.signal(signal.SIGALRM, late)


def expect(R):  # Python needs very long for some
    signal.alarm(3)
    try:
        return [j for j, d in enumerate(docs) if R.search(d)]
    finally:
        signal.alarm(0)


for i in range(int(sys.argv[2]) if len(sys.argv) > 2 else 300):
    p = expr()
    ic = r.random() < 0.3
    ty = r.random() < 0.4
    kw = {}
    w = r.choice(WHERE)
    if w:
        kw["where"] = w
    if r.random() < 0.1:
        kw["text"] = [r.choice(["a", "e", "th", "0"])]
    if r.random() < 0.1:
        kw["none"] = [r.choice(["zz", "Q", "the ", "0"])]
    try:
        q = readable(p)
        R = re.compile((typed_regex(q) if ty else q).encode("latin-1"), re.M | (re.I if ic else 0))
        T = r.choice([1, 4])
        o = dict(regex=p, ignore_case=ic, typed=ty, threads=T, **kw)
        y = [S.raw(limit=5, count=True, **o), S.raw(limit=5, **o), S.raw(limit=0, by="role", **o), S.raw(limit=60, **o)]
        m = expect(R)
    except (re.error, RuntimeError, ValueError, TimeoutError):
        skip += 1
        continue
    if kw:
        rest = set(S.raw(limit=N, ignore_case=ic, typed=ty, **kw)["top"])
        m = [j for j in m if j in rest]
    for x in y:
        plans[x["plan"].split(";")[-1]] += 1
    if any(x["regex_gave_up"] for x in y):
        skip += 1
        print("gave up")
        continue
    if (
        y[0]["events"] == len(m) == sum(y[2]["groups"].values())
        and list(y[0]["top"]) == m[::-1][:5] == list(y[1]["top"])
        and list(y[3]["top"]) == m[::-1][:60]
    ):
        ok += 1
    else:
        bad += 1
        print(
            "DIFFERENT",
            [x["events"] for x in y],
            sum(y[2]["groups"].values()),
            len(m),
            [x["plan"] for x in y],
            *([repr(p)] if os.environ.get("SHOW") else []),
            len(p),
            ic,
            ty,
            kw,
        )
print(plans.most_common(8))
print("ok" if not bad else "FAILED", ok, "different", bad, "skipped", skip)
sys.exit(bad > 0)
