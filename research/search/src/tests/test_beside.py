"""The newest events that match an expression and other conditions beside it, against Python's re: test_beside.py INDEX [N]
(a small index; SEED). The sets of events of the strings beside an expression are met with those of its matches (ZoneWalk::beside).
Expressions and strings are drawn from the events themselves, so that all combinations of frequent and rare occur"""

import os
import random
import re
import sys

import common
from search import Search, typed_regex

S = Search(sys.argv[1])
N = int(sys.argv[2]) if len(sys.argv) > 2 else 400
r = random.Random(int(os.environ.get("SEED", 1)))
docs = common.events(S.ix)
FILTERS = [None, None, ["bytes", "Gt", 300], ["bytes", "Lte", 300], ["tool", "Eq", "Bash"]]
SETS = {
    str(w): sorted(map(int, S.raw(where=w, limit=len(docs), count=True)["top"])) if w else range(len(docs))
    for w in FILTERS
}
WORD = re.compile(rb"[A-Za-z0-9_]{2,12}")


def word():
    while True:
        m = WORD.findall(r.choice(docs))
        if m:
            w = r.choice(m).decode()
            return w[: r.randrange(2, 13)]


def expression():
    a, b = word(), word()
    form = r.randrange(12)
    return [
        lambda: f"{a}|{b}",
        lambda: f"{a}.*{b}",
        lambda: rf"\b{a}\b",
        lambda: f"{a}[a-z_]*",
        lambda: f"^{a}|{b}$",
        lambda: rf"{a}\s+\w+",
        lambda: f"({a}|{b})[^a-z]",
        lambda: f"(?i){a}",
        lambda: rf"{a}(?!\w)",
        lambda: rf"(?<!\w){a}|{b}\d",
        lambda: r"^\s*[A-Za-z_]+\s*[:=]",
        lambda: f"[0-9a-f]{{{r.choice((4, 8, 12))}}}|{a}",
    ][form]()


ok = bad = 0
for i in range(N):
    q, how = expression(), r.randrange(4)
    text = [word()] if how in (0, 3) else []
    some = [word() for _ in range(r.randrange(1, 4))] if how in (1, 3) else []
    none = [word()] if how == 2 or r.random() < 0.2 else []
    try:
        p = re.compile(typed_regex(q).encode(), re.M)
    except re.error:
        continue
    has = lambda d, x: x.encode() in d
    match = [
        n
        for n, d in enumerate(docs)
        if all(has(d, x) for x in text)
        and (not some or any(has(d, x) for x in some))
        and not any(has(d, x) for x in none)
        and p.search(d)
    ]
    w = r.choice(FILTERS)
    match = sorted(set(match) & set(SETS[str(w)]), reverse=True)
    for k in (1, 10, 100):
        a = S.raw(text, regex=q, any=some, none=none, where=w, typed=True, limit=k, threads=r.choice((1, 1, 8)))
        if list(map(int, a["top"])) == match[:k]:
            ok += 1
        else:
            bad += 1
            if bad < 13:
                print("DIFFERENT", q, text, some, none, w, k, a["plan"], len(a["top"]), "of", len(match))
print("ok", ok, "different", bad)
sys.exit(bad > 0 or not ok)
