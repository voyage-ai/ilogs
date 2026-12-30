"""all_events() and oldest() against raw(), and the notice for an expression that is searched as plain text.

  python tests/test_all_events.py INDEX [N]     from search/; SEED as for the other tests

For random queries of every kind: all_events() must be the events that raw(count=True, limit=all) gives, ascending, as
many as count() says, and oldest(k) its first k."""

import os, random, sys, warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
import common
from search import Search

S = Search(sys.argv[1], threads=4)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 150
r = random.Random(int(os.environ.get("SEED", 1)))
docs = common.events(S.ix)
tools = [t for t in S.count(by="tool") if t]


def piece(lo=3, hi=12):
    d = docs[r.randrange(len(docs))]
    if len(d) < lo:
        return "the"
    a = r.randrange(len(d) - lo + 1)
    return d[a : a + r.randint(lo, hi)].decode("utf-8", "ignore") or "the"


def query():
    kind = r.choice(["text", "text", "two", "any", "none", "regex", "regex", "fuzzy", "where", "icase"])
    q = {"typed": False}
    if kind == "text":
        q["text"] = piece(2, 8)
    elif kind == "two":
        q["text"] = [piece(3, 5), piece(3, 5)]
    elif kind == "any":
        q["any"] = [piece(), piece(), piece()]
    elif kind == "none":
        q["text"], q["none"] = piece(2, 4), [piece(3, 5)]
    elif kind == "regex":
        a = "".join(c if c.isalnum() else "." for c in piece(4, 8))
        plain = lambda x: "".join(c if c.isalnum() else "." for c in x)
        a = plain(piece(4, 8))
        q["regex"] = r.choice([a, a[:2] + r"\w+" + a[-2:], "(" + a + "|" + plain(piece(3, 5)) + ")"])
    elif kind == "fuzzy":
        q["fuzzy"] = "".join(c for c in piece(8, 12) if c.isalnum() or c == " ") or "error"
        if len(q["fuzzy"]) < 6:
            q["fuzzy"] = "connection"
    elif kind == "icase":
        q["text"], q["ignore_case"] = piece(4, 8), True
    if kind == "where" or r.random() < 0.25:
        q.setdefault("text", piece(2, 5))
        q["where"] = ["tool", "Eq", r.choice(tools)] if tools and r.random() < 0.7 else ["bytes", "Gte", 300]
    return q


total = with_events = 0
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for i in range(n):
        q = query()
        try:
            want = S.raw(limit=len(docs), count=True, **q)
        except (RuntimeError, ValueError):
            continue
        got = S.all_events(**{k: v for k, v in q.items()})
        assert got.dtype == np.uint64 and (np.diff(got.astype(np.int64)) > 0).all(), ("order", q)
        assert got.tolist() == want["top"][::-1], ("events", q, len(got), len(want["top"]))
        assert len(got) == want["events"] == S.count(**q), ("count", q)
        k = r.choice([1, 3, 10, 1000])
        assert S.oldest(limit=k, **q).tolist() == got[:k].tolist(), ("oldest", q, k)
        total += 1
        with_events += len(got) > 0
# an expression that no engine accepts
bad = "a(b[c"
for call in (S.search, S.raw):
    x = call(regex=bad)
    assert x.get("regex_as_text") is True, call
    assert "regex_as_text" not in call(regex="a.c") and "regex_as_text" not in call("abc")
    assert "regex_as_text" not in call(regex=r"a\(b"), "read as grep, not as text"
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    c = S.count(regex=bad)
    assert (
        any("plain text" in str(x.message) for x in w) and c == S.count("a(b[c", typed=False) or c == S.count("a(b[c")
    )
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    S.count(regex="a.c"), S.count("abc")
    assert not w
assert S.many([dict(regex=bad)])[0].get("regex_as_text") is True
print(f"ok {total} queries, {with_events} with events")
