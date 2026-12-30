"""Pieces of 15 to 60 characters cut from the messages in events as a person reads them (JSON decoded): how often a search finds them as typed, and with the stored forms (search.forms).
python scripts/eval_typed.py INDEX [n]"""

import json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from search import Search, forms

S = Search(sys.argv[1])
r = random.Random(3)
N = S.ix.ndocs()
n = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
got = []


def strs(x):
    if isinstance(x, str):
        yield x
    for v in x.values() if isinstance(x, dict) else x if isinstance(x, list) else ():
        yield from strs(v)


while len(got) < n:
    d = S.ix.doc_text(r.randrange(N))
    try:
        x = json.loads(d)
    except ValueError:
        x = d.decode("utf-8", "replace")
    L = [y for y in strs(x) if len(y) > 30]
    if not L:
        continue
    y = r.choice(L)
    p = r.randrange(len(y) - 20)
    q = y[p : p + r.randrange(15, 60)]
    f = lambda **k: S.raw(limit=1, count=True, **k)["events"] > 0
    got.append(
        (
            f(text=q.encode("utf-8", "replace")),
            f(any=forms(q.encode("utf-8", "replace").decode())),
            '"' in q or "\n" in q or "\\" in q,
        )
    )
m = lambda i, s=got: round(sum(x[i] for x in s) / len(s), 3)
print(
    {
        "pieces": n,
        "with a quote, line break or backslash": m(2),
        "found as typed": m(0),
        "found with stored forms": m(1),
    }
)
