"""Long strings with typos (up to 64 bytes, a word of the machine) against brute force: the event holds a piece that
differs from the string by at most so many bytes put in, left out or changed.   python tests/test_fuzzy_long.py WORKDIR"""

import json, os, random, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE + "/..", HERE + "/../ilogs_search/builders"]
from add import build
from search import Search


def distance(p, t):
    """of p to the nearest piece of t"""
    row = list(range(len(p) + 1))
    best = row[-1]
    for c in t:
        last, row[0] = row[0], 0
        for j, x in enumerate(p, 1):
            last, row[j] = row[j], min(last + (x != c), row[j] + 1, row[j - 1] + 1)
        best = min(best, row[-1])
    return best


work = sys.argv[1]
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)
r = random.Random(int(os.environ.get("SEED", 1)))
BYTES = "abcdefgh 0123=/"


def changed(s, n):
    for _ in range(n):
        i, c = r.randrange(len(s)), r.choice(BYTES)
        s = r.choice([s[:i] + c + s[i:], s[:i] + s[i + 1 :], s[:i] + c + s[i + 1 :]])
    return s


base = ["".join(r.choice(BYTES) for _ in range(90)) for _ in range(12)]
base += ["ab" * 45, "a" * 90, ("0123" * 23)[:90]]
docs = [
    r.choice(["", "x ", "abc=" * 4]) + changed(r.choice(base), r.randrange(5)) + r.choice(["", " y"])
    for _ in range(600)
]
with open(work + "/a.jsonl", "w") as f:
    f.writelines(json.dumps({"text": d, "source": "s"}) + "\n" for d in docs)
build([work + "/a.jsonl"], work + "/index", 4, several=True)
found = asked = 0
for typed in (True, False):
    S = Search(work + "/index", new_dir=work + "/new", threads=2)
    texts = [S.ix.doc_text(i).decode() for i in range(S.ix.ndocs())]
    for m in (9, 31, 32, 33, 62, 63, 64):
        for typos in (1, 2):
            for _ in range(5):
                b = r.choice(base)
                i = r.randrange(len(b) - m + 1)
                q = (changed(b[i:], r.randrange(typos + 1)) + b)[:m]
                want = sum(distance(q, t) <= typos for t in texts)
                got = S.search(fuzzy=q, typos=typos, typed=typed, count=True)["events"]
                assert got == want, f"WRONG: {m} bytes, {typos} typos: {got} events, not {want}"
                found, asked = found + (want > 0), asked + 1
print("ok", asked, "strings, with matches:", found)
