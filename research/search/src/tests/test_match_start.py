"""Expressions with \\K, \\e and \\cA, which Python's parser does not know: the events that PCRE2 finds with the expression as it is
typed, and with the index, not by reading all events.  SEED=1 python tests/test_match_start.py FOLDER [EXPRESSIONS=300]"""

import json
import os
import random
import sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders", H + "/tests"]
W, COUNT = os.path.abspath(sys.argv[1]), int((sys.argv[2:] or [300])[0])
sys.argv = sys.argv[:1] + [W]
from add import build  # noqa: E402
from rxparse import as_python  # noqa: E402
from search import Search  # noqa: E402
from test_across import pcre2  # noqa: E402

r = random.Random(int(os.environ.get("SEED", 1)))
os.makedirs(W, exist_ok=True)
pieces = [
    "port ",
    "id=",
    "x",
    "[0-9]+",
    "[a-c]",
    r"\d",
    r"\w+",
    " ",
    "a*",
    "b?",
    "(?:ab|c)",
    "(x|yz)+",
    "c{2}",
    r"\e",
    r"\cA",
    r"\cc",
    "^",
    "$",
    r"\b",
]
words = ["port ", "id=", "x", "yz", "ab", "c", "cc", "7", "80", " ", "\x1b", "\x01", "\x03", "\n", "b", "K", "e", "\\K"]
T = ["".join(r.choice(words) for _ in range(r.randint(1, 14))) for _ in range(2000)]
with open(W + "/logs.jsonl", "w") as f:
    f.writelines(json.dumps({"text": t}) + "\n" for t in T)
build([W + "/logs.jsonl"], W + "/index", 8, 0, (), several=True)
S, match, texts, seen, changed = Search(W + "/index"), pcre2(), [t.encode() for t in T], 0, 0
while seen < COUNT:
    x = [r.choice(pieces) for _ in range(r.randint(1, 5))]
    for _ in range(r.choice([1, 1, 2])):
        x.insert(
            r.randint(0, len(x)),
            r.choice([r"\K", r"\K", r"\K", r"\\K", "|", "(?:" + r.choice(["a", "7"]) + r"\K|x)", r"[\e7]"]),
        )
    x, ic = "".join(x), r.random() < 0.2
    try:
        want = match(x, ic, texts)
    except AssertionError:  # PCRE2 does not accept it
        continue
    seen += 1
    changed += as_python(x) != x
    got = sorted(S.raw(regex=x, ignore_case=ic, limit=len(T))["top"])
    assert got == want, (x, ic, as_python(x), len(got), len(want), sorted(set(got) ^ set(want))[:3])
    assert S.raw(regex=x, ignore_case=ic, limit=0, count=True)["events"] == len(want), (x, ic)
for x in (r"\cA", r"port \K[0-9]+", r"\exy", r"\cite", r"a\cc[^}]+c"):  # not by reading all events
    assert "scan" not in S.raw(regex=x, limit=0, count=True)["plan"], (x, S.raw(regex=x, limit=0, count=True)["plan"])
print("ok", seen, "expressions,", changed, "read another way")
