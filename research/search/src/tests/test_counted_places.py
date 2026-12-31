"""Where a match lies ("match" of a snippet) for expressions with counted repeats, on made-up events, against Python's re.
They begin and end with a letter or digit, so nothing of them is left out: what is shown has to be a match, none may end
before it, and none may begin later and end there. Three times: as it is, with the loop of query/regex/gaps.hpp always
and never.   SEED=1 python tests/test_counted_places.py FOLDER [EXPRESSIONS=40]"""

import json
import os
import random
import re
import subprocess
import sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders"]
W, COUNT = os.path.abspath(sys.argv[1]), int((sys.argv[2:] or [40])[0])
r = random.Random(int(os.environ.get("SEED", 1)))
LETTERS = ["a", "b", "c", "a", "b", "é", " ", "\n", "-", "7", "_"]
CLASSES = ["[^c]", "[ab]", ".", r"[^\n]", r"\w", "[^7]", r"[\s\S]", r"\S", "[a-c]"]
T = ["".join(r.choice(LETTERS[: r.choice([3, 5, 11])]) for _ in range(r.choice([5, 40, 400, 1500]))) for _ in range(1500)]
T += [("7" + "".join(r.choice("ab") for _ in range(4000)) + "c") for _ in range(40)]


def count():
    a = r.choice([0, 0, 1, 8, 20, 63, 64, 65, 100, 128])
    return r.choice(["{%d,%d}" % (a, a + r.choice([8, 30, 64, 200])), "{%d}" % max(a, 8), "{%d,}" % max(a, 8)])


def expression():
    middle = ["a", "b", "c", "(?:ab|c)", r"\b", r"\d", "-?"]
    x = r.choice("abc7") + r.choice(CLASSES) + count()
    if r.random() < 0.5:
        x += r.choice(middle) + r.choice(CLASSES) + count()
    return x + r.choice(["", r"\b", r.choice(middle)]) + r.choice("abc7")


def main():
    from search import Search

    S = Search(W + "/index")
    seen = bad = 0
    LONG = r"7[ab]{0,900}a[ab]{300}[ab]*c"  # makes many states in both directions, and only the last c is an end
    for x in [LONG, *(expression() for _ in range(COUNT))]:
        for hit in S.search(regex=x, limit=30, snippet=6000)["hits"]:
            t = T[hit["id"]].encode()
            if len(t) > 3000 and x != LONG:  # too long for Python
                continue
            seen += 1
            assert hit["snippet"].encode() == t
            a, b = (len(hit["snippet"][:i].encode()) for i in hit["match"])
            if x == LONG:
                ok = (a, b) == (0, len(t))
            else:
                ends = lambda e: re.compile(b"(?:" + x.encode() + b")(?=[\\s\\S]{%s}\\Z)" % e)
                here = ends(b"%d" % (len(t) - b))
                ok = here.match(t, a) and not any(here.match(t, k) for k in range(a + 1, b))
                ok = ok and not ends(b"%d," % (len(t) - b + 1)).search(t)
            if not ok:
                bad += 1
                print("WRONG", x, "event", hit["id"], "of", len(t), "bytes, shown", a, b) if bad < 5 else None
    print(os.environ.get("ILOGS_GAPS", "as it is"), COUNT, "expressions,", seen, "places,", bad, "wrong")
    return bad


if "PLACES_CHILD" in os.environ:
    sys.exit(main() != 0)
from add import build  # noqa: E402

os.makedirs(W, exist_ok=True)
with open(W + "/logs.jsonl", "w") as f:
    f.writelines(json.dumps({"text": t, "source": "a"}) + "\n" for t in T)
build([W + "/logs.jsonl"], W + "/index", 4, 0, (), several=True)
failed = 0
for mode in ({}, {"ILOGS_GAPS": "2"}, {"ILOGS_GAPS": "0"}):
    env = dict(os.environ, PLACES_CHILD="1", **mode)
    failed += subprocess.run([sys.executable, os.path.abspath(__file__), *sys.argv[1:]], env=env).returncode != 0
print("FAILED" if failed else "ok")
sys.exit(failed != 0)
