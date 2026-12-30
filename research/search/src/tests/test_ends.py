"""Expressions that can match at the end of an event without a byte of their own (\\b$), on so many events that the shapes
of words are asked first (more than 50,000: Runner::shape_first), and strings before \\Z, against Python's re.
  SEED=1 python tests/test_ends.py FOLDER [EVENTS=51500]"""

import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../ilogs_search/builders")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../ilogs_search/builders")  # up to v14
from add import build
from search import Search

W, N = os.path.abspath(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 51500
r = random.Random(int(os.environ.get("SEED", 1)))
WORDS = ["alpha", "beta", "gamma", "delta", "x1", "run", "stop"]
ENDS = ["", ".", "", " 12", "!", " "]
END = [r"\b$", r"\w*\b$", r"\s*\b$", r"^\w*$", r"(?:b|\b)$", r"\w*$", r"^$", r"\W\b$", r"\B$", r"\b\w*$", r"(?:\b|\.)$"]
END += [r"(\b|\B)$", r"^(\w+ )*\w*$", r"(a|b)*$", r"[.]?$", r"^\w*\b$", r"\d*\b$", r"\W?\b$"]
END += [r"\w+\d\b", r"\b\d+\b", r"\b\w{7}\b", r"\b[a-z]+\b"]  # these are answered by the shapes, and rightly


def text(i):
    if i % 97 == 0:
        return ""
    return " ".join(
        r.choice(WORDS) + r.choice(["", str(r.randrange(999))]) for _ in range(r.randrange(1, 9))
    ) + r.choice(ENDS)


os.makedirs(W, exist_ok=True)
T = [text(i) for i in range(N)]
with open(W + "/ends.jsonl", "w") as f:
    for i, t in enumerate(T):
        f.write(json.dumps({"text": t, "source": "ab"[i % 2]}) + "\n")
build([W + "/ends.jsonl"], W + "/index", 8, 0, (), several=True)
S = Search(W + "/index")
bad = shapes = 0
for x in END:
    X = re.compile(x)
    # (Python's \B does not match in an empty text, PCRE2's does)
    want = [i for i, t in enumerate(T) if X.search(t) or (not t and r"\B" in x)][::-1]
    for threads in (1, 4):
        for how in (
            dict(count=True, limit=0),
            dict(count=True, limit=10),
            dict(limit=10),
            dict(limit=1),
            dict(limit=10, where=("source", "Eq", "a"), count=True),
        ):
            y = [i for i in want if i % 2 == 0] if "where" in how else want
            a = S.raw(regex=x, threads=threads, **how)
            shapes += "shapes" in a["plan"]
            if list(map(int, a["top"])) != y[: how["limit"]] or (how.get("count") and a["events"] != len(y)):
                bad += 1
                print("DIFFERENT", x, how, a["plan"], a["events"], "of", len(y))
print(f"{len(END)} expressions, {N} events, {shapes} searches by the shapes, {bad} different")

# Strings before \Z, which holds at fewer places than $: only at the end, or before the last line break. (Python's \Z
# is only the end)
PARTS = ["a", "b", "xa", "q", "\n", "\n", "a\n", "done", "\n\n", " "]
T = ["".join(r.choice(PARTS) for _ in range(r.randrange(8))) for _ in range(3000)]
with open(W + "/strings.jsonl", "w") as f:
    f.writelines(json.dumps({"text": t, "source": "a"}) + "\n" for t in T)
build([W + "/strings.jsonl"], W + "/strings", 8, 0, (), several=True)
S = Search(W + "/strings")
LAST = [
    r"a\Z",
    r"(a|q)\Z",
    r"[a]\Z",
    r"xa\Z|a\Z",
    r"done\Z",
    r"\A(a|b)\Z",
    r"\Adone\Z",
    r"(?:a\Z)|(?:\Ab)",
    r"b(a\Z|q)",
]
LAST += [r"(?<!\w)\A[abd](?<!run)", r"(?<!\w)\Aa(?!.*run)", r"\w[ \n](?!\w)\Z(?<!run)"]
LAST += [r"\w\Z", r"a\s*\Z", r"a\Z|q", r"\Aa", r"(\Aa|b)", r"\A(?:xa)?\Z", r"(a\Z)?b", r"a$", r"(a|q)$"]
wrong = 0
for x in LAST:
    X = re.compile(x.replace(r"\Z", r"(?=\n?\Z)"), re.M)
    want = [i for i, t in enumerate(T) if X.search(t)][::-1]
    for how in (dict(count=True, limit=20), dict(limit=20), dict(rank="time", limit=20)):
        a = S.raw(regex=x, **how)
        if list(map(int, a["top"])) != want[:20] or ("count" in how and a["events"] != len(want)):
            wrong += 1
            print("DIFFERENT", x, how, a["plan"], a["events"], "of", len(want))
print(f"{len(LAST)} expressions with strings and \\A or \\Z, {wrong} different")
bad += wrong

# \A and ^ next to alternatives and lookarounds, which are taken as conditions on whole events (Rx::split): \A(\A|x) is
# not only \A, as what follows can begin behind the x
START = [r"\A", r"^", r"(?:^|x)", r"(?:\A|x|ba)", r"(?:^)?", r"(?:^|)", r"(?:^|\b)", r"(?:\bx|^)", r"(?:$|x)"]
START += [r"(?:(?:^|x)y|^)", r"(?:^|x)?", r"(?:^|x){2}", r"(?:^|x)+", r"(?:x\b|^)", r"(?:(?:^|b)|a)"]
LOOK = [r"(?!.*bad)", r"(?=.*bad)", r"(?!bad)", r"(?=.*x)(?!.*bad)", r"(?!.*bad$)", r"(?<!x)", r"(?!.*(?:^|x)bad)", ""]
BODY = [r"foo", r".*foo", r"\bfoo", r"foo$", r"foo(?!.*bad)", r"(?:(?!bad).)*$", r"(?:^|x)foo", r".*foo(?=.*x)"]
PARTS = ["x", "x", "y", "ba", "bad", "foo", "foo", " ", "ad", "b"]
for name, parts in (("one line", PARTS), ("lines", PARTS + ["\n", "\n"])):
    # (without line breaks at the end: Python's ^ matches after the last one, PCRE2's does not)
    T = ["".join(r.choice(parts) for _ in range(r.randrange(7))).rstrip("\n") for _ in range(1500)]
    T += ["".join(map(chr, range(32, 127)))] * 3  # (.* is a gap only where more than 64 bytes occur)
    path = f"{W}/start_{name[:3]}"
    with open(path + ".jsonl", "w") as f:
        f.writelines(json.dumps({"text": t, "source": "a"}) + "\n" for t in T)
    build([path + ".jsonl"], path, 8, 0, (), several=True)
    S = Search(path)
    wrong, X = 0, set()
    while len(X) < 500:
        x = "".join(r.choice(START) for _ in range(r.choice([1, 2, 2, 3])))
        i = r.choice([0, 1, 1])
        X.add(r.choice(LOOK) * (1 - i) + x + r.choice(LOOK) + r.choice(START) * r.choice([0, 0, 1]) + r.choice(BODY))
    for x in [r"^(?:^|x)(?!.*bad)foo", r"^(?:^|x)(?=.*bad)foo", *sorted(X)]:
        c = re.compile(x, re.M)
        want = [i for i, t in enumerate(T) if c.search(t)][::-1]
        for how in (dict(count=True, limit=20), dict(limit=20)):
            a = S.raw(regex=x, **how)
            if list(map(int, a["top"])) != want[:20] or ("count" in how and a["events"] != len(want)):
                wrong += 1
                if wrong < 6:
                    print("DIFFERENT", x, how, a["plan"], a["events"], "of", len(want))
    print(f"{len(X) + 2} expressions with \\A or ^ before lookarounds, {name}, {wrong} different")
    bad += wrong
sys.exit(bad > 0 or not shapes)
