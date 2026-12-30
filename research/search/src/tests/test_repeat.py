"""The same search again and again with 1, 2, 4 and 8 threads, in every way that can be forced: always the right count.
Which engine reads a text is chosen by the time it takes, by each thread for itself, so a fault of one of them shows only
now and then (\\d[^x]*x\\b: 3107 or 3106 of 3108 events in some of the runs with 4 threads, never with one). So the scan is
also forced: then the same fault shows in every run, with one thread too.
  SEED=1 python tests/test_repeat.py FOLDER [REPEATS=10] [EVENTS=60, of each expression]"""

import collections
import json
import os
import pickle
import random
import re
import subprocess
import sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders", H + "/ilogs_search/builders"]
W = os.path.abspath(sys.argv[1])
REPEATS, EVENTS = (int(a) for a in (sys.argv[2:] + ["10", "60"][len(sys.argv) - 2 :])[:2])
MODES = ["", "ILOGS_SCAN=1", "ILOGS_SCAN=2", "ILOGS_NOSCAN=1", "ILOGS_NOROWS=1", "ILOGS_SHAPES=1", "ILOGS_SHAPES=2"]
MODES += ["ILOGS_SMALL=1", "ILOGS_RX_STEPS=1", "DISK=1", *[f"ILOGS_RX_WAY={i}" for i in (1, 2, 3, 4)]]
# (expression, what comes before and after a long word in a match): the word lies over a border of the parts of 8 KB in
# which a long text is read, so that the end of the match can stand right behind such a part
CASES = [
    (r"\d[^x]*x\b", "7", "x "),
    (r"\d\w*;\d", "7", ";7"),
    (r"#\w*[!?]#", "#", "!#"),
    (r"%\w*-%[^;]*;", "%", "-% ;"),
]
CASES += [(r"=[a-z]*=[A-Z]", "=", "=Q"), (r"@[a-z]*[A-Z]\d", "@", "Q5"), (r"\d[^x]{0,500}x\b", "7", "x ")]


def child():
    from search import Search

    asked = bad = 0
    for x, want in pickle.load(open(W + "/work.pkl", "rb")):
        for threads in (1, 2, 4, 8):
            got = collections.Counter()
            for i in range(REPEATS):
                if i % 10 == 0:  # what was learned about the engines is forgotten
                    S = Search(W + "/index", ram="DISK" not in os.environ)
                try:
                    a = S.raw(regex=x, limit=10, count=True, threads=threads)
                    got[a["events"], tuple(map(int, a["top"])) == tuple(want[:10]), a["plan"]] += 1
                except RuntimeError as e:
                    got[str(e)[:80], False, ""] += 1
            asked += REPEATS
            wrong = {k: v for k, v in got.items() if k[:2] != (len(want), True)}
            bad += sum(wrong.values())
            if wrong:
                print(
                    "DIFFERENT", x, "threads", threads, "right:", len(want), "times (count, newest right, plan):", wrong
                )
    print(asked, bad)


def main():
    from add import build

    r = random.Random(int(os.environ.get("SEED", 1)))
    words = "the of and to in a is that for on it as was be at by an or are not from but this all".split()
    base = "".join(r.choice(words) + r.choice([" ", ",", ". "]) for _ in range(60000))

    def fill(n):
        at = r.randrange(len(base) - n)
        return base[at : at + n]

    T = [fill(r.choice([20, 300, 9000, 30000])) for _ in range(300)]
    T += ["".join(map(chr, range(32, 127)))] * 3  # (more than 64 different bytes, or [^x]* is no gap)
    for _, before, after in CASES:
        for _ in range(EVENTS):
            y = before + "w" * r.choice([80, 200, 400]) + after
            T.append(
                fill(8192 * r.choice([1, 2, 3, 5]) - r.randrange(1, len(y) + 2) - 1)
                + " "
                + y
                + " "
                + fill(r.choice([100, 9000]))
            )
    for _ in range(4 * EVENTS):  # a digit, and the next x only in a later part
        y = r.choice(["7", "at 7", "a7 "]) + " " + fill(int(1000 * 30 ** r.random())) + r.choice([" ax ", "x ", " x. "])
        T.append(fill(int(500 * 60 ** r.random())) + " " + y + fill(r.choice([10, 1000, 9000, 20000])))
    # many short ones, so that a search looks up the parts of the long texts and does not read them all
    T += [
        fill(r.randrange(5, 200)) + r.choice(["", "", "", " 7", "x", " 42 ax", ";", "-"]) for _ in range(1000 * EVENTS)
    ]
    r.shuffle(T)
    os.makedirs(W, exist_ok=True)
    with open(W + "/logs.jsonl", "w") as f:
        f.writelines(json.dumps({"text": t, "source": "a"}) + "\n" for t in T)
    build([W + "/logs.jsonl"], W + "/index", 8, 0, (), several=True)
    Q = [(x, [i for i, t in enumerate(T) if re.search(x, t, re.A)][::-1]) for x, *_ in CASES]  # (ASCII: as PCRE2)
    pickle.dump(Q, open(W + "/work.pkl", "wb"))
    asked = bad = 0
    for mode in MODES:
        env = dict(os.environ, REPEAT_CHILD="1", **dict(y.split("=") for y in mode.split()))
        o = subprocess.run(
            [sys.executable, os.path.abspath(__file__), *sys.argv[1:]], env=env, capture_output=True, text=True
        )
        if o.returncode:
            sys.exit(f"{mode}: {o.stderr[-2000:]}")
        L = o.stdout.strip().split("\n")
        a, b = map(int, L[-1].split())
        asked += a
        bad += b
        if b:
            print(f"[{mode or 'default'}] {b} of {a} wrong", *L[:4], sep="\n  ")
    print(
        f"{len(Q)} expressions with {[len(w) for _, w in Q]} matches, {len(T)} events, {asked} searches, {bad} different"
    )
    sys.exit(bad != 0)


if __name__ == "__main__":
    child() if "REPEAT_CHILD" in os.environ else main()
