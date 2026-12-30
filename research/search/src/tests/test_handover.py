"""The newest events with several strings, while one thread hands over to all of them (Runner::meet_newest, after 1.5 ms):
the first part of the rarest string ends in the middle of a zone of 4096 events, and what is left of that zone must
still be looked at. One condition is a choice of many strings, so that the first texts take longer than that.
  SEED=1 python tests/test_handover.py FOLDER [EVENTS=60000]"""

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../ilogs_search/builders")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../ilogs_search/builders")  # up to v14
from add import build
from search import Search

W, N = os.path.abspath(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 60000
r = random.Random(int(os.environ.get("SEED", 1)))
MANY = [f"tag{i:04d}x" for i in range(4000)]
VOC = ["alpha", "beta", "gamma", "delta", "return", "value", "print", "self", "import", "result"]
T, A, B, F = [], [], [], []
for i in range(N):
    a, b, f = r.random() < 0.12, r.random() < 0.3, r.random() < 0.5
    t = [r.choice(VOC) for _ in range(r.choice([5, 50, 400]))]
    t += ["needle"] * a + [r.choice(MANY)] * b
    r.shuffle(t)
    T.append(" ".join(t)), A.append(a), B.append(b), F.append(f)
os.makedirs(W, exist_ok=True)
os.environ["SET_TOP"] = "200"  # as in a large segment, a string with 5000 matches has no stored set of events
with open(W + "/handover.jsonl", "w") as f:
    for t, x in zip(T, F):
        f.write(json.dumps({"text": t, "source": "a" if x else ""}) + "\n")
build([W + "/handover.jsonl"], W + "/index", 8, 0, (), several=True)
S = Search(W + "/index")
bad = asked = 0
plans = set()
for name, q, ok in (
    ("two strings", dict(text="needle", any=MANY), [a and b for a, b in zip(A, B)]),
    (
        "a filter",
        dict(text="needle", any=MANY, where=["source", "Eq", ""]),
        [a and b and not f for a, b, f in zip(A, B, F)],
    ),
    (
        "none",
        dict(text="needle", any=MANY[:3000], none=["zzz"]),
        [a and any(x in t for x in MANY[:3000]) for a, t in zip(A, T)],
    ),
):
    want = [i for i in range(N) if ok[i]][::-1]
    for threads in (1, 8):
        for limit in (50, 200, 1000):
            for _ in range(5):
                x = S.raw(limit=limit, threads=threads, **q)
                asked += 1
                plans.add(x["plan"])
                if list(map(int, x["top"])) != want[:limit]:
                    bad += 1
                    lost = set(want[:limit]) - set(map(int, x["top"]))
                    if bad < 6:
                        print(
                            "DIFFERENT",
                            name,
                            "threads",
                            threads,
                            "limit",
                            limit,
                            x["plan"],
                            len(lost),
                            "missing, from",
                            min(lost),
                            "to",
                            max(lost),
                        )
print(f"{N} events, {asked} searches, {bad} different, plans {sorted(plans)}")
sys.exit(bad > 0)
