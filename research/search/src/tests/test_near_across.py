"""near() for sessions that go on in later segments, without a merge: against a walk over the events of each session.
  python tests/test_near_across.py FOLDER [ROUNDS=40]     SEED: environment. PARTS=1: only one segment"""

import json
import os
import random
import shutil
import sys

C = os.path.dirname(os.path.abspath(__file__)) + "/.."
sys.path[:0] = [C, C + "/ilogs_search/builders"]
from add import build
from audit import Audit
from search import Search

W, ROUNDS = os.path.abspath(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 40
seed = int(os.environ.get("SEED", 0))
r = random.Random(seed)
asked = across = 0
for n in range(ROUNDS):
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    names = [f"s{i}" for i in range(r.choice([1, 3, 12]))]
    parts, S, t = [], None, 1767225600
    for part in range(int(os.environ.get("PARTS", 0)) or r.choice([1, 2, 3, 8])):
        ev = []
        some = r.sample(names, r.randrange(1, len(names) + 1))
        for name in some + (some[:1] if r.random() < 0.2 else []):  # at times one comes back after others
            for _ in range(r.choice([1, 1, 2, 4, 30])):
                t += r.choice([0, 1, 1, 50])
                at = {} if r.random() < 0.05 else {"timestamp": t}
                role = r.choice(["user", "assistant", "tool"])
                text = json.dumps({"role": role, "content": r.choice(["aa", "bb", "cc", "aa bb"]), **at})
                e = {"text": text, "source": "x"}
                ev.append(e if r.random() < 0.03 else {**e, "session": name})
        f = f"{W}/{part}.jsonl"
        with open(f, "w") as h:
            h.writelines(json.dumps(e) + "\n" for e in ev)
        parts.append(ev)
        if part:
            S.add(f, threads=2)
        else:
            build([f], W + "/i", 2, 0, (), several=True)
            S = Search(W + "/i", new_dir=W + "/n", threads=2, ram=r.random() < 0.5)
    ev, first = [], []
    for p in parts:
        first.append(len(ev))
        ev += p
    first.append(len(ev))
    name = [e.get("session") for e in ev]
    time = [json.loads(e["text"]).get("timestamp", 0) for e in ev]
    of = [i for i, p in enumerate(parts) for _ in p]
    dead = set(r.sample(range(len(ev)), len(ev) // 10)) if r.random() < 0.5 else set()
    if dead:
        S.delete(dead)

    def walk(d, by, far):
        """(how far, event) for the other events of the session of d in this direction. Only events of the session count"""
        return list(enumerate((x for x in range(d + by, len(ev) if by > 0 else -1, by) if name[x] == name[d]), 1))[:far]

    A = Audit(S)
    for _ in range(12):
        x, y = r.choice(["aa", "bb", "cc"]), r.choice(["aa", "bb", "cc"])
        b, fits = r.choice([(y, lambda c, y=y: y in json.loads(ev[c]["text"])["content"]),
                            ({"where": ["role", "Eq", "user"]}, lambda c: json.loads(ev[c]["text"])["role"] == "user")])  # fmt: skip
        within, seconds = r.choice([None, 1, 2, 5, 40, 70]), r.choice([None, None, 0, 1, 60])
        order, absent = r.choice(["after", "before", "any"]), r.random() < 0.4
        want, of_a = [], 0
        for d in range(len(ev)):
            if d in dead or x not in json.loads(ev[d]["text"])["content"]:
                continue
            of_a += 1
            best = None
            for by in {"after": [1], "before": [-1], "any": [1, -1]}[order]:
                far = within or (5 if seconds is None else 4096)
                for apart, c in walk(d, by, far) if name[d] else ():
                    near = seconds is None or (time[c] and time[d] and abs(time[c] - time[d]) <= seconds)
                    if c not in dead and near and fits(c):
                        if best is None or apart < best[0]:
                            best = apart, c
                        break
            if (best is None) == absent:
                want.append((d, best and best[1]))
                across += bool(best and of[best[1]] != of[d])
        got = A.near(x, b, within=within, seconds=seconds, order=order, absent=absent, limit=10**6, budget=10**8, own=False)
        ref = lambda h: int(str(h["ref"] if isinstance(h, dict) else h).lstrip("e"))
        pairs = [(ref(p["a"]), None if absent else ref(p["b"])) for p in got["pairs"]][::-1]
        what = (seed, n, x, b, within, seconds, order, absent)
        assert (got["total"], got["of"]) == (len(want), of_a), (what, got["total"], got["of"], len(want), of_a)
        assert pairs == want, (what, [p for p in zip(pairs, want) if p[0] != p[1]][:3])
        asked += 1
        # the events around an event, and at most so many hits of a session
        d, m, k = r.randrange(len(ev)), r.choice([1, 3, 50]), r.choice([1, 2])
        if d not in dead:
            around = lambda by: [c for _, c in walk(d, by, 10**9) if c not in dead][:m] if name[d] else []
            got = A._tools.neighbors(S.ix, d, m, m)
            assert list(map(int, got)) == around(-1)[::-1] + [d] + around(1), ("neighbors", seed, n, d, m)
        taken, want = {}, []
        for d in range(len(ev))[::-1]:
            if d not in dead and x in json.loads(ev[d]["text"])["content"]:
                taken[name[d]] = taken.get(name[d], 0) + 1
                if not name[d] or taken[name[d]] <= k:
                    want.append(d)
        got = [ref(h) for h in A.find(x, per=k, limit=10**6, budget=10**8, own=False)["hits"]]
        assert got == want, ("per", seed, n, x, k, got[:9], want[:9])
shutil.rmtree(W)
assert across or ROUNDS < 5 or "PARTS" in os.environ
print(f"near across segments: ok, {asked} questions, {across} pairs over a border")
