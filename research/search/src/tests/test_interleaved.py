"""Sessions whose events lie between those of others, as in the logs of a swarm: near(), before= and after=, per= and the
links of calls without ids, against a walk over the events. A session ends where a segment ends; merge() joins the segments
that were added. Also deleted events and events without a time.
  python tests/test_interleaved.py FOLDER [ROUNDS=40]     SEED: environment"""

import json
import os
import random
import shutil
import sys

C = os.path.dirname(os.path.abspath(__file__)) + "/.."
sys.path[:0] = [C, C + "/ilogs_search/builders", C + "/ilogs_search/builders"]  # builders: up to v14
from add import build
from audit import Audit
from search import Search

W, ROUNDS = os.path.abspath(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 40
seed = int(os.environ.get("SEED", 0))
r = random.Random(seed)
asked = between = 0


def check(A, parts, dead, what_):
    global asked, between
    ev, first = [], []
    for p in parts:
        first.append(len(ev))
        ev += p
    first.append(len(ev))
    name = [e.get("session") for e in ev]
    time = [json.loads(e["text"]).get("timestamp", 0) for e in ev]
    of = [i for i, p in enumerate(parts) for _ in p]

    def walk(d, by, far):
        """(how far, event) for the other events of the session of d in this direction. Only events of the session count"""
        end = first[of[d] + 1] if by > 0 else first[of[d]] - 1
        return list(enumerate((x for x in range(d + by, end, by) if name[x] == name[d]), 1))[:far]

    for _ in range(8):
        x, y = r.choice(["aa", "bb", "cc"]), r.choice(["aa", "bb", "cc"])
        b, fits = r.choice([(y, lambda c, y=y: y in json.loads(ev[c]["text"])["content"]),
                            ({"where": ["role", "Eq", "user"]}, lambda c: json.loads(ev[c]["text"])["role"] == "user")])  # fmt: skip
        within, seconds = r.choice([None, 1, 2, 5, 40, 65, 1000]), r.choice([None, None, 0, 1, 60, 3000])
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
                between += bool(best and len(set(name[min(d, best[1]) : max(d, best[1])])) > 1)
        most = r.choice([1, 3, 10**6, 10**6])
        got = A.near(
            x, b, within=within, seconds=seconds, order=order, absent=absent, limit=most, budget=10**8, own=False
        )
        ref = lambda h: int(str(h["ref"] if isinstance(h, dict) else h).lstrip("e"))
        pairs = [(ref(p["a"]), None if absent else ref(p["b"])) for p in got["pairs"]][::-1]
        what = (seed, n, what_, x, b, within, seconds, order, absent)
        assert (got["total"], got["of"]) == (len(want), of_a), (what, got["total"], got["of"], len(want), of_a)
        assert pairs == want[-most:], (what, [p for p in zip(pairs, want) if p[0] != p[1]][:3])
        asked += 1
        # the events around an event, and at most so many hits of a session
        m, k = r.choice([1, 3, 50]), r.choice([1, 2])
        for d in (
            set(range(len(ev))).difference(dead) if len(ev) < 50 else r.sample(sorted(set(range(len(ev))) - dead), 20)
        ):
            around = lambda by: [c for _, c in walk(d, by, 10**9) if c not in dead][:m] if name[d] else []
            got = A._tools.neighbors(A.ix, d, m, m)
            assert list(map(int, got)) == around(-1)[::-1] + [d] + around(1), ("neighbors", seed, n, what_, d, m)
        taken, want = {}, []
        for d in range(len(ev))[::-1]:
            if d not in dead and x in json.loads(ev[d]["text"])["content"]:
                taken[of[d], name[d]] = taken.get((of[d], name[d]), 0) + 1
                if not name[d] or taken[of[d], name[d]] <= k:
                    want.append(d)
        got = [ref(h) for h in A.find(x, per=k, limit=10**6, budget=10**8, own=False)["hits"]]
        assert got == want, ("per", seed, n, what_, x, k, got[:9], want[:9])
    # calls without ids: the results after an event with calls belong to its calls, the first to the first
    left = {}
    for i in range(len(parts)):
        waiting = {}
        for d in range(first[i], first[i + 1]):
            e = json.loads(ev[d]["text"])
            if e.get("tool_calls"):
                waiting[name[d]] = len(e["tool_calls"])
                left[name[d]] = left.get(name[d], 0) + len(e["tool_calls"])
            elif e["role"] == "tool" and waiting.get(name[d]):
                waiting[name[d]] -= 1
                left[name[d]] -= 1
    rows = A.sessions(limit=10**6, budget=10**8, detail=True)["rows"]
    got = {x["session"]: x.get("open", 0) for x in rows}
    live = {name[d] for d in range(len(ev)) if d not in dead and name[d]}
    assert got == {x: left.get(x, 0) for x in live}, ("open", seed, n, what_, got, left)


for n in range(ROUNDS):
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    many = r.random() < 0.15  # so many sessions that their events are far apart
    names = [f"s{i}" for i in range(400 if many else r.choice([1, 3, 12]))]
    parts, S, t = [], None, 1767225600
    for part in range(r.choice([1, 1, 2, 3, 5])):
        ev = []
        some = names if many else r.sample(names, r.randrange(1, len(names) + 1))
        mixed = many or r.random() < 0.7
        for turn in range((1500 if many else r.choice([1, 5, 40])) if mixed else len(some)):
            name = r.choice(some) if mixed else some[turn]
            for _ in range(r.choice([1, 1, 2, 4] if mixed else [1, 4, 30])):
                t += r.choice([0, 1, 1, 50])
                at = {} if r.random() < 0.05 else {"timestamp": t}
                role = r.choice(["user", "assistant", "tool"])
                calls = r.choice([0, 1, 1, 2]) if role == "assistant" else 0
                if calls:
                    at["tool_calls"] = [{"function": {"name": "Bash", "arguments": "{}"}}] * calls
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
    size = sum(map(len, parts))
    dead = set(r.sample(range(size), size // 10)) if r.random() < 0.5 else set()
    if dead:
        S.delete(dead)
    check(Audit(S, threads=r.choice([1, 8])), parts, dead, "added")
    if len(parts) > 2:
        S.merge(threads=2)
        check(Audit(S, threads=r.choice([1, 8])), [parts[0], sum(parts[1:], [])], dead, "merged")
# copied history of a fork, with events of a session that began later between the copies
rows = [("P", {"uuid": f"u{i}"}) for i in range(8)]
for i in range(8):
    rows += [
        ("F", {"uuid": f"f{i}", "forkedFrom": {"messageUuid": f"u{i}", "sessionId": "P"}}),
        ("Z", {"uuid": f"z{i}"}),
    ]
rows += [("F", {"uuid": f"own{i}"}) for i in range(5)]
shutil.rmtree(W)
os.makedirs(W)
with open(W + "/fork.jsonl", "w") as h:
    for i, (x, ids) in enumerate(rows):
        e = {
            "type": "assistant",
            "timestamp": 1767225600 + i,
            "message": {"role": "assistant", "content": f"word {i}"},
            **ids,
        }
        h.write(json.dumps({"text": json.dumps(e), "source": "x", "session": x}) + "\n")
build([W + "/fork.jsonl"], W + "/i", 2, 0, (), several=True)
A = Audit(Search(W + "/i", threads=2))
copied = [int(x) for x in A.copied()[0]]
want = {x: sum(rows[d][0] == x for d in copied) for x in "PFZ"}
got = {x["session"]: x.get("inherited", 0) for x in A.sessions(detail=True)["rows"]}
assert copied and got == want, ("inherited", got, want)
shutil.rmtree(W)
assert between or ROUNDS < 5
print(f"interleaved: ok, {asked} questions, {between} pairs with another session between")
