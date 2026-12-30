"""Inherited events of forks whose events lie between those of other sessions: what is found must be what was copied, and the
same as when every session is in one piece. Forks with and without a marker, forks of forks, parents that are mixed too,
events without a session, id or time; and near(seconds=0), which means the same second.
  python tests/test_forks_mixed.py FOLDER [ROUNDS=40]     SEED: environment"""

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
number = found_in_all = 0


def event(name, i, t, who, words, ids, times):
    x = {"type": who, "sessionId": name, "message": {"role": who, "content": words}}
    if ids:
        x["uuid"] = f"{name}-{i}"
    if times:
        x["timestamp"] = t
    return x


def world():
    """{session: [(event, is it a copy)]}, in the order of their beginning"""
    out, t = {}, 1767225600
    ids, times = r.choice([(1, 1), (1, 1), (1, 0), (0, 1)])
    marked = ids and r.random() < 0.5
    for s in range(r.choice([2, 5, 20])):
        name, t = f"s{s}", t + r.randrange(1, 9)
        rows = []
        if out and r.random() < 0.6:  # a fork, also of a fork; both go on alone
            parent = r.choice([k for k in out])
            old = out[parent]
            for x, _ in old[: r.randrange(5, len(old) - 3)]:
                y = json.loads(json.dumps(x))
                if marked:
                    y |= {
                        "sessionId": name,
                        "uuid": f"{name}-{len(rows)}",
                        "forkedFrom": {"sessionId": parent, "messageUuid": x["uuid"]},
                    }
                rows.append((y, True))
            t += 1000
        else:
            rows.append((event(name, 0, t, "user", "the same prompt for all", ids, times), False))
        for _ in range(r.randrange(9, 30)):
            t += r.randrange(1, 4)
            # a stretch without a word of an agent counts as no history
            who = r.choice(["user", "assistant", "assistant"]) if len(rows) != 1 else "assistant"
            rows.append((event(name, len(rows), t, who, f"word {t} of {name}", ids, times), False))
        out[name] = rows
    return out


def inherited(order, logs):
    """{session: which of its events are inherited} of a log with the events of the sessions in this order"""
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    at, where = dict.fromkeys(logs, 0), []
    with open(W + "/a.jsonl", "w") as f:
        for name in order:
            if name is None:
                f.write(json.dumps({"text": "a line of the program", "source": "x"}) + "\n")
            else:
                f.write(
                    json.dumps({"text": json.dumps(logs[name][at[name]][0]), "source": "x", "session": name}) + "\n"
                )
                at[name] += 1
            where.append((name, at.get(name, 0) - 1))
    build([W + "/a.jsonl"], W + "/i", 2, 0, (), several=True)
    a = Audit(Search(W + "/i", threads=2))
    got = {name: set() for name in logs}
    for e in a.copied()[0].tolist():
        assert where[e][0] is not None, "an event without a session is inherited"
        got[where[e][0]].add(where[e][1])
    for name in logs:  # the card of a session names its own copies only
        said = a.outline(name)["card"].get("inherited", "0")
        assert int(said.split()[0]) == len(got[name]), (seed, name, said, len(got[name]))
    return got


for n in range(ROUNDS):
    logs = world()
    pieces = [name for name, rows in logs.items() for _ in rows]
    left, mixed = {k: len(v) for k, v in logs.items()}, []
    first = logs["s0"][0][0]
    # without times and markers only the place in the log can tell the original: the parent begins first there
    in_order, begun = "timestamp" not in first or r.random() < 0.5, set()
    some, stay = r.choice([1, 2, 20]), r.choice([1, 1, 4])  # so many sessions at a time, and events in a row
    while left:
        for name in r.sample(list(left)[:some], 1):
            if in_order and name not in begun:
                name = next(k for k in logs if k not in begun)
            begun.add(name)
            for _ in range(min(left[name], stay)):
                mixed.append(name)
                left[name] -= 1
            if not left[name]:
                del left[name]
        if r.random() < 0.1:
            mixed.append(None)
    a, b = inherited(pieces, logs), inherited(mixed, logs)
    truth = {name: {i for i, (_, copy) in enumerate(rows) if copy} for name, rows in logs.items()}
    assert a == b, (seed, n, {k: (sorted(a[k]), sorted(b[k])) for k in logs if a[k] != b[k]})
    assert all(b[k] <= truth[k] for k in logs), (seed, n, "marked wrongly", {k: sorted(b[k] - truth[k]) for k in logs})
    if "timestamp" in logs["s0"][0][0]:
        assert b == truth, (seed, n, {k: (len(b[k]), len(truth[k])) for k in logs if b[k] != truth[k]})
        found_in_all += 1
    number += sum(map(len, truth.values()))

# seconds=0: the same second. None: whatever the time
shutil.rmtree(W)
os.makedirs(W)
with open(W + "/a.jsonl", "w") as f:
    for t, word in ((5, "red"), (5, "blue"), (6, "red"), (7, "blue"), (0, "red"), (0, "blue")):
        x = {"role": "user", "content": word, **({"timestamp": 1767225600 + t} if t else {})}
        f.write(json.dumps({"text": json.dumps(x), "source": "x", "session": "s"}) + "\n")
build([W + "/a.jsonl"], W + "/i", 2, 0, (), several=True)
a = Audit(Search(W + "/i", threads=2))
for seconds, want in ((0, [(0, 1)]), (1, [(0, 1), (2, 3)]), (None, [(0, 1), (2, 3), (4, 5)])):
    for b in ("blue", {"regex": "blue"}):
        got = a.near("red", b, seconds=seconds)["pairs"]
        got = sorted((int(p["a"]["ref"][1:]), int(p["b"][1:])) for p in got)
        assert got == want, ("seconds", seconds, got, want)
got = a.near("red", {"where": ["role", "Eq", "user"]}, seconds=0, order="any")["total"]
assert got == 1, ("seconds=0 with a filter", got)
shutil.rmtree(W)
assert found_in_all or ROUNDS < 5
print(f"forks mixed: ok, {number} inherited events, {found_in_all} of {ROUNDS} logs with times")
