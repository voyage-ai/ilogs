"""Numbers that an option of the audit tools cannot be, 0 where it means something, and the run of a session whose first
events do not name it, with events of others between them.  python tests/test_zeros.py FOLDER"""

import json
import os
import shutil
import sys

C = os.path.dirname(os.path.abspath(__file__)) + "/.."
sys.path[:0] = [C, C + "/ilogs_search/builders"]
from add import build
from audit import Audit
from search import Search

W = os.path.abspath(sys.argv[1])
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)


def write(events):
    with open(W + "/a.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in events)
    return W + "/a.jsonl"


# 60 sessions at a time: the second event of a session, the first that names its run, is 60 events after its first one.
# Those of s0 to s4 never name one
events = []
for turn in range(3):
    for s in range(60):
        x = {"role": "user", "content": f"word {turn}", "timestamp": 1767225600 + len(events)}
        if turn and s >= 5:
            x |= {"run": f"r{s % 4}", "agent": f"a{s}"}
        events.append({"text": json.dumps(x), "source": "x", "session": f"s{s}"})
build([write(events)], W + "/i", 2, 0, (), several=True)
S = Search(W + "/i", new_dir=W + "/n", threads=2)
a = Audit(S, threads=2)


def runs(times):
    for procs in (1, 2):
        got = {name: sorted(x) for name, x in a.each_parallel(lambda unit: [int(e) for e in unit.event], procs=procs)}
        want = {}
        for i in range(len(events) * times):
            s = i % len(events) % 60
            if s >= 5:
                want.setdefault(f"r{s % 4}", []).append(i)
        assert got == want, {k: (len(got.get(k, ())), len(want[k])) for k in want}


runs(1)
S.add(write(events), threads=2)
runs(2)

E = {"where": ["error", "Eq", "error"]}
wrong = [
    (lambda k: a.near("word", E, within=k), "within"),
    (lambda k: a.near("word", E, k), "within"),
    (lambda k: a.near("word", E, seconds=k), "seconds"),
    (lambda k: a.near("word", E, limit=k), "limit"),
    (lambda k: a.find("word", limit=k), "limit"),
    (lambda k: a.find("word", before=k), "before"),
    (lambda k: a.find("word", after=k), "after"),
    (lambda k: a.read("e3", before=k), "before"),
    (lambda k: a.read("e3", after=k), "after"),
    (lambda k: a.group("word", by="session", limit=k), "limit"),
    (lambda k: a.sessions(limit=k), "limit"),
    (lambda k: a.contrast("word", E, limit=k), "limit"),
    (lambda k: a.rule("call", within=k), "within"),
    (lambda k: a.rule("call", limit=k), "limit"),
    (lambda k: a.storms(limit=k), "limit"),
    (lambda k: a.storms(least=k + 1), "least"),
    (lambda k: a.group("word", by="time", step=k + 1), "step"),
]
for call, name in wrong:
    try:
        call(-1)
    except ValueError as e:
        assert str(e).startswith(name + ": at least "), (name, e)
    else:
        assert 0, f"{name} was taken"
    call(0)
assert len(a.find("word", per=0, limit=10**4, budget=10**9)["hits"]) == 2 * len(events)
assert len(a.find("word", per=1, limit=10**4, budget=10**9)["hits"]) in (60, 120)
shutil.rmtree(W)
print("zeros: ok")
