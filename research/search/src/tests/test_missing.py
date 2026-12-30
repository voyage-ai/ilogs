"""A field that only some logs have (run, agent; the scores of a classifier), when others were added without it: events
without a name have the name "", and events without a number pass no comparison with one.
  python tests/test_missing.py FOLDER"""

import collections
import itertools
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__)) + "/.."
sys.path[:0] = [HERE, HERE + "/ilogs_search/builders", HERE + "/ilogs_search/builders"]  # builders: up to v14
from add import build
from audit import Audit, AuditError
from search import Search

W = os.path.abspath(sys.argv[1])
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)


def log(name, first, runs):
    """200 events; the run of each in turn (None: the event names none)"""
    out = []
    for i in range(first, first + 200):
        run = runs[i % len(runs)]
        record = {"role": "user", "timestamp": 1767225600 + i, "content": f"foo {i}" + "\nbar" * (i % 50 == 0)}
        out.append((dict(record, run=run, agent="a") if run else record, run or ""))
    with open(f"{W}/{name}.jsonl", "w") as f:
        f.writelines(json.dumps({"text": json.dumps(x), "source": name, "session": name}) + "\n" for x, _ in out)
    return f.name, [run for _, run in out]


def check(S, runs, dead, tag):
    a = Audit(S)
    queries = [{}, {"text": "foo"}, {"regex": "foo \\d*[05]\\b"}, {"text": "bar"}, {"text": "foo", "none": ["bar"]}]
    match = [lambda i: True, lambda i: True, lambda i: i % 5 == 0, lambda i: i % 50 == 0, lambda i: i % 50 != 0]
    tests = [None]
    for op, v in itertools.product(["Eq", "NotEq"], ["", "r1", "r2", "none"]):
        tests.append(["run", op, v])
    for op, v in itertools.product(["In", "NotIn"], [["", "r1"], ["r1", "r2"], [""], []]):
        tests.append(["run", op, v])
    tests += [["Not", ["run", "Eq", ""]], ["And", [["run", "Eq", ""], ["source", "NotEq", "without"]]]]
    tests += [["Or", [["run", "Eq", "r1"], ["run", "In", ["", "none"]]]]]

    def passes(w, i):
        if w is None:
            return True
        if w[0] in ("And", "Or"):
            return (all if w[0] == "And" else any)(passes(x, i) for x in w[1])
        if w[0] == "Not":
            return not passes(w[1], i)
        x = runs[i] if w[0] == "run" else NAMES[i // 200]
        return ((x == w[2]) if w[1] in ("Eq", "NotEq") else x in w[2]) ^ w[1].startswith("Not")

    for (q, m), w in itertools.product(zip(queries, match), tests):
        want = [i for i in range(len(runs)) if i not in dead and m(i) and passes(w, i)]
        for threads in (1, 8):
            x = S.raw(**q, where=w, limit=10**6, count=True, threads=threads)
            assert sorted(map(int, x["top"])) == want and x["events"] == len(want), (tag, q, w, threads, len(want))
            for step in (1, 60):
                x = S.raw(**q, where=w, by="run", step=step, limit=3, threads=threads)
                got = {k: int(v) for k, v in x["groups"].items()}
                assert got == collections.Counter(runs[i] for i in want), (tag, q, w, "by run", got)
                assert x["events"] == len(want) and list(map(int, x["top"])) == want[::-1][:3], (tag, q, w, "newest")
        assert list(map(int, S.raw(**q, where=w, rank="time", limit=5)["top"])) == want[::-1][:5], (tag, q, w, "rank")
    want = collections.Counter(runs[i] for i in range(len(runs)) if i not in dead)
    got = {x["key"]: x for x in a.group("foo", by="run", examples=2, limit=99, budget=10**6)["rows"]}
    assert {k: x["events"] for k, x in got.items()} == want, (tag, got)
    assert all(runs[int(e["ref"][1:])] == k for k, x in got.items() for e in x["examples"]), (tag, got)
    assert all(len(x["examples"]) == 2 for x in got.values()), (tag, got)
    for what in (dict(by="nofield"), dict(where=["nofield", "Eq", ""]), dict(where=["nofield", "NotEq", "x"])):
        try:
            S.raw("foo", **what)
        except (RuntimeError, ValueError, KeyError) as e:
            assert "nofield" in str(e), e
        else:
            raise SystemExit(f"{what}: no error for a field that no segment has")
    try:
        a.group("foo", by="nofield")
        raise SystemExit("audit: no error for a field that no segment has")
    except AuditError:
        pass


for ram in (True, False):
    for order in (("without", "with"), ("with", "without")):
        NAMES = ["with", "without", "more", "last"]
        names = {"with": ["r1", None, "r2"], "without": [None]}
        f, runs = log("with", 0, names[order[0]])
        D = f"{W}/{order[0]}_{ram}"
        build([f], D, 4, 0, (), several=True)
        S = Search(D, new_dir=D + "_new", threads=4, ram=ram)
        dead = set()
        for name, kind in (("without", order[1]), ("more", order[0]), ("last", order[1])):
            f, more = log(name, len(runs), names[kind])
            S.add(f, threads=4)
            runs += more
            check(S, runs, dead, (ram, order, name))
        S.tabulate(threads=4)
        check(S, runs, dead, (ram, order, "tables"))
        dead = {0, 1, 199, 200, 201, 450, 799}
        S.delete(dead)
        check(S, runs, dead, (ram, order, "deleted"))
        S.merge(threads=4)
        check(S, runs, dead, (ram, order, "merged"))

# numbers: made-up scores for the first segment, none for the added one
f, runs = log("scored", 0, [None])
D = W + "/scored_index"
build([f], D, 4, 0, (), several=True)
scores = [i * 7 % 256 for i in range(200)]
with open(D + "/scores.bin", "wb") as f, open(D + "/scores.txt", "w") as g:
    f.write(bytes(scores))
    g.write("made_up uint8 0 200 0\n")
for x in ("best.bin", "peaks.bin", "sums.bin"):  # of a segment without these scores
    if os.path.exists(f"{D}/{x}"):
        os.remove(f"{D}/{x}")
for added in (False, True):
    S = Search(D, new_dir=D + "_new", threads=4)
    if added:
        S.add(log("plain", 200, [None])[0], threads=4)
    OPS = {
        "Eq": lambda a, b: a == b,
        "NotEq": lambda a, b: a != b,
        "Gte": lambda a, b: a >= b,
        "Lt": lambda a, b: a < b,
    }
    for op, v in itertools.product(OPS, (0, 7, 200)):
        want = [i for i in range(200) if OPS[op](scores[i], v)]
        for q in ({}, {"text": "foo"}, {"regex": "foo \\d"}):
            x = S.raw(**q, where=["made_up", op, v], limit=10**6, count=True)
            assert sorted(map(int, x["top"])) == want and x["events"] == len(want), (
                added,
                op,
                v,
                x["events"],
                len(want),
            )
            rest = sorted({*range(400 if added else 200)} - {*want})
            assert S.raw(**q, where=["Not", ["made_up", op, v]], count=True)["events"] == len(rest), (
                added,
                "Not",
                op,
                v,
            )
    for step in (1, 50):
        want = collections.Counter(x // step * step for x in scores)
        assert S.raw("foo", by="made_up", step=step)["groups"] == want, (added, step)
    rows = Audit(S).group("foo", by="made_up", limit=999, budget=10**6)["rows"]
    assert {int(x["key"]): x["events"] for x in rows} == collections.Counter(scores), added
print("missing: ok")
