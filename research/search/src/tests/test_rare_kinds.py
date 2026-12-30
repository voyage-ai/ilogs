"""Kinds of events that fewer than 3 events of a segment have, "(other)" there: a rule, a query, a group and a unit find
them by a piece of pattern text and by the number of a pattern that the index knows, against a walk over the events.
Then what outline() counts of deleted and copied events, `more` of find(per=) and each() without a query.
  python tests/test_rare_kinds.py FOLDER [ROUNDS=30]     SEED: environment"""

import json
import os
import random
import shutil
import sys

import numpy as np

C = os.path.dirname(os.path.abspath(__file__)) + "/.."
sys.path[:0] = [C, C + "/ilogs_search/builders"]
from add import build
from audit import Audit, AuditError
from search import Search

W, ROUNDS = os.path.abspath(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 30
seed = int(os.environ.get("SEED", 0))
r = random.Random(seed)
TOOLS = ["run_tests", "read", "edit", "deploy", "list"]
rare = 0


def event(i, copy=None):
    kind, id_ = r.choice(["user", "assistant", "call", "call", "result", "result"]), {"uuid": f"u{i}"}
    x = {"timestamp": 1767225600 + i, **id_}
    if kind in ("user", "assistant"):
        x |= {"role": kind, "content": r.choice(["all green", "go on", f"word {i}"])}
    elif kind == "call":
        x |= {"type": "tool_use", "name": r.choice(TOOLS), "input": {"x": i}}
    else:
        x |= {"role": "tool", "content": f"out {i}", "is_error": r.random() < 0.4}
    return x


def failed(x):
    return bool(x.get("is_error"))


def check(S, log, dead, what):
    global rare
    a, n = Audit(S, threads=2), len(log)
    live = [i for i in range(n) if i not in dead]
    frame = [a._tools.pattern_texts(json.dumps(x).encode(), [])[0][0].decode() for _, x in log]
    ref = lambda h: int(h["ref"][1:])
    table = a._tools.pattern_info(a.ix)
    pattern = a._tools.pattern_at(a.ix, np.arange(n, dtype=np.uint64)).tolist()
    texts = a._tools.pattern_rows(a.ix, pattern)["text"]
    assert all(t.startswith(f) for t, f in zip(texts, frame)), (what, "text")
    pieces = [f"name={t}" for t in TOOLS] + ["role=user", "role=tool", "tool"]
    counts = {f"p{x}": sum(y == x for y in pattern) for x in set(pattern)}
    for q in pieces + r.sample(sorted(counts), min(4, len(counts))):
        if q in counts:  # a number that an answer gave: this pattern and those below it
            row = a._tools.pattern_rows(a.ix, [int(q[1:])])
            has = [t == row["text"][0] for t in (frame if row["level"][0] == 0 else texts)]
            if row["level"][0] in (1, 2) and int(q[1:]) < table["patterns"]:
                continue  # first words also begin longer lines
        else:
            has = [q in f for f in frame]
        want = [i for i in live if has[i]]
        rare += sum(pattern[i] >= table["patterns"] for i in want)
        if not any(has):
            try:
                a.find({"pattern": q})
                raise SystemExit(f"{q}: an answer")
            except AuditError:
                continue
        got = a.find({"pattern": q}, limit=None, budget=None, own=False)
        assert got["total"] == len(want) and [ref(h) for h in got["hits"]] == want[::-1], (what, "find", q)
        rows = a.group({"pattern": q}, by="pattern", limit=None, budget=None, own=False)
        assert rows["total"] == len(want) == sum(x["events"] for x in rows["rows"]), (what, "group", q)
        assert a.contrast({"pattern": q}, "word")["events_a"] == len(a.events({"pattern": q}).ids), (what, "contrast")
        for within in (0, 2):
            hits = []
            for s in {s for s, _ in log}:
                mine = [i for i in live if log[i][0] == s]
                bad = [i for i, d in enumerate(mine) if failed(log[d][1])]
                hits += [mine[i] for i, d in enumerate(mine) if has[d] and not any(j > i and (not within or j - i <= within) for j in bad)]  # fmt: skip
            got = a.rule(q, {"failed": True}, within=within, limit=None, budget=None, own=False)
            assert got["total"] == len(hits) and sorted(map(ref, got["hits"])) == sorted(hits), (
                what,
                "rule",
                q,
                within,
            )
        got = a.rule({"failed": True}, q, limit=None, budget=None, own=False)
        hits = sum(
            failed(log[i][1]) and not any(has[j] and log[j][0] == log[i][0] and j > i for j in live) for i in live
        )
        assert got["total"] == hits, (what, "rule, second side", q)
        for name, x in a.each_parallel(lambda u, q: [int(e) for e in u.event[u.has(q)]], by="session", procs=1, args=(q,)):  # fmt: skip
            assert x == [i for i in want if log[i][0] == name], (what, "unit", q)
    if any("go on" in t for t in texts):  # the words of a line: the answer says that rare ones are missing
        assert "find()" in a.rule("go on")["note"] and "note" not in a.rule(
            "role=user" if "role=user" in frame else "p0"
        )
    # the numbers of deleted events
    card = a.outline(own=False, budget=10**6)["scope"]
    assert (card["events"], card["errors"]) == (len(live), sum(failed(log[i][1]) for i in live)), (what, card)
    ends = {}
    for i in live:
        ends[log[i][0]] = i
    want = {f"e{i}" for i in ends.values() if failed(log[i][1])}
    got = [x for x in a.outline(own=False, budget=10**6)["sections"] if x["title"] == "ends on an error"]
    assert (got[0]["total"] if got else 0) == len(want) and all(x["ref"] in want for x in (got[0]["rows"] if got else ())), what  # fmt: skip
    # more only if there is more
    for per in (1, 2, None):
        limit, seen, at = r.choice([1, 3, 10]), [], 0
        while at is not None:
            page = a.find("u", per=per, limit=limit, offset=at, budget=10**6, own=False)
            assert page["hits"], (what, "an empty page", per, limit, at)
            seen += map(ref, page["hits"])
            at = page.get("more")
        assert seen == [ref(h) for h in a.find("u", per=per, limit=None, budget=None, own=False)["hits"]], (what, per)
    assert [e["event"] for e in a.each(None, text=None, own=False)] == live, (what, "each")


for n in range(ROUNDS):
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    log, S, mixed = [], None, r.random() < 0.5
    names = [f"s{i}" for i in range(r.choice([1, 4, 30]))]
    for part in range(r.choice([1, 2, 5])):
        size = r.choice([2, 5, 12, 60] if part else [4, 12, 60, 300])
        new = [r.choice(names) for _ in range(size)]
        new = [(s, event(len(log) + i)) for i, s in enumerate(new if mixed else sorted(new))]
        with open(W + "/a.jsonl", "w") as f:
            f.writelines(json.dumps({"text": json.dumps(x), "source": "x", "session": s}) + "\n" for s, x in new)
        log += new
        if part:
            S.add(W + "/a.jsonl", threads=2)
        else:
            build([W + "/a.jsonl"], W + "/i", 2, 0, (), several=True)
            S = Search(W + "/i", new_dir=W + "/n", threads=2, ram=r.random() < 0.5)
    check(S, log, set(), (seed, n, "added"))
    dead = set(r.sample(range(len(log)), len(log) // 5))
    if dead:
        S.delete(dead)
        check(S, log, dead, (seed, n, "deleted"))
    if part > 1:
        S.merge(threads=2)
        check(S, log, dead, (seed, n, "merged"))

# a fork: its card without what it inherited
rows = [("P", i, {}) for i in range(6)]
rows += [("F", i, {"forkedFrom": {"messageUuid": f"u{i}", "sessionId": "P"}}) for i in range(6)] + [
    ("F", i, {}) for i in (6, 7)
]
with open(W + "/f.jsonl", "w") as f:
    for s, i, more in rows:
        x = {"type": "user", "uuid": f"{'u' if s == 'P' else 'f'}{i}", "timestamp": 1767225600 + i, "message": {"role": "user" if i % 2 else "assistant", "content": f"word {i}"}, **more}  # fmt: skip
        f.write(json.dumps({"text": json.dumps(x), "source": "x", "session": s}) + "\n")
build([W + "/f.jsonl"], W + "/f", 2, 0, (), several=True)
a = Audit(Search(W + "/f", threads=2))
assert len(a.copied()[0]) == 6
for own, count in ((True, 2), (False, 8)):
    o = a.outline("F", own=own)
    assert o["card"]["count"] == count == sum(o["card"]["roles"].values()), (own, o["card"])
    assert "inherited" in o["card"] and o["lines"][0]["ref"].startswith("e6")
# a within= that is given counts also when it is 5
x, y = a.near("word 0", "word 7", within=5, seconds=100, own=False), a.near("word 0", "word 7", seconds=100, own=False)
assert (x["total"], y["total"]) == (0, 1) and "within" not in x, (x, y)
shutil.rmtree(W)
assert rare or ROUNDS < 5
print(f"rare kinds: ok, {rare} events found by a pattern of their own")
