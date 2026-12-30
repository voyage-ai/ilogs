"""outline(): "a call that failed and was not tried again" against a walk over the events, and the calls that each() gives
to results against calls.bin, and storms(): several calls open at once, results in any order, logs with and without ids, results
whose call is not in the log, deleted events, sessions one after the other or mixed, in one part of the index or several.
  SEED=1 python tests/test_failed_calls.py FOLDER [ROUNDS]"""

import json
import os
import random
import shutil
import sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders"]
from add import build
import audit as audit_module
from audit import TRY_AGAIN_CALLS, TRY_AGAIN_EVENTS, Audit
from search import Search

W = os.path.abspath(sys.argv[1])
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
SEED = int(os.environ.get("SEED", 1))
TOOLS = ["shell", "edit", "look", "test", "fetch", "plan"]
FEW = TOOLS[:2]  # some sessions use these alone: more retry storms


def session(r, name, ids):
    """events: (line, calls [(id, tool)], results [(id, failed)])"""
    out, waiting, n = [], [], 0
    tools = r.choice([TOOLS, TOOLS, FEW])
    plain = lambda role, text: {"role": role, "content": text}
    for _ in range(r.choice([3, 20, 60])):
        x = r.random()
        if x < 0.25:
            role = r.choice(["user", "assistant", "assistant"])
            line = plain(role, r.choice(["go on", "all tests pass", "hm", "next"]))
            out.append((line if not ids else {"message": line}, [], []))
        elif x < 0.6:
            calls = []
            for _ in range(r.choice([1, 1, 1, 2, 4])):
                n += 1
                calls.append((f"id_{name}_{n}" if ids else None, r.choice(tools)))
            lost = r.random() < 0.05  # the event is not in the log, its results are
            waiting += [c + (lost,) for c in calls]
            if lost:
                continue
            if ids:
                blocks = [{"type": "tool_use", "id": i, "name": t, "input": {"n": r.randrange(3)}} for i, t in calls]
                line = {"message": {"role": "assistant", "content": blocks}}
            else:
                made = [{"type": "function", "function": {"name": t, "arguments": "{}"}} for _, t in calls]
                line = {"role": "assistant", "content": "", "tool_calls": made}
            out.append((line, calls, []))
        elif waiting:
            most = r.choice([1, 1, 2]) if ids else 1
            got = [waiting.pop(r.randrange(len(waiting))) for _ in range(min(len(waiting), most))]
            got = [(c[0], r.random() < 0.5) for c in got]
            if ids:
                blocks = [{"type": "tool_result", "tool_use_id": i, "content": "x", "is_error": bad} for i, bad in got]
                line = {"message": {"role": "user", "content": blocks}}
            else:
                line = {"role": "tool", "content": "x", "is_error": got[0][1]}
            out.append((line, [], got))
    return out


def truth(events, part, dead):
    """events of one session: [(number, calls, results)] -> (rows [(result, call, tool)], unknown, {result: calls})"""
    calls, by_id, linked = [], {}, {}  # calls: (event, tool)
    failed, unknown = [], 0
    group, group_part = [], None
    last = max(n for n, _, _ in events if n not in dead)
    for number, made, results in events:
        gone = number in dead  # keeps its place in the links, but nobody sees it
        if made:
            group, group_part = [], part(number)
        for ident, tool in made:
            group.append(None if gone else (number, tool))
            if not gone:
                calls.append(group[-1])
                by_id[ident] = group[-1]
        found, lost = [], False
        for ident, bad in results:
            if ident:
                call = by_id.get(ident)
            else:  # the results after an event with calls belong to its calls; a part of the index knows only its own
                call = group.pop(0) if group and group_part == part(number) else None
            if gone:
                continue
            if call:
                linked.setdefault(number, set()).add(call[0])
                if bad:
                    found.append((number, *call))
            else:
                lost |= bad
        failed += found
        unknown += lost and not found  # events are counted
    rows = []
    for result, event, tool in failed:
        later = [t for e, t in calls if e > result][:TRY_AGAIN_CALLS]
        if tool not in later and last > result:
            rows.append((result, event, tool))
    return rows, unknown, linked


def rows_of_failures(events, dead):
    """storms(): rows of three or more failed calls of one tool, one after another among the calls (their arguments
    differ in a number only)"""
    calls = [[n, tool, False, ident] for n, made, _ in events for ident, tool in made]
    waiting = []
    for number, made, results in events:
        if made and made[0][0] is None:
            waiting = [c for c in calls if c[0] == number]
        for ident, bad in results:
            call = next((c for c in calls if c[3] == ident), None) if ident else waiting.pop(0) if waiting else None
            if call and number not in dead:
                call[2] = bad
    calls = [c for c in calls if c[0] not in dead]
    out, k = [], 0
    while k < len(calls):
        e = k
        while e < len(calls) and calls[e][2] and calls[e][1] == calls[k][1]:
            e += 1
        if e - k >= 3:
            out.append((calls[k][0], e - k))
        k = max(e, k + 1)
    return out


def section_of(answer):
    found = [s for s in answer["sections"] if s["title"].startswith("a call that failed")]
    note = answer["scope"].get("note", "")
    unknown = int(note.split(" failed results name no call")[0].split("; ")[-1]) if "name no call" in note else 0
    return (found[0]["total"], found[0]["rows"], unknown) if found else (0, [], unknown)


checked = rows_seen = unknown_seen = storms_seen = 0
for seed in range(SEED * 1000, SEED * 1000 + ROUNDS):
    r = random.Random(seed)
    ids, mixed, parts = r.random() < 0.6, r.random() < 0.5, r.choice([1, 1, 2, 4])
    logs = {f"s{i}": session(r, f"s{i}", ids) for i in range(r.choice([1, 4, 12]))}
    logs = {k: v for k, v in logs.items() if v} or {"s0": [({"role": "user", "content": "x"}, [], [])]}
    order = [name for name, events in logs.items() for _ in events]
    if mixed:
        r.shuffle(order)
    left = {name: iter(events) for name, events in logs.items()}
    log, of = [], {name: [] for name in logs}
    talk = set()  # events without calls
    for number, name in enumerate(order):
        line, calls, results = next(left[name])
        log.append({**line, "session": name})
        of[name].append((number, calls, results))
        if not calls:
            talk.add(number)
    cuts = sorted(r.sample(range(1, len(log)), min(parts, len(log)) - 1))
    part = lambda number: sum(number >= c for c in cuts)
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W + "/new")
    S = None
    for a, b in zip([0] + cuts, cuts + [len(log)]):
        with open(W + "/part.jsonl", "w") as f:
            for x in log[a:b]:
                f.write(json.dumps({"text": json.dumps(x), "source": "x", "session": x["session"]}) + "\n")
        if S is None:
            build([W + "/part.jsonl"], W + "/index", 4, 0, (), several=True)
            S = Search(W + "/index", new_dir=W + "/new", threads=2)
        else:
            S.add(W + "/part.jsonl", threads=2)
    dead = set(r.sample(range(len(log)), len(log) // 8)) if r.random() < 0.4 else set()
    if dead:
        S.delete(sorted(dead))
    of = {name: events for name, events in of.items() if any(n not in dead for n, _, _ in events)}
    # half of the logs: the events of the sessions one by one, as in large mixed logs
    audit_module.MIXED_SPAN, audit_module.MIXED_SHARE = (0, 0) if r.random() < 0.5 else (20_000, 100)
    audit = Audit(S, threads=2)
    what = (seed, "ids" if ids else "no ids", "mixed" if mixed else "in turn", len(cuts) + 1, len(dead))
    total = lost = 0
    linked = {}
    for name, events in of.items():
        want, unknown, links = truth(events, part, dead)
        linked.update(links)
        got, rows, not_known = section_of(audit.outline(where=["session", "Eq", name], budget=100000))
        assert (got, not_known) == (len(want), unknown), (*what, name, got, len(want), not_known, unknown)
        for row in rows:
            key = int(row["ref"][1:]), int(row["call"][1:]), row["tool"]
            assert key in want and row["session"] == name, (*what, name, row)
            after = [n for n, _, _ in events if n > key[0] and n not in dead][:TRY_AGAIN_EVENTS]
            spoke = [n for n in after if n in talk and log[n].get("message", log[n])["role"] == "assistant"]
            said = f"e{spoke[0]}" if spoke else None
            assert row.get("then") == said, (*what, name, row, said)
        total, lost, checked = total + got, lost + unknown, checked + 1
    got, rows, not_known = section_of(audit.outline(budget=100000))
    assert (got, not_known) == (total, lost), (*what, got, total, not_known, lost)
    rows_seen, unknown_seen = rows_seen + total, unknown_seen + lost
    if ids or not cuts:  # Audit.each() ties results to calls as the index does; without ids it does so across parts too
        told = {}
        for p in audit.each({"where": ["session", "NotEq", ""]}, text="events"):
            if p["kind"] == "result" and p.get("call") is not None:
                told.setdefault(p["event"], set()).add(p["call"])
        assert told == linked, (*what, [k for k in told | linked if told.get(k) != linked.get(k)][:5])
    # without ids too: a call and its result in two parts of the index are tied here
    want = sorted((n, tries) for events in of.values() for n, tries in rows_of_failures(events, dead))
    got = audit.storms(limit=10**6, budget=10**7, procs=2)["rows"]
    assert sorted((int(x["at"][1:]), x["tries"]) for x in got) == want, (*what, got, want)
    storms_seen += len(want)

# the id of a call of an earlier part of the index in very many other events, also as a piece of a longer id
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)
line = lambda i, x: json.dumps({"text": json.dumps({**x, "timestamp": 1767225600 + i}), "source": "x", "session": "s"}) + "\n"  # fmt: skip
call = {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "Bash", "arguments": "{}"}}]}  # fmt: skip
talk = [{"role": "user", "content": f"see call_1 and call_1{i}"} for i in range(80)]
error = {"role": "tool", "tool_call_id": "call_1", "content": "Error", "is_error": True}
with open(W + "/a.jsonl", "w") as f:
    f.writelines(line(i, x) for i, x in enumerate([call, *talk]))
with open(W + "/b.jsonl", "w") as f:
    f.writelines(line(i + 81, x) for i, x in enumerate([error, *talk]))
build([W + "/a.jsonl"], W + "/i", 2, 0, (), several=True)
S = Search(W + "/i", new_dir=W + "/n", threads=2)
S.add(W + "/b.jsonl", threads=2)
found = [
    x for x in Audit(S, threads=2).outline(budget=10**6)["sections"] if x["title"].startswith("a call that failed")
]
assert found and [x["call"] for x in found[0]["rows"]] == ["e0"] and "note" not in found[0], found
shutil.rmtree(W)

print(
    f"ok {ROUNDS} logs, {checked} sessions, {rows_seen} calls not tried again, {unknown_seen} results without a call, {storms_seen} storms"
)
