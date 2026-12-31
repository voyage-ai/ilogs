"""Calls whose results came in a later segment: links of read(), the numbers of sessions(), the survey and outline() of an
index of several segments, against one that has the same events in one segment, and the links of calls with ids against a
walk over the events. Where ids come twice: what was asked before changes no answer. Calls without ids, results that fail, parents, sessions that lie between each other.
  python tests/test_links_across.py FOLDER [ROUNDS=20]     SEED: environment"""

import collections
import json
import os
import random
import shutil
import sys
import warnings

C = os.path.dirname(os.path.abspath(__file__)) + "/.."
sys.path[:0] = [C, C + "/ilogs_search/builders"]
from add import build
from audit import Audit, _storms_of_unit
from search import Search

warnings.simplefilter("ignore")
W, ROUNDS = os.path.abspath(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 20
seed = int(os.environ.get("SEED", 0))
r = random.Random(seed)
asked = collections.Counter()


def log(n, form, names, again):
    """events of agents that call tools; again: ids come twice, and a call can have two results"""
    out, open_, last, t = [], collections.defaultdict(list), {}, 1767225600
    mixed = r.random() < 0.7
    for i in range(n):
        s = r.choice(names) if mixed else names[i * len(names) // n]
        t += r.choice([0, 1, 1, 30])
        x, e = r.random(), {"uuid": f"u{i}", "timestamp": t}
        if s in last and r.random() < 0.9:
            e["parentUuid"] = f"u{last[s]}"
        last[s] = i if r.random() < 0.8 else last.get(s, i)
        if x < 0.4:
            calls = []
            for k in range(r.choice([1, 1, 1, 2, 3])):
                call = f"c{i}_{k}", r.choice(["Bash", "Read"]), json.dumps({"x": r.randrange(3)})
                if again and open_[s] and r.random() < 0.1:
                    call = r.choice(open_[s])
                calls.append(call)
                open_[s].append(call)
            if form == "claude":
                content = [{"type": "tool_use", "id": a, "name": b, "input": json.loads(c)} for a, b, c in calls]
                e |= {"type": "assistant", "message": {"role": "assistant", "content": content}}
            else:
                named = [({"id": a} if form == "ids" else {}) | {"function": {"name": b, "arguments": c}} for a, b, c in calls]
                e |= {"role": "assistant", "content": "I look", "tool_calls": named}
        elif x < 0.75 and open_[s]:
            k = r.randrange(len(open_[s])) if r.random() < 0.3 else 0
            call = open_[s][k] if again and r.random() < 0.1 else open_[s].pop(k)
            bad = r.random() < 0.4
            if form == "claude":
                part = {"type": "tool_result", "tool_use_id": call[0], "is_error": bad, "content": f"out {i}"}
                e |= {"type": "user", "message": {"role": "user", "content": [part]}}
            else:
                e |= {"role": "tool", "content": f"out {i}", "is_error": bad}
                if form == "ids":
                    e["tool_call_id"] = call[0]
        else:
            who = r.choice(["user", "assistant"])
            e |= {"type": who, "message": {"role": who, "content": f"word {i}"}} if form == "claude" else {"role": who, "content": f"word {i}"}
        out.append({"text": json.dumps(e), "source": r.choice("xy"), "session": s} if r.random() > 0.02 else {"text": json.dumps(e), "source": "x"})
    return out


def write(events):
    with open(W + "/a.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in events)
    return W + "/a.jsonl"


def walk(events):
    """{event: (results, calls without one)} for ids that come once"""
    out, wait = {}, {}
    for i, e in enumerate(events):
        x = json.loads(e["text"])
        content = x.get("message", {}).get("content", ())
        blocks = [b for b in content if isinstance(b, dict)]
        ids = [b["id"] for b in blocks if b["type"] == "tool_use"] + [c["id"] for c in x.get("tool_calls", ())]
        for c in ids:
            wait[e.get("session"), c] = i
            out.setdefault(i, [[], 0])[1] += 1
        for c in [b["tool_use_id"] for b in blocks if b["type"] == "tool_result"] + ([x["tool_call_id"]] if "tool_call_id" in x else []):
            call = wait.pop((e.get("session"), c), None)
            if call is not None:
                out[call][0].append(f"e{i}")
                out[call][1] -= 1
    return out


def untied(o):
    """an outline without the order of tools and roles with equal counts: each index has its own"""
    for k in ("roles", "tools", "error_tools"):
        o["card"][k] = sorted(o["card"].get(k, {}).items())
    for line in o["lines"]:
        line["tools"] = sorted(line.get("tools", "").split(" x")) if o["level"] == "stretches" else line.get("tool")
        line["tools"] = sorted(" ".join(line["tools"] or ()).split())
    return o


for n in range(ROUNDS):
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    form, again = r.choice(["claude", "ids", "none"]), r.random() < 0.4
    names = [f"s{i}" for i in range(r.choice([1, 3, 12, 40]))]
    events = log(r.choice([30, 200, 900]), form, names, again)
    cuts = sorted(r.sample(range(1, len(events)), r.choice([1, 2, 5])))
    build([write(events)], W + "/one", 2, 0, (), several=True)
    build([write(events[: cuts[0]])], W + "/i", 2, 0, (), several=True)
    S = Search(W + "/i", new_dir=W + "/n", threads=2, ram=r.random() < 0.5)
    one, more = Audit(Search(W + "/one", threads=2)), Audit(S, threads=r.choice([1, 8]))
    for a, b in zip(cuts, cuts[1:] + [len(events)]):
        S.add(write(events[a:b]), threads=2)
        if r.random() < 0.5:  # what is known by now stays for later
            more.sessions()
        if r.random() < 0.5 and "session" in events[b - 1]:
            more.read([b - 1], links=True)
        if r.random() < 0.2:
            S.merge(threads=2, last=2)
    truth = walk(events) if form != "none" and not again else None
    for step in ("added", "merged", "deleted"):
        what = seed, n, step, form, again, cuts
        if step == "merged":
            S.merge(threads=2)
        if step == "deleted":
            dead = r.sample(range(len(events)), len(events) // 10)
            S.delete(dead)
            one.search.delete(dead)
        fresh = Audit(S, threads=2)  # one that was not asked before says the same
        for i in range(len(events)):
            if step == "deleted" and i in dead or "session" not in events[i]:  # without a name nothing says what goes on
                continue
            if len(events) > 300 and r.random() < 0.7:
                continue
            a, b = (x.read([i], links=True, budget=10**7, width=20)["events"][0].get("links", {}) for x in (one, more))
            assert a == b or again, (what, i, "one", a, "more", b)
            if again:
                b = more.read([i], links=True, budget=10**7, width=20)["events"][0].get("links", {})
                c = fresh.read([i], links=True, budget=10**7, width=20)["events"][0].get("links", {})
                assert b == c, (what, i, "asked before", b, "fresh", c)
            if truth is not None and i in truth:
                assert sorted(b.get("results", [])) == sorted(truth[i][0]), (what, i, b, truth[i])
                assert b.get("without_result", 0) == truth[i][1], (what, i, b, truth[i])
            asked["links"] += 1
            asked["over a border"] += any(e[0] == "e" and sum(c <= i for c in cuts) != sum(c <= int(e[1:]) for c in cuts) for e in b.get("results", []))
        a, b = ({x["session"]: x for x in y.sessions(limit=10**6, budget=10**9, detail=True)["rows"]} for y in (one, more))
        assert list(a) == list(b) or sorted(a) == sorted(b), (what, list(a), list(b))
        settled = set()
        if again:  # a call with a result in its segment is not changed by a later one: not as in one segment
            settled = {x for x in a if len(more._tools.session_ranges(more.ix, x)) > 1}
            for x, y in {y["session"]: y for y in fresh.sessions(limit=10**6, budget=10**9, detail=True)["rows"]}.items():
                assert y == b[x], (what, x, "fresh", y, "asked before", b[x])
            asked["ids twice"] += len(settled)
            asked["as in one segment"] += sum(a[x] == b[x] for x in settled)
        for x in a:
            left = () if x not in settled else ("calls", "failed", "open", "distinct", "top_same", "longest_repeat", "repeat_at", "failed_repeat", "failed_repeat_at")
            u, v = ({k: y for k, y in z[x].items() if k not in left} for z in (a, b))
            assert u == v, (what, x, {k: (u.get(k), v.get(k)) for k in {**u, **v} if u.get(k) != v.get(k)})
            asked["sessions"] += 1
            for budget in (300, 1500, 10**6) if x not in settled else ():
                u, v = (untied(y.outline(x, budget=budget)) for y in (one, more))
                assert u == v, (what, x, budget, u, v)
        pair = (one, more) if not settled else (fresh, more)
        # every tool that asks which events failed
        for side, other, kind in (("failed", "call", "no_after"), ("call", "failed", "no_after"), ("call", "call", "after_failed"),
                                  ({"call": True, "failed": False}, None, "no_after")):  # fmt: skip
            within = r.choice([0, 1, 5]) if kind == "no_after" else 0
            u, v = (y.rule(side, other, kind=kind, within=within, limit=None, budget=None) for y in pair)
            u, v = ([(h["ref"], h.get("after")) for h in y["hits"]] + [y["total"], y["sessions"]] for y in (u, v))
            assert u == v, (what, "rule", side, other, kind, within, set(u) ^ set(v))
            asked["rules"] += len(u) - 2
        u, v = (y.group({"where": ["session", "NotEq", ""]}, by="pattern", failed=True, limit=10**6, budget=10**9)["total"] for y in pair)
        assert u == v, (what, "failed events", u, v)
        u, v = (y.each_parallel(lambda unit: unit.event[unit.failed].tolist(), by="session", procs=1) for y in pair)
        assert sorted(u) == sorted(v), (what, "units")
        u, v = (y.storms(least=2, limit=10**6, budget=10**9, procs=1)["rows"] for y in pair)
        assert sorted(map(str, u)) == sorted(map(str, v)), (what, "storms", u, v)
        asked["storms"] += len(u)
        for own in (True, False):  # storms() reads only sessions with a row of failed calls: the others have none
            u = more.each_parallel(_storms_of_unit, by="session", procs=1, args=(2, None, own))
            v = more.storms(least=2, limit=10**6, budget=10**9, procs=1, own=own)["rows"]
            u = {(x, *y) for x, z in u for y in z}
            v = {(x["session"], x["tries"], int(x["at"][1:]), x["gist"]) for x in v}
            # where ids come twice, the texts can show a failure that does not count over a border: that session is not read
            assert u == v if not settled else v <= u, (what, own, u ^ v)
        u, v = (y.outline(budget=10**8) for y in pair)
        for y in (u, v):  # patterns have other numbers
            y["sections"] = [z for z in y["sections"] if "pattern" not in z["title"] and "kind of event" not in z["title"]]
        assert u == v, (what, "survey", [z for z in zip(u["sections"], v["sections"]) if z[0] != z[1]][:1], u["scope"], v["scope"])
        asked["surveys"] += 1
# a segment of an older version has no open ends: the tools say so, and each segment stands by itself for its sessions
calls = [{"id": f"c0{k}", "function": {"name": "Bash", "arguments": "{}"}} for k in range(3)]
events = [{"role": "assistant", "content": "I look", "tool_calls": calls}]
events += [{"role": "tool", "tool_call_id": f"c0{k}", "is_error": True, "content": "bad"} for k in range(3)]
events = [{"text": json.dumps(e), "source": "x", "session": "s"} for e in events]
shutil.rmtree(W)
os.makedirs(W)
build([write(events[:1])], W + "/i", 1, 0, (), several=True)
build([write(events[1:])], W + "/j", 1, 0, (), several=True)
for old in (False, True):
    if old:
        os.remove(W + "/i/sums.bin")
        with open(W + "/i/calls.bin", "r+b") as f:
            data = f.read().replace(b"open_event", b"past_event")
            f.seek(0)
            f.write(data)
    S = Search(W + "/i", threads=1)
    S.ix = S.ix.with_segments(1, [W + "/j"], True)
    a = Audit(S, threads=1)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        a.each_parallel(lambda unit: None, by="session", procs=1)
    assert any("older version" in str(x.message) for x in said) == old
    row = a.sessions(detail=True)
    assert (row["rows"][0].get("failed", 0), row["rows"][0].get("open", 0)) == ((0, 3) if old else (3, 0)), row
    for x in (row, a.storms(), a.rule("failed", "call"), a.group(None, by="pattern", failed=True), a.outline()["scope"]):
        assert ("older version" in x.get("note", "")) == old, x
shutil.rmtree(W)
assert asked["over a border"] or ROUNDS < 5
print("links across segments: ok,", dict(asked))
