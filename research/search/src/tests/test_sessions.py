"""Tests of calls.bin, sess.bin and the swarm columns (ilogs_search/builders/sessions.py, ilogs_search/index/sessions.hpp). All logs here are invented.

  python tests/test_sessions.py [SEED] [SMALL_INDEX_SHARD ..]     from search/, with ILOGS_BIN and ILOGS_BUILD as for add.py

1. every log format gives the calls, results and agents it should;  2. files against plain loops over the events, on
random logs and on the shards given;  3. a log in one segment and the same log in several give the same table;
4. an index without the files, or with broken ones, opens and answers as before."""

import collections
import json
import os
import random
import shutil
import sys
import tempfile

import numpy as np
import orjson

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "ilogs_search", "builders")]
import agents
import arrays
import fields
from add import build
from search import Search

NONE = 0xFFFFFFFF
TIME = "2031-04-05T06:07:08Z"


# ---- 1. formats
def check_formats():
    def calls(d, **k):
        return [(c.ident, c.name, c.outcome) for c in agents.calls(d, **k)]

    def event(d, meta=()):
        f = agents.swarm(d, dict(meta))
        return f and {**f.session, **f.event}

    args = {"path": "a.txt"}
    use = {"type": "tool_use", "id": "c1", "name": "Read", "input": args}
    text = json.dumps(args)
    same = [
        {"message": {"role": "assistant", "content": [use]}},
        {"type": "progress", "data": {"message": {"message": {"content": [use]}}}},
        {"choices": [{"delta": {"tool_calls": [{"function_name": "Read", "function_arguments": text, "id": "c1"}]}}]},
        {"choices": [{"message": {"tool_calls": [{"id": "c1", "function": {"name": "Read", "arguments": text}}]}}]},
        {"type": "tool_call", "tool_name": "Read", "tool_input": args, "tool_call_id": "c1"},
        {
            "timestamp": TIME,
            "type": "response_item",
            "payload": {"type": "function_call", "id": "x", "call_id": "c1", "name": "Read", "arguments": text},
        },
        {
            "type": "tool.execution_start",
            "id": "x",
            "data": {"toolCallId": "c1", "toolName": "Read", "arguments": args},
        },
        {
            "type": "assistant.message",
            "id": "x",
            "data": {"toolRequests": [{"toolCallId": "c1", "name": "Read", "arguments": args}]},
        },
        {"event": "PreToolUse", "tool_name": "Read", "tool_use_id": "c1", "tool_input": args},
        {
            "type": "notification",
            "payload": {"event": {"type": "tool/call", "data": {"callId": "c1", "name": "Read", "arguments": text}}},
        },
    ]
    hashes = {agents.call_hash(c.name, c.arguments) for d in same for c in agents.calls(d)}
    assert all(calls(d) == [("c1", "Read", 0)] for d in same), [calls(d) for d in same]
    assert hashes == {agents.call_hash("Read", ' {"path" : "a.txt"} ')}, "one call in all formats"
    assert agents.call_hash("Read", None) == agents.call_hash("Read", "{}") == agents.call_hash("Read", "")
    assert (
        agents.call_hash("a", {"x": 1, "y": [2]})
        == agents.call_hash("a", '{"y":[2],"x":1}')
        != agents.call_hash("a", '{"y":[2],"x":2}')
    )

    harmony = {"role": "assistant", "recipient": "web.search", "content": [{"type": "text", "text": '{"q": 1}'}]}
    assert calls(harmony) == [(None, "web.search", 0)] and calls({**harmony, "recipient": "all"}) == []
    tagged = {
        "from": "gpt",
        "value": 'x <tool_call>\n{"name": "ls", "arguments": {}}\n</tool_call> <tool_call>{"name": "pwd", "arguments": {"a": "</b>"}}</tool_call>',
    }
    assert calls(tagged) == [(None, "ls", 0), (None, "pwd", 0)]
    both = {
        "role": "assistant",
        "tool_uses": [
            {"tool": "sh", "input": {"c": 1}, "output": {"exit_code": 2}, "status": "completed"},
            {"tool": "ls", "input": {}, "output": {"text": ""}},
        ],
    }
    assert [c[1:] for c in calls(both)] == [("sh", agents.FAILED), ("ls", agents.OK)]
    assert agents.calls(both)[0].ident is None and agents.calls(both, seconds=5, raw=b"1")[0].ident
    assert calls({"tools": [{"name": "Read", "input_schema": {}}], "name": "x", "input": {}}) == [], (
        "a list of tools is no call"
    )

    result = {"message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "is_error": True}]}}
    assert agents.results(result) == [("c1", True)]
    code = lambda t: {"payload": {"type": "function_call_output", "call_id": "c1", "output": t}}  # noqa: E731
    assert agents.results(code("Chunk ID: 1\nProcess exited with code 2\nOutput:\n")) == [("c1", True)]
    assert agents.results(code('{"output": "", "metadata": {"exit_code": 0}}')) == [("c1", False)]
    assert agents.results({"role": "tool", "tool_call_id": "c1"}, "error") == [("c1", True)]
    assert agents.results(
        {"from": "tool", "value": '<tool_response>{"content": {"exit_code": 1}}</tool_response>'}
    ) == [(None, True)]

    claude = {"type": "user", "sessionId": "s", "uuid": "u2", "parentUuid": "u1", "isSidechain": False}
    assert event(claude) == {"run": "s"}
    assert event({**claude, "teamName": "t", "agentName": "ann"}) == {"run": "t", "agent": "ann"}
    assert event({**claude, "data": {"type": "agent_progress", "agentId": "a1"}, "parentToolUseID": "c1"}) == {
        "run": "s",
        "agent": "a1",
        "spawn_call": "c1",
    }
    route = {"routing": {"sender": "ann", "target": "@bob"}, "msg_id": "m1"}
    assert event({**claude, "toolUseResult": route}) == {"run": "s", "sender": "ann", "receiver": "bob", "msg": "m1"}
    spawn = agents.swarm({**claude, **result, "toolUseResult": {"agentId": "a1", "status": "completed"}}, {})
    assert spawn.spawned == [("a1", "c1")] and (spawn.ident, spawn.parent) == ("u2", "u1")
    assert event({"type": "assistant", "session_id": "s", "uuid": "u", "parent_tool_use_id": "c1"}) == {
        "run": "s",
        "spawn_call": "c1",
    }
    meta = lambda **p: {"timestamp": TIME, "type": "session_meta", "payload": p}  # noqa: E731
    child = {"subagent": {"thread_spawn": {"parent_thread_id": "r", "depth": 1}}}
    assert event(meta(id="r", session_id="r", source="exec")) == {"run": "r", "agent": "r"}
    assert event(meta(id="t", session_id="r", agent_path="/root/a/b", source=child)) == {
        "run": "r",
        "agent": "/root/a/b",
        "parent_agent": "/root/a",
    }
    assert event(meta(id="t", source=child)) == {"run": "r", "agent": "t", "parent_agent": "r"}
    assert event(meta(id="r", source="cli"))["run"] == "r" and "run" not in event(
        meta(id="r", source={"subagent": "review"})
    )
    bus = {
        "type": "custom",
        "id": "1",
        "parentId": None,
        "data": {"msg_id": 7, "thread": 3, "from": "ann", "channel": "all"},
    }
    assert event(bus) == {"msg": "7", "thread": "3", "sender": "ann", "channel": "all"}
    assert event({"id": "p1", "author": "ann", "to": "bob", "title": "x"}) == {
        "msg": "p1",
        "sender": "ann",
        "receiver": "bob",
    }
    assert event({"run": "r", "agent": "a", "from": "a", "to": "b"}) == {
        "run": "r",
        "agent": "a",
        "sender": "a",
        "receiver": "b",
    }
    assert event({"x": 1}, {"source": "s", "session": "t", "run": "r"}) == {"run": "r"}, "from the metadata of the line"
    for d in (
        {"from": "gpt", "value": "x"},
        {"role": "assistant", "channel": "analysis", "recipient": "web"},
        {"type": "session", "session_id": "s", "agent": "Name of a product"},
    ):
        assert event(d) is None, d
    print("formats ok")


# ---- 2. against plain loops
def random_log(rng, sessions=12, events=60):
    """[(session, event)] in the schema of LAYOUT.md, with loops, failures, echoes, ids used twice, parents"""
    out = []
    for s in range(sessions):
        name, ids, clock, was = f"s{s}", [], 1_900_000_000 + rng.randrange(1000), None
        many = rng.random() < 0.3
        for e in range(rng.randrange(1, events)):
            clock += rng.choice([0, 1, 5, 400])
            d = {"run": f"r{s // 3}", "agent": f"a{rng.randrange(3) if many else s}", "event": f"{s}.{e}"}
            if e and rng.random() < 0.8:
                d["parent_event"] = f"{s}.{e - 1 if rng.random() < 0.7 else rng.randrange(e)}"
            if rng.random() < 0.8:
                d["timestamp"] = clock
            kind = rng.random()
            if kind < 0.5:
                blocks = []
                for _ in range(rng.choice([1, 1, 1, 2, 3])):
                    if was is None or rng.random() < 0.5:
                        was = (rng.choice(["Read", "Bash"]), {"x": rng.randrange(3)})
                    ident = rng.choice(ids) if ids and rng.random() < 0.15 else f"c{len(ids)}"
                    ids.append(ident)
                    blocks.append(
                        {
                            "type": "tool_use",
                            "name": was[0],
                            "input": was[1],
                            **({"id": ident} if rng.random() < 0.85 else {}),
                        }
                    )
                d["message"] = {"role": "assistant", "content": blocks}
            elif kind < 0.9:
                picked = [rng.choice(ids[-3:])] if ids else ["none"]
                d["message"] = {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "is_error": rng.random() < 0.6,
                            **({"tool_use_id": i} if rng.random() < 0.85 else {}),
                        }
                        for i in picked
                    ],
                }
            else:
                d["message"] = {"role": "user", "content": "words"}
            out.append((name, d))
    return out


def reference(log):
    """session -> row, from the definitions in LAYOUT.md, with loops"""
    rows, calls_at, by_session = {}, collections.defaultdict(list), collections.OrderedDict()
    for e, (s, d) in enumerate(log):
        by_session.setdefault(s, []).append((e, d))
    for s, events in by_session.items():
        calls, results, records = [], [], collections.defaultdict(list)
        times, errors, where = [], [], {}
        for e, d in events:
            role, _, error, _, seconds = fields.fields(d) if isinstance(d, dict) else ("", [], "", "", 0)
            errors += [e] if error == "error" else []
            times += [seconds] if seconds else []
            if not isinstance(d, dict):
                continue
            for c in agents.calls(d, seconds, orjson.dumps(d)):
                h, call = agents.call_hash(c.name, c.arguments), None
                if c.ident and records[c.ident]:
                    before, known = records[c.ident][-1], [r[1] for r in records[c.ident]]
                    answered = any(i == c.ident and before[0] <= at < e for at, i, _ in results)
                    if not (h != before[1] and (answered or c.name != before[2]) and h not in known):
                        call = before[3]
                        call["hash"] = h
                if call is None:
                    call = {
                        "event": e,
                        "hash": h,
                        "ident": c.ident,
                        "result": e if c.outcome else NONE,
                        "failed": c.outcome == agents.FAILED,
                        "own": bool(c.outcome),
                    }
                    calls.append(call)
                if c.ident:
                    records[c.ident].append((e, h, c.name, call))
            results += [(e, i, bad) for i, bad in agents.results(d, error)]
        for n, c in enumerate(calls):
            if not c["ident"] or c["own"]:
                continue
            until = next((x["event"] for x in calls[n + 1 :] if x["ident"] == c["ident"]), NONE)
            mine = [(at, bad) for at, i, bad in results if i == c["ident"] and c["event"] <= at < until]
            if mine:
                c["result"], c["failed"] = mine[0][0], any(bad for _, bad in mine)
        waiting, last = [], None
        for e, i, bad in results:
            made = [c for c in calls if c["event"] < e]
            if i or not made:
                continue
            if made[-1]["event"] != last:
                last, waiting = made[-1]["event"], [c for c in made if c["event"] == made[-1]["event"]]
            if waiting:
                c = waiting.pop(0)
                if not c["ident"] and c["result"] == NONE:
                    c["result"], c["failed"] = e, bad
        rows[s] = row_of(events, calls, errors, times)
        for c in calls:
            calls_at[c["event"]].append((c["hash"], c["result"], bool(c["failed"])))
    return rows, calls_at


def stretches(calls, failed):
    """(length, first event) of the longest row, and the lengths at both ends"""
    best, now, hash_ = (0, -1), None, None
    for c in calls:
        if failed and not c["failed"]:
            now = hash_ = None
            continue
        now = [now[0] + 1, now[1]] if now and c["hash"] == hash_ else [1, c["event"]]
        hash_ = c["hash"]
        best = tuple(now) if now[0] > best[0] else best
    return best


def row_of(events, calls, errors, times):
    count = collections.Counter(c["hash"] for c in calls)
    longest, bad = stretches(calls, False), stretches(calls, True)
    user = [fields.fields(d)[0] if isinstance(d, dict) else "" for _, d in events]
    gaps = [b - a for a, b in zip(times, times[1:])]
    return {
        "first": events[0][0],
        "events": len(events),
        "calls": len(calls),
        "failed": sum(bool(c["failed"]) for c in calls),
        "open": sum(c["result"] == NONE for c in calls),
        "errors": len(errors),
        "last_error": errors[-1] if errors else -1,
        "user": user.count("user"),
        "assistant": user.count("assistant"),
        "distinct": len(count),
        "top_same": max(count.values(), default=0),
        "max_repeat": longest[0],
        "repeat_event": longest[1],
        "max_failed": bad[0],
        "failed_event": bad[1],
        "time_first": min(times, default=0),
        "time_last": max(times, default=0),
        "max_gap": max([0, *gaps]),
    }


def compare(ix, log, what, skip=()):
    rows, calls_at = reference(log)
    table = ix.sessions_table()
    at = {s: i for i, s in enumerate(table["session"])}
    for s, row in rows.items():
        for k, v in row.items():
            got = int(table[k][at[s]])
            assert k in skip or got == v, (what, s, k, "expected", v, "got", got)
    return calls_at


def check_calls(ix, calls_at, n, what):
    got = ix.calls(0, n)
    want = [(e, h, r if r != NONE else -1, f) for e in sorted(calls_at) for h, r, f in calls_at[e]]
    have = list(
        zip(got["event"].tolist(), got["hash"].tolist(), got["result"].tolist(), map(bool, got["failed"].tolist()))
    )
    assert have == want, (what, next((a, b) for a, b in zip(have + [None], want + [None]) if a != b))
    for e in range(0, n, 7):
        assert ix.call_hash(e) == (calls_at[e][0][0] if calls_at.get(e) else 0)
    made = collections.defaultdict(set)
    for e, _, r, _ in want:
        if r not in (-1, e):
            made[r].add(e)
    assert all(ix.calls_of_result(e) == sorted(made[e]) for e in range(n)), what
    for a, b in ((3, 50), (n // 2, n // 2 + 1), (n // 3, n)):
        part = ix.calls(a, b)["event"].tolist()
        assert part == [e for e, *_ in want if a <= e < b]


def write_log(path, log):
    with open(path, "wb") as f:
        for i, (s, d) in enumerate(log):
            text = orjson.dumps(d).decode()
            f.write(orjson.dumps({"text": text, "source": "invented", "session": s, "line": i}) + b"\n")


# ---- 3. one segment and several
def check_segments(rng, folder):
    log = random_log(rng)
    cuts = sorted(rng.sample(range(1, len(log)), 2))
    files = []
    for i, (a, b) in enumerate(zip([0, *cuts], [*cuts, len(log)])):
        files.append(f"{folder}/part{i}.jsonl")
        write_log(files[-1], log[a:b])
    write_log(f"{folder}/all.jsonl", log)
    build(f"{folder}/all.jsonl", f"{folder}/one", 8)
    one = Search(f"{folder}/one", threads=2)
    check_calls(one.ix, compare(one.ix, log, "one segment"), len(log), "one segment")
    build(files[0], f"{folder}/more", 8)
    more = Search(f"{folder}/more", threads=2)
    for f in files[1:]:
        more.add(f, 8)
    # a border can cut a call from its result or its echo, so the reference is what the segments say on their own
    compare_joined(more, log, cuts)
    for k in ("run", "agent"):
        by = one.count(where=[k, "NotEq", ""], by=k)
        assert by == more.count(where=[k, "NotEq", ""], by=k) and sum(by.values()) == len(log), k
    parents(one.ix, log)
    more.merge(8)
    compare_joined(more, log, cuts[:1])
    check_deleted(more, log)
    return len(log)


def check_deleted(search, log):
    gone = random.Random(len(log)).sample(range(len(log)), len(log) // 5)
    before = search.ix.sessions_table()
    assert not before["deleted"].any()
    search.delete(gone)
    after, want = search.ix.sessions_table(), collections.Counter(log[e][0] for e in gone)
    assert dict(zip(after["session"], after["deleted"].tolist())) == {s: want[s] for s in after["session"]}
    assert (before["events"] == after["events"]).all()


def compare_joined(search, log, cuts):
    table = search.ix.sessions_table()
    at = {s: i for i, s in enumerate(table["session"])}
    for s, row in joined_reference(log, cuts).items():
        for k, v in row.items():
            got = int(table[k][at[s]])
            assert got == v, ("segments", cuts, s, k, "expected", v, "got", got)


def joined_reference(log, cuts):
    """calls of every segment on its own, then rows over all of them"""
    calls, borders = collections.defaultdict(list), [0, *cuts, len(log)]
    for a, b in zip(borders, borders[1:]):
        _, calls_at = reference(log[a:b])
        for e in sorted(calls_at):
            calls[log[a + e][0]] += [{"event": a + e, "hash": h, "result": r, "failed": f} for h, r, f in calls_at[e]]
    events = collections.defaultdict(list)
    for e, (s, d) in enumerate(log):
        events[s].append((e, d))
    out = {}
    for s, ev in events.items():
        facts = [fields.fields(d) for _, d in ev]
        row = row_of(
            ev, calls[s], [e for (e, _), f in zip(ev, facts) if f[2] == "error"], [f[4] for f in facts if f[4]]
        )
        out[s] = {k: v for k, v in row.items() if k not in ("distinct", "top_same")}  # bounds only
    return out


def parents(ix, log):
    at = {(s, d["event"]): e for e, (s, d) in enumerate(log)}
    children = collections.defaultdict(list)
    for e, (s, d) in enumerate(log):
        p = at.get((s, d.get("parent_event")))
        assert ix.parent(e) == p, (e, p, ix.parent(e))
        if p is not None:
            children[p].append(e)
        assert ix.far_parent(e) == (None if p in (None, e - 1) else p), (e, p, ix.far_parent(e))
    assert all(ix.children(e) == children[e] for e in range(len(log)))


def check_metadata(folder):
    """run and agent given next to the text of the event, which is no JSON"""
    with open(f"{folder}/meta.jsonl", "wb") as f:
        for i in range(400):
            row = {
                "text": f"plain words {i * 7919 % 1000}",
                "source": "invented",
                "session": f"s{i // 100}",
                "line": i,
                "run": f"r{i // 200}",
                "agent": "ann",
            }
            f.write(orjson.dumps(row) + b"\n")
    build(f"{folder}/meta.jsonl", f"{folder}/meta", 4)
    s = Search(f"{folder}/meta", threads=1)
    assert s.count(by="run") == {"r0": 200, "r1": 200} and s.count(where=["agent", "Eq", "ann"]) == 400
    assert s.ix.sessions_table()["run_values"][int(s.ix.sessions_table()["run"][-1])] == "r1"
    print("run and agent from the metadata ok")


# ---- 4. without the files
def check_absent(folder):
    path = f"{folder}/one"
    ask = lambda s: (
        s.count("words", by="session"),
        s.count(where=["role", "Eq", "user"]),
        [h["id"] for h in s.search("words")["hits"]],
    )  # noqa: E731
    want = ask(Search(path, threads=2))
    names = ("calls.bin", "sess.bin", "swarm.txt", "swarm.bin", "swarm.vals")
    keep = {n: open(f"{path}/{n}", "rb").read() for n in names}
    os.remove(f"{path}/sums.bin")  # with checksums such a segment is refused (test_damage.py)
    for n in ("calls.bin", "sess.bin"):
        for bad in (keep[n][:-8], keep[n][:40], b"", keep[n][:32] + b"\1" * 8 + keep[n][40:]):
            open(f"{path}/{n}", "wb").write(bad)
            s = Search(path, threads=2)
            assert ask(s) == want and (n == "calls.bin" or s.ix.sessions_table() is None)
    for n in names:
        os.remove(f"{path}/{n}")
    s = Search(path, threads=2)
    assert ask(s) == want and s.ix.sessions_table() is None
    try:
        s.ix.call_hash(0)
        raise AssertionError("no calls.bin, but an answer")
    except RuntimeError as e:
        assert "calls.bin" in str(e)
    try:
        s.count(where=["run", "Eq", "r1"])
        raise AssertionError("no column run, but an answer")
    except Exception as e:
        assert "run" in str(e), e
    for n in names:
        open(f"{path}/{n}", "wb").write(keep[n])
    assert Search(path, threads=2).count(where=["run", "Eq", "r1"]) > 0
    print("without files, with broken files ok")


def check_shard(shard, folder):
    """the files of a real shard, made again in a copy, against the loops"""
    import subprocess

    log = []
    for line in open(shard + "/parts.txt"):
        prefix = line.split(None, 2)[2].strip()
        if not os.path.exists(prefix + ".text"):
            prefix = os.path.join(os.path.dirname(shard.rstrip("/")), "..", "p", os.path.basename(prefix))
        text, off = open(prefix + ".text", "rb").read(), np.fromfile(prefix + ".doff", np.uint64).astype(np.int64)
        for a, b, m in zip(off + 1, np.append(off[1:], len(text)), open(prefix + ".meta", "rb").read().splitlines()):
            try:
                d = orjson.loads(text[a:b]) if text[a : a + 1] == b"{" else None
            except orjson.JSONDecodeError:
                d = None
            log.append((orjson.loads(m)["metadata"]["session"], d))
    out = f"{folder}/shard"
    shutil.copytree(shard, out)
    subprocess.run(
        [sys.executable, os.path.join(HERE, "..", "ilogs_search", "builders", "sessions.py"), out, "--procs", "4"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    ix = Search(out, threads=4).ix
    # raw bytes as ids (events without call ids) are those of the file, not of a dump: counted in the formats test
    calls_at = compare(ix, log, shard)
    check_calls(ix, calls_at, len(log), shard)
    stored = arrays.read(out + "/sess.bin")
    print(
        f"{os.path.basename(os.path.dirname(shard.rstrip('/')))}: {len(log)} events, {sum(map(len, calls_at.values()))} calls, {len(stored['events'])} sessions ok"
    )
    shutil.rmtree(out)


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    check_formats()
    for x in range(int(os.environ.get("ROUNDS", 4))):
        with tempfile.TemporaryDirectory() as tmp:
            n = check_segments(random.Random(seed * 1000 + x), tmp)
            if not x:
                check_absent(tmp)
                check_metadata(tmp)
        print(f"random log {x}: {n} events, one segment and three ok")
    for shard in sys.argv[2:]:
        with tempfile.TemporaryDirectory() as tmp:
            check_shard(shard, tmp)
