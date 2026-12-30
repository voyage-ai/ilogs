"""Logs with odd lines and odd events: each kind stands alone among normal lines in a small index of its own; it must be
built, and every event must be found. More than 65,535 different tools and sources: counts by value. Times and tool
calls under the names that other loggers give them. All logs here are made up.
Usage: python tests/test_odd_logs.py DIR"""

import json, os, sys

import common

sys.path.insert(0, os.path.join(common.HERE, "..", "ilogs_search", "builders"))
import add  # noqa: E402
from search import Search  # noqa: E402

W, MANY = sys.argv[1], 70000


def call(i, **more):
    """an event as agents write them: a tool call with the word needle"""
    use = {"type": "tool_use", "name": "Bash", "input": {"command": f"echo number {i} needle"}}
    message = {"role": "assistant", "content": [use]}
    return {"type": "assistant", "timestamp": f"2026-05-05T10:00:{i % 60:02d}Z", "message": message, **more}


def line(text, **meta):
    text = text if isinstance(text, str) else json.dumps(text)
    return json.dumps({"text": text, "source": "s", "session": "odd", **meta})


def segment(name, lines):
    d = f"{W}/{name.replace(' ', '_').replace(',', '')}"
    os.makedirs(d, exist_ok=True)
    with open(d + "/a.jsonl", "w") as f:
        f.write("\n".join(lines) + "\n")
    add.build([d + "/a.jsonl"], d + "/x", 8, several=True)
    return Search(d + "/x")


def count(s, *where):
    return s.raw("needle", limit=0, count=True, **({"where": list(where)} if where else {}))["events"]


NORMAL = [line(call(i), session=f"a{i // 20}") for i in range(400)]
KINDS = {
    "plain": [line(call(1))],
    "blank line": ["", line(call(1)), "  "],
    "session is a number": [line(call(1), session=5)],
    "session is null": [line(call(1), session=None)],
    "source is a list": [line(call(1), source=["a"])],
    "no session and no source": [json.dumps({"text": json.dumps(call(1))})],
    "text is null": [json.dumps({"text": None, "source": "s", "session": "odd"})],
    "text is an object": [json.dumps({"text": {"needle": 1}, "source": "s", "session": "odd"})],
    "half a character": ['{"text": "needle \\ud83d cut", "source": "s", "session": "odd"}'],
    "NaN in the line": ['{"text": "needle", "score": NaN, "source": "s", "session": "odd"}'],
    "NaN in the event": [line('{"role": "user", "content": "needle", "loss": NaN}')],
    "from is an object": [line({"from": {"id": 5, "name": "needle"}, "text": "hi"})],
    "type is a list": [line({"type": ["a", "b"], "x": "needle"})],
    "role is an object": [line({"role": {"name": "user"}, "content": "needle"})],
    "year 9999": [line(call(1, timestamp="9999-12-31T23:59:59Z"))],
    "choices with text": [line({"choices": [{"message": "needle"}]})],
    "300 levels deep": [line('{"a":' * 300 + '"needle"' + "}" * 300)],
    "5000 levels deep": [line("[" * 5000 + '"needle"' + "]" * 5000)],
    "30 digits": [line('{"timestamp": 123456789012345678901234567890, "id": ' + "9" * 20 + ', "x": "needle"}')],
    "long tool name": [line({"tool_name": "mcp__" + "x" * 90, "x": "needle"})],
    "control bytes": [line("".join(map(chr, range(32))) + "needle\x7f\x80\ufeff\U0010ffff")],
    "text of several lines": [line("first\nneedle\r\nlast")],
    "empty texts": [line("")] * 500,
}
FOUND = {  # filters that must find the odd event
    "session is a number": ["session", "Eq", "5"],
    "source is a list": ["source", "Eq", '["a"]'],
    "long tool name": ["tool", "Eq", "mcp__" + "x" * 90],
}
for name, odd in KINDS.items():
    lines = NORMAL + odd
    s = segment(name, lines)
    n = sum("needle" in x for x in lines)
    assert count(s) == n, (name, count(s), n)
    assert s.ix.ndocs() == sum(bool(x.strip()) for x in lines), (name, s.ix.ndocs())
    if name in FOUND:
        assert count(s, *FOUND[name]) == 1, (name, FOUND[name])
s = segment("one event", [line("needle")])
assert count(s) == 1 and s.ix.ndocs() == 1
print("ok", len(KINDS) + 1, "kinds of odd logs", flush=True)

# more values than 16 bits can number: value i of the first 10 stands in i + 2 events, each other in one
for field in ("tool", "source"):
    names = [f"{field}/{i}" for i in range(MANY)] + [f"{field}/{i}" for i in range(10) for _ in range(i + 1)]
    lines = [line({"tool_name": x, "x": "needle"}) if field == "tool" else line("needle", source=x) for x in names]
    s = segment("many " + field, lines)
    assert count(s) == len(names)
    for i in [*range(12), 255, 256, 257, 65534, 65535, 65536, 65537, MANY - 1]:
        assert count(s, field, "Eq", f"{field}/{i}") == (i + 2 if i < 10 else 1), (field, i)
    assert count(s, field, "Eq", f"{field}/{MANY}") == 0
    assert s.raw("needle", limit=1, where=[field, "Eq", f"{field}/{MANY - 1}"])["top"][0] == MANY - 1
    print("ok", MANY, "different values of", field, flush=True)

# the same moment as other loggers write it, one event each, and calls kept as JSON text
T = 1777975200  # 2026-05-05 10:00:00 UTC
STAMP = "2026-05-05T10:00:00Z"
NAMES = ("timestamp", "ts", "time", "@timestamp", "datetime", "created_at", "createdAt", "start_time")
TIMES = [{k: STAMP} for k in NAMES]
TIMES += [{"created": T}, {"ts": T * 1000}, {"time": T * 10**6}, {"start_time": T * 10**9}, {"message": {"ts": T}}]
NOT = [{"time": 12.5}, {"ts": "soon"}, {"time": None}, {"created_at": 1e30}]  # none of these is a moment
s = segment("times", [line({"x": "needle", **t}) for t in TIMES + NOT])
assert count(s) == len(TIMES + NOT)
assert count(s, "And", [["time", "Gte", T], ["time", "Lte", T]]) == len(TIMES)
asked = [{"id": "c1", "type": "function", "function": {"name": "look_up", "arguments": '{"q": "needle"}'}}]
CALLS = [asked, json.dumps(asked), json.dumps(asked)[:-3], "none", ""]  # a list, as text, cut, no list, empty
s = segment("calls", [line({"role": "assistant", "content": "needle", "tool_calls": c}) for c in CALLS])
assert count(s) == len(CALLS) and count(s, "tool", "Eq", "look_up") == 2
print("ok times and calls under other names", flush=True)
add.Helper.end_all()
print("all right")
