"""Logs with odd lines and odd events: each kind stands alone among normal lines in a small index of its own; it must be
built, and every event must be found. More than 65,535 different tools and sources: counts by value. Times and tool
calls under the names that other loggers give them. All logs here are made up.
Usage: python tests/test_odd_logs.py DIR"""

import gzip, json, os, shutil, sys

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
    "cut off": [line(call(1))[:-9]],
    "no JSON": ["needle: this is a line of a plain log", "{needle", "}"],
    "JSON, no object": ["5", '["needle"]', '"needle"', "null"],
    "a line 5000 levels deep": ['{"text": "needle", "a": ' + "[" * 5000 + "]" * 5000 + "}"],
    "5000 digits": ['{"text": "needle", "a": ' + "9" * 5000 + "}"],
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


def built(files):
    """(the events, what the build says) of an index of files, each given as bytes; None and the error: it is refused"""
    shutil.rmtree(W + "/lines", ignore_errors=True)
    os.makedirs(W + "/lines")
    names = [f"{W}/lines/{i}.jsonl" for i in range(len(files))]
    for f, x in zip(names, files):
        with open(f, "wb") as o:
            o.write(x)
    try:
        took = add.build(names, W + "/lines/x", 8, several=True)[1]
    except ValueError as e:
        assert not os.path.exists(W + "/lines/x"), "something is left of a refused build"
        return None, str(e)
    return Search(W + "/lines/x"), took.get("not_json")


# lines that are no JSON: found by their text, without fields, counted; a merge takes them along
whole, cut = [("\n".join(x) + "\n").encode() for x in (NORMAL, [line("one"), line(call(2))[:-9]])]
s, odd = built([whole, cut[:-1], cut, whole])
assert odd == (2, W + "/lines/1.jsonl", 2), odd
assert count(s) == 802 and count(s, "role", "Eq", "assistant") == 800 and count(s, "session", "Eq", "") == 2
assert s.search('"text": "{\\"type', count=True)["events"] == 2  # as the line has it, with its marks
s.add([W + "/lines/1.jsonl"])
s.add([W + "/lines/2.jsonl"])
s.merge()
assert count(s) == 804 and count(s, "session", "Eq", "") == 4 and s.ix.ndocs() == 804 + 2 + 2, (count(s), s.ix.ndocs())
big = b"".join((line("x" * 90 + str(i)) + "\n").encode() for i in range(120000))  # read in pieces, side by side
at = big.index(b"\n", len(big) * 3 // 4) + 1
s, odd = built([big[:at] + b"needle, no JSON\n" + big[at:] + b'{"text": "needle'])
assert odd == (2, W + "/lines/0.jsonl", big[:at].count(b"\n") + 1), odd
assert count(s) == 2 and s.ix.ndocs() == 120002
# files of blank lines beside others: they have no events
for files in ([b"\n", whole], [whole, b" \n\n"], [whole, b"", b"\n", whole]):
    s, odd = built(files)
    n = 400 * files.count(whole)
    assert odd is None and s.ix.ndocs() == n and count(s) == n, (odd, s.ix.ndocs(), count(s))
# a byte order mark is no part of the first line of a file (with add(), which reads small files, as well); elsewhere it is
mark = b"\xef\xbb\xbf"
s, odd = built([mark + whole, whole, mark, mark + b"\n" + whole, mark + big])
assert odd is None and s.ix.ndocs() == 3 * 400 + 120000 and count(s) == 1200, (odd, s.ix.ndocs(), count(s))
s.add([W + "/lines/0.jsonl"])
assert count(s) == 1600 and count(s, "role", "Eq", "assistant") == 1600 and s.ix.ndocs() == 121600
s, odd = built([whole + mark + whole])
assert odd == (1, W + "/lines/0.jsonl", 401) and count(s) == 800, odd
import prepare  # noqa: E402

with open(W + "/lines/0.jsonl", "wb") as f:
    f.write(mark + whole)
odd = prepare.Odd("x")
assert len([x for x in prepare.records(f.name, odd) if x[1]]) == 400 and not odd.number  # with split_key
# a run that was cut off in its first line, or in a character
for x in (b'{"text": "needle', b'{"text": "needle\n', b'{"text": "needle \xc3'):
    s, odd = built([x])
    assert count(s) == 1 and odd == (1, W + "/lines/0.jsonl", 1)
for x in (b"a,b\n1,2\n3,4\n", gzip.compress(whole * 9), b"needle in a plain log\n" * 400000, whole + b"no\n" * 500):
    s, why = built([whole, x])
    assert not s and why.startswith(W + "/lines/1.jsonl: ") and "no file of JSON lines" in why, why
print("ok lines that are no JSON", flush=True)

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
