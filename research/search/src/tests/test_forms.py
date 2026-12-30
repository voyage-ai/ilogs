"""Tests of how log lines are read (ilogs_search/builders/logs.cpp, forms.py): every event by its form against every event by Python, on invented
events that are odd in all ways, and lines of jsonl against orjson.

  python tests/test_forms.py [SEED] [EVENTS]     from search/, with ILOGS_BIN as for add.py"""

import collections, contextlib, copy, io, json, os, random, sys, tempfile

import numpy as np
import orjson

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "ilogs_search/builders"), os.path.join(HERE, ".."), HERE]
import agents, fields, forms, prepare, test_sessions  # noqa: E402

TIME = test_sessions.TIME
WORDS = """user assistant gpt tool toolResult system tool_use tool_result toolCall tool_call function text progress function_call
custom_tool_call function_call_output custom_tool_call_output mcp_tool_call_end exec_command_end patch_apply_end message session_meta
response_item tool/call tool/result tool-result assistant.message session.start tool.execution_start tool.execution_complete
tool_execution_end PreToolUse PostToolUse PostToolUseFailure peer all agent_progress teammate_spawned agent_message sub_agent_activity
SubAgentActivity started collab_agent_spawn_end collab_agent_interaction_end CollabAgentToolCall spawn_agent send_input agent-name error
failed completed ok success @bob a/b /root xé\u2028 \U0001f600 \ue001\ue100 a\0b "q"\\ \x7f\x1f""".split(" ")
WORDS = [y for x in WORDS for y in x.split("\n")]
VALUES = [
    None,
    True,
    False,
    0,
    1,
    2,
    -1,
    1.0,
    0.0,
    2.5,
    1e30,
    1e-7,
    0.0001,
    0.00012,
    123456.789,
    2**53 + 1,
    2**63,
    2**70,
    -0.0,
    -2.5,
]
VALUES += [
    "",
    [],
    {},
    "x" * 80,
    "x" * 81,
    "é" * 80,
    "é" * 81,
    "\U0001f600" * 80,
    "\n" * 81,
    TIME,
    "2031-04-05T06:07:08.123456+02:00",
]
VALUES += [
    "2031-04-05 06:07:08",
    "2031-04-05T06:07",
    "1999-13-01T00:00:00Z",
    "2031-02-29T00:00:00Z",
    "2032-02-29T23:59:59.9999999Z",
]
VALUES += [
    "20310405T060708Z00000",
    "2031-04-05T06:07:08+0200",
    "0001-01-01T00:00:00",
    "1960-01-01T00:00:00Z",
    "2031-W14-6T06:07:08ZZ",
]
VALUES += [
    1.9e9,
    1900000000,
    1900000000123,
    1900000000123.5,
    99999999,
    5000000000,
    1900000000123456,
    1900000000999999999,
    1900000000123456.7,
    100000000000,
    999999999999999999,
    "9999-12-31T23:59:59Z",
    "x" * 256,
    "x" * 257,
    '[{"function": {"name": "ls", "arguments": "{}"}, "id": "c"}]',
    "[no",
    "Exit code: 1\nx",
    "a\nExit code: 0",
    "Exit code: 12a",
]
VALUES += [
    "Process exited with code -1",
    "web<|x|>",
    '{"a": [1, 2.50, {"c": null, "b": "\\u00e9"}]}',
    "{bad",
    "[1]",
    "3",
]
VALUES += [
    '{"exit_code": 1, "metadata": {"exit_code": 1.0}}',
    "<tool_call>x</tool_call>",
    "<tool_response>x</tool_response>",
]
VALUES += [
    '<tool_call>{"name": "ls", "arguments": {"b": 1, "a": 2}}</tool_call><tool_call> {no} </tool_call>',
    [{}],
    [1, "a", None],
]
VALUES += [
    '<tool_response>\u2003{"content": {"success": false}} </tool_response><tool_response>x',
    {"a": {"a": 1}, "id": "x"},
]
LINES = [
    '{"a":1}x',
    '{"a":1',
    '{"a":01}',
    '{"a":1.}',
    '{"a":.5}',
    '{"a":-}',
    '{"a":1e5}',
    '{"a":1e999}',
    '{"a":tru}',
    '{"a":"\\x"}',
    '{"a":"\\ud800"}',
]
LINES += [
    '{"type":"a","type":"tool_call","name":"x"}',
    '{"ty\\u0070e":"tool_call","name":"x"}',
    '{"id":"\\ud83d\\ude00\\/\\u001f"}',
    "{,}",
    '{"a":1,}',
]
LINES += [
    '{"a":[1,]}',
    '{"a":[,1]}',
    '{"a" :\t[ 1 , 2 ] }',
    '{"a":"\t"}',
    "{}",
    "{ }",
    " {}",
    "[1]",
    "",
    "no json",
    '{"a":' + "[" * 300 + "]" * 300 + "}",
]
LINES += [
    '{"timestamp":"%s","type":"x","n":1.50}' % TIME,
    '{"timestamp":"%s","type":"x","a":"\\u00e9\\n","n":1.5}' % TIME,
    '{"a":"\\ud83d\\u0041"}',
]


def known():
    """the events of the formats that test_sessions.py checks"""
    seen = []
    note = lambda f: lambda d, *a, **k: seen.append(copy.deepcopy(d)) or f(d, *a, **k)  # noqa: E731
    real = agents.calls, agents.results, agents.swarm
    agents.calls, agents.results, agents.swarm = map(note, real)
    try:
        test_sessions.check_formats()
    finally:
        agents.calls, agents.results, agents.swarm = real
    return seen


def places(d):
    yield d
    for x in d.values() if isinstance(d, dict) else d:
        if isinstance(x, (dict, list)):
            yield from places(x)


def logs(rng, events):
    names, base = [k for k in sorted(forms.keys())], known()

    def value(depth=0):
        k = rng.random()
        if k < 0.35 or depth > 4:
            return rng.choice(WORDS)
        if k < 0.6:
            return copy.deepcopy(rng.choice(VALUES))
        if k < 0.75:
            return [value(depth + 1) for _ in range(rng.randrange(1, 4))]
        return {rng.choice(names): value(depth + 1) for _ in range(rng.randrange(1, 6))}

    def other(d):
        """the same with other strings and numbers, so mostly of the same form"""
        for at in places(d):
            for k in at if isinstance(at, dict) else range(len(at)):
                if isinstance(at[k], str) and k not in ("role", "type") and rng.random() < 0.5:
                    at[k] = rng.choice(WORDS) + rng.choice(["", "", str(rng.random()), "y" * 80])
                elif type(at[k]) in (int, float) and at[k] and rng.random() < 0.5:
                    at[k] = type(at[k])(rng.choice([1, 7, 1900000001, 1900000001123]))
        return d

    out = []
    while len(out) < events:
        d = copy.deepcopy(rng.choice(base))
        for _ in range(rng.randrange(6)):
            at = rng.choice(list(places(d)))
            if isinstance(at, dict):
                at[rng.choice(list(at)) if at and rng.random() < 0.5 else rng.choice(names)] = value()
            else:
                at.append(value())
        meta = {
            k: rng.choice(["a", "b" * 90, 1, "", None, "é"])
            for k in rng.sample(names, 3)
            if k not in ("source", "text", "session")
        }
        names_of = rng.sample(["s", 0, 1, 77, -5, 2.5, None, True, ["a"], {"id": 7}, "", "é" * 300], 2)
        order = rng.random()
        for _ in range(rng.randrange(1, 12)):
            compact = rng.random() < 0.7
            text = json.dumps(d, ensure_ascii=rng.random() < 0.5, separators=(",", ":") if compact else None)
            if rng.random() < 0.03:
                text = rng.choice([*LINES, text[:-1], text + "x", " " + text])
            whole = {
                "text": text,
                "source": rng.choice(names_of),
                "session": rng.choice([f"s{len(out) % 9}", *names_of]),
                **meta,
                "more": {"b": [d, 1.5], "a": None},
            }
            whole = {k: whole[k] for k in sorted(whole, key=lambda k: hash((order, k)))}
            if "NaN" not in text and "Infinity" not in text:
                try:
                    forms.learn(
                        text.encode(), orjson.dumps({"metadata": {k: v for k, v in whole.items() if k != "text"}}), None
                    )
                    out.append(whole)
                except (TypeError, AttributeError):  # as a type that is a list: such a log cannot be read
                    pass
            d = other(copy.deepcopy(d))
    return out


def swept():
    """every value at every place of every format: first the plain ones, by which a form is learned"""
    values = ["x", "x" * 81, 7, 7.5, TIME, {"a b": 1}, ["x"]]
    values = [x for x in values for _ in range(2)] + VALUES  # a form is learned when it comes again
    values += [{}, "Exit code: 1", "\nExit code: 0", "@x", "a/b", "a<b", "/", "error", "ok", "all", "assistant", "tool"]
    block = lambda x: {"type": "text", "text": x}  # noqa: E731
    values = 2 * [[block("x")]] + 2 * [[block("x"), block("y")]] + values
    values += [[block(x)] for x in values if isinstance(x, str)] + [
        [block("x"), block(x)] for x in values if isinstance(x, str)
    ]
    for base in known():
        twice = copy.deepcopy(base)  # lists with two of everything
        for at in list(places(twice)):
            for v in at.values() if isinstance(at, dict) else ():
                if isinstance(v, list):
                    v += copy.deepcopy(v)
        for d in (base, twice):
            yield d
            yield d
            for at in list(places(d)):
                for k in list(at) if isinstance(at, dict) else range(len(at)):
                    was = at[k]
                    for v in values:
                        at[k] = v
                        yield d
                    at[k] = was


def check_swept():
    line = orjson.dumps({"path": "p", "metadata": {"source": "s", "session": "t"}}) + b"\n"
    texts = []
    for d in swept():
        with contextlib.suppress(TypeError, AttributeError):  # more than 64 bits; a type that is a list cannot be read
            x = orjson.dumps(d)
            forms.learn(x, line, None)
            texts.append(x)
    at = np.cumsum([0, *map(len, texts)])
    how = compare(b"".join(texts), at[:-1], at[1:], line * len(texts), np.arange(len(texts) + 1) * len(line))
    print(f"{len(texts)} events with one odd value each, by form as one by one; read by Python: {dict(how)}")


def plain(x):
    return x.tolist() if isinstance(x, np.ndarray) else [plain(v) for v in x] if isinstance(x, (list, tuple)) else x


def compare(text, start, end, meta, meta_at):
    """what the events say, by form and one by one; returns how Python was asked"""
    how, learn = collections.Counter(), forms.learn

    def counted(raw, line, kinds):
        r = learn(raw, line, kinds)
        how["odd or depends on a value" if kinds is None else "form" if r[1] else "form that depends on a value"] += 1
        return r

    free, forms.FREE = forms.FREE, 1e18
    forms.reader.cache_clear()
    forms.learn = counted
    try:
        got = forms.read(text, start, end, meta, meta_at)
    finally:
        forms.learn, forms.FREE = learn, free
        forms.reader.cache_clear()
    assert not got.pop("differ"), "an event read by its form differs"
    want = forms.read(text, start, end, meta, meta_at, True)
    want.pop("differ")
    for k in want:
        a, b = plain(got[k]), plain(want[k])
        assert a == b, (k, *next(((x, y) for x, y in zip(a, b) if x != y), ()))
    return how


def check_fault():
    """a fault in forms.py that gives wrong errors: does the reader find it, and are the events right then?"""
    out = lambda i: [{"type": "text", "text": "Exit code: 1\nx" if i % 9 == 7 else "ok"}, {"text": f"secret {i}"}]  # noqa: E731
    codex = lambda i, x: {"type": "response_item", "payload": {"type": x, "call_id": f"c{i}", "output": out(i)}}  # noqa: E731
    kinds = "function_call_output", "custom_tool_call_output"
    texts = [orjson.dumps(codex(i, kinds[i % 2])) for i in range(10000)]
    line = orjson.dumps({"path": "p", "metadata": {"source": "secret", "session": "t"}}) + b"\n"
    joined, keys_of, stderr = forms._joined, forms.keys, io.StringIO()
    with tempfile.TemporaryDirectory() as tmp:
        for ext, x in ((".text", [b"\xff" + x for x in texts]), (".meta", [line] * len(texts))):
            open(tmp + "/p" + ext, "wb").write(b"".join(x))
            at = np.cumsum([0, *map(len, x[:-1])]).astype(np.uint64)
            at.tofile(tmp + "/p" + {".text": ".doff", ".meta": ".moff"}[ext])
        todo = [(tmp + "/p", i, i + 2500) for i in range(0, 10000, 2500)]
        try:
            forms._joined = "".join
            forms.reader.cache_clear()
            with contextlib.redirect_stderr(stderr):
                got = fields.settled(todo, 2)[1]
        finally:
            forms._joined = joined
            forms.reader.cache_clear()
    errors = [r[1]["error"][c] for r in got for c in r[2]["error"].tolist()]
    said = stderr.getvalue()
    assert errors == ["error" if i % 9 == 7 else "ok" for i in range(10000)], "a fault gives wrong errors"
    assert "secret" not in said and "output[{type text}{text}]" in said, said
    # which events Python reads as well does not decide it: other keys give the forms other numbers, and other draws
    keys = forms.keys()
    at, meta_at = (np.cumsum([0, *map(len, x)]) for x in (texts[:2500], [line] * 2500))
    try:
        for k in range(30):
            forms.keys = lambda k=k: {**keys, **{f"{'Az'[k % 2]}q{i}": 0 for i in range(k // 2)}}
            forms._joined = "".join
            forms.reader.cache_clear()
            got = forms.read(b"".join(texts[:2500]), at[:-1], at[1:], line * 2500, meta_at)
            assert len(got["differ"]) == len(kinds), f"a fault is not found with {k // 2} more keys"
    finally:
        forms.keys, forms._joined = keys_of, joined
        forms.reader.cache_clear()
    print("a fault in forms.py is found and its events are read again")


def main(seed, events):
    check_swept()
    check_fault()
    rng = random.Random(seed)
    lines = 10 * logs(rng, events // 10)  # a form is learned at the latest when it comes the ninth time
    lines += [
        {**lines[0], "text": x * (1 << 20)} for x in ("no JSON \n", 'é"\\', "x\u2028\0")
    ]  # longer than what is read at once
    lines += [{**lines[0], "text": json.dumps({"type": "tool_call", "name": "x", "input": ["y" * 9] * 10**6})}]
    with tempfile.TemporaryDirectory() as tmp:
        log, bad = tmp + "/log.jsonl", []
        with open(log, "w") as f:
            at = 0
            for x in lines:
                x = json.dumps(x, ensure_ascii=rng.random() < 0.5)
                if rng.random() < 0.02:  # no JSON object: cut off, or something else
                    x = rng.choice([x[: rng.randrange(1, len(x))], "no JSON é", "[1]", '"x"', "7", "{", x + "}"])
                    bad.append(at)
                x += rng.choice(["\n"] * 50 + ["\n\n", "\r\n", "\n \t\n"])
                f.write(x)
                at += x.count("\n")
        odd = [prepare.Odd('a"é.jsonl') for _ in range(2)]
        parts = (
            prepare.by_lines(log, odd[0], tmp + "/p", 1 << 40),
            prepare.by_event(log, odd[1], tmp + "/q", 1 << 40, ""),
        )
        for x in odd:
            assert (x.lines, x.number, x.first, x.last) == (len(lines), len(bad), bad[0], bad[-1]), vars(x)
            assert not x.refuse()
        text, meta, off, moff = (open(parts[0][0].base + x, "rb").read() for x in prepare.Writer.EXT)
        assert (text, meta, off, moff) == tuple(open(parts[1][0].base + x, "rb").read() for x in prepare.Writer.EXT), (
            "prepare"
        )
    off, moff = (
        np.append(np.frombuffer(x, np.uint64), len(y)).astype(np.int64) for x, y in ((off, text), (moff, meta))
    )
    how = compare(text, off[:-1] + 1, off[1:], meta, moff)
    assert how["form"] and sum(how.values()) < len(lines), how  # the others by the answer for their form
    print(f"{len(lines)} odd events, by form as one by one; read by Python: {dict(how)}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1, int(sys.argv[2]) if len(sys.argv) > 2 else 40000)
