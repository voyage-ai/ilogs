"""Events in one form, and copied history: python tests/test_normal.py WORK_DIR [seed]

Invented sessions are written in six log formats from one list of steps (words, thoughts, calls, results). The test
asks for the events back (unit.events() in one process and in several, a.each(text="events")) and compares them
with the steps. Some sessions are forks, made the way the real programs make them; which events are inherited is
known, and find, group, rule, sessions and outline with own=True must agree with plain loops over the steps.
"""

import glob
import json
import os
import random
import shutil
import subprocess
import sys

import common  # noqa: F401  (sets the paths)
import numpy as np

import events as normal
from audit import Audit
from search import Search

FORMATS = ("claude", "codex", "openai", "pi", "copilot", "tagged")
WORDS = "alpha bravo cedar delta ember fjord grove haven inlet jetty knoll ledge marsh notch oasis".split()
TOOLS = (("shell", "command"), ("read_file", "path"), ("write_file", "path"))


def sentence(r, n=5):
    return " ".join(r.choice(WORDS) for _ in range(n))


def steps_of(r, length, tag):
    """the steps of a session: (kind, text) or ("call", tool, args, id) or ("result", id, text, failed)"""
    out = [("system", "you are " + sentence(r)), ("message", f"task {tag}: " + sentence(r))]
    for i in range(length):
        if r.random() < 0.3:
            out.append(("thought", sentence(r)))
        if r.random() < 0.4:
            out.append(("said", sentence(r)))
        tool, key = r.choice(TOOLS)
        value = f"make test_{r.randrange(9)}" if key == "command" else f"src/{r.choice(WORDS)}.py"
        ident = f"call_{tag}_{i:03d}_{r.getrandbits(32):08x}"
        out.append(("call", tool, {key: value}, ident))
        failed = r.random() < 0.25
        out.append(("result", ident, ("error: " if failed else "ok ") + sentence(r), failed))
    out.append(("said", "done " + sentence(r)))
    return out


def storm_steps(tag, tries):
    """the same failing command again and again, each time after another wait and with another number"""
    out = [("message", f"task {tag}")]
    for i in range(tries):
        ident = f"call_{tag}_storm_{i}"
        command = f"sleep {2 * i + 1} && curl -s http://localhost:8080/health?try={i}"
        out.append(("call", "shell", {"command": command}, ident))
        out.append(("result", ident, "error: connection refused", True))
    return out + [("said", "it does not answer")]


class Writer:
    """Steps as lines of one log format. Every line knows which steps it holds."""

    def __init__(self, fmt, name, t0, r):
        self.fmt, self.name, self.t, self.r = fmt, name, t0, r
        self.lines, self.held = [], []  # the JSON of a line, the steps in it
        self.uuid = None
        if fmt == "codex":
            self.ident = f"thread-{r.getrandbits(48):012x}"
            self.put({"type": "session_meta", "payload": {"id": self.ident, "cwd": "/work"}}, [("system", "")])

    def stamp(self):
        self.t += self.r.randrange(1, 9)
        t = self.t
        return f"2026-03-{1 + t // 86400:02d}T{t % 86400 // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}Z"

    def put(self, d, steps):
        if self.fmt in ("claude", "codex", "copilot", "pi"):
            d = {"timestamp": self.stamp(), **d}
        if self.fmt == "claude":
            new = f"u-{self.r.getrandbits(64):016x}"
            d = {**d, "uuid": new, "parentUuid": self.uuid, "sessionId": self.name, "isSidechain": False}
            self.uuid = new
        if self.fmt in ("pi", "copilot"):
            new = f"{self.r.getrandbits(32):08x}"
            d = {**d, "id": new, "parentId": self.uuid}
            self.uuid = new
        if self.fmt == "openai":
            self.t += self.r.randrange(1, 9)
            d = {**d, "created": 1772323200 + self.t}
        self.lines.append(d)
        self.held.append(steps)

    @staticmethod
    def words_after_thought(steps, j):
        return steps[j - 1][0] == "thought" and steps[j][0] == "said"

    def add(self, steps):
        """a turn of the agent (thought, words, calls) is one line where the format allows it"""
        i = 0
        while i < len(steps):
            if steps[i][0] in ("thought", "said", "call") and self.fmt != "codex":
                j = i + 1
                while j < len(steps) and (steps[j][0] == "call" or self.words_after_thought(steps, j)):
                    j += 1
                getattr(self, "turn_" + self.fmt)(steps[i:j])
                i = j
            else:
                getattr(self, "one_" + self.fmt)(steps[i])
                i += 1

    # ---- Claude Code
    def turn_claude(self, turn):
        blocks = []
        for s in turn:
            if s[0] == "thought":
                blocks.append({"type": "thinking", "thinking": s[1]})
            elif s[0] == "said":
                blocks.append({"type": "text", "text": s[1]})
            else:
                blocks.append({"type": "tool_use", "id": s[3], "name": s[1], "input": s[2]})
        self.put({"type": "assistant", "message": {"role": "assistant", "content": blocks}}, turn)

    def one_claude(self, s):
        if s[0] == "result":
            block = {"type": "tool_result", "tool_use_id": s[1], "content": s[2], "is_error": s[3]}
            self.put({"type": "user", "message": {"role": "user", "content": [block]}}, [s])
        elif s[0] == "message":
            self.put({"type": "user", "message": {"role": "user", "content": s[1]}}, [s])
        else:
            self.put({"type": "system", "content": s[1], "subtype": "note"}, [s])

    # ---- Codex
    def one_codex(self, s):
        kind = s[0]
        if kind == "call":
            p = {"type": "function_call", "name": s[1], "arguments": json.dumps(s[2]), "call_id": s[3]}
        elif kind == "result":
            body = {"output": s[2], "metadata": {"exit_code": 1 if s[3] else 0}}
            p = {"type": "function_call_output", "call_id": s[1], "output": json.dumps(body)}
        elif kind == "thought":
            p = {"type": "reasoning", "summary": [{"type": "summary_text", "text": s[1]}]}
        else:
            role = {"said": "assistant", "message": "user", "system": "developer"}[kind]
            block = {"type": "output_text" if kind == "said" else "input_text", "text": s[1]}
            p = {"type": "message", "role": role, "content": [block]}
        self.put({"type": "response_item", "payload": p}, [s])

    # ---- chat completions
    def turn_openai(self, turn):
        said, calls = [s for s in turn if s[0] == "said"], [s for s in turn if s[0] == "call"]
        thought = [s for s in turn if s[0] == "thought"]
        m = {"role": "assistant", "content": said[0][1] if said else None}
        if thought:
            m["reasoning_content"] = thought[0][1]
        if calls:
            m["tool_calls"] = [
                {"id": s[3], "type": "function", "function": {"name": s[1], "arguments": json.dumps(s[2])}}
                for s in calls
            ]
        self.put(m, thought + said + calls)

    def one_openai(self, s):
        if s[0] == "result":
            self.put({"role": "tool", "tool_call_id": s[1], "content": s[2], "is_error": s[3]}, [s])
        else:
            self.put({"role": "user" if s[0] == "message" else "system", "content": s[1]}, [s])

    # ---- pi
    def turn_pi(self, turn):
        blocks = []
        for s in turn:
            if s[0] == "thought":
                blocks.append({"type": "thinking", "thinking": s[1]})
            elif s[0] == "said":
                blocks.append({"type": "text", "text": s[1]})
            else:
                blocks.append({"type": "toolCall", "id": s[3], "name": s[1], "arguments": s[2]})
        self.put({"type": "message", "message": {"role": "assistant", "content": blocks}}, turn)

    def one_pi(self, s):
        if s[0] == "result":
            text = [{"type": "text", "text": s[2]}]
            m = {"role": "toolResult", "toolCallId": s[1], "content": text, "isError": s[3]}
        else:
            m = {"role": "user" if s[0] == "message" else "system", "content": [{"type": "text", "text": s[1]}]}
        self.put({"type": "message", "message": m}, [s])

    # ---- Copilot
    def turn_copilot(self, turn):
        said, calls = [s for s in turn if s[0] == "said"], [s for s in turn if s[0] == "call"]
        thought = [s for s in turn if s[0] == "thought"]
        data = {"content": said[0][1] if said else ""}
        data["toolRequests"] = [{"toolCallId": s[3], "name": s[1], "arguments": s[2]} for s in calls]
        if thought:
            data["reasoning"] = thought[0][1]
        self.put({"type": "assistant.message", "data": data}, thought + said + calls)

    def one_copilot(self, s):
        if s[0] == "result":
            data = {"toolCallId": s[1], "success": not s[3], "result": {"content": s[2]}}
            self.put({"type": "tool.execution_complete", "data": data}, [s])
        elif s[0] == "message":
            self.put({"type": "user.message", "data": {"content": s[1]}}, [s])
        else:
            self.put({"type": "session.info", "data": {"text": s[1]}}, [s])

    # ---- text with tags, without ids and times
    def turn_tagged(self, turn):
        said, calls = [s for s in turn if s[0] == "said"], [s for s in turn if s[0] == "call"]
        thought = [s for s in turn if s[0] == "thought"]
        value = "".join(f"<think>{s[1]}</think>\n" for s in thought) + (said[0][1] if said else "")
        for s in calls:
            value += "\n<tool_call>\n" + json.dumps({"name": s[1], "arguments": s[2]}) + "\n</tool_call>"
        self.put({"from": "gpt", "value": value}, thought + said + [("call", s[1], s[2], None) for s in calls])

    def one_tagged(self, s):
        if s[0] == "result":
            body = json.dumps({"content": {"output": s[2], "exit_code": 1 if s[3] else 0}})
            value = f"<tool_response>\n{body}\n</tool_response>"
            self.put({"from": "tool", "value": value}, [("result", None, body, s[3])])
        else:
            self.put({"from": "human" if s[0] == "message" else "system", "value": s[1]}, [s])


def fork(r, parent, name, cut, way):
    """A new session that begins with the first `cut` lines of `parent`, copied as the real programs do it"""
    w = Writer(parent.fmt, name, parent.t + 500, r)
    if way == "restamped":  # Codex: its head names the session it comes from; copies get the time of the fork
        w.lines[0]["payload"]["forked_from_id"] = parent.ident
        for d, held in zip(parent.lines[:cut], parent.held[:cut]):
            w.lines.append({**d, "timestamp": w.lines[0]["timestamp"]})
            w.held.append(held)
    elif way == "marked":  # Claude Code: new ids, each copy names the event it copies
        for d, held in zip(parent.lines[:cut], parent.held[:cut]):
            new = f"u-{r.getrandbits(64):016x}"
            origin = {"sessionId": parent.name, "messageUuid": d["uuid"]}
            w.lines.append({**d, "uuid": new, "parentUuid": w.uuid, "sessionId": name, "forkedFrom": origin})
            w.held.append(held)
            w.uuid = new
    else:  # the lines as they are
        w.lines += [dict(d) for d in parent.lines[:cut]]
        w.held += [list(h) for h in parent.held[:cut]]
        w.uuid = w.lines[-1].get("uuid", w.lines[-1].get("id"))
    w.copied = (len(w.lines) - cut, len(w.lines))
    w.t = max(w.t, parent.t) + 500
    return w


def invent(r):
    sessions = []
    for k in range(36):
        fmt = FORMATS[k % len(FORMATS)]
        w = Writer(fmt, f"{fmt}_{k:02d}.jsonl", 3000 * k, r)
        w.add(storm_steps(f"s{k}", 6) if 12 <= k < 18 else steps_of(r, r.randrange(4, 30), f"s{k}"))
        sessions.append(w)
    forks = []
    for k, parent in enumerate(sessions[:12]):
        way = {"claude": "marked" if k >= 6 else "same", "codex": "restamped"}.get(parent.fmt, "same")
        if parent.fmt == "tagged":
            continue  # no ids and no times: equal lines say nothing, and the index must not call them inherited
        cut = r.randrange(7, len(parent.lines))
        w = fork(r, parent, f"{parent.fmt}_fork_{k:02d}.jsonl", cut, way)
        w.add(steps_of(r, r.randrange(3, 9), f"f{k}"))
        forks.append(w)
    # two sessions that start with the same prompt and the same first words, without times: no fork
    twins = []
    for k in range(2):
        w = Writer("tagged", f"tagged_twin_{k}.jsonl", 0, r)
        w.add([("system", "you are a twin"), ("message", "task twin"), ("said", "I start"), ("said", "I go on")])
        w.add(steps_of(r, 5, f"t{k}"))
        twins.append(w)
    return sessions + forks + twins


def write(sessions, path):
    with open(path, "w") as f:
        for w in sessions:
            for i, d in enumerate(w.lines):
                f.write(json.dumps({"text": json.dumps(d), "source": w.fmt, "session": w.name, "line": i}) + "\n")


def expected(step):
    kind = step[0]
    if kind == "call":
        return ("call", step[1], json.dumps(step[2], sort_keys=True), step[3])
    if kind == "result":
        return ("result", step[1], step[2], bool(step[3]))
    return (kind, step[1])


def seen(part):
    if part["kind"] == "call":
        return ("call", part["tool"], json.dumps(part["args"], sort_keys=True), part["id"])
    if part["kind"] == "result":
        return ("result", part["id"], part["text"], part["failed"])
    return (part["kind"], part["text"])


def normal_events(unit, own):
    parts = unit.events(own=own)
    return [(p["event"], seen(p), p["inherited"], p.get("call"), p.get("command"), p.get("path")) for p in parts]


def storm_of(unit):
    found = normal.storms(list(unit.events()), least=3)
    return [(n, call["event"], key) for n, call, key in found]


def check_events(a, sessions, first, copied):
    for procs in (1, 4):
        got = dict(a.each_parallel(normal_events, by="session", procs=procs, args=(False,)))
        for w in sessions:
            want = [(first[w.name] + i, expected(s)) for i, held in enumerate(w.held) for s in held]
            have = [(e, what) for e, what, *_ in got[w.name]]
            assert have == want, (w.name, [x for x in zip(have, want) if x[0] != x[1]][:3], len(have), len(want))
            # a result names the event of its call, and has the command or path of the call
            call_at, said = {}, {}
            for e, what, _, call, command, path in got[w.name]:
                if what[0] == "call":
                    call_at.setdefault(what[3], e)
                    said[e] = command or path
                    args = json.loads(what[2])
                    assert (command or path) == (args.get("command") or args.get("path")), (w.name, what)
                elif what[0] == "result" and what[1] is not None:
                    assert call == call_at[what[1]] and (command or path) == said[call], (w.name, e, call)
            assert [c for _, _, c, *_ in got[w.name]] == [bool(copied[e]) for e, *_ in got[w.name]], w.name
        own = dict(a.each_parallel(normal_events, by="session", procs=procs, args=(True,)))
        for w in sessions:
            assert [x[:3] for x in own[w.name]] == [x[:3] for x in got[w.name] if not x[2]], w.name
    whole = [(p["event"], seen(p)) for p in a.each({"where": ["source", "Eq", "pi"]}, text="events", own=False)]
    want = [
        (first[w.name] + i, expected(s))
        for w in sessions
        if w.fmt == "pi"
        for i, held in enumerate(w.held)
        for s in held
    ]
    assert whole == want


def check_own(a, sessions, copied, n):
    texts = [json.dumps(d) for w in sessions for d in w.lines]
    for word in WORDS[:6]:
        hits = np.array([word in t for t in texts])
        for own in (True, False):
            total = int((hits & ~copied).sum()) if own else int(hits.sum())
            found = a.find(word, own=own, limit=5)
            assert found["total"] == total, (word, own, found["total"], total)
            assert ("copied_history" in found) == (own and bool((hits & copied).any()))
            groups = a.group(word, by="session", own=own, limit=None, budget=None)
            assert sum(x["events"] for x in groups["rows"]) == total
            assert a.find({"text": word, "own": own}, own=not own, limit=5)["total"] == total  # the query decides
    # what is left without the copies still knows the text it was found by: snippets, groups of an expression
    word = next(w for w in WORDS if any(w in texts[e] for e in np.flatnonzero(copied)))
    for own in (True, False):
        shown = a.find(word, show="snippet", limit=None, budget=None, own=own)["hits"]
        lines = a.find(word, show="line", limit=None, budget=None, own=own)["hits"]
        assert shown and all(word in x["snippet"] and word in y["line"] for x, y in zip(shown, lines)), (word, own)
        found = a.group(regex=f"({word})", by="capture", own=own)
        assert [x["key"] for x in found["rows"]] == [word] and found["total"] == len(shown), (own, found)
    # rule: a failed event with no later call in its session, against a loop
    session_of = [w.name for w in sessions for _ in w.lines]
    is_call = [any(s[0] == "call" for s in held) for w in sessions for held in w.held]
    failed = a._tools.failed_at(a.ix, np.arange(n, dtype=np.uint64)).astype(bool)
    for own in (True, False):
        want = 0
        for e in np.flatnonzero(failed).tolist():
            if own and copied[e]:
                continue
            want += not any(session_of[j] == session_of[e] and is_call[j] for j in range(e + 1, min(n, e + 400)))
        got = a.rule("failed", "call", kind="no_after", own=own, limit=None, budget=None)
        assert got["total"] == want, (own, got["total"], want)
    # the survey: a fork holds the writes of its parent; without the copies that is no overwrite
    for fmt in ("claude", "pi", "codex"):
        wrote = {}
        for w in sessions:
            lo, hi = getattr(w, "copied", (0, 0))
            for i, held in enumerate(w.held):
                for s in held:
                    if w.fmt == fmt and s[0] == "call" and s[1] == "write_file" and not lo <= i < hi:
                        wrote.setdefault(s[2]["path"], set()).add(w.name)
        survey = a.outline(where=["source", "Eq", fmt], budget=None)
        over = [s for s in survey["sections"] if "over" in s.get("title", "")]
        if not any(len(v) > 1 for v in wrote.values()):
            assert not over, (fmt, over)
        assert a.outline(where=["source", "Eq", fmt], budget=None, own=False)["scope"]["events"] >= 0


def check_torn(work, r):
    """A record that the log holds cut over two or three lines, none of them JSON, comes once from unit.events(), under
    the event of its first line and with lines=<how many>; the records around it are as ever."""
    from add import build

    sessions, want, torn, n = [], {}, {}, 0
    for k, fmt in enumerate(FORMATS):
        w = Writer(fmt, f"torn_{fmt}.jsonl", 3000 * k, r)
        w.add(steps_of(r, r.randrange(8, 20), f"x{k}"))
        sessions.append(w)
    with open(f"{work}/torn.jsonl", "w") as f:
        for w in sessions:
            want[w.name] = []
            for i, d in enumerate(w.lines):
                text = json.dumps(d)
                pieces = [text]
                while i % 4 == 1 and len(text) > 40 and text[0] == "{":
                    cuts = sorted(r.sample(range(5, len(text) - 5), r.randrange(1, 3)))
                    pieces = [text[a:b] for a, b in zip([0] + cuts, cuts + [len(text)])]
                    if not any(p[0] == "{" for p in pieces[1:]):
                        break
                want[w.name] += [(n, expected(s)) for s in w.held[i]]
                if len(pieces) > 1:
                    torn[n] = len(pieces)
                for piece in pieces:
                    f.write(json.dumps({"text": piece, "source": w.fmt, "session": w.name, "line": n}) + "\n")
                    n += 1
    build([f"{work}/torn.jsonl"], f"{work}/index_torn", threads=8)
    a = Audit(Search(f"{work}/index_torn", threads=4, new_dir=f"{work}/new_torn"), threads=4)
    assert a.ix.ndocs() == n and torn
    got = dict(a.each_parallel(normal_events, by="session", procs=2, args=(False,)))
    for w in sessions:
        have = [(e, what) for e, what, *_ in got[w.name]]
        assert have == want[w.name], (w.name, [x for x in zip(have, want[w.name]) if x[0] != x[1]][:3])
    lines = {p["event"]: p.get("lines") for p in a.each(f"e0..e{n - 1}", text="events", own=False)}
    assert {e: k for e, k in lines.items() if k} == torn, (lines, torn)
    return len(torn)


def check_forked_twice(work, r):
    """Forks of forks, whose copies name the id that the event had in the fork: every session keeps its own events. And
    forks.py finds the same in a finished index, from which the prepared parts are gone"""
    sessions = []
    for k in range(40):
        family = [Writer("claude", f"root_{k:02d}.jsonl", 20000 * k, r)]
        family[0].add(steps_of(r, r.randrange(6, 20), f"r{k}"))
        for i in range(r.randrange(2, 5)):
            parent = r.choice(family[-2:])
            family.append(fork(r, parent, f"fork_{k:02d}_{i}.jsonl", r.randrange(7, len(parent.lines) + 1), "marked"))
            family[-1].add(steps_of(r, r.randrange(3, 9), f"f{k}_{i}"))
        r.shuffle(family)
        sessions += family
    write(sessions, f"{work}/twice.jsonl")
    from add import build

    index = f"{work}/index_twice"
    build([f"{work}/twice.jsonl"], index, threads=8)
    copied = [lo <= i < hi for w in sessions for lo, hi in [getattr(w, "copied", (0, 0))] for i in range(len(w.lines))]
    found = Audit(Search(index, threads=4, new_dir=f"{work}/new_twice"), threads=4).inherited(np.arange(len(copied)))
    wrong = np.flatnonzero(found != np.array(copied))
    assert not len(wrong), (len(wrong), wrong[:10], int(found.sum()), sum(copied))
    for path in glob.glob(f"{index}/**/forks.bin", recursive=True):
        was = open(path, "rb").read()
        os.remove(path)
        script = os.path.join(os.path.dirname(sys.modules["add"].__file__), "forks.py")
        subprocess.run([sys.executable, script, os.path.dirname(path)], check=True, stdout=subprocess.DEVNULL)
        assert open(path, "rb").read() == was, path
    print(f"forks of forks: {sum(copied)} inherited events of {len(sessions)} sessions; forks.py finds them again")


def main():
    work, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
    r = random.Random(seed)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    sessions = invent(r)
    write(sessions, f"{work}/logs.jsonl")
    from add import build

    build([f"{work}/logs.jsonl"], f"{work}/index", threads=8)
    a = Audit(Search(f"{work}/index", threads=4, new_dir=f"{work}/new"), threads=4)
    first, n = {}, 0
    for w in sessions:
        first[w.name] = n
        n += len(w.lines)
    assert a.ix.ndocs() == n
    copied = np.zeros(n, bool)
    for w in sessions:
        lo, hi = getattr(w, "copied", (0, 0))
        copied[first[w.name] + lo : first[w.name] + hi] = True

    check_events(a, sessions, first, copied)
    print(f"events: {n} log events of {len(sessions)} sessions in {len(FORMATS)} formats agree with their steps")

    found = a.inherited(np.arange(n))
    assert np.array_equal(found, copied), (np.flatnonzero(found != copied)[:10], int(found.sum()), int(copied.sum()))
    forks_ = [w for w in sessions if hasattr(w, "copied")]
    rows = a.sessions(where=["inherited", "Gt", 0], limit=None, budget=None)["rows"]
    assert {x["session"]: x["inherited"] for x in rows} == {w.name: w.copied[1] - w.copied[0] for w in forks_}
    card = a.outline(forks_[0].name)["card"]
    assert card["inherited"].startswith(f"{forks_[0].copied[1] - forks_[0].copied[0]} events"), card
    # "most errors" of the survey counts what a session did itself: of a fork, not the errors in its copied history
    errors_of = lambda name, own: sum(
        1 for _ in a.each({"where": ["And", [["session", "Eq", name], ["error", "Eq", "error"]]]}, text=None, own=own)
    )
    by_own = sorted(((errors_of(w.name, True), w.name) for w in sessions), key=lambda x: -x[0])
    most = next(x for x in a.outline(budget=None)["sections"] if x["title"] == "most errors")["rows"]
    assert [x["errors"] for x in most] == [n for n, _ in by_own[:3]], (most, by_own[:4])
    assert all(x["errors"] == errors_of(x["session"], True) for x in most)
    whole = next(x for x in a.outline(budget=None, own=False)["sections"] if x["title"] == "most errors")["rows"]
    assert all(x["errors"] == errors_of(x["session"], False) for x in whole)
    # the totals of the survey and its kinds of failures, of the whole index and of some sessions
    some = [w.name for w in forks_[:3]] + [sessions[0].name]
    for where in (None, ["session", "In", some]):
        query = {"where": where} if where else f"e0..e{n - 1}"
        failed = ["error", "Eq", "error"] if where is None else ["And", [where, ["error", "Eq", "error"]]]
        for own in (True, False):
            survey = a.outline(where=where, budget=10**6, own=own)
            events = [x["event"] for x in a.each(query, text=None, own=own)]
            errors = sum(1 for _ in a.each({"where": failed}, text=None, own=own))
            assert (survey["scope"]["events"], survey["scope"]["errors"]) == (len(events), errors), (where, own)
            copies = sum(1 for _ in a.each(query, text=None, own=False)) - len(events)
            assert int(survey.get("copied_history", "0").split()[0]) == copies, (where, own, survey["copied_history"])
            for x in (x for s in survey["sections"] if s["title"].startswith("kinds of failures") for x in s["rows"]):
                assert not own or not copied[int(x["ref"][1:])], (where, x)
                group = a.group(query, by="pattern", level=2, failed=True, limit=None, budget=None, own=own)["rows"]
                assert x["events"] == next(g["events"] for g in group if g["pattern"] == x["pattern"]), (where, own, x)
    print(f"forks: {len(forks_)} forks with {int(copied.sum())} inherited events found, none elsewhere")

    check_own(a, sessions, copied, n)
    print("own: find, group, rule and outline leave copied history out and agree with plain loops")

    got = dict(a.each_parallel(storm_of, by="session", procs=2))
    stormy = {w.name for k, w in enumerate(sessions[:36]) if 12 <= k < 18}
    for name in stormy:
        assert [x[0] for x in got[name]] == [6], (name, got[name])
        assert a.sessions(where=["session", "Eq", name], detail=True)["rows"][0].get("failed_repeat", 1) < 3
    assert normal.retry_key("shell", "sleep 5 && cd /tmp/a1 && make test_3") == normal.retry_key("shell", "make test_9")
    assert normal.retry_key("shell", "make lint") != normal.retry_key("shell", "make test")
    storm = a.storms(least=6, limit=None, budget=None)
    assert {x["session"] for x in storm["rows"] if x["tries"] == 6} >= stormy, storm
    loop = sum(len([x for x in v if x[0] >= 6]) for v in got.values())
    assert storm["total"] == loop, (storm["total"], loop)
    print("storms: six tries with changing waits and numbers are one row; a.storms() agrees with the loop")
    print(f"torn: {check_torn(work, r)} records cut over several lines come as one event each")
    check_forked_twice(work, r)
    print("ok")


if __name__ == "__main__":
    main()
