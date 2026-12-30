"""One form for the events of all log formats: what an agent said, thought, called and got back.

    parts(d)                 the parts of one parsed event of a log, as dicts
    Linker                   ties results to their calls inside a session, and names calls that are logged twice
    retry_key(tool, what)    equal for tries of the same command, whatever they wait for and whatever numbers change
    storms(events, least)    rows of failed calls with the same retry key

A part has: kind, text, and for calls and results tool, args, command, path, key, id, failed.

  kind     said (words of the agent), thought (its reasoning), call, result, message (words to the agent: the user,
           another agent, a prompt put in by a program), system (all else: the system prompt, state of the program)
  text     the words; of a result its output; of a call nothing (see args)
  args     the arguments of a call as a dict (a string that is no JSON: {"input": string})
  command  the shell command or code of a call, as one string; path: the file it reads or writes. None if it has none
  key      retry_key(tool, command or path or args)
  id       the id of the call, of a call and of its result; None if the format has none
  failed   of a result: it is an error. Of a call: None, until Linker sees its result

The calls and results are those that the index counts (ilogs_search/builders/agents.py reads them), so numbers agree with the tools.
"""

import json
import os
import re
import sys

import orjson

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ilogs_search", "builders"))
import agents  # noqa: E402

KINDS = ("said", "thought", "call", "result", "message", "system")
COMMAND_KEYS = ("command", "cmd", "script", "code", "commands", "shell_command", "bash_command")
PATH_KEYS = ("file_path", "path", "filePath", "filename", "file", "notebook_path", "target_file", "absolute_path")
PATCH_FILE = re.compile(r"^\*\*\* (?:Update|Add|Delete) File: (.+)$", re.M)
THOUGHT_BLOCKS = ("thinking", "reasoning", "redacted_thinking", "summary_text", "reasoning_text")
THINK = re.compile(r"<think>(.*?)</think>", re.S)
# what an agent puts before a command when it tries again: a wait, a change of folder, a limit of time
WAIT = re.compile(r"^\s*(?:(?:sleep|timeout)\s+[\d.]+[smh]?\s*(?:&&|;)?\s*|cd\s+\S+\s*(?:&&|;)\s*)+")
NUMBER = re.compile(r"\d+")
SAID_BY = {"assistant": "said", "gpt": "said", "model": "said", "user": "message", "human": "message"}


def _flat(x):
    """the text of a content: a string, or the texts of its blocks"""
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        return "\n".join(t for t in (_flat(b) for b in x) if t)
    if isinstance(x, dict):
        for k in ("text", "content", "output", "stdout", "result", "value", "body", "message"):
            if isinstance(x.get(k), (str, list, dict)) and x[k]:
                return _flat(x[k])
    return ""


def arguments(x):
    """the arguments of a call as a dict"""
    if isinstance(x, dict):
        return x
    if isinstance(x, str) and x[:1] in "{[":
        try:
            parsed = orjson.loads(x)
            return parsed if isinstance(parsed, dict) else {"input": parsed}
        except orjson.JSONDecodeError:
            pass
    return {} if x in (None, "") else {"input": x}


def command_and_path(args):
    command = next((args[k] for k in COMMAND_KEYS if args.get(k)), None)
    if isinstance(command, list):  # ["bash", "-lc", "the command"]
        words = [str(w) for w in command]
        command = words[-1] if len(words) == 3 and words[1].startswith("-") else " ".join(words)
    path = next((args[k] for k in PATH_KEYS if isinstance(args.get(k), str) and args[k]), None)
    whole = args.get("input") if isinstance(args.get("input"), str) else command if isinstance(command, str) else ""
    if path is None and whole and "*** " in whole:
        named = PATCH_FILE.search(whole)
        path = named.group(1).strip() if named else None
    return (command if isinstance(command, str) else None), path


def retry_key(tool, what):
    """One key for all tries of a command: waits and changes of folder before it are dropped, numbers are masked.
    what: the command, the path or the arguments."""
    if not isinstance(what, str):
        what = json.dumps(what, sort_keys=True, default=str)
    return f"{tool or ''}: {NUMBER.sub('#', WAIT.sub('', what)).strip()}"


def _part(kind, text="", **more):
    return {"kind": kind, "text": text, **more}


def _call(c, failed=None):
    args = arguments(c.arguments)
    command, path = command_and_path(args)
    key = retry_key(c.name, command or path or args)
    return _part("call", "", tool=c.name, args=args, command=command, path=path, key=key, id=c.ident, failed=failed)


def _result(ident, failed, text):
    return _part("result", text, id=ident, failed=bool(failed))


def _words(role, text):
    return _part(SAID_BY.get(role, "system"), text)


def _codex(d, p):
    kind = p.get("type")
    event = agents._dict(p.get("event"))
    if event:  # a stream of events in a payload
        if event.get("type") == "tool/call":
            return [_call(c) for c in agents.calls(d)]
        if event.get("type") == "tool/result":
            blocks = agents._dicts(agents._dict(agents._dict(event.get("data")).get("message")), "content")
            texts = [_flat(b) for b in blocks if b.get("type") == "tool-result"]
            return [_result(i, f, t) for (i, f), t in zip(agents.results(d), texts)]
    made, held = agents._codex_calls(p), agents._codex_result(p)
    out = [_call(c) for c in made]
    if held:
        body = p.get("output") if "output" in p else p.get("aggregated_output") or p.get("stdout") or p.get("result")
        if isinstance(body, str) and body[:1] == "{" and '"output"' in body[:40]:
            try:
                body = orjson.loads(body).get("output", body)
            except orjson.JSONDecodeError:
                pass
        text = body if isinstance(body, str) else _flat(body) or ("" if body is None else json.dumps(body, default=str))
        out += [_result(i, f, text) for i, f in held]
    if out:
        return out
    if kind == "message":
        return [_words(p.get("role"), _flat(p.get("content")))]
    if kind in ("reasoning", "agent_reasoning"):
        return [_part("thought", _flat(p.get("summary")) or _flat(p.get("content")) or _flat(p.get("text")))]
    if kind == "agent_message":
        return [_part("said", _flat(p.get("message")))]
    if kind == "user_message":
        return [_part("message", _flat(p.get("message")))]
    return [_part("system", _flat(p.get("message")) if isinstance(p.get("message"), str) else "")]


def _tagged(role, value, made, held):
    """Text with calls and results in tags"""
    out = [_part("thought", t.strip()) for t in THINK.findall(value) if t.strip()]
    rest = agents.TAGGED_RESULT.sub("", agents.TAGGED_CALL.sub("", THINK.sub("", value))).strip()
    if rest and not held:
        out.append(_words(role, rest))
    out += [_call(c) for c in made]
    out += [_result(i, f, t) for (i, f), t in zip(held, agents.TAGGED_RESULT.findall(value))]
    return out


def parts(d, error=""):
    """The parts of one event of a log (a dict), in their order. error: what the index says of the event ("error",
    "ok" or ""); some formats say only there that a result failed."""
    if not isinstance(d, dict):
        return [_part("system", d if isinstance(d, str) else "")]
    kind = d.get("type")
    if kind == "progress":  # an event of a subagent inside an event of the main agent
        inner = agents._dict(agents._dict(d.get("data")).get("message"))
        return parts(inner, error) if inner else [_part("system")]
    if isinstance(d.get("payload"), dict):
        return _codex(d, d["payload"])
    made, held = agents.calls(d), agents.results(d, error)
    m = agents._message(d)
    data = agents._dict(d.get("data"))
    role = m.get("role") or d.get("role") or d.get("from") or (kind if kind in SAID_BY else None)
    if isinstance(d.get("value"), str):
        return _tagged(role, d["value"], made, held)
    out, calls, results = [], iter(made), iter(held)
    for holder in (m, data):
        for name in ("reasoning_content", "reasoning", "reasoningText"):
            if isinstance(holder.get(name), str) and holder[name]:
                out.append(_part("thought", holder[name]))
                break
    content = m.get("content")
    if content is None and kind in ("assistant.message", "user.message"):
        content, role = data.get("content"), "assistant" if kind == "assistant.message" else "user"
    blocks = content if isinstance(content, list) else []
    plain = content if isinstance(content, str) else ""
    for b in blocks:
        if isinstance(b, str):
            plain += b
            continue
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t in THOUGHT_BLOCKS:
            out.append(_part("thought", _flat(b.get("thinking")) or _flat(b.get("text")) or _flat(b.get("summary"))))
        elif t in agents.MADE:
            c = next(calls, None)
            if c is not None:
                out.append(_call(c))
        elif t in ("tool_result", "tool-result"):
            r = next(results, None)
            if r is not None:
                out.append(_result(r[0], r[1], _flat(b.get("content")) or _flat(b.get("output"))))
        elif isinstance(b.get("text"), str) and b["text"]:
            plain += ("\n" if plain else "") + b["text"]
    left = list(results)
    if plain and left and len(left) == 1 and not out:
        out.append(_result(left[0][0], left[0][1], plain))  # a message of the tool: the text is the output
        left, plain = [], ""
    if plain:
        out.insert(len([p for p in out if p["kind"] == "thought"]), _words(role, plain))
    for c in calls:  # calls outside the content: tool_calls, a list of tool uses, hooks, one call per event
        part = _call(c)
        out.append(part)
        if c.outcome:  # the same event holds the result
            out.append(_result(c.ident, c.outcome == agents.FAILED, _output_of(d, c, len(out))))
    for ident, failed in left:
        out.append(_result(ident, failed, _output_of(d, None, 0)))
    for choice in agents._dicts(d, "choices"):
        said = agents._dict(choice.get("message") or choice.get("delta"))
        for name in ("reasoning_content", "reasoning"):
            if isinstance(said.get(name), str) and said[name]:
                out.insert(0, _part("thought", said[name]))
        if isinstance(said.get("content"), str) and said["content"]:
            out.insert(len([p for p in out if p["kind"] == "thought"]), _part("said", said["content"]))
    if not out:
        text = _flat(d.get("body")) or _flat(d.get("text")) or _flat(data.get("text")) or _flat(d.get("summary"))
        out.append(_words(role if role else "user" if "author" in d and text else None, text))
    return out


def _output_of(d, call, place):
    """the output of a call that lies in the event of the call, or of a result that is the whole event"""
    for u in agents._dicts(d, "tool_uses"):
        if call is not None and call.name in (u.get(k) for k in agents.NAMES) and u.get("output") is not None:
            if agents.call_hash(call.name, call.arguments) == agents.call_hash(
                call.name, next((u[k] for k in agents.ARGUMENTS if u.get(k) is not None), None)
            ):
                return _flat(u["output"]) or json.dumps(u["output"], default=str)
    state = agents._dict(agents._dict(d.get("part")).get("state"))
    if state:
        return _flat(state.get("output")) or _flat(state.get("error"))
    data = agents._dict(d.get("data"))
    for holder in (d, data):
        for k in ("tool_response", "result", "output", "content", "error"):
            if holder.get(k):
                return _flat(holder[k]) or json.dumps(holder[k], default=str)
    return ""


class Linker:
    """Ties the parts of one session together, in the order of the log: a result gets tool, command, path, key and
    `call` (the event of its call), the call gets `failed`. A call or result that the log holds twice (a message in
    pieces, a hook, two records of one output) gets again=True: count the others. Without ids the results after an
    event with calls belong to its calls, the first to the first (as in calls.bin, ilogs_search/builders/sessions.py)."""

    def __init__(self):
        self.calls = {}  # id -> the call
        self.answered = set()
        self.open = []  # the calls of the newest event with calls that wait for their result
        self.last = 0  # for the caller: the event before
        self.made = None  # that event; for parts without events: "calls" until a result comes

    def _made(self, event, call):
        made = "calls" if event is None else event
        if self.made != made:
            self.open, self.made = [], made
        self.open.append(call)

    def waits(self):
        """whether a result without an id would get a call now"""
        return any(call is not None and not call["id"] for call in self.open)

    def deleted(self, parts, event):
        """The parts of a deleted event. It is in no answer, but keeps its place: a result that was deleted had its
        call, and one that is left does not get the call of another because its own was deleted."""
        for part in parts:
            if part["kind"] == "call":
                self._made(event, None)
            elif part["kind"] == "result" and not part["id"] and self.open:
                self.open.pop(0)

    def see(self, part, event=None):
        kind = part["kind"]
        if kind == "call":
            first = self.calls.get(part["id"]) if part["id"] else None
            # the same id again is the same call, unless its arguments are new and a result came in between or the
            # tool is another one: some programs use an id twice (LAYOUT.md)
            another = (
                first is not None
                and first["args"] != part["args"]
                and (part["id"] in self.answered or first["tool"] != part["tool"])
            )
            if first is not None and not another:
                part["again"] = True
                if part["args"] and first["args"] != part["args"]:  # the first record can be incomplete
                    first.update({k: part[k] for k in ("args", "command", "path", "key")})
                return part
            part["event"] = event
            self._made(event, part)
            if part["id"]:
                self.calls[part["id"]] = part
                self.answered.discard(part["id"])
        elif kind == "result":
            call = self.calls.get(part["id"]) if part["id"] else self.open.pop(0) if self.open else None
            if call is not None and call["id"] and not part["id"]:
                call = None  # a result without an id tells nothing about a call with one
            if part["id"] and part["id"] in self.answered:
                part["again"] = True
            if call is not None:
                if not part.get("again"):
                    call["failed"] = part["failed"]
                elif part["failed"]:
                    call["failed"] = True  # a later record of the same output knows the exit code
                part.update(tool=call["tool"], command=call["command"], path=call["path"], key=call["key"])
                part["call"] = call.get("event")
            if part["id"]:
                self.answered.add(part["id"])
            if self.made == "calls":
                self.made = None
        return part


def storms(events, least=3):
    """Rows of failed calls with the same retry key, one after another among the calls of a session: a retry storm,
    also when the agent waits before each try or a number in the command changes. events: linked parts of one
    session in order (as unit.events() gives them per session). Returns [(number of tries, first call, key)]."""
    out, row = [], []
    for call in [e for e in events if e["kind"] == "call" and not e.get("again")] + [None]:
        if call is not None and call.get("failed") and (not row or row[0]["key"] == call["key"]):
            row.append(call)
            continue
        if len(row) >= least:
            out.append((len(row), row[0], row[0]["key"]))
        row = [call] if call is not None and call.get("failed") else []
    return out
