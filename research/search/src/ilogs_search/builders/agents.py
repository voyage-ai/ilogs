"""What an event says about tool calls and about agents, whatever program wrote the log.

calls(d, seconds, raw)  the tool calls that the event makes: Call(ident, name, arguments, outcome)
results(d, error)       the results it holds: (ident of the call or None, failed)
call_hash(name, args)   64 bits, equal for equal calls
swarm(d, meta)          run, agent, parent, messages: Facts, or None. One reader per log format, chosen by the keys of
                        the event, never by the name of the source or the session. What a log does not say stays absent.
"""

import hashlib
import re
from typing import NamedTuple

import orjson

OK, FAILED = 1, 2
# tuples, not sets: a log may have a list or an object where these words are expected
MADE = ("tool_use", "toolCall", "tool_call", "tool-call", "server_tool_use", "mcp_tool_use", "function")
CODEX_CALLS = ("function_call", "custom_tool_call")
CODEX_RESULTS = ("function_call_output", "custom_tool_call_output")
NAMES = ("name", "tool_name", "toolName", "function_name", "custom_name", "tool")
ARGUMENTS = ("input", "arguments", "tool_input", "function_arguments", "custom_input", "raw_arguments")
IDENTS = ("id", "call_id", "tool_use_id", "tool_call_id", "toolCallId", "callId", "callID")
TAGGED_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
TAGGED_RESULT = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)
EXIT = re.compile(r"(?:^|\n)(?:Exit code:|Process exited with code) (-?\d+)\b")


class Call(NamedTuple):
    ident: str | None  # the id that the log gives the call
    name: str
    arguments: object
    outcome: int = 0  # OK or FAILED if the same event holds the result


def _dict(x):
    return x if isinstance(x, dict) else {}


def _dicts(d, key):
    v = d.get(key)
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def tool_calls(m):
    """the calls of a message: a list, which some logs keep as JSON text"""
    v = m.get("tool_calls")
    if isinstance(v, str) and v[:1] == "[":
        try:
            return _dicts({"v": orjson.loads(v)}, "v")
        except orjson.JSONDecodeError:
            return []
    return _dicts(m, "tool_calls")


def _text(x):
    return x if isinstance(x, str) and x else None


def _first(d, keys):
    return next((d[k] for k in keys if _text(d.get(k))), None)


def _call(block, ident=None, outcome=0):
    f = block.get("function")
    inner = f if isinstance(f, dict) else block
    name = _first(inner, NAMES)
    if name is None:
        return []
    args = next((inner[k] for k in ARGUMENTS if inner.get(k) is not None), None)
    return [Call(_first(block, IDENTS) or ident, name, args, outcome)]


def _joined(texts):
    return "".join(texts)


def _message(d):
    m = d.get("message")
    return m if isinstance(m, dict) else d


# ---- calls
def _codex_calls(p):
    if p.get("type") in CODEX_CALLS:
        return _call({k: v for k, v in p.items() if k != "id"})  # "id" names the log item, "call_id" the call
    if p.get("type") == "mcp_tool_call_end":
        return _call({**_dict(p.get("invocation")), "id": p.get("call_id")})
    return []


def _tool_uses(d, raw):
    """Calls with their results in one list and without ids. An event that is there twice, with its time, is one event:
    its bytes serve as the id."""
    ident = "bytes " + hashlib.blake2b(raw, digest_size=8).hexdigest() if raw is not None else None
    out = []
    for i, u in enumerate(_dicts(d, "tool_uses")):
        code = _dict(u.get("output")).get("exit_code")
        failed = u.get("status") in ("error", "failed") or (isinstance(code, int) and code != 0)
        done = u.get("output") is not None or u.get("status") in ("success", "completed", "ok")
        out += _call(u, ident and f"{ident} {i}", FAILED if failed else OK if done else 0)
    return out


def _harmony(d):
    """A message to a tool: the recipient is the tool, the text its arguments"""
    to = d.get("recipient")
    if d.get("role") != "assistant" or not _text(to) or to == "all" or not isinstance(d.get("content"), list):
        return []
    text = _joined(b["text"] for b in _dicts(d, "content") if isinstance(b.get("text"), str))
    return [Call(None, to.split("<", 1)[0], text)]


def _tagged(text):
    out = []
    for block in TAGGED_CALL.findall(text):
        try:
            out += _call(_dict(orjson.loads(block)))
        except orjson.JSONDecodeError:
            out.append(Call(None, "?", block))  # malformed, but still a call
    return out


def calls(d, seconds=0, raw=None):
    """seconds: the time of the event, raw: its bytes"""
    kind = d.get("type")
    if kind == "progress":  # an event of a subagent inside an event of the main agent
        return calls(_dict(_dict(d.get("data")).get("message")))
    if isinstance(d.get("payload"), dict):
        p = d["payload"]
        event = _dict(p.get("event"))
        return _call(_dict(event.get("data"))) if event.get("type") == "tool/call" else _codex_calls(p)
    if kind == "tool_use" and isinstance(d.get("part"), dict):
        state = _dict(d["part"].get("state"))
        failed = state.get("status") == "error"
        return _call(
            {**d["part"], "id": d["part"].get("callID"), "input": state.get("input")}, None, FAILED if failed else OK
        )
    if kind in ("assistant.message", "tool.execution_start"):
        data = _dict(d.get("data"))
        blocks = _dicts(data, "toolRequests") if kind == "assistant.message" else [data]
        return [c for b in blocks for c in _call({k: v for k, v in b.items() if k != "id"})]
    if kind == "tool_call" or d.get("event") == "PreToolUse":
        return _call(d)
    m = _message(d)
    out = [c for b in _dicts(m, "content") if b.get("type") in MADE for c in _call(b)]
    out += [c for u in tool_calls(m) for c in _call(u)]
    for choice in _dicts(d, "choices"):
        said = _dict(choice.get("message") or choice.get("delta"))
        out += [c for u in tool_calls(said) for c in _call(u)]
    if "tool_uses" in d:
        out += _tool_uses(d, raw if seconds else None)
    if isinstance(d.get("assistantMessageEvent"), dict):
        out += _call(_dict(d["assistantMessageEvent"].get("toolCall")))
    if not out and "recipient" in d:
        out = _harmony(d)
    if not out and d.get("from") == "gpt" and isinstance(d.get("value"), str) and "<tool_call>" in d["value"]:
        out = _tagged(d["value"])
    return out


def call_hash(name, args):
    """Normal form: JSON with sorted keys and without spaces, whether the log keeps the arguments as an object or as
    text. No arguments, null, "" and {} are the same."""
    if isinstance(args, str):
        try:
            parsed = orjson.loads(args)
            args = parsed if isinstance(parsed, (dict, list)) else args
        except orjson.JSONDecodeError:
            pass
    body = (
        b"{}"
        if args in (None, "", {})
        else args.encode("utf-8", "replace")
        if isinstance(args, str)
        else (orjson.dumps(args, option=orjson.OPT_SORT_KEYS))
    )
    return number(name.encode("utf-8", "replace") + b"\0" + body)


def number(b):
    """64 bits of a string of bytes, never 0"""
    return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little") or 1


# ---- results
def _codex_result(p):
    kind, ident = p.get("type"), _text(p.get("call_id"))
    if kind in CODEX_RESULTS:
        out = p.get("output")
        if isinstance(out, list):
            out = _joined(b["text"] for b in out if isinstance(b, dict) and isinstance(b.get("text"), str))
        if not isinstance(out, str):
            return [(ident, False)]
        if out[:1] == "{" and '"exit_code"' in out:
            try:
                return [(ident, _dict(orjson.loads(out).get("metadata")).get("exit_code") not in (None, 0))]
            except orjson.JSONDecodeError:
                pass
        code = EXIT.search(out[:600])
        return [(ident, bool(code) and code.group(1) != "0")]
    if kind == "exec_command_end":
        return [(ident, p.get("exit_code") not in (None, 0))]
    if kind == "patch_apply_end":
        return [(ident, p.get("success") is False)]
    if kind == "mcp_tool_call_end":
        return [(ident, "Err" in _dict(p.get("result")))]
    return []


def _tagged_results(text):
    out = []
    if "<tool_response>" not in text:
        return out
    for block in TAGGED_RESULT.findall(text):
        failed = False
        try:
            body = _dict(_dict(orjson.loads(block)).get("content"))
            failed = body.get("exit_code") not in (None, 0) or body.get("success") is False
        except orjson.JSONDecodeError:
            pass
        out.append((None, failed))
    return out


def results(d, error=""):
    """error: "error", "ok" or "", what fields.fields() found in the event"""
    kind = d.get("type")
    if kind == "progress":
        return results(_dict(_dict(d.get("data")).get("message")))
    p = d.get("payload")
    if isinstance(p, dict):
        event = _dict(p.get("event"))
        if event.get("type") != "tool/result":
            return _codex_result(p)
        blocks = _dicts(_dict(_dict(event.get("data")).get("message")), "content")
        return [(_first(b, IDENTS), b.get("isError") is True) for b in blocks if b.get("type") == "tool-result"]
    if kind == "tool.execution_complete":
        data = _dict(d.get("data"))
        return [(_text(data.get("toolCallId")), data.get("success") is False)]
    if kind == "tool_execution_end" or d.get("event") in ("PostToolUse", "PostToolUseFailure"):
        return [(_first(d, IDENTS), d.get("isError") is True or d.get("event") == "PostToolUseFailure")]
    if kind == "tool_result":
        return [(_text(d.get("tool_call_id")), error == "error")]
    m = _message(d)
    blocks = [b for b in _dicts(m, "content") if b.get("type") == "tool_result"]
    if blocks:
        return [(_text(b.get("tool_use_id")), b.get("is_error") is True) for b in blocks]
    if m.get("role") in ("tool", "toolResult"):
        return [(_first(m, ("tool_call_id", "toolCallId")), error == "error")]
    if d.get("from") == "tool" and isinstance(d.get("value"), str):
        return _tagged_results(d["value"])
    return []


# ---- agents
FIELDS = ("run", "agent", "parent_agent", "spawn_call", "msg", "thread", "sender", "receiver", "channel")
NATIVE = {**{k: k for k in FIELDS}, "from": "sender", "to": "receiver"}  # the schema that ilogs asks for


def _said(facts):
    return {k: v if isinstance(v, str) else str(v) for k, v in facts.items() if isinstance(v, (str, int)) and v != ""}


class Facts:
    """event: values of FIELDS for this event. session: values for the whole session, unless an event says otherwise.
    spawned: (agent, call) pairs, this event says that the call started the agent. maybe: the same, if the call is
    there.
    ident, parent: the ids of the event and of its parent event."""

    __slots__ = ("event", "session", "spawned", "maybe", "ident", "parent")

    def __init__(self, ident=None, parent=None, **event):
        self.event = _said(event)
        self.session, self.spawned, self.maybe = {}, [], []
        self.ident, self.parent = _text(ident), _text(parent)

    def whole_session(self, **facts):
        self.session = _said(facts)

    def message(self, **facts):
        self.event.update(_said(facts))


def _started(facts, d, result):
    """a result that names the agent which its call started"""
    call = next((b.get("tool_use_id") for b in _dicts(_message(d), "content") if b.get("type") == "tool_result"), None)
    agent = result.get("name") if result.get("status") == "teammate_spawned" else result.get("agentId")
    if _text(call) and _text(agent):
        facts.spawned.append((agent, call))


def _peer(facts, d):
    origin = _dict(d.get("origin"))
    if origin.get("kind") == "peer":
        facts.message(sender=origin.get("name") or origin.get("from"), msg=origin.get("msg_id"))


def claude_session(d):
    """Session files of Claude Code. The main agent of a session has no name; run is the team, else the session that
    subagents share with it"""
    f = Facts(d.get("uuid"), d.get("parentUuid"), run=d.get("teamName") or d["sessionId"], agent=d.get("agentId"))
    if _text(d.get("agentName")) and d.get("type") != "agent-name":  # that type is a title for the session
        f.whole_session(agent=d["agentName"])
    data = _dict(d.get("data"))
    if data.get("type") == "agent_progress":
        f.message(agent=data.get("agentId"), spawn_call=d.get("parentToolUseID"))
    result = _dict(d.get("toolUseResult"))
    _started(f, d, result)
    route = _dict(result.get("routing"))
    if route:
        f.message(
            sender=route.get("sender"), receiver=str(route.get("target") or "").lstrip("@"), msg=result.get("msg_id")
        )
    _peer(f, d)
    return f


def claude_stream(d):
    """The JSON stream of Claude Code and its SDK. A subagent is known by the call that started it"""
    f = Facts(run=d.get("session_id"), spawn_call=d.get("parent_tool_use_id"))
    _started(f, d, _dict(d.get("tool_use_result")))
    _peer(f, d)
    return f


def codex(d):
    """Rollout files of Codex: the first line says which agent this is"""
    p = d["payload"]
    f = Facts()
    if d["type"] == "session_meta":
        spawn = _dict(_dict(_dict(p.get("source")).get("subagent")).get("thread_spawn"))
        path = _text(p.get("agent_path")) or _text(spawn.get("agent_path"))
        parent = p.get("parent_thread_id") or spawn.get("parent_thread_id")
        run = p.get("session_id")
        if not run:  # older versions do not write it, but it is the id of the first agent
            run = parent if spawn.get("depth") == 1 else None if isinstance(p.get("source"), dict) else p.get("id")
        f.whole_session(run=run, agent=path or p.get("id"), parent_agent=path.rsplit("/", 1)[0] if path else parent)
        return f
    item = p["item"] if isinstance(p.get("item"), dict) else p
    kind = item.get("type")
    if kind == "agent_message" and "author" in item and "recipient" in item:
        f.message(sender=item["author"], receiver=item["recipient"], msg=item.get("id"))
    elif kind in ("sub_agent_activity", "SubAgentActivity") and item.get("kind") == "started":
        f.spawned.append(
            (item.get("agent_path") or item.get("agent_thread_id"), item.get("event_id") or item.get("id"))
        )
    elif kind in ("collab_agent_spawn_end", "collab_agent_interaction_end"):
        to = item.get("new_thread_id") or item.get("receiver_thread_id")
        f.message(sender=item.get("sender_thread_id"), receiver=to)
        if kind == "collab_agent_spawn_end" and to:
            f.spawned.append((to, item.get("call_id")))
    elif kind == "CollabAgentToolCall" and item.get("tool") in ("spawn_agent", "send_input"):
        to = item.get("receiver_thread_ids")
        if isinstance(to, list) and len(to) == 1:
            f.message(sender=item.get("sender_thread_id"), receiver=to[0])
            if item["tool"] == "spawn_agent":
                f.spawned.append((to[0], item.get("id")))
    f.spawned = [(a, c) for a, c in f.spawned if _text(a) and _text(c)]
    return f


def copilot(d):
    """Events of the Copilot command line: a subagent has the id of the call that started it"""
    data = d["data"]
    call = d.get("agentId") or data.get("parentToolCallId")
    f = Facts(d.get("id"), d.get("parentId"), agent=call, spawn_call=call)
    if d["type"] == "session.start":
        f.whole_session(run=data.get("sessionId"))
    return f


def copilot_chunks(d):
    f = Facts(agent=d["agentId"])
    f.maybe.append((d["agentId"], d["agentId"]))
    return f


def pi(d):
    """Session files of the pi agent: a tree of events, and the events of a message bus"""
    f = Facts(d.get("id"), d.get("parentId"))
    data = _dict(d.get("data"))
    if "msg_id" in data and "from" in data:
        f.message(msg=data["msg_id"], thread=data.get("thread"), sender=data["from"], channel=data.get("channel"))
    if _text(data.get("principal")):
        f.whole_session(agent=data["principal"])
    return f


def board(d):
    """The file of a message board: one post per line"""
    return Facts(
        msg=d.get("id") or d.get("uuid"),
        sender=d["author"],
        receiver=d.get("to"),
        thread=d.get("thread"),
        channel=d.get("channel"),
    )


def native(d):
    """The schema that ilogs asks for (LAYOUT.md): its names as keys of the event, or of the metadata of its line"""
    return Facts(d.get("event"), d.get("parent_event"), **{NATIVE[k]: d[k] for k in NATIVE if k in d})


def _reader(d):
    kind = d.get("type")
    if isinstance(d.get("run"), str) and isinstance(d.get("agent"), str):
        return native
    if "sessionId" in d and ("uuid" in d or "isSidechain" in d):
        return claude_session
    if "parent_tool_use_id" in d or ("session_id" in d and "uuid" in d):
        return claude_stream
    if isinstance(d.get("payload"), dict) and "timestamp" in d and isinstance(kind, str):
        return codex
    if isinstance(d.get("data"), dict) and "parentId" in d and isinstance(kind, str) and "." in kind:
        return copilot
    if "parentId" in d and "id" in d and isinstance(kind, str):
        return pi
    if _text(d.get("agentId")) and ("choices" in d or "role" in d):
        return copilot_chunks
    if _text(d.get("author")) and ("title" in d or "body" in d):
        return board
    return None


def swarm(d, meta):
    """meta: the metadata of the line, which may hold keys of the schema too and then decides"""
    read = _reader(d)
    f = read(d) if read else None
    given = {NATIVE[k]: meta[k] for k in NATIVE if k in meta}
    if given:
        f = f or Facts()
        f.message(**given)
    return f
