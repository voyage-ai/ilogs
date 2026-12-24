"""Fields of every event as columns, for filters and groups: python ilogs_search/fields.py INDEX_SHARD [--procs N]
Reads the events of a shard (text and metadata parts named in parts.txt) and writes cols.bin + cols.json into it. Events of all agents are mapped to:
  source, role (user, assistant, tool, system, other), tool (name of the first tool called or answering), error (ok / error, of a tool result), model,
  time (seconds since 1970, 0: none), session (number; the events of a session are consecutive). Values missing in an event have code 0 ("").
An event that calls several tools has the first in its column and the others in a list per tool (extra), so "tool = X" finds it by any of them.
cols.bin: arrays one after another, 64-byte aligned; cols.json: name -> {type, offset, values}, plus extra lists.
The files for auditing agents (sessions.py: calls, sessions, runs and agents) come from the same pass over the events.
"""

import argparse, collections, json, multiprocessing as mp, os, re, sys
from datetime import datetime, timezone
import numpy as np
import orjson

import sessions

ROLE = {
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "model": "assistant",
    "tool": "tool",
    "toolResult": "tool",
    "tool_result": "tool",
    "function": "tool",
    "observation": "tool",
    "system": "system",
    "developer": "system",
}
STR = ("role", "tool", "error", "model")
S = lambda x: x if isinstance(x, str) and 0 < len(x) <= 80 else ""


def when(x):
    if isinstance(x, (int, float)) and x > 1e8:
        return int(x / 1000 if x > 1e11 else x) if 1e9 < (x / 1000 if x > 1e11 else x) < 4e9 else 0
    if isinstance(x, str) and len(x) >= 19 and x[4] == "-":
        try:
            t = datetime.fromisoformat(x.replace("Z", "+00:00"))
            return max(0, int((t if t.tzinfo else t.replace(tzinfo=timezone.utc)).timestamp()))
        except ValueError:
            pass
    return 0


def fields(d):
    """(role, [tools], error, model, time) of one event (a dict), whatever agent wrote it"""
    m = d.get("message")
    m = m if isinstance(m, dict) else d
    role = ROLE.get(m.get("role") or d.get("role") or d.get("from") or "", "")
    model = S(m.get("model")) or S(d.get("model"))
    t = when(d.get("timestamp") or m.get("timestamp") or d.get("created"))
    tools, err = [], ""

    def bad(x):  # is_error-like values
        nonlocal err
        if x is True:
            err = "error"
        elif x is False and not err:
            err = "ok"

    c = m.get("content")
    if isinstance(c, list):
        for b in c:
            if not isinstance(b, dict):
                continue
            k = b.get("type")
            if k in ("tool_use", "toolCall", "tool_call", "server_tool_use") and S(b.get("name")):
                tools.append(b["name"])
            elif k == "tool_result":
                role = "tool"
                bad(bool(b.get("is_error", False)))
    for ch in d.get("choices") or [] if isinstance(d.get("choices"), list) else []:
        x = (ch.get("message") or ch.get("delta") or {}) if isinstance(ch, dict) else {}
        role = role or ROLE.get(x.get("role") or "", "")
        for u in x.get("tool_calls") or []:
            f = u.get("function") if isinstance(u, dict) else None
            if isinstance(f, dict) and S(f.get("name")):
                tools.append(f["name"])
    for u in (
        (m.get("tool_calls") or []) + (d.get("tool_uses") or [])
        if isinstance(m.get("tool_calls") or [], list) and isinstance(d.get("tool_uses") or [], list)
        else []
    ):
        if not isinstance(u, dict):
            continue
        f = u.get("function") if isinstance(u.get("function"), dict) else u
        n = S(f.get("name")) or S(u.get("tool"))
        if n:
            tools.append(n)
        o = u.get("output")
        if u.get("status") in ("error", "failed"):
            err = "error"
        elif isinstance(o, dict) and isinstance(o.get("exit_code"), int):
            bad(o["exit_code"] != 0)
        elif u.get("status") in ("success", "completed", "ok") and not err:
            err = "ok"
    n = S(m.get("toolName")) or S(d.get("tool_name"))
    if n:
        tools.append(n)
    if role == "tool" and S(m.get("name")):
        tools.append(m["name"])
    for k in ("isError", "is_error"):
        if isinstance(m.get(k), bool):
            bad(m[k])
    if isinstance(m.get("exitCode"), int):
        bad(m["exitCode"] != 0)
    p = d.get("payload")
    if m is d and isinstance(p, dict):  # a rollout line of Codex: the item is in "payload"
        if p.get("type") == "message":
            role = role or ROLE.get(p.get("role") or "", "")
        for call in sessions.agents._codex_calls(p):
            role = "assistant"
            if S(call.name):
                tools.append(call.name)
        for _, failed in sessions.agents._codex_result(p):
            role = "tool"
            bad(failed)
    if not role and d.get("type") in ROLE:
        role = ROLE[d["type"]]
    return role, list(dict.fromkeys(tools)), err, model, t


def part(a):
    i, pre = a
    tx = np.memmap(pre + ".text", np.uint8, "r")
    off = np.fromfile(pre + ".doff", np.uint64).astype(np.int64)
    n = len(off)
    end = np.append(off[1:], len(tx))
    meta = open(pre + ".meta", "rb").read().splitlines()
    dic = {k: {"": 0} for k in ("source", "session") + STR}
    col = {k: np.zeros(n, np.uint32) for k in dic}
    time = np.zeros(n, np.uint32)
    extra = []
    seen = sessions.Collector()
    code = lambda k, v: dic[k].setdefault(v, len(dic[k]))
    buf = memoryview(tx)
    for j in range(n):
        m = orjson.loads(meta[j])["metadata"]
        col["source"][j] = code("source", m.get("source", ""))
        col["session"][j] = code("session", m.get("session", ""))
        b = buf[off[j] + 1 : end[j]]
        if len(b) and b[0] == 123:
            try:
                d = orjson.loads(b)
            except orjson.JSONDecodeError:
                seen.plain(j, m)
                continue
            role, tools, err, model, t = fields(d)
            col["role"][j] = code("role", role)
            col["error"][j] = code("error", err)
            col["model"][j] = code("model", model)
            time[j] = t
            seen.add(j, d, b, m, err, t)
            if tools:
                col["tool"][j] = code("tool", tools[0])
                for x in tools[1:]:
                    extra.append((j, code("tool", x)))
        else:
            seen.plain(j, m)
    return i, n, {k: list(v) for k, v in dic.items()}, col, time, extra, seen.packed(), end - off - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index")
    ap.add_argument("--procs", type=int, default=mp.cpu_count())
    a = ap.parse_args()
    pre = [l.split(None, 2)[2].strip() for l in open(a.index + "/parts.txt")]
    with mp.Pool(min(a.procs, len(pre))) as p:
        res = sorted(p.imap_unordered(part, list(enumerate(pre)), chunksize=1), key=lambda r: r[0])
    N = sum(r[1] for r in res)
    whole = {}
    out, spec, at = open(a.index + "/cols.bin.tmp", "wb"), {}, 0

    def put(name, x, **kw):
        nonlocal at
        pad = -at % 64
        out.write(b"\0" * pad)
        at += pad
        spec[name] = {"type": str(x.dtype), "offset": at, "n": len(x), **kw}
        out.write(x.tobytes())
        at += x.nbytes
        whole[name] = x

    ext = collections.defaultdict(list)
    for k in ("source", "role", "error", "model", "tool"):
        cnt = collections.Counter()
        for r in res:
            cnt.update(dict(zip(r[2][k], np.bincount(r[3][k], minlength=len(r[2][k])).tolist())))
        cnt.pop("", None)
        vals = [""] + [v for v, _ in cnt.most_common(65535)]
        idx = {v: i for i, v in enumerate(vals)}  # most frequent first
        x = np.concatenate([np.array([idx.get(v, 0) for v in r[2][k]], np.uint32)[r[3][k]] for r in res])
        put(k, x.astype(np.uint8 if len(vals) <= 256 else np.uint16), values=vals)
        if k == "tool":
            base = 0
            for r in res:
                for j, c in r[5]:
                    ext[idx.get(r[2]["tool"][c], 0)].append(base + j)
                base += r[1]
    # sessions: numbered in order of appearance; a session cut by a part border keeps one number
    names, num, x = [""], {"": 0}, []
    for r in res:
        m = np.zeros(len(r[2]["session"]), np.uint32)
        for i, v in enumerate(r[2]["session"]):
            if v not in num:
                num[v] = len(names)
                names.append(v)
            m[i] = num[v]
        x.append(m[r[3]["session"]])
    x = np.concatenate(x)
    put("session", x.astype(np.uint32))
    put("time", np.concatenate([r[4] for r in res]))
    keys = sorted(ext)
    put("extra_tool", np.array(keys, np.uint32))
    put("extra_off", np.cumsum([0] + [len(set(ext[k])) for k in keys]).astype(np.uint32))
    put(
        "extra_doc",
        np.concatenate([np.array(sorted(set(ext[k])), np.uint32) for k in keys]) if keys else np.zeros(0, np.uint32),
    )
    out.close()
    with (
        open(a.index + "/cols.txt.tmp", "w") as f,
        open(a.index + "/cols.vals", "wb") as g,
    ):  # the same for the engine: name type offset n values, and the values
        for k, v in spec.items():
            vals = names if k == "session" else v.get("values", [])
            f.write(f"{k} {v['type']} {v['offset']} {v['n']} {len(vals)}\n")
            for x in vals:
                b = x.encode()
                g.write(len(b).to_bytes(4, "little") + b)
    json.dump({"docs": N, "cols": spec}, open(a.index + "/cols.json.tmp", "w"))
    json.dump(names, open(a.index + "/sessions.json", "w"))
    for f in ("cols.bin", "cols.json", "cols.txt"):
        os.replace(f"{a.index}/{f}.tmp", f"{a.index}/{f}")
    done = sessions.write(
        a.index,
        [r[6] for r in res],
        [r[1] for r in res],
        whole["session"],
        len(names),
        whole["role"],
        spec["role"]["values"],
        whole["error"],
        spec["error"]["values"],
        whole["time"],
        np.concatenate([r[7] for r in res]),
    )
    print(
        json.dumps(
            {
                "sessions_and_calls": done,
                "docs": N,
                "bytes": at,
                "values": {k: len(v.get("values", [])) for k, v in spec.items() if v.get("values")},
                "sessions": len(names) - 1,
            }
        )
    )


if __name__ == "__main__":
    main()
