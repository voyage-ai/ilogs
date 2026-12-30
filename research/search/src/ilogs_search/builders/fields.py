"""Fields of every event as columns, for filters and groups: python ilogs_search/builders/fields.py INDEX_SHARD [--procs N]
Reads the events of a shard (text and metadata parts named in parts.txt) and writes cols.bin + cols.json into it. Events of all agents are mapped to:
  source, role (user, assistant, tool, system, other), tool (name of the first tool called or answering), error (ok / error, of a tool result), model,
  time (seconds since 1970, 0: none), session (number; the events of a session are consecutive). Values missing in an event have code 0 ("").
An event that calls several tools has the first in its column and the others in a list per tool (extra), so "tool = X" finds it by any of them.
cols.bin: arrays one after another, 64-byte aligned; cols.json: name -> {type, offset, values}, plus extra lists.
The files for auditing agents (sessions.py: calls, sessions, runs and agents) come from the same pass over the events.
What the events of a prepared part say does not change when they come into a larger segment: it is kept next to its text
(PART.fields), so that a larger segment does not read the events again.
"""

import argparse, collections, contextlib, functools, json, multiprocessing as mp, os, pickle, zlib
from datetime import datetime, timezone
import numpy as np
import orjson

import agents, forks, sessions

STRETCH = 1 << 23  # bytes of text that one process reads at a time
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
S = lambda x: x if isinstance(x, str) and 0 < len(x) <= 256 else ""
role_of = lambda x: ROLE.get(x, "") if isinstance(x, str) else ""
LATEST = 4e9  # seconds: later times (some logs write the year 9999 for "never") do not fit the column and are no times


def named(x):
    """a value of the metadata as the text that filters compare: a number or an object as its JSON"""
    return x if isinstance(x, str) else "" if x is None else orjson.dumps(x).decode()


# where an event says when it was, in this order: names that logging libraries and trace formats give the time
TIMES = ("timestamp", "created", "ts", "time", "@timestamp", "datetime", "created_at", "createdAt", "start_time")


def when(x):
    if isinstance(x, (int, float)):
        while 1e11 < x < 1e20:  # milliseconds, microseconds or nanoseconds
            x /= 1000
        return int(x) if 1e9 < x < LATEST else 0
    if isinstance(x, str) and len(x) >= 19 and x[4] == "-":
        try:
            t = datetime.fromisoformat(x.replace("Z", "+00:00"))
            t = int((t if t.tzinfo else t.replace(tzinfo=timezone.utc)).timestamp())
            return t if 0 < t < LATEST else 0
        except ValueError:
            pass
    return 0


def fields(d):
    """(role, [tools], error, model, time) of one event (a dict), whatever agent wrote it"""
    m = d.get("message")
    m = m if isinstance(m, dict) else d
    role = role_of(m.get("role") or d.get("role") or d.get("from"))
    model = S(m.get("model")) or S(d.get("model"))
    t = next((t for k in TIMES for x in (d, m) if k in x and (t := when(x[k]))), 0)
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
        x = agents._dict((ch.get("message") or ch.get("delta")) if isinstance(ch, dict) else None)
        role = role or role_of(x.get("role"))
        for u in agents.tool_calls(x):
            f = u.get("function")
            if isinstance(f, dict) and S(f.get("name")):
                tools.append(f["name"])
    for u in agents.tool_calls(m) + agents._dicts(d, "tool_uses"):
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
            role = role or role_of(p.get("role"))
        for call in sessions.agents._codex_calls(p):
            role = "assistant"
            if S(call.name):
                tools.append(call.name)
        for _, failed in sessions.agents._codex_result(p):
            role = "tool"
            bad(failed)
    role = role or role_of(d.get("type"))
    return role, list(dict.fromkeys(tools)), err, model, t


def stretches(pre):
    """(part, first event, past the last) for about STRETCH bytes of text each"""
    off = np.fromfile(pre + ".doff", np.uint64)
    cut = np.unique(np.searchsorted(off, np.arange(0, os.path.getsize(pre + ".text"), STRETCH, dtype=np.uint64)))
    return [(pre, int(lo), int(hi)) for lo, hi in zip(cut, np.append(cut[1:], len(off)))]


def read(a):
    """what the events of a stretch say"""
    pre, lo, hi = a
    tx = np.memmap(pre + ".text", np.uint8, "r")
    at = lambda kind, size: np.append(np.fromfile(pre + kind, np.uint64, hi + 1 - lo, offset=8 * lo), np.uint64(size))[
        : hi + 1 - lo
    ].astype(np.int64)
    off, moff = at(".doff", len(tx)), at(".moff", os.path.getsize(pre + ".meta"))
    n, off, end = hi - lo, off[:-1], off[1:]
    with open(pre + ".meta", "rb") as f:
        f.seek(moff[0])
        meta = f.read(moff[-1] - moff[0]).splitlines()
    dic = {k: {"": 0} for k in ("source", "session") + STR}
    col = {k: np.zeros(n, np.uint32) for k in dic}
    time = np.zeros(n, np.uint32)
    extra = []
    seen = sessions.Collector()
    code = lambda k, v: dic[k].setdefault(v, len(dic[k]))
    buf = memoryview(tx)
    for j in range(n):
        m = orjson.loads(meta[j])["metadata"]
        col["source"][j] = code("source", named(m.get("source")))
        col["session"][j] = code("session", named(m.get("session")))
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
    return n, {k: list(v) for k, v in dic.items()}, col, time, extra, seen.packed(), end - off - 1


@functools.cache
def stamp():
    """changes with the code that reads the events: what an older one kept is not used"""
    x = 0
    for m in (agents.__file__, forks.__file__, sessions.__file__, os.path.abspath(__file__)):
        x = zlib.crc32(open(m, "rb").read(), x)
    return f"ilogs fields {x} {STRETCH} {np.__version__}\n".encode()


class Kept(pickle.Unpickler):
    """reads what keep() has written and calls nothing else, as the file may come from someone else"""

    def find_class(self, module, name):
        if (module.split(".")[0], name) in (("numpy", "_frombuffer"), ("numpy", "dtype"), ("sessions", "Collector")):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"{module}.{name}")


def kept(pre):
    """what is kept for a part, a list with one entry per stretch, or None"""
    try:
        with open(pre + ".fields", "rb") as f:
            return Kept(f).load() if f.readline() == stamp() else None
    except Exception:  # not there, or cut short: the events are read
        return None


def keep(pre, entries):
    with contextlib.suppress(OSError):  # parts that are only to be read
        with open(pre + ".fields.tmp", "wb") as f:
            f.write(stamp())
            pickle.dump(entries, f, pickle.HIGHEST_PROTOCOL)
        os.replace(pre + ".fields.tmp", pre + ".fields")


def events(parts, procs):
    """what the events of all parts say, a list with one entry per stretch, in their order"""
    have = {p: kept(p) for p in parts}
    todo = [x for p in parts if have[p] is None for x in stretches(p)]
    if len(todo) > 1:
        with mp.Pool(min(procs, len(todo))) as pool:
            new = pool.map(read, todo, chunksize=1)
    else:
        new = list(map(read, todo))
    found = {p: [] for p in parts if have[p] is None}
    for (p, _, _), x in zip(todo, new):
        found[p].append(x)
    for p, x in found.items():
        keep(p, x)
    have |= found
    return [x for p in parts for x in have[p]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("index")
    ap.add_argument("--procs", type=int, default=mp.cpu_count())
    a = ap.parse_args(argv)
    res = events([l.split(None, 2)[2].strip() for l in open(a.index + "/parts.txt")], a.procs)
    N = sum(r[0] for r in res)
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
            cnt.update(dict(zip(r[1][k], np.bincount(r[2][k], minlength=len(r[1][k])).tolist())))
        cnt.pop("", None)
        vals = [""] + [v for v, _ in cnt.most_common()]
        idx = {v: i for i, v in enumerate(vals)}  # most frequent first
        x = np.concatenate([np.array([idx.get(v, 0) for v in r[1][k]], np.uint32)[r[2][k]] for r in res])
        put(k, x.astype(np.uint8 if len(vals) <= 256 else np.uint16 if len(vals) <= 65536 else np.uint32), values=vals)
        if k == "tool":
            base = 0
            for r in res:
                for j, c in r[4]:
                    ext[idx.get(r[1]["tool"][c], 0)].append(base + j)
                base += r[0]
    # sessions: numbered in order of appearance; a session cut by a part border keeps one number
    names, num, x = [""], {"": 0}, []
    for r in res:
        m = np.zeros(len(r[1]["session"]), np.uint32)
        for i, v in enumerate(r[1]["session"]):
            if v not in num:
                num[v] = len(names)
                names.append(v)
            m[i] = num[v]
        x.append(m[r[2]["session"]])
    x = np.concatenate(x)
    put("session", x.astype(np.uint32))
    put("time", np.concatenate([r[3] for r in res]))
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
        [r[5] for r in res],
        [r[0] for r in res],
        whole["session"],
        len(names),
        whole["role"],
        spec["role"]["values"],
        whole["error"],
        spec["error"]["values"],
        whole["time"],
        np.concatenate([r[6] for r in res]),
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
