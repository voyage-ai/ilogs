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

import argparse, collections, contextlib, functools, json, mmap, multiprocessing as mp, os, pickle, zlib, sys
from datetime import datetime, timezone
import numpy as np
import orjson

import agents, arrays, forks, processes, sessions

HERE = os.path.dirname(os.path.abspath(__file__))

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
LONG = 256  # characters: a longer string is no name
S = lambda x: x if isinstance(x, str) and 0 < len(x) <= LONG else ""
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


TEXTS = arrays.Texts()  # main() sets it before it starts processes


def stretches(pre):
    """(part, first event, past the last) for about STRETCH bytes of text each"""
    off = np.fromfile(pre + ".doff", np.uint64)
    cut = np.unique(np.searchsorted(off, np.arange(0, TEXTS.size(pre), STRETCH, dtype=np.uint64)))
    return [(pre, int(lo), int(hi)) for lo, hi in zip(cut, np.append(cut[1:], len(off)))]


def small(entry):
    """what look() gives in few bytes, as all of it goes from process to process: columns with the least width"""
    n, values, col, time, extra, seen, sizes = entry
    col = {k: x.astype(np.min_scalar_type(max(1, len(values[k]) - 1)), copy=False) for k, x in col.items()}
    if not n or sizes.max() < 1 << 32:
        sizes = sizes.astype(np.uint32)
    return n, values, col, time, extra, seen, sizes


def look(by_python, a):
    """What the events of a stretch say, and {form: events that said something else by their form than by Python}"""
    pre, lo, hi = a
    at = lambda kind, size: np.append(np.fromfile(pre + kind, np.uint64, hi + 1 - lo, offset=8 * lo), np.uint64(size))[
        : hi + 1 - lo
    ].astype(np.int64)
    off, moff = at(".doff", TEXTS.size(pre)), at(".moff", os.path.getsize(pre + ".meta"))
    tx, off = TEXTS.read(pre, off[0], off[-1]), off - off[0]
    with open(pre + ".meta", "rb") as f:
        f.seek(moff[0])
        meta = f.read(moff[-1] - moff[0])
    import forms  # it asks this module about every form of an event

    r = forms.read(tx, off[:-1] + 1, off[1:], meta, moff - moff[0], by_python)
    col, values = dict(zip(forms.COLUMNS, r["codes"])), dict(zip(forms.COLUMNS, r["values"]))
    entry = hi - lo, values, col, r["time"], r["extra"], sessions.Collector(r), np.diff(off) - 1
    return small(entry), r["differ"]


def settled(todo, procs, whole=None):
    """What the events of the stretches `todo` say: (stretches, one entry for each). A share of the events that are read by
    their form is read by Python as well (logs.cpp). If one differs, the code that reads by form is wrong for these logs:
    then Python reads all events of the build. whole(): the stretches to read then, if not only these"""
    import forms

    for by_python in (False, True):
        job = functools.partial(look, by_python)
        if len(todo) > 1:
            forms.shared = mmap.mmap(-1, 1 << 28)  # 0 for every build; only what is used takes memory
            try:
                with processes.Pool(min(procs, len(todo))) as pool:
                    found = pool.map(job, todo)
            finally:
                forms.shared = None
        else:
            found = list(map(job, todo))
        differ = collections.Counter()
        for _, x in found:
            differ.update(x)
        if not differ:
            break
        for form, n in differ.most_common(9):
            text = f"fields: {n} events of the form {forms.shown(form)} say something else to Python"
            print(text, file=sys.stderr)
        print(
            f"fields: so Python reads all events again; forms that differ: {len(differ)}", file=sys.stderr, flush=True
        )
        todo = whole() if whole else todo
    return todo, [x for x, _ in found]


def read(a):
    return settled([a], 1)[1][0]


@functools.cache
def stamp():
    """changes with the code that reads the events: what an older one kept is not used"""
    x = 0
    for m in (
        *(m.__file__ for m in (agents, forks, sessions)),
        os.path.abspath(__file__),
        HERE + "/forms.py",
        HERE + "/logs.cpp",
    ):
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


def events(parts, procs, again):
    """what the events of all parts say, a list with one entry per stretch, in their order;
    again: it is kept for a merge"""
    have = {p: kept(p) for p in parts}
    todo = [x for p in parts if have[p] is None for x in stretches(p)]
    todo, new = settled(todo, procs, lambda: [x for p in parts for x in stretches(p)])
    # a part without events, as of a file of blank lines, has no stretch
    found = {p: [] for p in (*(p for p in parts if have[p] is None), *(p for p, _, _ in todo))}
    for (p, _, _), x in zip(todo, new):
        found[p].append(x)
    for p, x in found.items() if again else ():
        keep(p, x)
    have |= found
    return [x for p in parts for x in have[p]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("index")
    ap.add_argument("--procs", type=int, default=mp.cpu_count())
    ap.add_argument("--keep", type=int, default=0, help="1: keep next to every part what its events say")
    a = ap.parse_args(argv)
    global TEXTS
    TEXTS = arrays.Texts(a.index)
    res = events([l.split(None, 2)[2].strip() for l in open(a.index + "/parts.txt")], a.procs, a.keep)
    N = sum(r[0] for r in res)
    whole = {}
    out, spec, at = open(a.index + "/cols.bin.tmp", "wb"), {}, 0

    def put(name, x, **kw):
        nonlocal at
        pad = -at % 64
        out.write(b"\0" * pad)
        at += pad
        spec[name] = {"type": str(x.dtype), "offset": at, "n": len(x), **kw}
        out.write(x.data)
        at += x.nbytes
        whole[name] = x

    first = np.cumsum([0] + [r[0] for r in res]).tolist()  # event of every entry

    def column(name, to, kind):
        """the codes of all entries as one column; to: per entry, the code in the segment of each of its codes"""
        x = np.empty(N, kind)

        def fill(a, b):
            for i in range(a, b):
                x[first[i] : first[i + 1]] = to[i][res[i][2][name]]

        arrays.by_parts(fill, len(res), 1)
        return x

    ext = collections.defaultdict(list)
    for k in ("source", "role", "error", "model", "tool"):
        cnt = collections.Counter()
        for r in res:
            cnt.update(dict(zip(r[1][k], np.bincount(r[2][k], minlength=len(r[1][k])).tolist())))
        cnt.pop("", None)
        vals = [""] + [v for v, _ in cnt.most_common()]
        idx = {v: i for i, v in enumerate(vals)}  # most frequent first
        kind = np.uint8 if len(vals) <= 256 else np.uint16 if len(vals) <= 65536 else np.uint32
        put(k, column(k, [np.array([idx.get(v, 0) for v in r[1][k]], kind) for r in res], kind), values=vals)
        if k == "tool":
            base = 0
            for r in res:
                for j, c in r[4]:
                    ext[idx.get(r[1]["tool"][c], 0)].append(base + j)
                base += r[0]
    # sessions: numbered in order of appearance; a session cut by a part border keeps one number
    names, num, to = [""], {"": 0}, []
    for r in res:
        m = np.zeros(len(r[1]["session"]), np.uint32)
        for i, v in enumerate(r[1]["session"]):
            if v not in num:
                num[v] = len(names)
                names.append(v)
            m[i] = num[v]
        to.append(m)
    put("session", column("session", to, np.uint32))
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
    packed = os.path.join(a.index, "cols.zcol")
    if os.path.isfile(packed):
        os.remove(packed)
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
