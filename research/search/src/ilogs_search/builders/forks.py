"""Copied history: which events a session did not make itself but inherited when it was forked or resumed (forks.bin).

A program that forks a session writes the old events into the new file. Nothing in most formats says so, and an audit
then counts the work of one agent twice. Two general signs are used, and never the name of a session or a source:

  a marker of the format   the event names the event it is a copy of (Claude Code: forkedFrom), or the head of the
                           session names the session it was forked from (Codex: forked_from_id)
  the same event twice     two sessions hold an event with the same id and time, or with the same content apart from
                           the time of the line (Codex stamps copied events anew). Only events that have a time or
                           an id count. One session made the event: one that does not hold it as a copy by its
                           marker, then the one that is no fork by its markers, then
                           the one that began first, then the one that went on alone first. In the others it is
                           inherited.

Only the start of a session can be inherited: its events from the first copied one on, until events of its own
follow each other (OWN_END in a row). Events without id and time between these belong to them.
Events of other sessions can lie between them in the log. Without a marker
a stretch counts only if MIN_COPIED of its events follow each other as they do in one other session, and an agent
made one of them (words, a call or a result): two sessions that begin with the same prompt share no history, and
neither do sessions that hold the same common event here and there.

  python ilogs_search/builders/forks.py SEGMENT [--out DIR] [--procs N]     forks.bin for a segment that has cols.bin,
                                       also for a finished one, without the prepared parts it was built from
"""

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import time

import agents
import arrays
import numpy as np
import orjson
import processes

NONE = 0xFFFFFFFF
# marks of an event: it is a copy by what it says; it says that its session is a fork; an agent made it
COPIED, FORK_HEAD, MADE = 1, 2, 4
OWN_END = 3  # so many events of its own in a row end the inherited start of a session
MIN_COPIED = 4  # fewer equal events in a row are chance, unless a marker says fork
HEAD = 50  # the first copied event lies among the first so many events with a key
FAR = np.iinfo(np.int64).max
STRETCH = 100_000  # events of a finished segment that a process reads at a time


def made(d, calls, results):
    """whether an agent made the event, not the user or the program around it"""
    if calls or results:
        return True
    roles = (agents._message(d).get("role"), agents._dict(d.get("payload")).get("role"), d.get("type"), d.get("from"))
    return any(r in ("assistant", "gpt", "model") for r in roles)


def undated(d):
    return orjson.dumps({k: v for k, v in d.items() if k != "timestamp"})


def key(d, raw, ident, seconds, by_agent=False):
    """(key, mark) of an event: equal keys in two sessions are the same event. Key 0: the event has neither id nor
    time, so equal bytes say nothing (a prompt that every session starts with)."""
    mark = MADE if by_agent else 0
    origin = d.get("forkedFrom")
    if isinstance(origin, dict) and isinstance(origin.get("messageUuid"), str):
        ident, mark = origin["messageUuid"], mark | COPIED  # the key of the event it copies
    elif d.get("type") == "session_meta" and agents._text(agents._dict(d.get("payload")).get("forked_from_id")):
        mark |= FORK_HEAD
    if ident:
        return agents.number(f"{ident}\0{seconds}".encode()), mark  # ids of some formats are short: with the time
    if not seconds:
        return 0, mark
    if "timestamp" in d:  # the time of the line is not part of what it says
        return agents.number(undated(d)), mark
    return agents.number(bytes(raw)), mark


def find(session, seconds, event, keys, marks, names):
    """session, seconds: per event of the segment. event, keys, marks: the events with a key or a mark, ascending.
    names: more than any session number. Returns (inherited: bool per event, origin: per event the event it copies
    or NONE)."""
    ndocs = len(session)
    inherited, origin = np.zeros(ndocs, bool), np.full(ndocs, NONE, np.uint32)
    keyed = keys != 0
    e, k, ses = event[keyed], keys[keyed], session[event[keyed]].astype(np.int64)
    candidate = np.zeros(ndocs, bool)
    candidate[event[marks & COPIED > 0]] = True
    if len(e):
        order = np.lexsort((e, k))
        ko, so = k[order], ses[order]
        start = np.flatnonzero(np.concatenate([[True], ko[1:] != ko[:-1]]))
        size = np.diff(np.append(start, len(ko)))
        shared_o = np.repeat(np.minimum.reduceat(so, start) != np.maximum.reduceat(so, start), size)
        shared = np.zeros(len(e), bool)
        shared[order] = shared_o
        # per session: what decides who made a shared event
        fork = np.zeros(names, np.int64)
        fork[session[event[marks & (COPIED | FORK_HEAD) > 0]]] = 1
        begun = np.full(names, FAR)
        timed = np.flatnonzero(seconds)
        first, end = arrays.spans(session[timed], names)
        begun[end > 0] = seconds[timed[first[end > 0]]]
        first_shared = np.full(names, FAR)
        s_shared = np.unique(ses[shared], return_index=True)
        first_shared[s_shared[0]] = e[shared][s_shared[1]]
        # its own events after the first shared one; a copy that no other session holds under the same id (a fork of a
        # fork names the id that its parent gave the event) is not its own and has the time of the original
        alone = ~shared & (e > first_shared[ses]) & ~candidate[e]
        went_on = np.full(names, FAR)
        s_alone = np.unique(ses[alone], return_index=True)
        went_on[s_alone[0]] = seconds[e[alone][s_alone[1]]]
        first_event = np.full(names, FAR)
        first, end = arrays.spans(session, names)
        first_event[end > 0] = first[end > 0]
        rank = np.empty(names, np.int64)
        rank[np.lexsort((first_event, went_on, begun, fork))] = np.arange(names)
        # the maker of a key: the best rank among its sessions; the first event of the key there is the original
        i = np.flatnonzero(shared)
        if len(i):
            # one that says that it is a copy is not the original while there is another: a fork from which everything was
            # copied has no event alone that could show that it went on first
            by = i[np.lexsort((e[i], rank[ses[i]], candidate[e[i]], k[i]))]
            kb = k[by]
            head = np.concatenate([[True], kb[1:] != kb[:-1]])
            maker = by[np.flatnonzero(head)][np.cumsum(head) - 1]
            copy = ses[by] != ses[maker]
            candidate[e[by[copy]]] = True
            origin[e[by[copy]]] = e[maker[copy]]
    by_agent, says = np.zeros(ndocs, bool), np.zeros(ndocs, bool)
    by_agent[event[marks & MADE > 0]] = True
    says[event[marks & (COPIED | FORK_HEAD) > 0]] = True
    _starts(session, candidate, keys_at(ndocs, event, keys), by_agent, says, origin, inherited)
    origin[~inherited] = NONE
    return inherited, origin


def keys_at(ndocs, event, keys):
    has = np.zeros(ndocs, bool)
    has[event[keys != 0]] = True
    return has


def _starts(session, candidate, has_key, by_agent, says, origin, inherited):
    """the inherited start of every session that has candidates"""
    c = np.flatnonzero(candidate)
    if not len(c):
        return
    # The events of these sessions, each session together: in the log those of others can be between them. Events that name
    # no session (number 0) belong together only while they follow each other
    wanted = np.zeros(int(session.max()) + 1, bool)
    wanted[session[c]] = True
    events = np.flatnonzero(wanted[session])
    events = events[np.argsort(session[events], kind="stable")]
    of = session[events]
    candidate, has_key, by_agent, says, origins = (x[events] for x in (candidate, has_key, by_agent, says, origin))
    new = (of[1:] != of[:-1]) | ((of[1:] == 0) & (np.diff(events) != 1))
    bounds = np.append(np.flatnonzero(np.concatenate([[True], new])), len(of)).tolist()
    for a, z in zip(bounds, bounds[1:]):
        if not candidate[a:z].any():
            continue
        mine = np.flatnonzero(has_key[a:z] & ~candidate[a:z])  # events of its own, places in the session
        first = int(np.argmax(candidate[a:z]))
        if np.searchsorted(mine, first) > HEAD:
            continue
        # the end: the first OWN_END own events in a row after the first copied one, with no copied one between
        end, later = z - a, mine[np.searchsorted(mine, first) :]
        copies = np.cumsum(candidate[a:z])
        for j in range(len(later) - OWN_END + 1):
            if copies[later[j + OWN_END - 1]] == copies[later[j]]:
                end = int(later[j])
                break
        else:
            if len(later) and copies[later[-1]] == copies[-1]:  # fewer own events than OWN_END at the very end
                tail = later[copies[later] == copies[-1]]
                end = int(tail[0])
        last = a + int(np.flatnonzero(candidate[a : a + end])[-1])
        if says[a:z].any() or _in_a_row(session, candidate, has_key, by_agent, origins, a + first, last + 1):
            inherited[events[a + first : last + 1]] = True


def _in_a_row(session, candidate, has_key, by_agent, origin, a, z):
    """whether MIN_COPIED copied events, of the places a to z - 1, follow each other in the order of one other session, one of
    them made by an agent"""
    run, agent, before = 0, False, -1
    for e in np.flatnonzero(has_key[a:z] | candidate[a:z]).tolist():
        e += a
        o = int(origin[e])
        if not candidate[e] or o == NONE:
            run, agent, before = 0, False, -1
            continue
        if before < 0 or o <= before or session[o] != session[before]:
            run, agent = 0, False
        run, agent, before = run + 1, agent or bool(by_agent[e]), o
        if run >= MIN_COPIED and agent:
            return True
    return False


def write(index, session, seconds, event, keys, marks, names, stamp):
    """forks.bin of a segment; returns numbers for the log"""
    inherited, origin = find(session, seconds, event, keys, marks, names)
    copied = np.flatnonzero(inherited)
    bits = np.packbits(np.concatenate([inherited, np.zeros(-len(inherited) % 64 + 64, bool)]), bitorder="little")
    table = {"inherited": bits.view(np.uint64), "event": copied.astype(np.uint32), "origin": origin[copied]}
    size = arrays.write(os.path.join(index, "forks.bin"), table, len(session), stamp)
    return {"inherited": len(copied), "sessions": len(np.unique(session[copied])), "bytes": size}


def read(folder, ndocs=None):
    """the arrays of forks.bin of a segment, None: it has none (or one for other events)"""
    path = os.path.join(folder, "forks.bin")
    if not os.path.exists(path):
        return None
    if ndocs is not None and int(np.fromfile(path, np.uint64, 2)[1]) != ndocs:
        return None
    return arrays.read(path)


def _part(task):
    """the keys of the events first .. first + len(seconds) of a file of texts"""
    text, offsets, first, seconds = task
    text, off = np.memmap(text, np.uint8, "r"), np.memmap(offsets, np.uint64, "r")
    off = np.append(off[first : first + len(seconds) + 1], np.uint64(len(text))).astype(np.int64)
    buf, out = memoryview(text), []
    for j in range(len(seconds)):
        raw = buf[off[j] + 1 : off[j + 1]]
        try:
            d = orjson.loads(raw) if len(raw) and raw[0] == 123 else None
        except orjson.JSONDecodeError:
            d = None
        if isinstance(d, dict):
            facts = agents.swarm(d, {})  # the metadata of the line name no id of the event
            by_agent = made(d, agents.calls(d, int(seconds[j]), raw), agents.results(d))
            k, mark = key(d, raw, facts.ident if facts else None, int(seconds[j]), by_agent)
            if k or mark & (COPIED | FORK_HEAD):
                out.append((j, k, mark))
    cols = list(zip(*out)) if out else [[], [], []]
    return np.array(cols[0], np.int64), np.array(cols[1], np.uint64), np.array(cols[2], np.uint8), len(seconds)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("index")
    p.add_argument("--out", help="folder for forks.bin, by default the segment itself")
    p.add_argument("--procs", type=int, default=mp.cpu_count())
    a = p.parse_args()
    t0 = time.time()
    finished = not a.out and os.path.exists(a.index + "/sums.bin")
    if finished:  # it gets new checksums afterwards: these would make damage that is there look right
        from add import BIN, H, finish

        said = subprocess.run([os.path.join(H, BIN, "ilogs_check"), a.index], capture_output=True, text=True)
        wrong = [x for x in (said.stdout.splitlines()[:-1] + said.stderr.splitlines()) if "/forks.bin " not in x]
        if wrong:
            raise SystemExit("nothing was changed, as the segment is damaged: " + "; ".join(wrong[:3]))
    cols = json.load(open(a.index + "/cols.json"))["cols"]
    from archived import column_data

    data = column_data(a.index)

    def column(k):
        return np.frombuffer(data, cols[k]["type"], cols[k]["n"], offset=cols[k]["offset"])

    seconds, session, tasks, at = np.array(column("time")), np.array(column("session")), [], 0
    from archived import raw_input

    if os.path.exists(a.index + "/parts.txt"):
        for line in open(a.index + "/parts.txt"):
            prefix = line.split(None, 2)[2].strip()
            n = os.path.getsize(prefix + ".doff") // 8
            tasks.append((prefix + ".text", prefix + ".doff", 0, seconds[at : at + n]))
            at += n
    with raw_input(a.index) as src:
        if not tasks:  # a finished segment has the texts itself
            for at in range(0, len(session), STRETCH):
                tasks.append((src + "/text.bin", src + "/doff.bin", at, seconds[at : at + STRETCH]))
        with processes.Pool(max(1, min(a.procs, len(tasks)))) as pool:
            got = pool.map(_part, tasks)
    base = np.cumsum([0] + [g[3] for g in got])[:-1]
    event = np.concatenate([g[0] + b for g, b in zip(got, base)])
    names = len(json.load(open(a.index + "/sessions.json")))
    os.makedirs(a.out or a.index, exist_ok=True)
    done = write(
        a.out or a.index,
        session,
        seconds,
        event,
        np.concatenate([g[1] for g in got]),
        np.concatenate([g[2] for g in got]),
        names,
        arrays.stamp_of(session),
    )
    if finished:
        finish([a.index])
    print(json.dumps({**done, "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
