"""Files for auditing agents, made with the fields of a segment (fields.py): calls.bin, sess.bin and the swarm columns.
LAYOUT.md describes them. A Collector reads the events of one part, in parallel; write() joins the parts.

  python ilogs_search/builders/sessions.py SHARD [--out DIR] [--procs N]     the same for a segment that has cols.bin already
"""

import argparse
import concurrent.futures
import itertools
import json
import multiprocessing as mp
import os
import time

import agents
import arrays
import forks
import numpy as np
import processes

NONE = 0xFFFFFFFF
BLOCK, STORED = 256, 0xFFFFFFFF  # of the swarm columns
ROOT = "/root"  # the name that Codex gives the first agent of a run
AGENT_NAMES = ("agent", "parent_agent", "sender", "receiver")


# ---- per part
class Collector:
    """What the events of one stretch say, as columns, from forms.read(). An event without JSON says only what the
    metadata of its line does"""

    def __init__(self, r):
        self.call = r["call"]  # event, hash, id, outcome, tool: ids and tools as numbers, 0: no id
        self.result = r["result"]  # event, id, failed
        self.ident, self.parent = r["ident"], r["parent"]  # event, id
        self.value = {k: v for k, v in zip(agents.FIELDS, r["said"]) if len(v[0])}  # event, code
        self.code = {k: v for k, v in zip(agents.FIELDS, r["said_values"]) if k in self.value}
        # (event, {field: value}), what holds for the whole session of this event
        self.session = [(j, {agents.FIELDS[k]: v for k, v in x.items()}) for j, x in r["session"]]
        self.spawned = r["spawned"]  # (event, agent, call, sure)
        self.copy = r["copy"]  # event, key, mark for forks.py: what tells copied history


def _joined(parts, base, name):
    """one list of columns over all parts, with event numbers of the segment"""
    cols = [getattr(p, name) for p in parts]
    return [np.concatenate([c[0] + b for c, b in zip(cols, base)])] + [
        np.concatenate([c[i] for c in cols]) for i in range(1, len(cols[0]))
    ]


# ---- finding things by session and id
def _mix(a, b):
    """one 64-bit key of two numbers"""
    x = (a.astype(np.uint64) + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15) ^ b.astype(np.uint64)
    x ^= x >> np.uint64(32)
    return x * np.uint64(0xD6E8FEB86659FD93)


def _within(session, ident, limit):
    """Key of an id in a session (or scope), numbers below limit. The session is in the upper bits, so what lies
    together
    in the log lies together here: lookups in sorted keys are several times faster than with a mixed key. 47 bits are
    left for the id with 100,000 sessions, enough within one"""
    bits = np.uint64(int(limit).bit_length())
    return session.astype(np.uint64) << (np.uint64(64) - bits) | ident >> bits


class Places:
    """Events by key, for "the first event with this key from event e on" and "the last one before e\""""

    def __init__(self, key, event):
        self.order = np.lexsort((event, key))
        key = key[self.order]
        new = np.concatenate([[True], key[1:] != key[:-1]])[: len(key)]
        self.known = key[new]
        self.at = (np.cumsum(new) - 1).astype(np.uint64) << np.uint64(32) | event[self.order].astype(np.uint64)

    def _rank(self, key):
        r = np.searchsorted(self.known, key)
        r[r == len(self.known)] = 0
        return r.astype(np.uint64), self.known[r] == key if len(self.known) else np.zeros(len(key), bool)

    def find(self, key, event, after):
        """index into the arrays given at the start, -1: none"""
        if not len(self.known) or not len(key):
            return np.full(len(key), -1, np.int64)
        rank, there = self._rank(key)
        i = np.searchsorted(self.at, rank << np.uint64(32) | event.astype(np.uint64)) - (0 if after else 1)
        ok = there & (i >= 0) & (i < len(self.at))
        i[~ok] = 0
        ok &= self.at[i] >> np.uint64(32) == rank
        return np.where(ok, self.order[i], -1)


# ---- calls
class Calls:
    """The calls of a segment, each once, in order, with results. event, hash, ident, result, failed, session"""

    def __init__(self, call, result, session, limit):
        """limit: more than any session number"""
        event, hashes, ident, outcome, tool = call
        ses = session[event]
        self.logged = len(event)
        keep, hashes = self._once(event, ses, ident, hashes, tool, result, session, limit)
        self.event, self.hash, self.ident, outcome, self.session = (
            x[keep] for x in (event, hashes, ident, outcome, ses)
        )
        self.result = np.where(outcome > 0, self.event, NONE).astype(np.uint32)
        self.failed = (outcome == agents.FAILED).astype(np.uint8)
        self._link_by_id(result, session, limit)
        self._link_in_order(result, session)
        self.ends = self._ends(result, session, limit)

    @staticmethod
    def _once(event, ses, ident, hashes, tool, result, session, limit):
        """Which records are calls of their own. The same id again in a session is mostly the same call: said by the
        model, then by the program that runs it, or growing while it is written. It counts at its first record, with the
        arguments of the last. It is another call if the arguments differ and a result came between, or the tool
        differs:
        some logs count their ids from 1 in every turn"""
        rows = np.flatnonzero(ident)
        keep, hashes = np.ones(len(event), bool), hashes.copy()
        if not len(rows):
            return keep, hashes
        key = _within(ses[rows], ident[rows], limit)
        order = np.lexsort((np.arange(len(rows)), key))
        rows, key = rows[order], key[order]
        again = np.concatenate([[False], key[1:] == key[:-1]])
        before = np.concatenate([[0], rows[:-1]])
        with_id = result[1] != 0
        answers = result[0][with_id]
        answer = Places(_within(session[answers], result[1][with_id], limit), answers)
        i = answer.find(key, event[before], after=True)
        answered = i >= 0
        answered[answered] = answers[i[answered]] < event[rows[answered]]
        other = (hashes[rows] != hashes[before]) & (answered | (tool[rows] != tool[before]))
        known = np.ones(len(rows), bool)
        known[np.unique(_mix(key, hashes[rows]), return_index=True)[1]] = False  # this very call came before
        new = ~again | (other & ~known)
        start, end = _rows_of(~new)
        hashes[rows[start]] = hashes[rows[end - 1]]
        keep[rows] = new
        return keep, hashes

    def _link_by_id(self, result, session, limit):
        event, ident, failed = (x[result[1] != 0] for x in result)
        places = Places(_within(session[event], ident, limit), event)
        todo = np.flatnonzero((self.ident != 0) & (self.result == NONE))
        key = _within(self.session[todo], self.ident[todo], limit)
        first = places.find(key, self.event[todo], after=True)
        rank = np.empty(len(places.order), np.int64)
        rank[places.order] = np.arange(len(rank))
        order = np.lexsort((self.event[todo], key))
        until = np.full(len(todo), NONE, np.int64)  # the results of a call end where the next call with its id begins
        same = key[order][1:] == key[order][:-1]
        until[order[:-1][same]] = self.event[todo][order[1:][same]]
        found = first >= 0
        found[found] = event[first[found]] < until[found]
        self.result[todo[found]] = event[first[found]]
        # a call can have several results (the end of the command, then the message to the model): one failure counts
        last = places.find(key, until, after=False)
        bad = np.concatenate([[0], np.cumsum(failed[places.order])])
        both = found & (last >= 0)
        self.failed[todo[both]] = bad[rank[last[both]] + 1] > bad[rank[first[both]]]

    def _link_in_order(self, result, session):
        """without ids: the results after an event with calls belong to its calls, the first to the first"""
        event, ident, failed = result
        event, failed = event[ident == 0], failed[ident == 0]
        if not len(event) or not len(self.event):
            return
        # by session, and there in the order of the log: events of other sessions can be between those of one
        place = lambda e: session[e].astype(np.uint64) << np.uint64(32) | e.astype(np.uint64)  # noqa: E731
        results, calls = place(event), place(self.event)
        by, order = np.argsort(results, kind="stable"), np.argsort(calls, kind="stable")
        event, failed, results, calls = event[by], failed[by], results[by], calls[order]
        before = np.searchsorted(calls, results, "left") - 1
        ok = before >= 0
        ok[ok] = calls[before[ok]] >> np.uint64(32) == results[ok] >> np.uint64(32)
        event, failed, before = event[ok], failed[ok], before[ok]
        start = np.searchsorted(calls, calls[before], "left")  # the first call of that event
        nth = np.arange(len(start)) - np.searchsorted(start, start, "left")
        target = start + nth
        ok = target <= before
        target, event, failed = order[target[ok]], event[ok], failed[ok]
        ok = (self.ident[target] == 0) & (self.result[target] == NONE)
        self.result[target[ok]], self.failed[target[ok]] = event[ok], failed[ok]

    def _ends(self, result, session, limit):
        """The open ends: calls without a result here, and results without a call before them, by session. The session can go
        on in another segment, which has the other end (audit/across.hpp). open_wait: for a call without an id of the last
        event with calls of its session, how many results without an id come before its own; NONE: no later one is its own"""
        event, ident, failed = result
        out = np.flatnonzero((self.result == NONE) & (self.session > 0))
        out = out[np.argsort(self.session[out], kind="stable")]
        place = lambda s, e: s.astype(np.uint64) << np.uint64(32) | e.astype(np.uint64)  # noqa: E731
        calls = np.sort(place(self.session, self.event))
        results = np.sort(place(session[event], event)[ident == 0])
        mine = place(self.session[out], self.event[out])
        last = np.searchsorted(calls, mine, "right") == np.searchsorted(calls, mine | np.uint64(NONE), "right")
        begin = np.searchsorted(calls, mine, "left")
        order = np.argsort(place(self.session, self.event), kind="stable")
        rank = np.empty(len(order), np.int64)
        rank[order] = np.arange(len(order))
        came = np.searchsorted(results, mine | np.uint64(NONE), "right") - np.searchsorted(results, mine, "right")
        wait = rank[out] - begin - came
        wait[~last | (self.ident[out] != 0) | (wait < 0)] = NONE
        known = Places(
            _within(self.session[self.ident != 0], self.ident[self.ident != 0], limit), self.event[self.ident != 0]
        )
        late = known.find(_within(session[event], ident, limit), event.astype(np.int64) + 1, after=False) < 0
        head = np.searchsorted(calls, place(session[event], event), "left")  # the first call that is not before it
        none = (head == 0) | (calls[np.maximum(head, 1) - 1] >> np.uint64(32) != session[event]) if len(calls) else True
        late = np.flatnonzero(np.where(ident == 0, none, late) & (session[event] > 0))
        late = late[np.lexsort((event[late], session[event[late]]))]
        return {
            "open_event": self.event[out].astype(np.uint32),
            "open_id": self.ident[out].astype(np.uint64),
            "open_wait": wait.astype(np.uint32),
            "late_event": event[late].astype(np.uint32),
            "late_id": ident[late].astype(np.uint64),
            "late_failed": failed[late].astype(np.uint8),
        }

    def arrays(self, ndocs):
        first = np.ones(len(self.event), bool)
        first[1:] = self.event[1:] != self.event[:-1]
        has = np.zeros((ndocs // 512 + 1) * 512, np.uint8)
        has[self.event[first]] = 1
        rank = np.concatenate([[0], np.cumsum(has.reshape(-1, 512).sum(1, dtype=np.uint32))[:-1]])
        words = np.packbits(has, bitorder="little").view(np.uint64)[: ndocs // 64 + 1]
        out = {"has": words, "rank": rank.astype(np.uint32)}
        for prefix, pick in (("", first), ("more_", ~first)):
            ident = self.ident[pick]  # enough to know a call again that was open where the segment before ended
            out[prefix + "mark"] = np.where(ident > 0, ident >> np.uint64(32) | np.uint64(1), 0).astype(np.uint32)
            out[prefix + "event"] = self.event[pick].astype(np.uint32)
            out[prefix + "hash"] = self.hash[pick]
            out[prefix + "result"] = self.result[pick]
            out[prefix + "failed"] = self.failed[pick]
        return {**out, **self._answers(), **self.ends}

    def _answers(self):
        """from a result to its call: pairs of events, by result, without those where the call is in the event before or
        the same"""
        far = np.flatnonzero((self.result != NONE) & (self.result != self.event) & (self.result != self.event + 1))
        pairs = np.unique(self.result[far].astype(np.uint64) << np.uint64(32) | self.event[far].astype(np.uint64))
        return {
            "answer": (pairs >> np.uint64(32)).astype(np.uint32),
            "answered": (pairs & np.uint64(NONE)).astype(np.uint32),
        }


def _rows_of(same):
    """start and end (last + 1) of the stretches where every number equals the one before it"""
    start = np.flatnonzero(~same)
    return start, np.append(start[1:], len(same))


def parent_pairs(ident, name, event, parent, session, limit):
    """(child, parent) as events, for the events whose parent is there. ident, name: events and their own ids; event,
    parent: events and the id of the parent"""
    ident, parent = (ident, name), (event, parent)
    places = Places(_within(session[ident[0]], ident[1], limit), ident[0])
    child, key = parent[0], _within(session[parent[0]], parent[1], limit)
    i = places.find(key, child, after=False)
    late = np.flatnonzero(i < 0)
    i[late] = places.find(key[late], child[late], after=True)
    found = i >= 0
    return child[found], ident[0][i[found]]


def _parents(ident, parent, session, limit):
    """child, parent: events, where the parent is not simply the event before; up, down: the same pairs by parent.
    follows: a bit per event, whether its parent is the event before"""
    child, up = parent_pairs(*ident, *parent, session, limit)
    far = (up != child - 1) & (up != child)
    bits = np.zeros((len(session) // 64 + 1) * 64, np.uint8)
    bits[child[up == child - 1]] = 1
    pairs = np.sort(up[far].astype(np.uint64) << np.uint64(32) | child[far].astype(np.uint64))
    out = {"child": child[far], "parent": up[far], "up": pairs >> np.uint64(32), "down": pairs & np.uint64(NONE)}
    out = {k: v.astype(np.uint32) for k, v in out.items()}
    return {**out, "follows": np.packbits(bits, bitorder="little").view(np.uint64)}, len(parent[0]), len(child)


# ---- swarm columns
class Swarm:
    """The columns of agents.FIELDS over all events: codes, and values[0] = "" """

    def __init__(self, parts, base, session, bounds):
        self.n, self.session, self.bounds = len(session), session, bounds
        self.values, self.index, self.codes = {}, {}, {}
        for k in agents.FIELDS:
            self.values[k], self.index[k] = [""], {"": 0}
            for p, b in zip(parts, base):
                if k in p.value:
                    to = np.array([self.code(k, v) for v in p.code[k]], np.uint32)
                    self._column(k)[p.value[k][0] + b] = to[p.value[k][1]]
        self.own = {k: np.zeros(len(bounds), np.uint32) for k in ("run", "agent", "parent_agent", "spawn_call")}
        self._sessions(parts, base)
        self._roots()
        self._constant()

    def code(self, field, value):
        x = self.index[field]
        if value not in x:
            x[value] = len(self.values[field])
            self.values[field].append(value)
        return x[value]

    def _column(self, k):
        if k not in self.codes:
            self.codes[k] = np.zeros(self.n, np.uint32)
        return self.codes[k]

    def _fill(self, k, session, code):
        """for the events of a session that say nothing themselves"""
        a, b = self.bounds[session]
        x = self._column(k)[a:b]
        x[(x == 0) & (self.session[a:b] == session)] = code

    def _sessions(self, parts, base):
        """The first event that speaks for a session decides: files of forked agents repeat the head of their parent"""
        seen = set()
        for p, b in zip(parts, base):
            for j, facts in p.session:
                s = int(self.session[j + b])
                fresh = [(k, v) for k, v in facts.items() if (s, k) not in seen] if (s, "agent") not in seen else []
                for k, v in fresh:
                    seen.add((s, k))
                    self.own[k][s] = self.code(k, v)
                    self._fill(k, s, self.own[k][s])

    def _roots(self):
        """In Codex the id of the first agent is the id of the run, and other agents call it /root"""
        if "run" not in self.codes:
            return
        for k in AGENT_NAMES:
            if k not in self.codes:
                continue
            to_run = np.array([self.index["run"].get(v, 0) for v in self.values[k]], np.uint32)
            for codes, run in ((self.codes[k], self.codes["run"]), (self.own.get(k), self.own["run"])):
                if codes is not None:

                    def same(a, b, codes=codes, run=run, to_run=to_run):
                        hit = np.flatnonzero(codes[a:b])
                        c = to_run[codes[a:b][hit]]
                        return a + hit[(c > 0) & (c == run[a:b][hit])]

                    hit = np.concatenate([np.zeros(0, np.int64), *arrays.by_parts(same, len(codes))])
                    if len(hit):
                        codes[hit] = self.code(k, ROOT)
                        to_run = np.append(to_run, np.zeros(len(self.values[k]) - len(to_run), np.uint32))

    def _constant(self):
        """What the session files do not say as a whole, but all events: the run if they name only one, and the agent if
        every event names the same"""
        start = arrays.starts(self.session)
        ses = self.session[start]
        for k, own in self.own.items():
            if k not in self.codes:
                continue
            x = self.codes[k]
            low, high = np.full(len(own), NONE, np.uint32), np.zeros(len(own), np.uint32)
            np.maximum.at(high, ses, np.maximum.reduceat(x, start))
            np.minimum.at(low, ses, np.minimum.reduceat(np.where(x == 0, NONE, x) if k == "run" else x, start))
            own[:] = np.where((own == 0) & (low == high), high, own)

    def scopes(self, events):
        """Names of agents and ids of calls hold within a run, or within a session where the log names no run"""
        run = self.codes["run"][events] if "run" in self.codes else np.zeros(len(events), np.uint32)
        return np.where(run > 0, run, self.session[events].astype(np.int64) + len(self.values["run"])).astype(np.int64)

    def link(self, parts, base, calls):
        """Who started an agent: from the event that names both the agent and the call. Gives spawn_call to the events
        that know their agent, the agent to those that know the call, and the parent. Returns the event of the call that
        started each session"""
        said = [(j + b, a, c, sure) for p, b in zip(parts, base) for j, a, c, sure in p.spawned]
        places = Places(_mix(self.scopes(calls.event), calls.ident), calls.event)
        if said:
            self._spawned(said, places)
        out = np.full(len(self.bounds), NONE, np.uint32)
        s = np.flatnonzero(self.own["spawn_call"])
        if len(s):
            ident = np.array(
                [agents.number(self.values["spawn_call"][c].encode()) for c in self.own["spawn_call"][s]], np.uint64
            )
            i = places.find(_mix(self.scopes(self.bounds[s, 0]), ident), np.zeros(len(s)), after=True)
            out[s[i >= 0]] = calls.event[i[i >= 0]]
        return out

    def _spawned(self, said, places):
        at = np.array([x[0] for x in said])
        scope = self.scopes(at)
        ident = np.array([agents.number(x[2].encode()) for x in said], np.uint64)
        there = places.find(_mix(scope, ident), np.zeros(len(said)), after=True) >= 0
        up = self.codes["agent"][at] if "agent" in self.codes else np.zeros(len(at), np.uint32)
        by_agent, by_call = {}, {}
        for (_, agent, call, sure), sc, t, parent in zip(said, scope.tolist(), there.tolist(), up.tolist()):
            if sure or t:
                a, c = self.code("agent", agent), self.code("spawn_call", call)
                parent = self.code("parent_agent", self.values["agent"][parent]) if parent and parent != a else 0
                by_agent.setdefault((sc, a), (c, parent))
                by_call.setdefault((sc, c), (a, parent))
        self._apply("agent", by_agent, "spawn_call")
        self._apply("spawn_call", by_call, "agent")
        for s in np.flatnonzero(self.own["agent"]).tolist():
            c, parent = by_agent.get(
                (int(self.scopes(self.bounds[s : s + 1, 0])[0]), int(self.own["agent"][s])), (0, 0)
            )
            for k, v in (("spawn_call", c), ("parent_agent", parent)):
                self.own[k][s] = self.own[k][s] or v

    def _apply(self, known, table, wanted):
        """events with a value of `known` in the table get what they lack: `wanted` and the parent"""
        if known not in self.codes:
            return
        ev = np.flatnonzero(self.codes[known])
        pair, back = np.unique(self.scopes(ev) << 32 | self.codes[known][ev], return_inverse=True)
        got = np.array([table.get((x >> 32, x & NONE), (0, 0)) for x in pair.tolist()], np.uint32).reshape(-1, 2)[back]
        for k, new in ((wanted, got[:, 0]), ("parent_agent", got[:, 1])):
            x = self._column(k)
            x[ev] = np.where(x[ev] == 0, new, x[ev])

    def write(self, index):
        """Like cols.*: swarm.txt goes first and comes back last, so that a half-written set is never read"""
        path = os.path.join(index, "swarm")
        for ext in (".txt", ".bin", ".vals"):
            if os.path.exists(path + ext):
                os.remove(path + ext)
        used = {k: self.codes[k] for k in agents.FIELDS if k in self.codes and self.codes[k].any()}
        if not used:
            return 0
        at, lines = 0, []
        with open(path + ".bin", "wb") as f, open(path + ".vals", "wb") as g:
            for k, x in used.items():
                count = arrays.counted(x, len(self.values[k]))
                order = np.concatenate([[0], 1 + np.argsort(-count[1:], kind="stable")])  # the most frequent first
                order = order[: 1 + np.count_nonzero(count[1:])]
                to = np.zeros(len(count), np.uint32)
                to[order] = np.arange(len(order))
                if k in self.own:
                    self.own[k] = to[self.own[k]]
                to = to.astype(np.uint8 if len(order) <= 256 else np.uint16 if len(order) <= 65536 else np.uint32)
                f.write(b"\0" * (-at % 64))
                at += -at % 64
                lines.append(f"{k} blocks{8 * to.itemsize} {at} {len(x)} {len(order)}\n")
                blocks = arrays.by_parts(lambda a, b, x=x, to=to: in_blocks(to[x[a:b]]), len(x))
                for part in (*(code for code, _ in blocks), *(stored for _, stored in blocks)):
                    f.write(part.tobytes())
                    at += part.nbytes
                for i in order.tolist():
                    b = self.values[k][i].encode("utf-8", "replace")
                    g.write(len(b).to_bytes(4, "little") + b)
        with open(path + ".txt.tmp", "w") as f:
            f.write("".join(lines))
        os.replace(path + ".txt.tmp", path + ".txt")
        return at


def in_blocks(x):
    """(a code per block of BLOCK numbers that are all equal, STORED for others; those blocks): see swarm.hpp"""
    blocks = np.pad(x, (0, -len(x) % BLOCK)).reshape(-1, BLOCK)
    same = blocks.min(1) == blocks.max(1)
    return np.where(same, blocks[:, 0].astype(np.uint32), np.uint32(STORED)), blocks[~same]


# ---- sessions
def _repeats(calls, same, start, size):
    """longest stretch per session, and the first and the last one. size: number of sessions"""
    a, b = _rows_of(same)
    length, ses = (b - a).astype(np.uint32), calls.session[start[a]]
    order = np.lexsort((a, -length.astype(np.int64), ses))
    best = order[np.unique(ses[order], return_index=True)[1]]
    longest, event = np.zeros(size, np.uint32), np.full(size, NONE, np.uint32)
    longest[ses[best]], event[ses[best]] = length[best], calls.event[start[a[best]]]
    return longest, event, (a, length, ses)


def sessions(calls, session, bounds, role, roles, error, errors, seconds, sizes, swarm, spawn_event):
    """The table: name -> array with one number per session code"""
    n = len(bounds)
    count = lambda pick: np.bincount(session[pick], minlength=n).astype(np.uint32)  # noqa: E731
    t = {"first": np.where(bounds[:, 1] > 0, bounds[:, 0], NONE).astype(np.uint32)}
    t["events"] = arrays.counted(session, n).astype(np.uint32)
    t["bytes"] = arrays.counted(session, n, sizes).astype(np.uint64)
    t["calls"] = np.bincount(calls.session, minlength=n).astype(np.uint32)
    t["failed"] = np.bincount(calls.session, calls.failed, minlength=n).astype(np.uint32)
    t["open"] = np.bincount(calls.session[calls.result == NONE], minlength=n).astype(np.uint32)
    bad = np.flatnonzero(error == errors.index("error")) if "error" in errors else np.zeros(0, np.int64)
    t["errors"], t["last_error"] = count(bad), np.full(n, NONE, np.uint32)
    t["last_error"][session[bad]] = bad  # ascending, so the last one stays
    for r in ("user", "assistant"):
        t[r] = count(role == roles.index(r)) if r in roles else np.zeros(n, np.uint32)
    t.update(_same_calls(calls, n))
    t.update(_rows(calls, n))
    t.update(_times(session, seconds, n))
    named = swarm.codes.get("agent")
    pairs = np.zeros(0, np.int64)
    if named is not None:
        e = np.flatnonzero(named)
        pairs = np.unique(session[e].astype(np.int64) << 32 | named[e])
    t["agents"] = np.bincount(pairs >> 32, minlength=n).astype(np.uint32)
    t.update(swarm.own)
    t["spawn_event"] = spawn_event
    return t


def _same_calls(calls, n):
    order = np.lexsort((calls.hash, calls.session))
    ses, hashes = calls.session[order], calls.hash[order]
    a, b = _rows_of(np.concatenate([[False], (ses[1:] == ses[:-1]) & (hashes[1:] == hashes[:-1])])[: len(ses)])
    count, ses, hashes = (b - a).astype(np.uint32), ses[a], hashes[a]
    best = np.lexsort((-count.astype(np.int64), ses))
    best = best[np.unique(ses[best], return_index=True)[1]]
    top, top_hash = np.zeros(n, np.uint32), np.zeros(n, np.uint64)
    top[ses[best]], top_hash[ses[best]] = count[best], hashes[best]
    return {"distinct": np.bincount(ses, minlength=n).astype(np.uint32), "top_same": top, "top_hash": top_hash}


def _rows(calls, n):
    """Calls repeated in a row, in all and failed ones only, with the ends of the session for joining segments"""
    t, m = {}, len(calls.event)
    order = (
        np.lexsort((np.arange(m), calls.session))
        if np.any(np.diff(calls.session.astype(np.int64)) < 0)
        else np.arange(m)
    )
    ses, hashes = calls.session[order], calls.hash[order]
    same = np.concatenate([[False], (ses[1:] == ses[:-1]) & (hashes[1:] == hashes[:-1])])[:m]
    t["max_repeat"], t["repeat_event"], (a, length, row_ses) = _repeats(calls, same, order, n)
    failed = np.flatnonzero(calls.failed[order])
    near = np.concatenate([[False], (failed[1:] == failed[:-1] + 1) & same[failed[1:]]])[: len(failed)]
    t["max_failed"], t["failed_event"], (fa, flen, _) = _repeats(calls, near, order[failed], n)
    empty = lambda kind=np.uint32, fill=0: np.full(n, fill, kind)  # noqa: E731
    for k in ("head", "head_failed", "tail", "tail_failed"):
        t[k] = empty()
    t["head_hash"], t["tail_hash"] = empty(np.uint64), empty(np.uint64)
    t["tail_event"], t["tail_failed_event"] = empty(fill=NONE), empty(fill=NONE)
    if not m:
        return t
    head = np.unique(row_ses, return_index=True)[1]
    tail = np.append(head[1:], len(row_ses)) - 1
    s = row_ses[head]
    t["head"][s], t["head_hash"][s] = length[head], hashes[a[head]]
    t["tail"][s], t["tail_hash"][s], t["tail_event"][s] = length[tail], hashes[a[tail]], calls.event[order[a[tail]]]
    # stretches of failed calls that begin with the first, or end with the last call of the session
    f_start, f_end = failed[fa], failed[fa] + flen
    first, last = a[head], np.append(a[head][1:], m)
    i = np.searchsorted(f_start, first)
    ok = (
        np.flatnonzero((i < len(f_start)) & (f_start[np.minimum(i, len(f_start) - 1)] == first)) if len(f_start) else []
    )
    t["head_failed"][s[ok]] = flen[i[ok]]
    i = np.searchsorted(f_end, last)
    ok = np.flatnonzero((i < len(f_end)) & (f_end[np.minimum(i, len(f_end) - 1)] == last)) if len(f_end) else []
    t["tail_failed"][s[ok]], t["tail_failed_event"][s[ok]] = flen[i[ok]], calls.event[order[f_start[i[ok]]]]
    return t


def _times(session, seconds, n):
    e = np.flatnonzero(seconds)
    first, last, gap = np.full(n, NONE, np.uint32), np.zeros(n, np.uint32), np.zeros(n, np.uint32)
    if len(e):
        ses, sec = session[e], seconds[e]
        a = arrays.starts(ses)  # the events of a session lie in few stretches: each at once, then these together
        step = np.zeros(len(e), np.int64)
        np.subtract(sec[1:], sec[:-1], out=step[1:], dtype=np.int64)
        begins, ends = sec[a].astype(np.int64), sec[np.append(a[1:], len(e)) - 1].astype(np.int64)
        step[a] = 0  # not from one session to the next
        order = np.argsort(ses[a], kind="stable")
        of, ends = ses[a][order], ends[order]
        head = arrays.starts(of)
        step_to = np.concatenate([[0], begins[order][1:] - ends[:-1]])
        step_to[head] = 0
        of = of[head]
        first[of] = np.minimum.reduceat(np.minimum.reduceat(sec, a)[order], head)
        last[of] = np.maximum.reduceat(np.maximum.reduceat(sec, a)[order], head)
        gap[of] = np.maximum.reduceat(np.maximum(np.maximum.reduceat(step, a)[order], step_to), head).clip(0)
    first[first == NONE] = 0
    return {"time_first": first, "time_last": last, "max_gap": gap}


# ---- all
def write(index, parts, counts, session, names, role, roles, error, errors, seconds, sizes):
    """parts: a Collector per part, counts: its number of events. The other arrays have one number per event of the
    segment; roles and errors are the values of their codes. Returns numbers for the log"""
    base = [0, *itertools.accumulate(counts)][:-1]
    ndocs, stamp = len(session), arrays.stamp_of(session)
    bounds = np.stack(arrays.spans(session, names), 1)  # first and last + 1 event of a session
    # side by side, as numpy lets other threads run while it sorts and looks up
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        copied = pool.submit(lambda: forks.write(index, session, seconds, *_joined(parts, base, "copy"), names, stamp))
        links = pool.submit(lambda: _parents(*(_joined(parts, base, x) for x in ("ident", "parent")), session, names))
        swarm = pool.submit(Swarm, parts, base, session, bounds)
        calls = Calls(_joined(parts, base, "call"), _joined(parts, base, "result"), session, names)
        links, named, found = links.result()
        file = os.path.join(index, "calls.bin")
        called = pool.submit(lambda: arrays.write(file, {**calls.arrays(ndocs), **links}, ndocs, stamp))
        swarm = swarm.result()
        spawn_event = swarm.link(parts, base, calls)
        size = {"swarm": swarm.write(index)}
        table = sessions(calls, session, bounds, role, roles, error, errors, seconds, sizes, swarm, spawn_event)
        size["sess"] = arrays.write(os.path.join(index, "sess.bin"), table, ndocs, stamp)
        size["calls"], copied = called.result(), copied.result()
    return {
        "calls": len(calls.event),
        "echoes": calls.logged - len(calls.event),
        "linked": int((calls.result != NONE).sum()),
        "parents": named,
        "parents_found": found,
        "inherited": copied["inherited"],
        "forks": copied["sessions"],
        "bytes": size,
    }


def _part(prefix):
    import fields

    n = os.path.getsize(prefix + ".doff") // 8
    *_, seen, sizes = fields.read((prefix, 0, n))
    return seen, sizes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("index")
    p.add_argument("--out", help="folder for the files, by default the segment itself")
    p.add_argument("--procs", type=int, default=mp.cpu_count())
    a = p.parse_args()
    t0 = time.time()
    cols = json.load(open(a.index + "/cols.json"))["cols"]
    from archived import column_data

    data = column_data(a.index)

    def column(k):
        return np.frombuffer(data, cols[k]["type"], cols[k]["n"], offset=cols[k]["offset"])

    prefixes = [line.split(None, 2)[2].strip() for line in open(a.index + "/parts.txt")]
    out = a.out or a.index
    os.makedirs(out, exist_ok=True)
    with processes.Pool(min(a.procs, len(prefixes))) as pool:
        got = pool.map(_part, prefixes)
    parts, sizes = [g[0] for g in got], [g[1] for g in got]
    t1 = time.time()
    names = len(json.load(open(a.index + "/sessions.json")))
    done = write(
        out,
        parts,
        [len(x) for x in sizes],
        np.array(column("session")),
        names,
        np.array(column("role")),
        cols["role"]["values"],
        np.array(column("error")),
        cols["error"]["values"],
        np.array(column("time")),
        np.concatenate(sizes),
    )
    seconds = {"read": round(t1 - t0, 1), "write": round(time.time() - t1, 1), "procs": a.procs}
    print(json.dumps({**done, "seconds": seconds}))


if __name__ == "__main__":
    main()
