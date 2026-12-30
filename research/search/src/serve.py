"""One search over the segments of many machines (how it works: ilogs_search/serve.hpp).

    python serve.py PLAN.json 3                  # on machine 3: loads its pieces and answers until it is ended
    c = Cluster("PLAN.json")                     # anywhere
    c.raw("connection refused")                  # the answer of Search.raw for all segments, and
                                                 # "missing": {piece: reason} for those without an answer
    c.rank_raw(["flaky", "database", "tests"])   # as Search.rank_raw
    c.many([dict(text="a"), dict(text="b", count=True)])     # raw() for many queries at once

PLAN.json: {"token": a file with a secret that only the user can read, "machines": [[IPv4 address, port], ..],
"pieces": [{"index": folder, "new_dir": folder of added segments or null, "events": their number, "state": a mark
(with_states), "on": [machines]}, ..], "ram": false if the files stay on the disks} with the oldest piece first. with_routes(plan, folder) adds the bits that
say which pieces a query has to ask. The number of an event is the one that a Search over all segments gives it.

A plan stands for one state of the pieces: with_states(plan) writes it down, and with_routes() and with_ranks() check it.
After add() or merge() in one of their folders make a new plan and start the servers again with it, one after the other. A
server does not serve a piece whose segments are not those of its plan ("changed since the plan was made"), and servers
and askers with different plans do not answer each other. Deletions do not count for this, as the numbers of events stay
valid: a server leaves out the events that were deleted when it was started, so until all servers have been started again
an answer can still show an event that was deleted since (len(Search(..).dead) is the number of deletions it knows)."""

import bisect, copy, gc, hashlib, itertools, json, math, os, random, select, socket, struct, sys, time, traceback, warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from rxparse import GREP, read_as
from search import Catalog, Search, _module, merge_ranks, merge_routes

ASK = struct.Struct("<BQBBHHIIQIIIB")  # AskHead and AnswerHead of serve.hpp
ANSWER = struct.Struct("<BQqQIIIBBIIIIB")
GONE, HIT = struct.Struct("<IB"), struct.Struct("<QIQ")
WHY = [
    "",
    "no connection",
    "its process has ended",
    f"no reply in {_module().LOST_SECONDS:g} s",
    "not done in time",
    "loading",
    "changed since the plan was made",
]
LATER = 9  # as Why of ilogs_search/workers.hpp
LOADING = 16  # pieces that a server loads at the same time
enc = lambda x: x.decode("utf-8", "surrogateescape") if isinstance(x, bytes) else x  # JSON has no bytes
dec = lambda x: x.encode("utf-8", "surrogateescape") if isinstance(x, str) else x
bits = lambda x: struct.unpack("<Q", struct.pack("<d", x))[0]  # floats from 0 on keep their order as whole numbers
unbits = lambda x: struct.unpack("<d", struct.pack("<Q", x))[0]


def _each(f, x):
    return [f(y) for y in x] if isinstance(x, (list, tuple)) else f(x)


class _Unit:
    """Pieces that follow each other in one index, so that a search of many of them is one call. A piece with a table of
    counts is one for itself. pieces: [(number, Search)]"""

    def __init__(self, pieces):
        self.S = S = copy.copy(pieces[0][1])
        self.whole = len(pieces) == 1
        if not self.whole:
            S.ix = _module().Index.joined([x.ix for _, x in pieces])
        self.pieces = [i for i, _ in pieces]
        segments = [x.ix.num_shards for _, x in pieces]
        self.first = list(itertools.accumulate(segments, initial=0))  # segment of each piece, and all
        self.base = list(itertools.accumulate((x.ix.ndocs() for _, x in pieces), initial=0))  # event of each piece
        self.of = [j for j, n in enumerate(segments) for _ in range(n)]  # the piece of every segment, from 0
        self.single = len(self.of) == len(pieces)

    def share(self, places, seconds):
        """places: from .. to of self.pieces, for Search.raw: these pieces, and none begun after so many seconds"""
        if self.whole:
            return None
        v = [(self.first[a], self.first[e]) for a, e in places]
        return _module().Share(self.first[-1], v, seconds, [] if self.single else self.of)

    def hits(self, scores, events):
        out = []
        for s, d in zip(scores, events):
            j = bisect.bisect_right(self.base, d) - 1
            out.append((s, self.pieces[j], d - self.base[j]))
        return out


def _runs(x):
    """[2, 3, 4, 7] as [(2, 5), (7, 8)]"""
    out = []
    for i in x:
        if out and out[-1][1] == i:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return out


class _Pieces:
    """All open pieces of a server. searches: {number: Search}"""

    def __init__(self, searches, ranks=None):
        self.units, run = [], []
        for i, S in sorted(searches.items()):
            if S.table:
                self.units += [_Unit(run)] if run else []
                self.units.append(_Unit([(i, S)]))
                run = []
            else:
                run.append((i, S))
        self.units += [_Unit(run)] if run else []
        if ranks and len(self.units) == 1:
            self.units[0].S.ix = self.units[0].S.ix.with_ranks([ranks])
        self.units.reverse()  # the newest first
        self.unit = {i: (u, j) for u in self.units for j, i in enumerate(u.pieces)}

    def places(self, lo, hi, listed):
        """[(unit, runs of places in it)] for these pieces, the newest first"""
        out = []
        for u in self.units:
            p = u.pieces
            if listed is None:
                a, e = bisect.bisect_left(p, lo), bisect.bisect_left(p, hi)
                v = [(a, e)] if a < e else []
            else:
                v = _runs([self.unit[i][1] for i in listed if self.unit[i][0] is u])
            if v:
                out.append((u, v))
        return out

    def search(self, op, q, k, least, all, seconds, places):
        """An _Answer for these places. When the time is over no other piece is begun: it is in `later`"""
        for a in ("text", "any", "none", "regex", "fuzzy", "words"):
            if a in q:
                q[a] = _each(dec, q[a])
        out, end = _Answer(k), time.monotonic() + seconds
        for u, v in places:
            # one call for all, which looks at the time itself, or one for ever more pieces
            step = op == "raw" and bool(q.get("rank")) and not u.single
            todo, n = (_steps(v) if step else [v]), 0
            for x in todo:
                left = end - time.monotonic()
                if out.asked and (left <= 0 or (not all and len(out.top) >= k)):
                    if left <= 0 and (all or len(out.top) < k):
                        out.later += [u.pieces[i] for a, e in x for i in range(a, e)]
                    continue
                try:
                    self._one(out, u, x, op, q, k, least, all, left)
                except RuntimeError as e:
                    if not str(e).startswith(("no field ", "no number field ")):
                        raise
                    out.no_field = out.no_field or str(e)
                    out.asked += 1
                n += 1
        if out.no_field and not out.has_field:  # an error, unless another piece has it: the server sees to that
            out.error, out.none = out.no_field.encode(), True
        return out

    def _one(self, out, u, v, op, q, k, least, all, left):
        n = sum(e - a for a, e in v)
        if all and k and len(out.top) == k:
            s, p, _ = out.top[-1]  # at the same score only a newer event is better
            least = max(least, s + (p > u.pieces[v[-1][1] - 1]))
        share = u.share(v, 1e9 if op == "df" else left)
        if op == "df":
            r = u.S.rank_raw(limit=0, share=share, **q)
            out.add([], -1, {**{i: int(x) for i, x in enumerate(r["df"])}, "n": r["n"]})
        elif op == "words":
            r = u.S.rank_raw(limit=k, floor=unbits(least - 1) if least else -1, share=share, **q)
            out.add(u.hits(map(bits, r["scores"]), r["top"]), -1)
        else:
            r = u.S.raw(limit=k if all else k - len(out.top), least=least, share=share, **q)
            out.add(u.hits(r["scores"] or itertools.repeat(0), r["top"]), r["events"], r.get("groups"))
            out.gave_up += r["regex_gave_up"]
            out.read_as |= 1 if r.get("regex_as_text") else 2 if r.get("regex_as_grep") else 0
        if share is not None and share.left:
            late = sorted({u.of[i] for i in share.left})
            out.later += [u.pieces[j] for j in late]
            n -= len(late)
        out.asked += n
        out.has_field = True


def _steps(v, first=16):
    """places as several lists, the newest first, each with twice as many pieces as the one before"""
    out, v = [], [tuple(x) for x in v]
    while v:
        n, x = first, []
        while v and n:
            a, e = v.pop()
            if e - a > n:
                v.append((a, e - n))
                a = e - n
            x.append((a, e))
            n -= e - a
        out.append(x[::-1])
        first *= 2
    return out


class _Answer:
    def __init__(self, k):
        self.k, self.top, self.events, self.groups = k, [], 0, {}
        self.later, self.asked, self.gave_up, self.read_as = [], 0, 0, 0
        self.no_field, self.has_field = None, False
        self.error, self.none = b"", False  # none: the error is that no piece so far has a field

    def add(self, hits, events, groups=None):
        if self.top and hits:
            hits = sorted(self.top + hits, reverse=True)[: self.k]
        self.top = hits or self.top
        self.events = -1 if events < 0 or self.events < 0 else self.events + events
        for v, n in (groups or {}).items():
            self.groups[v] = self.groups.get(v, 0) + n

    def pack(self, id):
        o = [b"", b"".join(GONE.pack(i, LATER) for i in self.later)]
        o += [HIT.pack(*x) for x in self.top]
        for v, n in self.groups.items():
            v = b"i%d" % v if isinstance(v, int) else b"s" + v.encode()
            o.append(struct.pack("<IQ", len(v), n) + v)
        o[0] = ANSWER.pack(2, id, self.events, self.gave_up, self.asked, 0, 0, self.read_as, self.none, len(self.later),
                           len(self.top), len(self.groups), len(self.error), 0)  # fmt: skip
        return b"".join(o) + self.error


def _frames(sock, buf):
    """the frames that have come in, at least one; None at the end of the connection"""
    out = []
    while not out:
        x = sock.recv(1 << 20)
        if not x:
            return None
        buf += x
        while len(buf) >= 4 and len(buf) >= 4 + (n := int.from_bytes(buf[:4], "little")):
            out.append(bytes(buf[4 : 4 + n]))
            del buf[: 4 + n]
    return out


def _work(ends, P):
    """a process of workers, one thread for each of `ends` (socket, bell, CPU): they search what comes until the server has
    ended. python/work.hpp does most of it"""
    work = _module().Work()
    for u in P.units:
        work.add(u.S.ix, u.pieces, u.first, u.base, [] if u.single else u.of)

    def answer(f):
        _, id, every, _, _, slice, k, _, least, lo, hi, listed, _ = ASK.unpack_from(f)
        try:
            p = struct.unpack_from(f"<{listed}I", f, ASK.size) if listed else None
            op, q = json.loads(f[ASK.size + 4 * listed :])
            a = P.search(op, q, k, least, every, slice * 1e-4, P.places(lo, hi, p))
        except Exception as e:
            a = _Answer(k)
            a.error = str(e).encode() or b"error"
        return a.pack(id)

    work.serve(ends, answer)


def _state(S):
    """a mark of the segments of a Search, the same for copies in other folders: the header of each (number of events and of
    every byte of the text) with the sizes and ends of files that depend on the order of the events and on the metadata"""
    h = hashlib.sha256()
    for d in S.ix.dirs:
        for name in ("hdr.bin", "wt.bin", "doff.bin", "moff.bin", "meta.zst"):
            path = os.path.join(d, name)
            if os.path.exists(path):
                with open(path, "rb") as f:
                    n = f.seek(0, 2)
                    f.seek(0)
                    h.update(f"{name} {n} ".encode() + f.read(1 << 16))
                    f.seek(max(0, n - (1 << 16)))
                    h.update(f.read())
    return h.hexdigest()[:32]


def _differs(p, S):
    """what is wrong with a Search for this piece of a plan, or None"""
    if S.ix.ndocs() != p["events"]:
        return f"it has {S.ix.ndocs()} events, in the plan {p['events']}"
    return "it has other segments than in the plan" if p.get("state") not in (None, _state(S)) else None


def _open(plan):
    """the pieces of a plan, from the disk, if they are still those of the plan"""
    out = [Search(p["index"], ram=False, new_dir=p.get("new_dir")) for p in plan["pieces"]]
    for i, (p, S) in enumerate(zip(plan["pieces"], out)):
        if why := _differs(p, S):
            raise ValueError(f"piece {i} changed since the plan was made: {why}")
    return out


def with_states(plan):
    """the plan with the number of events and the state of every piece as they are now"""
    all = [Search(p["index"], ram=False, new_dir=p.get("new_dir")) for p in plan["pieces"]]
    return dict(plan, pieces=[dict(p, events=S.ix.ndocs(), state=_state(S)) for p, S in zip(plan["pieces"], all)])


def _warn(plan):
    """a plan with replicas should say which state they are in"""
    if any(len(p["on"]) > 1 and not p.get("state") for p in plan["pieces"]):
        warnings.warn("this plan has pieces on several machines and no states: after a change in one of the folders answers can "
                      "mix two states. Make it with serve.with_states(plan)", RuntimeWarning, stacklevel=3)  # fmt: skip


def _token(plan):
    """what connections begin with: the secret, and the states of the pieces, as numbers of events mean nothing in another
    plan"""
    pieces = [(p["events"], p.get("state")) for p in plan["pieces"]]
    return open(plan["token"], "rb").read() + hashlib.sha256(json.dumps(pieces).encode()).digest()


class _Nursery:
    """The process that opens the pieces of a server and makes its workers, which share its memory. A worker that ends
    is replaced. It tells the server about them on `control` (ilogs_search/workers.hpp)"""

    def __init__(self, control, workers, each, cpus):
        """each: threads of a process; cpus: one for each worker, or none"""
        self.control, self.workers, self.each, self.cpus = control, workers, each, cpus
        self.open, self.pids, self.age, self.made = {}, {}, 0, 0

    def tell(self, kind, *numbers, fds=()):
        m = struct.pack(f"<{len(numbers) + 1}I", ord(kind), *numbers)
        socket.send_fds(self.control, [m], fds) if fds else self.control.send(m)

    def load(self, plan, me, ram):
        """opens the pieces, many at a time. The first ones are searched while the others are opened"""

        mine = [i for i, p in enumerate(plan["pieces"]) if me in p["on"]]

        def one(i):
            p = plan["pieces"][i]
            try:
                # one thread, from a disk too: several cost CPU, and turn some regular expressions to a much slower way
                S = Search(p["index"], ram=ram, threads=1, new_dir=p.get("new_dir"))
                if why := _differs(p, S):
                    print(f"piece {i} changed since the plan was made: {why}", file=sys.stderr, flush=True)
                    return i, False
                return i, S
            except Exception:
                traceback.print_exc()
                return i, None

        n = LOADING
        while mine:
            now, mine = mine[-n:], mine[:-n]  # the newest first
            n *= 4
            with ThreadPoolExecutor(LOADING) as pool:  # they have ended when workers are made
                got = dict(pool.map(one, now))
            if bad := [i for i, S in got.items() if S is None]:
                self.tell("F", *bad)
            if other := [i for i, S in got.items() if S is False]:
                self.tell("C", *other)
            self.open |= {i: S for i, S in got.items() if S}
            if self.open:
                # the file has the words of all pieces, so it is of use once they are all open
                self.pieces = _Pieces(self.open, None if mine or not plan.get("ranks") else plan["ranks"][me])
                gc.collect()
                gc.freeze()  # or the first collection of a worker would copy the memory that it shares
                self.age += 1
                self.tell("L", self.age, *self.open)
                for i in range(0, self.workers, self.each):
                    self.make(range(i, min(i + self.each, self.workers)))
                self.make(())
            self.reap(os.WNOHANG)

    def make(self, which):
        """a process with these of the workers; none: with the one that is alone"""
        ids = range(self.made, self.made + (len(which) or 1))
        self.made = ids[-1] + 1
        ends = [(*socket.socketpair(), os.eventfd(0)) for _ in ids]
        if not (pid := os.fork()):
            try:
                for a, _, _ in ends:
                    a.close()
                self.control.close()
                cpus = [self.cpus[i] for i in which] if self.cpus else [-1] * len(ids)
                _work([(b.fileno(), bell, c) for (_, b, bell), c in zip(ends, cpus or [-1])], self.pieces)
            finally:
                os._exit(0)
        self.pids[pid] = ids, self.age, which
        for id, (a, b, bell) in zip(ids, ends):
            b.close()
            self.tell("W", id, self.age, not which, fds=[a.fileno(), bell])
            a.close()
            os.close(bell)

    def reap(self, how=0):
        """until none is left, or none has ended (WNOHANG)"""
        while self.pids:
            pid, _ = os.waitpid(-1, how)
            if not pid:
                return
            ids, age, which = self.pids.pop(pid)
            for id in ids:
                self.tell("D", id)
            if age == self.age:  # else others with more pieces have taken its place
                if not how:
                    time.sleep(0.001)  # at most so many a second, if each ends at once
                self.make(which)


def run(plan, me, workers=None, ram=None, listening=None, threads=None):
    """serves the pieces of machine `me` and does not return. workers: threads that search, for all pieces together, by
    default one per CPU, and four from a disk, as they wait for it most of the time. They are in several processes, as a
    search that ends its process ends the others in it too (they are done again). threads: that pass on messages,
    by default one for 6 CPUs. They have CPUs of their own: where a worker took theirs, all others waited for the next
    task, and most of the machine was idle. Until a piece is loaded the server says so when it is asked for it.
    ram: the files are held in memory; False: they are read from the disk. By default as the plan says ("ram")"""
    plan = json.load(open(plan)) if isinstance(plan, str) else plan
    _warn(plan)
    ram = plan.get("ram", True) if ram is None else ram
    cpus = sorted(os.sched_getaffinity(0))
    threads = threads or max(1, len(cpus) // 6)
    first = me * threads % len(cpus)  # other CPUs for each server, where several are on one machine
    cpus = cpus[first:] + cpus[:first]
    ours, theirs = (cpus[:threads], cpus[threads:]) if len(cpus) >= 2 * threads + 2 else (cpus, cpus)
    workers = workers or (len(theirs) if ram else 4 * len(theirs))
    if listening is None:
        listening = socket.socket()
        listening.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listening.bind(tuple(plan["machines"][me]))
        listening.listen(4096)
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    if not os.fork():
        try:
            listening.close()
            a.close()
            os.sched_setaffinity(0, theirs)
            nursery = _Nursery(b, workers, 8 if ram else 32, theirs if ram and workers <= len(theirs) else None)
            nursery.load(plan, me, ram)
            nursery.reap()
        except BrokenPipeError:  # the server has ended
            pass
        except BaseException:
            traceback.print_exc()
        finally:
            os._exit(0)
    b.close()
    os.sched_setaffinity(0, ours)
    owners = [p["on"] for p in plan["pieces"]]
    _module().serve(me, plan["machines"], owners, _token(plan), listening.fileno(), a.fileno(),
                    threads, min(len(theirs), workers))  # fmt: skip


def with_ranks(plan, folder, threads=16):
    """the plan with a file in `folder` for every machine, which has the words of all its segments: rankings by words
    then read one place for all of them. They can be made where the segments are and `folder` be another one for each"""
    ranks, opened = [], _open(plan)
    for m in range(len(plan["machines"])):
        dirs = [d for p, S in zip(plan["pieces"], opened) if m in p["on"] for d in S.ix.dirs]
        ranks.append(os.path.join(folder, f"ranks_{m}.bin"))
        merge_ranks(ranks[-1], [d + "/ranks.bin" for d in dirs], threads)
    return dict(plan, ranks=ranks)


def with_routes(plan, folder, threads=16):
    """the plan with one file in `folder` that has the bits of all segments (search.Catalog)"""
    dirs = [S.ix.dirs for S in _open(plan)]
    out = os.path.join(folder, "routes.bin")
    merge_routes(out, [d + "/route.bin" for v in dirs for d in v], threads)
    return dict(plan, routes=[out], pieces=[dict(p, segments=len(v)) for p, v in zip(plan["pieces"], dirs)])


class Cluster:
    """For one thread. seconds: the most that a query may take; what is not there by then is missing"""

    def __init__(self, plan, seconds=5.0, fan=16, wave=1):
        plan = json.load(open(plan)) if isinstance(plan, str) else plan
        _warn(plan)
        self.machines, self.pieces, self.token = plan["machines"], len(plan["pieces"]), _token(plan)
        self.base = list(itertools.accumulate((p["events"] for p in plan["pieces"]), initial=0))
        self.seconds, self.fan, self.wave = seconds, fan, wave
        self.catalog = Catalog(plan["routes"]) if plan.get("routes") else None
        self.piece = np.repeat(np.arange(self.pieces), [p.get("segments", 1) for p in plan["pieces"]])  # of a segment
        self.open, self.bad, self.id = {}, {}, 0  # machine: (socket, buffer); machine: not before this time
        self.owes = {}  # machine: since when it has not answered a PING, nor anything else

    def _connect(self, m):
        if m not in self.open:
            s = socket.create_connection(tuple(self.machines[m]), 0.5)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.settimeout(None)
            s.sendall(len(self.token).to_bytes(4, "little") + self.token)
            self.open[m] = s, bytearray()
        return self.open[m][0]

    def _drop(self, m):
        if m in self.open:
            self.open.pop(m)[0].close()
        self.owes.pop(m, None)
        self.bad[m] = time.monotonic() + 1

    def _ping(self, m):
        self.owes.setdefault(m, time.monotonic())
        self.open[m][0].sendall(b"\1\0\0\0\4")

    def _heard(self, m):
        """the frames that machine m has sent, or None when it has gone"""
        try:
            all = _frames(*self.open[m])
        except OSError:
            all = None
        if all is None:
            self._drop(m)
        else:
            self.owes.pop(m, None)
        return all

    def _ask(self, asks, late=0.02, again=0.25):
        """asks: [(op, arguments, k, all, wave, pieces, highest score of each or None)]. Any machine can answer. A PING
        goes along, and others later, at last every `again` seconds: a server answers it at once, however long the
        search takes. So when nothing comes for `late` seconds another machine is asked too, and later searches ask
        the silent one last. The answers as (head, missing, hits, {value: number})"""
        wait, frames = {}, {}
        for i, (op, q, k, all, wave, pieces, high) in enumerate(asks):
            self.id += 1
            q = {a: v if a == "where" else _each(enc, v) for a, v in q.items()}
            p = list(range(self.pieces) if pieces is None else sorted(set(pieces)))
            if p and not 0 <= p[0] <= p[-1] < self.pieces:
                raise ValueError("no such pieces")
            run = high is None and (not p or p[-1] - p[0] + 1 == len(p))
            h = ASK.pack(1, self.id, all, 0, self.fan, wave, k, int(self.seconds * 1e6), 0,
                         p[0] if p else 0, p[-1] + 1 if p else 0, 0 if run else len(p), high is not None)  # fmt: skip
            h += b"" if run else np.array(p, "<u4").tobytes()
            f = h + (b"" if high is None else np.array(high, "<u8").tobytes()) + json.dumps([op, q]).encode()
            wait[self.id], frames[self.id] = i, len(f).to_bytes(4, "little") + f
        for m in [m for m in self.owes if select.select([self.open[m][0]], [], [], 0)[0]]:
            self._heard(m)  # it is back
        out, now = [None] * len(asks), time.monotonic()
        for m in [m for m, t in self.owes.items() if now - t > 5]:
            self._drop(m)  # if the machine is back, this connection may not be
        rank = lambda m: (self.bad.get(m, 0) > now, m in self.owes, random.random())
        order = sorted(range(len(self.machines)), key=rank)
        end, busy = now + self.seconds + 1, {}  # machines that were asked: when they get the next PING
        begin = now
        while wait:
            now = time.monotonic()
            if now > end or (not order and not busy):
                raise ConnectionError("no machine answers")
            if order and min((now - self.owes.get(m, now) for m in busy), default=late) >= late:
                m = order.pop(0)
                try:
                    self._connect(m).sendall(b"".join(frames[x] for x in wait))
                    self.owes[m] = now
                    self._ping(m)
                    busy[m] = now + late
                except OSError:
                    self._drop(m)
                continue
            for m in [m for m, t in busy.items() if t <= now]:
                # soon at first: a server may be lost after it has answered one, and most searches take a few ms
                busy[m] = now + min(again, max(late, now - begin))
                try:
                    self._ping(m)
                except OSError:
                    self._drop(m)
                    del busy[m]
            times = [end, *busy.values()]
            if order and busy.keys() <= self.owes.keys():
                times.append(max(self.owes[m] for m in busy) + late)
            socks = {self.open[m][0]: m for m in busy}
            for s in select.select(list(socks), [], [], max(0, min(times) - now))[0]:
                m = socks[s]
                got = self._heard(m)
                if got is None:
                    del busy[m]
                for f in got or ():
                    if f[0] != 2:  # a PONG
                        continue
                    h = ANSWER.unpack_from(f)
                    if h[1] in wait:  # else the late answer of an old query
                        out[wait.pop(h[1])] = self._read(h, f)
        return out

    def _read(self, h, f):
        p = ANSWER.size
        missing = {i: WHY[w] for i, w in GONE.iter_unpack(f[p : p + GONE.size * h[9]])}
        p += GONE.size * h[9]
        hits = list(HIT.iter_unpack(f[p : p + HIT.size * h[10]]))
        p += HIT.size * h[10]
        groups = {}
        for _ in range(h[11]):
            n, c = struct.unpack_from("<IQ", f, p)
            v = f[p + 12 : p + 12 + n]
            groups[int(v[1:]) if v[:1] == b"i" else v[1:].decode()] = c
            p += 12 + n
        return h, missing, hits, groups, f[p : p + h[12]].decode()

    def _route(self, q, every):
        """the pieces that can hold a match, at least one, and for the best k the highest score that each can give"""
        left, most, _ = self.catalog.route(**q)
        pieces, high = self.piece[left], None
        if q.get("rank") and not every and len(left):
            high = np.zeros(self.pieces, "u8")
            np.maximum.at(high, pieces, most)
        pieces = np.unique(pieces)
        return pieces.tolist() or [self.pieces - 1], None if high is None else high[pieces]

    def many(self, queries):
        """raw() for a list of queries, dicts of its arguments"""
        asks = []
        for q in queries:
            q = dict(q)
            k, pieces, high = q.pop("limit", 10), q.pop("pieces", None), None
            all = bool(q.get("count") or q.get("by"))  # every event counts
            if pieces is None and self.catalog:
                pieces, high = self._route(q, all or not k)
            ranked = q.get("rank") and k
            every = bool(all or ranked or not k)
            asks.append(("raw", q, k, every, 0 if every and not ranked else self.wave, pieces, high))
        got = self._ask(asks)
        # "no field" is an error only when no piece at all has it
        again = [i for i, x in enumerate(got) if x[0][8] and x[4] and queries[i].get("pieces") is None]
        if self.catalog and again:
            for i, x in zip(again, self._ask([(*asks[i][:5], None, None) for i in again])):
                got[i] = x
        out = []
        for q, ask, (h, missing, hits, groups, error) in zip(queries, asks, got):
            if error:
                raise RuntimeError(error)
            # without count the newest pieces can be enough: their number of matches is not that of all
            whole = (
                q.get("count") or q.get("by") or h[4] + len(missing) >= (self.pieces if ask[5] is None else len(ask[5]))
            )
            r = {
                "scores": [s for s, _, _ in hits] if q.get("rank") else [],
                "events": h[2] if whole else -1,
                "top": [self.base[p] + d for _, p, d in hits],
                "regex_gave_up": h[3],
                "missing": missing,
                "asked": h[4],
                "messages": h[5],
            }
            if q.get("by"):
                r["groups"] = groups
            how = h[7]
            if q.get("regex") is not None and not how and not h[4]:  # no piece has read it
                x = q["regex"]
                x = x.decode("utf-8", "surrogateescape") if isinstance(x, (bytes, bytearray)) else x
                how = {"text": 1, "grep": 2}.get(read_as(x)[1], 0)
            if how & 1:
                r["regex_as_text"] = True
            if how & 2:
                r["regex_as_grep"] = GREP
            out.append(r)
        return out

    def raw(self, text=(), **q):
        """Search.raw over all segments, or `pieces`: the numbers of those that can hold a match, when that is known.
        "missing": the pieces that could still change this answer but gave none, with the reason (WHY); empty: it is
        exact. "events": -1 when they were not counted. The first two reasons and "no reply" mean that a server may be lost, the others that it is up"""
        return self.many([dict(q, text=text)])[0]

    def rank_raw(self, words, limit=10, pieces=None, **q):
        """Search.rank_raw: first the number of events with each word, then the best events by these"""
        q["words"] = words = list(words)
        ((_, gone, _, df, error),) = self._ask([("df", q, 0, 1, 0, pieces, None)])
        if error:
            raise RuntimeError(error)
        n = df.get("n", 0)
        df = [float(df.get(i, 0)) for i in range(len(words))]
        idf = [math.log(1 + (n - x + 0.5) / (x + 0.5)) for x in df]
        words = "words", dict(q, idf=idf), limit, 1, 0, pieces, None
        ((_, missing, hits, _, error),) = self._ask([words])
        if error:
            raise RuntimeError(error)
        return {"top": [self.base[p] + d for _, p, d in hits], "scores": [unbits(s) for s, _, _ in hits], "idf": idf,
                "df": df, "n": n, "missing": gone | missing}  # fmt: skip


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), *map(int, sys.argv[3:4]))
