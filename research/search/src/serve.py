"""One search over the segments of many machines (how it works: ilogs_search/serve.hpp).

    python serve.py PLAN.json 3                  # on machine 3: loads its pieces and answers until it is ended
    c = Cluster("PLAN.json")                     # anywhere
    c.raw("connection refused")                  # the answer of Search.raw for all segments, or the error Missing if
                                                 # some that could change it gave none on any of their machines
    c.raw("refused", allow_missing=True)         # then that of the others, "missing": {piece: reason} and
                                                 # "missing_events": how many events those hold
    c.rank_raw(["flaky", "database", "tests"])   # as Search.rank_raw
    c.many([dict(text="a"), dict(text="b", count=True)])     # raw() for many queries at once

PLAN.json: {"token": a file with a secret that only the user can read, "machines": [[IPv4 address, port], ..]
(ports below 32768: the system gives higher ones to other connections, and then a server cannot start),
"pieces": [{"index": folder, "new_dir": folder of added segments or null, "events": their number, "state": a mark
(with_states), "on": [machines]}, ..], "ram": false if the files stay on the disks, "check_days": 30} with the oldest piece
first. with_routes(plan, folder) adds the bits that say which pieces a query has to ask. The number of an event is the one
that a Search over all segments gives it.

Each server reads all its files once in so many days and compares them with their checksums. A piece whose files are
damaged, or cannot be opened, is not searched on that machine any more: the other machines that have it are asked, and
stderr says what is wrong. When its files are replaced by whole ones (new files under the same names, not written into the
old ones) the server compares and opens them within a short time.

A plan stands for one state of the pieces: with_states(plan) writes it down, and with_routes() and with_ranks() check it.
After add() or merge() in one of their folders make a new plan and start the servers again with it, one after the other. A
server does not serve a piece whose segments are not those of its plan ("changed since the plan was made"), and servers
and askers with different plans do not answer each other. Deletions do not count for this, as the numbers of events stay
valid: a server leaves out the events that were deleted when it was started, so until all servers have been started again
an answer can still show an event that was deleted since (len(Search(..).dead) is the number of deletions it knows)."""

import bisect, copy, ctypes, errno, gc, hashlib, itertools, json, math, os, random, select, signal, socket, struct, subprocess
import sys, threading, time, traceback, warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from rxparse import GREP, read_as
from search import GROUPS, Catalog, Search, _module, merge_ranks, merge_routes

ASK = struct.Struct("<BQBBHHIIQIIIB")  # AskHead and AnswerHead of serve.hpp
ANSWER = struct.Struct("<BQqQIIIBBIIIIB")
GONE, HIT = struct.Struct("<IB"), struct.Struct("<QIQ")
WHY = [
    "",
    "its files are damaged or missing",
    "no connection",
    "its process has ended",
    f"no reply in {_module().LOST_SECONDS:g} s",
    "not done in time",
    "loading",
    "changed since the plan was made",
]
AGAIN = 0.6  # seconds until a search is tried once more: servers try to connect again after 0.5 (closed in serve.hpp)
LOOK = 5  # seconds between two looks whether damaged files have been repaired
REPAIRED = 500e6  # bytes per second to compare those
DAMAGED, LATER = 1, 9  # as Why of ilogs_search/workers.hpp
ANY, SOLO, LOW = range(3)  # kinds of workers, as in ilogs_search/board.hpp
LOADING = 16  # pieces that a server loads at the same time
SIGNALS = signal.SIGCHLD, signal.SIGUSR1  # to a _Nursery: a worker has ended; files are whole again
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


def _folders(S):
    """the folders of a piece that has been opened, each with a / at the end, also as the system calls them"""
    v = [*S.ix.dirs, S.new_dir]
    return {x.rstrip("/") + "/" for x in v + [os.path.realpath(x) for x in v]}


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
        self.ranks, self.without = ranks, None
        if ranks and len(self.units) == 1:
            self.without = self.units[0].S.ix
            try:
                self.units[0].S.ix = self.without.with_ranks([ranks])
            except RuntimeError as e:  # it only saves time
                print(f"ilogs: {ranks} is not used: {e}", file=sys.stderr, flush=True)
        self.searches = searches
        self.folders = [(f, i) for i, S in searches.items() for f in _folders(S)]
        self.units.reverse()  # the newest first
        self.unit = {i: (u, j) for u in self.units for j, i in enumerate(u.pieces)}

    def without_damaged(self, board, but=()):
        """the same without the pieces that are damaged now, `but` these, or itself"""
        left = {i: S for i, S in self.searches.items() if not board.is_damaged(i) or i in but}
        return self if len(left) == len(self.searches) else _Pieces(left)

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

    def damaged(self, error):
        """the pieces of a damaged file, from what a search said when it read it; None: that was not the reason"""
        if " is damaged: " not in error:
            return None
        if self.without and error.startswith(self.ranks + " is damaged: "):
            self.units[0].S.ix, self.without = self.without, None  # go on without it
            return set()
        return {i for f, i in self.folders if error.startswith(f)} or None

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
        self.later, self.damaged, self.asked, self.gave_up, self.read_as = [], [], 0, 0, 0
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
        o = [b"", b"".join([GONE.pack(i, LATER) for i in self.later] + [GONE.pack(i, DAMAGED) for i in self.damaged])]
        o += [HIT.pack(*x) for x in self.top]
        for v, n in self.groups.items():
            v = b"i%d" % v if isinstance(v, int) else b"s" + v.encode()
            o.append(struct.pack("<IQ", len(v), n) + v)
        o[0] = ANSWER.pack(2, id, self.events, self.gave_up, self.asked, 0, 0, self.read_as, self.none,
                           len(self.later) + len(self.damaged), len(self.top), len(self.groups),
                           len(self.error), 0)  # fmt: skip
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


def _work(board, end, age, kind, workers, P, back):
    """a process of workers, one thread for each of `workers` (number, CPU): they do what is on the board until the socket
    `end` is closed. python/work.hpp does most of it. back: pieces that are whole again, though the board does not say
    so yet"""
    work, lock = _module().Work(), threading.Lock()
    work.folders = known = P.folders

    def use(pieces):
        nonlocal P
        P, x = pieces, _module().Held()
        for u in P.units:
            x.add(u.S.ix, u.pieces, u.first, u.base, [] if u.single else u.of)
        work.set(x)

    use(P)

    def leave_out(bad=()):
        nonlocal back
        with lock:
            back = {i for i in back if board.is_damaged(i) and i not in bad}
            if (x := P.without_damaged(board, back)) is not P:
                use(x)

    def answer(f):
        if f is None:
            return leave_out()
        _, id, every, _, _, slice, k, _, least, lo, hi, listed, _ = ASK.unpack_from(f)
        for tries in itertools.count():
            now, a = P, _Answer(k)
            try:
                p = struct.unpack_from(f"<{listed}I", f, ASK.size) if listed else range(lo, hi)
                a.damaged = [i for i in p if i not in now.unit]
                if a.damaged:
                    # nothing is known of the others yet: the server gives them out again
                    a.later, a.none = [i for i in p if i in now.unit], True
                    return a.pack(id)
                op, q = json.loads(f[ASK.size + 4 * listed :])
                a = now.search(op, q, k, least, every, slice * 1e-4, now.places(lo, hi, p if listed else None))
            except Exception as e:
                with lock:
                    bad = now.damaged(str(e))
                if bad == set() or (bad and bad & now.unit.keys()):  # once more without these files
                    if any([board.damaged(i, age) for i in bad]) or not bad:
                        print(f"ilogs: {e}", file=sys.stderr, flush=True)
                    leave_out(bad)
                    continue
                gone = [f for f, i in known if i not in now.unit]
                if " is damaged: " in str(e) and tries < 9 and any(map(str(e).startswith, gone)):
                    continue  # a page that an earlier search of this thread read, of a piece that is left out by now
                a.error = str(e).encode() or b"error"
            return a.pack(id)

    work.serve(board, end, age, kind, workers, answer)


def _state(S):
    """a mark of the segments of a Search, the same for copies in other folders: the checksums (sums.bin) of the text and
    the metadata of each"""
    marks = S.ix.copy_marks
    if not all(marks):
        raise ValueError(f"{S.ix.dirs[marks.index('')]} has no checksums (sums.bin): ilogs_check write adds them")
    return hashlib.sha256("\n".join(marks).encode()).hexdigest()[:32]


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

    def __init__(self, control, workers, each, cpus, low, board):
        """each: threads of a process; cpus: one for each worker, or none; low: more workers, with a low priority"""
        self.control, self.workers, self.each = control, workers, each
        self.cpus, self.low, self.board = cpus, low, board
        self.open, self.pids, self.age, self.made = {}, {}, 0, 0
        self.checker, self.parent = None, os.getppid()
        self.back = set()  # pieces that were damaged and are whole again, until the server knows it
        signal.pthread_sigmask(signal.SIG_BLOCK, SIGNALS)  # reap() waits for them

    def tell(self, kind, *numbers, fds=()):
        m = struct.pack(f"<{len(numbers) + 1}I", ord(kind), *numbers)
        socket.send_fds(self.control, [m], fds) if fds else self.control.send(m)

    def load(self, plan, me, ram):
        """opens the pieces, many at a time. The first ones are searched while the others are opened"""
        self.plan, self.ram, self.ranks = plan, ram, plan["ranks"][me] if plan.get("ranks") else None
        self.mine = [i for i, p in enumerate(plan["pieces"]) if me in p["on"]]
        n, left = LOADING, self.mine
        while left:
            now, left = left[-n:], left[:-n]  # the newest first
            n *= 4
            got = self.opened(now)
            for i in set(now) - got.keys():  # changed ones too: they are looked at again when somebody repairs them
                self.board.damaged(i)
            self.open |= got
            if self.open:
                # the file has the words of all pieces, so it is of use once they are all open
                self.begin(None if left else self.ranks)
            self.reap(once=True)

    def opened(self, which):
        """{number: Search} of these pieces, without those that cannot be opened or are not as in the plan"""
        changed = set()

        def one(i):
            p = self.plan["pieces"][i]
            try:
                # one thread, from a disk too: several cost CPU, and turn some regular expressions to a much slower way
                S = Search(p["index"], ram=self.ram, threads=1, new_dir=p.get("new_dir"))
                if not all(S.ix.contents):
                    raise ValueError(f"{p['index']}: a segment has no checksums (sums.bin), so damage would go unseen")
                if why := _differs(p, S):  # the numbers of all events would be wrong
                    changed.add(i)
                    raise ValueError(f"{p['index']} changed since the plan was made: {why}")
                return i, S
            except Exception as e:
                print(f"ilogs: piece {i} is not searched on this machine: {e}", file=sys.stderr, flush=True)
                return i, None

        with ThreadPoolExecutor(LOADING) as pool:  # they have ended when workers are made
            got = {i: S for i, S in pool.map(one, which) if S is not None}
        if changed:
            self.tell("C", *changed)
        return got

    def begin(self, ranks=None):
        """workers for all pieces that are open now, in place of those before them"""
        self.pieces = _Pieces(self.open, ranks).without_damaged(self.board, self.back)
        gc.collect()
        gc.freeze()  # or the first collection of a worker would copy the memory that it shares
        self.age += 1
        self.tell("L", self.age, *self.pieces.searches)
        for i in range(0, self.workers, self.each):
            self.make(range(i, min(i + self.each, self.workers)))
        self.make(range(1), SOLO)
        if self.low:  # a process of their own: one that has to wait must not hold the lock of Python for others
            self.make(range(self.low), LOW)

    def check(self, days, ram):
        """a process that compares the files with their checksums all the time"""
        single = lambda S: [f for v in S.groups.values() for f, _ in v] + [S.table] * bool(S.table)
        paths = {i: S.ix.dirs + [f for f in single(S) if os.path.dirname(f) not in S.ix.dirs]
                 for i, S in self.open.items()}  # fmt: skip
        shut = {i: self.plan["pieces"][i].get("new_dir") for i in self.mine if i not in paths}  # those not open
        paths |= {i: [self.plan["pieces"][i]["index"]] for i in shut}
        states = {i: (os.path.join(S.new_dir, "state.json"), S.known) for i, S in self.open.items()}
        again = self.checker is not None
        if not again:
            self.whole, self.tell_whole = os.pipe()
            os.set_blocking(self.whole, False)
        me = os.getpid()
        self.days, self.checker = days, os.fork() if paths else 0
        if paths and not self.checker:
            try:
                signal.pthread_sigmask(signal.SIG_UNBLOCK, SIGNALS)
                _low_priority(me)
                time.sleep(again * LOOK)  # if it ends of an error each time
                _keep_checking(self.board, list(paths.items()), states, shut, days, ram, self.tell_whole)
            except BaseException:
                traceback.print_exc()
            finally:
                os._exit(0)

    def make(self, which, kind=ANY):
        """a process with these of the workers"""
        ids = range(self.made, self.made + len(which))
        self.made = ids[-1] + 1
        a, b = socket.socketpair()
        self.back = {i for i in self.back if self.board.is_damaged(i)}
        self.pieces = self.pieces.without_damaged(self.board, self.back)
        if not (pid := os.fork()):
            try:
                signal.pthread_sigmask(signal.SIG_UNBLOCK, SIGNALS)
                a.close()
                self.control.close()
                if kind == LOW:
                    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
                cpus = [self.cpus[i] for i in which] if self.cpus and kind == ANY else [-1] * len(ids)
                _work(self.board, b.fileno(), self.age, kind, list(zip(ids, cpus)), self.pieces, self.back)
            finally:
                os._exit(0)
        b.close()
        self.pids[pid] = self.age, which, kind
        self.tell("W", self.age, kind, *ids, fds=[a.fileno()])
        a.close()

    def reap(self, once=False):
        """makes new workers for those that have ended, and others when files are whole again, until the server ends"""
        while True:
            while (self.pids or self.checker) and (pid := os.waitpid(-1, os.WNOHANG)[0]):
                if pid == self.checker:
                    self.check(self.days, self.ram)
                if pid not in self.pids:
                    continue
                age, which, kind = self.pids.pop(pid)
                if age == self.age:  # else others with more pieces have taken its place
                    if not once:
                        time.sleep(0.001)  # at most so many a second, if each ends at once
                    self.make(which, kind)
            if once:
                return
            x = signal.sigtimedwait(SIGNALS, LOOK)
            if x is None and os.getppid() != self.parent:  # with workers their end says so, but it may have none
                return
            if x and x.si_signo == signal.SIGUSR1:
                try:
                    x = os.read(self.whole, 1 << 16)
                except BlockingIOError:  # an earlier read had its number too
                    continue
                got = self.opened(sorted(set(struct.unpack(f"<{len(x) // 4}I", x))))
                if got:
                    print(f"ilogs: these pieces are whole again: {sorted(got)}", file=sys.stderr, flush=True)
                    self.back |= got.keys()
                    self.open |= got
                    self.begin()


def _low_priority(parent):
    """for a process beside the searches: it gets the CPU and the disk when nobody else wants them, and ends with
    `parent`, which made it"""
    libc = ctypes.CDLL(None)
    libc.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    if os.getppid() != parent:  # it had ended before that
        os._exit(1)
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    libc.syscall(251, 1, 0, 3 << 13)  # ioprio_set, x86-64: this process, idle


def _keep_checking(board, pieces, states, shut, days, ram, whole):
    """Reads all files of the pieces [(number, segments and single files)] once in so many days, again and again, at an
    even rate, and puts on the board which are damaged. ram: as programs get them, so also what the system holds in
    memory; else from the disk. When somebody has repaired the files of a damaged piece it is compared soon, and if it
    is whole its number goes to the pipe `whole`, with a signal to the parent. states: {number: (state.json, what it said
    when the piece was opened)}: a merge in another process deletes the segments that it has replaced. They are not
    damaged: the workers have them open and go on with them until the server is started again. shut: {number: folder of
    added segments, or None} of the pieces that could not be opened. It does not return"""

    def files(paths):
        """every file, also those of the segments in a folder: a segment that was copied again, with its times, can look
        like the one before as long as only its folder is looked at"""
        for p in paths:
            v = [d + "/" + f for d, _, x in os.walk(p, followlinks=True) for f in x] if os.path.isdir(p) else [p]
            for f in v:
                try:
                    yield f, os.stat(f)
                except OSError:
                    pass

    def added(i):
        """what state.json names of a piece that could not be opened"""
        try:
            with open(os.path.join(shut[i], "state.json"), "rb") as f:
                x = json.loads(f.read())
            return [f for k in ("segments", *GROUPS) for f, _ in x.get(k, [])] + [x["table"]] * bool(x.get("table"))
        except (KeyError, TypeError, OSError, ValueError):  # opening it says what is wrong
            return []

    def merged(i):
        """takes the files out of the list that the state named and does not name any more; were there any?"""
        try:
            path, then = states[i]
            with open(path, "rb") as f:
                now = f.read()
            named = lambda x: {f for k in ("segments", *GROUPS) for f, _ in x.get(k, [])} | {x.get("table")}
            gone = set() if now == then else named(json.loads(then or b"{}")) - named(json.loads(now))
        except (KeyError, OSError, ValueError):
            return False
        n = len(pieces[i])
        pieces[i] = [p for p in pieces[i] if p not in gone]
        return len(pieces[i]) < n

    def compare(i, rate):
        merged(i)
        how = [*(["used"] if ram else []), "at", str(rate / 1e6)]
        x = subprocess.run([program, *how, *pieces[i], *added(i), "1"], text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           preexec_fn=lambda: _low_priority(me))  # fmt: skip
        if x.returncode == 1 and merged(i):  # meanwhile
            return compare(i, rate)
        if x.returncode == 1 and board.damaged(i):
            print(f"ilogs: the check of piece {i}:\n{x.stdout}", end="", file=sys.stderr, flush=True)
        return x.returncode in (0, 2)

    me, parent, pieces = os.getpid(), os.getppid(), dict(pieces)
    bytes = {i: sum(s.st_size for _, s in files(v)) for i, v in pieces.items()}
    rate = max(sum(bytes.values()) / (days * 86400), 1)
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ilogs_search")
    program = os.path.join(here, os.environ.get("ILOGS_BIN", "build"), "ilogs_check")
    seen, tried = {}, {}  # the files of damaged pieces at the last look, and when they were compared

    def look():
        for i in filter(board.is_damaged, pieces):
            v = pieces[i] + ([shut[i]] if shut.get(i) else [])
            now = sorted((f, s.st_ino, s.st_size, s.st_mtime_ns) for f, s in files(v))
            if seen.get(i) == now != tried.get(i):  # new ones, or the first look, and nobody writes them any more
                tried[i] = now
                if compare(i, REPAIRED):
                    os.write(whole, struct.pack("<I", i))
                    os.kill(parent, signal.SIGUSR1)
            seen[i] = now
        for i in [i for i in tried if not board.is_damaged(i)]:
            del tried[i], seen[i]

    order = list(pieces)
    n = random.randrange(len(order))  # a server that often starts checks all of them too
    for i in itertools.cycle(order[n:] + order[:n]):
        end = time.monotonic() + bytes[i] / rate
        x = None if board.is_damaged(i) else threading.Thread(target=compare, args=(i, rate))
        if x:
            x.start()
        while (x and x.is_alive()) or time.monotonic() < end:
            time.sleep(min(LOOK, max(0.001, end - time.monotonic())) if not x or not x.is_alive() else 0.1)
            if time.monotonic() > look.__dict__.get("last", 0) + LOOK:
                look.last = time.monotonic()
                look()


def _cores_first(cpus):
    """these CPUs, one of each core before the second one of any: two that share a core slow each other
    down"""
    before, seen = {}, {}
    for c in cpus:
        try:
            core = open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read()
        except OSError:
            core = c
        before[c] = seen[core] = seen.get(core, -1) + 1
    return sorted(cpus, key=before.get)


def _listen(at, patience=120):
    """the socket of a server. at: [address, port]. When the port is taken it tries again for `patience` seconds"""
    begin, told = time.monotonic(), False
    while True:
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(tuple(at))
            s.listen(4096)
            return s
        except OSError as e:
            s.close()
            if e.errno != errno.EADDRINUSE:
                raise
            if time.monotonic() > begin + patience:
                raise OSError(
                    errno.EADDRINUSE,
                    f"port {at[1]} of {at[0]} is still taken after {patience:g} s. `ss -tanp` shows by whom: another "
                    "server, or a connection that got this port as its own. The system gives those the ports of "
                    "/proc/sys/net/ipv4/ip_local_port_range: take one outside of it, below 32768 on most machines",
                ) from None
            if not told:
                told = True
                said = f"ilogs: port {at[1]} of {at[0]} is taken, trying again for {patience:g} s"
                print(said, file=sys.stderr, flush=True)
        time.sleep(0.25)


def _dial(at, seconds):
    """a connection to a server"""
    s = socket.socket()
    try:
        # so that this connection never keeps a server from a port, not even in the minute after its end
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.settimeout(seconds)
        s.connect(tuple(at))
        if s.getsockname() == s.getpeername():  # nobody listens there, and the system gave this socket that very port
            raise ConnectionRefusedError(errno.ECONNREFUSED, "connected to itself")
        return s
    except BaseException:
        s.close()
        raise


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
    threads = min(threads or max(1, len(cpus) // 6), 64)  # board.hpp has slots for so many
    first = me * threads % len(cpus)  # other CPUs for each server, where several are on one machine
    cpus = cpus[first:] + cpus[:first]
    ours, theirs = (cpus[:threads], cpus[threads:]) if len(cpus) >= 2 * threads + 2 else (cpus, cpus)
    workers = workers or (len(theirs) if ram else 4 * len(theirs))
    listening = listening or _listen(plan["machines"][me])
    board = _module().Board(threads)
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    if not os.fork():
        try:
            listening.close()
            a.close()
            os.sched_setaffinity(0, theirs)
            each, cpus = 8 if ram else 32, theirs if ram and workers <= len(theirs) else None
            if cpus:  # the first worker of each process, then the second of each: Board::wake takes them so
                order = sorted(range(workers), key=lambda i: (i % each, i))
                cpus = [c for _, c in sorted(zip(order, _cores_first(cpus)))]
            low = (workers + 7) // 8 if cpus else 0  # as many as long searches must leave (SPARED of board.hpp)
            nursery = _Nursery(b, workers, each, cpus, low, board)
            nursery.load(plan, me, ram)
            nursery.check(plan.get("check_days", 30), ram)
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
                    threads, min(len(theirs), workers), board)  # fmt: skip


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


class Missing(RuntimeError):
    """No machine gave an answer for some pieces that could change this one. pieces: {number: reason}, events: how many
    these hold"""

    def __init__(self, pieces, events, all, folders):
        self.pieces, self.events = pieces, events
        some = ", ".join(f"{i} ({folders[i]}): {w}" for i, w in list(pieces.items())[:5])
        super().__init__(f"{len(pieces)} of {len(folders)} pieces gave no answer. They hold {events} of {all} events. "
                         f"With allow_missing=True the others answer. Missing: {some}{', ..' * (len(pieces) > 5)}")  # fmt: skip


class Cluster:
    """For one thread. seconds: the most that a query may take; what is not there by then is missing"""

    def __init__(self, plan, seconds=5.0, fan=16, wave=1):
        plan = json.load(open(plan)) if isinstance(plan, str) else plan
        _warn(plan)
        self.machines, self.pieces, self.token = plan["machines"], len(plan["pieces"]), _token(plan)
        self.base = list(itertools.accumulate((p["events"] for p in plan["pieces"]), initial=0))
        self.folders = [p["index"] for p in plan["pieces"]]
        self.seconds, self.fan, self.wave = seconds, fan, wave
        self.catalog = None
        if plan.get("routes"):
            try:
                self.catalog = Catalog(plan["routes"])
            except RuntimeError as e:  # it only saves time: without it all pieces are asked
                print(f"ilogs: every search asks all segments: {e}", file=sys.stderr, flush=True)
        self.piece = np.repeat(np.arange(self.pieces), [p.get("segments", 1) for p in plan["pieces"]])  # of a segment
        self.open, self.bad, self.id = {}, {}, 0  # machine: (socket, buffer); machine: not before this time
        self.owes = {}  # machine: since when it has not answered a PING, nor anything else
        self.slow = {}  # machine: until then others are asked first, as one of them was faster
        # 95% of the PONGs came within `usual` seconds. A machine that takes longer, and more than 1 ms, gets a rival,
        # but only one in 20 of all requests, so that these do not add up when all have much to do. Not one whose answer
        # takes long: that is the search, and the other machine would do all of it again
        self.usual, self.rivals = 1e-3, 1.0
        self.again = 0  # searches that were asked once more as pieces were missing

    def _connect(self, m):
        if m not in self.open:
            s = _dial(self.machines[m], 0.5)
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
        the silent one last. A machine that takes longer for that than usual gets a rival too, and is asked later than
        others for a while. The answers as (head, missing, hits, {value: number})"""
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
        rank = lambda m: (self.bad.get(m, 0) > now, m in self.owes, self.slow.get(m, 0) > now, random.random())
        order = sorted(range(len(self.machines)), key=rank)
        end, busy = now + self.seconds + 1, {}  # machines that were asked: when they get the next PING
        begin = now
        self.rivals = min(self.rivals + 0.05, 5)
        while wait:
            now = time.monotonic()
            if now > end or (not order and not busy):
                raise ConnectionError("no machine answers")
            silent = min((now - self.owes.get(m, now) for m in busy), default=late)
            hurry = self.rivals >= 1 and len(busy) == 1
            if order and silent >= (self.usual if hurry else late):
                self.rivals -= silent < late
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
                times.append(max(self.owes[m] for m in busy) + (self.usual if hurry else late))
            socks = {self.open[m][0]: m for m in busy}
            for s in select.select(list(socks), [], [], max(0, min(times) - now))[0]:
                m = socks[s]
                since = self.owes.get(m)
                got = self._heard(m)
                if got is None:
                    del busy[m]
                elif since is not None:
                    step = 0.05 * self.usual * (0.95 if time.monotonic() - since > self.usual else -0.05)
                    self.usual = min(max(self.usual + step, 1e-3), late)
                for f in got or ():
                    if f[0] != 2:  # a PONG
                        continue
                    h = ANSWER.unpack_from(f)
                    if h[1] in wait:  # else the late answer of an old query
                        out[wait.pop(h[1])] = self._read(h, f)
                        first = m
        for m in busy.keys() - {first} if asks else ():  # it was too late: it need not go on
            self.slow[m] = now + 10
            try:
                self.open[m][0].sendall(b"".join(b"\x09\0\0\0\3" + x.to_bytes(8, "little") for x in frames))
            except OSError:
                self._drop(m)
        return out

    def _ask_sure(self, asks, allow):
        """_ask(), and once more what would be an error as pieces are missing, if half of the time is left: a server
        that has just been started, or that stood still, is asked again by the others after half a second. allow: of each"""
        begin = time.monotonic()
        got = self._ask(asks)
        again = [i for i, x in enumerate(got) if x[1] and not allow[i]]
        if again and time.monotonic() + AGAIN < begin + self.seconds / 2:
            time.sleep(AGAIN)
            self.again += len(again)
            for i, x in zip(again, self._ask([asks[i] for i in again])):
                got[i] = x
        return got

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
        left, most, _ = self.catalog.route(**{"typed": False, **q})  # as Search.raw
        pieces, high = self.piece[left], None
        if q.get("rank") and not every and len(left):
            high = np.zeros(self.pieces, "u8")
            np.maximum.at(high, pieces, most)
        pieces = np.unique(pieces)
        return pieces.tolist() or [self.pieces - 1], None if high is None else high[pieces]

    def _missing(self, pieces, allowed):
        """how many events they hold; an error, unless the caller allows them to be missing"""
        n = sum(self.base[i + 1] - self.base[i] for i in pieces)
        if pieces and not allowed:
            raise Missing(pieces, n, self.base[-1], self.folders)
        return n

    def many(self, queries):
        """raw() for a list of queries, dicts of its arguments"""
        asks, allow = [], []
        for q in queries:
            q = dict(q)
            allow.append(q.pop("allow_missing", False))
            k, pieces, high = q.pop("limit", 10), q.pop("pieces", None), None
            all = bool(q.get("count") or q.get("by"))  # every event counts
            if pieces is None and self.catalog:
                pieces, high = self._route(q, all or not k)
            ranked = q.get("rank") and k
            every = bool(all or ranked or not k)
            asks.append(("raw", q, k, every, 0 if every and not ranked else self.wave, pieces, high))
        got = self._ask_sure(asks, allow)
        # "no field" is an error only when no piece at all has it
        again = [i for i, x in enumerate(got) if x[0][8] and x[4] and queries[i].get("pieces") is None]
        if self.catalog and again:
            more = self._ask_sure([(*asks[i][:5], None, None) for i in again], [allow[i] for i in again])
            for i, x in zip(again, more):
                got[i] = x
        out = []
        for q, ask, allowed, (h, missing, hits, groups, error) in zip(queries, asks, allow, got):
            if error:
                raise RuntimeError(error)
            missing_events = self._missing(missing, allowed)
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
                "missing_events": missing_events,
                "asked": h[4],
                "messages": h[5],
                "rivals": h[6],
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
        """Search.raw over all segments, or `pieces`: the numbers of those that can hold a match, when that is known. The
        answer is exact; "events" is -1 when they were not counted. When pieces that could change it gave none, the error
        Missing says which and why (WHY). Only with allow_missing=True is there an answer of the others then: "missing"
        has these pieces with the reasons, and "missing_events" how many events they hold; empty and 0: it is exact"""
        return self.many([dict(q, text=text)])[0]

    def rank_raw(self, words, limit=10, pieces=None, allow_missing=False, **q):
        """Search.rank_raw: first the number of events with each word, then the best events by these. allow_missing: as
        in raw()"""
        q["words"] = words = list(words)
        ((_, gone, _, df, error),) = self._ask_sure([("df", q, 0, 1, 0, pieces, None)], [allow_missing])
        if error:
            raise RuntimeError(error)
        self._missing(gone, allow_missing)
        n = df.get("n", 0)
        df = [float(df.get(i, 0)) for i in range(len(words))]
        idf = [math.log(1 + (n - x + 0.5) / (x + 0.5)) for x in df]
        words = "words", dict(q, idf=idf), limit, 1, 0, pieces, None
        ((_, missing, hits, _, error),) = self._ask_sure([words], [allow_missing])
        if error:
            raise RuntimeError(error)
        gone |= missing
        return {"top": [self.base[p] + d for _, p, d in hits], "scores": [unbits(s) for s, _, _ in hits], "idf": idf,
                "df": df, "n": n, "missing": gone, "missing_events": self._missing(gone, allow_missing)}  # fmt: skip


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), *map(int, sys.argv[3:4]))
