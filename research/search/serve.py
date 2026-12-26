"""One search over the segments of many machines (how it works: ilogs_search/serve.hpp).

    python serve.py PLAN.json 3                  # on machine 3: loads its pieces and answers until it is ended
    c = Cluster("PLAN.json")                     # anywhere
    c.raw("connection refused")                  # the answer of Search.raw for all segments, and
                                                 # "missing": {piece: reason} for those without an answer
    c.rank_raw(["flaky", "database", "tests"])   # as Search.rank_raw
    c.many([dict(text="a"), dict(text="b", count=True)])     # raw() for many queries at once

PLAN.json: {"token": a file with a secret that only the user can read, "machines": [[IPv4 address, port], ..],
"pieces": [{"index": folder, "new_dir": folder of added segments or null, "events": their number, "on": [machines]}, ..],
"ram": false if the files stay on the disks} with the oldest piece first. with_routes(plan, folder) adds the bits that
say which pieces a query has to ask. The number of an event is the one that a Search over all segments gives it."""

import itertools, json, math, os, random, select, socket, struct, sys, time, traceback

import numpy as np

from search import Catalog, Search, _module, merge_routes

ASK = struct.Struct("<BQBBHHIIQIIIB")  # AskHead and AnswerHead of serve.hpp
ANSWER = struct.Struct("<BQqQIIIBBIIII")
GONE, HIT = struct.Struct("<IB"), struct.Struct("<QIQ")
WHY = [
    "",
    "no connection",
    "its process has ended",
    f"no reply in {_module().LOST_SECONDS:g} s",
    "not done in time",
    "loading",
]
LOADING = 8  # pieces that a server loads at the same time
enc = lambda x: x.decode("utf-8", "surrogateescape") if isinstance(x, bytes) else x  # JSON has no bytes
dec = lambda x: x.encode("utf-8", "surrogateescape") if isinstance(x, str) else x
bits = lambda x: struct.unpack("<Q", struct.pack("<d", x))[0]  # floats from 0 on keep their order as whole numbers
unbits = lambda x: struct.unpack("<d", struct.pack("<Q", x))[0]


def _each(f, x):
    return [f(y) for y in x] if isinstance(x, (list, tuple)) else f(x)


def _search(S, op, q, k, least):
    """(events, gave up, searched as plain text, [(score, event)], {value: number}) of one piece"""
    for a in ("text", "any", "none", "regex", "fuzzy", "words"):
        if a in q:
            q[a] = _each(dec, q[a])
    if op == "df":
        r = S.rank_raw(limit=0, **q)
        return 0, 0, 0, [], {**{i: int(n) for i, n in enumerate(r["df"])}, "n": r["n"]}
    if op == "words":
        r = S.rank_raw(limit=k, floor=unbits(least - 1) if least else -1, **q)
        return -1, 0, 0, [(bits(s), d) for s, d in zip(r["scores"], r["top"])], {}
    r = S.raw(limit=k, least=least, **q)
    top = list(zip(r["scores"] or [0] * len(r["top"]), r["top"]))
    return r["events"], r["regex_gave_up"], bool(r.get("regex_as_text")), top, r.get("groups", {})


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


def _work(sock, S):
    buf = bytearray()
    sock.sendall(b"\1\0\0\0\7")  # READY
    while (all := _frames(sock, buf)) is not None:
        for f in all:
            _, id, _, _, _, _, k, _, least, piece, _, listed, _ = ASK.unpack_from(f)
            events = gave = text = none = 0
            top, groups, error = [], {}, b""
            try:
                op, q = json.loads(f[ASK.size + 4 * listed :])
                events, gave, text, top, groups = _search(S, op, q, k, least)
            except Exception as e:
                error = str(e).encode() or b"error"
                none = error.startswith((b"no field ", b"no number field "))
            o = [b"", b"".join(HIT.pack(s, piece, d) for s, d in top)]
            for v, n in groups.items():
                v = b"i%d" % v if isinstance(v, int) else b"s" + v.encode()
                o.append(struct.pack("<IQ", len(v), n) + v)
            o[0] = ANSWER.pack(2, id, events, gave, 1, 0, 0, text, none, 0, len(top), len(groups), len(error))
            o = b"".join(o) + error
            sock.sendall(len(o).to_bytes(4, "little") + o)


def _token(plan):
    return open(plan["token"], "rb").read()


def _load(p, i, ends, ram, loaded):
    """opens piece i and makes a worker for each of its sockets"""
    for j, _, b in ends:
        if j != i:
            b.close()
    ends = [b for j, _, b in ends if j == i]
    try:
        # one thread, from a disk too: several cost CPU, and turn some regular expressions to a much slower way
        S = Search(p["index"], ram=ram, threads=1, new_dir=p.get("new_dir"))
        while ends:
            b = ends.pop()
            if not os.fork():
                try:
                    for x in ends:
                        x.close()
                    _work(b, S)
                finally:
                    os._exit(0)
            b.close()
        os.write(loaded, b".")
    except Exception:
        traceback.print_exc()
        os.write(loaded, b".")
        os._exit(1)  # the server sees that the workers have ended


def run(plan, me, workers=None, ram=None, listening=None):
    """serves the pieces of machine `me`, each with `workers` processes, and does not return. Until a piece is loaded
    the server says so when it is asked for it. ram: the files are held in memory; False: they are read from the disk.
    By default as the plan says ("ram"), and more workers for a disk, as they wait for it most of the time"""
    plan = json.load(open(plan)) if isinstance(plan, str) else plan
    ram = plan.get("ram", True) if ram is None else ram
    workers = workers or (8 if ram else 32)
    if listening is None:
        listening = socket.socket()
        listening.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listening.bind(tuple(plan["machines"][me]))
        listening.listen(4096)
    ends = [(i, *socket.socketpair()) for i, p in enumerate(plan["pieces"]) if me in p["on"] for _ in range(workers)]
    if not os.fork():  # makes a process for each piece, which loads it and makes its workers
        try:
            listening.close()
            for _, a, _ in ends:
                a.close()  # a worker ends when the server has ended
            ready, loaded = os.pipe()
            for n, i in enumerate(sorted({i for i, _, _ in ends})):
                if n >= LOADING:
                    os.read(ready, 1)
                if not os.fork():
                    _load(plan["pieces"][i], i, ends, ram, loaded)
                    break
                for j, _, b in ends:
                    if j == i:
                        b.close()
            while True:
                os.wait()  # until none is left
        finally:
            os._exit(0)
    for _, _, b in ends:
        b.close()
    owners = [p["on"] for p in plan["pieces"]]
    _module().serve(
        me, plan["machines"], owners, _token(plan), [(i, a.fileno()) for i, a, _ in ends], listening.fileno()
    )


def with_routes(plan, folder, threads=16):
    """the plan with one file in `folder` that has the bits of all segments (search.Catalog)"""
    dirs = [Search(p["index"], ram=False, new_dir=p.get("new_dir")).ix.dirs for p in plan["pieces"]]
    out = os.path.join(folder, "routes.bin")
    merge_routes(out, [d + "/route.bin" for v in dirs for d in v], threads)
    return dict(plan, routes=[out], pieces=[dict(p, segments=len(v)) for p, v in zip(plan["pieces"], dirs)])


class Cluster:
    """For one thread. seconds: the most that a query may take; what is not there by then is missing"""

    def __init__(self, plan, seconds=5.0, fan=16, wave=1):
        plan = json.load(open(plan)) if isinstance(plan, str) else plan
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
        goes along, and another one every `again` seconds: a server answers it at once, however long the search takes.
        So when nothing comes for `late` seconds another machine is asked too, and later searches ask the silent one
        last. The answers as (head, missing, hits, {value: number})"""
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
                    busy[m] = now + again
                except OSError:
                    self._drop(m)
                continue
            for m in [m for m, t in busy.items() if t <= now]:
                busy[m] = now + again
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
        for q, (h, missing, hits, groups, error) in zip(queries, got):
            if error:
                raise RuntimeError(error)
            r = {
                "scores": [s for s, _, _ in hits] if q.get("rank") else [],
                "events": h[2],
                "top": [self.base[p] + d for _, p, d in hits],
                "regex_gave_up": h[3],
                "missing": missing,
                "asked": h[4],
                "messages": h[5],
            }
            if q.get("by"):
                r["groups"] = groups
            if h[7]:
                r["regex_as_text"] = True
            out.append(r)
        return out

    def raw(self, text=(), **q):
        """Search.raw over all segments, or `pieces`: the numbers of those that can hold a match, when that is known.
        "missing": the pieces that could still change this answer but gave none, with the reason (WHY); empty: it is
        exact. The first two reasons and "no reply" mean that a server may be lost, the others that it is up"""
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
        words = "words", dict(q, idf=idf), limit, 1, self.wave, pieces, None
        ((_, missing, hits, _, error),) = self._ask([words])
        if error:
            raise RuntimeError(error)
        return {"top": [self.base[p] + d for _, p, d in hits], "scores": [unbits(s) for s, _, _ in hits], "idf": idf,
                "df": df, "n": n, "missing": gone | missing}  # fmt: skip


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), *map(int, sys.argv[3:4]))
