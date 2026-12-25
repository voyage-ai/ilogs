"""Times of serve.hpp over 8 to 1000 servers on one machine (scripts/serve_sim.cpp: SIMULATED searches, network and slow
servers).   python scripts/bench_serve.py SIM_PROGRAM OUT.json PART..     parts: floor base slow load lost fan disk routed"""

import json, multiprocessing, os, random, signal, socket, struct, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from serve import ANSWER, ASK, GONE, HIT

FAKE = struct.Struct("<Qffffffff")
MEMORY = (9.2, 46.5)  # us, median and slowest 1% inside one node of the 1 TB test (3 segments, events, in memory)
DISK = (2600.0, 12200.0)  # the same from disk; there of the slowest of 8 nodes
SIZES = list(map(int, os.environ.get("SIZES", "8,64,256,1000").split(",")))
CPUS = os.sched_getaffinity(0)
NET = 30.0  # us there and back
SHAPES = {"flat": (0, 0), "flat, waves": (0, 1), "tree": (16, 0), "tree, waves": (16, 1)}
KINDS = {"common": (1000, 0), "1 per piece": (1, 0), "1 per 10 pieces": (0.1, 0), "nowhere": (0, 0), "count": (1, 1)}


class Servers:
    def __init__(self, sim, machines, copies):
        # a thousand servers leave 50,000 closed connections behind, which the firewall of a machine may remember for
        # two minutes; when its table is full it drops packets, and servers that are up look lost
        table = "/proc/sys/net/netfilter/nf_conntrack_count"
        while os.path.exists(table) and int(open(table).read()) > 60000:
            time.sleep(1)
        self.d = tempfile.mkdtemp(prefix="sim", dir=os.environ["T"])
        with open(os.open(self.d + "/token", os.O_CREAT | os.O_WRONLY, 0o600), "wb") as f:
            f.write(os.urandom(32))
        os.sched_setaffinity(0, CPUS)  # the servers take over what this process may use
        self.p = subprocess.Popen([sim, str(machines), str(copies), self.d + "/token", self.d + "/plan"])
        while not os.path.exists(self.d + "/plan"):
            time.sleep(0.05)
        self.plan = json.load(open(self.d + "/plan"))
        self.token = open(self.d + "/token", "rb").read()
        self.n = machines
        os.sched_setaffinity(0, self.plan["cpus"])
        self.all = [self.connect(m) for m in range(machines)]
        self.stats()

    def connect(self, m):
        s = socket.create_connection(self.plan["machines"][m])
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.sendall(struct.pack("<I", len(self.token)) + self.token)
        return s

    def stats(self, skip=()):
        """CPU seconds of every server so far"""
        for m, s in enumerate(self.all):
            if m not in skip:
                s.sendall(b"\1\0\0\0\6")
        return [0 if m in skip else struct.unpack("<Bd", frame(s))[1] for m, s in enumerate(self.all)]

    def stop(self):
        for s in self.all:
            s.close()
        self.p.kill()
        self.p.wait()
        subprocess.run(["rm", "-rf", self.d])
        time.sleep(1)


def frame(s):
    b = b""
    while len(b) < 4 or len(b) < 4 + int.from_bytes(b[:4], "little"):
        x = s.recv(1 << 20)
        if not x:
            raise ConnectionError
        b += x
    return b[4:]


def request(id, n, shape, kind, times, net=NET, slow=(0, 0), bad=(0, 0), k=10, seconds=5, pieces=None):
    (fan, wave), (density, all) = shape, kind
    f = ASK.pack(1, id, all, 0, fan, 0 if all else wave, k, int(seconds * 1e6), 0, 0, n, len(pieces or ()), 0)
    if pieces:
        f += struct.pack(f"<{len(pieces)}I", *pieces)
    f += FAKE.pack(id, density, *times, net, *slow, *bad)
    return struct.pack("<I", len(f)) + f


def one(s, *a, left=None, **k):
    """left: only the pieces with a match and this share of the others are asked, as search.Catalog would say"""
    if left is not None:
        id, n, _, (density, _) = a[:4]
        hit = lambda p: density >= 1 or (mix(id * 1000003 + p & (1 << 64) - 1) >> 11) / 2**53 < density
        k["pieces"] = [p for p in range(n) if hit(p) or random.random() < left] or [n - 1]
    t = time.perf_counter()
    s.sendall(request(*a, **k))
    f = frame(s)
    t = time.perf_counter() - t
    h = ANSWER.unpack_from(f)
    assert h[1] == a[0]
    return t, h, f


def mix(x):
    m = (1 << 64) - 1
    x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9 & m
    x = (x ^ x >> 27) * 0x94D049BB133111EB & m
    return x ^ x >> 31


def right(id, n, density, all, h, f, k=10):
    """is this the exact answer?"""
    want = [int(density) + ((mix(id * 1000003 + p & (1 << 64) - 1) >> 11) / 2**53 < density % 1) for p in range(n)]
    top = [(0, p, e) for p in range(n - 1, -1, -1) for e in range(want[p] - 1, max(-1, want[p] - 1 - k), -1)][:k]
    got = list(HIT.iter_unpack(f[ANSWER.size + GONE.size * h[9] :][: HIT.size * h[10]]))
    return not h[9] and got == top and (not all or h[2] == sum(want))


q = lambda v, a: sorted(v)[min(len(v) - 1, int(a * len(v)))]
ids = iter(range(1, 1 << 60))


def cell(S, shape, kind, times, N, roots=8, check=20, seconds_most=8, **o):
    c = [S.all[m * S.n // roots] for m in range(roots)] if S.n >= roots else S.all[:]
    for i in range(3 * len(c)):  # connections, and what is usual
        one(c[i % len(c)], next(ids), S.n, shape, kind, times, **o)
    a, rows, t0 = S.stats(), [], time.time()
    while len(rows) < N and (time.time() - t0 < seconds_most or len(rows) < 100):
        rows.append(one(c[len(rows) % len(c)], next(ids), S.n, shape, kind, times, **o)[:2])
    b = [y - x for x, y in zip(a, S.stats())]
    gone = 0
    for i in range(check):
        id = next(ids)
        _, h, f = one(c[i % len(c)], id, S.n, shape, kind, times, **o)
        assert h[9] or right(id, S.n, *kind, h, f), (shape, kind, h)
        gone += h[9] > 0
    n = len(rows)
    r = dict(
        n=n,
        median_us=q([t for t, _ in rows], 0.5) * 1e6,
        p99_us=q([t for t, _ in rows], 0.99) * 1e6,
        cpu_us=sum(b) / n * 1e6,
    )
    for x, i in (("asked", 4), ("messages", 5), ("rivals", 6)):
        r[x] = sum(h[i] for _, h in rows) / n
    r["root_cpu_us"] = sum(b[S.all.index(x)] for x in c) / n * 1e6
    r["missing"] = gone + sum(h[9] > 0 for _, h in rows)
    return r


def show(*a):
    print(*a, flush=True)


def line(name, r):
    show(
        f"{name:44s} median {r['median_us']:8.0f}  1% {r['p99_us']:8.0f} us  asked {r['asked']:7.1f}  messages {r['messages']:7.1f}  cpu {r['cpu_us']:7.0f}  root {r['root_cpu_us']:6.0f} us  rivals {r['rivals']:.2f}  n {r['n']}"
        + (f"  MISSING in {r['missing']}" if r["missing"] else "")
    )


def client(S, i, shape, kind, times, depth, seconds, out):
    """a closed loop with `depth` queries on the way"""
    os.sched_setaffinity(0, {S.plan["cpus"][i % len(S.plan["cpus"])]})
    s, m = S.connect(i * 7919 % S.n), {}
    base, x = (i + 1) << 40, 0
    end = time.perf_counter() + seconds
    lat, buf = [], b""
    for _ in range(depth):
        x += 1
        m[base + x] = time.perf_counter()
        s.sendall(request(base + x, S.n, shape, kind, times))
    while m:
        buf += s.recv(1 << 20)
        o, p, t = b"", 0, time.perf_counter()
        while len(buf) - p >= 4 and len(buf) - p >= 4 + (n := int.from_bytes(buf[p : p + 4], "little")):
            id = struct.unpack_from("<Q", buf, p + 5)[0]
            lat.append(t - m.pop(id))
            p += 4 + n
            if t < end:
                x += 1
                m[base + x] = t
                o += request(base + x, S.n, shape, kind, times)
        buf = buf[p:]
        if o:
            s.sendall(o)
    out.put(lat)


def load(S, shape, kind, times, clients, depth, seconds=4):
    a, out, t = S.stats(), multiprocessing.Queue(), time.time()
    P = [
        multiprocessing.Process(target=client, args=(S, i, shape, kind, times, depth, seconds, out))
        for i in range(clients)
    ]
    [p.start() for p in P]
    v = [x for _ in P for x in out.get()]
    [p.join() for p in P]
    took = time.time() - t
    b = [y - x for x, y in zip(a, S.stats())]
    return dict(
        clients=clients,
        depth=depth,
        qps=len(v) / took,
        median_us=q(v, 0.5) * 1e6,
        p99_us=q(v, 0.99) * 1e6,
        cpu_us=sum(b) / len(v) * 1e6,
        busiest=max(b) / took,
    )


if __name__ == "__main__":
    sim, out, parts = sys.argv[1], sys.argv[2], sys.argv[3:]
    R = json.load(open(out)) if os.path.exists(out) else {}

    def keep(part, name, r):
        R.setdefault(part, {})[name] = r
        json.dump(R, open(out, "w"), indent=1)

    if "base" in parts:
        for n in SIZES:
            S = Servers(sim, n, 2)
            show(f"== {n} servers, simulated: in memory, {NET:.0f} us network")
            for k, kind in KINDS.items():
                for s, shape in SHAPES.items():
                    if kind[1] and "waves" in s:
                        continue  # a count needs every piece: no waves
                    r = cell(S, shape, kind, MEMORY, 2000)
                    keep("base", f"{n}|{k}|{s}", r)
                    line(f"{k}, {s}", r)
            S.stop()
    if "floor" in parts:
        for n in SIZES:
            S = Servers(sim, n, 2)
            show(f"== {n} servers, no waits at all: messages and merging alone (measured, loopback)")
            for k, s in (("count", "flat"), ("count", "tree"), ("common", "tree, waves")):
                r = cell(S, SHAPES[s], KINDS[k], (0.001, 0.002), 2000, net=0)
                keep("floor", f"{n}|{k}|{s}", r)
                line(f"{k}, {s}", r)
            S.stop()
    if "fan" in parts:
        for n in (256, 1000):
            S = Servers(sim, n, 2)
            show(f"== {n} servers, simulated: how many requests at most from one server")
            for k in ("count", "1 per 10 pieces"):
                for fan in (6, 10, 16, 32, 64, 128):
                    r = cell(S, (fan, 1), KINDS[k], MEMORY, 1000, seconds_most=5)
                    keep("fan", f"{n}|{k}|{fan}", r)
                    line(f"{k}, {fan}", r)
            S.stop()
    if "slow" in parts:
        for n in SIZES:
            for copies in map(int, os.environ.get("COPIES", "1,2").split(",")):
                S = Servers(sim, n, copies)
                show(
                    f"== {n} servers, {copies} copies, simulated: 0.1% of the searches wait 10 ms longer; then all searches of 1% of the servers"
                )
                for what, o in (("hiccups", dict(slow=(0.001, 10))), ("slow servers", dict(bad=(0.01, 10)))):
                    for k, s in (
                        ("count", "flat"),
                        ("count", "tree"),
                        ("common", "tree, waves"),
                        ("1 per piece", "tree, waves"),
                    ):
                        r = cell(S, SHAPES[s], KINDS[k], MEMORY, 1000, seconds_most=5, **o)
                        keep("slow", f"{n}|{copies}|{what}|{k}|{s}", r)
                        line(f"{what}: {k}, {s}", r)
                S.stop()
    if "routed" in parts:
        for n in SIZES:
            S = Servers(sim, n, 2)
            show(f"== {n} servers, simulated: the share of the pieces without a match that is asked anyway")
            for k, kind in (("nowhere", (0, 0)), ("in 1 of 1000", (0.001, 0)), ("1 per 10 pieces", (0.1, 0))):
                for left in (None, 0.0014, 0.2, 0.35):
                    for s in ("tree", "tree, waves"):
                        r = cell(S, SHAPES[s], kind, MEMORY, 1000, seconds_most=5, left=left)
                        keep("routed", f"{n}|{k}|{left}|{s}", r)
                        line(f"{k}, {s}, {'all' if left is None else left}", r)
            S.stop()
    if "disk" in parts:
        for n in SIZES:
            S = Servers(sim, n, 2)
            show(f"== {n} servers, simulated: searches from disk")
            for k, s in (
                ("count", "flat"),
                ("count", "tree"),
                ("common", "tree, waves"),
                ("1 per piece", "tree, waves"),
            ):
                r = cell(S, SHAPES[s], KINDS[k], DISK, 500, seconds_most=6)
                keep("disk", f"{n}|{k}|{s}", r)
                line(f"{k}, {s}", r)
            S.stop()
    if "load" in parts:
        for n in SIZES:
            S = Servers(sim, n, 2)
            show(f"== {n} servers, simulated: many queries at once")
            for k, s in (
                ("common", "tree, waves"),
                ("1 per piece", "tree, waves"),
                ("count", "flat"),
                ("count", "tree"),
            ):
                for clients, depth in ((1, 1), (8, 1), (16, 4), (16, 32)):
                    if k == "count" and n * clients * depth > 70000:
                        continue
                    r = load(S, SHAPES[s], KINDS[k], MEMORY, clients, depth)
                    keep("load", f"{n}|{k}|{s}|{clients}x{depth}", r)
                    show(
                        f"{k + ', ' + s:28s} {clients:2d} clients x {depth:2d}: {r['qps']:8.0f} queries/s  median {r['median_us']:7.0f}  1% {r['p99_us']:7.0f} us  cpu {r['cpu_us']:7.0f} us  busiest server {r['busiest']:.2f} CPU"
                    )
            S.stop()
    if "lost" in parts:
        for n in (64, 1000):
            for copies in (1, 2):
                for how in (signal.SIGKILL, signal.SIGSTOP):
                    S = Servers(sim, n, copies)
                    gone = random.Random(n).sample([m for m in range(n) if m % (n // 8)], max(1, n // 100))
                    c, rows = [S.all[m * n // 8] for m in range(8)], []
                    for i in range(3000):
                        if i == 500:
                            for m in gone:
                                os.kill(S.plan["pids"][m], how)
                            t0 = time.perf_counter()
                        t, h, _ = one(c[i % 8], next(ids), n, SHAPES["tree"], KINDS["count"], MEMORY)
                        rows.append((t, h[9], time.perf_counter() - t0 if i >= 500 else 0))
                    before, after = rows[100:500], rows[500:]
                    late = [t for t, _, at in after if at > 0.6]
                    bad = sum(m != (len(gone) if copies == 1 else 0) for _, m, _ in after)
                    r = dict(before=q([x[0] for x in before], 0.5) * 1e6, before_p99=q([x[0] for x in before], 0.99) * 1e6, worst=max(x[0] for x in after) * 1e6,
                             later=q(late, 0.5) * 1e6 if late else None, later_p99=q(late, 0.99) * 1e6 if late else None, missing=max(x[1] for x in after), wrong=bad, lost=len(gone), first_s=sum(x[0] > 0.01 for x in after))  # fmt: skip
                    keep("lost", f"{n}|{copies}|{how.name}", r)
                    show(
                        f"{n} servers, {copies} copies, {len(gone)} lost by {how.name}:",
                        {a: round(b) if b else b for a, b in r.items()},
                    )
                    for m in gone:
                        os.kill(S.plan["pids"][m], signal.SIGKILL)
                    S.stop()
