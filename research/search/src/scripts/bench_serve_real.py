"""Cluster over real, small segments on this machine: what the servers, the workers and Python add to a search.
python scripts/bench_serve_real.py FILE.jsonl OUT.json INDEX..     INDEX: small indexes, each one a piece, on two of (at
most) 8 servers. Strings are taken from FILE.jsonl. No waits are added: this is the loopback network. Then strings that
are nowhere and such that are in few pieces: all pieces at once, in waves, and in waves with the bits of the segments"""

import json, os, random, shutil, signal, socket, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
import serve
from search import Search

logs, out, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
P, M, d = len(dirs), min(8, len(dirs)), tempfile.mkdtemp(prefix="real")
with open(os.open(d + "/token", os.O_CREAT | os.O_WRONLY, 0o600), "wb") as f:
    f.write(os.urandom(32))
one = [Search(x, threads=1, new_dir=d + "/none") for x in dirs]
listen = [socket.create_server(("127.0.0.1", 0), backlog=100) for _ in range(M)]
plan = {"token": d + "/token", "machines": [s.getsockname() for s in listen],
        "pieces": [{"index": x, "new_dir": d + "/none", "events": S.ix.ndocs(), "on": sorted({i % M, (i + 1) % M})} for i, (x, S) in enumerate(zip(dirs, one))]}  # fmt: skip
pids = []
for m in range(M):
    pids.append(os.fork())
    if not pids[-1]:
        os.setpgid(0, 0)
        for i, s in enumerate(listen):
            if i != m:
                s.close()
        try:
            serve.run(plan, m, workers=max(2, 64 // M), listening=listen[m])
        finally:
            os._exit(1)
for s in listen:
    s.close()
r = random.Random(5)
lines = open(logs, "rb").read().splitlines()[:20000]
Q = []
while len(Q) < 2000:
    t = json.loads(r.choice(lines))["text"].encode()
    n = r.randint(6, 30)
    if len(t) > n:
        a = r.randrange(len(t) - n)
        Q.append(t[a : a + n])
c = serve.Cluster(plan)
while c.raw("e", count=True, allow_missing=True)["missing"]:  # some are loading
    time.sleep(0.1)
q = lambda v, a: round(sorted(v)[min(len(v) - 1, int(a * len(v)))] * 1e6, 1)
R = {"pieces": P}


def cpu():
    """CPU seconds of all servers and their workers"""
    n, todo = 0, pids[:]
    for x in todo:
        todo += map(int, open(f"/proc/{x}/task/{x}/children").read().split())
        f = open(f"/proc/{x}/stat").read().rsplit(")", 1)[1].split()
        n += int(f[11]) + int(f[12])
    return n / os.sysconf("SC_CLK_TCK")


for name, o in (("newest 10", {}), ("count", {"count": True, "limit": 0})):
    for x in Q[:300]:
        c.raw(x, **o)
    inside, whole, asked, wrong = [], [], 0, 0
    a = cpu()
    for x in Q:
        t = time.perf_counter()
        w = c.raw(x, **o)
        whole.append(time.perf_counter() - t)
        asked += w["asked"]
    a = cpu() - a
    for x in Q[:500]:
        top, n = [], 0
        for i in range(P - 1, -1, -1):
            t = time.perf_counter()
            b = one[i].raw(x, **o)
            inside.append(time.perf_counter() - t)
            top += [c.base[i] + y for y in b["top"]]
            n += b["events"]
        w = c.raw(x, **o)
        wrong += w["top"] != top[: o.get("limit", 10)] or bool(w["missing"]) or (name == "count" and w["events"] != n)
    t = time.perf_counter()
    for i in range(0, len(Q), 50):
        c.many([dict(text=x, **o) for x in Q[i : i + 50]])
    many = (time.perf_counter() - t) / len(Q)
    R[name] = dict(search_us=q(inside, 0.5), search_p99=q(inside, 0.99), median_us=q(whole, 0.5), p99_us=q(whole, 0.99), asked=asked / len(Q),
                   cpu_us=round(a / len(Q) * 1e6, 1), fifty_at_once_us_each=round(many * 1e6, 1), wrong_of_500=wrong)  # fmt: skip
    print(name, R[name], flush=True)
has = {x: sum(len(S.raw(x, limit=1)["top"]) > 0 for S in one) for x in Q}
kinds = {
    "nowhere": [bytes(r.choices(b"abcdefghijklmnopqrstuvwxyz0123456789-", k=r.randint(12, 36))) for _ in range(500)],
    "rare": [x for x in Q if len(x) >= 12 and has[x] <= max(1, P // 16)][:500],
}
plan = serve.with_routes(plan, d)
for kind, v in kinds.items():
    for how, x in (("tree", (plan, 0, None)), ("waves", (plan, 1, None)), ("waves, bits", (plan, 1, 1)), ("tree, bits", (plan, 0, 1))):  # fmt: skip
        c = serve.Cluster(x[0], wave=x[1])
        c.catalog = c.catalog if x[2] else None
        for name, o in (("newest 10", {}), ("count", {"count": True, "limit": 0})):
            for y in v[:100]:
                c.raw(y, **o)
            got, times = [], []
            for y in v:
                t = time.perf_counter()
                got.append(c.raw(y, **o))
                times.append(time.perf_counter() - t)
            R[f"{kind}|{how}|{name}"] = z = dict(median_us=q(times, 0.5), p99_us=q(times, 0.99), n=len(v), asked=sum(w["asked"] for w in got) / len(v),
                                                 in_pieces=sum(has.get(y, 0) for y in v) / len(v), missing=sum(bool(w["missing"]) for w in got))  # fmt: skip
            print(kind, how, name, z, flush=True)
for p in pids:
    os.kill(p, signal.SIGKILL)
shutil.rmtree(d)
json.dump(R, open(out, "w"), indent=1)
