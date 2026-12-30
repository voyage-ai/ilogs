"""Cluster (serve.py): servers on this machine answer as one Search over the same segments does, for every shape of the
tree and the waves; also when servers die, stop answering, lose a worker and come back. Where no server has a piece any
more, there must be an error, or with allow_missing the answer of the other pieces, which must name the missing one,
with the right reason, whenever it could have changed it. Half of the queries go only to the pieces that the bits of the segments leave (search.Catalog);
some pieces count with a table (Search.tabulate).
  SEED=1 python tests/test_serve.py FILE.jsonl WORKDIR [N]     FILE.jsonl: logs, built as 16 segments in 8 pieces;
  DISK=1: read from the disk"""

import atexit, json, os, random, re, shutil, signal, socket, struct, subprocess, sys, threading, time, warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from search import Search
import serve

logs, work = sys.argv[1:3]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 300
r = random.Random(int(os.environ.get("SEED", 1)))
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work, mode=0o700)
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/../ilogs_search/builders")
from add import build

lines = open(logs, "rb").read().splitlines(keepends=True)[:4000]
cuts = [0] + sorted(r.sample(range(30, len(lines)), 15)) + [len(lines)]
SEG, MACHINES, PIECES = 16, 6, 8
scores = ("phishing", "cyber", "pii")
for i in range(SEG):
    open(f"{work}/{i}.jsonl", "wb").writelines(lines[cuts[i] : cuts[i + 1]])
    # the last segments have no scores, as logs that were not scored yet
    build([f"{work}/{i}.jsonl"], f"{work}/seg{i}", 8, 300.0, scores if i < 13 else (), several=True)


def several(name, segments):
    os.makedirs(f"{work}/{name}")
    json.dump(
        {"segments": [[f"{work}/seg{i}", []] for i in segments[1:]], "deleted": []},
        open(f"{work}/{name}/state.json", "w"),
    )
    return f"{work}/seg{segments[0]}", f"{work}/{name}"


index, new = several("all", range(SEG))
S = Search(index, new_dir=new, threads=2)
token = f"{work}/token"
with open(os.open(token, os.O_CREAT | os.O_WRONLY, 0o600), "wb") as f:
    f.write(os.urandom(32))
listen = [socket.socket() for _ in range(MACHINES)]
# An address of its own: the connections of other programs go out from 127.0.0.1, so none of them can take a port of a
# server while that is started again
HOST = "127.%d.%d.%d" % (64 + (os.getpid() >> 16 & 63), os.getpid() >> 8 & 255, os.getpid() & 255)
for s in listen:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((HOST, 0))
    s.listen(100)
pieces = []
for p in range(PIECES):
    index, new = several(f"piece{p}", range(2 * p, 2 * p + 2))
    if r.random() < 0.5:
        os.environ["TOTALS_ROWS"] = "64"
        Search(index, ram=False, new_dir=new).tabulate(4)
    pieces.append(
        {
            "index": index,
            "new_dir": new,
            "events": cuts[2 * p + 2] - cuts[2 * p],
            "on": [p % MACHINES, (p + 1 + p // MACHINES) % MACHINES],
        }
    )
plan = {
    "ram": not os.environ.get("DISK"),
    "token": token,
    "machines": [s.getsockname() for s in listen],
    "pieces": pieces,
}
with warnings.catch_warnings(record=True) as said:  # replicas without states: one warning that says what to do
    warnings.simplefilter("always")
    serve.Cluster(plan)
said = [x for x in said if x.category is RuntimeWarning]
assert len(said) == 1 and "with_states" in str(said[0].message), said
plan = serve.with_states(plan)
with warnings.catch_warnings():
    warnings.simplefilter("error", RuntimeWarning)
    serve.Cluster(plan)
# Copied folders have the same states, and a plan of them the same token; the same events in another order have not
for name, tool in (("cp", ["cp", "-r"]), ("rsync", ["rsync", "-r"])):
    if not shutil.which(name):
        continue
    os.makedirs(f"{work}/{name}")
    subprocess.run([*tool, *(f"{work}/seg{i}" for i in range(4)), f"{work}/{name}/"], check=True)
    copied = []
    for p in range(2):
        os.makedirs(f"{work}/{name}/new{p}")
        with open(f"{work}/{name}/new{p}/state.json", "w") as f:
            json.dump({"segments": [[f"{work}/{name}/seg{2 * p + 1}", []]], "deleted": []}, f)
        copied.append(dict(plan["pieces"][p], index=f"{work}/{name}/seg{2 * p}", new_dir=f"{work}/{name}/new{p}"))
        assert serve._differs(copied[-1], Search(copied[-1]["index"], ram=False, new_dir=copied[-1]["new_dir"])) is None
    copied = serve.with_states(dict(plan, pieces=copied + plan["pieces"][2:]))
    assert serve._token(copied) == serve._token(plan), name
marks = []
for k, x in enumerate((["one two", "two one", "same"], ["two one", "one two", "same"])):
    with open(f"{work}/order{k}.jsonl", "w") as f:
        f.writelines(json.dumps({"text": t, "source": "x", "session": "y"}) + "\n" for t in x)
    build([f"{work}/order{k}.jsonl"], f"{work}/order{k}", 1, 0, (), several=True)
    marks.append(serve._state(Search(f"{work}/order{k}", ram=False)))
assert marks[0] != marks[1]
if int(os.environ.get("SEED", 1)) % 2:  # the words of all segments of a machine in one file
    plan = serve.with_ranks(plan, work)
routed = serve.with_routes(plan, work)
D = S.ix.ndocs()
assert D == len(lines) == sum(p["events"] for p in pieces)


go = work + "/go"


def load(*a, **k):
    while not os.path.exists(go):
        time.sleep(0.01)
    return Search(*a, **k)


DEADLY = b"ends its process QZJ"
search = serve._Pieces.search


def deadly(self, op, q, k, least, every, seconds, places):
    """a search that ends each worker that does it on piece 5"""
    if DEADLY.decode() in str(q) and any(5 in u.pieces[a:e] for u, v in places for a, e in v):
        os.kill(os.getpid(), signal.SIGKILL)
    return search(self, op, q, k, least, every, seconds, places)


def start(m, wait=False):
    """wait: it loads its pieces when there is a file `go`"""
    pid = os.fork()
    if not pid:
        try:
            serve.Search = load if wait else Search
            serve._Pieces.search = deadly
            for i, s in enumerate(listen):
                if i != m and s.fileno() >= 0:
                    s.close()
            serve.run(plan, m, workers=2, listening=listen[m])
        finally:
            os._exit(1)
    return pid


began = time.monotonic()
pids = {m: start(m, m > 0) for m in range(MACHINES)}
test = os.getpid()
atexit.register(lambda: os.getpid() == test and [os.kill(p, signal.SIGKILL) for p in pids.values()])
# the servers own the sockets now: a dead one refuses connections
ports = [s.getsockname() for s in listen]
for s in listen:
    s.close()
texts = [json.loads(x)["text"].encode() for x in r.sample(lines, 600)]


def string(most=14):
    t = r.choice(texts)
    n = r.randint(1, most)
    a = r.randrange(max(1, len(t) - n))
    return t[a : a + n]


def query():
    c, q = r.random(), {}
    if c < 0.6:
        q["text"] = [string() for _ in range(r.choice([1, 1, 1, 2]))]
    elif c < 0.7:
        q["any"] = [string(), string()]
    elif c < 0.85:
        q["regex"] = r.choice(
            [
                rb"\d+\.\d+",
                rb"[a-z]+_[a-z]+",
                rb"err\w*",
                rb"(\w+)=\1",
                rb"((",
                rb"e(r",
                rb"(?i)E(?-i)r|t",
                re.escape(re.sub(rb"[^ -~]", b"", string(5))) + rb"\w",
            ]
        )
    elif c < 0.9:
        q["fuzzy"] = (
            re.sub(rb"[^a-z]", b"e", string(9).lower()).decode() + "eation"
        )  # of 6 bytes or more, also when the log is empty
    if r.random() < 0.15:
        q["none"] = [string(4)]
    if r.random() < 0.15 and "fuzzy" not in q:
        q["ignore_case"] = True
    if r.random() < 0.2:
        q["typed"] = True
    if r.random() < 0.3:
        q["where"] = r.choice(
            [
                ["tool", "Eq", "Bash"],
                ["role", "Eq", "assistant"],
                ["phishing", "Gte", 0.01],
                ["time", "Gte", 1782864000],
            ]
        )
    c = r.random()
    q["limit"] = r.choice([0, 1, 3, 10, 10, 10, 50, 400])
    if c < 0.25:
        q["count"] = True
    elif c < 0.4:
        q["by"], q["step"] = r.choice([("tool", 1), ("role", 1), ("time", 3600), ("phishing", 16)])
    elif c < 0.6:
        q["rank"] = r.choice([*scores, "time"])
    return q


base = [0]
for p in pieces:
    base.append(base[-1] + p["events"])
seen = {"queries": 0, "whole": 0, "with missing": 0, "rank_raw": 0}


def expect(q, dead):
    """what one Search says; without the dead pieces, by way of all matching events"""
    if not dead:
        return S.raw(**q)
    a = S.raw(**{**q, "limit": D, "count": not q.get("rank")})
    keep = [i for i, d in enumerate(a["top"]) if not any(base[p] <= d < base[p + 1] for p in dead)]
    k = q["limit"]
    w = {
        "top": [a["top"][i] for i in keep][:k],
        "scores": [a["scores"][i] for i in keep][:k] if a["scores"] else [],
        "events": len(keep),
        "regex_gave_up": 0,
    }
    if q.get("by"):
        w["groups"] = None
    return w


def reason(p):
    """why a piece without any server is missing: of 1, 4 and `kill` only 4 still has its connections"""
    return "no reply in 1 s" if 4 in pieces[p]["on"] else "no connection"


def check(c, n, dead=(), sure=True):
    """n queries. sure: the dead pieces are known as dead: they must be named exactly where they matter"""
    for _ in range(n):
        q = query()
        try:
            w = expect(q, dead)
        except RuntimeError as e:
            try:
                c.raw(**q)
            except RuntimeError as f:
                assert str(e) == str(f), (e, f)
                continue
            raise AssertionError(("no error", q, e))
        try:
            a = c.raw(allow_missing=True, **q)
        except RuntimeError as e:
            raise AssertionError((q.get("where"), q.get("rank"), q.get("by"), q["limit"], c.fan, c.wave)) from e
        every = q.get("count") or q.get("by") or q.get("rank") or not q["limit"]
        full = len(w["top"]) == q["limit"]
        need = [p for p in dead if every or not full or (w["top"] and base[p] > w["top"][-1])]
        what = {x: y for x, y in q.items() if x in ("limit", "count", "by", "rank", "where")}, c.fan, c.wave, dead
        if c.catalog:  # fewer pieces were asked: those that are named must be enough
            assert set(a["missing"]) <= set(need), (what, a["missing"], need)
            w = expect(q, list(a["missing"]))
        else:
            assert list(a["missing"]) == (need if sure else []), (what, a["missing"], need)
        assert all(a["missing"][p] == reason(p) for p in a["missing"]), a["missing"]
        assert a["missing_events"] == sum(pieces[p]["events"] for p in a["missing"])
        if dead and sure and not c.catalog and r.random() < 0.2:
            try:
                assert c.raw(**q)["missing"] == {} == a["missing"]
            except serve.Missing as e:
                assert e.pieces == a["missing"] and e.events == a["missing_events"], (e, a["missing"])
                seen["refused"] = seen.get("refused", 0) + 1
        assert a["top"] == list(w["top"]), (what, a["top"][:5], w["top"][:5])
        assert a["scores"] == list(w["scores"]), what
        assert a.get("regex_as_text") == S.raw(**q).get("regex_as_text"), what
        assert a.get("regex_as_grep") == S.raw(**q).get("regex_as_grep"), what
        if q.get("count") or q.get("by"):
            assert a["events"] == w["events"], (what, a["events"], w["events"])
        elif not a["missing"]:  # not counted, or right: the number of the pieces that were asked is neither
            assert a["events"] in (-1, S.raw(**{**q, "count": True})["events"]), (what, a["events"])
        if q.get("by") and not dead:
            assert a["groups"] == w["groups"], what
        seen["queries"] += 1
        seen["with missing" if need else "whole"] += 1


def words(c, n):
    for _ in range(n):
        w = list(dict.fromkeys(x.lower() for x in re.findall(r"\w\w+", r.choice(texts).decode("utf-8", "replace"))))[
            : r.randint(1, 5)
        ]
        if w:
            q = dict(limit=r.choice([1, 10, 40]), where=r.choice([None, None, ["role", "Eq", "assistant"]]))
            a, b = c.rank_raw(w, **q), S.rank_raw(w, **q)
            assert not a["missing"] and all(a[x] == list(b[x]) for x in ("top", "scores", "idf", "df")), (
                q,
                a["scores"][:3],
                b["scores"][:3],
            )
            seen["rank_raw"] += 1


def all_shapes(f):
    for fan, wave in ((16, 1), (0, 0), (2, 0), (2, 1), (3, 2)):
        for x in (plan, routed):
            f(serve.Cluster(x, fan=fan, wave=wave))


def up():
    """waits until every server has loaded its pieces"""
    t = serve._token(plan)
    for m, port in enumerate(ports):
        s = socket.create_connection(port)
        s.sendall(struct.pack("<I", len(t)) + t)
        for p in [p for p in range(PIECES) if m in pieces[p]["on"]]:
            q = serve.ASK.pack(1, p, 1, 1, 0, 0, 0, 5000000, 0, p, p + 1, 0, 0) + b'["raw", {"count": true}]'
            for _ in range(600):  # as from another server: it must answer from its own piece
                s.sendall(struct.pack("<I", len(q)) + q)
                f = serve._frames(s, bytearray())[0]
                if not serve.ANSWER.unpack_from(f)[9]:
                    break
                time.sleep(0.05)
            else:
                raise AssertionError("not loaded")
        s.close()


# only server 0 has loaded its pieces: the others are up and say so, also after the time that stands for a lost one
named = 0
while time.monotonic() - began < 1.4 or (named < 10 and time.monotonic() - began < 60):
    a = serve.Cluster(plan).raw(b"e", count=True, limit=5, allow_missing=True)
    assert set(a["missing"].values()) <= {"loading"}, a["missing"]
    named += {p for p in a["missing"]} == {p for p in range(PIECES) if 0 not in pieces[p]["on"]}
    w = expect(dict(text=b"e", count=True, limit=5), list(a["missing"]))
    assert a["top"] == list(w["top"]) and a["events"] == w["events"]
    time.sleep(0.02)
assert named, "server 0 did not load its pieces"
open(go, "w").close()
print("while loading:", named, "answers named the right pieces")
up()
all_shapes(lambda c: check(c, N))
all_shapes(lambda c: words(c, N // 5))
c = serve.Cluster(plan)
q = [query() for _ in range(64)]
q = [x for x in q if x.get("regex") != b"((" and x.get("rank") != "none"]
for a, x in zip(c.many(q), q):
    assert a["top"] == list(S.raw(**x)["top"])
print("all servers up:", seen, flush=True)
shares = [len(serve.Cluster(routed)._route(dict(text=string(30)), False)[0]) / PIECES for _ in range(100)]
print(f"pieces that the bits leave for a random string: {sum(shares) / 100:.2f}")


def children(pid):
    return [int(x) for x in open(f"/proc/{pid}/task/{pid}/children").read().split()]


def workers(m):
    """the processes that search on server m: they are the children of the one that loaded its pieces"""
    return children(children(pids[m])[0])


# searches that hang on servers that are well
for x in (hang := [w for m in pieces[3]["on"] for w in workers(m)]):
    os.kill(x, signal.SIGSTOP)
# the signal goes to one thread, which stops the others when it gets a CPU: until then they go on, and may answer
stands = lambda x, t: open(f"/proc/{x}/task/{t}/stat").read().rsplit(")", 1)[1].split()[0] == "T"
while not all(stands(x, t) for x in hang for t in os.listdir(f"/proc/{x}/task")):
    time.sleep(0.001)
assert hang == [w for m in pieces[3]["on"] for w in workers(m)], "a worker has come or gone"
a = serve.Cluster(plan, seconds=1.5).raw(b"e", count=True, allow_missing=True)
w = expect(dict(text=b"e", count=True, limit=10), list(a["missing"]))
assert a["events"] == w["events"] and a["top"] == list(w["top"]), (a["missing"], a["events"], w["events"])
assert a["missing"] == {3: "not done in time"}, a["missing"]
for x in hang:
    os.kill(x, signal.SIGCONT)

# strangers: a wrong token, broken frames and half a frame must not harm the others
for b in (b"\x05\0\0\0wrong", b"\xff\xff\xff\xff", os.urandom(300)):
    s = socket.create_connection(ports[0])
    s.sendall(b)
    s.settimeout(2)
    assert s.recv(10) == b""
t = serve._token(plan)
for b in (b"\x01\0\0\0\x01", b"\x2c\0\0\0\x01" + b"\xff" * 43, b"\x09\0\0\0\x03" + b"\1" * 8, b"\x30\0\0\0\x02"):
    s = socket.create_connection(ports[0])
    s.sendall(struct.pack("<I", len(t)) + t + b)
    s.close()
check(c, 30)
# requests with odd numbers and queries: an answer, an error or the end of the connection, and the servers go on
before = [workers(m) for m in range(MACHINES)]
odd = [0, 1, 2, 5, 255]
large = [0, 1, 8, 100, 1 << 31, (1 << 32) - 1]
bodies = [b"", b"{", b"[]", b"null", b'["raw"]', b'["raw", []]', b'["raw", {"count": true}]', b'["raw", {"text": 5}]',
          b'["raw", {"text": "\\ud800", "limit": -1}]', b'["no", {}]', b'["df", {"words": 7}]', b'["words", {}]',
          b'["raw", {"regex": "' + b"(" * 3000 + b'"}]', b'["raw", {"where": ' + b'["And", [' * 3000 + b"]]" * 3000 + b"}]",
          b'["raw", {"where": ["role", "Eq", [[[]]]], "by": 7}]', os.urandom(200), b"[" * 100000]  # fmt: skip
for i in range(300):
    n = r.choice([0, 0, 1, 3, 1 << 31])  # numbers of pieces that follow
    q = serve.ASK.pack(1, i, r.choice([0, 1, 7]), r.choice(odd), r.choice([0, 1, 16, 65535]), r.choice([0, 1, 65535]),
                       r.choice(large), r.choice([0, 1, 10**6, (1 << 32) - 1]), r.choice([0, 1, (1 << 64) - 1]),
                       r.choice(large), r.choice(large), n, r.choice([0, 1, 9]))  # fmt: skip
    q += os.urandom(r.choice([0, 4, 12, 36])) if n else b""
    q += r.choice(bodies)
    s = socket.create_connection(ports[i % MACHINES])
    s.sendall(struct.pack("<I", len(t)) + t + struct.pack("<I", len(q)) + q)
    if i % 3:  # else it does not wait for the answer
        s.settimeout(0.3)
        try:
            s.recv(1 << 16)
        except (TimeoutError, ConnectionError):
            pass
    s.close()
up()
check(c, 30)
gone = sum(len(set(a) - set(workers(m))) for m, a in enumerate(before))
assert not gone, f"odd requests ended {gone} workers"

os.kill(pids[1], signal.SIGKILL)  # its pieces are on others too
all_shapes(lambda c: check(c, N // 5))
all_shapes(lambda c: words(c, N // 20))
print("one server killed:", seen, flush=True)
os.kill(pids[4], signal.SIGSTOP)  # says nothing, but its connections stay open
t = time.monotonic()
all_shapes(lambda c: check(c, N // 5))
took = (time.monotonic() - t) / (N // 5 * 10)
print(f"another one stopped: {seen}, {1e3 * took:.1f} ms per query with the check", flush=True)
dead = [p for p in range(PIECES) if set(pieces[p]["on"]) <= {1, 4}]
kill = r.choice([m for m in (0, 2, 3, 5) if any(set(p["on"]) <= {1, 4, m} for p in pieces)])
os.kill(pids[kill], signal.SIGKILL)
dead = [p for p in range(PIECES) if set(pieces[p]["on"]) <= {1, 4, kill}]
assert dead
time.sleep(0.3)
for _ in range(3):
    c.raw(b"\x01nowhere", count=True, allow_missing=True)  # the stopped server is noticed
    time.sleep(0.3)
all_shapes(lambda c: check(c, N // 5, dead))
print("pieces", dead, "on no server:", seen, flush=True)

# The stopped server falls silent again while a query waits for it that has already tried the ended ones: a piece that only
# those have must not be missing for its reason
for i in range(12):
    os.kill(pids[4], signal.SIGCONT)
    time.sleep(0.7)
    d = serve.Cluster(plan, 5, fan=1 + i % 2)
    d.raw(b"\x01nowhere", count=True, allow_missing=True)  # it is back
    os.kill(pids[4], signal.SIGSTOP)
    for x in d.many(
        [dict(text=b"\x01nowhere", count=True, allow_missing=True)] * 20
    ):  # it may still have answered some
        assert set(x["missing"]) <= set(dead) and all(w == reason(p) for p, w in x["missing"].items()), (
            i,
            x["missing"],
        )

os.kill(pids[4], signal.SIGCONT)
for m in (1, kill):  # back at their old addresses
    listen[m] = serve._listen(ports[m])  # (another program can have the port for a while)
    pids[m] = start(m)
    listen[m].close()
up()
time.sleep(1)  # refused connections are tried again after half a second
for m in range(MACHINES):  # every server has to find the others again
    c.raw(b"\x01nowhere", count=True, allow_missing=True)
time.sleep(1)
all_shapes(lambda c: check(c, N // 5))
print("all back:", seen, flush=True)
for m in range(MACHINES):  # all workers of every server die
    for x in workers(m):
        os.kill(x, signal.SIGKILL)
all_shapes(lambda c: check(c, N // 5))
# a search that ends its workers loses only the piece that does it, and no other search
for _ in range(5):
    a = serve.Cluster(plan).raw(DEADLY, count=True, typed=True, allow_missing=True)  # typed: work.hpp does not do it
    assert a["missing"] == {5: "its process has ended"}, a["missing"]
    check(c, 20)
# a query that is larger than what a socket holds
q = {"any": [string(8), b"nowhere " * 500000], "count": True}
a, b = serve.Cluster(plan).raw(**q), S.raw(**q)
assert not a["missing"] and a["top"] == list(b["top"]) and a["events"] == b["events"], a["missing"]
stop = threading.Event()


def killer():
    q = random.Random(7)
    while not stop.wait(0.02):
        for x in q.sample(v, 1) if (v := workers(q.randrange(MACHINES))) else ():
            try:
                os.kill(x, signal.SIGKILL)
                seen["killed"] = seen.get("killed", 0) + 1
            except ProcessLookupError:
                pass


t = threading.Thread(target=killer)  # and one after the other while they search: no answer may show it (many
# more deaths would: a search that ended two workers on each machine is given up)
t.start()
try:
    all_shapes(lambda c: check(c, N // 5))
finally:
    stop.set()
    t.join()
print("workers killed all the time:", seen, flush=True)

# A folder that changed after the plan was made: a server that opens it then must not serve that piece under the numbers of
# the plan. The others that have it answer; without them it is named. An asker with a new plan is not answered by the old
del c
os.kill(pids[0], signal.SIGKILL)  # it has the pieces 0 and 5
P = Search(pieces[0]["index"], new_dir=pieces[0]["new_dir"], threads=2)
P.add([f"{work}/1.jsonl"], threads=2)
new = serve.with_states(plan)
listen[0] = serve._listen(ports[0])
pids[0] = start(0)
listen[0].close()
time.sleep(3)
want = S.raw("e", count=True, limit=400)
for _ in range(30):
    a = serve.Cluster(plan).raw("e", count=True, limit=400)
    assert (a["missing"], a["events"], a["top"]) == ({}, want["events"], list(want["top"])), a["missing"]
os.kill(pids[pieces[0]["on"][1]], signal.SIGKILL)
time.sleep(1)
for _ in range(30):
    a = serve.Cluster(plan).raw("e", count=True, allow_missing=True)["missing"]
    assert a.get(0) == "changed since the plan was made", a
try:
    serve.Cluster(new, 2).raw("e", count=True)
    raise AssertionError("answered for another plan")
except ConnectionError:
    pass
shutil.rmtree(work)
print("ok", seen)
