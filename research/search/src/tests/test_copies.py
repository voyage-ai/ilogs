"""Damaged files, dead and stopped servers (serve.py): every machine has files of its own, each piece is on two or three
of them, and while clients search all the time files are damaged, cut off and removed, servers and workers killed and
stopped, repaired and started again. As long as one good copy of a piece is there every answer must be that of an
undamaged Search. With no good copy there must be an error that names the piece and its events, or with allow_missing
the answer of the others. Last a check in the background has to find damage that no search has read.
  SEED=1 python tests/test_copies.py FILE.jsonl WORKDIR [ROUNDS]     FILE.jsonl: logs; RAM=1: files held in memory, which
  are compared when they are opened: then damage comes before that, or the check has to find it"""

import atexit, json, os, random, re, shutil, signal, socket, sys, time

sys.path[:0] = [d := os.path.dirname(os.path.abspath(__file__)) + "/..", d + "/ilogs_search/builders"]
os.environ["ILOGS_COMPARE_AGAIN"] = "8"  # damage of pages that were compared is seen soon (PERIOD)
import serve
from add import build
from search import Search

logs, work = sys.argv[1:3]
ROUNDS = int(sys.argv[3]) if len(sys.argv) > 3 else 12
RAM = bool(os.environ.get("RAM"))
r = random.Random(int(os.environ.get("SEED", 1)))
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work, mode=0o700)
MACHINES, PIECES, CLIENTS = 5, 7, 4
PERIOD = 8  # seconds after which a page that was compared is compared again (Disk::tick)
# These files are held in memory and compared when they are opened (Region::open_whole), as their readers do not say
# what they read. Damage on the disk later harms no answer; the check in the background finds it
WHOLE = {"cols.bin", "cols.vals", "scores.bin", "peaks.bin", "open.bin", "doff.bin", "swarm.bin", "swarm.vals", "sess.bin",
         "calls.bin", "meta.zix"}  # fmt: skip
PATIENCE = 200  # seconds for a server to start or to see a repair, where many tests run at once
seen = {}
serve.LOOK = 0.3  # a repaired copy is seen sooner

lines = open(logs, "rb").read().splitlines(keepends=True)[:3500]
cuts = [0] + sorted(r.sample(range(30, len(lines)), 2 * PIECES - 1)) + [len(lines)]
for i in range(2 * PIECES):
    open(f"{work}/{i}.jsonl", "wb").writelines(lines[cuts[i] : cuts[i + 1]])
    build([f"{work}/{i}.jsonl"], f"{work}/good/seg{i}", 8, 300.0, ("phishing", "cyber"), several=True)
on = [r.sample(range(MACHINES), r.choice([2, 2, 3])) for _ in range(PIECES)]


def several(root, name, segments):
    """as Search leaves a folder of added segments: the first is the index"""
    os.makedirs(f"{root}/{name}", exist_ok=True)
    x = {"segments": [[f"{root}/seg{i}", []] for i in segments[1:]], "deleted": []}
    json.dump(x, open(f"{root}/{name}/state.json", "w"))
    return f"{root}/seg{segments[0]}", f"{root}/{name}"


index, new = several(f"{work}/good", "all", range(2 * PIECES))
S = Search(index, new_dir=new, threads=4)
with open(os.open(f"{work}/token", os.O_CREAT | os.O_WRONLY, 0o600), "wb") as f:
    f.write(os.urandom(32))
# An address of its own: the connections of other programs go out from 127.0.0.1, so none of them can take a port of a
# server while that is started again
HOST = "127.%d.%d.%d" % (64 + (os.getpid() >> 16 & 63), os.getpid() >> 8 & 255, os.getpid() & 255)
listen = [socket.create_server((HOST, 0)) for _ in range(MACHINES)]
ports = [s.getsockname() for s in listen]
for s in listen:
    s.close()


def files(m, p):
    """machine m gets the files of piece p as they were built"""
    for i in (2 * p, 2 * p + 1):
        shutil.rmtree(f"{work}/m{m}/seg{i}", ignore_errors=True)
        shutil.copytree(f"{work}/good/seg{i}", f"{work}/m{m}/seg{i}")
    return several(f"{work}/m{m}", f"piece{p}", (2 * p, 2 * p + 1))


def plan(m):
    """the plan as machine m has it: there the files are its own ones"""
    x = [dict(index=f"{work}/m{m}/seg{2 * p}", new_dir=f"{work}/m{m}/piece{p}", events=cuts[2 * p + 2] - cuts[2 * p],
              on=on[p]) for p in range(PIECES)]  # fmt: skip
    return dict(token=f"{work}/token", machines=ports, pieces=x, ram=RAM, check_days=DAYS)


DAYS = 30
pids, good = {}, {p: set(on[p]) for p in range(PIECES)}
said = open(f"{work}/said.txt", "ab", buffering=0)  # what the servers say


def start(m):
    if not (pid := os.fork()):
        try:
            os.dup2(said.fileno(), 2)
            serve.run(plan(m), m, workers=4)
        finally:
            os._exit(1)
    pids[m] = pid


def family(pid):
    """a process and all that it made"""
    v = [pid]
    for x in v:
        try:
            v += map(int, open(f"/proc/{x}/task/{x}/children").read().split())
        except OSError:
            pass
    return v


def tell(v, how):
    for x in v:
        try:
            os.kill(x, how)
        except ProcessLookupError:
            pass


def end(m):
    if m in pids:
        tell(family(pids[m]), signal.SIGKILL)
        os.waitpid(pids.pop(m), 0)


test = os.getpid()
atexit.register(lambda: os.getpid() == test and [end(m) for m in list(pids)])


def up():
    """waits until all pieces have answered, those without a good copy with their reason"""
    t = time.monotonic()
    while time.monotonic() < t + PATIENCE:
        try:
            a = serve.Cluster(plan(0), seconds=2).raw("e", count=True, allow_missing=True)
            lost = {p for p in good if not good[p] & pids.keys()}
            # (loading: a busy server has not come to see yet that its copy is damaged)
            if set(a["missing"]) <= lost and "loading" not in a["missing"].values():
                seen["longest start"] = max(seen.get("longest start", 0), round(time.monotonic() - t, 1))
                return
        except ConnectionError:
            pass
        time.sleep(0.05)
    raise AssertionError(("not up", a["missing"], good))


class Own:
    """AskHead as from another server: then a server says how its own copies are and asks nobody else (Job::here)"""

    pack = staticmethod(lambda *a, real=serve.ASK.pack: real(*a[:3], 1, *a[4:]))


def not_ready(m):
    """pieces of which the running server m has a good copy that it cannot search yet, with its reason"""
    head, serve.ASK = serve.ASK, Own
    try:
        c = serve.Cluster({**plan(0), "machines": [ports[m]]}, seconds=2)
        return c.raw("e", count=True, allow_missing=True, pieces=[p for p in good if m in good[p]])["missing"]
    except ConnectionError as e:
        return {-1: str(e)}
    finally:
        serve.ASK = head


def settled(m):
    """Waits until the other servers can search all their good copies: m is about to go or to stand still. That up() got
    answers is not enough, as they may have come from m, while the server that has the only other copy still loads it:
    on a busy machine that takes seconds after a start or after its workers were killed"""
    t = time.monotonic()
    for o in pids.keys() - {m}:
        while (x := not_ready(o)) and any(o in good[p] for p in good):
            assert time.monotonic() < t + PATIENCE, ("not ready", o, x, good)
            time.sleep(0.05)
    seen["longest wait for a copy"] = max(seen.get("longest wait for a copy", 0), round(time.monotonic() - t, 1))


# ---- searches and their answers
texts = [json.loads(x)["text"].encode() for x in r.sample(lines, 400)]


def string(most=12):
    t = r.choice(texts)
    a = r.randrange(max(1, len(t) - most))
    return t[a : a + r.randint(1, most)]


def query():
    c, q = r.random(), {}
    if c < 0.6:
        q["text"] = [string() for _ in range(r.choice([1, 1, 2]))]
    elif c < 0.7:
        q["any"] = [string(), string()]
    elif c < 0.85:
        q["regex"] = r.choice([rb"\d+\.\d+", rb"[a-z]+_[a-z]+", rb"err\w*", re.escape(re.sub(rb"[^ -~]", b"", string(5))) + rb"\w"])  # fmt: skip
    if r.random() < 0.15:
        q["ignore_case"] = True
    if r.random() < 0.3:
        q["where"] = r.choice([["tool", "Eq", "Bash"], ["role", "Eq", "assistant"], ["phishing", "Gte", 0.01]])
    q["limit"] = r.choice([0, 1, 10, 10, 10, 50, 400])
    c = r.random()
    if c < 0.3:
        q["count"] = True
    elif c < 0.45:
        q["by"] = r.choice(["tool", "role"])
    elif c < 0.6:
        q["rank"] = r.choice(["phishing", "cyber", "time"])
    return q


KEYS = "top", "scores", "events", "groups"


def answer(a, q):
    a = {k: a.get(k) for k in KEYS}
    if not (q.get("count") or q.get("by")):
        a["events"] = None
    return json.loads(json.dumps(a))


Q = [query() for _ in range(300)]
W = []
for _ in range(60):
    w = list(dict.fromkeys(x.lower() for x in re.findall(r"\w\w+", r.choice(texts).decode("utf-8", "replace"))))
    W.append(w[: r.randint(1, 4)] or ["the"])
want = [answer(S.raw(**q), q) for q in Q]
want_words = [{k: list(x[k]) for k in ("top", "scores", "df")} for x in (S.rank_raw(w) for w in W)]


def client(n, stop, out):
    """compares answers until there is a file `stop`"""
    c, x = random.Random(n), dict(answers=0, wrong=[], errors=[], worst=0.0)
    C = [serve.Cluster(plan(0), seconds=20, fan=f, wave=w) for f, w in ((16, 1), (2, 1), (0, 0))]
    while not os.path.exists(stop):
        t = time.monotonic()
        try:
            if c.random() < 0.1:
                i = c.randrange(len(W))
                a = c.choice(C).rank_raw(W[i])
                ok = all(list(a[k]) == want_words[i][k] for k in ("top", "scores", "df"))
            else:
                i = c.randrange(len(Q))
                ok = answer(c.choice(C).raw(**Q[i]), Q[i]) == want[i]
            x["answers"] += 1
            if not ok:
                x["wrong"].append((time.monotonic(), i))
        except Exception as e:
            x["errors"].append((time.monotonic(), f"{type(e).__name__}: {e}"[:300]))
        x["worst"] = max(x["worst"], time.monotonic() - t)
    x["again"] = sum(y.again for y in C)
    json.dump(x, open(out, "w"))


def searching(rounds):
    """rounds() while clients search; how many answers they got: all right"""
    stop, out, v = f"{work}/stop", f"{work}/out", []
    if os.path.exists(stop):
        os.remove(stop)
    for n in range(CLIENTS):
        v.append(os.fork())
        if not v[-1]:
            try:
                client(r.randrange(1 << 30) + n, stop, f"{out}{n}")
            finally:
                os._exit(0)
    try:
        rounds()
    finally:
        open(stop, "w").close()
        for x in v:
            os.waitpid(x, 0)
    x = [json.load(open(f"{out}{n}")) for n in range(CLIENTS)]
    for y in x:
        bad = y["wrong"], y["errors"]
        assert bad == ([], []), ([(len(v), v[:3]) for v in bad], did, on)
    seen["asked once more"] = seen.get("asked once more", 0) + sum(y["again"] for y in x)
    return sum(y["answers"] for y in x), max(y["worst"] for y in x)


# ---- faults
did = []


def damage(m, p, how, live=False):
    """one file of a piece on machine m; live: its server has it open"""
    d, at = f"{work}/m{m}/seg{2 * p + r.randrange(2)}", os.path.getsize(f"{work}/said.txt")
    v = [f for f in sorted(os.listdir(d)) if os.path.getsize(f"{d}/{f}") and f != "sums.bin"]
    if live and how != "remove" and os.environ.get("WHOLE") == "0":
        v = [f for f in v if f not in WHOLE]
    f = f"{d}/{r.choices(v, [os.path.getsize(f'{d}/{f}') for f in v])[0] if r.random() < 0.7 else r.choice(v)}"
    n = os.path.getsize(f)
    if how == "remove":
        os.remove(f)
    elif how == "cut":
        os.truncate(f, r.randrange(n))
    else:
        with open(f, "r+b") as o:
            share = r.choice([0.01, 0.3, 1.0])
            for a in range(0, n, 4096):
                if a == 0 or r.random() < share:
                    o.seek(x := r.randrange(a, min(n, a + 4096)))
                    b = o.read(1)
                    o.seek(x)
                    o.write(bytes([b[0] ^ 1 << r.randrange(8)]))
    good[p].discard(m)
    damaged_at.setdefault((m, p), at)
    did.append((round(time.monotonic(), 1), how, m, p, os.path.basename(f)))


def noticed(m, p):
    """has the server m said that its copy of piece p is damaged? It does not look for a repair before"""
    x = open(f"{work}/said.txt").read()[damaged_at.get((m, p), 0) :]
    return bool(re.search(rf"/m{m}/seg({2 * p}|{2 * p + 1})/[^\n]* (is damaged|is missing)", x))


def repaired_alive(m, bad):
    """these pieces get their files back while server m runs: it has to find them itself"""
    at = os.path.getsize(f"{work}/said.txt")
    for p in bad:
        files(m, p)
    t = time.monotonic()
    while time.monotonic() < t + PATIENCE:
        x = re.findall(r"these pieces are whole again: \[([\d, ]+)\]", open(f"{work}/said.txt").read()[at:])
        if set(bad) <= {int(i) for y in x for i in y.split(",")}:
            seen["longest repair"] = max(seen.get("longest repair", 0), round(time.monotonic() - t, 1))
            return time.sleep(0.6)
        time.sleep(0.1)
    raise AssertionError((f"machine {m} does not see that {bad} are whole again", open(f"{work}/said.txt").read()[at:]))


damaged_at = {}


def next_period():
    time.sleep(PERIOD - time.monotonic() % PERIOD + 0.05)


def spare():
    """a machine that can be stopped, as others have good copies of all that it has, and one of its pieces"""
    v = [(m, p) for p in good for m in good[p] if all_good_without(m)]
    return r.choice(v) if v else (None, None)


def rounds():
    for _ in range(ROUNDS):
        what = r.choice(["flip", "flip", "cut", "remove", "stop", "kill", "workers"])
        if what in ("flip", "cut", "remove"):
            m, p = spare()
            if m is None:
                what = "repair"
            else:
                settled(m)
                # A page that was compared a moment ago is believed until the period is over. A disk does not change
                # those that are in memory, and this test does (cutting a file off fills its last page with zeros): so
                # while the server stands still. Without that some answers of this period are WRONG
                all = family(pids[m])
                live = not RAM or what == "remove"
                if live and what in ("flip", "cut"):
                    tell(all, signal.SIGSTOP)
                elif not live:
                    end(m)
                for _ in range(r.choice([1, 1, 2])):
                    damage(m, p, what, live)
                if live and what in ("flip", "cut"):
                    next_period()
                    tell(all, signal.SIGCONT)
                elif not live:
                    start(m)
                    up()
                    time.sleep(0.6)  # so long the others do not try again to reach one that was down
        if what in ("stop", "kill"):
            v = [m for m in pids if all_good_without(m)]
            if not v:
                what = "repair"
            else:
                m = r.choice(v)
                settled(m)
                did.append((round(time.monotonic(), 1), what, m))
                if what == "stop":
                    x = family(pids[m])[: r.choice([1, 99])]  # only the one that passes messages on, or all
                    tell(x, signal.SIGSTOP)
                    time.sleep(r.choice([0.1, 2, 7]))
                    tell(x, signal.SIGCONT)
                else:
                    end(m)
                    time.sleep(r.choice([0.1, 2]))
                    start(m)
                    up()
                    time.sleep(0.6)
        if what == "workers":
            did.append((round(time.monotonic(), 1), what))
            for _ in range(10):
                tell(r.sample(v := family(pids[r.choice(list(pids))])[2:], min(len(v), 1)), signal.SIGKILL)
                time.sleep(0.05)
        if what == "repair":
            for m in range(MACHINES):
                bad = [p for p in good if m in on[p] and m not in good[p]]
                known = [p for p in bad if noticed(m, p)]
                if known and r.random() < 0.7:
                    repaired_alive(m, bad := known)
                    seen["repaired while it ran"] = seen.get("repaired while it ran", 0) + len(bad)
                elif bad and all_good_without(m):
                    settled(m)
                    end(m)
                    for p in bad:
                        files(m, p)
                    start(m)
                    up()
                    time.sleep(0.6)
                else:
                    continue
                for p in bad:
                    good[p].add(m)
                    damaged_at.pop((m, p))
            did.append((round(time.monotonic(), 1), "repair"))
        seen[what] = seen.get(what, 0) + 1
        time.sleep(r.uniform(0.2, 1.5))


def all_good_without(m):
    return all(good[p] - {m} for p in good)


for p in range(PIECES):
    for m in on[p]:
        files(m, p)
for m in range(MACHINES):
    start(m)
up()
time.sleep(2)  # the second copies too
n, worst = searching(rounds)
print(f"{n} answers right during {seen}; the longest took {worst:.2f} s", flush=True)

# ---- no good copy
p = r.randrange(PIECES)
for m in on[p]:  # also those with a damaged one: in memory it may be whole
    end(m)
    if m in good[p]:
        damage(m, p, r.choice(["cut", "remove"]))
    start(m)
time.sleep(1)
c = serve.Cluster(plan(0), seconds=20)
up()
events = cuts[2 * p + 2] - cuts[2 * p]
base = cuts[2 * p]
refused, t0 = 0, time.monotonic()
for q, w in zip(Q, want):
    a = c.raw(allow_missing=True, **q)
    while "loading" in a["missing"].values():  # until all copies were looked at, the damaged ones too
        assert time.monotonic() < t0 + 60, a["missing"]
        time.sleep(0.05)
        a = c.raw(allow_missing=True, **q)
    assert set(a["missing"]) <= {p}, a["missing"]
    if a["missing"]:
        assert a["missing_events"] == events and a["missing"][p] in serve.WHY[1:2], a["missing"]
        assert not any(base <= d < base + events for d in a["top"])
        try:
            while True:  # as above: one that still loads its damaged copy can be asked now
                try:
                    c.raw(**q)
                    raise AssertionError("a partial answer without a word")
                except serve.Missing as x:
                    if "loading" not in x.pieces.values():
                        raise
                    assert x.pieces.keys() == {p} and time.monotonic() < t0 + 60, x
                    time.sleep(0.05)
        except serve.Missing as x:
            assert x.pieces == a["missing"] and x.events == events and f"m0/seg{2 * p}" in str(x), x
        refused += 1
        full = S.raw(**{**q, "limit": len(lines), "count": not q.get("rank")})
        keep = [i for i, d in enumerate(full["top"]) if not base <= d < base + events]
        assert a["top"] == [full["top"][i] for i in keep][: q["limit"]]
        if q.get("count") or q.get("by"):
            assert a["events"] == len(keep)
    else:
        assert answer(a, q) == answer(S.raw(**q), q)
assert refused > 50
print(f"no good copy of a piece: {refused} of {len(Q)} searches refused, the others right", flush=True)

# ---- the check in the background: nobody searches
DAYS = 1e-5
for m in list(pids):
    end(m)
for p in good:
    for m in on[p]:
        files(m, p)
    good[p] = set(on[p])
for m in range(MACHINES):
    start(m)
up()
settled(None)  # what is damaged while it is loaded is found then, not by the check
hurt = {p: r.choice(on[p]) for p in r.sample(range(PIECES), 3)}
before = os.path.getsize(f"{work}/said.txt")
for p, m in hurt.items():
    damage(m, p, r.choice(["flip", "remove"]))
for _ in range(600):
    x = open(f"{work}/said.txt").read()[before:]
    if x.count("the check of piece ") >= len(hurt):
        break
    time.sleep(0.1)
time.sleep(0.3)
x = open(f"{work}/said.txt").read()[before:]
got = sorted(map(int, re.findall(r"the check of piece (\d+):", x)))
assert got == sorted(hurt), (got, hurt, x)
n, _ = searching(lambda: time.sleep(3))
print(f"the check found {len(hurt)} of {len(hurt)} damaged pieces and no other; then {n} answers right", flush=True)

# ---- they are repaired while the servers run, and then the only copies
for p, m in hurt.items():
    repaired_alive(m, [p])
p, m = next(iter(hurt.items()))
for o in set(on[p]) - {m}:
    end(o)
time.sleep(1)
left = [i for i in good if set(on[i]) & pids.keys()]
c, n = serve.Cluster(plan(0), seconds=20), 0
for q, w in zip(Q, want):
    a = c.raw(allow_missing=True, **q)
    assert not set(a["missing"]) & set(left), (a["missing"], left)
    if not a["missing"]:
        assert answer(a, q) == w
        n += 1
print(f"{len(hurt)} pieces repaired while the servers ran; {n} answers with them right", flush=True)
for m in list(pids):
    end(m)
shutil.rmtree(work)
print("ok")
