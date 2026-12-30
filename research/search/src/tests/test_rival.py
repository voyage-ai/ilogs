"""Two machines have the same two pieces (serve.py): piece 0 is damaged on both, piece 1 only on machine 0, which finds that by
reading, and later than machine 1, which was asked as a rival, has answered. Only piece 0 may be missing then: the good copy of
piece 1 has been read. python tests/test_rival.py FOLDER [TURNS]"""

import json, os, random, shutil, signal, socket, sys, threading, time

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders"]
os.environ["ILOGS_COMPARE_AGAIN"] = "2"  # pages that were compared before are compared again soon
import serve
from add import build

W, TURNS = sys.argv[1], int((sys.argv[2:] or [4])[0])
N = 500
# held in memory (Region::open_whole), or read when the segment is opened
WHOLE = {"cols.bin", "cols.vals", "scores.bin", "peaks.bin", "open.bin", "doff.bin", "swarm.bin", "swarm.vals", "sess.bin",
         "calls.bin", "meta.zix", "sums.bin"}  # fmt: skip
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W, mode=0o700)
r = random.Random(1)
words = ["".join(r.choices("abcdefgh", k=r.randint(2, 8))) for _ in range(3000)]
for i in (0, 1):
    with open(f"{W}/{i}.jsonl", "w") as f:
        for _ in range(N):
            f.write(json.dumps({"text": "every " + " ".join(r.choices(words, k=60)), "source": "s"}) + "\n")
    build([f"{W}/{i}.jsonl"], f"{W}/good{i}", 8, several=True)
with open(os.open(f"{W}/token", os.O_CREAT | os.O_WRONLY, 0o600), "wb") as f:
    f.write(os.urandom(32))
said = open(f"{W}/said.txt", "ab", buffering=0)  # what the servers say
q = dict(text="every", count=True, limit=5)


def family(pid):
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


def turn():
    listen = [socket.create_server(("127.0.0.1", 0)) for _ in (0, 1)]
    ports, pids = [s.getsockname() for s in listen], []
    for m in (0, 1):
        shutil.rmtree(f"{W}/m{m}", ignore_errors=True)
        for i in (0, 1):
            shutil.copytree(f"{W}/good{i}", f"{W}/m{m}/p{i}")
    os.remove(f"{W}/m1/p0/hdr.bin")

    def plan(m):
        pieces = [dict(index=f"{W}/m{m}/p{i}", events=N, on=[0, 1]) for i in (0, 1)]
        return dict(token=W + "/token", machines=ports, ram=False, check_days=30, pieces=pieces)

    try:
        for m in (0, 1):
            if not (p := os.fork()):
                try:
                    os.dup2(said.fileno(), 2)
                    serve.run(plan(m), m, workers=2, listening=listen[m])
                finally:
                    os._exit(1)
            pids.append(p)
        for _ in range(600):
            time.sleep(0.05)
            try:
                a = serve.Cluster(plan(0), seconds=3).raw(allow_missing=True, **q)
            except ConnectionError:  # none of them is up yet, on a busy machine
                continue
            if not a["missing"]:
                break
        assert not a["missing"] and a["events"] == 2 * N, ("not up", a["missing"])
        for _ in range(60):  # how long a search usually takes: a later one gets a rival
            serve.Cluster(plan(0), seconds=3).raw(allow_missing=True, **q)
        workers = family(pids[0])[1:]
        tell(workers, signal.SIGSTOP)
        time.sleep(0.2)
        for i in (0, 1):
            for f in set(os.listdir(f"{W}/m0/p{i}")) - WHOLE:
                with open(f"{W}/m0/p{i}/{f}", "r+b") as o:
                    for at in range(100, os.path.getsize(o.name), 4096):
                        o.seek(at)
                        b = o.read(1)
                        o.seek(at)
                        o.write(bytes([b[0] ^ 1]))
        time.sleep(4.5)
        c, got = serve.Cluster(plan(0), seconds=20), []
        c.bad = {1: time.monotonic() + 100}  # it asks machine 0
        t = threading.Thread(target=lambda: got.append(c.raw(allow_missing=True, **q)))
        t.start()
        time.sleep(1)
        tell(workers, signal.SIGCONT)
        t.join()
        return got[0]
    finally:
        for p in pids:
            tell(family(p), signal.SIGKILL)
            os.waitpid(p, 0)
        for s in listen:
            s.close()


rivals = 0
for _ in range(TURNS):
    a = turn()
    rivals += a["rivals"]
    # nothing is missing if the damage was not read
    assert a["missing"] in ({}, {0: serve.WHY[1]}), a["missing"]
    assert a["events"] == 2 * N - a["missing_events"] and a["missing_events"] == N * len(a["missing"]), a
assert rivals, "no search got a rival: this has tested nothing"
shutil.rmtree(W)
print("ok", TURNS, "turns,", rivals, "with a rival")
