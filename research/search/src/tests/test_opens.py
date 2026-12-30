"""An index is opened while another process adds and merges all the time: by Search, in memory and from the disk, and by servers
(serve.py) that start during a merge. No error, no warning, and all events are there. python tests/test_opens.py FOLDER [SECONDS]"""

import json, multiprocessing, os, random, shutil, signal, socket, sys, time, warnings

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders"]
import serve
from add import build
from search import Search

W, SECONDS = sys.argv[1], float((sys.argv[2:] or [8])[0])
N, PIECES, STARTS = 50, 6, 3
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W, mode=0o700)
fork = multiprocessing.get_context("fork")


def log(k):
    with open(f"{W}/{k}.jsonl", "w") as f:
        for i in range(N):
            f.write(json.dumps({"text": f"only{k}x number {i}", "source": "s"}) + "\n")
    return f.name


build([log("base")], f"{W}/index", 4, several=True)


def opener(n, end, out):
    done, bad = 0, []
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        while time.time() < end:
            try:
                S = Search(f"{W}/index", new_dir=f"{W}/new", ram=n % 2 == 0)
                got = [S.count(f"only{k}x") for k in ("base", "q", "r")]
                if got != [N] * 3 or not all(all(x) for x in S.ix.contents):
                    bad.append(got)
                done += 1
            except Exception as e:
                bad.append(f"{type(e).__name__}: {e}")
    out.put((done, bad[:3], [str(x.message) for x in said][:3]))


S = Search(f"{W}/index", new_dir=f"{W}/new")
S.add(log("q"), threads=4)
S.add(log("r"), threads=4)
S.tabulate()
out, end = fork.Queue(), time.time() + SECONDS
procs = [fork.Process(target=opener, args=(n, end, out)) for n in range(4)]
for p in procs:
    p.start()
merges = 0
while time.time() < end:
    S.add(log(f"z{merges}"), threads=4)
    S.merge(threads=4)
    merges += 1
    if merges % 3 == 0:
        S.tabulate(new=True)
got = [out.get(timeout=300) for _ in procs]
for p in procs:
    p.join()
assert not any(b or w for _, b, w in got), got
print("opened", sum(n for n, _, _ in got), "times during", merges, "merges", flush=True)

# ---- servers that start while all their pieces are merged
with open(os.open(f"{W}/token", os.O_CREAT | os.O_WRONLY, 0o600), "wb") as f:
    f.write(os.urandom(32))


def merge(i, wait):
    time.sleep(wait)
    Search(f"{W}/index", new_dir=f"{W}/n{i}").merge(threads=2)


took = 1.0
for turn in range(STARTS):
    for i in range(PIECES):
        shutil.rmtree(f"{W}/n{i}", ignore_errors=True)
        A = Search(f"{W}/index", new_dir=f"{W}/n{i}")
        A.add(log("a"), threads=4)
        A.add(log("b"), threads=4)
    pieces = [dict(index=f"{W}/index", new_dir=f"{W}/n{i}", events=3 * N, on=[0]) for i in range(PIECES)]
    s = socket.create_server(("127.0.0.1", 0))
    plan = dict(token=f"{W}/token", machines=[s.getsockname()], ram=turn % 2 == 0, check_days=1e-5, pieces=pieces)
    procs = [fork.Process(target=merge, args=(i, random.random() * 0.5)) for i in range(PIECES)]
    t = time.time()
    for p in procs:
        p.start()
    time.sleep(random.random() * took)
    if not (pid := os.fork()):
        try:
            os.setpgid(0, 0)
            serve.run(plan, 0, workers=2, listening=s)
        finally:
            os._exit(1)
    try:
        for p in procs:
            p.join()
            assert not p.exitcode
        took = time.time() - t
        for _ in range(600):
            a = serve.Cluster(plan, seconds=3).raw("number", count=True, allow_missing=True)
            if "loading" not in a["missing"].values():
                break
            time.sleep(0.05)
        end = (
            time.time() + 3
        )  # its check of all files goes round meanwhile: those that a merge has replaced are not damaged
        while time.time() < end:
            a = serve.Cluster(plan, seconds=3).raw("number", count=True, allow_missing=True)
            assert not a["missing"] and a["events"] == 3 * N * PIECES, a
            time.sleep(0.05)
    finally:
        os.killpg(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        s.close()
print(STARTS, "servers started during merges")
shutil.rmtree(W)
print("ok")
