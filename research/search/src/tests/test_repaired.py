"""A server is started while files of a piece are damaged, and they are repaired while it runs, so that the folders look as
before (their times are those of the original, as rsync -a leaves them). The server has to search the piece again. Once in a
segment of the index and once in an added one; then the same with a piece that was open when it was damaged. python tests/test_repaired.py WORKDIR [SECONDS=100]"""

import json, os, shutil, signal, socket, sys, time

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders", H + "/ilogs_search/builders"]
import serve
from add import build
from search import Search

W, WAIT = os.path.realpath(sys.argv[1]), float((sys.argv[2:] or [100])[0])
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W, mode=0o700)


def logs(k):
    with open(f"{W}/{k}.jsonl", "w") as f:
        f.writelines(json.dumps({"text": f"common {k}.{i}", "metadata": {"session": k}}) + "\n" for i in range(50))
    return f"{W}/{k}.jsonl"


pieces = []
for i in range(3):
    os.makedirs(f"{W}/piece{i}")
    for s in (0, 1):
        build([logs(f"p{i}s{s}")], f"{W}/seg{i}{s}", 2, 0, (), several=True)
        os.symlink(f"{W}/seg{i}{s}", f"{W}/piece{i}/shard_{s}")
    S = Search(f"{W}/piece{i}", new_dir=f"{W}/new{i}")
    S.add(logs(f"p{i}new"), threads=2)
    pieces.append(dict(index=f"{W}/piece{i}", new_dir=f"{W}/new{i}", events=S.ix.ndocs(), on=[0]))
added = S.new[0][0]
with open(os.open(f"{W}/token", os.O_CREAT | os.O_WRONLY, 0o600), "wb") as f:
    f.write(os.urandom(32))
listen = socket.create_server(("127.0.0.1", 0))
plan = serve.with_states(
    dict(token=f"{W}/token", machines=[listen.getsockname()], ram=True, pieces=pieces, check_days=2e-5)
)
bad = {1: f"{W}/seg11/text.bin", 2: added + "/text.bin"}
kept = lambda f: f"{W}/{os.path.basename(os.path.dirname(f))}.good"


def damage(f):
    """a changed byte in another file of the same name, so that a server that has the good one open keeps that"""
    s = os.stat(os.path.dirname(f))
    os.rename(f, kept(f))
    shutil.copy2(kept(f), f)
    with open(f, "r+b") as o:
        o.seek(100)
        b = o.read(1)
        o.seek(100)
        o.write(bytes([b[0] ^ 1]))
    os.utime(os.path.dirname(f), ns=(s.st_atime_ns, s.st_mtime_ns))


for f in bad.values():
    damage(f)
if not (server := os.fork()):
    try:
        os.setpgid(0, 0)
        os.dup2(os.open(f"{W}/said.txt", os.O_CREAT | os.O_WRONLY | os.O_APPEND), 2)
        serve.run(plan, 0, workers=2, listening=listen)
    finally:
        os._exit(1)
try:
    c = serve.Cluster(plan, seconds=20)
    ask = lambda: c.raw("common", count=True, allow_missing=True)

    def wait(missing, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                a = ask()
                if set(a["missing"]) == missing and "loading" not in a["missing"].values():
                    assert a["events"] == 150 * (3 - len(missing)), a
                    return True
            except ConnectionError:
                pass
            time.sleep(0.2)
        return False

    assert wait({1, 2}, 100), "not up"
    time.sleep(12)  # it has looked at the damaged files twice
    left, took = {1, 2}, []
    for p, f in bad.items():
        d = os.path.dirname(f)
        s, t = os.stat(d), time.monotonic()
        os.rename(kept(f), f)
        os.utime(d, ns=(s.st_atime_ns, s.st_mtime_ns))
        left -= {p}
        assert wait(left, WAIT), f"piece {p} is whole again, and the server does not see it"
        took.append(round(time.monotonic() - t, 1))
    f = f"{W}/seg01/text.bin"  # of piece 0, which was open all the time
    d = os.path.dirname(f)
    for again in range(2):
        damage(f)
        assert wait({0}, WAIT), "the check does not see that piece 0 is damaged"
        time.sleep(12)
        s, t = os.stat(d), time.monotonic()
        os.rename(kept(f), f)
        os.utime(d, ns=(s.st_atime_ns, s.st_mtime_ns))
        assert wait(set(), WAIT), "piece 0, which was open, is whole again, and the server does not see it"
        took.append(round(time.monotonic() - t, 1))
finally:
    os.killpg(server, signal.SIGKILL)
    os.waitpid(server, 0)
shutil.rmtree(W)
print("ok, seen after", took, "s")
