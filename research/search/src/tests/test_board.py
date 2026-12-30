"""The memory that a server shares with its workers (ilogs_search/board.hpp): workers that end while they write an answer
(test_board.cpp), and servers with few addresses (as after ulimit -v): they start with less room, answer as Search does,
and say so when a query or an answer has no room.   python tests/test_board.py FILES.jsonl.. WORKDIR"""

import json, os, resource, shutil, signal, socket, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE + "/..", HERE + "/../ilogs_search/builders"]
import serve
from add import build
from search import Search

*logs, work = sys.argv[1:]
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work, mode=0o700)
gcc = "g++ -O2 -march=native -std=c++17 -Wall -I. ../tests/test_board.cpp -lpthread -o".split()
subprocess.run([*gcc, work + "/board"], cwd=HERE + "/../ilogs_search", check=True)
for seed in range(1, 5):
    print(subprocess.check_output([work + "/board", str(seed), "5000"], text=True), end="")

build(logs, work + "/seg", 8, 300.0, (), several=True)
S = Search(work + "/seg", new_dir=work + "/new")
text = json.loads(open(logs[0], "rb").readline())["text"].encode()[:12]
queries = [dict(text=text), dict(text="e", count=True), dict(regex=r"\d+\.\d+", limit=30), dict(text="e", by="tool")]
every = S.ix.ndocs()


def serve_with(limit):
    """a server with so many bytes of addresses, or None if it did not start; what it said"""
    with open(work + "/token", "wb") as f:
        f.write(os.urandom(32))
    os.chmod(work + "/token", 0o600)
    listen = socket.create_server(("127.0.0.1", 0), backlog=64)
    piece = {"index": work + "/seg", "new_dir": work + "/new", "events": every, "on": [0]}
    plan = {"token": work + "/token", "machines": [listen.getsockname()], "pieces": [piece]}
    pid = os.fork()
    if not pid:
        try:
            os.dup2(os.open(work + "/said", os.O_CREAT | os.O_TRUNC | os.O_WRONLY), 2)
            if limit:
                resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
            serve.run(plan, 0, workers=4, listening=listen, threads=2)
        finally:
            os._exit(1)
    listen.close()
    return pid, plan


for limit, enough in (None, True), (2000 << 30, True), (100 << 30, True), (8 << 30, False):
    pid, plan = serve_with(limit)
    try:
        c = serve.Cluster(plan, seconds=20)
        for _ in range(400):
            try:
                if not c.raw("e", count=True, allow_missing=True)["missing"]:
                    break
            except OSError:
                c = serve.Cluster(plan, seconds=20)
            time.sleep(0.05)
        errors = []
        for q in (dict(text="", limit=every), dict(any=["x" * 300000 + str(i) for i in range(2)])):  # 300 KB, 600 KB
            try:
                a, b = c.raw(**q), S.raw(**q)
                assert a["top"] == b["top"] and not a["missing"], (limit, len(a["top"]), len(b["top"]))
            except RuntimeError as e:
                errors.append(str(e))
        for q in queries * 20:  # after these it works as before
            a, b = c.raw(**q), S.raw(**q)
            assert a["top"] == b["top"] and not a["missing"], (limit, q)
            assert a["events"] == b["events"] or not q.get("count"), (limit, q)
        assert (not errors) if enough else len(errors) == 2, (limit, errors)
        said = open(work + "/said").read().splitlines()
        assert len(said) == (limit is not None), said
        print("addresses:", limit and f"{limit >> 30} GB", "| said:", *said, "| errors:", errors)
    finally:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
shutil.rmtree(work)
print("ok")
