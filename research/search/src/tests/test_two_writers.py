"""Several Search objects, here and in other processes, that write to one index: what add() returned for is never missing for
a new Search, what delete() returned for never comes back, and a Search that does not know the last state raises Changed and
changes nothing. python tests/test_two_writers.py INDEX WORK"""

import contextlib, fcntl, json, os, random, shutil, subprocess, sys, threading

H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H + "/..", H + "/../ilogs_search/builders", H + "/../ilogs_search/builders"]
import add
from search import Changed, Search

index, W = sys.argv[1:3]
D = W + "/new"


def log(k, n=50):
    f = f"{W}/{k}.jsonl"
    with open(f, "w") as o:
        for i in range(n):
            print(json.dumps({"text": f"zq{k}zq number {i}", "source": "s", "session": k}), file=o)
    return f


def do(S, what):
    """add:K | delete:K | merge: | drop:"""
    kind, k = what.split(":")
    if kind == "add":
        S.add(log(k), threads=2)
    elif kind == "delete":
        S.delete(text=f"zq{k}zq")
    else:
        S.merge(threads=2, drop=kind == "drop")


def attempt(S, what):
    """done, or refused with nothing changed in memory"""
    before = S.ix, S.new, S.dead, S.groups, S.table
    try:
        do(S, what)
        return "done"
    except Changed:
        assert (S.ix, S.new, S.dead, S.groups, S.table) == before
        return "refused"


if len(sys.argv) > 3 and sys.argv[3] == "one":  # another process: one change, when it is told to
    S = Search(index, new_dir=D)
    print("open", flush=True)
    sys.stdin.readline()
    print(attempt(S, sys.argv[4]))
    sys.exit()
if len(sys.argv) > 3:  # another process: many changes, each until it is done
    me, rng = sys.argv[4], random.Random(int(sys.argv[4]))
    S, mine = Search(index, new_dir=D), []
    for i in range(12):
        kind = rng.choice(("add", "add", "add", "delete", "merge", "drop"))
        k = f"{me}x{i}" if kind == "add" else rng.choice(mine) if kind == "delete" and mine else ""
        if kind == "delete" and not k:
            continue
        while True:
            try:
                r = attempt(S, f"{kind}:{k}")
            except Exception:  # its files can be gone only if another one has merged them
                with contextlib.suppress(Changed):
                    S._unchanged()
                    raise
                r = "refused"
            if r == "done":
                break
            while True:  # a merge between reading state.json and opening what it names
                try:
                    S = Search(index, new_dir=D)
                    break
                except Exception:
                    state = open(D + "/state.json", "rb").read()
                    if all(os.path.exists(d) for d, _ in json.loads(state)["segments"]):
                        continue
        if kind == "add":
            mine.append(k)
            print("+" + k, flush=True)
        elif kind == "delete":
            mine.remove(k)
            print("-" + k, flush=True)
    sys.exit()


def fresh():
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)


def begin():
    fresh()
    S = Search(index, new_dir=D)
    do(S, "add:q")
    do(S, "add:r")
    return {"q": 50, "r": 50}


def check(want, what):
    S = Search(index, new_dir=D)
    got = {k: S.count(f"zq{k}zq") for k in want}
    assert got == want, (what, got, want)
    assert S.ix.ndocs() - len(S.dead) == base + sum(want.values()), what
    folders = {x for x in os.listdir(D) if os.path.isdir(f"{D}/{x}") and not x.endswith(".prep")}
    assert folders == {os.path.basename(d) for d, _ in S.new}, (what, "folders that no segment uses")
    return S


def after(want, what):
    kind, k = what.split(":")
    if kind in ("add", "delete"):
        want[k] = 50 if kind == "add" else 0


base = Search(index, new_dir=W + "/none").ix.ndocs()
kinds = ("add:a", "delete:q", "merge:", "drop:")
for a in kinds:
    for b in ("add:b", "delete:r", "merge:", "drop:"):
        for other in (False, True):
            want = begin()
            A = Search(index, new_dir=D)
            if other:
                p = [sys.executable, os.path.abspath(__file__), index, W, "one", b]
                p = subprocess.Popen(p, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
                assert p.stdout.readline() == "open\n"
            else:
                B = Search(index, new_dir=D)
            do(A, a)
            after(want, a)
            r = p.communicate("\n")[0].strip() if other else attempt(B, b)
            assert r == "refused", (a, b, other, r)
            S = check(want, (a, b, other))
            known = S.known
            assert attempt(S, b) == "done"  # opened again, it can
            after(want, b)
            if S.known != known:  # (a merge of one segment changes nothing)
                assert attempt(A, "add:c") == "refused"  # and now the first one is behind
            check(want, (a, b, other, "again"))
print("one after the other: ok", flush=True)

want = begin()  # a Search from before the first state.json
shutil.rmtree(D)
A, B = Search(index, new_dir=D), Search(index, new_dir=D)
do(A, "add:a")
assert attempt(B, "add:b") == "refused"
check({"a": 50, "b": 0}, "no state")
print("no state.json at first: ok", flush=True)

build = add.build
for held, whole in (
    ("merge:", "add:b"),
    ("drop:", "add:b"),
    ("add:b", "merge:"),
    ("add:b", "drop:"),
    ("add:b", "add:a"),
):
    want = begin()  # `held` has made its segment when `whole` begins, and writes its state after it
    A, B = Search(index, new_dir=D), Search(index, new_dir=D)
    there, go, r = threading.Event(), threading.Event(), []

    def slow(files, out, *a, **k):
        x = build(files, out, *a, **k)
        if threading.current_thread() is t:
            there.set()
            assert go.wait(300)
        return x

    add.build = slow
    t = threading.Thread(target=lambda: r.append(attempt(A, held)))
    t.start()
    assert there.wait(300)
    do(B, whole)
    go.set()
    t.join()
    add.build = build
    assert r == ["refused"], (held, whole, r)
    after(want, whole)
    check(want, (held, whole))
print("at the same time: ok", flush=True)

flock = fcntl.flock


def no_locks(*_):
    raise OSError("no locks here")


fcntl.flock = no_locks
want = begin()
A, B = Search(index, new_dir=D), Search(index, new_dir=D)
do(A, "add:a")
assert attempt(B, "merge:") == attempt(B, "add:b") == "refused"
check({**want, "a": 50}, "no locks")
fcntl.flock = flock
print("a file system without locks: ok", flush=True)

for turn in range(int(os.environ.get("TURNS", 3))):
    fresh()
    p = [[sys.executable, os.path.abspath(__file__), index, W, "many", str(10 * turn + i)] for i in range(4)]
    p = [subprocess.Popen(x, stdout=subprocess.PIPE, text=True) for x in p]
    want = {}
    for x in p:
        for line in x.communicate()[0].split():
            want[line[1:]] = 50 if line[0] == "+" else 0
        assert not x.returncode
    S = Search(index, new_dir=D)
    got = {k: S.count(f"zq{k}zq") for k in want}
    assert got == want, {k: (got[k], n) for k, n in want.items() if got[k] != n}
print("four processes at once: ok", flush=True)
shutil.rmtree(W)
print("all right")
