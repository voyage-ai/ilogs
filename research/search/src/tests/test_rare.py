"""Rare cases that went wrong once, each on a small index: python tests/test_rare.py FOLDER"""

import contextlib, glob, json, math, os, pickle, random, re, resource, shutil, signal, socket, struct, subprocess, sys, time, warnings

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders"]
import prepare, serve
from add import build
from search import Search, merge_routes

W = os.path.abspath(sys.argv[1])
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)


def logs(name, texts):
    with open(f"{W}/{name}.jsonl", "w") as f:
        for i, t in enumerate(texts):
            f.write(json.dumps({"text": t, "metadata": {"source": "x", "session": str(i // 9)}}) + "\n")
    return f"{W}/{name}.jsonl"


def segment(name, texts, scores=()):
    return build([logs(name, texts)], f"{W}/{name}", 4, 0, scores, several=True)[0]


# Events without text that follow each other: their separators stood for a string that is nowhere, and so they matched
# what looks around and can not match
E = ["", "", "zz qq", "", "", "", "a=b", "zzqq 1", ""] * 9 + [
    'the quick brown fox jumps over 13 lazy dogs: "synonym", cut'
] * 3
segment("empty", E)
S = Search(W + "/empty")
for x in (
    r"\s(?<!ut)onym",
    r"(?=^)^\"\: ",
    r"zzqq(?! 1$)",
    r"zz(?! $)qq",
    r"\s(?<!ut)qq",
    r"a(?!=c$)",
    r"b(?<!^b)$",
):
    want = [i for i, t in enumerate(E) if re.search(x, t)]
    assert sorted(S.raw(regex=x, limit=1000)["top"]) == want, x

# A search with a regular expression meets the events with line breaks apart from the others. A ranking after it with the
# same filter, which is kept, has to find them again
segment(
    "lines",
    ['{"role": "user",%s"timestamp": %d}' % ("\n" if i % 7 == 1 else " ", 1782864000 + i) for i in range(300)],
    ["phishing"],
)
q = {"where": ["role", "NotEq", "tool"], "limit": 20, "rank": "time"}
want = list(Search(W + "/lines").raw(**q)["top"])
S = Search(W + "/lines")
S.raw(regex="^", where=q["where"], limit=0, count=True)
assert want == list(S.raw(**q)["top"]) == list(range(299, 279, -1))

# A segment that is built where another one was built before holds its own events only, however large the files are
for name, pad in (("small", 5), ("large", 6000)):
    for word, n in (("first", 1700), ("other", 1500)):
        parts = segment(
            name,
            [json.dumps({"role": word, "content": f"{word} {i} " + "ab " * pad}) for i in range(n)],
        )
    S = Search(f"{W}/{name}")
    assert (S.ix.ndocs(), S.count("first"), S.count("other")) == (1500, 0, 1500), name
assert len(parts) > 1, "not large"

# The events with the highest values among the matches of an expression, on a segment with so many zones of 4096 events
# that the candidates are sorted more than 29 times: matches with low values were missing (ILOGS_RX_STEPS: small steps)
times = [1782864000 + 3600 * (i * 7919 % 1009) for i in range(45 * 4096)]
texts = [
    json.dumps({"role": "tool" if i % 7 == 1 else "user", "timestamp": t, "content": x})
    for i, t in enumerate(times)
    for x in ["x" * 21 if i % 97 == 5 else f"{i % 9},"]
]
segment("zones", texts)
tests = [(x, w, k) for x in ('"x{21}"', '"[0-4],"}$') for w in (None, ["role", "Eq", "tool"]) for k in (10, 300, 10**6)]
code = """import json, sys; from search import Search; S = Search(sys.argv[1])
for x, w, k in json.loads(sys.argv[2]):
    print(*S.raw(regex=x, where=w, rank="time", limit=k)["top"])"""
for steps in ("0", "5", "300"):
    env = {**os.environ, "PYTHONPATH": f"{H}:{H}/ilogs_search", "ILOGS_RX_STEPS": steps}
    got = subprocess.run(
        [sys.executable, "-c", code, W + "/zones", json.dumps(tests)],
        env=env,
        stdout=-1,
        check=True,
    )
    for (x, w, k), line in zip(tests, got.stdout.decode().split("\n")):
        want = [i for i, t in enumerate(texts) if (not w or i % 7 == 1) and re.search(x, t)]
        want.sort(key=lambda i: (-times[i], -i))
        assert list(map(int, line.split())) == want[:k], (steps, x, w, k)

# The same search many times: when the time for the first look at an expression was over before its first step, a match at
# the end of an event was looked for in the next event, in about one of 800 searches
code = """import sys; from search import Search; S = Search(sys.argv[1])
print({tuple(S.raw(regex=sys.argv[2], where=["role", "Eq", "tool"], rank="time", limit=10)["top"]) for _ in range(2000)})"""
x = '"[0-4],"}$'
want = [i for i, t in enumerate(texts) if i % 7 == 1 and re.search(x, t)]
want.sort(key=lambda i: (-times[i], -i))
env = {**os.environ, "PYTHONPATH": f"{H}:{H}/ilogs_search", "ILOGS_RX_STEPS": "300"}
got = subprocess.run([sys.executable, "-c", code, W + "/zones", x], env=env, stdout=-1, check=True).stdout.decode()
assert got.strip() == str({tuple(want[:10])}), got

# A file in more than 100 parts keeps the order of its events
os.makedirs(W + "/many")
shutil.move(logs("a", [f"{i:04d} " + "x" * 1000 for i in range(250)]), W + "/many")
prepare.main(
    [
        "--data_dir",
        W + "/many",
        "--out",
        W + "/many.prep",
        "--procs",
        "1",
        "--chunk_bytes",
        "2000",
    ]
)
parts = sorted(glob.glob(W + "/many.prep/*.text"))
assert len(parts) > 100 and [int(x[:4]) for p in parts for x in open(p, "rb").read().split(b"\xff")[1:]] == list(
    range(250)
)


# What is kept of a prepared part may be cut short, or come from someone else
class Call:
    def __reduce__(self):
        return open, (W + "/called", "w")


kept = segment("kept", [json.dumps({"role": "user", "content": f"event {i}"}) for i in range(500)])
good = open(kept[0] + ".fields", "rb").read()
head = good[: good.index(b"\n") + 1]
for i, x in enumerate(
    (
        good,
        good[: len(good) // 2],
        head,
        b"",
        head + b"noise",
        head + pickle.dumps(Call()),
    )
):
    with open(kept[0] + ".fields", "wb") as f:
        f.write(x)
    build(kept, f"{W}/again{i}", 4, several=True)
    assert Search(f"{W}/again{i}").count("event", by="role") == {"user": 500}
    assert open(kept[0] + ".fields", "rb").read(len(head)) == head
assert not os.path.exists(W + "/called")

# Bits of segments: files that begin and end within a word give what one merge gives
one = f"{W}/kept/route.bin"
merge_routes(W + "/all", [one] * 199, 2)
merge_routes(W + "/x", [one] * 70, 2)
merge_routes(W + "/y", [one] * 129, 2)
merge_routes(W + "/z", [W + "/x", W + "/y"], 2)
assert open(W + "/all", "rb").read() == open(W + "/z", "rb").read()

# Segments with bits of an older version: they are asked every time, and events can be added
new = [f"{W}/empty.new/new_{i}" for i in range(66)]
for d in new:
    shutil.copytree(W + "/kept", d)
    with open(d + "/route.bin", "r+b") as f:
        f.write(struct.pack("<Q", 0x3147544143534C49))
with open(W + "/empty.new/state.json", "w") as f:
    json.dump({"segments": [[d, []] for d in new], "deleted": []}, f)
S = Search(W + "/empty")
S.add(logs("more", ["gamma"] * 7), 4)
assert S.count("gamma") == Search(W + "/empty").count("gamma") == 7 and S.count("event") == 66 * 500

# When the disk is full, the state that is written down stays as it was
size = resource.getrlimit(resource.RLIMIT_FSIZE)
resource.setrlimit(resource.RLIMIT_FSIZE, (100, size[1]))
with contextlib.suppress(OSError):
    S.delete([1])
    raise AssertionError("no error")
resource.setrlimit(resource.RLIMIT_FSIZE, size)
assert Search(W + "/empty").count("gamma") == 7


# A server whose pieces cannot be opened any more says so, and strangers do not use up its files
def server(change):
    s = socket.create_server(("127.0.0.1", 0), backlog=4096)
    piece = {"index": W + "/kept", "new_dir": None, "events": 500, "on": [0]}
    plan = {"token": W + "/token", "machines": [s.getsockname()], "pieces": [piece]}
    if not (pid := os.fork()):
        change()
        serve.run(plan, 0, workers=2, listening=s, threads=1)
    s.close()
    return pid, plan


def ask(plan, seconds=20, **q):
    """the first answer for which nothing is `loading`"""
    end = time.time() + seconds
    while time.time() < end:
        with contextlib.suppress(ConnectionError):
            a = serve.Cluster(plan, seconds=2).raw("event", count=True)
            if "loading" not in a["missing"].values():
                return a
        time.sleep(0.2)


def fails():
    def f(*a):
        raise RuntimeError("this is only a test")

    serve._Pieces = f


def few_files():
    resource.setrlimit(resource.RLIMIT_NOFILE, (200, 200))


with open(W + "/token", "wb") as f:
    f.write(os.urandom(32))
pid, plan = server(fails)
a = ask(plan)
os.kill(pid, signal.SIGKILL)
assert a and a["missing"] == {0: "its process has ended"}, a
pid, plan = server(few_files)
assert ask(plan)["events"] == 500
strangers = [socket.create_connection(plan["machines"][0]) for _ in range(300)]
a = ask(plan)
os.kill(pid, signal.SIGKILL)
assert a and a["events"] == 500

# Long events with long runs of the bytes that an expression looks for: at most of their places a match can begin, and the
# automaton went on to the end of the event from every one of them, so that a search took minutes or hours. ILOGS_SCAN:
# always this way, which else depends on measured times; it ends with an error when the bytes are read again and again.
# What begins inside a stretch that was read from an earlier place has to be found as well
ask = """import json, re, sys; sys.path[:0] = sys.argv[1:3]
from search import Search
S = Search(sys.argv[3]); T = [json.loads(x)["text"] for x in open(sys.argv[3] + ".jsonl")]
for x in (r"^[a-c]{20}\\b", r"[ab]{30,34}?$", r"\\b[ab]{55}(?![a-z0-9])", r"^[a-z]{30,}\\d[a-z0-9]{2,5}\\w$", r"[a-c]+7[0-9]{4}\\b",
          r"(?<=ab)[a-c][a-z]{55,}a+ ", r"^[a-z0-9_]{40}$", r"(?<![a-z])7{3}[a-c]{9}7$"):
    want = [i for i, t in enumerate(T) if re.search(x, t, re.M)]
    for threads in (1, 4, 8, 16):
        a = S.raw(regex=x, count=True, limit=len(T), threads=threads)
        assert (a["events"], sorted(a["top"])) == (len(want), want), (x, threads, a["events"], len(want))"""
rnd = random.Random(1)


def runs(n, letters, longest, ends):
    o = []
    while n > 0:
        o.append("".join(rnd.choices(letters, k=rnd.randrange(1, longest))) + rnd.choice(ends))
        n -= len(o[-1])
    return "".join(o)


T = [
    runs(
        10 ** rnd.uniform(4, 5),
        *rnd.choice([("ab", 90, "\n"), ("abc", 64, "\n "), ("abc7", 90, "\n .")]),
    )
    for _ in range(40)
]
T += [
    runs(1e6, "abc", 90, "\n "),
    runs(1e6, "ab", 900, "\n"),
    runs(1e6, "ab7", 64, "\n"),
] + [runs(rnd.randrange(70, 600), "abc7", 70, "\n .") for _ in range(1500)]
segment("runs", T)
subprocess.run(
    [sys.executable, "-c", ask, H, H + "/ilogs_search", W + "/runs"],
    check=True,
    timeout=300,
    env=dict(os.environ, ILOGS_SCAN="1"),
)

# The number of events is given only when it is known. Here only events with line breaks match: they are looked at last,
# the older ones not at all when there are enough, and the number was that of the events looked at
segment("number", [("abcd%04d\nx" if i % 300 == 7 else "two words %d") % i for i in range(1500)])
S = Search(W + "/number")
for k in (0, 1, 2, 5, 10):
    a = S.raw(regex=r"^[^ ]{1,8}\n", limit=k)
    assert a["events"] in (-1, 5) and len(a["top"]) == min(k, 5), (k, a["events"], a["top"])

# A filter on a score agrees with the score that is shown, also for values that no event can have: "above 0" left out all
# events with the lowest one
T = ["some words %d" % i for i in range(150)] + ["total 8 drwxr-xr-x 2 root root 4096 %d.py" % i for i in range(150)]
segment("range", T, ["jailbreak"])
S = Search(W + "/range")
stored = S.raw(rank="jailbreak", limit=len(T))["scores"]
assert len(stored) == len(T) and 0 in stored and max(stored) > 0
shown = [1 / (1 + math.exp(8 - c * 16 / 255)) for c in stored]
for p in (-1, 0, 1e-5, 2e-4, 4e-4, 0.01, 0.5, 0.99, 0.9999, 1, 2):
    for op, f in ("Gt", float.__gt__), ("Gte", float.__ge__), ("Lt", float.__lt__), ("Lte", float.__le__):
        a = S.raw(where=["jailbreak", op, p], count=True, limit=0)["events"]
        assert a == sum(f(x, float(p)) for x in shown), (op, p, a)

# The end of the last event of a segment after 46 bytes or more: the table of long strings was asked for it, which does
# not have the byte behind this event
T = [" ".join("%x" % (i * 7919 + j * j * 104729) for j in range(40)) for i in range(50)]
segment("last", T)
for ram in (True, False):
    S = Search(W + "/last", ram=ram)
    for i in (0, 25, 48, 49):
        for k in (1, 5, 20, 40, 45, 46, 47, 50, 60, 100, 200, len(T[i])):
            for x in (T[i][-k:] + "$", "^" + T[i] + "$", "zq|" + T[i][-k:] + "$"):
                want = [d for d, t in enumerate(T) if re.search(x, t)]
                a = S.raw(regex=x, count=True, limit=100)
                assert (a["events"], sorted(a["top"])) == (len(want), want), (i, k, a["events"], len(want))

# Segments that are closed and opened again and again, as by merge(): a block of the metadata of a closed one was taken
# for that of a new one at the same address (wrong sessions, or a search without end). In its own process, with a limit
code = """import json, sys; sys.path[:0] = sys.argv[1:3]
from search import Search
W, n = sys.argv[3], 0
def logs(k, m):
    with open(f"{W}/blocks_{k}.jsonl", "w") as f:
        for i in range(m):
            f.write(json.dumps({"text": f"event {k} {i}", "metadata": {"source": f"from {k}", "session": f"s{k}.{i}"}}) + "\\n")
    return f"{W}/blocks_{k}.jsonl"
from add import build
build([logs(0, 5)], W + "/blocks", 1, 0, (), several=True)
S = Search(W + "/blocks")
want = [(0, i) for i in range(5)]
for k in range(1, 40):
    S.add([logs(k, 1 + k * 7 % 23)], threads=2)
    want += [(k, i) for i in range(1 + k * 7 % 23)]
    if k % 3 == 0:
        S.merge(threads=2)
    for h in S.search(regex="^event", limit=1000)["hits"]:
        a, b = want[h["id"]]
        assert (h["text"], h["metadata"]["session"]) == (f"event {a} {b}", f"s{a}.{b}"), (k, h["id"], dict(h), a, b)"""
subprocess.run([sys.executable, "-c", code, H, H + "/ilogs_search/builders", W], check=True, timeout=300)


# merge(drop=True) in another thread while search(), rank(), like() and fuse() are between finding events and reading them:
# the events have other numbers then
class Merged(Search):
    todo = []

    def _then(self, r):
        while self.todo:
            self.todo.pop()()
        return r

    def _raw(self, *a, **k):
        return self._then(super()._raw(*a, **k))

    def raw(self, *a, **k):
        return self._then(super().raw(*a, **k))

    def rank_raw(self, *a, **k):
        return self._then(super().rank_raw(*a, **k))


segment("moves", ["zero"])
for i, (name, f) in enumerate(
    {
        "search": lambda S: S._shown(
            (True, "cat", (), (), None, None, 10, False, "", 1, False, 1, "", "", 1, False, None, None)
        ),
        "rank": lambda S: S.rank("cat"),
        "like": lambda S: S.like([10, 12], most=5),
        "fuse": lambda S: S.fuse(("search", "cat", {}), ("rank", "cat", {})),
    }.items()
):
    S = Merged(W + "/moves", new_dir=f"{W}/moves_{i}")
    for j in range(2):
        S.add(
            [
                logs(
                    f"moves_{i}_{j}",
                    ["cat dog%d bird%d" % (k % 3, k % 3) if k % 2 else "other %d" % k for k in range(20)],
                )
            ],
            threads=2,
        )
    S.delete(range(1, 9))
    Merged.todo = [lambda: S.merge(threads=2, drop=True)]
    got = [h["text"] for h in f(S)["hits"]]
    assert not Merged.todo and got and all("cat" in x for x in got), (name, got)

# near() with a filter alone as its second side: an event that a fork inherited is not one of its own
from audit import Audit

line = lambda s, i, role, text: {
    "text": json.dumps({"role": role, "content": text, "uuid": f"u{i}", "timestamp": f"2026-03-01T00:{i:02d}:00Z"}),
    "source": "x",
    "session": s,
}
old = [line("first", i, "user" if i % 5 == 4 else "assistant", f"step {i}") for i in range(10)]
with open(W + "/forked.jsonl", "w") as f:
    more = [line("first", i, "assistant", f"goes on {i}") for i in range(10, 14)]
    fork = [{**x, "session": "fork"} for x in old]
    own = [line("fork", i, "assistant", f"own work {i}") for i in range(20, 24)]
    f.writelines(json.dumps(x) + "\n" for x in old + more + fork + own)
build([W + "/forked.jsonl"], W + "/forked", 2, 0, (), several=True)
A = Audit(Search(W + "/forked"))
assert A.copied()[0].tolist() == list(range(14, 24))
for b in (
    {"where": ["role", "Eq", "user"]},
    {"text": "step", "where": ["role", "Eq", "user"]},
):  # e23, e9 have this role
    assert A.near("own work", b, order="before", own=True)["total"] == 0, b
    assert A.near("own work", b, order="before", own=False)["total"] == 4, b
    assert A.near("own work", b, order="before", absent=True, own=True)["total"] == 4, b
# and the rest that patterns are compared with has no inherited events either
for own, rest in ((True, 14), (False, 24)):
    assert A.group("own work", by="pattern", against="rest", own=own)["rest"] == rest
    assert "rest" not in A.group(None, by="pattern", against="rest", own=own)

# An add() or a merge() whose process is killed leaves an unfinished segment on the disk and lists in memory: the next one
# removes them, but not what another process is making, nor a segment that is finished and in state.json
code = """import os, signal, sys, time; sys.path[:0] = sys.argv[1:3]
import add
from search import Search
S, how, real = Search(sys.argv[3]), sys.argv[4], add.build
def build(files, out, *a, **k):
    r = real(files, out, *a, **k)
    open(add.in_memory(out) + ".filter", "w").close()
    if how == "busy":
        print("busy", flush=True)
        time.sleep(100)
    if how == "error":
        raise KeyError("test")
    if how != "late":
        os.kill(os.getpid(), signal.SIGKILL)
    return r
add.build = build
if how == "late":
    state = S._state
    S._state = lambda ix: (state(ix), os.kill(os.getpid(), signal.SIGKILL))
S.merge(threads=2) if how == "merge" else S.add([sys.argv[5]], threads=2)"""
import add

segment("left", ["zero"])
more, NEW = logs("left_more", ["one more", "and one"]), W + "/left.new"
S = Search(W + "/left")
S.add([more], threads=2)
S.add([more], threads=2)
there = lambda: {f for f in os.listdir(NEW) if not f.startswith(".nfs")}  # (NFS: removed files that are still open)
kept = there()
in_memory = lambda: glob.glob(glob.escape(add.in_memory(NEW)) + "*")
run = lambda how: subprocess.Popen([sys.executable, "-c", code, H, H + "/ilogs_search/builders", W + "/left", how, more],
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True)  # fmt: skip
for how in ("killed", "merge"):
    assert run(how).wait() == -signal.SIGKILL and len(there()) > len(kept) and len(in_memory()) == 1, how
    with add.place(NEW):
        pass
    assert there() == kept and not in_memory(), (how, there(), in_memory())
assert run("error").wait() == 1 and there() == kept and not in_memory()
p = run("busy")
p.stdout.readline()
now = there()
with add.place(NEW), add.place(NEW):  # two at a time in one process, too
    assert len(glob.glob(NEW + "/new_*.lock")) == 3
assert now > kept and there() == now and in_memory()  # not touched while it is made
os.killpg(p.pid, signal.SIGKILL)
p.wait()
assert run("late").wait() == -signal.SIGKILL
S = Search(W + "/left")
assert S.count("one") == 6 and glob.glob(NEW + "/new_*.lock")  # 3 segments with 2 events each, and a lock that is left
S.add([more], threads=2)
assert not glob.glob(NEW + "/new_*.lock") and not in_memory()
assert Search(W + "/left").count("one") == S.count("one") == 8
# What another machine began stays, with one warning: its lock may not be seen here
other = NEW + "/new_0"
os.makedirs(other)
for system in ("elsewhere 0", os.uname().nodename + " 0", ""):
    with open(other + ".lock", "w") as f:
        f.write(system)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", UserWarning)
        S.add([more], threads=2)
    w = [x for x in w if x.category is UserWarning]
    assert len(w) == 1 and NEW in str(w[0].message) and os.path.exists(other + ".lock") and os.path.isdir(other)
with open(other + ".lock", "w") as f:
    f.write(add.this_system())
S.add([more], threads=2)
assert not os.path.exists(other + ".lock") and not os.path.exists(other)

# A text that is null in a parquet file is an empty event, as in jsonl; it ended prepare.py
with contextlib.suppress(ImportError):
    import pyarrow, pyarrow.parquet

    os.makedirs(W + "/parquet")
    pyarrow.parquet.write_table(pyarrow.table({"text": ["one", None, "three"]}), W + "/parquet/x.parquet")
    prepare.main(["--data_dir", W + "/parquet", "--out", W + "/parquet_parts"])
    part = glob.glob(W + "/parquet_parts/*.text")[0][: -len(".text")]
    build([part], W + "/from_parquet", 1, 0, (), several=True)
    S = Search(W + "/from_parquet")
    assert [S.ix.doc_text(i) for i in range(S.ix.ndocs())] == [b"one", b"", b"three"]

# a ranking that gets a lower bound from elsewhere, as those of a server do, has every event above it: the sums that say
# which zones and segments can reach it are rounded, each in its own way
import math, random

r = random.Random(3)
for n in range(12):
    shutil.rmtree(W + "/bound", ignore_errors=True)
    for j in range(r.choice([2, 5, 12])):
        with open(W + "/bound.jsonl", "w") as f:
            for i in range(r.choice([3, 20, 60, 300])):
                x = {"role": r.choice(["user", "tool", "assistant"]), "timestamp": 1782860000 + r.randrange(10**6)}
                x["content"] = " ".join(
                    r.choice(["ok", "file.py", "42", "done", "Error", "the"]) for _ in range(r.randrange(40))
                )
                f.write(json.dumps({"text": json.dumps(x), "source": "x"}) + "\n")
        if j:
            S.add([W + "/bound.jsonl"], threads=1)
        else:
            build([W + "/bound.jsonl"], W + "/bound", 1, 0, (), several=True)
            S = Search(W + "/bound")
    for words in (
        ["role", "tool"],
        ["role", "user"],
        ["role", "content", "user"],
        ["role", "tool", "timestamp", "content"],
    ):
        a = S.rank_raw(words, limit=10**6)
        every = list(zip(a["scores"], a["top"]))
        for x in sorted({x for x, _ in every}, reverse=True)[:12]:
            for k in (1, 10, 1000):
                b = S.rank_raw(words, limit=k, floor=math.nextafter(x, 0))
                assert list(zip(b["scores"], b["top"])) == [y for y in every if y[0] >= x][:k], (n, words, x, k)

shutil.rmtree(W, ignore_errors=True)  # a network drive keeps the folders of files that are still open
print("ok")
