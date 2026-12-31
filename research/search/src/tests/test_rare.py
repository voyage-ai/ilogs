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

# The matches of an expression with the highest scores, those with at least a score, and the newest are the same whether
# the events are read in that order, their sets are, or all matches are found by the way of a count
words = ["alpha", "beta", "verify your account", "password", "gamma"]
texts = [
    json.dumps({"role": "tool" if i % 5 == 1 else "user", "timestamp": 1782864000 + i % 400, "content": x})
    for i in range(6 * 4096)
    for x in [f"{words[i * 7 % 5]} {i * 7919 % 10007:05d}" + " and more" * (i % 3)]
]
segment("ways", texts, ["phishing"])
S = Search(W + "/ways")
every = S.raw(rank="phishing", limit=len(texts))
score = dict(zip(map(int, every["top"]), map(int, every["scores"])))
assert len(score) == len(texts) and len(set(score.values())) > 2
tests = [
    (x, w, rank, k, least)
    for x in (r"[a-z]+ 0\d{4}", r"beta \d+7\b", "a{2}", r'\d{5}"', "(password|gamma) 00[0-9]+ and", "^.{9,}more")
    for w in (None, ["role", "Eq", "tool"], ["time", "Gte", 1782864390])
    for rank in ("phishing", "time", "")
    for k in (1, 10, 700, 10**5)
    for least in ((0, sorted(score.values())[len(texts) * 9 // 10]) if rank == "phishing" else (0,))
]
code = """import json, sys; from search import Search; S = Search(sys.argv[1])
for x, w, rank, k, least in json.loads(sys.argv[2]):
    a = S.raw(regex=x, where=w, rank=rank, limit=k, least=least)
    print(*a["top"], int("count" in a["plan"]))"""
kept = [lambda i: True, lambda i: i % 5 == 1, lambda i: i % 400 >= 390]
for steps in ("0", "5", "300"):
    env = {**os.environ, "PYTHONPATH": f"{H}:{H}/ilogs_search", "ILOGS_RX_STEPS": steps}
    got = subprocess.run([sys.executable, "-c", code, W + "/ways", json.dumps(tests)], env=env, stdout=-1, check=True)
    counted = set()  # tests of the ways of a count, by their ranks
    for (x, w, rank, k, least), line in zip(tests, got.stdout.decode().split("\n")):
        ok = kept[0 if not w else 1 if w[0] == "role" else 2]
        want = [i for i, t in enumerate(texts) if ok(i) and score[i] >= least and re.search(x, t)]
        by = {"phishing": lambda i: (-score[i], -i), "time": lambda i: (-(i % 400), -i), "": lambda i: -i}[rank]
        *top, way = map(int, line.split())
        if least:  # those below may be left out, but need not be
            top = [i for i in top if score[i] >= least]
        assert top == sorted(want, key=by)[:k], (steps, x, w, rank, k, least)
        counted.update([rank] * way)
    assert steps != "5" or len(counted) == 3, counted

# The same in several segments, of one event, of empty ones and of others, with the first and the last events deleted
parts = [
    ["alpha 01234"],
    [""] * 70,
    ["", "beta 7", *(json.loads(x)["content"] for x in texts[:5000]), "", "gamma 1", ""],
]
segment("one", parts[0], ["phishing"])
S = Search(W + "/one")
for i, x in enumerate(parts[1:]):
    S.add([logs(f"more{i}", x)])
texts = sum(parts, [])
score = {f: S.raw(rank=f, limit=len(texts)) for f in ("phishing", "time")}
score = {f: dict(zip(map(int, a["top"]), map(int, a["scores"]))) for f, a in score.items()}
dead = {0, 1, 70, 71, 73, len(texts) - 1}
S.delete(sorted(dead))
tests = [
    (x, None, rank, k, 0)
    for x in ("^$", "^", "$", r"\d+$", "^beta", r"[a-z]+ 0\d{4}", "more$", "nowhere")
    for rank in ("phishing", "time", "")
    for k in (1, 10, 10**5)
]
for steps in ("0", "1", "5"):
    env = {**os.environ, "PYTHONPATH": f"{H}:{H}/ilogs_search", "ILOGS_RX_STEPS": steps}
    got = subprocess.run([sys.executable, "-c", code, W + "/one", json.dumps(tests)], env=env, stdout=-1, check=True)
    for (x, _, rank, k, _), line in zip(tests, got.stdout.decode().split("\n")):
        want = [i for i, t in enumerate(texts) if i not in dead and re.search(x, t)]
        want.sort(key=lambda i: (-score[rank][i] if rank else 0, -i))
        assert list(map(int, line.split()))[:-1] == want[:k], (steps, x, rank, k)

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
    os.remove(d + "/sums.bin")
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
            a = serve.Cluster(plan, seconds=2).raw("event", count=True, allow_missing=True)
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


# A search can end in an error and leave pages that it read to the next one of the same thread, which compares them. If they
# are of a damaged piece that is not searched any more, that is no error of the next search
def old_page():
    search, times = serve._Pieces.search, iter(range(2))  # the search that finds the damage, and the next one

    def f(*a):
        if next(times, None) is not None:
            raise RuntimeError(W + "/kept2/grams.bin is damaged: this is only a test")
        return search(*a)

    serve._Pieces.search = f


shutil.copytree(W + "/kept", W + "/kept2")
s = socket.create_server(("127.0.0.1", 0), backlog=4096)
piece = {"new_dir": None, "events": 500, "on": [0]}
plan = dict(plan, machines=[s.getsockname()], pieces=[dict(piece, index=W + x) for x in ("/kept", "/kept2")])
if not (pid := os.fork()):
    old_page()
    serve.run(plan, 0, workers=1, listening=s, threads=1)
s.close()
assert ask(plan)["events"] == 1000
try:
    a = serve.Cluster(plan, seconds=20).raw(regex="even[t]", count=True, allow_missing=True)
finally:
    os.kill(pid, signal.SIGKILL)
assert a["events"] == 500 and a["missing"] == {1: serve.WHY[1]}, a
shutil.rmtree(W + "/kept2")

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
    [sys.executable, "-c", ask, H, H + "/ilogs_search/builders", W + "/runs"],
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

# The last event of a segment is the only one with an ending: the separator after it is not counted, and with several
# segments the whole one was left out
A, B = ["ab %d" % i for i in range(40)], ["line %d x" % i for i in range(300)] + ["line 7 xyz"]
segment("end_a", A)
parts = segment("end_b", B)
os.makedirs(W + "/end_new")
with open(W + "/end_new/state.json", "w") as f:
    json.dump({"segments": [[W + "/end_b", parts]], "deleted": []}, f)
S = Search(W + "/end_a", new_dir=W + "/end_new")
for x in (r"xyz$", r"\d xyz$", r"(?i)XYZ$", r"abc|yz$", r"x$", r"9$"):
    want = [i for i, t in enumerate(A + B) if re.search(x, t)]
    a = S.raw(regex=x, count=True, limit=1000)
    assert (a["events"], sorted(a["top"])) == (len(want), want), (x, a["events"], len(want))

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

# Events without a byte next to a filter that most events pass: they have only an empty span to read, which was skipped
texts = [["", "ab", "", "x\n\ny", "\n", "7 error", "abc", "yz q"][k * k % 11 % 8] for k in range(3000)]
segment("empty", texts)
S = Search(W + "/empty")
for x, f in {
    "^$": lambda t: "" in t.split("\n")[: -1 if t.endswith("\n") else None] or not t,
    r"^\s*$": None,
    "^q?$": None,
}.items():
    a = S.raw(regex=x, count=True, limit=3000)
    b = S.raw(regex=x, where=["bytes", "Gte", 0], count=True, limit=3000)
    assert (a["events"], a["top"]) == (b["events"], b["top"]), (x, a["events"], b["events"], b["plan"])
    assert {i for i, t in enumerate(texts) if not t} <= set(b["top"]), x
    assert f is None or b["top"][::-1] == [i for i, t in enumerate(texts) if f(t)], x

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

# An add() or a merge() whose process is killed leaves an unfinished segment on the disk: the next one
# removes them, but not what another process is making, nor a segment that is finished and in state.json
code = """import os, signal, sys, time; sys.path[:0] = sys.argv[1:3]
import add
from search import Search
S, how, real = Search(sys.argv[3]), sys.argv[4], add.build
def build(files, out, *a, **k):
    r = real(files, out, *a, **k)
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
run = lambda how: subprocess.Popen([sys.executable, "-c", code, H, H + "/ilogs_search/builders", W + "/left", how, more],
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True)  # fmt: skip
for how in ("killed", "merge"):
    assert run(how).wait() == -signal.SIGKILL and len(there()) > len(kept), how
    with add.place(NEW):
        pass
    assert there() == kept, (how, there())
assert run("error").wait() == 1 and there() == kept
p = run("busy")
p.stdout.readline()
now = there()
with add.place(NEW), add.place(NEW):  # two at a time in one process, too
    assert len(glob.glob(NEW + "/new_*.lock")) == 3
assert now > kept and there() == now  # not touched while it is made
os.killpg(p.pid, signal.SIGKILL)
p.wait()
assert run("late").wait() == -signal.SIGKILL
S = Search(W + "/left")
assert S.count("one") == 6 and glob.glob(NEW + "/new_*.lock")  # 3 segments with 2 events each, and a lock that is left
S.add([more], threads=2)
assert not glob.glob(NEW + "/new_*.lock")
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

# ignore_case goes for `none` too, in all ways of searching; (?i) in an expression only for the expression
import re

T = [
    f"{a} {b} {i}"
    for i, (a, b) in enumerate(
        [(a, b) for a in ("error", "Error", "ok") for b in ("retry", "Retry", "RETRY", "again")] * 3
    )
]
T += ["error\nRetry", "Error\nagain"]
kinds = ["ab"[i % 2] for i in range(len(T))]
for j, part in enumerate((range(0, 20), range(20, len(T)))):
    with open(W + "/none.jsonl", "w") as f:
        f.writelines(json.dumps({"text": T[i], "source": kinds[i]}) + "\n" for i in part)
    if j:
        S.add([W + "/none.jsonl"], threads=1)
    else:
        build([W + "/none.jsonl"], W + "/none", 1, 0, (), several=True)
        S = Search(W + "/none")
for gone in ((), (3, 9, 22)):
    if gone:
        S.delete(gone)
    for q in (dict(text="error"), dict(any=["error", "ok"]), dict(regex="err.r"), dict(regex="(?i)err.r"), dict(regex="(?i)error"),
              dict(regex="(?i)error|ok", text="r"), dict(regex=r"(?i)(error|ok)(?=\s)"), dict(regex=r"error$", text="e"), {}):  # fmt: skip
        for no in (["retry"], ["Retry"], ["RETRY", "again"], ["not there"]):
            for ic in (False, True):
                for where in (None, ["source", "Eq", "a"]):
                    low = str.lower if ic else str
                    x = re.compile(q.get("regex", ""), re.M | (re.I if ic else 0))
                    want = [i for i, t in enumerate(T) if i not in gone and x.search(t) and (not where or kinds[i] == "a")
                            and low(q.get("text", "")) in low(t) and ("any" not in q or any(low(y) in low(t) for y in q["any"]))
                            and not any(low(y) in low(t) for y in no)][::-1]  # fmt: skip
                    kw = dict(q, none=no, ignore_case=ic, where=where)
                    assert (
                        list(S.raw(**kw, limit=100)["top"]) == list(S.raw(**kw, limit=100, rank="time")["top"]) == want
                    ), kw
                    assert S.raw(**kw, limit=2)["top"] == want[:2] and S.raw(**kw, count=True)["events"] == len(want), (
                        kw
                    )
                    assert S.raw(**kw, by="source")["groups"] == {
                        k: n for k in "ab" if (n := sum(kinds[i] == k for i in want))
                    }, kw
                    assert [int(i) for i in S.all_events(**kw)] == want[::-1], kw
                    assert Audit(S).events(dict(kw)).ids.tolist() == want[::-1], kw

# merge() when old segments cannot be deleted, as on a network drive while searches have them open: it is done, without an
# error, and the next change removes them. The text of deleted events goes at once
import gc

for d in glob.glob(W + "/merged*"):
    shutil.rmtree(d)
for n in range(4):
    with open(W + "/part.jsonl", "w") as f:
        f.writelines(json.dumps({"text": f"one {n} secret{i}", "source": "x"}) + "\n" for i in range(5))
    if n:
        S.add([W + "/part.jsonl"], threads=2)
    else:
        build([W + "/part.jsonl"], W + "/merged", 1, 0, (), several=True)
        S = Search(W + "/merged", ram=False)
S.delete([6])
real_rmdir, NEW = os.rmdir, W + "/merged.new/"
names = lambda: {os.path.basename(x) for x in glob.glob(NEW + "new_*")}
before, other = names(), Search(W + "/merged", ram=False)


def rmdir(path, *a, **k):
    raise OSError(39, "Directory not empty", path)


os.rmdir = rmdir
try:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("ignore")
        warnings.simplefilter("always", UserWarning)
        S.merge(threads=2)
        assert not w
        S.merge(threads=2, drop=True)
        assert len(w) == 1 and "deleted events" in str(w[0].message) and NEW + "new_" in str(w[0].message)
finally:
    os.rmdir = real_rmdir
assert S.count("one") == Search(W + "/merged").count("one") == 19 and other.count("one") == 19
assert len([x for x in names() if x.endswith(".lock")]) == 4 and len(names() & before) >= 3
texts = b"".join(open(x, "rb").read() for x in glob.glob(NEW + "**/*.text", recursive=True))
assert b"secret0" in texts and b"one 1 secret1" not in texts
del other
gc.collect()
S.add([W + "/part.jsonl"], threads=2)
kept = {x for x in names() if not x.endswith(".prep")}
assert S.count("one") == Search(W + "/merged").count("one") == 24 and len(kept) == 2, names()
assert kept == {os.path.basename(d) for d, _ in json.load(open(NEW + "state.json"))["segments"]}


# after merges nothing of a segment that is gone is open or in the addresses of this process, in memory or on the disk
def opened(folder):
    """what this process has open or mapped of the changes in a folder"""
    x = [os.readlink(f) for f in glob.glob("/proc/self/fd/*") if os.path.lexists(f)] + open(
        "/proc/self/maps"
    ).read().split("\n")
    return {y for f in x for y in re.findall(re.escape(folder) + r"\.new/([\w.]+)", f)}


# small files are read into memory; so that there are others, one event is long
lines = [json.loads(x) for x in open(W + "/part.jsonl")]
lines[-1]["text"] += " " + " ".join(f"x{i}" for i in range(30000))
with open(W + "/large.jsonl", "w") as f:
    f.writelines(json.dumps(x) + "\n" for x in lines)
for ram in (True, False):
    for d in glob.glob(W + "/open*"):
        shutil.rmtree(d)
    build([W + "/large.jsonl"], W + "/open", 1, 0, (), several=True)
    S = Search(W + "/open", ram=ram)
    for n in range(5):
        for _ in range(3):
            S.add([W + "/large.jsonl"], threads=2)
        if n % 2:
            S.tabulate(threads=2)
        for q in (
            dict(text="one"),
            dict(text="secret1", none=["x"]),
            dict(regex="s.*[12]"),
            dict(text="secrey", fuzzy=True),
        ):
            S.raw(count=True, **({"fuzzy": "secret3"} if "fuzzy" in q else q))
        S.rank_raw(["one", "secret2"], limit=5)
        assert opened(W + "/open"), "the look at the process finds nothing at all"
        if n == 2:
            S.delete([7])
        S.merge(threads=2, drop=n == 3)
        gc.collect()
        said = open(W + "/open.new/state.json").read()
        old = {x for x in opened(W + "/open") if x.split(".")[0] not in said}
        assert not old, (ram, n, old)
        assert S.count("one") == Search(W + "/open").count("one") == 5 + 15 * (n + 1) - (n >= 2)

# a state.json written by hand names segments of another folder: merge() leaves them as they are, and says so
for drop in (False, True):
    for d in glob.glob(W + "/hand*"):
        shutil.rmtree(d)
    build([W + "/part.jsonl"], W + "/hand", 1, 0, (), several=True)
    os.makedirs(W + "/hand_far")
    far = [f"{W}/hand_far/s{n}" for n in (1, 2)]
    far = [(d, build([W + "/part.jsonl"], d, 1, 0, (), several=True)[0]) for d in far]
    os.makedirs(W + "/hand.new")
    with open(W + "/hand.new/state.json", "w") as f:
        json.dump({"segments": far, "deleted": [7]}, f)
    S = Search(W + "/hand")
    S.add([W + "/part.jsonl"], threads=2)
    inside = lambda: [x for x in glob.glob(W + "/hand_far/**/*", recursive=True) if os.path.isfile(x)]
    files = lambda: {x: open(x, "rb").read() for x in inside()}
    was = files()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("ignore")
        warnings.simplefilter("always", UserWarning)
        S.merge(threads=2, drop=drop)
    said = " ".join(str(x.message) for x in w)
    assert len(w) == 1 and "not deleted by merge()" in said and "tries again" not in said, said
    assert all(d in said for d, _ in far) and ("deleted events" in said) == drop, said
    assert files() == was and len(was) > 20
    assert S.count("one") == Search(W + "/hand").count("one") == 19 and len(S.ix.dirs) == 2
    here = [x for x in glob.glob(W + "/hand.new/new_*") if not x.endswith(".prep")]
    assert here == [json.load(open(W + "/hand.new/state.json"))["segments"][0][0]], here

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

# a folder without an index, or that has lost added segments, is refused: "no matches" would be a wrong answer
from search import NoIndex

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in ("void", "raw logs", "table", "good"):
    os.makedirs(f"{W}/{d}")
shutil.copy(W + "/part.jsonl", W + "/raw logs/a.jsonl")
open(W + "/table/x.parquet", "w").close()


def refused(folder, *words, **options):
    """Search and the tools on the command line say so, with the folder"""
    try:
        Search(folder, **options)
    except NoIndex as e:
        assert all(x in str(e) for x in words), e
    else:
        raise AssertionError(folder + " was opened")
    if options:
        return
    for command in (
        ["audit_cli.py", folder, "find", "one"],
        ["audit_cli.py", folder, "serve"],
        ["audit_mcp.py", folder],
    ):
        x = subprocess.run(
            [sys.executable, HERE + "/" + command[0], *command[1:]], capture_output=True, text=True, input=""
        )
        assert x.returncode and not x.stdout and "Traceback" not in x.stderr, (command, x)
        assert all(y in x.stderr for y in words), x.stderr


for ram in (True, False):
    refused(W + "/void", "no index in " + W + "/void", ram=ram)
refused(W + "/void", "no index in " + W + "/void")
refused(W + "/raw logs", "raw logs", "these are logs", "add.py")
refused(W + "/table", "these are logs")
refused(W + "/part.jsonl", "these are logs")
refused(W + "/not there", "no such folder")
S = Search(build([W + "/part.jsonl"], W + "/good/i", 1, 0, (), several=True) and W + "/good/i")
S.add([W + "/part.jsonl"], threads=2)
S.add([W + "/part.jsonl"], threads=2)
assert len(S) == len(Search(W + "/good/i")) == 15 and S
S.delete(range(len(S)))  # an index without events is one
assert len(Search(W + "/good/i")) == Search(W + "/good/i").count("one") == 0 and Search(W + "/good/i")
piece = dict(index=W + "/good/i", new_dir=W + "/good/i.new", events=15, on=[0])
serve.with_states(dict(pieces=[piece]))
lost = S.new[0][0]
os.rename(lost, lost + "_away")
for empty in (False, True):
    if empty:
        os.makedirs(lost)
    refused(W + "/good/i", "1 of the 2 added segments", lost)
    try:
        serve.with_states(dict(pieces=[piece]))
    except NoIndex as e:
        assert lost in str(e)
    else:
        raise AssertionError("a plan with a lost segment")
os.rmdir(lost)
os.rename(lost + "_away", lost)
assert S.ix.ndocs() == Search(W + "/good/i").ix.ndocs() == 15

# state.json is gone, but not the added segments: an error, as their events would be missing without a word
state = W + "/good/i.new/state.json"
os.rename(state, state + "_away")
refused(W + "/good/i", "state.json is gone, but not the segments that were added", lost)
os.rename(state + "_away", state)
S = Search(W + "/good/i")
assert S.ix.ndocs() == 15
S.merge(threads=2)
S.add([W + "/part.jsonl"], threads=2)
shutil.copytree(S.new[0][0], other := W + "/good/i.new/new_1")  # a segment that a merge could not delete: no error
assert Search(W + "/good/i").ix.ndocs() == 20
shutil.rmtree(other)
# the first add() was killed before it wrote state.json: its segment is no loss, and the next add() removes it
segment("first", ["zero"])
assert Search(W + "/first").count("zero") == 1
for how in ("whole", "killed"):
    if how == "whole":  # all was done but the state
        late = code.replace("state(ix), ", "")
        assert late != code
        p = subprocess.run([sys.executable, "-c", late, H, H + "/ilogs_search/builders", W + "/first", "late", more])
    else:
        p = subprocess.run([sys.executable, "-c", code, H, H + "/ilogs_search/builders", W + "/first", how, more], stderr=subprocess.DEVNULL)  # fmt: skip
    assert p.returncode == -signal.SIGKILL and not os.path.exists(W + "/first.new/state.json")
    left = glob.glob(W + "/first.new/new_*/hdr.bin")
    assert len(left) == 1 and os.path.exists(os.path.dirname(left[0]) + ".lock"), (how, left)
    assert how == "killed" or os.path.exists(os.path.dirname(left[0]) + "/sums.bin")
    S = Search(W + "/first")
    assert S.ix.ndocs() == 1 and S.count("one") == 0, how
S.add([more], threads=2)
assert S.count("one") == Search(W + "/first").count("one") == 2
assert len(glob.glob(W + "/first.new/new_*/hdr.bin")) == 1 and not glob.glob(W + "/first.new/new_*.lock")

shutil.rmtree(W, ignore_errors=True)  # a network drive keeps the folders of files that are still open
print("ok")
