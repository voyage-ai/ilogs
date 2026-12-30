"""Rare cases that went wrong once, each on a small index: python tests/test_rare.py FOLDER"""

import contextlib, glob, json, os, pickle, random, re, resource, shutil, signal, socket, struct, subprocess, sys, time

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search"]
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
for x in (r"\s(?<!ut)onym", r"(?=^)^\"\: ", r"zzqq(?! 1$)", r"zz(?! $)qq", r"\s(?<!ut)qq", r"a(?!=c$)", r"b(?<!^b)$"):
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
        parts = segment(name, [json.dumps({"role": word, "content": f"{word} {i} " + "ab " * pad}) for i in range(n)])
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
    got = subprocess.run([sys.executable, "-c", code, W + "/zones", json.dumps(tests)], env=env, stdout=-1, check=True)
    for (x, w, k), line in zip(tests, got.stdout.decode().split("\n")):
        want = [i for i, t in enumerate(texts) if (not w or i % 7 == 1) and re.search(x, t)]
        want.sort(key=lambda i: (-times[i], -i))
        assert list(map(int, line.split())) == want[:k], (steps, x, w, k)

# A file in more than 100 parts keeps the order of its events
os.makedirs(W + "/many")
shutil.move(logs("a", [f"{i:04d} " + "x" * 1000 for i in range(250)]), W + "/many")
prepare.main(["--data_dir", W + "/many", "--out", W + "/many.prep", "--procs", "1", "--chunk_bytes", "2000"])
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
for i, x in enumerate((good, good[: len(good) // 2], head, b"", head + b"noise", head + pickle.dumps(Call()))):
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
    runs(10 ** rnd.uniform(4, 5), *rnd.choice([("ab", 90, "\n"), ("abc", 64, "\n "), ("abc7", 90, "\n .")]))
    for _ in range(40)
]
T += [runs(1e6, "abc", 90, "\n "), runs(1e6, "ab", 900, "\n"), runs(1e6, "ab7", 64, "\n")] + [
    runs(rnd.randrange(70, 600), "abc7", 70, "\n .") for _ in range(1500)
]
segment("runs", T)
subprocess.run(
    [sys.executable, "-c", ask, H, H + "/ilogs_search", W + "/runs"],
    check=True,
    timeout=300,
    env=dict(os.environ, ILOGS_SCAN="1"),
)

shutil.rmtree(W)
print("ok")
