"""Expressions that match few events of long, periodic or repeated texts, though their pieces are everywhere: only the
places where the pieces are near each other are read (reach.hpp, scan.hpp), or the rows of all matches are found first
(Runner::rx_deep). Against Python's re: test_few.py FOLDER [n]. ILOGS_SMALL and ILOGS_RX_STEPS force these ways"""

import collections, json, multiprocessing, os, random, re, shutil, signal, subprocess, sys

import common

W = os.path.abspath(sys.argv[1])
N = int(sys.argv[2]) if len(sys.argv) > 2 else 250
MODES = [{}, {"ILOGS_RX_STEPS": "20"}]
MODES += [{x: "1"} for x in ("ILOGS_SMALL", "ILOGS_NOSCAN", "ILOGS_SCAN", "ILOGS_NOROWS")]
r = random.Random(int(os.environ.get("SEED", 5)))


def periodic(k):
    """records that differ in some numbers only; now and then a run of word bytes, or a record of another form"""
    o = []
    for i in range(k):
        o.append(f"step {i * 7919 % 9973}: key='S = {{' val={r.randrange(10**6):06d}, state=ok_{i % 7}; ")
        x = r.random()
        if x < 0.01:
            o.append("ab" * r.randrange(1, 3000) + " ")
        elif x < 0.02:
            o.append(f"val={i}state-key {r.choice('xyz')}step\\n")
    return "".join(o)


def texts():
    long = [periodic(r.choice([3000, 6000, 9000])) for _ in range(5)]
    grows = [long[0][: r.randrange(1000, len(long[0]))] + f"end{i % 5} key" for i in range(8)]
    short = [periodic(r.randrange(1, 12))[r.randrange(40) :] for _ in range(700)]
    edge = ["key" + "a" * n + "val" for n in (0, 1, 30, 31, 4090, 4096, 8190, 16500)]
    v = long + grows + short + edge + ["", "k", "abcabcx", "abcx", "a,\\", "9:'"]
    r.shuffle(v)
    # what begins or ends the first and the last event of a segment, also an empty one
    ends = ["", "78183ed key='S = {' val=1", "keystep_ab", "x" * 70 + "val", "state=ok_3;"]
    return [r.choice(ends), *v, r.choice(ends)]


def expressions(docs):
    words = ["key", "val", "step", "state", "ok_", "S = {", "', ", "end", "ab", "x", "';", "=", "\\n", "abc", "-key "]
    esc = re.escape

    def piece():
        if r.random() < 0.5:
            return esc(r.choice(words))
        d = r.choice(docs)
        while len(d) < 20:
            d = r.choice(docs)
        p = r.randrange(len(d) - 12)
        return esc(d[p : p + r.randrange(2, 12)].decode())

    def one():
        a, b, c = piece(), piece(), piece()
        if r.random() < 0.7:  # near each other in some event
            d = r.choice(docs)
            while len(d) < 60:
                d = r.choice(docs)
            v, p = [], r.randrange(len(d) - 50)
            for _ in range(3):
                e = p + r.randrange(2, 9)
                v.append(esc(d[p:e].decode()))
                p = e + r.choice([0, 1, 2, r.randrange(20)])
            a, b, c = v[0], v[1] or b, v[2] or c
        n = r.choice([0, 1, 5, 30, 64])
        return r.choice(
            [
                rf"{a}\w*.{{0,{n}}}{b}",
                rf"{a}.{{0,{n}}}{b}",
                rf"{a}[^;]*{b}",
                rf"{a}[a-z]+{b}",
                rf"{a}\d{{{r.randrange(1, 5)}}}{b}",
                rf"{a}(?:{b})+{c}",
                rf"(?:{a}|{b}).{{0,{n}}}{c}",
                rf"(?:{a}|{b})\W+{c}",
                rf"{a}.*{b}",
                rf"{a}\w+.{{0,{n}}}{b}[^,]*{c}",
                rf"\b{a}\w*\b",
                rf"\b{a}{b}",
                rf"^{a}.{{0,{n}}}{b}",
                rf"^\w*{a}",
                rf"^[^;]*{a}\w*",
                rf"^\W*\w+{a}",
                rf"{a}\w*$",
                rf"{a}[^;]*$",
                rf"^\w*{a}.{{0,{n}}}{b}",
                rf"{a}.{{0,{n}}}{b}$",
                rf"\d+{a}",
                rf"(?i){a}\w*.{{0,{n}}}{b}",
                rf"(?<!{r.choice('ks=')}){a}.{{0,{n}}}{b}",
                rf"{a}.{{0,{n}}}(?={b})",
            ]
        )

    return [(one(), r.choice(words) if r.random() < 0.2 else None, r.randrange(4)) for _ in range(N)]


def late(*a):
    raise TimeoutError


def expect(q):
    """the events that match, by reading all; None: Python's re needs too long"""
    signal.signal(signal.SIGALRM, late)
    signal.alarm(20)
    try:
        R = re.compile(q.encode(), re.M)
        return [i for i, d in enumerate(DOCS) if R.search(d)]
    except TimeoutError:
        return None
    finally:
        signal.alarm(0)


def ask():
    from search import Search

    S = Search(W + "/index", ram=os.environ.get("RAM") == "1")
    docs = common.events(S.ix)
    filters = [None, None, ["bytes", "Gt", 3000], ["bytes", "Lte", 400]]
    inside = [set(S.raw(where=w, limit=len(docs))["top"]) if w else set(range(len(docs))) for w in filters]
    bad = 0
    plans = collections.Counter()
    for q, other, f, hit in json.load(open(W + "/ask.json")):
        kw = {"where": filters[f]} if filters[f] else {}
        m = [i for i in hit if i in inside[f]][::-1]
        if other:
            kw["text"] = [other]
            m = [i for i in m if other.encode() in docs[i]]
        for threads, k, count in ((1, 3, False), (1, len(docs), False), (4, 10, False), (1, 0, True), (4, 5, True)):
            a = S.raw(regex=q, limit=k, count=count, threads=threads, **kw)
            plans[a["plan"].split(";")[-1]] += 1
            if list(a["top"]) != m[:k] or (count and a["events"] != len(m)):
                bad += 1
                if bad < 9:
                    print("DIFFERENT", repr(q), kw, threads, k, count, a["events"], len(m), a["plan"])
    print(plans.most_common(12))
    print("different", bad, "of", 5 * N)
    return bad


if os.environ.get("FEW_ASK"):
    sys.exit(ask() > 0)
sys.path.insert(0, os.path.join(common.HERE, "..", "ilogs_search", "builders"))
from add import build

shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)
with open(W + "/logs.jsonl", "w") as f:
    for i, t in enumerate(texts()):
        f.write(json.dumps({"text": t, "metadata": {"source": "x", "session": str(i // 9)}}) + "\n")
build([W + "/logs.jsonl"], W + "/index", 4, 0, (), several=True)
from search import Search

DOCS = common.events(Search(W + "/index").ix)
Q = expressions(DOCS)
with multiprocessing.Pool(8) as pool:
    hits = pool.map(expect, [q for q, *_ in Q], chunksize=1)
with open(W + "/ask.json", "w") as f:
    json.dump([(*q, h) for q, h in zip(Q, hits) if h is not None], f)
bad = 0
for ram in "01":
    for m in MODES:
        x = subprocess.run(
            [sys.executable, os.path.abspath(__file__), W, str(N)],
            env={**os.environ, **m, "FEW_ASK": "1", "RAM": ram},
            capture_output=True,
            text=True,
        )
        print("memory" if ram == "1" else "files", m, x.stdout.strip()[-3000:], x.stderr[-600:], flush=True)
        bad += x.returncode != 0
shutil.rmtree(W, ignore_errors=True)
print("without an answer:", hits.count(None))
print("ok" if not bad else "FAILED", len(MODES) * 2 - bad, "of", len(MODES) * 2)
sys.exit(bad > 0)
