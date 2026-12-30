"""One Search that stays open while events are added, deleted and merged and tables are made, in random order: after every step
expressions and strings give what a new Search on the same index gives, and what Python says. What an index keeps between
searches must not be taken for that of another state. python tests/test_stale.py FOLDER [SECONDS [SEED]]"""

import json, os, random, re, shutil, sys, time

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders", H + "/ilogs_search/builders"]
from add import build
from search import Search

W, SECONDS, SEED = sys.argv[1], float((sys.argv[2:] or [40])[0]), int((sys.argv[3:] or [1])[0])
r = random.Random(SEED)
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)
WORDS = ["foo", "bar", "foo1", "a", "b", "7", "timeout", "Error", "error", "x-1", "\u00e9", "foobar"]
EXPRESSIONS = [r"^foo", r"^bar$", r"error$", r"\bfoo\b", r"\b[ab]\b", r"^.$", r"^..$", r"^[ab7]$", r"foo.*bar", r"foo\nbar",
               r"fo+ [0-9]", r"^\w+$", r"^(?:foo|bar) ", r"[0-9]$", r"\n", r"^a", r"b$", r"(?i)error", r"a|b", r"^$"]  # fmt: skip
STRINGS = ["foo", "a", "bar", "error", "foo\nbar", "7", "timeout"]


def text():
    """few with line breaks or of 1 or 2 bytes: only then an index keeps the list of these between searches"""
    c = r.random() * RARE
    if c < 0.15:
        return r.choice(["a", "b", "7", "ab", "ba", "\u00e9"])
    if c < 0.3:
        return r.choice(["foo\nbar", "bar\nfoo 1", "a\nb", "line\n\nbreak", "error\na"])
    return " ".join(r.choice(WORDS) for _ in range(r.choice([1, 1, 2, 3, 8])))


files, RARE = 0, 12


def log(n):
    global files
    files += 1
    t = [text() for _ in range(n)]
    with open(f"{W}/{files}.jsonl", "w") as f:
        for x in t:
            f.write(json.dumps({"text": x, "source": "s"}) + "\n")
    return f.name, t


def wanted():
    """by query: the numbers of the events that Python finds"""
    live = [(i, x) for i, x in enumerate(docs) if i not in dead]
    want = {("regex", e): [i for i, x in live if p.search(x.encode())] for e, p in COMPILED.items()}
    return want | {("text", e): [i for i, x in live if e in x] for e in STRINGS}


def check(S, want, what):
    for (kind, e), w in r.sample(sorted(want.items()), 8 if what[0] == "same" else 5):
        a = S.raw(**{kind: e}, limit=10**6, count=True)
        got = sorted(map(int, a["top"]))
        assert got == w and a["events"] == len(w), (
            what,
            kind,
            e,
            len(got),
            a["events"],
            len(w),
            sorted(set(got) ^ set(w))[:5],
        )
        assert S.raw(**{kind: e}, limit=0, count=True)["events"] == len(w), (what, "count", kind, e, len(w))
        assert list(map(int, S.raw(**{kind: e}, limit=2)["top"])) == w[::-1][:2], (what, "newest", kind, e)


def table(n=5000):
    """a log that is taken out and added again with the right source must not be counted with the table of the wrong one"""
    logs = []
    for source in ("base1", "hostA", "hostB"):
        logs.append(f"{W}/{source}.jsonl")
        with open(logs[-1], "w") as f:
            for i in range(n):
                f.write(json.dumps({"text": f"timeout error {i}", "source": source}) + "\n")
    build(logs[:1], W + "/table", 4, several=True)
    S = Search(W + "/table", new_dir=W + "/table_new", threads=4)
    S.add(logs[1], threads=4)
    S.tabulate(threads=4)
    S.delete(range(n, 2 * n))
    S.merge(threads=4, last=1, drop=True)
    S.add(logs[2], threads=4)
    for x in (S, Search(W + "/table", new_dir=W + "/table_new", threads=4)):
        assert x.count("timeout", by="source") == {"base1": n, "hostB": n}, x.count("timeout", by="source")
        assert x.count("timeout", where=("source", "Eq", "hostB")) == n
    S.tabulate(threads=4)
    assert S.ix.tables and S.count("timeout", by="source") == {"base1": n, "hostB": n}


COMPILED = {
    e: re.compile(e.encode(), re.MULTILINE) for e in EXPRESSIONS
}  # of lines and bytes, as the engine reads them
steps, turns, end = 0, 0, time.time() + SECONDS
f, first = log(150)
build([f], W + "/index", 4, several=True)
table()
while time.time() < end or not turns:
    turns += 1
    D = f"{W}/new{turns}"
    S = Search(W + "/index", new_dir=D, threads=4)
    docs, dead, sizes, done = list(first), set(), [], []
    for _ in range(25):
        what = r.choices(["delete", "twice", "few", "add", "merge", "drop", "tabulate"], [4, 4, 1, 4, 2, 1, 1])[0]
        done.append(what)
        if what == "delete":  # several in turn, without a search between them
            for _ in range(r.choice([1, 2, 2, 3])):
                x = {r.randrange(len(docs)) for _ in range(r.choice([1, 1, 5]))}
                S.delete(x)
                dead |= x
        elif what == "twice":  # one search, two deletions, the same search: the second can lie where the first has lain
            e = r.choice(EXPRESSIONS)
            for _ in range(4):
                n = S.count(regex=e)
                w = [i for i, x in enumerate(docs) if i not in dead and COMPILED[e].search(x.encode())]
                assert n == len(w), (done, "twice", e, n, len(w))
                for x in r.sample(w, min(len(w), 2)):
                    S.delete([x])
                    dead.add(x)
        elif what == "few":
            x = {i for i, y in enumerate(docs) if len(y) < 3 and r.random() < 0.3}
            S.delete(x)
            dead |= x
        elif what == "add":
            f, t = log(r.choice([1, 2, 3, 20, 70, 140]))
            S.add(f, threads=4)
            docs += t
            sizes.append(len(t))
        elif what in ("merge", "drop"):
            last = r.choice([0, 2])
            m = sizes[-last:]
            begin = len(docs) - sum(m)
            gone = {d for d in dead if d >= begin} if what == "drop" else set()
            S.merge(threads=4, last=last, drop=what == "drop")
            if len(m) > 1 or gone:
                left = sum(m) - len(gone)
                sizes[len(sizes) - len(m) :] = [left] * (left > 0)
                docs = [x for i, x in enumerate(docs) if i not in gone]
                dead = {d - sum(g < d for g in gone) for d in dead - gone}
        else:
            S.tabulate(threads=4)
        want = wanted()
        check(S, want, ("same", done))
        check(Search(W + "/index", new_dir=D, threads=4, ram=r.random() < 0.5), want, ("new", done))
        steps += 1
        if time.time() > end and steps > 25:
            break
shutil.rmtree(W)
print("ok", steps, "steps,", turns, "indexes")
