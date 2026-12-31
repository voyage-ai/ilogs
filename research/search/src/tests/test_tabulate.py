"""Search.tabulate reads the segments one by one: every answer with its table must equal the one without a table, with new
segments, deleted events and strings chosen again, and neither success nor failure may leave a file behind.
  SEED=1 python tests/test_tabulate.py INDEX FILE.jsonl WORKDIR [N=150]"""

import json, os, random, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../ilogs_search/builders")
import add
from search import Search

index, logs, work = sys.argv[1:4]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 150
r = random.Random(int(os.environ.get("SEED", 1)))
os.environ["TOTALS_ROWS"] = "32"
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)
lines = open(logs, "rb").read().splitlines(keepends=True)
S = Search(index, ram=False, new_dir=work + "/new")
new, at, used = [], 0, 0


def grow(k):
    global at
    for _ in range(k):
        to = at + r.choice([40, 300, 900])
        with open(work + "/part.jsonl", "wb") as f:
            f.writelines(lines[at:to])
        new.extend(json.loads(x)["text"].encode() for x in lines[at:to])
        at = to
        S.add(work + "/part.jsonl", threads=8)


def files():
    return sorted(x for x in os.listdir(work + "/new") if x.startswith("totals_") and not x.endswith(".sums"))


def answer(ix, q):
    was, S.ix = S.ix, ix
    try:
        a = S.raw(**q)
    finally:
        S.ix = was
    g = {str(k): int(v) for k, v in dict(a.get("groups") or {}).items()}
    return ([int(x) for x in a["top"]], int(a["events"]), sorted(g.items())), "table" in a["plan"]


def check():
    global used
    assert S.ix.tables[0][1:] == (0, S.ix.num_shards) and files() == [os.path.basename(S.table)], (S.ix.tables, files())
    plain = S.ix.with_tables([])
    assert not plain.tables
    for _ in range(N):
        t = r.choice(new)
        n = min(r.choice([1, 2, 4, 8, 20]) for _ in range(2))
        a = r.randrange(max(1, len(t) - n))
        q = dict(text=[t[a : a + n]] if r.random() < 0.9 else [], limit=r.choice([0, 0, 10]), count=True)
        q["where"] = r.choice([None, None, ["tool", "Eq", "Bash"], ["role", "Eq", "assistant"], ["error", "Eq", "error"]])
        q |= r.choice([{}, {}, dict(by="tool"), dict(by="role"), dict(by="time", step=86400)])
        x, table = answer(S.ix, q)
        y, no = answer(plain, q)
        assert x == y and not no, ({k: v for k, v in q.items() if k != "text"}, x[1:], y[1:])
        used += table


grow(3)
S.tabulate(8)
check()
S.delete(r.sample(range(S.ix.ndocs()), 100))
check()
grow(2)
S.tabulate(8)
check()
S.tabulate(8, new=True)
check()
# the program fails at the second of the new segments: the table of before stays, and nothing else
grow(3)
had, run, calls = S.table, add.run, []


def fails(*a):
    calls.append(a)
    if len(calls) == 2:
        open(a[1], "wb").write(b"half")
        raise RuntimeError("full disk")
    return run(*a)


for again in (False, True):
    add.run, calls[:] = fails, []
    try:
        S.tabulate(8, new=again)
        raise AssertionError("no error")
    except RuntimeError as e:
        assert "full disk" in str(e)
    finally:
        add.run = run
    assert S.table == had and files() == [os.path.basename(had)], files()
S.tabulate(8)
check()
shutil.rmtree(work)
assert used > N, used
print("same answers,", used, "of", 5 * N, "with the table")
