"""The table of counts (Search.tabulate) and the bits of many segments in one file (Search._together) on the same index:
the table then covers some segments and the files others, with borders at different places. Counts, groups and events
must equal those of a process that uses neither.
  SEED=1 python tests/test_together.py INDEX FILE.jsonl WORKDIR [N=300]"""

import json, os, random, shutil, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from search import Search


def answers(S, queries):
    out = []
    for q in queries:
        q = dict(q, text=[x.encode("latin1") for x in q["text"]])
        a = S.raw(**q, threads=q["limit"] % 3 + 1)
        g = {str(k): int(v) for k, v in dict(a.get("groups") or {}).items()}
        out.append([[int(x) for x in a["top"]], int(a["events"]), sorted(g.items())])
    return json.loads(json.dumps(out))


index, logs, work = sys.argv[1:4]
if os.environ.get("ILOGS_NOROUTE"):  # the other process
    S = Search(index, ram=False, new_dir=work + "/plain")
    json.dump(answers(S, json.load(open(work + "/queries.json"))), open(work + "/plain.json", "w"))
    sys.exit()
N = int(sys.argv[4]) if len(sys.argv) > 4 else 300
r = random.Random(int(os.environ.get("SEED", 1)))
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work + "/plain")
lines = open(logs, "rb").read().splitlines(keepends=True)[:4000]
S = Search(index, ram=False, new_dir=work + "/new")
many = r.choice([2, 3, 4])
S._together = lambda ix: Search._together(S, ix, many)
tables = sorted(r.sample(range(3, 21), 2))
os.environ["TOTALS_ROWS"] = "64"
at = 0
for i in range(21):
    to = at + r.choice([40, 100, 180])
    with open(f"{work}/{i}.jsonl", "wb") as f:
        f.writelines(lines[at:to])
    at = to
    S.add(f"{work}/{i}.jsonl", threads=8)
    if i in tables:
        S.tabulate(8)
    if i == tables[0] + 1 and r.random() < 0.5:
        S.delete(r.sample(range(S.ix.ndocs()), 60))
last = r.choice([0, 0, 2, 5])  # merge the newest: their files no longer fit, nor does a table that has them
if last:
    stays = S.ix.tables[0][2] <= S.ix.num_shards - last  # the table has none of the segments that are merged
    S.merge(8, last=last, drop=r.random() < 0.5)
    assert (S.table is not None) == stays, (S.table, stays)
    if r.random() < 0.5 or not stays:
        S.tabulate(8)
state = json.load(open(work + "/new/state.json"))
assert state["table"] and state["routes"], state
for f in [state["table"], *(f for f, _ in state["routes"])]:
    assert os.path.exists(f), f
json.dump({k: state[k] for k in ("segments", "deleted")}, open(work + "/plain/state.json", "w"))
texts = [json.loads(x)["text"].encode() for x in r.sample(lines[:at], 300)]
queries = []
for i in range(N):
    text = []
    if r.random() < 0.9:
        t = r.choice(texts)
        n = r.choice([1, 3, 6, 12, 30])
        a = r.randrange(max(1, len(t) - n))
        text = [t[a : a + n].decode("latin1")]
    f = r.choice([None, None, ["tool", "Eq", "Bash"], ["role", "Eq", "assistant"], ["error", "Eq", "error"]])
    q = dict(text=text, where=f, limit=r.choice([0, 0, 10, 50]), count=True)
    c = r.random()
    if c < 0.25:
        q["by"] = r.choice(["tool", "role", "source"])
    elif c < 0.4:
        q |= dict(by="time", step=86400)
    queries.append(q)
json.dump(queries, open(work + "/queries.json", "w"))
env = dict(os.environ, ILOGS_NOROUTE="1")
subprocess.run([sys.executable, __file__, index, logs, work], check=True, env=env)
right = json.load(open(work + "/plain.json"))
again = Search(index, ram=False, new_dir=work + "/new")  # as another process would open it
used = sum("table" in S.raw(text=[], count=True, limit=0)["plan"] for _ in range(1))
wrong = 0
for name, x in (("same", S), ("opened again", again)):
    for i, (a, b) in enumerate(zip(answers(x, queries), right)):
        if a != b:
            wrong += 1
            print("differs", name, i, {k: v for k, v in queries[i].items() if k != "text"}, a[1:], b[1:])
shutil.rmtree(work, ignore_errors=True)
assert not wrong and (used or last), (wrong, used)
print(
    f"ok {N} queries, {S.ix.num_shards} segments, files of {[n for _, n in state['routes']]}, tables after {tables}, merged {last}"
)
