"""The best events by a classifier score or number field over many segments. A segment gets the score to beat from the
segments before it and leaves out what cannot win, so the best k must be the first k of the whole ranking (limit: all
events, where no score is ever given on), and that ranking must hold exactly the events that all_events finds.
  SEED=1 python tests/test_ranked.py INDEX FILE.jsonl WORKDIR [N]     FILE.jsonl: logs added as 6 segments of uneven size"""

import json, os, random, re, shutil, sys, warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from search import Search

index, logs, work = sys.argv[1:4]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 400
r = random.Random(int(os.environ.get("SEED", 1)))
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)
lines = open(logs, "rb").read().splitlines(keepends=True)[:4000]
warnings.filterwarnings("error", message=".*no classifier scores")  # set ILOGS_HOME and ILOGS_PYTHON
S = Search(index, ram=False, new_dir=work + "/new")
cuts = [0, 40, 300, 900, 1600, 2400, len(lines)]
for i in range(6):
    with open(f"{work}/{i}.jsonl", "wb") as f:
        f.writelines(lines[cuts[i] : cuts[i + 1]])
    S.add(f"{work}/{i}.jsonl", threads=4)
D = sum(S.ix.text_slice(x, 0, S.ix.shard_n(x) - 1).count(b"\xff") for x in range(S.ix.num_shards))
if os.environ.get("DELETE"):
    S.delete(r.sample(range(D), D // 10))
texts = [json.loads(x)["text"].encode() for x in r.sample(lines, 600)]
ranks = list(S.ix.scored)
fields = ranks + ["time"]
assert len(ranks) >= 3, ranks


def piece(most=12):
    t = r.choice(texts)
    n = r.randint(1, most)
    a = r.randrange(max(1, len(t) - n))
    return t[a : a + n]


def where():
    c = r.random()
    if c < 0.35:
        return None
    if c < 0.6:
        return ["tool", "Eq", r.choice(["Bash", "Read", "Edit", "none of these"])]
    if c < 0.75:
        return ["role", "Eq", r.choice(["assistant", "user", "tool"])]
    if c < 0.85:
        return ["error", "Eq", "error"]
    return [r.choice(ranks), r.choice(["Gte", "Lte"]), r.randrange(256)]


wrong = empty = 0
for i in range(N):
    q = dict(where=where())
    c = r.random()
    if c < 0.45:
        q["text"] = [piece(r.choice([2, 4, 12])) for _ in range(r.choice([1, 1, 2]))]
    elif c < 0.6:
        q["any"] = [piece(), piece()]
    elif c < 0.7:
        q["regex"] = r.choice(
            [
                rb"\d+\.\d+",
                rb"[a-z]+_[a-z]+",
                rb"err\w*",
                rb"(\w+)=\1",
                re.escape(re.sub(rb"[^ -~]", b"", piece(4))) + rb"\w",
            ]
        )
    elif c < 0.75:
        q["fuzzy"] = re.sub(rb"[^a-z]", b"e", piece(9).lower()).decode() + "ation"
    if r.random() < 0.15:
        q["none"] = [piece(3)]
    rank = r.choice(fields)
    every = [int(x) for x in S.all_events(typed=False, **q)]
    whole = S.raw(**q, rank=rank, limit=D)
    assert "regex_as_text" not in whole
    ranking = list(zip(map(int, whole["scores"]), map(int, whole["top"])))
    ok = ranking == sorted(ranking, reverse=True) and sorted(x[1] for x in ranking) == sorted(every)
    empty += not ranking
    for k in (1, 10, r.randint(2, 200)):
        got = S.raw(**q, rank=rank, limit=k, threads=r.choice([1, 3, 16]))
        if list(zip(map(int, got["scores"]), map(int, got["top"]))) != ranking[:k]:
            ok = False
            print("differs", i, rank, k, got["plan"][:200])
    if not ok:
        wrong += 1
        print("wrong", i, {k: v for k, v in q.items() if k == "where"}, rank, len(ranking), len(every))
shutil.rmtree(work, ignore_errors=True)
assert not wrong, f"{wrong} of {N} wrong"
print(f"ok {N} queries, {empty} without a match, over {S.ix.num_shards} segments")
