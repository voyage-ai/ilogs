"""Rankings by words and similar events with ranks.bin (index/ranks.hpp): alone per segment, many segments in one file,
and segments that lack it. Everything must equal the answers of a process that does not read these files and so asks
every segment. A search whose time is over must leave whole pieces, and all of them together must give the same.
  SEED=1 python tests/test_ranks.py INDEX FILE.jsonl WORKDIR [N=400]"""

import json, os, random, re, shutil, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from search import Search, _module


def ask(S, q):
    q = dict(q)
    like = q.pop("like", None)
    if like is not None:
        a = S.like_raw(like, **q)
        return [list(map(int, a["top"])), list(map(float, a["scores"])), [[repr(x) for x in t] for t in S.terms(like)]]
    words = [x.encode("latin1") for x in q.pop("words")]
    a = S.rank_raw(words, **q)
    return [list(map(int, a["top"])), list(map(float, a["scores"])), list(map(int, a["df"])), int(a["n"])]


def in_parts(S, q, r):
    """the best events with no time for more than a part of the segments: what is left is asked for again"""
    words = [x.encode("latin1") for x in q["words"]]
    n, k = S.ix.num_shards, q["limit"]
    piece = sorted(r.randrange(max(1, n // 3)) for _ in range(n)) if r.random() < 0.5 else list(range(n))
    q = {x: y for x, y in q.items() if x != "words"} | {"idf": S.rank_raw(words, exact=q["exact"], limit=0)["idf"]}
    todo, best, rounds = list(range(n)), [], 0
    while todo:
        share = _module().Share(n, [(i, i + 1) for i in todo], 0.0, piece)
        a = S.rank_raw(words, **q, share=share)
        best = sorted(best + list(zip(map(float, a["scores"]), map(int, a["top"]))), reverse=True)[:k]
        late = {piece[i] for i in share.left}
        left = [i for i in todo if piece[i] in late]
        assert len(left) < len(todo), "the search does not get on"
        todo, rounds = left, rounds + 1
    return [[x for _, x in best], [x for x, _ in best]], rounds


index, logs, work = sys.argv[1:4]
if os.environ.get("ILOGS_NORANKS"):  # the other process
    S = Search(index, ram=False, new_dir=work + "/plain")
    assert not any("rank" in os.path.basename(f) for f in S.ix.files())
    json.dump([ask(S, q) for q in json.load(open(work + "/queries.json"))], open(work + "/plain.json", "w"))
    sys.exit()
N = int(sys.argv[4]) if len(sys.argv) > 4 else 400
r = random.Random(int(os.environ.get("SEED", 1)))
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work + "/plain")
lines = open(logs, "rb").read().splitlines(keepends=True)[:4000]
S = Search(index, ram=False, new_dir=work + "/new")
S._together = lambda ix: Search._together(S, ix, 3)
at = 0
for i in range(21):
    to = at + r.choice([3, 40, 100, 180])
    with open(f"{work}/{i}.jsonl", "wb") as f:
        f.writelines(lines[at:to])
    at = to
    S.add(f"{work}/{i}.jsonl", threads=8)
    if i == 12 and r.random() < 0.5:
        S.delete(r.sample(range(S.ix.ndocs()), 60))
state = json.load(open(work + "/new/state.json"))
assert state["ranks"] and all(os.path.exists(f) for f, _ in state["ranks"]), state
if r.random() < 0.5:  # a segment of an older version
    for f in ("ranks.bin", "sums.bin"):
        os.remove(f"{state['segments'][-1][0]}/{f}")
json.dump({k: state[k] for k in ("segments", "deleted")}, open(work + "/plain/state.json", "w"))
S = Search(index, ram=False, new_dir=work + "/new")
files = [os.path.basename(f) for f in S.ix.files() if "rank" in os.path.basename(f)]
assert any(f != "ranks.bin" for f in files) and "ranks.bin" in files, files

texts = [json.loads(x)["text"].encode() for x in r.sample(lines[:at], min(at, 500))]
queries = []
while len(queries) < N:
    q = dict(limit=r.choice([1, 3, 10, 10, 100]), threads=r.choice([1, 1, 3]))
    if r.random() < 0.4:
        q["where"] = r.choice([["tool", "Eq", "Bash"], ["role", "Eq", "assistant"], ["bytes", "Lt", 300]])
    if r.random() < 0.2:
        q["like"] = r.sample(range(S.ix.ndocs()), r.choice([1, 1, 3]))
    else:
        words, exact = [], []
        for _ in range(r.choice([1, 2, 3, 3, 5, 9])):
            t = r.choice(texts)
            x = r.choice(re.findall(rb"[A-Za-z0-9_]{2,40}", t) or [b"zzqx"])
            y = re.search(re.escape(x) + rb"[^A-Za-z0-9_\\\x80-\xff]{1,2}[A-Za-z0-9_]{2,40}", t)
            exact.append(bool(y) and r.random() < 0.3)
            words.append((y.group(0) if exact[-1] else x).decode("latin1"))
        q |= dict(words=words, exact=exact)
    queries.append(q)
json.dump(queries, open(work + "/queries.json", "w"))
env = dict(os.environ, ILOGS_NORANKS="1")
subprocess.run([sys.executable, __file__, index, logs, work], env=env, check=True)
right = json.load(open(work + "/plain.json"))
found = parts = 0
for q, x in zip(queries, right):
    y = json.loads(json.dumps(ask(S, q)))
    assert x == y, (q, x, y)
    found += bool(x[0])
    if "words" in q:
        z, rounds = in_parts(S, q, r)
        assert z == x[:2], (q, x, z, rounds)
        parts += rounds > 1
assert found > N / 3 and parts > N / 10, (found, parts)
print(f"ok {N} queries over {S.ix.num_shards} segments, {found} with results, {parts} in several parts; {files}")
