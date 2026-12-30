"""share: a search of many pieces in one call, of which some are left as the time is over (serve.py). Each piece is done as
a whole or left as a whole: the answer is that of the pieces that are not named as left, no event twice and none lost.
No server and no waiting: the time is over from the start, or after some microseconds. The reference is plain Python for
strings, and a search of each piece alone for the rest. python tests/test_share.py FOLDER [SEED [QUERIES]]"""

import collections, json, os, random, shutil, sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders", H + "/ilogs_search/builders"]
import serve
from add import build
from search import Search

out, seed, N = sys.argv[1], int((sys.argv[2:] or [1])[0]), int((sys.argv[3:] or [6000])[0])
r = random.Random(seed)
PIECES, SEGMENTS, EVENTS, T0 = 6, 8, 12, 1782864000
shutil.rmtree(out, ignore_errors=True)
os.makedirs(out)
WORDS = ["".join(r.choices("abcdefgh", k=r.randint(2, 5))) for _ in range(60)]
texts, found, files = [], [], 0
for i in range(PIECES):
    texts.append([])
    os.makedirs(f"{out}/n{i}")
    for j in range(SEGMENTS):
        files += 1
        with open(f"{out}/{files}.jsonl", "w") as f:
            for _ in range(EVENTS):
                t = " ".join(r.choices(WORDS, k=r.randint(1, 5)))
                t = json.dumps({"role": r.choice(["user", "tool"]), "timestamp": T0 + r.randrange(50), "content": t})
                texts[-1].append(t)
                f.write(json.dumps({"text": t, "metadata": {"source": "a", "session": "s"}}) + "\n")
        if j:
            S.add([f"{out}/{files}.jsonl"], threads=2)
        else:
            build([f"{out}/{files}.jsonl"], f"{out}/p{i}", 2, 0, (), several=True)
            S = Search(f"{out}/p{i}", new_dir=f"{out}/n{i}", threads=2)
    found.append(S)
unit = serve._Unit(list(enumerate(found)))
assert not unit.whole and not unit.single, "pieces of several segments"


def query():
    q, c = {}, r.random()
    if c < 0.6:
        w = r.choice(WORDS)
        a = r.randrange(len(w) - 1)
        q["text"] = [w[a : a + r.randint(2, 4)]]
    elif c < 0.7:
        q["text"] = r.sample(WORDS, 2)
    elif c < 0.8:
        q["any"] = r.sample(WORDS, 2)
    elif c < 0.9:
        q["regex"] = r.choice(WORDS)[:2] + "[a-d]"
    if r.random() < 0.3:
        q["where"] = r.choice([("role", "Eq", "tool"), ("time", "Gte", T0 + 45), ("time", "Lt", T0 + 3)])
    c = r.random()
    if c < 0.3:
        q["rank"] = "time"
    elif c < 0.5:
        q["by"] = "role"
    q["count"] = not q.get("rank") and r.random() < 0.8
    q["limit"] = r.choice([1, 3, 10, 1000])
    return q


def order(hits, k):
    return sorted(hits, key=lambda x: (-x[0], -x[1], -x[2]))[:k]


seen = collections.Counter()
for n in range(N):
    q, places = query(), []
    for a in range(PIECES):
        if r.random() < 0.85:
            places.append((a, a + 1))
    if not places:
        continue
    share = unit.share(places, r.choice([-1, -1, 0, 1e-6, 1e-5, 3e-5, 1e-4, 1]))
    threads = r.choice([1, 1, 4])
    words = r.random() < 0.1
    if words:
        w = r.sample(WORDS, 2)
        given = dict(idf=[1.0, 2.0])
        x = unit.S.rank_raw(w, limit=q["limit"], share=share, threads=threads, **given)
        ask = lambda S: S.rank_raw(w, limit=q["limit"], threads=1, **given)
    else:
        x = unit.S.raw(share=share, threads=threads, **q)
        ask = lambda S: S.raw(threads=1, **q)
    left = {unit.of[i] for i in share.left}
    done = [a for a, _ in places if a not in left]
    say = (seed, n, "words" if words else q, "places", places, "left", sorted(left))
    assert done and left <= {a for a, _ in places}, say
    alone = {p: ask(found[p]) for p, _ in places}
    every = [(s, p, d) for p, y in alone.items() for s, d in zip(y["scores"] or [0] * len(y["top"]), y["top"])]
    hits, alone = [x for x in every if x[1] in done], {p: alone[p] for p in done}
    got = unit.hits(x["scores"] or [0] * len(x["top"]), x["top"])
    if words or q.get("rank"):  # what the best events of a piece that is left keep out may be missing: they come again
        assert got == order(hits, len(got)), (say, got, order(hits, q["limit"]))
        need = [x for x in order(every, q["limit"]) if x[1] in done]
        assert got[: len(need)] == need and len(got) <= q["limit"], (say, got, need)
    elif len(got) == q["limit"] or q["count"] or q.get("by"):
        assert got == order(hits, q["limit"]), (say, got, order(hits, q["limit"]))
    else:
        assert got == order(hits, len(hits)), (say, got, hits)
    if not words and (q["count"] or q.get("by")):
        right = sum(y["events"] for y in alone.values())
        assert x["events"] == right, (say, "events", x["events"], "right", right)
        if set(q) == {"text", "count", "limit"} and len(q["text"]) == 1:
            assert right == sum(q["text"][0] in t for p in done for t in texts[p]), say
            seen["strings"] += 1
    if q.get("by") and not words:
        g = collections.Counter()
        for y in alone.values():
            g.update(y["groups"])
        assert x["groups"] == dict(g), (say, x["groups"], dict(g))
    seen["searches"] += 1
    seen["with pieces left"] += bool(left)
    seen["pieces left"] += len(left)
shutil.rmtree(out)
assert seen["with pieces left"] > seen["searches"] / 4 and seen["strings"], seen
print("ok", dict(seen))
