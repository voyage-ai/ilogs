"""Ranking by words (words.hpp, Ranker) against brute force over all events: idf, scores and the best events, with filters and conditions. python tests/test_words.py INDEX [n]"""
import collections, json, math, os, random, re, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/.."]
from search import Search
S = Search(sys.argv[1]); ix = S.ix; r = random.Random(int(os.environ.get("SEED", 3))); docs = []; sid = []; mean = []
for s in range(ix.num_shards): t = ix.text_slice(s, 0, ix.shard_n(s) - 1).split(b"\xff")[1:]; docs += t; sid += [s] * len(t); mean.append(ix.shard_n(s) / len(t))
src = [json.loads(ix.meta_line(i))["metadata"]["source"] for i in range(len(docs))]; N = len(docs); W = re.compile(rb"[A-Za-z0-9_\x80-\xff]{2,64}"); wc = rb"[A-Za-z0-9_\x80-\xff]"; plans = collections.Counter()
ESC = re.compile(rb"\\(?:[nrt]|u[0-9a-fA-F]{4})"); bare = lambda d: ESC.sub(lambda m: b"\\" * len(m.group(0)), d)  # JSON escapes separate words
raw = docs; low = [re.sub(rb"[A-Z]", lambda m: m.group(0).lower(), bare(d)) for d in docs]; wd = lambda x: re.fullmatch(wc, x) is not None
cased = [bare(d) for d in docs]
def factor(tf, i): return max(1, math.ceil(255 * tf / (tf + 1.2 * (.7 + .3 * len(docs[i]) / mean[sid[i]])) - 1e-9))
for n in range(int(sys.argv[2]) if len(sys.argv) > 2 else 150):
    ws, ex = [], []
    for _ in range(r.randrange(1, 7)):
        d = r.choice(docs); m = list(W.finditer(bare(d)))
        if not m: continue
        i = r.randrange(len(m)); two = r.random() < .25 and i + 1 < len(m) and b"\\" not in d[m[i].end():m[i + 1].start()]; w = d[m[i].start():m[i + 1].end()] if two else m[i].group(0)
        if len(w) < 60 and w not in ws: ws.append(w); ex.append(two)
    if not ws: continue
    wt = [r.choice([1, 1, .5, 2]) for _ in ws]; f = ["source", "Eq", r.choice(src)] if r.random() < .3 else None; k = r.choice([1, 10, 50]); must = [r.choice(docs)[:r.randrange(2, 5)]] if r.random() < .2 else []
    a = S.rank_raw(ws, wt, ex, text=must, where=f, limit=k, threads=r.choice([1, 4])); T = []
    for w, e in zip(ws, ex):
        q = w if e else re.sub(rb"[A-Z]", lambda m: m.group(0).lower(), w); R = re.compile((rb"(?<!" + wc + rb")" if wd(q[:1]) else b"") + rb"(?=" + re.escape(q) + (rb"(?!" + wc + rb")" if wd(q[-1:]) else b"") + rb")"); T.append({i: len(R.findall(d)) for i, d in enumerate(cased if e else low) if q in d and R.search(d)})
    idf = [math.log(1 + (N - len(t) + .5) / (len(t) + .5)) for t in T]; assert [len(t) for t in T] == [int(x) for x in a["df"]], (n, ws, ex, [len(t) for t in T], a["df"])
    sc = collections.defaultdict(float)
    for t, u, z in zip(T, wt, idf):
        for i, tf in t.items(): sc[i] += u * z / 255 * factor(tf, i)
    b = sorted(((x, i) for i, x in sc.items() if (not f or src[i] == f[2]) and all(m in docs[i] for m in must)), reverse=True)[:k]
    assert len(b) == len(a["top"]) and all(abs(x[0] - y) < 1e-6 for x, y in zip(b, a["scores"])), (n, ws, ex, f, k, a["plan"], b[:3], list(zip(a["scores"], a["top"]))[:3]); plans[bool(b)] += 1
print("ok", n + 1, "rankings, with results:", plans[True])
