"""Ranking by words (Ranker) against brute force: scores of all events. python tests/test_words.py INDEX [n]"""
import collections, json, math, os, random, re, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/.."]
from search import Search
S = Search(sys.argv[1]); ix = S.ix; r = random.Random(int(os.environ.get("SEED", 3))); docs = []
for s in range(ix.num_shards): docs += ix.text_slice(s, 0, ix.shard_n(s) - 1).split(b"\xff")[1:]
src = [json.loads(ix.meta_line(i))["metadata"]["source"] for i in range(len(docs))]; N = len(docs); base = []; W = re.compile(rb"[A-Za-z0-9_]{2,}"); wc = rb"[A-Za-z0-9_\x80-\xff]"; plans = collections.Counter()
sh = [ix.shard_n(s) for s in range(ix.num_shards)]; nd = [t.count(b"\xff") for t in (ix.text_slice(s, 0, ix.shard_n(s) - 1) for s in range(ix.num_shards))]; mean = [a / b for a, b in zip(sh, nd)]; sid = [s for s, k in enumerate(nd) for _ in range(k)]
for n in range(int(sys.argv[2]) if len(sys.argv) > 2 else 150):
    ws = list(dict.fromkeys(r.choice(W.findall(r.choice(docs)) or [b"error"]) for _ in range(r.randrange(1, 7)))); wt = [r.choice([1, 1, .5, 2]) for _ in ws]; ic = r.random() < .3; f = ["source", "Eq", r.choice(src)] if r.random() < .3 else None; k = r.choice([1, 10, 50])
    a = ix.words([[w] for w in ws], wt, ic, [], [], f, k, 1.2, .3, r.choice([1, 4])); low = (lambda b: b.lower()) if ic else (lambda b: b); idf = []
    for w in ws:
        if ic: v = collections.Counter(m for d in docs for m in {x.group(0) for x in re.finditer(rb"(?i)(?=(" + re.escape(w) + rb"))", b"")}); forms = {x for d in docs for x in re.findall(rb"(?i)(?=(" + re.escape(w) + rb"))", d)}; df = sum(sum(x in d for d in docs) for x in forms)
        else: df = sum(w in d for d in docs)
        df = min(df, N); idf.append(math.log(1 + (N - df + .5) / (df + .5)))
    assert all(abs(x - y) < 1e-9 for x, y in zip(idf, a["idf"])), (n, ws, ic, idf, a["idf"])
    R = [re.compile((rb"(?i)" if ic else b"") + rb"(?<!" + wc + rb")(?=" + re.escape(w) + rb"(?!" + wc + rb"))") for w in ws]; sc = []
    for i, d in enumerate(docs):
        if f and src[i] != f[2]: continue
        x = 0
        for q, u, z in zip(R, wt, idf):
            tf = len(q.findall(d))
            if tf: x += u * z * tf * 2.2 / (tf + 1.2 * (1 - .3 + .3 * len(d) / mean[sid[i]]))
        if x > 0: sc.append((x, i))
    sc.sort(reverse=True); b = sc[:k]; assert len(b) == len(a["top"]) and all(abs(x[0] - y) < 1e-6 for x, y in zip(b, a["scores"])), (n, ws, ic, f, k, a["plan"], b[:3], list(zip(a["scores"], a["top"]))[:3]); plans[a["plan"].split(";")[0]] += 1
print("ok", n + 1, "rankings", dict(plans.most_common(8)))
