"""Ranking by words (words.hpp, Ranker), also with deleted events, and the words that say most about events (terms.hpp) against brute force over all events: idf, scores and the best events, with filters and conditions. python tests/test_words.py INDEX [n]"""

import collections, json, math, os, random, re, sys

H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H + "/.."]
from search import Search

S = Search(sys.argv[1])
ix = S.ix
r = random.Random(int(os.environ.get("SEED", 3)))
docs = []
sid = []
mean = []
for s in range(ix.num_shards):
    t = ix.text_slice(s, 0, ix.shard_n(s) - 1).split(b"\xff")[1:]
    docs += t
    sid += [s] * len(t)
    mean.append(ix.shard_n(s) / len(t))
src = [json.loads(ix.meta_line(i))["metadata"]["source"] for i in range(len(docs))]
N = len(docs)
W = re.compile(rb"[A-Za-z0-9_\x80-\xff]{2,64}")
wc = rb"[A-Za-z0-9_\x80-\xff]"
plans = collections.Counter()
ESC = re.compile(rb"\\(?:[nrt]|u[0-9a-fA-F]{4})")
bare = lambda d: ESC.sub(lambda m: b"\\" * len(m.group(0)), d)  # JSON escapes separate words
raw = docs
low = [re.sub(rb"[A-Z]", lambda m: m.group(0).lower(), bare(d)) for d in docs]
wd = lambda x: re.fullmatch(wc, x) is not None
cased = [bare(d) for d in docs]


def factor(tf, i):
    return max(1, math.ceil(255 * tf / (tf + 1.2 * (0.7 + 0.3 * len(docs[i]) / mean[sid[i]])) - 1e-9))


if r.random() < 0.5:
    dead = set(r.sample(range(N), N // 10))
    S.ix = S.ix.without(sorted(dead))
else:
    dead = set()
after = [
    (d, m.start() + 1) for d in docs for m in re.finditer(rb"\\[A-Z][A-Za-z0-9_]", d)
]  # words after a backslash: \N is no escape, \n is one
for n in range(int(sys.argv[2]) if len(sys.argv) > 2 else 150):
    ws, ex = [], []
    for _ in range(r.randrange(1, 7)):
        d = r.choice(docs)
        m = list(W.finditer(bare(d)))
        if not m:
            continue
        i = r.randrange(len(m))
        if after and r.random() < 0.1:
            d, at = r.choice(after)
            m = list(W.finditer(bare(d)))
            i = next(j for j, x in enumerate(m) if x.end() > at)
        two = r.random() < 0.25 and i + 1 < len(m) and b"\\" not in d[m[i].end() : m[i + 1].start()]
        w = d[m[i].start() : m[i + 1].end()] if two else m[i].group(0)
        if r.random() < 0.25:  # what stands between spaces, with its punctuation: in no list
            m = [x for x in re.findall(rb"[^\s\\\xff\xfa]{2,40}", d) if W.search(x) and not W.fullmatch(x)]
            if m:
                w = r.choice(m)
                w = w[r.choice([0, 0, 1]) :]
                two = False
        if len(w) < 60 and w not in ws:
            ws.append(w)
            ex.append(two)
    if not ws:
        continue
    wt = [r.choice([1, 1, 0.5, 2]) for _ in ws]
    f = ["source", "Eq", r.choice(src)] if r.random() < 0.3 else None
    k = r.choice([1, 10, 50])
    must = [r.choice(docs)[: r.randrange(2, 5)]] if r.random() < 0.2 else []
    no = [r.choice(docs)[5:][: r.randrange(2, 9)] or b"zz"] if r.random() < 0.2 else []
    a = S.rank_raw(ws, wt, ex, text=must, none=no, where=f, limit=k, threads=r.choice([1, 4]))
    T = []
    for w, e in zip(ws, ex):
        q = w if e else re.sub(rb"[A-Z]", lambda m: m.group(0).lower(), w)
        R = re.compile(
            (rb"(?<!" + wc + rb")" if not e or wd(q[:1]) else b"")
            + rb"(?="
            + re.escape(q)
            + (rb"(?!" + wc + rb")" if not e or wd(q[-1:]) else b"")
            + rb")"
        )
        T.append({i: len(R.findall(d)) for i, d in enumerate(cased if e else low) if q in d and R.search(d)})
    idf = [math.log(1 + (N - len(t) + 0.5) / (len(t) + 0.5)) for t in T]
    assert [len(t) for t in T] == [int(x) for x in a["df"]], (n, ws, ex, [len(t) for t in T], a["df"])
    sc = collections.defaultdict(float)
    for t, u, z in zip(T, wt, idf):
        for i, tf in t.items():
            sc[i] += u * z / 255 * factor(tf, i)
    b = sorted(
        (
            (x, i)
            for i, x in sc.items()
            if i not in dead
            and (not f or src[i] == f[2])
            and all(m in docs[i] for m in must)
            and not any(m in docs[i] for m in no if m)
        ),
        reverse=True,
    )[:k]
    assert len(b) == len(a["top"]) and all(abs(x[0] - y) < 1e-6 for x, y in zip(b, a["scores"])), (
        n,
        ws,
        ex,
        f,
        k,
        a["plan"],
        b[:3],
        list(zip(a["scores"], a["top"]))[:3],
    )
    near = (
        sorted(
            (
                (round(x, 9), i)
                for x, i in (
                    (x, i)
                    for i, x in sc.items()
                    if x > b[-1][0] - 1e-6
                    and i not in dead
                    and (not f or src[i] == f[2])
                    and all(m in docs[i] for m in must)
                    and not any(m in docs[i] for m in no if m)
                )
            ),
            reverse=True,
        )[:k]
        if b
        else []
    )  # equal scores: the newer event first
    assert [i for _, i in near] == a["top"], (n, ws, ex, f, k, a["plan"])
    plans[bool(b)] += 1
dfs = collections.Counter(
    w for d in low for w in {x for x in re.findall(rb"[a-z0-9_\x80-\xff]+", d) if 2 <= len(x) <= 64}
)


def terms(ev, most=25):  # as defined in Search.terms, the slow way
    tf = collections.Counter()
    own = collections.Counter()
    v = []
    for d in ev:
        t = ESC.sub(lambda y: b"\\" * len(y.group(0)), docs[d][:200000])
        m = list(re.finditer(rb"[A-Za-z_][A-Za-z0-9_]{2,39}", t))
        c = collections.Counter(x.group(0).lower() for x in m)
        c.update(
            {
                x: n
                for x, n in collections.Counter(
                    t[a.start() : b.end()]
                    for a, b in zip(m, m[1:])
                    if 1 <= b.start() - a.end() <= 2 and b"\\" not in t[a.end() : b.start()]
                ).items()
            }
        )
        for x, n in c.items():
            tf[x] += n / (n + 1.2)
            own[x] += 1
    for x, w in sorted(tf.items(), key=lambda y: (-y[1], y[0]))[:600]:
        if len(ev) > 2 and own[x] < 2:
            continue
        two = re.search(rb"[^A-Za-z0-9_]", x) is not None
        k = S.ix.count_il(x) if two else dfs[x.lower()]
        if k > own[x] and k < (20000 if two else N / 50):
            v.append((math.log(N / k) * w / len(ev), x, two, own[x] / len(ev)))
    return [x[1:] for x in sorted(v, reverse=True)[:most]]


for _ in range(60):
    ev = r.sample(range(N), r.choice([1, 1, 2, 3, 10]))
    assert [tuple(x) for x in S.terms(ev)] == terms(ev), ev
print("ok", n + 1, "rankings, with results:", plans[True])
