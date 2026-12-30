"""Speed of the query types on agent logs: newest 10 events (1 and 16 threads) and exact number of events (16 threads) for the searches of agents with filters, several strings,
regular expressions, ignoring case, and events per tool. No query text in the output. bench_types.py INDEX QUERIES_GREP OUT [n]"""

import collections, json, os, random, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from search import Search

S = Search(sys.argv[1])
n = int(sys.argv[4]) if len(sys.argv) > 4 else 300
r = random.Random(4)
Q = json.load(open(sys.argv[2]))
T = time.perf_counter
plain = [x["q"] for x in Q if x["cls"] == "plain" and x["q"].strip()]
rx = [x for x in Q if x["cls"] == "regex"]
alt = [x["alts"] for x in Q if x["cls"] == "alternatives"]
r.shuffle(plain)
r.shuffle(rx)
r.shuffle(alt)
N = S.ix.ndocs()
some = [r.randrange(N) for _ in range(n)]
sess = [json.loads(S.ix.meta_line(d))["metadata"]["session"] for d in some[:20]]
W = {
    "tool = Bash": ["tool", "Eq", "Bash"],
    "result = error": ["error", "Eq", "error"],
    "role = assistant": ["role", "Eq", "assistant"],
    "one session": None,
    "last 30 days of the data": ["time", "Gte", 1796000000 - 30 * 86400],
}
K = collections.OrderedDict()
K["text"] = [dict(text=q) for q in plain[:n]]
for w, f in W.items():
    K["text, " + w] = [dict(text=q, where=f or ["session", "Eq", r.choice(sess)]) for q in plain[:n]]
K["filter only, tool = Bash"] = [dict(where=W["tool = Bash"])] * 20
K["two strings"] = [dict(text=[a, b]) for a, b in zip(plain[:n], plain[n : 2 * n])]
K["text without another"] = [dict(text=a, none=[b]) for a, b in zip(plain[:n], plain[n : 2 * n])]
K["one of several strings"] = [dict(any=[a for a in x if a]) for x in alt[:n]]
K["regular expression"] = [dict(regex=x["q"], ignore_case=x["ic"]) for x in rx[:n]]
K["regular expression, tool = Bash"] = [dict(regex=x["q"], ignore_case=x["ic"], where=W["tool = Bash"]) for x in rx[:n]]
K["ignoring case"] = [dict(text=q, ignore_case=True) for q in plain[:n]]
from search import SCORES

have = S.ix.query([], [], None, False, False, None, 1, False, "", 1, 1, "")
K["highest classifier score"] = [dict(rank=c) for c in SCORES] * 5
K["highest score, tool = Bash"] = [dict(rank=c, where=W["tool = Bash"]) for c in SCORES] * 5
K["text, by classifier score"] = [dict(text=q, rank=r.choice(SCORES)) for q in plain[:n]]
typo = [q for q in plain if 9 <= len(q.encode()) <= 60][:n]
swap = lambda q: (lambda i: q[:i] + q[i + 1 :])(r.randrange(1, len(q) - 1))
K["one typo"] = [dict(fuzzy=swap(q), typos=1) for q in typo]
K["two typos"] = [dict(fuzzy=swap(swap(q)), typos=2) for q in typo if len(q.encode()) > 12]
K["text as typed"] = [dict(text=q, typed=True) for q in plain[:n]]
K["regular expression as typed"] = (
    [dict(regex=x["q"], ignore_case=x["ic"], typed=True) for x in rx[:n]] if rx and isinstance(rx[0], dict) else []
)
if os.environ.get("ONLY"):
    K = collections.OrderedDict((k, v) for k, v in K.items() if os.environ["ONLY"] in k)  # part of the rows
q50 = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] * 1e3
out = {}
for k, qs in K.items():
    R = []
    for q in qs:
        x = {}
        try:
            for name, kw in (
                ("new1", dict(threads=1)),
                ("new16", dict(threads=16)),
                ("count16", dict(threads=16, limit=0, count=True)),
                ("tools16", dict(threads=16, limit=0, by="tool")),
                ("count1", dict(threads=1, limit=0, count=True)),
                ("tools1", dict(threads=1, limit=0, by="tool")),
            ):
                if (
                    name[:5] == "tools"
                    and k not in ("text", "regular expression", "filter only, tool = Bash")
                    or name[:5] == "count"
                    and "rank" in q
                    or name[-1] == "1"
                    and name != "new1"
                    and ("regex" in q or "fuzzy" in q or os.environ.get("ONE") == "0")
                ):
                    continue
                t = T()
                a = S.raw(**q, **kw)
                x[name] = T() - t
                x["plan_" + name] = a["plan"]
                x["events"] = max(x.get("events", -1), a["events"])
                x["gave_up"] = a["regex_gave_up"]
        except Exception as e:
            x = {"error": type(e).__name__ + ": " + str(e)[:60]}
        R.append(x)
    out[k] = R
    g = [x for x in R if "error" not in x]
    f = lambda c: (
        "%.3f / %.1f / %.0f" % tuple(q50([x[c] for x in g if c in x], p) for p in (0.5, 0.9, 0.99))
        if any(c in x for x in g)
        else "-"
    )
    print(
        f"{k:34s} n {len(g):4d} errors {len(R) - len(g):3d} | ms median / p90 / p99: newest 10, 1 thread {f('new1')} | 16 threads {f('new16')} | count, 16 threads {f('count16')} | per tool {f('tools16')} | 1 thread: count {f('count1')} | per tool {f('tools1')}",
        flush=True,
    )
long = [
    " ".join(x) for x in zip(*[iter([w for q in plain for w in __import__("re").findall(r"[A-Za-z]{3,}", q)])] * 3)
][:n]
for name, qs, f in (
    ()
    if os.environ.get("ONLY")
    else (
        ("ranking by 3 words", long, lambda q, th: S.rank_raw(q.split(), threads=th)),
        ("events like one event", some, lambda d, th: S.like_raw(d, threads=th)),
    )
):
    R = []
    for q in qs:
        x = {}
        for th in (1, 16):
            t = T()
            a = f(q, th)
            x[f"new{th}"] = T() - t
        x["plan_new16"] = a["plan"]
        R.append(x)
    out[name] = R
    print(
        f"{name:34s} n {len(R):4d} | ms median / p90 / p99: 1 thread %.3f / %.1f / %.0f | 16 threads %.3f / %.1f / %.0f"
        % (
            *[q50([x["new1"] for x in R], p) for p in (0.5, 0.9, 0.99)],
            *[q50([x["new16"] for x in R], p) for p in (0.5, 0.9, 0.99)],
        ),
        flush=True,
    )
json.dump(out, open(sys.argv[3], "w"))
print("errors", collections.Counter(x["error"] for v in out.values() for x in v if "error" in x).most_common(5))
