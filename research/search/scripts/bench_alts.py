"""Alternatives that agents searched for (a|b|c, plain parts): newest 10 events of any part and the events of every part, one part after another against all
parts (and segments) at once. bench_alts.py INDEX QUERIES_GREP OUT THREADS..."""

import json, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ilogs_search", os.environ["ILOGS_BUILD"]))
import ilogs_search

ix = ilogs_search.Index(sys.argv[1], True)
Q = [[a.encode() for a in x["alts"] if a] for x in json.load(open(sys.argv[2])) if x["cls"] == "alternatives"]
Q = [q for q in Q if q]
q = lambda v, p: sorted(v)[int(p * len(v))] * 1e6
T = time.perf_counter
res = {"searches": len(Q), "parts": sum(map(len, Q)) / len(Q)}
ref = None
for name, th in [("one by one", 1)] + [("together", int(t)) for t in sys.argv[4:]]:
    ilogs_search.set_param("seg_threads", th)
    v, out = [], []
    for a in Q:
        t = T()
        if name == "together":
            n, top = ix.events_any(a, 10**6, 10)
        else:
            r = [ix.events(x, 10**6, 10) for x in a]
            n = [(x[0], x[1]) for x in r]
            top = sorted({d for x in r for d in x[2]}, reverse=True)[:10]
        v.append(T() - t)
        out.append(([tuple(c) for c in n], list(top)))
    ref = ref or out
    assert out == ref
    res[f"{name} {th}"] = v
    print(f"{name}, {th} threads: median {q(v, 0.5):.1f} p90 {q(v, 0.9):.1f} p99 {q(v, 0.99):.1f} us", flush=True)
json.dump(res, open(sys.argv[3], "w"))
