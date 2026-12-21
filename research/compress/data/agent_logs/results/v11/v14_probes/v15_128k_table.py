"""python v15_128k_table.py <ref.json> <x.json> ...: % bits of x vs ref on the common documents, total and per position bucket / set."""
import json, sys
from collections import defaultdict
ref = json.load(open(sys.argv[1]))
R = {d["doc"]: d for d in ref["docs"]}
for f in sys.argv[2:]:
    x = json.load(open(f))
    X = {d["doc"]: d for d in x["docs"] if d["doc"] in R}
    pct = lambda a, b: round(100 * (a / b - 1), 3)
    out = dict(name=x["name"], docs=len(X), total=pct(sum(d["bits"] for d in X.values()), sum(R[i]["bits"] for i in X)))
    out["buckets"] = {b: pct(sum(d["buckets"][b] for d in X.values()), sum(R[i]["buckets"][b] for i in X)) for b in next(iter(X.values()))["buckets"]}
    s = defaultdict(lambda: [0.0, 0.0, 0])
    for i, d in X.items():
        s[d["set"]][0] += d["bits"]; s[d["set"]][1] += R[i]["bits"]; s[d["set"]][2] += 1
    out["sets"] = {k: [pct(a, b), n] for k, (a, b, n) in s.items()}
    out["mean_of_docs"] = round(sum(pct(d["bits"], R[i]["bits"]) for i, d in X.items()) / len(X), 3)
    print(json.dumps(out))
