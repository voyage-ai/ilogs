"""Compare the tuned gain deltas saved by gains_det.py: per tag, how many int entries differ between runs (and across tags)
and the largest difference. Run: .venv/bin/python data/benchmarks/gains_det_compare.py /data20/.../gains_det [out.json]"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
runs = {p.stem: dict(np.load(p)) for p in sorted(d.glob("*.npz"))}


def diff(a, b):
    ks = sorted(set(a) | set(b))
    n = tot = mx = 0
    for k in ks:
        x = a.get(k, np.zeros_like(b.get(k)))
        y = b.get(k, np.zeros_like(x))
        dd = np.abs(x.astype(np.int64) - y.astype(np.int64))
        n += int((dd > 0).sum()); tot += dd.size; mx = max(mx, int(dd.max()) if dd.size else 0)
    return dict(differ=n, of=tot, max_abs=mx)


rows = [dict(a=a, b=b, **diff(runs[a], runs[b])) for a, b in itertools.combinations(sorted(runs), 2)]
for r in rows:
    print(f"{r['a']:>24} vs {r['b']:<24} differ {r['differ']:>6} of {r['of']}  max |d| {r['max_abs']}")
if len(sys.argv) > 2:
    json.dump(rows, open(sys.argv[2], "w"), indent=1)
