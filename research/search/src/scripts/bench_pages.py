"""Newest k events of the strings of run_base.sbatch with 256 or more matches, for k = 10, 100, 1000 and 1 or 16 threads. bench_pages.py INDEX DIR OUT"""

import json, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ilogs_search", os.environ["ILOGS_BUILD"]))
import ilogs_search

ix = ilogs_search.Index(sys.argv[1], True)
Q = json.load(open(sys.argv[2] + "/q.json"))
q50 = lambda v, p: sorted(v)[int(p * len(v))] * 1e6
rows = []
for x in Q:
    b = x["q"].encode()
    o, n, t, g = ix.events(b, 10**6, 10)
    if g < 0 or n <= 10:
        continue
    r = {"set": x["set"], "occ": o, "events": n}
    for th in (1, 16):
        ilogs_search.set_param("ev_threads", th)
        for k in (10, 100, 1000):
            t0 = time.perf_counter()
            u = ix.events(b, 10**6, k)[2]
            r[f"k{k}_t{th}"] = time.perf_counter() - t0
            assert len(u) == min(k, n) and list(u[:10]) == list(t)
    rows.append(r)
json.dump(rows, open(sys.argv[3], "w"))
print(len(rows), "common strings")
for th in (1, 16):
    for k in (10, 100, 1000):
        v = [r[f"k{k}_t{th}"] for r in rows]
        print(
            f"newest {k:5d}, {th:2d} threads: median {q50(v, 0.5):9.1f} us, p90 {q50(v, 0.9):9.1f}, p99 {q50(v, 0.99):9.1f}, max {max(v) * 1e6:9.0f}"
        )
