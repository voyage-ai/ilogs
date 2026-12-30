"""Counts per second: count_many over many distinct queries (scripts/agent_queries.py), after a warm-up on other queries.
  python scripts/bench_qps.py INDEX QUERIES OUT THREADS..."""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ilogs_search", os.environ.get("ILOGS_BUILD", "build")))
import ilogs_search
ix = ilogs_search.Index(sys.argv[1], True); q = [x["q"].encode() for x in json.load(open(sys.argv[2]))]
warm, q, res = q[:20000], q[20000:], {"queries": len(q) - 0, "qps": {}}
# two processes (one per socket) start each measurement together: BENCH_SYNC = directory, BENCH_N = processes
def barrier(tag):
    d = os.environ.get("BENCH_SYNC")
    if d:
        open(f"{d}/{tag}.{os.getpid()}", "w").close()
        while sum(f.startswith(tag + ".") for f in os.listdir(d)) < int(os.environ["BENCH_N"]):
            time.sleep(0.001)


def run(name, fn, t):
    global ref
    fn(warm, t); n = len(q) if t >= 16 else len(q) // 8
    part = q[:n]; barrier(f"{name}_{t}"); c = fn(part, t); dt = ilogs_search.last_seconds()
    if ref is None and n == len(q): ref = c
    assert ref is None or all(a == b for a, b in zip(ref, c)), "counts differ"
    res["qps"][f"{name}_{t}"] = n / dt; print(f"{name:10s} {t:4d} threads {n} queries {dt:.2f} s {n / dt:12,.0f} counts/s", flush=True)


ref = None
T = sorted(map(int, sys.argv[4:]), reverse=True)
for t in T:
    run("one", ix.count_many, t)
    if hasattr(ix, "count_batch"):
        for G in (8, 16):
            run(f"batch{G}", lambda x, t: ix.count_batch(x, t, G, 256), t)
json.dump(res, open(sys.argv[3], "w"))
