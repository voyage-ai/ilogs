"""Time of locating the matches of rare strings, and of counting short strings, on one index: micro_locate.py INDEX QUERIES_DIR; compare builds with FSX_BUILD."""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fsx", os.environ["FSX_BUILD"])); import fsx
ix = fsx.Index(sys.argv[1], os.environ.get("RAM", "1") == "1"); Q = [x["q"].encode() for x in json.load(open(sys.argv[2] + "/q.json"))]; q = lambda v, p: sorted(v)[int(p * len(v))] * 1e6; a, b, n, s = [], [], 0, 0
for _ in range(int(os.environ.get("REP", "1"))):
    for x in Q:
        t = time.perf_counter(); c = ix.count_il(x); d = time.perf_counter() - t
        if 9 <= len(x) < 47 and c < 256: b.append(d)
        t = time.perf_counter(); e = ix.events(x, 10**6, 10); d = time.perf_counter() - t
        if e[3] < 0 and c and len(x) < 47: a.append(d); n += c; s += e[1]
print(os.environ["FSX_BUILD"], f"rare strings {len(a)}, matches {n} (events {s}): find events median {q(a, .5):.1f} p90 {q(a, .9):.1f} p99 {q(a, .99):.1f} us, {sum(a) / n * 1e6:.2f} us per match; count of short rare strings mean {sum(b) / len(b) * 1e6:.2f} us")
