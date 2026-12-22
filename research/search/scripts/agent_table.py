"""Print count latency by class and match count for bench_agent outputs: python scripts/agent_table.py NAME... (results/agent/NAME.json)"""
import json, sys
R = __file__.rsplit("/", 2)[0] + "/results/agent/"
G = [("all", lambda x: 1), ("<47B", lambda x: x["len"] < 47), (">=47B", lambda x: x["len"] >= 47)] + [
    (f">=47B, {a}-{b:g} matches", lambda x, a=a, b=b: x["len"] >= 47 and a <= x["count"] <= b) for a, b in ((0, 0), (1, 10), (11, 1000), (1001, 1e12))]
for n in sys.argv[1:]:
    r = json.load(open(R + n + ".json"))["rows"]
    print(n)
    for k, f in G:
        v = [x for x in r if f(x)]; s = sorted(x["s"] * 1e6 for x in v)
        print(f"  {k:26s} n {len(s):5d} mean {sum(s)/len(s):9.1f} p50 {s[len(s)//2]:8.1f} p90 {s[int(.9*len(s))]:8.1f} p99 {s[int(.99*len(s))]:9.1f} max {s[-1]:9.0f} us  fallback {sum(x.get('kg')==2 for x in v)/len(v):.0%}")
