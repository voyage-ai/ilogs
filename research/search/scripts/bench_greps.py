"""The agents' own searches (scripts/agent_greps.py --queries) on the agent-log index, one thread, RAM: count of a plain string; sum of the counts of plain
alternatives; count ignoring case where the search asked for it; events and newest 10. Per-query rows without the text.
  python scripts/bench_greps.py INDEX QUERIES OUT"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fsx", os.environ.get("FSX_BUILD", "build")))
import fsx
ix = fsx.Index(sys.argv[1], True); rows = []
def tm(f):
    t = time.perf_counter(); r = f(); return time.perf_counter() - t, r
for x in json.load(open(sys.argv[2])):
    if x["cls"] == "regex": continue
    alts = [a.encode() for a in (x["alts"] or [x["q"]]) if a]
    s, c = tm(lambda: [ix.count_il(a) for a in alts])
    e, ev = tm(lambda: [ix.events(a, 100000, 10)[1] for a in alts])
    i, ic = tm(lambda: [ix.icount(a, 300000) for a in alts])
    rows.append({"cls": x["cls"], "n": len(alts), "len": max(map(len, alts)), "short": min(map(len, alts)), "count": int(sum(c)), "s": s, "events_s": e, "events": min(ev), "icount_s": i, "icount": int(sum(v[0] for v in ic)), "steps": int(sum(v[1] for v in ic))})
json.dump(rows, open(sys.argv[3], "w")); v = sorted(r["s"] * 1e6 for r in rows); print(len(v), "searches: count mean %.1f p50 %.1f p99 %.1f us" % (sum(v) / len(v), v[len(v) // 2], v[int(.99 * len(v))]))
