"""Where the time of a count goes: seconds per stage and query class (module built with -DFSX_PROF).
  FSX_BUILD=build_pf python scripts/prof_agent.py INDEX QUERIES OUT"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fsx", os.environ.get("FSX_BUILD", "build")))
import fsx
N = ["tree", "first probes", "more probes", "filter", "gather", "compare", "FM-index"]
ix = fsx.Index(sys.argv[1], True); rows = []
for q in json.load(open(sys.argv[2])):
    fsx.stages(); fsx.kg_last(); c = ix.count_il(q["q"].encode()); s = fsx.stages(); k = fsx.kg_last()
    rows.append({"cls": q["cls"], "len": q["len"], "count": int(c), "kg": k[0], "cands": k[1], "st": s[:7]})
json.dump(rows, open(sys.argv[3], "w"))
tot = sum(sum(r["st"]) for r in rows)
print("%-34s %6s %8s  " % ("us per query", "n", "sum") + " ".join("%12s" % x for x in N))
for name, f in [("all", lambda r: 1), ("<47 B", lambda r: r["len"] < 47), (">=47 B, table answers", lambda r: r["kg"] == 1), (">=47 B, FM-index answers", lambda r: r["kg"] == 2)]:
    v = [r for r in rows if f(r)]; a = [sum(r["st"][i] for r in v) / len(v) * 1e6 for i in range(7)]
    print("%-34s %6d %8.2f  " % (name, len(v), sum(a)) + " ".join("%12.2f" % x for x in a) + "   share of all time %.0f%%" % (100 * sum(sum(r["st"]) for r in v) / tot))
