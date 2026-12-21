"""Per set and arm means of the gb_archive_bench rows printed in a slurm log (the rows of bench.jsonl, read from the log so a
lost append to the shared file cannot drop a run). Run: .venv/bin/python data/benchmarks/ab_from_log.py LOG [--json OUT]"""
import json
import statistics as S
import sys
from collections import defaultdict

rows = []
for line in open(sys.argv[1]):
    if line.startswith('{"arm"'):
        rows.append(json.loads(line))
g = defaultdict(list)
for r in rows:
    g[(r["set"], r["mb"], r["arm"].split("[")[-1].rstrip("]"))].append(r)
out = []
for k in sorted(g):
    rs = g[k]
    st = [r["stats"] for r in rs]

    def m(key):
        return round(S.mean(x.get(key, 0) or 0 for x in st), 2)
    d = dict(set=k[0], mb=k[1], arm=k[2], n=len(rs), zip_s=round(S.mean(r["zip_s"] for r in rs), 2), unzip_s=round(S.mean(r["unzip_s"] for r in rs), 2),
             ratio=round(rs[0]["ratio"], 5), shas=sorted({r["sha"] for r in rs}), roundtrip=all(r["roundtrip"] for r in rs),
             prep_s=m("prep_s"), dp_total_s=m("dp_total_s"), pass1_s=m("dp_pass1_s"), pass1_gpu_s=m("dp_pass1_gpu_s"), pass2_gpu_s=m("dp_pass2_gpu_s"),
             pass3_gpu_s=m("dp_pass3_gpu_s"), zip_gpu_s=m("zip_gpu_s"), gate_s=m("dp_gate_s"), dp_s=m("dp_s"), select_s=m("dp_select_s"),
             pass2_s=m("dp_pass2_s"), pass3_s=m("dp_pass3_s"), bytes_saved=m("dp_bytes_saved"), skipped=st[0].get("dp_skipped"))
    d["hint_overhead_s"] = round(d["dp_total_s"] - d["pass1_s"], 2)
    out.append(d)
    print(json.dumps(d))
if "--json" in sys.argv:
    json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
