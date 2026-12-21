"""Preprocessing round 4: A/B table from the gb_archive_bench rows of jobs il01_pre_ab*.sh (collected into
data/benchmarks/results/pre/ab.jsonl from the job snapshots). Per set and arm (GB_TAG): mean ratio, zip s, unzip s, events,
slot-steps and unzip steps over repeats, the change against the same job's pre-base arm, and the round trip.
Run: .venv/bin/python data/benchmarks/pre_ab_summary.py [collect SNAP ...]  -> results/pre/ab_summary.json
"""
import json, statistics as st, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/benchmarks/results/pre"

if len(sys.argv) > 2 and sys.argv[1] == "collect":
    have = set()
    if (OUT / "ab.jsonl").exists():
        have = {l.strip() for l in open(OUT / "ab.jsonl")}
    with open(OUT / "ab.jsonl", "a") as f:
        for snap in sys.argv[2:]:
            for l in open(Path(snap) / "data/benchmarks/results/v15_gb/bench.jsonl"):
                if "[pre-" in l and l.strip() not in have:
                    f.write(l if l.endswith("\n") else l + "\n"); have.add(l.strip())

rows = [json.loads(l) for l in open(OUT / "ab.jsonl")]
g = defaultdict(list)
for r in rows:
    g[(r["job"], r["set"], r["arm"].split("[")[1].rstrip("]"))].append(r)


def agg(rs):
    u = [r["unzip_stats"] for r in rs]
    return dict(n=len(rs), ratio=st.mean(r["ratio"] for r in rs), zip_s=st.mean(r["zip_s"] for r in rs), unzip_s=st.mean(r["unzip_s"] for r in rs),
                events=st.mean(r["stats"].get("events") or r["unzip_stats"].get("tokens_total") for r in rs),
                slot_steps=st.mean(x["slot_steps"] for x in u), unzip_steps=st.mean(x["unzip_steps"] for x in u),
                bytes=rs[0]["bytes"], roundtrip=all(r["roundtrip"] for r in rs), sha=sorted({r["sha"] for r in rs}),
                zip_sd=st.pstdev(r["zip_s"] for r in rs), unzip_sd=st.pstdev(r["unzip_s"] for r in rs))


res = []
for (job, s, arm), rs in sorted(g.items()):
    a = agg(rs)
    b = g.get((job, s, "pre-base"))
    if b:
        b = agg(b)
        for k in ("ratio", "zip_s", "unzip_s", "events", "slot_steps", "unzip_steps"):
            a[k + "_pct"] = round(100 * (a[k] / b[k] - 1), 2)
        a["identical"] = a["sha"] == b["sha"]
    res.append(dict(job=job, set=s, arm=arm, **a))
    print(f"{job} {s:15s} {arm:18s} n={a['n']} ratio {a['ratio']:.3f} ({a.get('ratio_pct', 0):+.2f}%) zip {a['zip_s']:.1f} ({a.get('zip_s_pct', 0):+.1f}%) "
          f"unzip {a['unzip_s']:.1f} ({a.get('unzip_s_pct', 0):+.1f}%) events {a.get('events_pct', 0):+.1f}% slot-steps {a.get('slot_steps_pct', 0):+.1f}% "
          f"rt {a['roundtrip']} same-bytes {a.get('identical')}")
json.dump(res, open(OUT / "ab_summary.json", "w"), indent=1)
