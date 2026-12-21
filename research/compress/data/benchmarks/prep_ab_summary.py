"""Zip CPU prep speed A/B summary (jobs of il01_prep_ab*.sh): per job, set, MB and arm (GB_TAG prep-*), mean prep stages
(hoist, fields, tokenize, parse, prep) and zip / unzip wall over repeats, the change against the same job's prep-base arm, and
whether every archive sha equals the base arm's. Reads data/benchmarks/results/v15_gb/bench.jsonl.
Run: .venv/bin/python data/benchmarks/prep_ab_summary.py JOB [JOB ...]  -> data/benchmarks/results/prep/ab_summary.json
"""
import json, statistics as st, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
jobs = set(sys.argv[1:])
g = defaultdict(list)
for l in open(ROOT / "data/benchmarks/results/v15_gb/bench.jsonl"):
    try:
        r = json.loads(l)
    except ValueError:
        continue
    if r.get("job") in jobs and ("[prep-" in r["arm"] or "[tt-" in r["arm"]):
        g[(r["job"], r["set"], r["mb"], r["arm"].split("[")[1].rstrip("]"))].append(r)
K = ("hoist_s", "fields_s", "tokenize_s", "parse_s", "prep_s")  # (tok_fallbacks: printed when present)
out = []
for (job, s, mb, arm), rs in sorted(g.items()):
    a = dict(job=job, set=s, mb=mb, arm=arm, n=len(rs), zip_s=st.mean(r["zip_s"] for r in rs), unzip_s=st.mean(r["unzip_s"] for r in rs),
             roundtrip=all(r["roundtrip"] for r in rs), sha=sorted({r["sha"] for r in rs}),
             tok_fallbacks=sum(r["stats"].get("tok_fallbacks") or 0 for r in rs), **{k: st.mean(r["stats"].get(k) or 0 for r in rs) for k in K})
    b = g.get((job, s, mb, "prep-base")) or g.get((job, s, mb, "tt-base"))
    if b:
        bz = st.mean(r["zip_s"] for r in b); bp = st.mean(r["stats"]["prep_s"] for r in b)
        a.update(zip_pct=round(100 * (a["zip_s"] / bz - 1), 1), prep_pct=round(100 * (a["prep_s"] / bp - 1), 1),
                 prep_delta_s=round(a["prep_s"] - bp, 2), zip_delta_s=round(a["zip_s"] - bz, 2),
                 same_sha=a["sha"] == sorted({r["sha"] for r in b}))
    out.append(a)
    print(f"{job} {s:14s} {mb:5.0f} {arm:12s} n={a['n']} prep {a['prep_s']:.2f} ({a.get('prep_delta_s', 0):+.2f} s) "
          + " ".join(f"{k[:-2]} {a[k]:.2f}" for k in K[:-1])
          + f" fallbacks {a['tok_fallbacks']} | zip {a['zip_s']:.1f} ({a.get('zip_delta_s', 0):+.1f} s) unzip {a['unzip_s']:.1f} rt {a['roundtrip']} same-sha {a.get('same_sha')}")
od = ROOT / "data/benchmarks/results/prep"; od.mkdir(parents=True, exist_ok=True)
json.dump(out, open(od / "ab_summary.json", "w"), indent=1)
