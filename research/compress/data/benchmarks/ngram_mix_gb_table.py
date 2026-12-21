"""ngram-mix per-GB comparison (report 01b): ilogs-gpu-v19.10 vs ilogs-gpu-v20.0-cand from data/benchmarks/results/v15_gb/bench.jsonl
rows of the given jobs (slurm_scripts/il01b_nmix_gb.sh), per segment length: Table 1 ratio of the GB archive on t1_<part>
(vocabulary bitmap charged once per GB, as long_bench_table.gb_points), zip / unzip seconds per GB from long_bench_table.gb_estimate
with the 64 MB rate run of the same job (each rate repeat separately, then the median; 8K takes the steady per-step rate of the same
version's 4K rate runs (median) when its own run never fills every slot, as gb_points), Fig. 2a weights (wmean), J = 1.2 zip + unzip.
-> data/benchmarks/results/ngram_mix/gb_table.json.  Run: .venv/bin/python data/benchmarks/ngram_mix_gb_table.py JOB [JOB ...]
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import long_bench_table as T  # noqa: E402

jobs = set(sys.argv[1:])
R = [json.loads(l) for l in open(ROOT / "data/benchmarks/results/v15_gb/bench.jsonl")]
R = [r for r in R if str(r.get("job")) in jobs and r["arm"] == "gb48/128/marker"]
VERS = ("ilogs-gpu-v19.10", "ilogs-gpu-v20.0-cand")
out = {}
for ver in VERS:
    for sg in (8192, 4096):
        d = {}
        for part in ("enwik8", "pairlogs"):
            a = next((r for r in reversed(R) if r["set"] == f"t1_{part}" and r["version"] == ver and r["segment"] == sg), None)
            rates = [r for r in R if r["set"] == f"rate_{part}" and r["version"] == ver and r["segment"] == sg]
            if not a or not rates:
                continue
            es = []
            for rate in rates:
                e = T.gb_estimate(a, rate)
                if not e and sg > 4096:
                    r4 = [x for x in R if x["set"] == f"rate_{part}" and x["version"] == ver and x["segment"] == 4096 and T.gb_steady(x)]
                    if r4:  # the median steady rate of the 4K repeats
                        r4m = sorted(r4, key=T.gb_steady)[len(r4) // 2]
                        u = rate["unzip_stats"]
                        syn = dict(r4m, stats=rate["stats"], unzip_stats=dict(r4m["unzip_stats"], drain_s=u.get("drain_s") or u["unzip_gpu_s"]))
                        e = T.gb_estimate(a, syn)
                if e:
                    es.append(e)
            if not es:
                continue
            mb = (a.get("stats") or {}).get("mask_bytes") or 0
            ra = a["bytes"] / (a["bytes"] / a["ratio"] - mb * (1 - a["bytes"] / 1e9))
            med = lambda v: sorted(v)[len(v) // 2] if len(v) % 2 else sum(sorted(v)[len(v) // 2 - 1:len(v) // 2 + 1]) / 2  # noqa: E731
            z = med([e[0] for e in es]); u = med([e[1] for e in es])  # median over the rate repeats (one slow repeat per job seen)
            ok = a["roundtrip"] and all(r["roundtrip"] for r in rates)
            d[part] = (ra, z, u, ok, dict(rate_ratio=[round(r["ratio"], 4) for r in rates], zip=[round(e[0], 1) for e in es],
                                          unzip=[round(e[1], 1) for e in es], drain=[round(e[2]["drain"], 1) for e in es]))
        if len(d) == 2:
            r, z, u = T.wmean(d)
            out[f"{ver} {sg // 1024}K"] = dict(ratio=round(r, 4), zip_min=round(z / 60, 3), unzip_min=round(u / 60, 3), J_min=round((1.2 * z + u) / 60, 3),
                                              parts={p: dict(ratio=round(v[0], 4), zip_min=round(v[1] / 60, 3), unzip_min=round(v[2] / 60, 3), roundtrip=v[3], **v[4])
                                                     for p, v in d.items()})
for k, v in out.items():
    print(f"{k:28s} ratio {v['ratio']:.3f}  zip {v['zip_min']:.2f}  unzip {v['unzip_min']:.2f}  J {v['J_min']:.2f}  " +
          "  ".join(f"{p} {q['ratio']:.3f}/{q['zip_min']:.2f}/{q['unzip_min']:.2f}" for p, q in v["parts"].items()))
json.dump(dict(jobs=sorted(jobs), rows=out), open(ROOT / "data/benchmarks/results/ngram_mix/gb_table.json", "w"), indent=1)
