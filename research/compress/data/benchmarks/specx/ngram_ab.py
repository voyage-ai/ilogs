"""Summary of a corpus-index A/B job (slurm_scripts/il01b_ngidx_ab.sh): bench.jsonl rows of the job, per set the
interleaved off / on arms, steady unzip tokens/s (unzip_stats steady_tokens / steady_s), accepted per step, unzip s, ratio,
round trip, archive sha. Writes data/benchmarks/results/ngram_index/ab_<job>.json.
Run: .venv/bin/python data/benchmarks/specx/ngram_ab.py <job>"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
job = sys.argv[1]
rows = [json.loads(l) for l in open(ROOT / "data/benchmarks/results/v15_gb/bench.jsonl") if f'"job": "{job}"' in l]
out = dict(job=job, sets={})
for s in sorted({r["set"] for r in rows}):
    arms = []
    for r in (r for r in rows if r["set"] == s):
        u = r["unzip_stats"]
        arms.append(dict(arm=r["arm"], index=(u.get("ngram_index") or {}).get("index"), ratio=round(r["ratio"], 4), roundtrip=r["roundtrip"],
                         sha=r["sha"], zip_s=round(r["zip_s"], 1), unzip_s=round(r["unzip_s"], 1), steady_tok_s=round(u["steady_tokens"] / u["steady_s"]),
                         accepted_per_step=u["accepted_per_step"], steps=u["unzip_steps"], ms_per_step=round(u["unzip_gpu_s"] / u["unzip_steps"] * 1000, 3),
                         ngram_index=u.get("ngram_index")))
    off = [a for a in arms if a["index"] is None]; on = [a for a in arms if a["index"]]
    m = lambda xs, k: sum(x[k] for x in xs) / len(xs)
    out["sets"][s] = dict(arms=arms, n_pairs=min(len(off), len(on)),
                          steady_gain=round(m(on, "steady_tok_s") / m(off, "steady_tok_s") - 1, 4),
                          steady_gain_pairs=[round(b["steady_tok_s"] / a["steady_tok_s"] - 1, 4) for a, b in zip(off, on)],
                          accepted_gain=round(m(on, "accepted_per_step") / m(off, "accepted_per_step") - 1, 4),
                          step_ms_change=round(m(on, "ms_per_step") / m(off, "ms_per_step") - 1, 4),
                          unzip_s_change=round(m(on, "unzip_s") / m(off, "unzip_s") - 1, 4),
                          same_archive=len({a["sha"] for a in arms}) == 1, all_roundtrip=all(a["roundtrip"] for a in arms))
    print(s, {k: v for k, v in out["sets"][s].items() if k != "arms"})
res = ROOT / "data/benchmarks/results/ngram_index"; res.mkdir(parents=True, exist_ok=True)
json.dump(out, open(res / f"ab_{job}.json", "w"), indent=1)
