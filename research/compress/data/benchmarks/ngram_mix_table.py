"""ngram-mix probe: summary table from data/benchmarks/results/ngram_mix/<set>.json (ngram_mix_sim.py); writes summary.json there.
Saved % = model (LLM-coded) bits saved; ratio % = the archive ratio change (header and side streams unchanged).
Run: python data/benchmarks/ngram_mix_table.py"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "data/benchmarks/results/ngram_mix"
rows = []
for f in sorted(R.glob("rate_*.json")):
    d = json.load(open(f))
    I = d["info"]
    share = I["model_bytes"] / I["archive_bytes"]
    tag = f.stem
    print(f"\n{tag}: ratio {I['ratio']:.3f}, {I['events']:,} events, {d['baseline_bits_per_event']:.3f} bits/event, model bits = {100 * share:.1f}% of archive")
    print("policy chain | cover hit | saved% heldout (oracle, global lam) | ratio% heldout | near% far% (oracle) | top buckets (order/conf: n share, hit, lam, saved%)")
    for pol, r in d["policies"].items():
        for ch in ("G", "C", "GC"):
            x = r[ch]
            ho = x["saved_pct_heldout"]
            ratio = 100 * (1 / (1 - share * ho / 100) - 1)
            top = sorted(x["buckets"], key=lambda b: -b["saved_pct"])[:3]
            print(f"{pol:5s} {ch:2s} | {x['coverage']:.3f} {x['hit_rate']:.3f} | {ho:6.2f} ({x['saved_pct_oracle']:.2f}, {x['saved_pct_global']:.2f} @ {x['lam_global']:.3f}) | "
                  f"{ratio:+6.2f} | {x['saved_pct_oracle_near']:.2f} {x['saved_pct_oracle_far']:.2f} | "
                  + "; ".join(f"b{b['b']}: {b['n'] / I['events']:.3f}, {b['hit']:.2f}, {b['lam']:.3f}, {b['saved_pct']:.2f}" for b in top))
            rows.append(dict(set=tag, policy=pol, chain=ch, coverage=x["coverage"], hit_rate=x["hit_rate"], saved_pct_heldout=ho,
                             saved_pct_oracle=x["saved_pct_oracle"], saved_pct_global=x["saved_pct_global"], lam_global=x["lam_global"],
                             ratio_pct_heldout=ratio, near_pct=x["saved_pct_oracle_near"], far_pct=x["saved_pct_oracle_far"],
                             bits_per_event=d["baseline_bits_per_event"], model_share=share, archive_ratio=I["ratio"]))
json.dump(rows, open(R / "summary.json", "w"), indent=1)
