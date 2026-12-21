"""Eval overlap of a corpus-index sample (research/compress/ilogs_research/specx/ngram_index.sample): per held-out 4K segment (rate_pairlogs, rate_enwik8,
first 32 MB each), the share of positions whose 32-token context occurs in the sample (from the oracle counts); copied
eval text would show as segments with most windows found. Writes data/benchmarks/results/ngram_index/overlap_<tag>.json.
Run: .venv/bin/python -P data/benchmarks/specx/ngram_overlap.py <tag>"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ilogs_research.specx import ngram_index as NI, sim, data as SD  # noqa: E402

tag = sys.argv[1]
z = np.load(NI.WORK / f"oracle_{tag}_s4096.npz")
out = dict(tag=tag, sets={})
for n in ("pairlogs", "enwik8"):
    st = SD.stream(n, S=4096)
    tok, holes, nexth, offs = sim.prep(st["y"], st["seg"])
    tot = z[f"{n}_tot"]
    f32 = tot[0] > 0  # order 32 (ORACLE_ORDERS[0])
    f16 = tot[2] > 0
    sh = np.array([f32[a + 32:b].mean() if b - a > 32 else 0.0 for a, b in zip(offs[:-1], offs[1:])])
    out["sets"][n] = dict(positions=int(len(tok)), segments=int(len(sh)), found32=round(float(f32.mean()), 5), found16=round(float(f16.mean()), 5),
                          seg_share32_max=round(float(sh.max()), 4), seg_share32_p99=round(float(np.quantile(sh, 0.99)), 4),
                          segments_over_50pct=int((sh > 0.5).sum()), segments_over_20pct=int((sh > 0.2).sum()))
    print(n, out["sets"][n], flush=True)
res = ROOT / "data/benchmarks/results/ngram_index"; res.mkdir(parents=True, exist_ok=True)
json.dump(out, open(res / f"overlap_{tag}.json", "w"), indent=1)
