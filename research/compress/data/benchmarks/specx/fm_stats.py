"""FM-index drafter (research/compress/ilogs_research/specx/fm_index.py): build over an eval-filtered corpus sample, then on the held-out 4K streams
(rate_pairlogs, rate_enwik8, first 32 MB): per position the longest suffix match that occurs (unbounded), the heavy-path next
token and counts, the work to keep the match across positions (interval extensions per decoded token), CPU throughput, and the
answers for ngram_accept.py (NG_FM). Writes WORK/fmans_<fm>_<set>.npz and data/benchmarks/results/ngram_index/fm_<fm>.json.
Run: .venv/bin/python -P data/benchmarks/specx/fm_stats.py <corpus tag>"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ilogs_research.specx import fm_index as FM, ngram_index as NI, sim, data as SD  # noqa: E402

tag = sys.argv[1]
meta = FM.build(tag)
_, A = FM.load(NI.OUT / meta["name"])
dec = A["dec"]
code = np.zeros(151670, np.int64); code[dec[1:]] = np.arange(1, len(dec))
out = dict(index=meta, sets={})
for n in ("pairlogs", "enwik8"):
    st = SD.stream(n, S=4096)
    tok, holes, nexth, offs = sim.prep(st["y"], st["seg"])
    enc = code[np.minimum(tok, 151669)]
    FM.match_stats(A["wm_w"], A["wm_c"], A["wm_z"], meta["levels"], A["C"], A["start"], enc[:5000], offs[:2], meta["n"], 1 << 30)  # compile
    t0 = time.time()
    mlen, tc, tn, tot, work = FM.match_stats(A["wm_w"], A["wm_c"], A["wm_z"], meta["levels"], A["C"], A["start"], enc, offs, meta["n"], 1 << 30)
    dt = time.time() - t0
    np.savez(NI.WORK / f"fmans_{meta['name']}_{n}.npz", mlen=mlen, tok=dec[tc], tn=tn, tot=tot)
    ok = (mlen >= 2) & (tc > 0)
    h = np.bincount(np.minimum(mlen, 1024), minlength=1025)
    out["sets"][n] = dict(positions=int(len(tok)), seconds=round(dt, 1), positions_per_s=round(len(tok) / dt), extensions=int(work),
                          extensions_per_token=round(work / len(tok), 3), answer_share=round(float(ok.mean()), 4),
                          top1_acc=round(float((dec[tc][ok] == tok[ok]).mean()), 4), mean_match=round(float(mlen.mean()), 2),
                          share_match_ge={str(k): round(float((mlen >= k).mean()), 4) for k in (2, 4, 8, 16, 32, 64, 128, 256)},
                          acc_by_len={f"{a}-{b - 1}": round(float((dec[tc][ok & (mlen >= a) & (mlen < b)] == tok[ok & (mlen >= a) & (mlen < b)]).mean()), 4)
                                      for a, b in ((2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 1 << 30)) if (ok & (mlen >= a) & (mlen < b)).any()})
    print(n, out["sets"][n], flush=True)
res = ROOT / "data/benchmarks/results/ngram_index"; res.mkdir(parents=True, exist_ok=True)
json.dump(out, open(res / f"fm_{meta['name']}.json", "w"), indent=1)
