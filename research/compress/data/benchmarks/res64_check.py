"""int-v3 residual sites in int64 (ILOGS_RES64): the CUDA engine's bounds on a saturating row against the CPU spec.
Row: seg837_cpu.json (v18wd8k, [EOS] + AgentTrove64 seg 837's first 63 tokens; the layer-17 down output passes 2^31 at
positions 22, 24, 33, 36, 38, 40). Prefilled in one call (as zip) and in calls of 16; lo/hi compared position by position.
Usage: [ILOGS_RES64=0|1] python res64_check.py OUT.json"""
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine.intv2 import tiles_for  # noqa: E402
from ilogs.engine.intv3 import IntV3Fast, RES64  # noqa: E402

S = json.load(open("/data20/chandan.singh/runs/iv3/faildump/seg837_cpu.json"))
toks = torch.tensor([S["row"]], device="cuda")
T = toks.shape[1]
res = dict(res64=RES64, model=S["model"], T=T)
for chunk in (T, 16):
    m = IntV3Fast(S["model"], 1, T + 8)
    X = torch.zeros(1, T, 1024, dtype=torch.int64, device="cuda")
    for a in range(0, T, chunk):
        n = min(chunk, T - a)
        rs, rp, tl_ = tiles_for([0], [a], [n], 16)
        X[:, a:a + n] = m.forward_rows(toks[:, a:a + n].reshape(-1), rs, rp, tl_, 16).view(1, n, -1)
    lg = m.head_logits(X.reshape(-1, 1024))
    lo, hi = m.bounds(lg.to(torch.int64), torch.tensor(S["next"], device="cuda"))
    bad = [i for i in range(T) if int(lo[i]) != S["lo"][i] or int(hi[i]) != S["hi"][i]]
    res[f"chunk{chunk}"] = dict(bad_positions=bad, ok=not bad)
    print("res64", RES64, "chunk", chunk, "bad positions", bad, flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
