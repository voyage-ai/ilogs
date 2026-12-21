"""Tile-octave CDF (research/compress/ilogs_research/cdf_tile.py) check: the GPU kernels (C2.bounds_fused with CDF_FMT 1, and the folded zip head
IntV3Fast.head_bounds) against the CPU torch reference on the same logits rows, for hidden rows of several scales.
Run: ILOGS_CDF_TILE=1 .venv/bin/python data/benchmarks/fk_cdf_check.py VERSION"""
import json, os, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("AB_CODE", str(ROOT))); sys.path.insert(1, str(ROOT))
from ilogs_research import cdf_tile, versions  # noqa: E402
from ilogs.engine import intv2_coder as C2  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

V = versions.VERSIONS[sys.argv[1]]
c = EngineCoder(V["model"], **V["coder"])
assert C2.CDF_FMT[0] == 1 and c.config.get("cdf") == "tile710", (C2.CDF_FMT, c.config.get("cdf"))
e = c.eng
torch.manual_seed(0)
res = {}
for scale in (1 << 12, 1 << 16, 1 << 20, 1 << 26):
    R = 192
    x = torch.randint(-scale, scale, (R, 1024), dtype=torch.int64, device="cuda")
    lg = e.head_logits(x).clone()
    Vn = lg.shape[1]
    t = torch.randint(0, Vn, (R,), device="cuda"); t[:4] = torch.tensor([0, Vn - 1, 127, 128], device="cuda")
    lo, hi = C2.bounds_fused(lg, t)
    lo2, hi2 = e.head_bounds(x, t)
    lc = lg.cpu().long(); tc = t.cpu()
    P = torch.cat([torch.zeros(R, 1, dtype=torch.int64), torch.cumsum(cdf_tile.weights(lc, e.exp_cdf32.cpu()), -1)], -1)
    k = (C2.bitlen(P[:, -1:]) - 32).clamp(min=0); Cs = P[:, -1:] >> k; Bq = C2.TOTAL - 2 * getattr(e, "VL", e.V)
    q = lambda Pm, j: torch.where(j <= 0, torch.zeros_like(Pm), ((Pm >> k) * Bq) // Cs + 2 * j)  # noqa: E731
    rlo = q(P.gather(1, tc[:, None]), tc[:, None])[:, 0]; rhi = q(P.gather(1, tc[:, None] + 1), tc[:, None] + 1)[:, 0]
    ok = dict(fused_lo=bool(torch.equal(lo.cpu(), rlo)), fused_hi=bool(torch.equal(hi.cpu(), rhi)),
              fold_lo=bool(torch.equal(lo2.cpu(), rlo)), fold_hi=bool(torch.equal(hi2.cpu(), rhi)),
              spread=int((lc.amax(-1) - lc.amin(-1)).max()), min_width=int((rhi - rlo).min()))
    res[str(scale)] = ok
    print("FKCDF", scale, json.dumps(ok), flush=True)
    assert ok["fused_lo"] and ok["fused_hi"] and ok["fold_lo"] and ok["fold_hi"], ok
print("FKCDF ok", flush=True)
(ROOT / "data/benchmarks/results/fk/cdf_check.json").write_text(json.dumps(res, indent=1) + "\n")
