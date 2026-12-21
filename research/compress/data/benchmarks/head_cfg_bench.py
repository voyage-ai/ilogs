"""Zip head GEMM (_ihead8, uint16 tile-relative logits as ILOGS_ZIP_FCDF) at one 2048-row chunk over a packed vocabulary of P
present ids: time per tile config (same integers checked against HEAD8_CFG), against cuBLAS int8 (torch._int_mm, no epilogue)
as the ceiling. Real int-v3 head weights (ilogs-gpu-v19.7), hidden rows = embedding rows of random tokens.
Run: .venv/bin/python data/benchmarks/head_cfg_bench.py [P] [ROWS]"""
import json, os, sys
from pathlib import Path
import torch
import triton
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402
from ilogs.engine.intv3 import HEAD8_CFG  # noqa: E402

P = int(sys.argv[1]) if len(sys.argv) > 1 else 67088
R = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
V = versions.VERSIONS["ilogs-gpu-v19.7"]
c = EngineCoder(V["model"], **dict(V["coder"], kv_gb=4.0))
e = c.eng
g = torch.Generator().manual_seed(0)
present = torch.zeros(e.V, dtype=torch.bool)
present[torch.randperm(e.V, generator=g)[:P]] = True
e.set_pack(present.numpy())
x = e.emb32[torch.randint(0, e.V, (R,), generator=g).cuda()].long() * 3
cap = e.exp_cdf32.numel() - 1


def run(cfg):
    out = torch.empty(R, P, dtype=torch.uint16, device="cuda")
    return e.head_logits(x, out=out, tmax=True, cfg=cfg, u16=cap)


def tm(f, n=20):
    f(); torch.cuda.synchronize()
    s, t = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        f()
    t.record(); torch.cuda.synchronize()
    return s.elapsed_time(t) / n


ref = run(HEAD8_CFG)
ops = 2 * R * 1024 * P
res = dict(P=P, rows=R, configs=[])
x8 = torch.randint(-127, 127, (R, 1024), dtype=torch.int8, device="cuda")
w8 = e.pk["hw8"]
ms = tm(lambda: torch._int_mm(x8, w8.t()))
res["cublas_int_mm"] = dict(ms=round(ms, 3), tops=round(ops / ms / 1e9, 1))
print("cublas", res["cublas_int_mm"], flush=True)
for cfg in [HEAD8_CFG, (128, 128, 128, 4, 3), (128, 128, 128, 8, 3), (64, 256, 128, 4, 3), (64, 256, 128, 8, 3), (128, 256, 128, 8, 3),
            (128, 128, 64, 4, 4), (64, 128, 64, 4, 4), (128, 128, 128, 8, 4), (256, 128, 128, 8, 3), (64, 128, 256, 4, 2), (128, 128, 256, 8, 2)]:
    try:
        o = run(cfg)
        same = bool(torch.equal(o[0], ref[0]) and torch.equal(o[1], ref[1])) if cfg[1] == HEAD8_CFG[1] else bool(torch.equal(o[0], ref[0]))
        ms = tm(lambda: run(cfg))
    except Exception as ex:  # noqa: BLE001
        print(cfg, "fail", str(ex)[:120], flush=True)
        continue
    r = dict(cfg=cfg, ms=round(ms, 3), tops=round(ops / ms / 1e9, 1), same=same)
    res["configs"].append(r)
    print(r, flush=True)
out = ROOT / "data/benchmarks/results/zipprof" / f"head_cfg_P{P}_R{R}.json"
out.write_text(json.dumps(res, indent=1) + "\n")
