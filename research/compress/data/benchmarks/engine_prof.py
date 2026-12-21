"""Kernel time breakdown of one ilogs/engine step (torch.profiler, CUDA time per kernel name), plain and verify rows.
    python data/benchmarks/engine_prof.py [--model ...] [--S 170] [--P 256]"""
import argparse, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="/data20/chandan.singh/models/ilogs-lm-0.02")
    ap.add_argument("--S", type=int, default=170); ap.add_argument("--P", type=int, default=256)
    ap.add_argument("--split-gemm", action="store_true"); a = ap.parse_args()
    from ilogs.engine.qwen3 import Qwen3Engine, tiles_for, QPT
    e = Qwen3Engine(a.model, slots=a.S, max_len=a.P + 16, kv_dtype=torch.float8_e4m3fn, fuse=True, split_gemm=a.split_gemm)
    for c in e.kc + e.vc: c.copy_(torch.randn(c.shape, device="cuda").to(c.dtype))
    out = {}
    for rows in (1, QPT):
        M = a.S * rows
        tk = torch.randint(0, 30000, (M,), device="cuda")
        rs, rp, tl_ = tiles_for(list(range(a.S)), [a.P] * a.S, [rows] * a.S)
        lg = torch.empty(M, e.V, dtype=torch.bfloat16, device="cuda")
        step = lambda: e.logits(e.forward(tk, rs, rp, tl_), out=lg)
        for _ in range(3): step()
        torch.cuda.synchronize()
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            for _ in range(10): step()
            torch.cuda.synchronize()
        agg = {}
        for ev in p.key_averages():
            t = getattr(ev, "device_time_total", None) or getattr(ev, "cuda_time_total", 0)
            if t: agg[ev.key[:80]] = (round(t / 10 / 1000, 4), ev.count // 10)
        top = sorted(agg.items(), key=lambda x: -x[1][0])[:14]
        out[f"rows{rows}"] = dict(total_ms=round(sum(v[0] for v in agg.values()), 3), top=top)
        print(json.dumps({f"rows{rows}": out[f"rows{rows}"]}, indent=0), flush=True)
    d = ROOT / "data/benchmarks/results/v8_engine"; d.mkdir(parents=True, exist_ok=True)
    (d / f"engine_prof_S{a.S}_P{a.P}_ff{'_split' if a.split_gemm else ''}.json").write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
