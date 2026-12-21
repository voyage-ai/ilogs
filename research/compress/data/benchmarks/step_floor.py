"""The fixed cost of an unzip step (v11 kernel work, report 01b): engine forward + LM head in one CUDA graph at a short
context (P = 64 positions, so KV reads are negligible) for R = 8 .. 1024 rows, lm-0.02 and lm-0.03 (8 KV heads, FP8 KV,
fused norms, split-K GEMMs, as v8/v9). The time at small R is the floor that no KV or batch change removes: kernel launches
and latencies (about 11 kernels per layer) plus reading the weights once (bf16: lm-0.02 about 0.75 GB with the head).
A fused (megakernel) step could save at most the floor minus the weight-read time. Kernel count per step from the
profiler. Writes data/benchmarks/results/v9_gemm/step_floor.json.
"""
import json, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine.qwen3 import Qwen3Engine, tiles_for  # noqa: E402

MODELS = ["/data20/chandan.singh/models/ilogs-lm-0.02", "/data20/chandan.singh/runs/lp03_ft/s2_main/merged_step10000"]


def main():
    out = []
    for mp in MODELS:
        if not Path(mp, "model.safetensors").exists():
            continue
        e = Qwen3Engine(mp, slots=1025, max_len=128, kv_dtype=torch.float8_e4m3fn, fuse=True, split_gemm=True)
        wbytes = sum(t.numel() * 2 for lw in e.layers for t in lw.values()) + e.lm_head.numel() * 2
        for R in (8, 32, 128, 265, 512, 1024):
            tk = torch.randint(0, 30000, (R,), device="cuda")
            rs, rp, tl_ = tiles_for(list(range(R)), [64] * R, [1] * R, qt=e.qdec)
            lg = torch.empty(R, e.V, dtype=torch.bfloat16, device="cuda")
            step = lambda: e.logits(e.forward(tk, rs, rp, tl_, qt=e.qdec), out=lg)  # noqa: E731
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                step()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                step()
            for _ in range(5):
                g.replay()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(50):
                g.replay()
            b.record(); torch.cuda.synchronize()
            ms = a.elapsed_time(b) / 50
            nk = None
            if R == 265:
                from torch.profiler import profile, ProfilerActivity
                with profile(activities=[ProfilerActivity.CUDA]) as pr:
                    step(); torch.cuda.synchronize()
                nk = sum(ev.count for ev in pr.key_averages() if ev.device_type.name == "CUDA")
            rec = dict(model=Path(mp).name, layers=e.L, R=R, graph_ms=ms, weight_gb=wbytes / 1e9,
                       weight_read_ms_at_3tbs=wbytes / 3e9, kernels=nk)
            out.append(rec); print(json.dumps(rec), flush=True)
        del e; torch.cuda.empty_cache()
    o = ROOT / "data/benchmarks/results/v9_gemm"; o.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(o / "step_floor.json", "w"), indent=1)


if __name__ == "__main__":
    main()
