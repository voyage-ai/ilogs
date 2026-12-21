"""How far are the engine's GEMMs from the weight-read bound at unzip batch sizes? (report 01b Sec. 10, v11 kernel work)

An unzip step of a 1 MB part runs about 265 rows (one per segment); the profile (results/v9_ringprof) gives about 1.7 ms of
GEMMs per step for 14 layers. For each weight shape of lm-0.02 (qkv 4096x1024, o 1024x2048, gate-up 6144x1024, down
1024x3072, LM head 151936x1024) and M in {64, 128, 265, 512, 1024}: the engine's gemm (split_gemm=True, the kernels
gemm_plan picks; same bits for any M), each same-bits plan forced, and torch.mm (cuBLAS, not row-invariant: reference only),
timed inside a CUDA graph (200 calls) as in the unzip step,
with the rate of reading the bf16 weights. Writes data/benchmarks/results/v9_gemm/gemm_small_m.json.
"""
import json, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine import qwen3 as E  # noqa: E402

SHAPES = {"qkv": (4096, 1024), "o": (1024, 2048), "gate_up": (6144, 1024), "down": (1024, 3072), "lm_head": (151936, 1024)}


def bench(f, n=50):
    for _ in range(5):
        f()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); f(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return sorted(ts)[n // 2]


def bench_graph(f, n=200):
    """Per-call time of f replayed n times inside one CUDA graph (no launch overhead per call, as in the unzip step)."""
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        f()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(20):
            f()
    g.replay(); torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n // 20):
        g.replay()
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) / n


PLANS = ["split", (0, 64, 64, 4, 4), (0, 64, 128, 4, 4), (0, 128, 128, 8, 3), (1, 128, 128, 8, 3)]


def main():
    E.GEMM_SPLIT[0] = True
    out = []
    for name, (N, K) in SHAPES.items():
        w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
        for M in (64, 128, 265, 512, 1024):
            a = torch.randn(M, K, device="cuda").to(torch.bfloat16)
            o = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
            t_eng = bench_graph(lambda: E.gemm(a, w, out=o))
            t_cub = bench_graph(lambda: torch.mm(a, w.T, out=o))
            wb = N * K * 2
            plans = {}
            if (N, K) in E.GEMM_SHAPES:  # every same-bits kernel, forced (the bits do not depend on the plan)
                ref = E.gemm(a, w).clone(); keep = E.GEMM_PLAN[0]
                for pl in PLANS:
                    E.GEMM_PLAN[0] = lambda n_, k_, m_, pl=pl: pl
                    try:
                        same = bool((E.gemm(a, w) == ref).all())
                        plans[str(pl)] = dict(ms=bench_graph(lambda: E.gemm(a, w, out=o)), same_bits=same)
                    except Exception as e:  # noqa: BLE001
                        plans[str(pl)] = dict(error=str(e)[:80])
                E.GEMM_PLAN[0] = keep
            rec = dict(shape=name, N=N, K=K, M=M, engine_ms=t_eng, cublas_ms=t_cub, weight_mb=wb / 1e6, plans=plans,
                       engine_tb_s=wb / t_eng / 1e9, cublas_tb_s=wb / t_cub / 1e9,
                       plan=str(E.GEMM_PLAN[0](N, K, M)) if (N, K) in E.GEMM_SHAPES else "_gemm (GEMM_CFG)")
            out.append(rec); print(json.dumps(rec), flush=True)
    o = ROOT / "data/benchmarks/results/v9_gemm"; o.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(o / "gemm_small_m.json", "w"), indent=1)


if __name__ == "__main__":
    main()
