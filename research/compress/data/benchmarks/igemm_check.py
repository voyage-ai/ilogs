"""int8-row GEMM of ilogs-int-v2 (ilogs/engine/int_kernels.py): exact for every tiling and split-K, and how fast at unzip sizes?

lm-0.03 shapes (qkv 4096x1024, o 1024x2048, gate-up 6144x1024, down 1024x3072, LM head 151936x1024), random int8 in
[-127, 127] (the worst case for the 2^24 chunk bound is all +-127; one case per shape uses it). Exactness: every config
against a float64 matmul (exact: |sum| < 2^53) for M in {1, 37, 265, 1024}; the requant epilogue against
xplat/intops.requant in int64 torch. Timing: per call inside a CUDA graph (200 calls), M = 64, 265, 1024, the fastest
config against the engine's bf16 gemm (split_gemm, same weights as bf16) and cuBLAS bf16. Writes
data/benchmarks/results/v11_int/igemm_check.json.
"""
import json, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine import qwen3 as E  # noqa: E402
from ilogs.engine.int_kernels import igemm, requant  # noqa: E402

SHAPES = {"qkv": (4096, 1024), "o": (1024, 2048), "gate_up": (6144, 1024), "down": (1024, 3072), "lm_head": (151936, 1024)}
CFGS = [(16, 128, 128, 1), (32, 128, 128, 1), (64, 128, 128, 1), (64, 64, 128, 1), (128, 128, 128, 1), (32, 128, 128, 2),
        (64, 64, 128, 2), (64, 64, 128, 4), (16, 64, 128, 4), (128, 256, 128, 1)]


def bench_graph(f, n=200):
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


def ref_requant(prod, sh):  # xplat/intops.requant
    right = sh.clamp(min=0); left = (-sh).clamp(min=0)
    half = (torch.ones_like(right) << right) >> 1
    return ((prod + half) >> right) << left


def main():
    torch.manual_seed(0)
    res = dict(exact=[], requant=[], timing=[])
    for name, (N, K) in SHAPES.items():
        for worst in (False, True):
            w = torch.full((N, K), 127, dtype=torch.int8, device="cuda") if worst else torch.randint(-127, 128, (N, K), dtype=torch.int8, device="cuda")
            for M in (1, 37, 265, 1024):
                if worst and M != 265:
                    continue
                a = torch.full((M, K), 127, dtype=torch.int8, device="cuda") if worst else torch.randint(-127, 128, (M, K), dtype=torch.int8, device="cuda")
                ref = (a.double() @ w.double().T)
                bad = {}
                for c in CFGS:
                    got = igemm(a, w, c)
                    bad[str(c)] = int((got.double() != ref).sum())
                res["exact"].append(dict(shape=name, M=M, worst=worst, mismatches=bad, max_abs=float(ref.abs().max())))
                print(name, M, worst, "mismatches", sum(bad.values()), flush=True)
    # requant epilogue
    M, N = 265, 4096
    acc = torch.randint(-(1 << 24), 1 << 24, (M, N), dtype=torch.int32, device="cuda")
    rs = torch.randint(1, 1 << 12, (M,), dtype=torch.int64, device="cuda"); rs0 = torch.randint(0, 8, (M,), dtype=torch.int64, device="cuda")
    mq = torch.randint(1, 1 << 14, (N,), dtype=torch.int64, device="cuda"); sh = torch.randint(-2, 40, (N,), dtype=torch.int64, device="cuda")
    y = requant(acc, rs, rs0, mq, sh)
    r = ref_requant(acc.long() * rs[:, None] * mq[None, :], sh[None, :] - rs0[:, None])
    inr = (r.abs() < (1 << 31))
    res["requant"] = dict(mismatches=int(((y.long() != r) & inr).sum()), in_range=int(inr.sum()))
    print("requant", res["requant"], flush=True)
    # timing
    E.GEMM_SPLIT[0] = True
    for name, (N, K) in SHAPES.items():
        w = torch.randint(-127, 128, (N, K), dtype=torch.int8, device="cuda")
        wb = w.to(torch.bfloat16)
        for M in (64, 265, 1024):
            a = torch.randint(-127, 128, (M, K), dtype=torch.int8, device="cuda")
            ab = a.to(torch.bfloat16)
            accb = torch.zeros(M, N, dtype=torch.int32, device="cuda")
            ob = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
            ts = {str(c): bench_graph(lambda c=c: igemm(a, w, c, acc=accb)) for c in CFGS}
            best = min(ts, key=ts.get)
            rec = dict(shape=name, M=M, int8_best_ms=ts[best], best_cfg=best, int8_all=ts,
                       engine_bf16_ms=bench_graph(lambda: E.gemm(ab, wb, out=ob)), cublas_bf16_ms=bench_graph(lambda: torch.mm(ab, wb.T, out=ob)))
            res["timing"].append(rec)
            print(name, M, f"int8 {rec['int8_best_ms']*1e3:.1f}us {best} | engine {rec['engine_bf16_ms']*1e3:.1f} | cublas {rec['cublas_bf16_ms']*1e3:.1f}", flush=True)
    o = ROOT / "data/benchmarks/results/v11_int"; o.mkdir(parents=True, exist_ok=True)
    (o / "igemm_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
