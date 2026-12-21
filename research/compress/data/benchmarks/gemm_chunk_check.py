"""ilogs/engine/qwen3.py: _gemm_chunked and _gemm_chunked1 (one launch, any tiles) must give the same bits as _gemm_split + _split_reduce for
every weight shape in GEMM_SHAPES and every M; time plain / split / chunked per tile config inside a CUDA graph of 20 calls
(kernel time without launch gaps), to pick the chunked tiles and the split / chunked crossover.
Writes data/benchmarks/results/v8_engine/gemm_chunk_check.json.
    python data/benchmarks/gemm_chunk_check.py"""
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine import qwen3 as E  # noqa: E402

CFGS = [(128, 128, 8, 3), (128, 64, 4, 4), (64, 128, 4, 4), (64, 64, 4, 4)]
IMPLS = (0, 1)


def mode(m, cfg=None, impl=0):
    E.GEMM_SPLIT[0] = m != "plain"
    E.GEMM_PLAN[0] = (lambda N, K, M: "split") if m == "split" else (lambda N, K, M: (impl,) + cfg)


def gtime(fn, reps=20, n=15):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay(); torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) / reps)
    return round(sorted(ts)[n // 2], 4)


out = []
torch.manual_seed(0)
for (N, K) in E.GEMM_SHAPES:
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.05
    a_all = torch.randn(4096, K, device="cuda", dtype=torch.bfloat16)
    mode("split"); ref = E.gemm(a_all, w)
    for M in (8, 64, 128, 256, 512, 1024, 1360, 2048, 4096):
        a = a_all[:M].contiguous(); c = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
        r = dict(N=N, K=K, M=M)
        mode("plain"); r["plain_ms"] = gtime(lambda: E.gemm(a, w, out=c))
        mode("split"); r["split_ms"] = gtime(lambda: E.gemm(a, w, out=c))
        assert torch.equal(c, ref[:M])
        for impl, cfg in [(i, c) for i in IMPLS for c in CFGS]:
            mode("chunk", cfg, impl)
            try:
                y = E.gemm(a, w); same = bool(torch.equal(y, ref[:M]))
                t = gtime(lambda: E.gemm(a, w, out=c))
            except Exception as e:  # e.g. out of shared memory
                same, t = None, str(e)[:60]
            r["chunk%d_%d_%d_%d_%d" % ((impl,) + cfg)] = [same, t]
        print(json.dumps(r), flush=True)
        out.append(r)
d = ROOT / "data/benchmarks/results/v8_engine"; d.mkdir(parents=True, exist_ok=True)
(d / "gemm_chunk_check.json").write_text(json.dumps(out, indent=1))
print("all same bits:", all(v[0] is not False for r in out for k, v in r.items() if k.startswith("chunk")))
