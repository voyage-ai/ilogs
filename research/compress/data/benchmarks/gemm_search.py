"""Pick ilogs/engine GEMM tile configs per weight shape (v8 work). For each (N, K) of the engine's matrices, time
candidate configs (BM, BN, BK, SPLIT, warps, stages; split-K partials reduced in a fixed order) at M = 170, 1360 and
16384 rows, and check row invariance: the rows of the M = 170 product must equal the same rows of the M = 1360 and
M = 16384 products bit for bit. Writes data/benchmarks/results/v8_engine/gemm_search.json (best invariant config per
shape by M = 170 time, and its times at the other M)."""
import itertools, json, sys
from pathlib import Path
import torch, triton
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from ilogs.engine.qwen3 import _gemm_split, _split_reduce  # noqa: E402

SHAPES = {"qkv": (4096, 1024), "o": (1024, 2048), "gu": (6144, 1024), "down": (1024, 3072), "lm_head": (151936, 1024)}


def run(a, w, cfg, part):
    M, K = a.shape; N = w.shape[0]
    BM, BN, BK, SP, nw, ns = cfg
    out = torch.empty(M, N, dtype=torch.bfloat16, device=a.device)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN), SP)
    _gemm_split[grid](a, w, part, M, N, K, a.stride(0), w.stride(0), K // SP, BM=BM, BN=BN, BK=BK, GROUP_M=8, num_warps=nw, num_stages=ns)
    _split_reduce[(triton.cdiv(M * N, 1024),)](part, out, M * N, SP=SP, BLOCK=1024)
    return out


def timed(fn, n=15):
    for _ in range(2): fn()
    ts = []
    for _ in range(n):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); fn(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
    ts.sort(); return ts[n // 2]


def main():
    torch.manual_seed(0)
    res = {}
    Ms = (170, 1360, 16384)
    for name, (N, K) in SHAPES.items():
        w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
        xs = torch.randn(max(Ms), K, device="cuda").to(torch.bfloat16)
        cands = []
        for BM, BN, BK, SP, nw, ns in itertools.product((64, 128), (32, 64, 128, 256), (64, 128), (1, 2, 4, 8), (4, 8), (3, 4)):
            if K % (SP * BK) or (BN == 256 and BM == 128 and nw == 4) or (name == "lm_head" and SP > 1):
                continue
            cands.append((BM, BN, BK, SP, nw, ns))
        rows = []
        for cfg in cands:
            try:
                part = torch.empty(cfg[3], max(Ms), N, dtype=torch.float32, device="cuda") if name != "lm_head" else \
                    torch.empty(1, max(Ms), N, dtype=torch.float32, device="cuda")
                if name == "lm_head":  # M = 16384 x 151936 fp32 partials do not fit: check invariance on 2048 rows
                    part = torch.empty(1, 2048, N, dtype=torch.float32, device="cuda")
                small = run(xs[:170], w, cfg, part)
                inv = True
                for Mb in Ms[1:]:
                    Mb = min(Mb, 2048) if name == "lm_head" else Mb
                    big = run(xs[:Mb], w, cfg, part)
                    inv &= bool((big[:170] == small).all())
                t = [round(timed(lambda: run(xs[:Mi], w, cfg, part)), 4) for Mi in Ms[:2]]
                rows.append(dict(cfg=cfg, invariant=inv, ms=t))
            except Exception as e:  # out of resources etc.
                rows.append(dict(cfg=cfg, error=type(e).__name__))
            del part
        ok = [r for r in rows if r.get("invariant")]
        ok.sort(key=lambda r: r["ms"][0])
        bad = sum(1 for r in rows if r.get("invariant") is False)
        res[name] = dict(N=N, K=K, best=ok[:5], not_invariant=bad, tried=len(rows),
                         default=next((r for r in rows if tuple(r["cfg"]) == (128, 128, 64, 1, 8, 3)), None))
        print(json.dumps({name: res[name]}), flush=True)
    d = ROOT / "data/benchmarks/results/v8_engine"; d.mkdir(parents=True, exist_ok=True)
    (d / "gemm_search.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
