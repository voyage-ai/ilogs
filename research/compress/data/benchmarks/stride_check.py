"""Strided global attention (research/compress/ilogs_research/engine_stride.py, a v11 candidate): exact in any tiling, right, and how much faster?

Synthetic FP8 K/V caches [slots, L, KV heads, 128] and bf16 queries (16 query heads; 8 KV heads as lm-0.03, and 4).
Exactness: rows of zip tiles (Qwen3Engine.qzip positions) against the same positions as one-row unzip tiles (qdec), bit
for bit, for S in {2, 4, 8}; correctness: against a float32 PyTorch reference with the same mask (max abs diff). Timing
(CUDA events, median of 20): one unzip step of one global layer (one row per slot, positions uniform in [P/2, P]) with
_attn2 (all keys) and _attn_st at S = 2, 4, 8, for 265 and 64 slots at 8k and 32k. Writes
data/benchmarks/results/v11_stride/stride_check.json.
"""
import json, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine.qwen3 import BN_ATT, _attn2  # noqa: E402
from ilogs_research.engine_stride import attn_strided  # noqa: E402

D, NH = 128, 16


def cache(S, L, NKV, sd):
    c = torch.empty(S, L, NKV, D, dtype=torch.float8_e4m3fn, device="cuda")
    for a in range(0, S, 8):
        c[a:a + 8] = (torch.randn(min(8, S - a), L, NKV, D, device="cuda") * sd).to(torch.float8_e4m3fn)
    return c


def tiles(slots, starts, counts, qt):
    ts, tr, tn, tp, row = [], [], [], [], 0
    for s, p0, n in zip(slots, starts, counts):
        for a in range(0, n, qt):
            k = min(qt, n - a)
            ts.append(s); tr.append(row + a); tn.append(k); tp.append(p0 + a)
        row += n
    return torch.tensor([ts, tr, tn, tp], dtype=torch.int32, device="cuda")


def ref(q, kc, vc, slot, pos, S, G, nsink=4, dense=0):
    """float32 reference: rows q [n, NH, D] at positions pos of one slot."""
    out = []
    for r, p in enumerate(pos):
        k = torch.arange(p + 1, device="cuda")
        vis = (k < nsink) | (k % S == 0) | (k >= p - max(S, dense) + 1)
        kk = kc[slot, k[vis]].float(); vv = vc[slot, k[vis]].float()  # [n_k, NKV, D]
        qq = q[r].float().view(-1, G, D)  # [NKV, G, D]
        sc = torch.einsum("hgd,khd->hgk", qq, kk) / D ** 0.5
        out.append(torch.einsum("hgk,khd->hgd", sc.softmax(-1), vv).reshape(NH, D))
    return torch.stack(out)


def timed(f, n=20):
    for _ in range(3):
        f()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); f(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return sorted(ts)[n // 2]


def main():
    torch.manual_seed(0)
    res = dict(exact=[], ref=[], timing=[])
    # exactness and reference
    for NKV in (8, 4):
        G = NH // NKV
        qdec, qzip = max(1, 16 // G), max(max(1, 16 // G), min(16, 32 // G))
        B, L = 4, 3000
        kc, vc = cache(B, L, NKV, 1.0), cache(B, L, NKV, 1.0)
        starts = [0, 37, 700, 2000]; counts = [300, 211, 517, 999]
        M = sum(counts)
        q = (torch.randn(M, NH, D, device="cuda")).to(torch.bfloat16)
        for S, DS in ((2, 0), (4, 0), (8, 0), (4, 300), (8, 1000)):
            ao_z = torch.zeros(M, NH * D, dtype=torch.bfloat16, device="cuda")
            attn_strided(q, kc, vc, ao_z, tiles(range(B), starts, counts, qzip), D ** -0.5, S, G, qzip, dense=DS)
            ao_d = torch.zeros_like(ao_z)
            # unzip layout: every row its own tile of one position
            sl, st = [], []
            for s, p0, n in zip(range(B), starts, counts):
                sl += [s] * n; st += list(range(p0, p0 + n))
            attn_strided(q, kc, vc, ao_d, tiles(sl, st, [1] * M, qdec), D ** -0.5, S, G, qdec, dense=DS)
            diff = int((ao_z != ao_d).any(-1).sum())
            res["exact"].append(dict(kv_heads=NKV, S=S, dense=DS, zip_tile=qzip, unzip_tile=qdec, rows=M, rows_differing=diff))
            # reference on a sample of rows of slot 3
            row0 = sum(counts[:3]); pick = [0, 1, 5, 63, 64, 65, 500, 998]
            r = ref(q[[row0 + i for i in pick]], kc, vc, 3, [starts[3] + i for i in pick], S, G, dense=DS)
            got = ao_z[[row0 + i for i in pick]].view(len(pick), NH, D).float()
            res["ref"].append(dict(kv_heads=NKV, S=S, dense=DS, max_abs=float((got - r).abs().max())))
            print(res["exact"][-1], res["ref"][-1], flush=True)
        del kc, vc
    # timing: one unzip step of one global layer
    for NKV in (8, 4):
        G = NH // NKV
        qdec = max(1, 16 // G)
        for slots, P in ((265, 8192), (64, 32768), (265, 32768)):
            kc, vc = cache(slots, P + 64, NKV, 1.0), cache(slots, P + 64, NKV, 1.0)
            pos = torch.randint(P // 2, P, (slots,)).tolist()
            q = torch.randn(slots, NH, D, device="cuda").to(torch.bfloat16)
            tl_ = tiles(range(slots), pos, [1] * slots, qdec)
            ao = torch.zeros(slots, NH * D, dtype=torch.bfloat16, device="cuda")
            full = lambda: _attn2[(slots, NKV)](q, kc, vc, vc, ao, tl_[0], tl_[1], tl_[2], tl_[3], D ** -0.5, 0, q.stride(0), q.stride(1),  # noqa: E731
                                                kc.stride(0), kc.stride(1), kc.stride(2), vc.stride(0), vc.stride(1), vc.stride(2), 0, 0, 0,
                                                ao.stride(0), D, G=G, QT=qdec, D=D, BN=BN_ATT, V4=False, NSINK=4, num_warps=4)
            t0 = timed(full)
            kv = 2 * sum(pos) * NKV * D
            rec = dict(kv_heads=NKV, slots=slots, P=P, full_ms=t0, full_tb_s=kv / t0 / 1e9)
            for S, DS in ((2, 0), (4, 0), (8, 0), (4, 4096), (4, 8192)):
                t = timed(lambda: attn_strided(q, kc, vc, ao, tl_, D ** -0.5, S, G, qdec, dense=DS))
                k = f"s{S}" + (f"_d{DS}" if DS else "")
                rec[f"{k}_ms"] = t; rec[f"{k}_x"] = t0 / t
            res["timing"].append(rec); print(rec, flush=True)
            del kc, vc; torch.cuda.empty_cache()
    o = ROOT / "data/benchmarks/results/v11_stride"; o.mkdir(parents=True, exist_ok=True)
    (o / "stride_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
