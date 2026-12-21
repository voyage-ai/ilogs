"""Split-K attention for global layers (ilogs/engine/qwen3.py _attn2s + _attn_comb, Qwen3Engine attn_split): exact and faster?

Unzip tiles of QPT (8) positions or of 16 / G (16 attention rows, the same MMA class as zip tiles of at most 32 rows).
Synthetic FP8 K/V caches [slots, L, KV heads, 128] and bf16 queries (16 query heads, G = 16 / KV heads), every slot with
its own last position (uniform in [P/2, P]). Exactness: each slot's last position as an unzip row (tiles of one position,
QT = 8) and as the last row of a zip tile of 16 positions (QT = 16 with 2 query heads per KV head, else 8) must give the
same output bits; also every other row of the zip tiles against one-row tiles at that position. Timing (CUDA events,
median of 20): the global-layer kernel of the unzip step (_attn2 with W = 0 vs split-K with CH keys per chunk), with the
KV bytes read per call and the rate. Writes data/benchmarks/results/v9_split/attn_split_check.json.
    python data/benchmarks/attn_split_check.py
"""
import json, sys
from pathlib import Path

import torch
import triton

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine.qwen3 import BN_ATT, QPT, QZIP, _attn2, _attn2s, _attn_comb  # noqa: E402

D, NH = 128, 16


def run(q, kc, vc, tiles, qt, G, split):
    T = tiles.shape[1]
    NKV = kc.shape[2]
    ao = torch.zeros(q.shape[0], NH * D, dtype=torch.bfloat16, device="cuda")
    scale = D ** -0.5
    if split:
        CHB = split // BN_ATT
        NC = triton.cdiv(triton.cdiv(kc.shape[1], BN_ATT), CHB)
        R = qt * G
        pm = torch.empty(T * NKV * NC * R, dtype=torch.float32, device="cuda"); pl = torch.empty_like(pm)
        pa = torch.empty(T * NKV * NC * R * D, dtype=torch.float32, device="cuda")
        _attn2s[(T, NKV, NC)](q, kc, vc, pm, pl, pa, tiles[0], tiles[1], tiles[2], tiles[3], scale, q.stride(0), q.stride(1),
                              kc.stride(0), kc.stride(1), kc.stride(2), vc.stride(0), vc.stride(1), vc.stride(2), G=G, QT=qt,
                              D=D, BN=BN_ATT, CHB=CHB, NC=NC, num_warps=4 if qt <= 16 else 8)
        _attn_comb[(T, NKV)](pm, pl, pa, ao, tiles[1], tiles[2], tiles[3], ao.stride(0), D, G=G, QT=qt, D=D, BN=BN_ATT,
                             CHB=CHB, NC=NC, num_warps=4)
    else:
        _attn2[(T, NKV)](q, kc, vc, vc, ao, tiles[0], tiles[1], tiles[2], tiles[3], scale, 0, q.stride(0), q.stride(1),
                         kc.stride(0), kc.stride(1), kc.stride(2), vc.stride(0), vc.stride(1), vc.stride(2), 0, 0, 0,
                         ao.stride(0), D, G=G, QT=qt, D=D, BN=BN_ATT, V4=False, NSINK=4, num_warps=4 if qt <= 16 else 8)
    return ao


def cache(S, L, NKV, sd):
    """Random FP8 cache [S, L, NKV, D], filled a few slots at a time (a float32 randn of a 32k cache would not fit)."""
    c = torch.empty(S, L, NKV, D, dtype=torch.float8_e4m3fn, device="cuda")
    for a in range(0, S, 8):
        c[a:a + 8] = (torch.randn(min(8, S - a), L, NKV, D, device="cuda") * sd).to(torch.float8_e4m3fn)
    return c


def tiles_of(slots, rows, ns, pos):
    return torch.tensor([slots, rows, ns, pos], dtype=torch.int32, device="cuda")


def main():
    torch.manual_seed(0)
    out = {"exact": [], "timing": []}
    for NKV in (8, 4, 2):
        G = NH // NKV
        qz = QPT if QPT * G > 32 else max(QPT, min(QZIP, 32 // G))
        for P, S in ((4096, 64), (32768, 16)):
            L = P + 64
            kc, vc = cache(S, L, NKV, 2.0), cache(S, L, NKV, 1.0)
            last = torch.randint(P // 2, P, (S,)).tolist()
            # zip tiles: positions last-31 .. last of each slot, in tiles of qz positions
            qzip = torch.randn(S * 32, NH, D, device="cuda").to(torch.bfloat16)
            zs, zr, zn, zp = [], [], [], []
            for s in range(S):
                for a in range(0, 32, qz):
                    zs.append(s); zr.append(s * 32 + a); zn.append(qz); zp.append(last[s] - 31 + a)
            zt = tiles_of(zs, zr, zn, zp)
            # unzip: one tile per (slot, position) row
            us, ur, un, up = [], [], [], []
            for s in range(S):
                for a in range(32):
                    us.append(s); ur.append(s * 32 + a); un.append(1); up.append(last[s] - 31 + a)
            ut = tiles_of(us, ur, un, up)
            for split in (0, 2048):
                az = run(qzip, kc, vc, zt, qz, G, split)
                ref = run(qzip, kc, vc, ut, QPT, G, 0)
                for qu in sorted({QPT, max(1, 16 // G)}):
                    au = run(qzip, kc, vc, ut, qu, G, split)
                    diff = int((az.view(-1, NH * D) != au.view(-1, NH * D)).any(1).sum())
                    err = float((au.float() - ref.float()).abs().max())
                    out["exact"].append(dict(kv_heads=NKV, P=P, split=split, zip_tile=qz, unzip_tile=qu, rows=S * 32,
                                             rows_differing=diff, max_abs_vs_unsplit=err))
                print("exact", out["exact"][-1], flush=True)
    # timing: unzip step of one global layer, slots at positions uniform in [P/2, P]
    for NKV in (8, 4, 2):
        G = NH // NKV
        for S, P in ((267, 4096), (267, 8192), (825, 8192), (64, 32768), (328, 32768)):
            L = P + 64
            kc, vc = cache(S, L, NKV, 2.0), cache(S, L, NKV, 1.0)
            pos = torch.randint(P // 2, P, (S,)).tolist()
            q = torch.randn(S, NH, D, device="cuda").to(torch.bfloat16)
            t = tiles_of(list(range(S)), list(range(S)), [1] * S, pos)
            kv_bytes = sum(-(-(p + 1) // BN_ATT) * BN_ATT for p in pos) * NKV * D * 2
            for split, qu in [(sp, qu) for sp in (0, 2048) for qu in sorted({QPT, max(1, 16 // G)})]:
                f = lambda: run(q, kc, vc, t, qu, G, split)  # noqa: E731
                for _ in range(3):
                    f()
                ts = []
                for _ in range(20):
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record(); f(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
                ms = sorted(ts)[10]
                out["timing"].append(dict(kv_heads=NKV, slots=S, P=P, split=split, unzip_tile=qu, ms=ms, gb=kv_bytes / 1e9, tb_s=kv_bytes / ms / 1e9))
                print("time", out["timing"][-1], flush=True)
            del kc, vc
    o = ROOT / "data/benchmarks/results/v9_split"; o.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(o / "attn_split_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
