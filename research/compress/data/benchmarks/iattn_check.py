"""Integer attention of ilogs-int-v2 (ilogs/engine/int_attn.py): exact against an int64 reference, the same integers for zip
tiles and one-row unzip tiles, global and windowed (W 1,024 + 4 sinks) layers, and its unzip step time against the engine's
FP8 _attn2 at the same shapes (8 KV heads, G = 2). Synthetic int8 K/V and int16 q, an exp table of 12-bit values with step
2^SH. Writes data/benchmarks/results/v11_int/iattn_check.json."""
import json, math, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine.qwen3 import BN_ATT, _attn2  # noqa: E402
from ilogs.engine.int_attn import iattn, iattn_ref  # noqa: E402

D, NH, NKV = 128, 16, 8
G = NH // NKV
SH, OSH = 10, 7
# scores are q.k with q ~ 2^13 scale and k ~ 2^6: the table spans about 12 nats in steps of 2^SH score units
TAB = torch.tensor([min(4095, math.floor(4095 * math.exp(-i / 64))) for i in range(768)], dtype=torch.int32, device="cuda")


def tiles(slots, starts, counts, qt):
    ts, tr, tn, tp, row = [], [], [], [], 0
    for s, p0, n in zip(slots, starts, counts):
        for a in range(0, n, qt):
            k = min(qt, n - a); ts.append(s); tr.append(row + a); tn.append(k); tp.append(p0 + a)
        row += n
    return torch.tensor([ts, tr, tn, tp], dtype=torch.int32, device="cuda")


def timed(f, n=20):
    for _ in range(3): f()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); f(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return sorted(ts)[n // 2]


def main():
    torch.manual_seed(0)
    res = dict(exact=[], timing=[])
    B, L = 4, 3000
    kc = torch.randint(-127, 128, (B, L, NKV, D), dtype=torch.int8, device="cuda")
    vc = torch.randint(-127, 128, (B, L, NKV, D), dtype=torch.int8, device="cuda")
    starts, counts = [0, 37, 700, 2000], [300, 211, 517, 999]
    M = sum(counts)
    qh = torch.randint(-128, 128, (M, NH, D), dtype=torch.int8, device="cuda")
    ql = torch.randint(0, 128, (M, NH, D), dtype=torch.int8, device="cuda")
    for W in (0, 1024):
        oz = iattn(qh, ql, kc, vc, tiles(range(B), starts, counts, 16), TAB, SH, OSH, G, 16, W=W)
        sl, st = [], []
        for s, p0, n in zip(range(B), starts, counts):
            sl += [s] * n; st += list(range(p0, p0 + n))
        od = iattn(qh, ql, kc, vc, tiles(sl, st, [1] * M, 8), TAB, SH, OSH, G, 8, W=W, BN=128, warps=8)
        row0 = sum(counts[:3]); pick = [0, 1, 5, 63, 64, 65, 500, 998]
        ref = iattn_ref(qh[[row0 + i for i in pick]], ql[[row0 + i for i in pick]], kc, vc, 3, [starts[3] + i for i in pick], TAB, SH, OSH, G, W=W)
        got = oz[[row0 + i for i in pick]].view(len(pick), NH, D).long()
        rec = dict(W=W, rows=M, zip_vs_unzip_rows_differing=int((oz != od).any(-1).sum()), ref_mismatches=int((got != ref).sum()),
                   out_absmax=int(oz.abs().max()))
        res["exact"].append(rec); print(rec, flush=True)
    for slots, P in ((265, 8192), (64, 32768)):
        kc = torch.randint(-127, 128, (slots, P + 64, NKV, D), dtype=torch.int8, device="cuda")
        vc = torch.randint(-127, 128, (slots, P + 64, NKV, D), dtype=torch.int8, device="cuda")
        pos = torch.randint(P // 2, P, (slots,)).tolist()
        tl_ = tiles(range(slots), pos, [1] * slots, 8)
        qh = torch.randint(-128, 128, (slots, NH, D), dtype=torch.int8, device="cuda"); ql = torch.randint(0, 128, (slots, NH, D), dtype=torch.int8, device="cuda")
        LMAX = -(-(P + 64) // 128) * 128  # scratch for the largest block size tried
        scr = torch.empty(slots * NKV * 16 * LMAX, dtype=torch.int32, device="cuda")
        tv = {}
        for BN in (64, 128):
            for wp in (4, 8):
                for st in (2, 3, 4):
                    try:
                        tv[f"bn{BN}_w{wp}_s{st}"] = timed(lambda: iattn(qh, ql, kc, vc, tl_, TAB, SH, OSH, G, 8, scratch=scr, BN=BN, warps=wp, stages=st))
                    except Exception as e:  # noqa: BLE001
                        tv[f"bn{BN}_w{wp}_s{st}"] = float("inf")
        best = min(tv, key=tv.get); t_int = tv[best]
        k8, v8 = kc.view(torch.float8_e4m3fn), vc.view(torch.float8_e4m3fn)
        q = torch.randn(slots, NH, D, device="cuda").to(torch.bfloat16)
        ao = torch.zeros(slots, NH * D, dtype=torch.bfloat16, device="cuda")
        t_fp8 = timed(lambda: _attn2[(slots, NKV)](q, k8, v8, v8, ao, tl_[0], tl_[1], tl_[2], tl_[3], D ** -0.5, 0, q.stride(0), q.stride(1),
                                                   k8.stride(0), k8.stride(1), k8.stride(2), v8.stride(0), v8.stride(1), v8.stride(2), 0, 0, 0,
                                                   ao.stride(0), D, G=G, QT=8, D=D, BN=BN_ATT, V4=False, NSINK=4, num_warps=4))
        rec = dict(slots=slots, P=P, int_ms=t_int, best=best, all=tv, fp8_ms=t_fp8, ratio=t_int / t_fp8)
        res["timing"].append(rec); print(rec, flush=True)
        del kc, vc, scr; torch.cuda.empty_cache()
    o = ROOT / "data/benchmarks/results/v11_int"; o.mkdir(parents=True, exist_ok=True)
    (o / "iattn_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
