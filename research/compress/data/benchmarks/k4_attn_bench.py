"""Kernel time of the integer attention (ilogs/engine_int_attn.iattn) on one ring layer of v24w's global shape (W 2,048, ring
2,304 + block 0, 8 KV heads, G 2), K8 keys against K4 keys (v17.5): unzip tiles (qt 8, scratch scores, 4 warps x 3 stages) at
S slots and zip tiles (qt 64, recomputed scores, 8 warps x 2 stages) of 16,384 rows. Random caches (timing only).
    python data/benchmarks/k4_attn_bench.py [--slots 2019,2244] [--out json]"""
import argparse, json, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine import int_attn as A  # noqa: E402
from ilogs.engine.int_attn import iattn  # noqa: E402
from ilogs.engine.intv2 import tiles_for  # noqa: E402
from ilogs.engine.intv2_ref import POLY, OSH  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--slots", default="2019,2244")
ap.add_argument("--seg", type=int, default=4096)
ap.add_argument("--out", default=None)
ap.add_argument("--check", type=int, default=1)
a = ap.parse_args()
torch.manual_seed(0)
W, RING, NKV, HD, H, G = 2048, 2304, 8, 128, 16, 2
L = 64 + RING
tab = torch.zeros(1, dtype=torch.int32, device="cuda")


def caches(S, k4):
    vc = torch.randint(-127, 128, (S, L, NKV, HD), dtype=torch.int8, device="cuda")
    if not k4:
        return torch.randint(-127, 128, (S, L, NKV, HD), dtype=torch.int8, device="cuda"), vc, None, None
    kc = torch.randint(0, 256, (S, L, NKV, HD // 2), dtype=torch.uint8, device="cuda")
    km = torch.randint(1, 1 << 30, (S, L, NKV), dtype=torch.int32, device="cuda") | 0x01010101
    ke = torch.randint(0, 3, (S, L, NKV), dtype=torch.int8, device="cuda")
    return kc, vc, km, ke


def timeit(f, n=20):
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


res = dict(W=W, ring=RING, rows={})
for S in [int(s) for s in a.slots.split(",")]:
    for k4, v in ((False, 0), (True, 0), (True, 1), (True, 2)):  # v: engine_int_attn K4V (K4 score kernel; unzip and zip)
        A.K4V_DEC = A.K4V_ZIP = v
        kc, vc, km, ke = caches(S, k4)
        # unzip: each slot a tile of 8 positions at a random position past the window (steady state)
        p0 = torch.randint(W + 64, a.seg - 8, (S,)).tolist()
        rs, rp, tl_ = tiles_for(list(range(S)), p0, [8] * S, 8)
        M = rs.numel()
        q8 = torch.randint(-127, 128, (M, H, HD), dtype=torch.int8, device="cuda")
        qe = torch.randint(0, 4, (M, H), dtype=torch.int32, device="cuda")
        scr = torch.empty(tl_.shape[1] * NKV * 16 * (L // 64 + 1) * 64, dtype=torch.int32, device="cuda")
        f = lambda: iattn(q8, q8, kc, vc, tl_, tab, 7, OSH, G, 8, W=W, nsink=4, ring=RING, poly=POLY, qe=qe, km=km, ke=ke, scratch=scr)  # noqa: E731
        ms_u = timeit(f)
        fu = f
        fr = lambda: iattn(q8, q8, kc, vc, tl_, tab, 7, OSH, G, 8, W=W, nsink=4, ring=RING, poly=POLY, qe=qe, km=km, ke=ke, recomp=1)  # noqa: E731
        ms_ur = timeit(fr)  # unzip tiles with recomputed scores (no scratch: K read twice)
        # zip: 16,384 rows = 256 tiles of 64 positions (64 slots x 256 positions per call, as ring_rows 256)
        Z = min(64, S)
        p0 = torch.randint(W, a.seg - 256, (Z,)).tolist()
        rs, rp, tl_ = tiles_for(list(range(Z)), p0, [256] * Z, 64)
        M = rs.numel()
        q8 = torch.randint(-127, 128, (M, H, HD), dtype=torch.int8, device="cuda")
        qe = torch.randint(0, 4, (M, H), dtype=torch.int32, device="cuda")
        f = lambda: iattn(q8, q8, kc, vc, tl_, tab, 7, OSH, G, 64, W=W, nsink=4, ring=RING, poly=POLY, recomp=1, qe=qe, km=km, ke=ke, warps=8, stages=2)  # noqa: E731
        ms_z = timeit(f, 10)
        kb = kc.numel() + vc.numel() + (km.numel() * 4 + ke.numel() if k4 else 0)
        r = dict(slots=S, k4=k4, k4v=v, unzip_ms=round(ms_u, 3), unzip_recomp_ms=round(ms_ur, 3), zip_ms_16k_rows=round(ms_z, 3), cache_gb=round(kb / 1e9, 3))
        res["rows"][f"{S}_{f'k4v{v}' if k4 else 'k8'}"] = r
        print(r, flush=True)
        if k4 and v and a.check:  # same integers as K4V 0 on these random caches (zip and unzip tiles)
            o1, o2 = f(), fu()
            A.K4V_DEC = A.K4V_ZIP = 0
            r["same_as_k4v0"] = bool(torch.equal(o1, f())) and bool(torch.equal(o2, fu()))
            print("same integers as K4V 0:", r["same_as_k4v0"], flush=True)
        del kc, vc, km, ke
        torch.cuda.empty_cache()
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
