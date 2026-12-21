import sys, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2])); sys.path.insert(1, str(__import__("pathlib").Path(__file__).resolve().parent))
from ilogs.engine.int_attn import iattn, iattn_split
from iattn_check import tiles, timed, TAB, SH, OSH, G, NH, NKV, D
POLY = (22671, 7610, 1327)
for name, S, P0, C, qt in (("unzip 130 @4096", 130, 4095, 1, 8), ("unzip 16 @32768", 16, 32767, 1, 8), ("unzip 64 @32768", 64, 32767, 1, 8),
                           ("unzip 16 @131072", 16, 131071, 1, 8), ("spec 16x4 @32768", 16, 32764, 4, 8), ("unzip 4 @131072", 4, 131071, 1, 8)):
    L = P0 + C + 64
    kc = torch.randint(-127, 128, (S, L, NKV, D), dtype=torch.int8, device="cuda"); vc = torch.randint_like(kc, -127, 128)
    M = S * C
    qh = torch.randint(-8, 8, (M, NH, D), dtype=torch.int8, device="cuda"); ql = torch.randint(0, 128, (M, NH, D), dtype=torch.int8, device="cuda")
    tl_ = tiles(range(S), [P0] * S, [C] * S, qt)
    ref = iattn(qh, ql, kc, vc, tl_, TAB, SH, OSH, G, qt, poly=POLY)
    out = [f"{name}: base {timed(lambda: iattn(qh, ql, kc, vc, tl_, TAB, SH, OSH, G, qt, poly=POLY)) * 1000:.0f} us"]
    for CH in (8, 16, 32, 64):
        o = iattn_split(qh, ql, kc, vc, tl_, SH, OSH, G, qt, POLY, CH=CH)
        out.append(f"CH{CH} {timed(lambda: iattn_split(qh, ql, kc, vc, tl_, SH, OSH, G, qt, POLY, CH=CH)) * 1000:.0f} us same={torch.equal(o, ref)}")
    print("  ".join(out), flush=True)
    del kc, vc; torch.cuda.empty_cache()
