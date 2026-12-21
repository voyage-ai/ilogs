"""Stress attn_decode_nh (attention + normalize in one launch, last-arriving threadgroup) against attn_decode then
normalize_h, bit for bit, over random B in 1..256 and contexts 1..1024; two back-to-back unsynced fused calls per
case (the row counters must reset). ILOGS_INT_MODEL=... python xplat/probes/nh_stress.py SECONDS"""
import os, sys, time, random, torch
sys.path.insert(0, "xplat")
import mps_kernels as MK, intmodel as IM
from safetensors import safe_open
path = os.environ["ILOGS_INT_MODEL"] + "/model.safetensors"
with safe_open(path, "pt") as f:
    expm = f.get_tensor("tab.exp_att").long().to("mps")
    MS = [f.get_tensor(f"l{l}.MS").tolist() for l in range(0, 28, 3)]
    W = [f.get_tensor(f"l{l}.o.w").float().to("mps") for l in (2, 9, 20)]
hls, t_o = [MK.HalfLin(w) for w in W], IM.gemm_target(2048)
rnd = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
T = float(sys.argv[1]); t0 = time.time(); rows = cases = bad = 0
while time.time() - t0 < T:
    B, Sx = rnd.randint(1, 256), rnd.randint(1, 1024)
    M, S = rnd.choice(MS); hl = rnd.choice(hls)
    qa = rnd.choice((60, 1500, 2895))
    q = torch.randint(-qa, qa + 1, (B, 1, 16, 128), device="mps")
    K = torch.randint(-2895, 2896, (B, Sx, 8, 128), device="mps").to(torch.int16)
    V = torch.randint(-32767, 32768, (B, Sx, 8, 128), device="mps").to(torch.int16)
    a, sa, s0a = MK.normalize_h(MK.attn_decode(q, K, V, expm, Sx, M, S).view(B, 2048), t_o, hl, False)
    r1 = MK.attn_decode_nh(q, K, V, expm, Sx, M, S, t_o, hl)
    r1 = [x.clone() for x in (r1[0].Xc, r1[0].lst, r1[0].lr, r1[1], r1[2])]
    r2 = MK.attn_decode_nh(q, K, V, expm, Sx, M, S, t_o, hl)
    r2 = [r2[0].Xc, r2[0].lst, r2[0].lr, r2[1], r2[2]]
    for r in (r1, r2):
        for u, v in zip((a.Xc, a.lst, a.lr, sa, s0a), r):
            ok = (u.view(B, -1) == v.view(B, -1)).all(1)
            bad += int((~ok).sum())
    rows += 2 * B; cases += 1
print(f"attn_decode_nh stress: {cases} cases, {rows} fused rows, {bad} mismatching row-fields, {time.time() - t0:.0f} s")
