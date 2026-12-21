"""attention_ph per layer (B=21, T=1024, prefill shapes of LogHub S=1024), int8 vs half scores, alternating.
    ILOGS_INT_MODEL=... python xplat/probes/aph_i8.py [B T]"""
import os, sys, time, torch
sys.path.insert(0, "xplat")
import mps_kernels as MK
from intmodel import IntModel
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
B, T = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (21, 1024)
g = torch.Generator().manual_seed(0)
cache = m.new_cache(B, T)
m.prefill(torch.randint(0, 150000, (B, T), generator=g).to("mps"), cache)
Q = torch.randint(-20000, 20000, (B, T, 16, 128), generator=g).to("mps")
p = m.layers[3]
res = {True: [], False: []}
for it in range(12):
    for i8 in (True, False):
        MK.SCORE_I8 = i8
        torch.mps.synchronize(); t0 = time.time()
        o = MK.attention_ph(Q, cache.K[3], cache.V[3], 0, m.exp_att, p["M"], p["S"], m.attn_elems)
        torch.mps.synchronize()
        if it >= 2:
            res[i8].append(time.time() - t0)
        if it == 0:
            res.setdefault("o" + str(i8), o.cpu())
assert torch.equal(res["oTrue"], res["oFalse"])
for k in (True, False):
    v = sorted(res[k])
    print(f"int8 scores {k}: median {v[len(v) // 2] * 1000:.2f} ms, min {v[0] * 1000:.2f} ms per layer (B={B}, T={T})")
