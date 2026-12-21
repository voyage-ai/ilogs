"""attention_ph per layer split into its kernels (kv_pieces_i8, q_pieces_i8, gemm_score_i8, softmax_ci2, gemm_pv),
each timed as a chain of N repeats with the real shapes of one layer's chunks. ILOGS_INT_MODEL=... python
xplat/probes/aph_parts.py B T"""
import os, sys, time, torch
sys.path.insert(0, "xplat")
import mps_kernels as MK
from intmodel import IntModel
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
B, T = int(sys.argv[1]), int(sys.argv[2])
g = torch.Generator().manual_seed(0)
cache = m.new_cache(B, T)
m.prefill(torch.randint(0, 150000, (B, T), generator=g).to("mps"), cache)
Q = torch.randint(-20000, 20000, (B, T, 16, 128), generator=g).to("mps")
Kc, Vc, p = cache.K[5], cache.V[5], m.layers[5]
M, S, pos0, chunk, dev = p["M"], p["S"], 0, 256, "mps"
L, LT = MK.lib(), MK.lib_t()
def chain(f, N=10):
    f(); torch.mps.synchronize(); t0 = time.time()
    for _ in range(N): f()
    torch.mps.synchronize(); return (time.time() - t0) / N * 1e3
tot = {}
Sx = T
Kp, Vt, sk = MK.kv_pieces_i8(Kc, Vc, Sx)
tot["kv_pieces_i8"] = chain(lambda: MK.kv_pieces_i8(Kc, Vc, Sx))
Qc = Q.reshape(B, T, 2048).contiguous()
out = torch.empty((B, T, 2048), dtype=torch.int64, device=dev)
for t0 in range(0, T, chunk):
    Tc = min(chunk, T - t0); n, R = pos0 + t0 + Tc, 2 * Tc
    Qp = torch.empty((B, 8, R, 256), dtype=torch.int8, device=dev); sq = torch.empty((B, 8, R), dtype=torch.int32, device=dev)
    f = lambda: L.q_pieces_i8(Qc, Qp, sq, Tc, t0, T, threads=[128, R, B * 8], group_size=[128, 1, 1])
    tot["q_pieces_i8"] = tot.get("q_pieces_i8", 0) + chain(f)
    step = max(1, m.attn_elems // (8 * R * n))
    for b in range(0, B, step):
        nb = min(step, B - b)
        mm = torch.empty((nb * 8, R, n), dtype=torch.int32, device=dev)
        sm_, sn_, ss_ = MK.SC_TILE
        f = lambda: getattr(LT, MK._SC_NAME[MK.SC_TILE])(Qp[b:b + nb], Kp[b:b + nb], mm, R, n, n, R * 256, Sx * 256, R * n, Tc, pos0 + t0,
                                     sq[b:b + nb], sk[b:b + nb], Sx, threads=[(n + sn_ - 1) // sn_ * 32 * ss_, (R + sm_ - 1) // sm_, nb * 8], group_size=[32 * ss_, 1, 1])
        tot["gemm_score_i8"] = tot.get("gemm_score_i8", 0) + chain(f)
        P2 = torch.empty((nb * 8, 2 * R, n), dtype=torch.float16, device=dev); nr = nb * 8 * R
        f = lambda: L.softmax_ci2(mm, P2, m.exp_att, R, Tc, n, pos0 + t0, M, S, nr, MK.PV_TILE[0], threads=(nr + 3) // 4 * 128, group_size=128)
        tot["softmax_ci2"] = tot.get("softmax_ci2", 0) + chain(f)
        tm, tn, sgp = MK.PV_TILE
        f = lambda: getattr(LT, MK._PV_NAME[MK.PV_TILE])(P2, Vt[b:b + nb], out, R, n, Sx, Tc, pos0 + t0, b, t0, T, threads=[128 // tn * 32 * sgp, (R + tm - 1) // tm, nb * 8], group_size=[32 * sgp, 1, 1])
        tot["gemm_pv"] = tot.get("gemm_pv", 0) + chain(f)
real = chain(lambda: MK.attention_ph(Q, Kc, Vc, pos0, m.exp_att, M, S, m.attn_elems), 5)
# FLOP floors: scores 4 int8 piece products as one K=256 GEMM over R=2T rows; P.V 2 P rows x 256 (vh|vl)
ks = sum((min(chunk, T - t0) * 2) * (t0 + min(chunk, T - t0)) for t0 in range(0, T, chunk)) * B * 8
print(f"B={B} T={T}: attention_ph {real:.2f} ms/layer; parts " + ", ".join(f"{k} {v:.2f}" for k, v in tot.items()) +
      f"; score MACs {ks * 256 / 1e9:.2f} G, pv MACs {ks * 2 * 256 / 1e9 / 2:.2f} G")
