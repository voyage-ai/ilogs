"""Latency of the decode epilogue kernels in a chain of dependent calls (each call's output row feeds the next), R rows,
against an empty-kernel chain: separates per-kernel latency from the cost inside a forward.
    ILOGS_INT_MODEL=... python xplat/probes/chain.py [R]"""
import os, sys, time, torch
sys.path.insert(0, "xplat")
import mps_kernels as MK
from intmodel import IntModel, SAT
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
R = int(sys.argv[1]) if len(sys.argv) > 1 else 21
g = torch.Generator().manual_seed(0)
p = m.layers[5]
x = (torch.randint(-(1 << 20), 1 << 20, (R, 1024), generator=g)).to("mps")
hx, _, _ = MK.normalize_h(x, m.t_dm, p["gu"].hl, False)
acc_gu = MK.gemm_hx(hx)
hh, s_, s0 = MK.gu_silu_norm_h(acc_gu, hx, p["gu"].m, p["gu"].sh, m.sig, m.t_ff, p["down"].hl, False)
acc_d = MK.gemm_hx(hh)
E = torch.mps.compile_shader("kernel void nop(device long* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { if (i == 0) a[0] += 1; }")
z = torch.zeros(1, dtype=torch.int64, device="mps")
N = 2000


def timed(f):
    """per-call wall time and CPU enqueue time (the loop before the final sync), us"""
    f(); torch.mps.synchronize()
    t0 = time.time()
    for _ in range(N):
        f()
    t1 = time.time()
    torch.mps.synchronize()
    return f"{(time.time() - t0) / N * 1e6:.1f} (cpu {(t1 - t0) / N * 1e6:.1f})"


def lurn():
    global x
    x, _ = MK.lin_u_res_norm_h(acc_d, hh, s_, s0, p["down"].m, p["down"].sh, x, SAT, m.t_dm, p["qkv"].hl, False)


def gusn():
    MK.gu_silu_norm_h(acc_gu, hx, p["gu"].m, p["gu"].sh, m.sig, m.t_ff, p["down"].hl, False)


def norm():
    MK.normalize_h(x, m.t_dm, p["gu"].hl, False)


def gemm_d():
    MK.gemm_hx(hh)


for _ in range(3):
    print(f"R={R}: nop {timed(lambda: E.nop(z, threads=R * 256, group_size=256))} us, "
          f"lin_u_res_norm_h {timed(lurn)} us, gu_silu_norm_h {timed(gusn)} us, normalize_h {timed(norm)} us, "
          f"gemm_hx(down) {timed(gemm_d)} us", flush=True)
