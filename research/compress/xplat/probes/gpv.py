import os, sys, time, torch
sys.path.insert(0, "xplat")
import mps_kernels as MK
S = MK.SRC_T
i = S.index("kernel void gemm_pv("); j = S.index("\n}\n", i) + 3
body = S[i:j]
pre = S.split("// X fp32 [M, K] -> Xc half")[0]
def variant(name, TM, TN, SG):
    b = body.replace("kernel void gemm_pv(", f"kernel void {name}(")
    b = b.replace("const int r0 = tg.y * 32, d0 = tg.x * 32, r1 = min(r0 + 31, R - 1), g = tg.z;", f"const int r0 = tg.y * {TM}, d0 = tg.x * {TN}, r1 = min(r0 + {TM - 1}, R - 1), g = tg.z;")
    b = b.replace("matmul2d_descriptor(32, 32, static_cast<int>(dynamic_extent), false, true, false);\n    matmul2d<desc, execution_simdgroups<1>> op;",
                  f"matmul2d_descriptor({TM}, {TN}, static_cast<int>(dynamic_extent), false, true, false);\n    matmul2d<desc, execution_simdgroups<{SG}>> op;")
    assert b.count(f"tg.y * {TM}") == 1
    return b
cfg = [("p32x32", 32, 32, 1), ("p16x32", 16, 32, 1), ("p32x16", 32, 16, 1), ("p16x64", 16, 64, 1), ("p64x32", 64, 32, 2), ("p32x64", 32, 64, 1), ("p16x16", 16, 16, 1)]
L = torch.mps.compile_shader(pre + "\n".join(variant(*c) for c in cfg))
G, Tc, n = 168, 256, 1024
R = 2 * Tc
g = torch.Generator().manual_seed(0)
P2 = torch.randint(0, 256, (G, 2 * R, n), generator=g).half().to("mps")
Vt = torch.randint(-128, 128, (G, 256, n), generator=g).half().to("mps")
def T(f, k=10):
    f(); torch.mps.synchronize(); t0 = time.time()
    for _ in range(k): f()
    torch.mps.synchronize(); return (time.time() - t0) / k * 1e3
ref = None
B = G // 8
for name, TM, TN, SG in cfg:
    out = torch.zeros((B, Tc, 8, 2, 128), dtype=torch.int64, device="mps")
    f = lambda: getattr(L, name)(P2, Vt, out, R, n, n, Tc, n - Tc, 0, 0, Tc, threads=[(128 // TN) * 32 * SG, (R + TM - 1) // TM, G], group_size=[32 * SG, 1, 1])
    t = T(f)
    ok = True
    if ref is None: ref = out.clone()
    else: ok = torch.equal(out, ref)
    print(f"{name}: {t:.2f} ms equal {ok}")
