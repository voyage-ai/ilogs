"""Where the in-place time of lin_u_res_norm_h goes: library variants that stop after each stage (1: residual loop,
2: + max bit length, 3: + sum of squares / isqrt / divp, 4: + write loop, 5: full), swapped in for the
lin_u_res_norm_h calls of real decode steps only. ILOGS_INT_MODEL=... python xplat/probes/lurn_stages.py B ctx"""
import os, sys, time, torch
sys.path.insert(0, "xplat")
import mps_kernels as MK
from intmodel import IntModel
def rep(s, old, new):
    assert s.count(old) == 1, old; return s.replace(old, new)
src = MK.SRC
src = rep(src, "    s0 = b - 18 > 0 ? b - 18 : 0;\n", "    s0 = b - 18 > 0 ? b - 18 : 0;\n    if (STOP == 2) { R = 1; return; }\n")
src = rep(src, "    norm_params<PX, NT>(xr, d, t, row, tid, sg, ln, red, s_out, s0_out, s0, R);\n",
          "    norm_params<PX, NT>(xr, d, t, row, tid, sg, ln, red, s_out, s0_out, s0, R);\n    if (STOP == 2 || STOP == 3) return;\n")
src = rep(src, "    for (long j = d + 4 * hs.nD + tid; j < hs.K2; j += NT) xc[j] = 0.0h;\n",
          "    for (long j = d + 4 * hs.nD + tid; j < hs.K2; j += NT) xc[j] = 0.0h;\n    if (STOP == 4) return;\n")
src = rep(src, "    normalize_row_h<threadgroup const long*, NT>((threadgroup const long*)xs - (long)row * N,",
          "    if (STOP == 1) return;\n    normalize_row_h<threadgroup const long*, NT>((threadgroup const long*)xs - (long)row * N,")
libs = {k: torch.mps.compile_shader(f"#define STOP {k}\n" + src) for k in (1, 2, 3, 4, 5)}
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
B, ctx = int(sys.argv[1]), int(sys.argv[2])
cache = m.new_cache(B, ctx + 64)
m.prefill(torch.randint(0, 150000, (B, ctx), generator=torch.Generator().manual_seed(0)).to(m.dev), cache)
cur = torch.full((B,), 13, dtype=torch.int64, device=m.dev)
orig, olib = MK.lin_u_res_norm_h, MK.lib
def step():
    m.step(cur, cache, reuse=True); cache.len -= 1
def timed(N=40):
    for _ in range(3): step()
    torch.mps.synchronize(); t0 = time.time()
    for _ in range(N): step()
    torch.mps.synchronize(); return (time.time() - t0) / N * 1e3
def variant(L):
    def g(*a, **k):
        MK.lib = lambda: L
        try: return orig(*a, **k)
        finally: MK.lib = olib
    return g
for r in range(2):
    res = [f"real {min(timed() for _ in range(2)):.2f}"]
    for k in (5, 4, 3, 2, 1):
        MK.lin_u_res_norm_h = variant(libs[k]); res.append(f"stop{k} {min(timed() for _ in range(2)):.2f}")
        MK.lin_u_res_norm_h = orig
    print(f"B={B} ctx={ctx} step ms: " + "  ".join(res), flush=True)
