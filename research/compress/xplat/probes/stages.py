"""Where the time of a normalize kernel goes: copies of norm_params / normalize_row_h cut after each stage, timed in a
chain of 200 calls at R rows of 1024 (GPU bound: wall >> cpu enqueue).  ILOGS_INT_MODEL=... python xplat/probes/stages.py"""
import os, sys, time, torch
sys.path.insert(0, "xplat")
import mps_kernels as MK
R = int(sys.argv[1]) if len(sys.argv) > 1 else 21
pre = MK.SRC[:MK.SRC.index("template <typename PX, int NT = 256>\ninline void norm_params(")]
src = pre + r"""
kernel void st(device const long* x [[buffer(0)]], device long* out [[buffer(1)]], constant int& stage [[buffer(2)]],
               uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
               uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup long red[8];
    const long d = 1024, t = 4095;
    device const long* xr = x + (long)row * d;
    long acc = 0;
    if (stage == 0) { if (tid == 0) out[row] = xr[0]; return; }
    int bl = 0;
    for (long i = tid; i < d; i += 256) { long a = xr[i]; a = a < 0 ? -a : a; bl = max(bl, (int)bitlen(a)); }
    bl = simd_max(bl);
    if (ln == 0) red[sg] = bl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long b = red[0];
    for (uint i = 1; i < 8; i++) b = red[i] > b ? red[i] : b;
    const long s0 = b - 18 > 0 ? b - 18 : 0;
    if (stage == 1) { if (tid == 0) out[row] = s0; return; }
    long n2 = 0;
    for (long i = tid; i < d; i += 256) { long v = fshr(xr[i], s0); n2 += v * v; }
    n2 = simd_sum_long(n2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ln == 0) red[sg] = n2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long n = 0;
    for (uint i = 0; i < 8; i++) n += red[i];
    if (stage == 2) { if (tid == 0) out[row] = n; return; }
    const long s = isqrt(n) + 1;
    if (stage == 3) { if (tid == 0) out[row] = s; return; }
    const long Rr = divp(t << 30, s);
    if (stage == 4) { if (tid == 0) out[row] = Rr; return; }
    for (long i = tid; i < d; i += 256) acc += fshr(fshr(xr[i], s0) * Rr + (1L << 29), 30);
    out[row * 256 + tid] = acc;
}
"""
L = torch.mps.compile_shader(src)
g = torch.Generator().manual_seed(0)
x = (torch.randint(-(1 << 30), 1 << 30, (R, 1024), generator=g)).to("mps")
out = torch.zeros(R * 256, dtype=torch.int64, device="mps")
names = ["load only", "+ max/bitlen", "+ sum of squares", "+ isqrt", "+ divp", "+ output pass"]
for rep in range(3):
    row = []
    for st in range(6):
        f = lambda: L.st(x, out, st, threads=R * 256, group_size=256)
        f(); torch.mps.synchronize(); t0 = time.time()
        for _ in range(2000):
            f()
        torch.mps.synchronize()
        row.append(f"{names[st]} {(time.time() - t0) / 2000 * 1e6:.1f}")
    print(f"R={R}: " + ", ".join(row) + " us", flush=True)
