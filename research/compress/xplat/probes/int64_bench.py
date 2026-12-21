"""How much does 64-bit integer arithmetic cost on the Mac GPU? The same requant-like chain (multiply, add, rounding shift,
clamp) per element in long (emulated 64-bit), in int (32-bit), and as a 32 x 32 -> 64 multiply built from mul and mulhi.
One pass over N elements, R repeats of the chain per element (to separate ALU from memory)."""
import time
import torch

SRC = r"""
#include <metal_stdlib>
using namespace metal;
kernel void c64(device const int* x [[buffer(0)]], device int* y [[buffer(1)]], constant int& R [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    long v = x[i], m = 40503 + (i & 7), acc = 0;
    for (int r = 0; r < R; r++) { long p = v * m + acc; acc = (p + (1L << 15)) >> 16; acc = acc > 2147483647L ? 2147483647L : acc; v ^= r; }
    y[i] = (int)acc;
}
kernel void c32(device const int* x [[buffer(0)]], device int* y [[buffer(1)]], constant int& R [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    int v = x[i] & 0x7fff, m = 40503 + (i & 7), acc = 0;
    for (int r = 0; r < R; r++) { int p = v * m + acc; acc = (p + (1 << 15)) >> 16; acc = min(acc, 2147483647); v ^= r; }
    y[i] = acc;
}
kernel void c32x64(device const int* x [[buffer(0)]], device int* y [[buffer(1)]], constant int& R [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    int v = x[i], m = 40503 + (i & 7); uint lo = 0; int hi = 0;
    for (int r = 0; r < R; r++) {
        uint plo = (uint)(v * m); int phi = mulhi(v, m);                 // exact 64-bit product as (hi, lo)
        uint s = plo + lo; phi += hi + (s < plo);                        // + acc
        uint t = s + (1u << 15); phi += (t < s);                         // + 2^15
        lo = (t >> 16) | ((uint)phi << 16); hi = phi >> 16;              // >> 16 (arithmetic)
        v ^= r;
    }
    y[i] = (int)lo;
}
"""


def main():
    lib = torch.mps.compile_shader(SRC)
    N = 500 * 1024 * 8
    x = torch.randint(-(1 << 20), 1 << 20, (N,), dtype=torch.int32, device="mps")
    y = torch.empty_like(x)
    for R in (1, 8, 32):
        out = {}
        for k in ("c64", "c32", "c32x64"):
            f = getattr(lib, k)
            Rt = torch.tensor([R], dtype=torch.int32, device="mps")
            for _ in range(3):
                f(x, y, Rt, threads=N, group_size=256)
            torch.mps.synchronize(); t0 = time.perf_counter()
            n = 30
            for _ in range(n):
                f(x, y, Rt, threads=N, group_size=256)
            torch.mps.synchronize(); out[k] = (time.perf_counter() - t0) / n * 1e3
        print(f"R {R:3d}: " + "  ".join(f"{k} {v:.3f} ms" for k, v in out.items()) + f"   long / int x{out['c64'] / out['c32']:.1f}", flush=True)


if __name__ == "__main__":
    main()
