"""Can the M5's GPU neural accelerators (Metal 4 MetalPerformancePrimitives matmul2d) run the int model's GEMMs exactly,
and how fast against the fp16 tile kernels (mps_kernels gemm_hs_*)? Shapes of one decode step: M rows (~500 at B = 384
with drafts), qkv N 4096 K 1024, o 1024 x 2048, gu 6144 x 1024, down 1024 x 3072.

Kernels: C[c, m, n] = sum over chunk c (KC terms) of A[m, k] * W[n, k] as fp32 (the engine's partial layout).
  mpp_h: half x half -> float (relaxed_precision false); every partial is an integer < 2^24 when |A|, |W| <= 127 and KC <= 1024,
         so it is exact iff the accelerator accumulates in true fp32.
  mpp_i8: int8 x int8 -> int32 (exact by construction), stored as fp32 (exact: < 2^24 per chunk).
Checked bit-exact against a float64 CPU reference; timed against gemm_hs_64x32s1 (the engine's kernel for B > 256)."""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mps_kernels as MK  # noqa: E402

TM, TN = int(os.environ.get("MPP_TM", 64)), int(os.environ.get("MPP_TN", 32))
SG = int(os.environ.get("MPP_SG", 4))
SRC = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

template <typename T, typename ACC, typename TW = T>
inline void mm_chunk(device const T* A, device const TW* W, device float* C, constant int* p, uint3 tg) {
    const int M = p[0], N = p[1], K = p[2], KC = p[3];
    const int m0 = tg.y * TM_, n0 = tg.x * TN_, c = tg.z, k0 = c * KC;
    const int kc = min(KC, K - k0);
    // A [M, K] row-major: extents (K, M), strides (1, K); W [N, K]: extents (K, N) as the transposed right operand
    tensor<device T, dextents<int32_t, 2>, tensor_inline> tA((device T*)A + (long)m0 * K + k0, dextents<int32_t, 2>(kc, min(TM_, M - m0)),
                                                           array<int32_t, 2>{1, K});
    tensor<device TW, dextents<int32_t, 2>, tensor_inline> tW((device TW*)W + (long)n0 * K + k0, dextents<int32_t, 2>(kc, min(TN_, N - n0)),
                                                           array<int32_t, 2>{1, K});
    constexpr auto d = matmul2d_descriptor(TM_, TN_, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<d, execution_simdgroups<SG_>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), ACC>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0;
    op.run(tA, tW, cT);
    device float* Cc = C + (long)c * M * N;
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto ix = cT.get_multidimensional_index(i);     // (n, m) in the tile
            int n = n0 + ix[0], m = m0 + ix[1];
            if (m < M && n < N) Cc[(long)m * N + n] = float(cT[i]);
        }
    }
}
kernel void mpp_h(device const half* A, device const half* W, device float* C, constant int* p,
                  uint3 tg [[threadgroup_position_in_grid]]) { mm_chunk<half, float>(A, W, C, p, tg); }
kernel void mpp_hi8(device const half* A, device const int8_t* W, device float* C, constant int* p,
                    uint3 tg [[threadgroup_position_in_grid]]) { mm_chunk<half, float, int8_t>(A, W, C, p, tg); }
kernel void mpp_i8(device const int8_t* A, device const int8_t* W, device float* C, constant int* p,
                   uint3 tg [[threadgroup_position_in_grid]]) { mm_chunk<int8_t, int>(A, W, C, p, tg); }
""".replace("TM_", str(TM)).replace("TN_", str(TN)).replace("SG_", str(SG))


def main():
    dev = "mps"
    try:
        lib = torch.mps.compile_shader(SRC)
    except Exception as ex:
        print("MPP_COMPILE_FAIL", str(ex)[:3000]); return
    LT = MK.lib_t()
    g = torch.Generator().manual_seed(0)
    rows = [int(x) for x in os.environ.get("MPP_M", "490,1280").split(",")]
    shapes = [("qkv", 4096, 1024), ("o", 1024, 2048), ("gu", 6144, 1024), ("down", 1024, 3072)]
    allok = True
    for M in rows:
        for name, N, K in shapes:
            A8 = torch.randint(-127, 128, (M, K), generator=g, dtype=torch.int8)
            W8 = torch.randint(-127, 128, (N, K), generator=g, dtype=torch.int8)
            A8[0] = 127; W8[0] = 127; A8[1] = -127                      # worst-case chunk sums (1024 x 127^2)
            KC = 1024
            kc = -(-K // KC)
            ref = np.stack([A8[:, c * KC:(c + 1) * KC].double().numpy() @ W8[:, c * KC:(c + 1) * KC].double().numpy().T for c in range(kc)])
            a8, w8 = A8.to(dev), W8.to(dev)
            a16, w16 = A8.to(torch.float16).to(dev), W8.to(torch.float16).to(dev)
            p = torch.tensor([M, N, K, KC], dtype=torch.int32, device=dev)
            out = {}
            grid = [-(-N // TN) * 32 * SG, -(-M // TM), kc]
            for kn, f, a, w in (("mpp_h", lib.mpp_h, a16, w16), ("mpp_hi8", lib.mpp_hi8, a16, w8), ("mpp_i8", lib.mpp_i8, a8, w8)):
                C = torch.zeros((kc, M, N), dtype=torch.float32, device=dev)
                f(a, w, C, p, threads=grid, group_size=[32 * SG, 1, 1])
                torch.mps.synchronize()
                ok = np.array_equal(C.cpu().double().numpy(), ref)
                allok &= ok
                n = 50
                torch.mps.synchronize(); t0 = time.perf_counter()
                for _ in range(n):
                    f(a, w, C, p, threads=grid, group_size=[32 * SG, 1, 1])
                torch.mps.synchronize(); out[kn] = ((time.perf_counter() - t0) / n * 1e3, ok)
            C = torch.zeros((kc, M, N), dtype=torch.float32, device=dev)
            Kc = 1024 if K >= 1024 else K
            fe = LT.gemm_hs_64x32s1 if M > 256 else LT.gemm_hs_64x32s2
            sg = 1 if M > 256 else 2
            ge = [N // 32 * 32 * sg, (M + 63) // 64, kc]
            fe(a16, w16, C, M, N, K, Kc, threads=ge, group_size=[32 * sg, 1, 1]); torch.mps.synchronize()
            oke = np.array_equal(C.cpu().double().numpy(), ref)
            n = 50
            torch.mps.synchronize(); t0 = time.perf_counter()
            for _ in range(n):
                fe(a16, w16, C, M, N, K, Kc, threads=ge, group_size=[32 * sg, 1, 1])
            torch.mps.synchronize(); te = (time.perf_counter() - t0) / n * 1e3
            fl = 2 * M * N * K
            print(f"M {M:5d} {name:5s} N {N} K {K}: engine {te:.3f} ms ({fl / te / 1e9:.1f} TOPS, exact {oke})  "
                  + "  ".join(f"{k} {t:.3f} ms ({fl / t / 1e9:.1f} TOPS, exact {ok}, x{te / t:.2f})" for k, (t, ok) in out.items()), flush=True)
    print("MPP_ALL_EXACT" if allok else "MPP_NOT_EXACT", f"TM {TM} TN {TN} SG {SG}")


if __name__ == "__main__":
    main()
