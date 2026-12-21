"""v10 plan probe: can an integer model (ilogs-int-v1 style) run on H100 tensor cores and stay exact?

Integer-valued operands in fp16 / bf16 with fp32 accumulation: every product and every partial sum is an integer below
2^24 when sum_k |a_k b_k| <= 2^24, so tl.dot gives the exact integer in any tile or summation order (the argument of
xplat/gemm_exact_check.py for fp32 GEMMs, here for the MMA path the engine uses). Checks against int64 at the bound, for
several tile shapes and K orders, and times it against the fp32 cuBLAS GEMM (TF32 off) the xplat CUDA path uses today.

    python data/benchmarks/int_gemm_probe.py [--out results.json]
"""
import argparse, json, time
import torch, triton
import triton.language as tl


@triton.jit
def _gemm(A, B, C, M, N, K, sam, sbn, scm, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    npn = tl.cdiv(N, BN)
    rm = (pid // npn) * BM + tl.arange(0, BM)
    rn = (pid % npn) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptr = A + rm[:, None] * sam + rk[None, :]
    b_ptr = B + rn[None, :] * sbn + rk[:, None]
    mm, mn = rm < M, rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr, mask=mm[:, None], other=0.0)
        b = tl.load(b_ptr, mask=mn[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptr += BK
        b_ptr += BK
    tl.store(C + rm[:, None] * scm + rn[None, :], acc, mask=mm[:, None] & mn[None, :])


def gemm(a, w, BM, BN, BK, nw=8):
    M, K = a.shape
    N = w.shape[0]
    out = torch.empty(M, N, dtype=torch.float32, device=a.device)
    _gemm[(triton.cdiv(M, BM) * triton.cdiv(N, BN),)](a, w, out, M, N, K, a.stride(0), w.stride(0), out.stride(0),
                                                       BM=BM, BN=BN, BK=BK, num_warps=nw, num_stages=3)
    return out


def operands(M, N, K, amax, wmax, g, worst):
    """Integers with sum_k |a_k w_k| <= 2^24 for every (row, row) pair: ||a||_2, ||w||_2 <= 4096 (Cauchy-Schwarz)."""
    def rows(n, lim):
        x = torch.randn(n, K, generator=g, dtype=torch.float64)
        x = x / x.norm(dim=1, keepdim=True) * 4095.0
        x = torch.round(x).clamp(-lim, lim)
        x = x * (4096.0 / x.norm(dim=1, keepdim=True)).clamp(max=1.0)
        return torch.trunc(x).to(torch.int64)
    a, w = rows(M, amax), rows(N, wmax)
    if worst:  # aligned rows: |a . w| close to the bound
        w[: min(M, N)] = (a[: min(M, N)].sign() * a[: min(M, N)].abs().clamp(max=wmax))
    return a, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    g = torch.Generator().manual_seed(0)
    res = dict(gpu=torch.cuda.get_device_name(0), exact=[], speed=[])
    for dt, lim in ((torch.float16, 2048), (torch.bfloat16, 256)):
        for (M, N, K) in ((256, 4096, 1024), (21, 3072, 1024), (1024, 1024, 3072)):
            for worst in (False, True):
                ai, wi = operands(M, N, K, lim, lim, g, worst)
                ref = (ai.to(dev).double() @ wi.to(dev).double().T).to(torch.int64)  # exact: |.| < 2^53
                assert int((ai.abs().to(dev).double() @ wi.abs().to(dev).double().T).max()) <= 1 << 24
                af, wf = ai.to(dev).to(dt), wi.to(dev).to(dt)
                perm = torch.randperm(K, generator=g).to(dev)
                bad = {}
                for name, (BM, BN, BK) in dict(t128x128x64=(128, 128, 64), t64x64x32=(64, 64, 32), t16x128x64=(16, 128, 64), t32x256x128=(32, 256, 128)).items():
                    for order, (x, y) in dict(k=(af, wf), kperm=(af[:, perm].contiguous(), wf[:, perm].contiguous())).items():
                        try:
                            out = gemm(x, y, BM, BN, BK)
                            bad[f"{name}/{order}"] = int((out.to(torch.int64) != ref).sum())
                        except Exception as e:  # noqa: BLE001
                            bad[f"{name}/{order}"] = f"error: {str(e)[:80]}"
                res["exact"].append(dict(dtype=str(dt), M=M, N=N, K=K, worst=worst, max_abs=int(ref.abs().max()), outputs=M * N, mismatches=bad))
                print(res["exact"][-1], flush=True)
    # int8 x int8 -> int32 tl.dot: supported?
    try:
        ai, wi = (torch.randint(-127, 128, (256, 1024), generator=g).to(dev).to(torch.int8) for _ in range(2))
        gemm(ai, wi, 64, 64, 32)
        res["int8_dot"] = "compiled"
    except Exception as e:  # noqa: BLE001
        res["int8_dot"] = f"error: {type(e).__name__}: {str(e)[:160]}"
    print("int8 tl.dot:", res["int8_dot"], flush=True)
    # speed: integer fp16 MMA GEMM vs fp32 cuBLAS (TF32 off) vs bf16 torch matmul, decode and prefill sizes
    for (M, N, K) in ((64, 4096, 1024), (256, 4096, 1024), (256, 6144, 1024), (256, 1024, 3072), (16384, 4096, 1024)):
        ai, wi = operands(M, N, K, 2048, 2048, g, False)
        a16, w16 = ai.to(dev).half(), wi.to(dev).half()
        a32, w32 = a16.float(), w16.float()
        ab, wb = a32.bfloat16(), w32.bfloat16()
        fns = dict(int_fp16_mma=lambda: gemm(a16, w16, 128, 128, 64), fp32_cublas=lambda: a32 @ w32.T, bf16_cublas=lambda: ab @ wb.T)
        row = dict(M=M, N=N, K=K)
        for name, fn in fns.items():
            for _ in range(5):
                fn()
            torch.cuda.synchronize(); t = time.time(); n = 200 if M < 1000 else 20
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
            row[name + "_us"] = round((time.time() - t) / n * 1e6, 1)
        row["fp32_cublas_exact"] = int(((a32 @ w32.T).to(torch.int64) != (ai.to(dev).double() @ wi.to(dev).double().T).to(torch.int64)).sum())
        res["speed"].append(row)
        print(row, flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
