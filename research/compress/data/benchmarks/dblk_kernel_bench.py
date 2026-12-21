"""Block-scaled d (meta d_block) kernels vs the unfused MLP (gu GEMM + _silureq3 + down GEMM): time per call at unzip
(776 slots x 4 rows) and zip (16,384 rows) sizes, over tile configs, on one layer of an int-v3 file with d_block. Checks that
every config gives the same int32 output as the first. Writes data/benchmarks/results/v17_engine/dblk_kernel_bench.json.
Run: .venv/bin/python data/benchmarks/dblk_kernel_bench.py INT_FILE"""
import itertools, json, sys
from pathlib import Path
import torch, triton
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine import intv3 as E  # noqa: E402

m = E.IntV3Fast(sys.argv[1], 8, 64)
p = m.layers[1]
w, mq, sh = p["gu8"]; wd, md, shd = p["down8"]
nI = w.shape[0] // 2; NB = nI // 128; N = wd.shape[0]


def tm(f, n=20):
    for _ in range(3): f()
    torch.cuda.synchronize(); s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
    for _ in range(n): f()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / n


res = {}
for M in (3104, 16384):
    x8 = torch.randint(-60, 60, (M, 1024), dtype=torch.int8, device="cuda")
    rs = torch.randint(1, 3, (M,), dtype=torch.int32, device="cuda"); rs0 = torch.zeros(M, dtype=torch.int32, device="cuda")
    o1, o0 = torch.ones(M, dtype=torch.int32, device="cuda"), torch.zeros(M, dtype=torch.int32, device="cuda")
    d8u = torch.empty(M, nI, dtype=torch.int8, device="cuda")
    cfg = m.gcfg if M < 512 else m.gcfg_big

    def unfused():
        gu = E.igemm_rq(x8, w, rs, rs0, mq, sh, cfg=cfg)
        E._silureq3[(M,)](gu, m.sig32, d8u, o1, o0, p["sd"], N=nI, BLOCK=triton.next_power_of_2(nI), STATIC=False)
        return E.igemm_rq(d8u, wd, o1, o0, md, shd, cfg=cfg)
    r = dict(unfused_ms=tm(unfused))
    d8 = torch.empty(M, nI, dtype=torch.int8, device="cuda"); de = torch.empty(M, NB, dtype=torch.int8, device="cuda")
    gu_t, ref = [], None
    for BM, BK, nw, ns in itertools.product((32, 64, 128), (64, 128), (4, 8), (2, 3, 4)):
        f = lambda: E._igemm_gu_silu_b[(triton.cdiv(M, BM), NB)](x8, w, rs, rs0, mq, sh, m.sig32, d8, de, M, nI, 1024, 20, x8.stride(0), w.stride(0), NB, BM=BM, BK=BK, DB=128, num_warps=nw, num_stages=ns)  # noqa: E731
        try:
            t = tm(f)
        except Exception as ex:  # shared memory etc.
            gu_t.append((BM, BK, nw, ns, None, str(ex)[:60])); continue
        o = (d8.clone(), de.clone())
        same = ref is None or (torch.equal(o[0], ref[0]) and torch.equal(o[1], ref[1]))
        ref = ref or o
        gu_t.append((BM, BK, nw, ns, round(t, 4), same))
    gu_t.sort(key=lambda z: z[4] if z[4] is not None else 1e9)
    d8.copy_(ref[0]); de.copy_(ref[1])
    dn_t, refd = [], None
    y = torch.empty(M, N, dtype=torch.int32, device="cuda")
    for BM, BN, nw, ns in itertools.product((32, 64, 128), (64, 128, 256), (4, 8), (2, 3, 4)):
        f = lambda: E._igemm_down_b[(triton.cdiv(M, BM), triton.cdiv(N, BN))](d8, de, wd, md, shd, y, M, N, nI, NB, d8.stride(0), wd.stride(0), BM=BM, BN=BN, DB=128, num_warps=nw, num_stages=ns)  # noqa: E731
        try:
            t = tm(f)
        except Exception as ex:
            dn_t.append((BM, BN, nw, ns, None, str(ex)[:60])); continue
        same = refd is None or torch.equal(y, refd)
        refd = refd if refd is not None else y.clone()
        dn_t.append((BM, BN, nw, ns, round(t, 4), same))
    dn_t.sort(key=lambda z: z[4] if z[4] is not None else 1e9)
    r.update(gu_best=gu_t[:6], down_best=dn_t[:6], fused_best_ms=gu_t[0][4] + dn_t[0][4], all_same=all(z[5] is True for z in gu_t + dn_t if z[4] is not None))
    res[M] = r
    print(M, json.dumps(r), flush=True)
out = ROOT / "data/benchmarks/results/v17_engine"; out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / "dblk_kernel_bench.json", "w"), indent=1)
