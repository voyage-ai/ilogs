"""ILOGS_GEMM_EPI kernels (report 01b, Table 0b row 12): _igemm_rq with RS1 and _igemm_gu_silu_b with EPI (per-column shifts,
int32 silu epilogue) against the engine's kernels at rowscale 1 / 0, bit for bit, then timed at the step's row counts.
Inputs: layer 1 of an int-v3 d_block file with (a) random int8 activations, (b) +-127 activations (largest |acc|), and
(c) synthetic multipliers m in [1, 2^24) and shifts in [-6, 30] (left shifts, int32 wraps of g and u, huge h clamped).
Also sweeps the EPI kernels' tiles. Writes data/benchmarks/results/v17_engine/gemm_epi_check.json.
Run: .venv/bin/python data/benchmarks/gemm_epi_check.py INT_FILE"""
import itertools, json, sys
from pathlib import Path
import torch, triton
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine import int_kernels as EI
from ilogs.engine import intv3 as E  # noqa: E402

m = E.IntV3Fast(sys.argv[1], 8, 64)
assert m.epi32, "int32 epilogue bounds not met"
torch.manual_seed(0)


def tm(f, n=30):
    for _ in range(3): f()
    torch.cuda.synchronize(); s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
    for _ in range(n): f()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / n


def rq(X, w, mq, sh, rs1, dt, cfg):
    M, K = X.shape; N = w.shape[0]
    y = torch.empty(M, N, dtype=dt, device="cuda")
    one, zero = torch.ones(M, dtype=torch.int32, device="cuda"), torch.zeros(M, dtype=torch.int32, device="cuda")
    BM, BN, BK, nw, ns = cfg
    EI._igemm_rq[(triton.cdiv(M, BM), triton.cdiv(N, BN))](X, w, one, zero, mq, sh, y, M, N, K, X.stride(0), w.stride(0), BM=BM, BN=BN,
                                                            BK=BK, RS1=rs1, num_warps=nw, num_stages=ns)
    return y


def gu(X, w, mq, sh, epi, cfg, ecap):
    M = X.shape[0]; nI = w.shape[0] // 2; NB = nI // 128
    d8 = torch.empty(M, nI, dtype=torch.int8, device="cuda"); de = torch.empty(M, NB, dtype=torch.int8, device="cuda")
    one, zero = torch.ones(M, dtype=torch.int32, device="cuda"), torch.zeros(M, dtype=torch.int32, device="cuda")
    BM, BK, nw, ns = cfg
    E._igemm_gu_silu_b[(triton.cdiv(M, BM), NB)](X, w, one, zero, mq, sh, m.sig32, d8, de, M, nI, X.shape[1], ecap, X.stride(0), w.stride(0), NB,
                                                 BM=BM, BK=BK, DB=128, EPI=epi, num_warps=nw, num_stages=ns)
    return d8, de


p = m.layers[1]
res = dict(checks={}, timing={})
ENG_RQ, ENG_GU = (128, 64, 128, 8, 4), (64, 128, 8, 3)
for M in (4038, 2019, 37, 16384):
    for kind in ("rand", "pm127", "synth"):
        for site in ("qkv", "o", "gu"):
            w, mq, sh = p[site + "8"]
            K = w.shape[1]
            X = torch.randint(-127, 128, (M, K), dtype=torch.int8, device="cuda")
            if kind != "rand":
                X = torch.where(torch.rand(M, K, device="cuda") < 0.5, -127, 127).to(torch.int8)
                if kind == "pm127":  # rows aligned with weight signs: |acc| near its maximum
                    X[: M // 2] = torch.where(w[: 1].to(torch.int16) >= 0, 127, -127).to(torch.int8).expand(M // 2, K)
            if kind == "synth":
                mq = torch.randint(1, 1 << 24, mq.shape, dtype=torch.int32, device="cuda")
                sh = torch.randint(-6, 31, sh.shape, dtype=torch.int32, device="cuda")
            if site == "gu":
                for ecap in (m.decap, 23, 0):
                    a, b = gu(X, w, mq, sh, 0, ENG_GU, ecap), gu(X, w, mq, sh, 1, ENG_GU, ecap)
                    ok = torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
                    res["checks"][f"{site}_{kind}_{M}_ecap{ecap}"] = ok
            else:
                for dt in (torch.int32, torch.int64):
                    ok = torch.equal(rq(X, w, mq, sh, 0, dt, ENG_RQ), rq(X, w, mq, sh, 1, dt, ENG_RQ))
                    res["checks"][f"{site}_{kind}_{M}_{str(dt)[-5:]}"] = ok
    print(M, "all exact so far:", all(res["checks"].values()), flush=True)
bad = [k for k, v in res["checks"].items() if not v]
print("FAILED", bad) if bad else print("all", len(res["checks"]), "checks exact")
res["all_exact"] = not bad

for M in (4038, 2019, 16384):
    T = {}
    X = torch.randint(-127, 128, (M, 2048), dtype=torch.int8, device="cuda")
    for site in ("qkv", "o"):
        w, mq, sh = p[site + "8"]; Xs = X[:, : w.shape[1]].contiguous()
        dt = torch.int64 if site == "o" else torch.int32
        T[site] = dict(old=tm(lambda: rq(Xs, w, mq, sh, 0, dt, ENG_RQ)), new=tm(lambda: rq(Xs, w, mq, sh, 1, dt, ENG_RQ)))
        sw = []
        for c in itertools.product((64, 128), (64, 128, 256), (64, 128), (4, 8), (3, 4)):
            try:
                sw.append((c, round(tm(lambda: rq(Xs, w, mq, sh, 1, dt, c)), 4)))
            except Exception:
                pass
        T[site]["new_best"] = sorted(sw, key=lambda z: z[1])[:4]
    w, mq, sh = p["gu8"]; Xs = X[:, :1024].contiguous()
    T["gu"] = dict(old=tm(lambda: gu(Xs, w, mq, sh, 0, ENG_GU, m.decap)), new=tm(lambda: gu(Xs, w, mq, sh, 1, ENG_GU, m.decap)))
    sw = []
    for c in itertools.product((32, 64, 128), (64, 128, 256), (4, 8), (2, 3, 4)):
        try:
            sw.append((c, round(tm(lambda: gu(Xs, w, mq, sh, 1, c, m.decap)), 4)))
        except Exception:
            pass
    T["gu"]["new_best"] = sorted(sw, key=lambda z: z[1])[:4]
    res["timing"][M] = T
    print(M, json.dumps(T), flush=True)
out = ROOT / "data/benchmarks/results/v17_engine"
json.dump(res, open(out / "gemm_epi_check.json", "w"), indent=1)
