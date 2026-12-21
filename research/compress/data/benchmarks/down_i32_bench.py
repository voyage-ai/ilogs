"""ILOGS_DOWN_I32 microbench (Fable follow-up, 2026-12-12): _igemm_down_b on REAL inputs (D8 / exponents / weights of the 14 layers,
captured from a v19.9 zip of 4 MB of rate_pairlogs and 4 MB of rate_enwik8 docs at 16,384 rows per call), at 16,384 rows (zip) and
on the first 3,200 rows (unzip step size), with the engine's tile configs: base (int64 block sum), F64 (float64 block sum) and I32
(int32 block sum on tiles that pass the bound, ilogs.engine.intv3.DOWN_I32), plus a small tile sweep for I32. Every arm must give
the base's int64 output (torch.equal). Also the fraction of 64-column tiles that pass the I32 bound. Times: CUDA events, mean of 50.
Writes data/benchmarks/results/fk/down_i32_bench.json. Run: .venv/bin/python data/benchmarks/down_i32_bench.py"""
import json, os, sys
from pathlib import Path
import torch, triton
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("AB_CODE", str(ROOT))); sys.path.insert(1, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine import intv3 as E  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

OUT = ROOT / "data/benchmarks/results/fk" / ("down_pair_bench.json" if os.environ.get("PAIR_SWEEP") else "down_i32_bench.json")
V = versions.VERSIONS["ilogs-gpu-v19.9"]
CAP = {}  # set -> list of (d8, de, wd, md, shd, M, N, K, NB) per layer
_real = E._igemm_down_b
cur = [None, 0]


class Cap:
    def __getitem__(self, grid):
        def f(d8, de, wd, md, shd, y, M, N, K, NB, *a, **kw):
            lst = CAP.setdefault(cur[0], [])
            if M == 16384 and len(lst) < 14:
                lst.append((d8[:M].clone(), de[:M].clone(), wd, md, shd, M, N, K, NB))
            return _real[grid](d8, de, wd, md, shd, y, M, N, K, NB, *a, **kw)
        return f


c = EngineCoder(V["model"], **V["coder"])
E._igemm_down_b = Cap()
for s in ("rate_pairlogs", "rate_enwik8"):
    cur[0] = s
    x = [d.decode("utf-8", "replace") for d in G.docs(s, 4 << 20)]
    c.compress_many(x)
    print(s, len(CAP.get(s, [])), "layers captured", flush=True)
E._igemm_down_b = _real


def tm(f, n=50):
    for _ in range(3): f()
    torch.cuda.synchronize(); a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record()
    for _ in range(n): f()
    b.record(); torch.cuda.synchronize(); return a.elapsed_time(b) / n


res = dict(job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"), sets={})
for s, lst in CAP.items():
    rows = []
    for li, (d8, de, wd, md, shd, M0, N, K, NB) in enumerate(lst):
        l1 = wd.to(torch.int64).abs().view(N, NB, 128).sum(-1)
        bj = (127 * l1.view(N // 64, 64, -1).amax(1)).contiguous()
        for M in (M0, 3200):
            a8, e8 = d8[:M].contiguous(), de[:M].contiguous()
            # tile pass fraction (rows of BM = 64 / 128 and the 64-column tiles)
            et = e8.to(torch.int64); mr = et.amin(1, keepdim=True)
            sr = (bj[None, :, :] << (et - mr)[:, None, :]).sum(-1)  # [M, N / 64]
            BMd, BNd, nsd = (64, 64, 3) if M < 8192 else (128, 64, 4)
            okt = (sr < 2 ** 31).view(-1, BMd, N // 64).all(1) if M % BMd == 0 else None
            def run(BM, BN, nw, ns, **kw):
                y = torch.empty(M, N, dtype=torch.int64, device="cuda")
                f = lambda: _real[(triton.cdiv(M, BM), triton.cdiv(N, BN))](a8, e8, wd, md, shd, y, M, N, K, NB, a8.stride(0), wd.stride(0),
                                                                           BM=BM, BN=BN, DB=128, num_warps=nw, num_stages=ns, **kw)  # noqa: E731
                f(); torch.cuda.synchronize()
                return y.clone(), tm(f)
            ref, t0 = run(BMd, BNd, 4, nsd)
            r = dict(layer=li, M=M, NB=NB, row_pass=round(float((sr < 2 ** 31).float().mean()), 4),
                     tile_pass=round(float(okt.float().mean()), 4) if okt is not None else None, base_ms=round(t0, 4))
            arms = {"f64": dict(F64=1), "i32": dict(I32=1, BJ=bj, NBP=triton.next_power_of_2(NB))}
            for nm, kw in arms.items():
                y, t = run(BMd, BNd, 4, nsd, **kw)
                r[nm] = dict(ms=round(t, 4), same=bool(torch.equal(y, ref)))
            sweep = [(BM, nw, ns, dict(I32=1, BJ=bj, NBP=triton.next_power_of_2(NB)), "i32") for BM, nw, ns in ((64, 4, 3), (64, 4, 4), (128, 4, 3), (128, 8, 3), (128, 8, 4), (32, 4, 3))]
            if os.environ.get("PAIR_SWEEP"):  # two blocks per iteration (PAIR), F64 tiles
                sweep = [(BM, nw, ns, dict(PAIR=1), "pair") for BM, nw, ns in ((BMd, 4, nsd), (64, 4, 3), (128, 4, 3), (128, 4, 4), (128, 8, 3))]
                sweep += [(BM, nw, ns, dict(F64=1), "f64") for BM, nw, ns in ((32, 4, 3), (64, 4, 4), (128, 4, 3), (64, 8, 3))]
            for BM, nw, ns, kw_, nm_ in sweep:
                y, t = run(BM, 64, nw, ns, **kw_)
                r[f"{nm_}_{BM}_{nw}_{ns}"] = dict(ms=round(t, 4), same=bool(torch.equal(y, ref)))
            print(s, json.dumps(r), flush=True); rows.append(r)
    res["sets"][s] = rows
for s, rows in res["sets"].items():
    for M in sorted({r["M"] for r in rows}):
        rr = [r for r in rows if r["M"] == M]
        b = sum(r["base_ms"] for r in rr)
        line = {k: round(sum(r[k]["ms"] for r in rr), 3) for k in rr[0] if isinstance(rr[0][k], dict)}
        print(s, M, "sum base", round(b, 3), line, "all same", all(v["same"] for r in rr for v in r.values() if isinstance(v, dict)))
OUT.write_text(json.dumps(res, indent=1) + "\n")
