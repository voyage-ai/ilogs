"""Why v8 zips long segments slower than vLLM, and whether larger attention tiles keep each row's bits (report 01b Sec. 10).

A) ilogs.engine.qwen3._attn with tiles of QT = 8 (v8), 16, 32, 64 query positions (x G = 2 query heads per KV head) on the same
   random FP8 cache and queries, one 8,192-token segment per slot: rows that differ from QT = 8 bit for bit, and kernel time
   (CUDA events, median of 10) for one layer.
B) The whole zip forward of ilogs-lm-0.02 (v8 settings: FP8 KV, fused, split GEMMs) on the same number of rows cut into
   segments of 2,048 or 8,192 tokens: GPU time per kernel group (torch profiler).
Writes data/benchmarks/results/v9_zip/zip_attn_check.json.
    python data/benchmarks/zip_attn_check.py [--model /data20/chandan.singh/models/ilogs-lm-0.02]
"""
import argparse, json, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def tiles(slots, n, qt, dev="cuda"):
    """Tiles of qt positions over segments of n rows starting at position 0 (rows of slot j follow slot j-1)."""
    ts, tr, tn, tp = [], [], [], []
    for j, s in enumerate(slots):
        for a in range(0, n, qt):
            ts.append(s); tr.append(j * n + a); tn.append(min(qt, n - a)); tp.append(a)
    return torch.tensor([ts, tr, tn, tp], dtype=torch.int32, device=dev)


def timed(fn, n=10):
    fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return sorted(ts)[n // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data20/chandan.singh/models/ilogs-lm-0.02")
    ap.add_argument("--n", type=int, default=8192)
    ap.add_argument("--segs", type=int, default=8)
    a = ap.parse_args()
    from ilogs.engine import qwen3 as E
    res = dict(model=Path(a.model).name, n=a.n, segs=a.segs, attn=[], zip=[])
    eng = E.Qwen3Engine(a.model, slots=a.segs + 1, max_len=a.n + 16, kv_dtype=torch.float8_e4m3fn, fuse=True, split_gemm=True)
    g = torch.Generator(device="cuda").manual_seed(0)
    kc, vc = eng.kc[0], eng.vc[0]
    kc.copy_((torch.randn(kc.shape, device="cuda", generator=g) * 2).to(kc.dtype))
    vc.copy_(torch.randn(vc.shape, device="cuda", generator=g).to(vc.dtype))
    M = a.segs * a.n
    q = (torch.randn(M, eng.NH, eng.D, device="cuda", generator=g) * 2).to(torch.bfloat16)
    ref = None
    for qt in (8, 16, 32, 64):
        t = tiles(list(range(a.segs)), a.n, qt)
        ao = torch.empty(M, eng.NH * eng.D, dtype=torch.bfloat16, device="cuda")

        def run():
            E._attn[(t.shape[1], eng.NKV)](q, kc, vc, ao, t[0], t[1], t[2], t[3], eng.scale, q.stride(0), q.stride(1),
                                           kc.stride(0), kc.stride(1), kc.stride(2), ao.stride(0), eng.D, G=eng.G, QT=qt,
                                           D=eng.D, BN=E.BN_ATT, num_warps=4 if qt <= 16 else 8)
        try:
            ms = timed(run)
        except Exception as e:  # noqa: BLE001
            res["attn"].append(dict(qt=qt, error=str(e)[:300])); print(res["attn"][-1], flush=True); continue
        run(); torch.cuda.synchronize()
        if ref is None:
            ref = ao.clone()
        rows = int((ao.view(M, -1) != ref.view(M, -1)).any(1).sum())
        res["attn"].append(dict(qt=qt, ms_one_layer=round(ms, 3), rows_differing=rows, rows=M))
        print(res["attn"][-1], flush=True)
    del eng; torch.cuda.empty_cache()
    from torch.profiler import profile, ProfilerActivity
    for n in (2048, 8192):
        B = M // n
        e2 = E.Qwen3Engine(a.model, slots=B + 1, max_len=n + 16, kv_dtype=torch.float8_e4m3fn, fuse=True, split_gemm=True)
        toks = torch.randint(0, 30000, (M,), device="cuda", generator=g)
        rs, rp, tl_ = E.tiles_for(list(range(B)), [0] * B, [n] * B)

        def fwd():
            for c in range(0, M, 16384):  # zip_rows = 16,384 rows per call, as EngineCoder
                sl = slice(c, c + 16384)
                cnt = [min(n, 16384)] * (16384 // n) if n <= 16384 else None
                h = e2.forward(toks[sl], rs[sl], rp[sl], E.tiles_for([s for s in range(c // n, (c + 16384) // n)], [0] * (16384 // n), cnt)[2]) if n <= 16384 else None
                for d in range(0, 16384, 2048):
                    e2.logits(h[d:d + 2048])
        ms = timed(fwd, 3)
        with profile(activities=[ProfilerActivity.CUDA]) as pr:
            fwd(); torch.cuda.synchronize()
        k = {}
        for ev in pr.key_averages():
            tt = getattr(ev, "device_time_total", 0) or 0
            if tt:
                k[ev.key[:40]] = round(tt / 1000, 3)
        res["zip"].append(dict(segment=n, rows=M, ms=round(ms, 2), kernels_ms=dict(sorted(k.items(), key=lambda x: -x[1])[:12])))
        print(res["zip"][-1], flush=True)
        del e2; torch.cuda.empty_cache()
    out = ROOT / "data/benchmarks/results/v9_zip"; out.mkdir(parents=True, exist_ok=True)
    (out / "zip_attn_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
