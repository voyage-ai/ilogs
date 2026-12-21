"""Zip A/B in one process: compress_many of one bench set at S, alternating XPLAT_ZIP_HX=1/0, 3 rounds, plus the
time of the forward and of the bounds of one batch for each mode. ILOGS_INT_MODEL=... python xplat/probes/zab.py SET S"""
import os, sys, time, torch
sys.path.insert(0, "xplat"); sys.path.insert(0, "data/benchmarks")
import xzip, datasets as D
from intmodel import IntModel
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
s, S = sys.argv[1], int(sys.argv[2])
datas = list(D.texts(s).values())
datas = [d if isinstance(d, bytes) else d.encode() for d in datas]
xzip.compress_many(datas, m, S)
for r in range(3):
    for v in ("1", "0"):
        os.environ["XPLAT_ZIP_HX"] = v
        torch.mps.synchronize(); t0 = time.time()
        b = xzip.compress_many(datas, m, S)
        torch.mps.synchronize()
        print(f"{s} S={S} HX={v}: zip {time.time() - t0:.3f} s", flush=True)
# one batch: forward vs bounds
tk = xzip.tokenizer()
ids = [x for d in datas for x in tk.encode(d.decode(), add_special_tokens=False).ids]
segs = xzip.segments(ids, S)[:64]
T = max(len(x) for x in segs)
ctx = torch.full((len(segs), T), xzip.START, dtype=torch.int64)
for i, x in enumerate(segs): ctx[i, 1:len(x)] = torch.tensor(x[:-1])
for _ in range(2):
    torch.mps.synchronize(); t0 = time.time()
    hx = m.forward(ctx.to(m.dev), m.new_cache(len(segs), T), head=True); torch.mps.synchronize(); t1 = time.time()
    xzip._bounds_hx(m, segs, ctx, T); torch.mps.synchronize(); t2 = time.time()
    xzip._bounds_rows(m, segs, ctx); torch.mps.synchronize(); t3 = time.time()
    m.prefill(ctx.to(m.dev)); torch.mps.synchronize(); t4 = time.time()
    print(f"batch {len(segs)}x{T}: forward(head) {t1 - t0:.3f}  _bounds_hx(incl fwd) {t2 - t1:.3f}  "
          f"_bounds_rows(incl prefill) {t3 - t2:.3f}  prefill {t4 - t3:.3f} s", flush=True)
