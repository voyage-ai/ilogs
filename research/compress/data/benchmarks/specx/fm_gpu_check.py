"""FM-index drafter on the GPU (research/compress/ilogs_research/specx/fm_gpu.py): parity with the numba reference (fm_index.ext / top) and throughput.
Rows = 1536 slots at random eval positions (rate_pairlogs 4K stream); each row's interval is set by extending the root by the
K tokens before its position (GPU _fmext), then the 7-deep greedy chain (_fmchain). Throughput counted as interval
extensions/s (one extension = 2 wavelet-matrix maps = 2L rank ops), and chain rows/s. Writes results/ngram_index/fm_gpu_<fm>.json.
Run on 1 GPU: .venv/bin/python -P data/benchmarks/specx/fm_gpu_check.py <fm name>"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ilogs_research.specx import fm_index as FM, fm_gpu as FG, ngram_index as NI, sim, data as SD  # noqa: E402

name = sys.argv[1]
meta, A = FM.load(NI.OUT / name)
dec = A["dec"]; code = np.zeros(151670, np.int64); code[dec[1:]] = np.arange(1, len(dec))
st = SD.stream("pairlogs", S=4096)
tok, holes, nexth, offs = sim.prep(st["y"], st["seg"])
enc = code[np.minimum(tok, 151669)]
G = FG.FmGpu(NI.OUT / name)
rng = np.random.default_rng(0)
out = dict(index=meta, gpu=torch.cuda.get_device_name(), runs=[])
for K in (2, 4, 8, 16, 32):
    R = 1536
    pos = rng.integers(64, len(tok), R)
    ctx = np.stack([enc[p - K:p] for p in pos]).astype(np.int64); ctx[ctx <= 0] = 1
    T = torch.from_numpy(ctx).cuda()
    b = torch.zeros(R, dtype=torch.int64, device="cuda"); e = torch.full((R,), meta["n"], dtype=torch.int64, device="cuda")
    G.extend(b, e, T)
    ch, chn, cht = G.chain(b.clone(), e.clone())
    # parity on 64 rows
    bad = 0
    for r in range(64):
        bb, ee = 0, meta["n"]
        for c in ctx[r]:
            if ee > bb:
                bb, ee = FM.ext(A["wm_w"], A["wm_c"], A["wm_z"], meta["levels"], A["C"], A["start"], bb, ee, c)
        bad += (max(ee - bb, 0) != max(int(e[r] - b[r]), 0))
        if ee > bb:
            c, k = FM.top(A["wm_w"], A["wm_c"], A["wm_z"], meta["levels"], bb, ee)
            bad += (c != int(ch[r, 0])) or (k != int(chn[r, 0]))
    torch.cuda.synchronize()
    b0, e0 = b.clone(), e.clone()
    one = T[:, -1:].contiguous()
    for _ in range(3):
        G.chain(b0, e0); G.extend(b.clone(), e.clone(), one)
    torch.cuda.synchronize()
    n_it = 50
    t0 = time.time()
    for _ in range(n_it):
        G.chain(b0, e0)
    torch.cuda.synchronize(); tch = (time.time() - t0) / n_it
    bx, ex = b.clone(), e.clone()
    t0 = time.time()
    for _ in range(n_it):
        G.extend(bx, ex, one)
    torch.cuda.synchronize(); tex = (time.time() - t0) / n_it
    live = int((e > b).sum())
    out["runs"].append(dict(K=K, rows=R, live_rows=live, parity_mismatch=int(bad), chain7_us=round(tch * 1e6, 1),
                            chain_extensions_per_s=round(R * 7 / tch), extend1_us=round(tex * 1e6, 1), extensions_per_s=round(R / tex)))
    print(out["runs"][-1], flush=True)
res = ROOT / "data/benchmarks/results/ngram_index"
json.dump(out, open(res / f"fm_gpu_{name}.json", "w"), indent=1)
