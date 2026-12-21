"""specx task 1: cost of one verify step of the int-v3 engine vs rows per slot r and active slots (1 GPU).

Engine: engine_intv3.IntV3Engine on the v18wd_long int file (the 18-layer model of ilogs-gpu-v16.8-l18-s8k), ring_rows 256,
caches sized for 777 slots x (8192 + 2 + 32) positions. Realistic fill: 8 real held-out agent segments (specx.data, 8K
tokens each) are prefilled through the engine into slots 0-7 in 256-row calls, then every slot's KV is a copy of one of them.
Slot s sits at position p_s, uniform in [64, 8192 - 40] (a lockstep decode has slots spread over the segment).

Step (one CUDA graph per config, as engine_coder._graph_spec without the drafter and GpuRange bookkeeping):
  forward   eng.forward over slots x r rows (tiles of <= 16 rows per slot, positions p_s .. p_s + r - 1, qt = max(8, min(r, 16)):
            r <= 8 runs the decode attention path, r >= 16 the zip path (RECOMP), as the coder would)
  verify    head logits (int32, row max per tile) + bounds_fused of each row's draft token + decode_sel of one row per slot,
            in chunks of at most CH rows (whole slots per chunk; one logits buffer of CH x V: rows x V must stay < 2^31)
Times: median of 3 x 10 replays (CUDA events), ms per step, for forward, verify and the whole step graph.
Also: row invariance. For 8 slots, the hidden state and the decoded bounds of each row of an r-row chain (true tokens as
drafts) are compared bit for bit against r one-row steps run one after another, inside batches of other slots with other r.

Run: .venv/bin/python -P data/benchmarks/specx/verify_cost.py [out.json]   (sbatch slurm_scripts/il02_specx_cost.sbatch)
"""
import json, os, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ilogs.engine import intv2_coder as IC
from ilogs.engine import vllm_coder as vc  # noqa: E402
from ilogs.engine.intv3 import IntV3Engine  # noqa: E402
from ilogs.engine.qwen3 import tiles_for  # noqa: E402
from ilogs_research.specx import data as D  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/benchmarks/results/specx/verify_cost.json"
SLOTS = [int(x) for x in os.environ.get("SPECX_SLOTS", "256,512,776").split(",")]
RS = [int(x) for x in os.environ.get("SPECX_R", "1,2,4,8,16,32").split(",")]
S, RMAX, CH = 8192, 32, int(os.environ.get("SPECX_CH", 6144))
NSLOT = max(SLOTS)
dev = "cuda"


def main():
    cfg = json.load(open(os.path.join(D.MODEL, "config.json")))
    t0 = time.time()
    eng = IntV3Engine(D.INT, NSLOT + 1, S + 2 + RMAX, cfg, windows=None, ring_rows=256)
    IC.install_fused(vc)
    V = eng.V
    st = D.stream("agent")
    y, seg = st["y"], st["seg"]
    real = [y[seg == k] for k in range(8)]
    # prefill slots 0-7 with real segments (EOS start), 256 rows per call (ring caches hold W + 255 positions)
    eos = 151643
    for k, sg in enumerate(real):
        ids = torch.from_numpy(np.concatenate([[eos], sg[:S - 1]]).astype(np.int64)).to(dev)
        for a in range(0, len(ids), 256):
            n = min(256, len(ids) - a)
            rs, rp, tl_ = tiles_for([k], [a], [n], qt=16)
            eng.forward(ids[a:a + n], rs, rp, tl_, qt=16)
    for s in range(8, NSLOT + 1):
        for i in range(len(eng.kc)):
            eng.kc[i][s].copy_(eng.kc[i][s % 8]); eng.vc[i][s].copy_(eng.vc[i][s % 8])
    torch.cuda.synchronize()
    fill_s = time.time() - t0
    rng = np.random.default_rng(0)
    pos_all = rng.integers(64, S - 40, NSLOT)
    lgbuf = torch.empty(CH, V, dtype=torch.int32, device=dev)
    res = dict(doc=__doc__, int=D.INT, V=V, slots=SLOTS, r=RS, CH=CH, fill_s=round(fill_s, 1), gpu=torch.cuda.get_device_name(0),
               job=os.environ.get("SLURM_JOB_ID"), env={k: v for k, v in os.environ.items() if k.startswith("ILOGS_")}, rows=[])

    def build(ns, r, slot_ids=None, pos=None, toks=None):
        slot_ids = list(range(ns)) if slot_ids is None else slot_ids
        pos = pos_all[:ns] if pos is None else pos
        qt = max(8, min(r, 16))
        rs, rp, tl_ = tiles_for(slot_ids, [int(p) for p in pos], [r] * ns, qt=16)
        M = ns * r
        if toks is None:
            toks = torch.from_numpy(np.concatenate([real[s % 8][p:p + r] for s, p in zip(slot_ids, pos)]).astype(np.int64)).to(dev)
        dn = torch.cat([toks[1:], toks[:1]])  # row j's draft = the next row's token
        per = max(1, CH // r) * r
        chunks = [(a, min(M, a + per)) for a in range(0, M, per)]
        sel = [torch.arange(0, b - a, r, device=dev) for a, b in chunks]
        w = torch.full((ns,), 1 << 30, dtype=torch.int64, device=dev)
        pp = torch.from_numpy(rng.integers(0, 1 << 30, ns)).to(dev)
        out = dict(h=None, lo=torch.zeros(M, dtype=torch.int64, device=dev), hi=torch.zeros(M, dtype=torch.int64, device=dev))

        def fwd():
            out["h"] = eng.forward(toks, rs, rp, tl_, qt=qt)

        def ver():
            h = out["h"]; k = 0
            for (a, b), si in zip(chunks, sel):
                lg = eng.logits(h[a:b], out=lgbuf[:b - a])
                lo, hi = vc.bounds_rows_block(lg, dn[a:b])
                out["lo"][a:b] = lo; out["hi"][a:b] = hi
                n = si.numel()
                vc.decode_rows_sel(lg, si, w[k:k + n], pp[k:k + n]); k += n
        return fwd, ver, out

    def graph(fn):
        s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_):
            fn()
        torch.cuda.current_stream().wait_stream(s_)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        return g

    def timeit(g, n=10, reps=3):
        ts = []
        for _ in range(reps):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(n):
                g.replay()
            b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) / n)
        return float(np.median(ts))

    for ns in SLOTS:
        for r in RS:
            torch.cuda.empty_cache()
            try:
                fwd, ver, _ = build(ns, r)
                gf, gv = graph(fwd), graph(ver)
                both = lambda: (fwd(), ver())  # noqa: E731
                gb = graph(both)
                row = dict(slots=ns, r=r, rows=ns * r, fwd_ms=timeit(gf), ver_ms=timeit(gv), step_ms=timeit(gb))
                del gf, gv, gb
            except torch.OutOfMemoryError as e:
                row = dict(slots=ns, r=r, rows=ns * r, error=f"OOM {str(e)[:120]}")
            print(json.dumps(row), flush=True)
            res["rows"].append(row)

    # row invariance: chain of r rows (true tokens) in a mixed batch vs r one-row steps
    inv = []
    for r in (2, 4, 8, 16, 32):
        test = list(range(8))
        pos = [int(p) for p in pos_all[:8]]
        # batch: the 8 test slots with r-row chains + 248 other slots with other r (4 rows each)
        others = list(range(8, 256))
        sl = test + others
        ps = pos + [int(p) for p in pos_all[8:256]]
        toks = torch.from_numpy(np.concatenate([real[s % 8][p:p + (r if i < 8 else 4)] for i, (s, p) in enumerate(zip(sl, ps))]).astype(np.int64)).to(dev)
        counts = [r] * 8 + [4] * len(others)
        rs, rp, tl_ = tiles_for(sl, ps, counts, qt=16)
        h = eng.forward(toks, rs, rp, tl_, qt=max(8, min(r, 16)))
        hb = h[:8 * r].clone()
        lgb = eng.logits(hb, out=lgbuf[:8 * r]).clone()
        # one row at a time: step j decodes row j of every test slot, inside a batch of the other slots at 1 row
        hs, lgs = [], []
        for j in range(r):
            sl2 = test + others[:100]
            ps2 = [p + j for p in pos] + [int(p) for p in pos_all[8:108]]
            t2 = torch.from_numpy(np.array([real[s % 8][p] for s, p in zip(sl2, ps2)], np.int64)).to(dev)
            rs2, rp2, tl2 = tiles_for(sl2, ps2, [1] * len(sl2), qt=16)
            h2 = eng.forward(t2, rs2, rp2, tl2, qt=8)
            hs.append(h2[:8].clone()); lgs.append(eng.logits(h2[:8], out=lgbuf[:8]).clone())
        hseq = torch.stack(hs, 1).reshape(8 * r, -1)
        lseq = torch.stack(lgs, 1).reshape(8 * r, -1)
        inv.append(dict(r=r, h_equal=bool(torch.equal(hseq, hb)), logits_equal=bool(torch.equal(lseq, lgb)),
                        rows_differ=int((hseq != hb).any(1).sum())))
        print(json.dumps(inv[-1]), flush=True)
    res["invariance"] = inv
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
