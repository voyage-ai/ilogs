"""c3 router oracle, step 1 (report 01c Sec. 2.2): per-segment, per-position bits of the same held-out 4,096-token residual
segments under the v17.6 pair model, unhealed cheaper variants of it, and smaller literal models. One GPU, float QAT forward.

Segments: pair_eval.stream_of (enwik8 / pairlogs: specx/streams/<set>_32_4096.npz; agent: heldout_agent built as splice_damage
at S = 4,096), full-length segments only, NSEG evenly spaced over each stream. The first half (stream order) is TEST, the second
half TRAIN (router fit). Every model sees the same original text per segment:
  pair models   the segment packed with the model's 4,096-pair dictionary (pair_eval --mode tok: canonical rule, pairs never cross a
                segment), bits = -log2 q(event) over V + N rows (PP.event_bits); markers are inputs only
  literal       the raw segment, bits = -log2 q(token) over the tied head
Configs: pair (= ilogs-gpu-v17.6-s4k's model), pair_w256 / pair_w128 / pair_w64 (every window capped, no heal), pair_d1 / pair_d2
(the 1 / 2 stored layers whose single removal costs the fewest bits on 12 TRAIN segments per set, no heal), v26s10 (v17.5f's
literal model, same architecture), v21l12 (12 layers), w768f (768-wide 18-layer student probe).
Writes OUT/<config>/<set>.npz: bits float32 [nseg, 4096] (nan at markers / padding), rows [nseg] (coded positions incl. markers),
seg index; OUT/segments_<set>.npz: token ids of every chosen segment. Skips existing files.
Run (1 GPU): .venv/bin/python -P data/benchmarks/c3/route_score.py [--nseg 256] [--configs ...]"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).absolute().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from ilogs_research.finetune import qwen3 as Q, pairs as PP  # noqa: E402
from ilogs_research.finetune.splice import MARKER  # noqa: E402
import pair_eval  # noqa: E402

OUT = Path("/data20/chandan.singh/runs/c3/route")
RUNS = "/data20/chandan.singh/runs/lp03_ft/"
PAIR = RUNS + "pair_v26p4096/merged"
LIT = dict(v26s10=RUNS + "v26s10_heal/merged", v21l12=RUNS + "v21l12_heal/merged", w768f=RUNS + "w768f_probe/merged")
SETS = ("pairlogs", "enwik8", "agent")
S = 4096


def load(model_dir, cap=0, drop=()):
    from ilogs_research.finetune.kernels import WINDOW
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    spec = ",".join(f"{k}={v}" for k, v in cfg.get("ilogs_qat", {}).items())
    m = Q.load(model_dir, 0, 0, torch.device("cuda"), attn="fa4")
    if "e=" in spec:
        Q.embed_qat(m, dict(x.split("=") for x in spec.split(","))["e"])
    if cap:
        Q.set_layer_windows(m, {i: min(L.win or WINDOW, cap) if L.window else cap for i, L in enumerate(m.layers)})
    if drop:
        m.layers = nn.ModuleList([L for i, L in enumerate(m.layers) if i not in drop])
    Q.set_qat(spec or None)
    Q.MAX_UNIT = 8193 * 2
    pm = cfg.get("ilogs_pairs")
    return m, (PP.PairDict(pm["path"]) if pm else None)


def score(m, pd, segs, eos):
    bits = np.full((len(segs), S), np.nan, np.float32)
    rows = np.zeros(len(segs), np.int64)
    for k, t in enumerate(segs):
        e = pd.pack(t)[0] if pd is not None else t
        n = len(e)
        T = -(-(n + 1) // 128) * 128
        ids = np.full(T, eos, np.int64); ids[1:n + 1] = e
        lab = np.full(T, -100, np.int64); lab[:n] = np.where(e == MARKER, -100, e)
        pos = np.arange(T, dtype=np.int64); doc = np.zeros(T, np.int32); doc[n + 1:] = 1
        ids_t, pos_t, doc_t, lab_t = (torch.from_numpy(x)[None].cuda() for x in (ids, pos, doc, lab))
        eb = PP.event_bits(m, ids_t, pos_t, doc_t, lab_t, T)[:n].cpu().numpy()
        eb[e == MARKER] = np.nan
        bits[k, :n] = eb
        rows[k] = n
    return bits, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nseg", type=int, default=256)
    ap.add_argument("--configs", nargs="+", default=["pair", "pair_w256", "pair_w128", "pair_w64", "pair_d1", "pair_d2", "v26s10", "v21l12", "w768f"])
    a = ap.parse_args()
    from ilogs_research.finetune import prepare as P
    tok = P.tokenizer(PAIR); eos = tok.eos_token_id
    OUT.mkdir(parents=True, exist_ok=True)
    data = {}
    for name in SETS:
        f = OUT / f"segments_{name}.npz"
        if not f.exists():
            segs, _ = pair_eval.stream_of(name, tok)
            full = [s for s in segs if len(s) == S]
            idx = np.unique(np.linspace(0, len(full) - 1, min(a.nseg, len(full))).round().astype(int))
            np.savez(f, ids=np.stack([full[i] for i in idx]), idx=idx, total=len(full))
        z = np.load(f)
        data[name] = list(z["ids"].astype(np.int64))
        print(name, "segments", len(data[name]), "of", int(z["total"]), flush=True)
    meta = json.loads((OUT / "meta.json").read_text()) if (OUT / "meta.json").exists() else {}
    t0 = time.time()
    for c in a.configs:
        if all((OUT / c / f"{n}.npz").exists() for n in SETS):
            continue
        if c in ("pair_d1", "pair_d2") and "drop_scan" not in meta:  # single-layer drop scan on 12 TRAIN segments per set
            m, pd = load(PAIR)
            nL = len(m.layers)
            del m; torch.cuda.empty_cache()
            ref, scan = {}, {}
            for i in [-1] + list(range(nL)):
                m, pd = load(PAIR, drop=() if i < 0 else (i,))
                tot = 0.0
                for n in SETS:
                    tr = data[n][len(data[n]) // 2:][::max(1, len(data[n]) // 24)][:12]
                    b, _ = score(m, pd, tr, eos)
                    tot += float(np.nansum(b)) / (1.0 if i < 0 else 1.0)
                    if i < 0:
                        ref[n] = float(np.nansum(b))
                scan[i] = tot
                print("drop scan", i, round(tot), flush=True)
                del m; torch.cuda.empty_cache()
            base = scan.pop(-1)
            order = sorted(scan, key=lambda i: scan[i])
            meta["drop_scan"] = dict(base_bits=base, extra_pct={str(i): round(100 * (scan[i] / base - 1), 3) for i in scan}, order=order)
            (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
        if c == "pair":
            m, pd = load(PAIR)
        elif c.startswith("pair_w"):
            m, pd = load(PAIR, cap=int(c[6:]))
        elif c in ("pair_d1", "pair_d2"):
            m, pd = load(PAIR, drop=tuple(meta["drop_scan"]["order"][:int(c[-1])]))
        else:
            try:
                m, pd = load(LIT[c])
            except Exception as e:  # noqa: BLE001
                print("load failed", c, repr(e)[:300], flush=True)
                continue
        meta.setdefault("configs", {})[c] = dict(layers=len(m.layers), windows=[0 if not L.window else (L.win or 1024) for L in m.layers],
                                                pairs=pd is not None)
        (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
        for n in SETS:
            f = OUT / c / f"{n}.npz"
            if f.exists():
                continue
            b, r = score(m, pd, data[n], eos)
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, bits=b, rows=r)
            print(c, n, "bits/seg", round(float(np.nansum(b)) / len(b)), "rows/seg", round(float(r.mean())), f"{time.time() - t0:.0f}s", flush=True)
        del m; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
