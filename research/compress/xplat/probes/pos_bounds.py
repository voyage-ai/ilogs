"""Per-position (lo, hi) of the true next token over one token row: the CPU reference (iv3.py, the spec port: prefill,
logits, bounds) or the Mac's Metal rows path (iv2_metal.IV2Metal.step_rows, one slot, one row per step, head_cdf mode 1).
The row is [start] + toks[:T - 1], as a GB segment is decoded (no splice markers within it).

    python xplat/probes/pos_bounds.py --model <int-v3 file> --npz <h100 segs .npz> --seg 837 --T 64 --device cpu|metal --out <json>
    python xplat/probes/pos_bounds.py --model ... --toks <json list> ...
"""
import argparse, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--npz"); ap.add_argument("--seg", type=int); ap.add_argument("--toks")
    ap.add_argument("--T", type=int, default=64); ap.add_argument("--start", type=int, default=151643)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.toks:
        toks = json.load(open(a.toks))
    else:
        z = np.load(a.npz, allow_pickle=True)
        toks = z[f"arr_{a.seg}"].tolist()                 # np.savez(*segs): arr_<segment index>
    row = [a.start] + [int(t) for t in toks[:a.T - 1]]
    nxt = row[1:] + [int(toks[a.T - 1]) if len(toks) >= a.T else a.start]
    res = dict(model=a.model, device=a.device, row=row, next=nxt)
    if a.device == "cpu":
        import iv3
        m = iv3.IntV3M(a.model, "cpu")
        tok = torch.tensor([row])
        c = m.new_cache(1, len(row))
        x = m.forward(tok, c, 0).reshape(-1, m.dm)
        lg = m.logits(x)
        lo, hi = m.bounds(lg, torch.tensor(nxt))
        res.update(lo=lo.tolist(), hi=hi.tolist(), argmax=lg.argmax(-1).tolist(),
                   logit_true=lg[torch.arange(len(nxt)), torch.tensor(nxt)].tolist(), logit_max=lg.max(-1).values.tolist())
    else:
        import iv2_metal
        m = iv2_metal.load_model(a.model, "mps")
        e = iv2_metal.IV2Metal(m)
        c = e.new_rcache(1, len(row) + 2, 1)
        c.reset([0])
        los, his = [], []
        for p, t in enumerate(row):
            Xh = e.step_rows(torch.tensor([t]), torch.tensor([0]), torch.tensor([p]), c)
            r = e.head_cdf(Xh, torch.tensor([nxt[p]]), 1).cpu().numpy()
            if os.environ.get("IV_WATCH_P") and p == int(os.environ["IV_WATCH_P"]):
                np.savez(os.environ.get("IV_WATCH_OUT", "/tmp/watch1.npz"), xh=Xh[0].float().cpu().numpy(), acc=e._hacc[0].float().cpu().numpy())
            los.append(int(r[0, 1])); his.append(int(r[0, 2]))
        res.update(lo=los, hi=his)
    json.dump(res, open(a.out, "w"))
    print("wrote", a.out, "positions", len(row))


if __name__ == "__main__":
    main()
