"""IntV3Fast (ilogs/engine/intv3.py) against the spec (ilogs/engine/intv3_ref.py IntV3) on one long real row (T >= 8,192: many
window wraps), position by position: the int64 residual after every layer and the int32 logits / CDF bounds of every position.
Engine arms: prefill in calls of CHUNK positions (ring caches of RING rows for the windowed layers, as EngineCoder zip; RING=0:
full caches) and the last DEC positions decoded one per call. Reports the first mismatching position per arm and, at that
position, the first layer whose residual differs.

    python data/benchmarks/intv3_longcheck.py --model <int>/model.safetensors --set heldout_agent [--T 8192] [--arms CHUNK:RING[:QT],... e.g. 256:256,256:0,256:256:64]
                                              --out <json>
Token text is never printed; the row is the first held-out document(s) of the set (heldout_sets.json) concatenated to T tokens.
"""
import argparse, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine.qwen3 import ring_sizes  # noqa: E402
from ilogs.engine.intv2 import tiles_for  # noqa: E402
from ilogs.engine.intv3 import IntV3Fast  # noqa: E402
from ilogs.engine import intv3_ref as R3  # noqa: E402


def row_tokens(model, set_name, T):
    from ilogs_research.finetune import heldout_eval as HE, prepare as P
    from safetensors import safe_open
    with safe_open(model, "pt") as f:
        meta = json.loads(f.metadata()["ilogs"])
    tok = P.tokenizer(meta["source"])
    sets = json.loads((ROOT / "data/agent_logs/results/heldout_sets.json").read_text())["sets"]
    ids = [tok.eos_token_id]
    for _, tx in HE.read_docs(sets[set_name]["docs"]):
        ids += tok(tx, add_special_tokens=False)["input_ids"]
        if len(ids) >= T:
            break
    assert len(ids) >= T, (set_name, len(ids))
    return ids[:T]


def reference(model, ids):
    m = R3.IntV3(model, "cuda")
    keep = []
    sha0 = R3.sha
    R3.sha = lambda t, dt="<i8": t.clone()  # per_layer collects the residual tensors themselves
    try:
        x = m.forward(torch.tensor([ids], device="cuda"), keep)
    finally:
        R3.sha = sha0
    lg = m.logits(x.reshape(-1, 1024))
    tok = torch.tensor(ids, device="cuda")
    lo, hi = m.bounds(lg, torch.roll(tok, -1, 0))
    return [k[0] for k in keep], lg, lo, hi, m


def engine(model, ids, chunk, ring_rows, dec, qt=16):
    toks = torch.tensor(ids, device="cuda")
    T = len(ids)
    m0 = IntV3Fast(model, 1, 8)
    win = [w[0] if w else 0 for w in m0.win]
    del m0
    rings = ring_sizes(win, ring_rows, T + 8) if ring_rows else None
    m = IntV3Fast(model, 1, T + 8, ring=rings)
    X = torch.zeros(T, 1024, dtype=torch.int64, device="cuda")
    for a in range(0, T - dec, chunk):
        n = min(chunk, T - dec - a)
        rs, rp, tl = tiles_for([0], [a], [n], qt)
        X[a:a + n] = m.forward_rows(toks[a:a + n], rs, rp, tl, qt)
    for t in range(T - dec, T):
        rs, rp, tl = tiles_for([0], [t], [1], 8)
        X[t] = m.forward_rows(toks[t:t + 1], rs, rp, tl, 8)
    lg = m.head_logits(X).to(torch.int64)
    lo, hi = m.bounds(lg, torch.roll(toks, -1, 0))
    return X, lg, lo, hi, win, rings


def layer_of_first(model, ids, pos, chunk, ring_rows, nlayers, qt=16):
    """Engine residual after each layer at position pos: rerun the engine on the prefix [0, pos] with forward_rows truncated
    to the first i layers (layers list sliced), compare with the reference's per-layer residual."""
    out = []
    for i in range(1, nlayers + 1):
        toks = torch.tensor(ids[:pos + 1], device="cuda")
        m0 = IntV3Fast(model, 1, 8)
        win = [w[0] if w else 0 for w in m0.win]
        del m0
        T = pos + 1
        rings = ring_sizes(win, ring_rows, T + 8) if ring_rows else None
        m = IntV3Fast(model, 1, T + 8, ring=rings)
        m.layers, m.win = m.layers[:i], m.win[:i]
        m.ring = m.ring[:i]
        X = torch.zeros(T, 1024, dtype=torch.int64, device="cuda")
        for a in range(0, T, chunk):
            n = min(chunk, T - a)
            rs, rp, tl = tiles_for([0], [a], [n], qt)
            X[a:a + n] = m.forward_rows(toks[a:a + n], rs, rp, tl, qt)
        out.append(X)
        del m
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", default="heldout_agent")
    ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--arms", default="256:256,256:0")
    ap.add_argument("--dec", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ids = row_tokens(a.model, a.set, a.T)
    per, lg, lo, hi, mref = reference(a.model, ids)
    res = dict(model=a.model, model_sha256=R3.file_sha256(a.model), set=a.set, T=a.T, windows=[w[0] if w else 0 for w in mref.win],
               dblock=mref.dblock, arms={})
    del mref
    for arm in a.arms.split(","):
        chunk, ring_rows, *q = (int(v) for v in arm.split(":"))
        qt = q[0] if q else 16  # prefill tile queries (EngineCoder zip: IntV3Engine.qzip = 64)
        X, lg2, lo2, hi2, win, rings = engine(a.model, ids, chunk, ring_rows, a.dec, qt)
        bad = ((lg2 != lg).any(-1) | (lo2 != lo) | (hi2 != hi)).nonzero().flatten()
        xbad = (X != per[-1]).any(-1).nonzero().flatten()
        r = dict(chunk=chunk, ring_rows=ring_rows, qt=qt, rings=rings, positions_bad=int(bad.numel()), first_bad=int(bad[0]) if bad.numel() else None,
                 residual_positions_bad=int(xbad.numel()), first_residual_bad=int(xbad[0]) if xbad.numel() else None)
        if xbad.numel():
            p = int(xbad[0])
            layers = layer_of_first(a.model, ids, p, chunk, ring_rows, len(per), qt)
            first_layer = next((i for i, Xi in enumerate(layers) if not torch.equal(Xi[p], per[i][p])), None)
            r["first_layer_bad"] = first_layer
            r["first_layer_window"] = win[first_layer] if first_layer is not None else None
            if first_layer is not None:
                d = (layers[first_layer] != per[first_layer]).any(-1).nonzero().flatten()
                r["layer_positions_bad_first8"] = d[:8].tolist()
                r["layer_max_abs_diff_at_first"] = int((layers[first_layer][p] - per[first_layer][p]).abs().max())
        res["arms"][arm] = r
        print(arm, json.dumps(r), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
