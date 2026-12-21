"""The real zip path (ilogs/engine/coder.py EngineCoder._zip_bounds with IntV3Engine: multi-slot calls of ring_rows positions
per segment, the qzip tile, the archive's ring caches) against the spec (intv3_ref IntV3) on long real rows: the CDF bounds of
every position of every segment. Rows: ROWS real rows of T tokens (held-out agent / syslog docs; text never printed), each one
segment ([EOS] + row, segment = T), coded together in one _zip_bounds call. Also a round trip (compress, decompress) on the
same rows.

    python data/benchmarks/intv3_coder_check.py --model <merged dir> --int <int>/model.safetensors [--T 8192] [--ring-rows 256]
                                               [--slots 8] [--rows 4] --out <json>
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data/benchmarks"))
from ilogs.engine import intv3_ref as R3  # noqa: E402


def rows(model, T, n):
    from ilogs_research.finetune import heldout_eval as HE, prepare as P
    tok = P.tokenizer(model)
    sets = json.loads((ROOT / "data/agent_logs/results/heldout_sets.json").read_text())["sets"]
    out = []
    for name in ("heldout_agent", "heldout_syslog"):
        ids = []
        for _, tx in HE.read_docs(sets[name]["docs"]):
            ids += tok(tx, add_special_tokens=False)["input_ids"]
            if len(ids) >= T * n:
                break
        for k in range(n // 2):
            if len(ids) >= (k + 1) * (T - 1):
                out.append((name, ids[k * (T - 1):(k + 1) * (T - 1)]))
    return out, tok.eos_token_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--int", required=True)
    ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--ring-rows", type=int, default=None)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--zip-rows", type=int, default=16384)
    ap.add_argument("--marker-every", type=int, default=0, help="splice marker 151669 before every N-th token (the GB parse's input-only rows)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    segs, eos = rows(a.model, a.T, a.rows)
    MK = 151669
    marks = [np.arange(a.marker_every, len(s), a.marker_every) if a.marker_every else np.zeros(0, np.int64) for _, s in segs]
    if a.marker_every:  # a segment holds at most T positions, markers included: trim the tokens
        segs = [(n, s[:a.T - 1 - len([i for i in m if i < a.T])]) for (n, s), m in zip(segs, marks)]
        marks = [m[m < len(s)] for (_, s), m in zip(segs, marks)]
    m = R3.IntV3(a.int, "cuda")
    ref = []
    for (_, s), mk in zip(segs, marks):
        q = np.insert(np.asarray(s, dtype=np.int64), mk, MK)  # the coded sequence with its markers
        ids = torch.tensor(np.concatenate([[eos], q]), device="cuda")
        x = m.forward(ids[None, :len(q)])[0]  # rows [EOS] + q[:-1] predict q
        tg = ids[1:len(q) + 1].clone(); tg[tg == MK] = 0  # a marker is never coded: any target, its bounds are dropped
        lo, hi = m.bounds(m.logits(x), tg)
        keep = torch.from_numpy(q != MK).to("cuda")
        ref.append((lo[keep].cpu().numpy(), hi[keep].cpu().numpy()))
    del m
    torch.cuda.empty_cache()
    from ilogs.engine.coder import EngineCoder
    ec = EngineCoder(a.model, segment=a.T, slots=a.slots, kv_gb=8.0, zip_rows=a.zip_rows, graphs=False, int_model=a.int,
                     ring_rows=a.ring_rows)
    res = dict(model=a.model, int=a.int, int_sha256=R3.file_sha256(a.int), T=a.T, ring_rows=ec.ring_rows, slots=ec.slots, zip_rows=a.zip_rows,
               qzip=ec.eng.qzip, windows=ec.eng.windows, rows=[])
    res["marker_every"] = a.marker_every
    if a.marker_every:
        ec.marker = MK
        got = ec._zip_bounds_mk([s for _, s in segs], marks)
    else:
        got = ec._zip_bounds([s for _, s in segs])
    for (name, s), (lo, hi), (rlo, rhi) in zip(segs, got, ref):
        bad = np.nonzero((lo != rlo) | (hi != rhi))[0]
        r = dict(set=name, tokens=len(s), positions_bad=int(bad.size), first_bad=int(bad[0]) if bad.size else None, bad_first8=bad[:8].tolist())
        res["rows"].append(r)
        print("zip", json.dumps(r), flush=True)
    # round trip through the real coder (compress_tokens_many / decompress_tokens_many)
    if a.marker_every:  # markers go through gb_archive's _mk; the round trip below is marker-free
        ec.marker = None
    blobs = ec.compress_tokens_many([s for _, s in segs])
    back = ec.decompress_tokens_many(blobs)
    res["roundtrip"] = [dict(set=name, ok=list(b) == list(s), first_diff=next((i for i, (u, v) in enumerate(zip(b, s)) if u != v), None))
                        for (name, s), b in zip(segs, back)]
    print("roundtrip", json.dumps(res["roundtrip"]), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
