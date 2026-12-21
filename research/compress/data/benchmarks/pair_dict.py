"""Shared token-pair dictionary for pair packing (01c plan Sec. 2): the N most frequent adjacent pairs in the training-split
corpus (eval-filtered a1bg, the n-gram index corpus), plus the held-out event reduction of greedy left-to-right packing.

Packing rule (canonical, used by the archive and by training): within one segment, scan left to right; at position i, if
(t[i], t[i+1]) is in the dictionary emit pair id BASE + rank and skip two, else emit t[i]. Never pack an id >= SPECIAL (the
splice marker 151669 and Qwen's added tokens), so a pair never crosses a marker.
Run: .venv/bin/python data/benchmarks/pair_dict.py [N] [SAMPLE_M]
Writes /data20/chandan.singh/models/ilogs-pairs/p{N}_a1bg/{pairs.npy, meta.json} and results/pair_dict/p{N}_a1bg.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
SAMPLE = int(float(sys.argv[2]) * 1e6) if len(sys.argv) > 2 else 250_000_000
CORPUS = "/data20/chandan.singh/runs/ngram_index/corpus_a1bg.npy"
STREAMS = "/data20/chandan.singh/runs/specx/streams/{}_32_4096.npz"
BASE = 151936  # first pair id: one past Qwen3's embedding rows
SPECIAL = 151643  # Qwen3 special / added tokens and the splice marker (151669) start here
OUT = Path(f"/data20/chandan.singh/models/ilogs-pairs/p{N}_a1bg")
RES = Path(__file__).parent / "results" / "pair_dict" / f"p{N}_a1bg.json"


def pack(t, code):
    """Greedy left-to-right packing of one segment (np int array) with {(a, b): pair id}."""
    out, i, n = [], 0, len(t)
    t = t.tolist()
    while i < n:
        c = code.get((t[i], t[i + 1])) if i + 1 < n else None
        if c is None:
            out.append(t[i]); i += 1
        else:
            out.append(c); i += 2
    return out


def main():
    t0 = time.time()
    c = np.load(CORPUS, mmap_mode="r")
    chunk = 1_000_000
    starts = np.linspace(0, len(c) - chunk, SAMPLE // chunk).astype(np.int64)
    keys = []
    for s in starts:
        x = np.asarray(c[s:s + chunk], dtype=np.uint64)
        ok = (x[:-1] < SPECIAL) & (x[1:] < SPECIAL)
        keys.append((x[:-1] << np.uint64(32) | x[1:])[ok])
    k = np.concatenate(keys)
    u, cnt = np.unique(k, return_counts=True)
    top = np.argsort(-cnt, kind="stable")[:N]
    pairs = np.stack([(u[top] >> np.uint64(32)).astype(np.int64), (u[top] & np.uint64(0xFFFFFFFF)).astype(np.int64)], 1)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "pairs.npy", pairs.astype(np.int32))
    code = {(int(a), int(b)): BASE + i for i, (a, b) in enumerate(pairs)}
    res = dict(n=N, base=BASE, special=SPECIAL, sample_tokens=int(sum(len(x) + 1 for x in keys)), corpus=CORPUS,
               pair_share_of_sample=float(cnt[top].sum() / len(k)), build_s=round(time.time() - t0, 1), heldout={})
    for name in ("enwik8", "pairlogs"):  # held-out 4K residual streams (after the GB copy parse), as in phrase_round_probe
        z = np.load(STREAMS.format(name))
        y, sg = z["y"], z["seg"]
        cut = np.flatnonzero(np.diff(sg)) + 1
        n_in = n_out = 0
        for t in np.split(y, cut)[::4][:400]:  # every 4th segment, 400 segments
            n_in += len(t); n_out += len(pack(t, code))
        res["heldout"][name] = dict(tokens=n_in, events=n_out, events_saved_pct=round(100 * (1 - n_out / n_in), 2))
    json.dump(dict(base=BASE, n=N, rule="greedy left to right within a segment; ids >= 151643 never packed"),
              open(OUT / "meta.json", "w"))
    RES.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(RES, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
