"""Screen a fixed 32-token copy-with-edits parser on the cached post-dedup streams.

One million leading tokens per set. Compare a complete candidate command with
the stored int-v3 teacher bits for that block. This is a coverage diagnostic,
not an end-to-end archive codec. Run: .venv/bin/python data/benchmarks/patch_probe.py
"""
from collections import defaultdict, deque
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path("/data20/chandan.singh/runs/specx")
SIZES = {"enwik8": 32, "pairlogs": 32, "agent": 64, "syslog": 64}
BLOCK = 32
MARKER = 151669


def varbytes(i):
    return max(1, (int(i).bit_length() + 6) // 7)


def probe(name, mb):
    with np.load(CACHE / "streams" / f"{name}_{mb}_8192.npz") as stream:
        ids = stream["y"][:1 << 20]
    with np.load(CACHE / "model" / f"{name}.npz") as model:
        bits = model["bits"][:len(ids)]
    assert len(bits) == len(ids)
    index = defaultdict(lambda: deque(maxlen=8))
    exact = edited = edited_literals = covered = 0
    n = len(ids) // BLOCK
    for i, block in enumerate(ids[:n * BLOCK].reshape(n, BLOCK)):
        if MARKER in block:
            continue
        keys = [(j, block[j:j + 4].tobytes()) for j in (0, 16)]
        candidates = {ref for key in keys for ref in index[key]}
        best = None
        for ref in candidates:
            source = ids[ref * BLOCK:(ref + 1) * BLOCK]
            edits = np.flatnonzero(source != block)
            if len(edits) > 4:
                continue
            # Mode bit, backwards block distance, count byte, one byte per
            # edit offset and a base-128 absolute token id for each literal.
            cost = 1 + 8 * (varbytes(i - ref) + 1 + sum(1 + varbytes(block[j]) for j in edits))
            if best is None or cost < best[0]:
                best = (cost, ref, edits)
        if best is not None and best[0] <= bits[i * BLOCK:(i + 1) * BLOCK].sum():
            _, ref, edits = best
            rebuilt = ids[ref * BLOCK:(ref + 1) * BLOCK].copy()
            rebuilt[edits] = block[edits]
            assert np.array_equal(rebuilt, block)
            edited += int(bool(len(edits)))
            exact += int(not len(edits))
            edited_literals += len(edits)
            covered += BLOCK
        for key in keys:
            index[key].append(i)
    return dict(dataset=name, tokens=n * BLOCK, blocks=n, edited=edited, exact=exact,
                edit_literals=edited_literals, covered_tokens=covered)


if __name__ == "__main__":
    out = ROOT / "data/benchmarks/results/patch_probe"
    out.mkdir(exist_ok=True)
    for name, mb in SIZES.items():
        result = probe(name, mb)
        (out / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(name, result)
