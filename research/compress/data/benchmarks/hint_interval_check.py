"""Check candidate-first/last CDF ordering with the repository's native integer range coder."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs._range import Decoder, Encoder
from ilogs.probability import build_cdf


def check():
    rng = np.random.default_rng(491)
    vocab = 32
    ranks, cdfs, reordered, inverse = [], [], [], []
    for prev in range(vocab):
        weights = rng.lognormal(0, 1.2, vocab)
        cdf = build_cdf((weights / weights.sum()).astype(np.float32))
        a, b = rng.choice(vocab, 2, replace=False)
        order = np.array([a, *[x for x in range(vocab) if x not in (a, b)], b])
        moved = np.r_[0, np.cumsum(np.diff(cdf)[order])].astype(np.uint32)
        cdfs.append(cdf)
        reordered.append(moved)
        ranks.append(np.argsort(order))
        inverse.append(order)
        assert np.array_equal(np.diff(moved)[ranks[-1]], np.diff(cdf))
    old_bytes = new_bytes = events = traces_with_rounding_or_padding = 0
    for _ in range(128):
        initial = prev = int(rng.integers(vocab))
        old, new = Encoder(), Encoder()
        source = []
        for _ in range(256):
            x = int(np.searchsorted(cdfs[prev], rng.integers(int(cdfs[prev][-1])), side="right") - 1)
            old.encode(cdfs[prev], x)
            new.encode(reordered[prev], int(ranks[prev][x]))
            source.append(x)
            prev = x
        old_data, old_pad = old.finish()
        data, pad = new.finish()
        old_bytes += len(old_data)
        new_bytes += len(data)
        traces_with_rounding_or_padding += int((len(data), pad) != (len(old_data), old_pad))
        dec = Decoder(data, pad)
        orig = Decoder(old_data, old_pad)
        prev = initial
        for x in source:
            width, pos = dec.window()
            c = reordered[prev]
            # Apply exactly the repository's integer-profile boundary scaling.
            low = int(float(c[1]) / float(c[-1]) * width)
            high = int(float(c[-2]) / float(c[-1]) * width)
            predicted_class = 0 if pos < low else (2 if pos >= high else 1)
            rank = int(dec.decode(c))
            assert (0 if rank == 0 else (2 if rank == vocab - 1 else 1)) == predicted_class
            assert inverse[prev][rank] == x == int(orig.decode(cdfs[prev]))
            prev = x
        events += len(source)
    return dict(
        events=events,
        segments=128,
        vocab=vocab,
        baseline_payload_bytes=old_bytes,
        reordered_payload_bytes=new_bytes,
        segments_with_different_bit_lengths=traces_with_rounding_or_padding,
        exact=True,
        source="synthetic integer CDF rows, seed 491",
    )


if __name__ == "__main__":
    result = check()
    dest = ROOT / "data/benchmarks/results/selector_hints"
    dest.mkdir(exist_ok=True)
    (dest / "interval_check.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
