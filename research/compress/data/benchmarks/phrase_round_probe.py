"""Compare frequency and joint n-gram misses as criteria for packing token pairs.
A within-archive diagnostic on disjoint halves of two cached 4K residual streams.
Run: .venv/bin/python data/benchmarks/phrase_round_probe.py
"""
from collections import Counter
import json
from pathlib import Path
import time
import zlib

import numpy as np

from replay_event_probe import CACHE, MARKER, ROOT, hits, rounds

NPAIRS = 4096


def pack(tokens, codebook):
    out = []
    i = 0
    while i < len(tokens):
        code = codebook.get((tokens[i], tokens[i + 1])) if i + 1 < len(tokens) else None
        if code is None:
            out.append(tokens[i])
            i += 1
        else:
            out.append(code)
            i += 2
    return out


def expand(events, pairs):
    out = []
    for x in events:
        if x >= 0:
            out.append(x)
        else:
            out.extend(pairs[-x - 1])
    return out


def probe(name):
    with np.load(CACHE / f"{name}_32_4096.npz", allow_pickle=False) as data:
        y, seg = data["y"], data["seg"]
    starts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
    ends = np.r_[starts[1:], len(y)]
    half = len(starts) // 2
    build = np.linspace(0, half - 1, min(256, half), dtype=int)
    test = np.linspace(half, len(starts) - 1, min(96, len(starts) - half), dtype=int)
    counts, misses = Counter(), Counter()
    for idx in build:
        tokens = y[starts[idx]:ends[idx]].tolist()
        correct = hits(tokens)
        for i, pair in enumerate(zip(tokens, tokens[1:])):
            if MARKER in pair:
                continue
            counts[pair] += 1
            if not (correct[i] or correct[i+1]):
                misses[pair] += 1

    books = {}
    measures = {}
    for label, weights in (("frequency", counts), ("two_misses", misses)):
        pairs = sorted(weights, key=lambda pair: (-weights[pair], -counts[pair], pair))[:NPAIRS]
        packed = zlib.compress(np.asarray(pairs, dtype="<u4").tobytes(), level=9)
        assert np.array_equal(np.frombuffer(zlib.decompress(packed), dtype="<u4").reshape(-1, 2), pairs)
        books[label] = (pairs, {pair: -i - 1 for i, pair in enumerate(pairs)})
        measures[label] = dict(pairs=len(pairs), header_bytes=len(packed), events=0, rounds=0,
                               pack_s=0., expand_s=0.)
    n = original_rounds = 0
    for idx in test:
        tokens = y[starts[idx]:ends[idx]].tolist()
        holes = tokens.count(MARKER)
        n += len(tokens) - holes
        original_rounds += rounds(tokens, hits(tokens))
        for label, (pairs, lookup) in books.items():
            stats = measures[label]
            t = time.perf_counter()
            events = pack(tokens, lookup)
            stats["pack_s"] += time.perf_counter() - t
            t = time.perf_counter()
            recovered = expand(events, pairs)
            stats["expand_s"] += time.perf_counter() - t
            assert recovered == tokens
            stats["events"] += len(events) - holes
            stats["rounds"] += rounds(events, hits(events))
    return dict(dataset=name, segment=4096, build_segments=len(build), test_segments=len(test),
                data_tokens=n, original_rounds=original_rounds, exact_ids=True, books=measures)


if __name__ == "__main__":
    output = ROOT / "data/benchmarks/results/phrase_rounds"
    output.mkdir(exist_ok=True)
    for name in ("enwik8", "pairlogs"):
        result = probe(name)
        (output / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(name, result, flush=True)
