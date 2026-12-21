"""Measure reversible prediction-run folding on cached 4K post-dedup streams.
One CPU process. No model weights or source text required.
Run from the repo root: .venv/bin/python data/benchmarks/replay_event_probe.py
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path("/data20/chandan.singh/runs/specx/streams")
MARKER = 151669
ORDERS = (4, 2, 1)
MAX_RUN = 16
DEPTH = 7


class Predictor:
    """Most recent follower of the longest known suffix. Reset at each splice."""
    def __init__(self):
        self.history = []
        self.tables = [{} for _ in ORDERS]

    def predict(self):
        for order, table in zip(ORDERS, self.tables):
            if len(self.history) >= order:
                key = tuple(self.history[-order:])
                if key in table:
                    return table[key]
        return None

    def observe(self, token):
        if token == MARKER:
            self.history.clear()
            for table in self.tables:
                table.clear()
            return
        for order, table in zip(ORDERS, self.tables):
            if len(self.history) >= order:
                table[tuple(self.history[-order:])] = token
        self.history.append(token)
        self.history = self.history[-ORDERS[0]:]


def hits(tokens):
    predictor = Predictor()
    correct = []
    for token in tokens:
        correct.append(predictor.predict() == token and token != MARKER)
        predictor.observe(token)
    return correct


def fold(tokens, correct, minimum):
    events = []
    start = 0
    while start < len(tokens):
        end = start
        while end < min(start + MAX_RUN, len(tokens)) and correct[end]:
            end += 1
        if end - start >= minimum:
            events.append(-(end - start))
            start = end
        else:
            events.append(tokens[start])
            start += 1
    return events


def expand(events):
    predictor = Predictor()
    recovered = []
    for event in events:
        if event >= 0:
            predictor.observe(event)
            recovered.append(event)
        else:
            for _ in range(-event):
                token = predictor.predict()
                if token is None or token == MARKER:
                    raise ValueError("invalid replay command")
                predictor.observe(token)
                recovered.append(token)
    return recovered


def rounds(tokens, correct):
    # A round commits up to DEPTH successful guesses and one decoded literal.
    # Markers are supplied out-of-band and end the current run in both arms.
    start = count = 0
    while start < len(tokens):
        if tokens[start] == MARKER:
            start += 1
            continue
        count += 1
        end = start
        while end < min(len(tokens), start + DEPTH) and correct[end]:
            end += 1
        start = end + int(end < len(tokens) and tokens[end] != MARKER)
    return count


def probe(name):
    with np.load(CACHE / f"{name}_32_4096.npz", allow_pickle=False) as data:
        y, seg = data["y"], data["seg"]
    starts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
    ends = np.r_[starts[1:], len(y)]
    sample = np.linspace(0, len(starts) - 1, min(96, len(starts)), dtype=int)
    totals = {m: dict(events=0, runs=0, rounds=0, fold_s=0., expand_s=0.) for m in (3, 6)}
    original = original_rounds = markers = 0
    for idx in sample:
        tokens = y[starts[idx]:ends[idx]].tolist()
        assert min(tokens) >= 0
        holes = tokens.count(MARKER)
        markers += holes
        original += len(tokens) - holes
        t0 = time.perf_counter()
        correct = hits(tokens)
        scan_s = time.perf_counter() - t0
        original_rounds += rounds(tokens, correct)
        for m, stats in totals.items():
            t0 = time.perf_counter()
            events = fold(tokens, correct, m)
            stats["fold_s"] += scan_s + time.perf_counter() - t0
            t0 = time.perf_counter()
            restored = expand(events)
            stats["expand_s"] += time.perf_counter() - t0
            assert restored == tokens
            stats["events"] += len(events) - holes
            stats["runs"] += sum(x < 0 for x in events)
            stats["rounds"] += rounds(events, hits(events))
    return dict(dataset=name, samples=len(sample), segment=4096, markers=markers, data_tokens=original,
                original_rounds=original_rounds, depth=DEPTH, orders=ORDERS, max_run=MAX_RUN,
                min_runs=totals, exact_ids=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", default=["enwik8", "pairlogs"], choices=None)
    args = parser.parse_args()
    output = ROOT / "data/benchmarks/results/replay_events"
    output.mkdir(exist_ok=True)
    for name in args.datasets:
        if name not in {"enwik8", "pairlogs"}:
            parser.error(f"no 4K stream configured for {name}")
        result = probe(name)
        (output / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(name, result, flush=True)
