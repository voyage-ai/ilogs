"""CPU screen for rotating trained pair rows and coding a decoder-local candidate rank.
Use .venv/bin/python -P data/benchmarks/event_bank_probe.py rate_pairlogs rate_enwik8
from the repo root. Reads the same minified inputs and tokenizer as the GB benchmark.
"""
import argparse
import cProfile
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from numba import njit
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data/benchmarks"))
from gb_header_probe import docs
from ilogs import gb_archive, gb_fields, hoist, pairs
from ilogs.engine_coder import EngineCoder
from ilogs.versions import VERSIONS
from ilogs.vllm_coder import VllmCoder

VERSION = "ilogs-gpu-v17.6-s4k"
MARKER = 151669
SEG = 4096
SMALL = 4096
POOL = 65536


class CandidateList:
    """The two most recent distinct followers of each 4-, 2- or 1-event suffix."""
    def __init__(self):
        self.tables = [{}, {}, {}]
        self.prefix = []

    def keys(self):
        return [tuple(self.prefix[-k:]) if len(self.prefix) >= k else None for k in (4, 2, 1)]

    def candidates(self, keys):
        choices = []
        for table, key in zip(self.tables, keys):
            if key is not None:
                for x in table.get(key, ()):
                    if x not in choices:
                        choices.append(x)
        return choices[:4]

    def observe(self, keys, x):
        for table, key in zip(self.tables, keys):
            if key is not None:
                old = table.get(key, ())
                if not old or old[0] != x:
                    table[key] = (x,) + old[:1]
        self.prefix = (self.prefix + [x])[-4:]


def rank_probe(tokens):
    labels, escapes = bytearray(), []
    pred = CandidateList()
    for x in tokens:
        if x == MARKER:
            pred = CandidateList()
            continue
        keys = pred.keys()
        candidates = pred.candidates(keys)
        label = 1 + candidates.index(x) if x in candidates else 0
        labels.append(label)
        if not label:
            escapes.append(x)
        pred.observe(keys, x)

    pred = CandidateList()
    li = mi = 0
    for source in tokens:
        if source == MARKER:
            pred = CandidateList()
            continue
        keys = pred.keys()
        label = labels[li]
        if label:
            x = pred.candidates(keys)[label-1]
        else:
            x = escapes[mi]
            mi += 1
        assert x == source
        pred.observe(keys, x)
        li += 1
    assert li == len(labels) and mi == len(escapes)
    return np.bincount(np.frombuffer(labels, np.uint8), minlength=5), len(zlib.compress(labels, 6))


def context_keys(events, order):
    windows = np.lib.stride_tricks.sliding_window_view(events, order)
    valid = np.all((windows >= 0) & (windows != MARKER) & (windows < (1 << 18)), axis=1)
    keys = np.zeros(int(valid.sum()), dtype=np.int64)
    for column in windows[valid].T:
        keys = (keys << 18) | column.astype(np.int64)
    return keys


def frequent_contexts():
    corpus = np.load("/data20/chandan.singh/runs/ngram_index/corpus_a1bgp4096.npy", mmap_mode="r")
    size = 65536
    starts = np.linspace(0, len(corpus) - size, 64, dtype=int)
    tables = {}
    for order in (2, 3):
        keys = np.concatenate([context_keys(corpus[a:a+size], order) for a in starts])
        unique, count = np.unique(keys, return_counts=True)
        chosen = np.lexsort((unique, -count))[:65536]
        tables[order] = np.sort(unique[chosen])
    return tables


@njit
def segment_rounds(seq):
    # Distinct high bits separate the suffix lengths; the three event IDs fit in 54 bits.
    lookup = {np.int64(-1): np.int64(-1)}
    history = length = accepted = rounds = 0
    mask = (1 << 54) - 1
    for tok in seq:
        if tok == MARKER:
            lookup.clear()
            length = history = accepted = 0
            continue
        guess = -1
        for order in range(min(length, 3), 0, -1):
            flag = 1 << (18 * order)
            key = flag | (history & (flag-1))
            if key in lookup:
                guess = lookup[key]
                break
        if accepted == 0:
            rounds += 1
        accepted = accepted + 1 if guess == tok and accepted < 7 else 0
        for order in range(1, min(length, 3)+1):
            flag = 1 << (18 * order)
            lookup[flag | (history & (flag-1))] = tok
        history = ((history << 18) | tok) & mask
        length = min(length+1, 3)
    return rounds


def event_segments(coder, ev, pick, markers, roffs):
    cp = np.r_[0, np.cumsum(pick)]
    eoffs = roffs - cp[roffs]
    for k, m in enumerate(markers):
        em = m - (cp[roffs[k]+m]-cp[roffs[k]])
        cuts = EngineCoder._mk_cuts(coder, int(eoffs[k+1]-eoffs[k]), em)
        for a, b in zip(cuts, cuts[1:]):
            yield int(eoffs[k]+a), int(eoffs[k]+b), em[(em>=a)&(em<b)]-a


def probe(name, context_tables):
    t0 = time.perf_counter()
    texts = [d.decode("utf-8", "replace") for d in docs(name, 64 << 20)]
    size = sum(len(t.encode()) for t in texts)
    hs = [hoist.hoist(t, 64)[0] for t in texts]
    body, side = gb_fields.extract(hs, ("auto",))
    assert gb_fields.restore(body, side) == hs
    coder = VllmCoder.__new__(VllmCoder)
    coder.tok = AutoTokenizer.from_pretrained(VERSIONS[VERSION]["model"], local_files_only=True)
    coder.tok._tokenizer.normalizer = None
    ids = coder.encode_texts(body)
    offs = np.r_[0, np.cumsum([len(doc) for doc in ids])].astype(np.int64)
    allids = np.concatenate([np.asarray(doc, dtype=np.int32) for doc in ids])
    del ids, hs, body, texts
    keep, _ = gb_archive.parse(allids, SEG, 48, 128)
    markers = gb_archive.markers(keep, offs)
    residual = allids[keep]
    roffs = np.r_[0, np.cumsum([keep[a:b].sum() for a,b in zip(offs,offs[1:])])]
    starts = np.unique(np.concatenate([roffs[:-1]] + [m + roffs[k] for k,m in enumerate(markers)]))
    mask = pairs.packable(residual, starts)
    books = {n: pairs.load_shared(str(Path(pairs.PAIRS_DIR)/f"p{n}_a1bg"), n) for n in (SMALL, POOL)}
    assert np.array_equal(books[SMALL], books[POOL][:SMALL])
    arms = {}
    coder.segment = SEG
    base_events = None
    for arm in ("shipped", "entire_pool", "chosen"):
        book = books[SMALL] if arm == "shipped" else books[POOL]
        if arm == "chosen":
            # Stable train-defined ranks. A disabled row never matches any real token.
            selected = np.lexsort((np.arange(POOL), -use))[:SMALL]
            enabled = np.zeros(POOL, dtype=bool)
            enabled[selected] = True
            book = book.copy()
            book[~enabled] = -2
        ev, pick = pairs.pack(residual, mask, book)
        assert np.array_equal(pairs.expand(ev, book), residual)
        if arm == "entire_pool":
            use = np.bincount(ev[ev >= pairs.BASE] - pairs.BASE, minlength=POOL)
        present = np.unique(ev)
        vocab = np.zeros(pairs.BASE + len(book), dtype=bool)
        vocab[present] = True
        rec, _ = gb_archive._vocab_enc(vocab)
        arms[arm] = dict(events=len(ev), active_ids=len(present), pairs_present=int((present >= pairs.BASE).sum()),
                         vocabulary_record_bytes=len(rec), exact_ids=True)
        assert int(ev.max()) < (1 << 18)
        segments = list(event_segments(coder, ev, pick, markers, roffs))
        arms[arm]["sim_rounds"] = sum(segment_rounds(np.insert(ev[a:b], m, MARKER)) for a,b,m in segments)
        if arm == "shipped":
            base_events, ranges = ev, segments
    # Both greedy directions maximize the number of pairs on every contiguous
    # run of eligible edges. An event boundary inside a run can still shift.
    rev, _ = pairs.pack(residual[::-1], mask[::-1], books[SMALL][:, ::-1])
    right = rev[::-1]
    assert len(right) == len(base_events)
    assert np.array_equal(pairs.expand(right, books[SMALL]), residual)
    left_offsets = np.r_[0, np.cumsum(1 + (base_events >= pairs.BASE))]
    right_offsets = np.r_[0, np.cumsum(1 + (right >= pairs.BASE))]
    cheaper = feasible = best_rounds = 0
    for a,b,m in ranges:
        left_rounds = segment_rounds(np.insert(base_events[a:b], m, MARKER))
        best = left_rounds
        if left_offsets[a] == right_offsets[a] and left_offsets[b] == right_offsets[b]:
            assert np.all(left_offsets[a+m] == right_offsets[a+m])
            feasible += 1
            alt_rounds = segment_rounds(np.insert(right[a:b], m, MARKER))
            best = min(left_rounds, alt_rounds)
            cheaper += int(best < left_rounds)
        best_rounds += best
    parses = dict(events_changed=int(np.count_nonzero(right != base_events)), possible_segments=feasible,
                  right_preferred=cheaper, total_segments=len(ranges), best_rounds=best_rounds)
    hist = np.zeros(5, np.int64)
    nbytes = 0
    cached = {2: 0, 3: 0}
    sample = np.linspace(0, len(ranges)-1, min(len(ranges),96), dtype=int)
    for i in sample:
        a,b,m = ranges[i]
        arr = np.insert(base_events[a:b], m, MARKER).tolist()
        for order, table in context_tables.items():
            keys = context_keys(np.asarray(arr), order)
            cached[order] += int(np.isin(keys, table, kind="sort").sum())
        h, z = rank_probe(arr)
        hist += h
        nbytes += z
    return dict(dataset=name, version=VERSION, input_bytes=size, residual=len(residual), arms=arms,
                rank_probe=dict(segments=len(sample), label_counts=hist.tolist(), deflate_bytes=nbytes, exact_ids=True),
                cached_contexts=cached, alternate_parse=parses,
                cpu_wall_s=round(time.perf_counter()-t0, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", nargs="+", choices=["t1_pairlogs","t1_enwik8","rate_pairlogs","rate_enwik8"])
    args = parser.parse_args()
    out = ROOT / "data/benchmarks/results/event_bank"
    out.mkdir(exist_ok=True)
    context_tables = frequent_contexts()
    for name in args.sets:
        r = probe(name, context_tables)
        (out / (name+".json")).write_text(json.dumps(r,indent=2)+"\n")
        print(json.dumps(r), flush=True)
