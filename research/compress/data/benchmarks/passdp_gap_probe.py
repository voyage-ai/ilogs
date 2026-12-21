"""Train-only opportunity check for hints addressed by gaps in the native GB copy list."""
import cProfile  # Import stdlib profile before the local benchmark directory.
import json
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "data/benchmarks")]
from copy_entropy import tok_coder
from passdp_data import OUT, corpus
from passdp_source import varints, unvarints
from ilogs import dedup, gb_archive, gb_fields, hoist
from ilogs.vllm_coder import _varint, _read_varint

MAX_GAP = 128
MIN_GAP = 4
TABLE_MASK = (1 << 18) - 1
RANKS = 6


@njit
def context_key(x, i, width):
    key = 0
    for token in x[i-width:i]:
        key = (key * 1000003 ^ int(token)) & TABLE_MASK
    return key


@njit
def record(x, start, stop, history):
    for p in range(start, stop):
        for row, width in enumerate((2, 4)):
            if p >= width:
                history[row, context_key(x, p, width)] = p


@njit
def sources(x, p, n, left, right, history, gaps):
    out = np.full(RANKS, -1, np.int64)
    out[0] = gaps[0, n]
    out[1] = gaps[1, n]
    out[2] = left[1] + left[2]
    out[3] = right[1] - n
    for row, width in enumerate((4, 2)):
        if p >= width:
            out[row + 4] = history[1-row, context_key(x, p, width)]
    return out


@njit
def observe_gap(gaps, p, n):
    gaps[1, n] = gaps[0, n]
    gaps[0, n] = p


@njit
def encode_hints(x, copies, permit_edit):
    history = np.full((2, TABLE_MASK + 1), -1, np.int64)
    gaps = np.full((2, MAX_GAP + 1), -1, np.int64)
    modes = np.zeros(len(copies), np.uint8)
    offsets = np.empty(len(copies), np.uint8)
    replacements = np.empty(len(copies), np.int64)
    recorded = eligible = edits = 0
    for i in range(1, len(copies)):
        left, right = copies[i-1], copies[i]
        start = left[0] + left[2]
        n = right[0] - start
        if not MIN_GAP <= n <= MAX_GAP:
            continue
        record(x, recorded, start, history)
        recorded = start
        choices = sources(x, start, n, left, right, history, gaps)
        best = 2 if permit_edit else 1
        best_mode = 0
        best_offset = 0
        for rank, q in enumerate(choices):
            if not 0 <= q < start:
                continue
            misses = last = 0
            for k in range(n):
                if x[q+k] != x[start+k]:
                    misses += 1
                    last = k
                    if misses >= best:
                        break
            if misses < best:
                best, best_offset = misses, last
                best_mode = 1 + rank + misses * RANKS
                if best == 0:
                    break
        modes[eligible] = best_mode
        if best_mode > RANKS:
            offsets[edits] = best_offset
            replacements[edits] = x[start + best_offset]
            edits += 1
        eligible += 1
        observe_gap(gaps, start, n)
    return modes[:eligible], offsets[:edits], replacements[:edits]


def pack(modes, offsets, replacements):
    parts = [dedup._lz(col.tobytes()) for col in (modes, offsets, varints(replacements))]
    return b"IGH1" + b"".join(bytes(_varint(len(part))) + part for part in parts)


def unpack(wire):
    assert wire[:4] == b"IGH1"
    p, columns = 4, []
    for _ in range(3):
        size, p = _read_varint(wire, p)
        columns.append(np.frombuffer(dedup._unlz(wire[p:p+size]), np.uint8))
        p += size
    assert p == len(wire)
    return columns[0], columns[1], unvarints(columns[2])


@njit
def restore(literals, copies, total, modes, offsets, replacements):
    x = np.empty(total, np.int32)
    gaps = np.full((2, MAX_GAP + 1), -1, np.int64)
    history = np.full((2, TABLE_MASK + 1), -1, np.int64)
    p = recorded = lit = eligible = edit = 0
    for i, (target, q, length) in enumerate(copies):
        n = target - p
        mode = 0
        if i and MIN_GAP <= n <= MAX_GAP:
            record(x, recorded, p, history)
            recorded = p
            mode = modes[eligible]
            eligible += 1
            if mode:
                source = sources(x, p, n, copies[i-1], copies[i], history, gaps)[(mode-1) % RANKS]
                assert 0 <= source < p
                for k in range(n):
                    x[p+k] = replacements[edit] if mode > RANKS and k == offsets[edit] else x[source+k]
                edit += int(mode > RANKS)
            observe_gap(gaps, p, n)
        if not mode:
            x[p:target] = literals[lit:lit+n]
            lit += n
        for k in range(length):
            x[target+k] = x[q+k]
        p = target+length
    assert len(literals)-lit == total-p and edit == len(offsets) and eligible == len(modes)
    x[p:] = literals[lit:]
    return x


def run():
    start = time.perf_counter()
    texts, info = corpus("dev")
    coder = tok_coder()
    transformed, _ = gb_fields.extract([hoist.hoist(t, 64)[0] for t in texts], ("auto", "lnum2"))
    x = np.concatenate([np.asarray(ids, np.int32) for ids in coder.encode_texts(transformed)])
    keep, copies = gb_archive.parse(x, 4096, 48, 128)
    ends = copies[:-1, 0] + copies[:-1, 2]
    lengths = copies[1:, 0] - ends
    eligible = (lengths >= MIN_GAP) & (lengths <= MAX_GAP)
    starts, sizes = ends[eligible], lengths[eligible]
    result = dict(input_sha=info["sha"], bytes=info["bytes"], tokens=len(x), residual=int(keep.sum()),
                  eligible=len(sizes), eligible_tokens=int(sizes.sum()), copies=len(copies), arms={})
    for name, permit_edit in (("exact", False), ("one_edit", True)):
        wire = pack(*encode_hints(x, copies, permit_edit))
        modes, offsets, replacements = unpack(wire)
        selected = modes > 0
        mask = keep.copy()
        for p, n in zip(starts[selected], sizes[selected], strict=True):
            mask[p:p+n] = False
        rebuilt = restore(x[mask], copies, len(x), modes, offsets, replacements)
        assert np.array_equal(x, rebuilt)
        result["arms"][name] = dict(selected=int(selected.sum()), tokens=int(sizes[selected].sum()),
            edited_spans=len(offsets), bytes=len(wire), exact=True, modes=np.bincount(modes, minlength=13).tolist())
    result["cpu_wall_s"] = time.perf_counter() - start
    (OUT / "gap_dev.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    run()
