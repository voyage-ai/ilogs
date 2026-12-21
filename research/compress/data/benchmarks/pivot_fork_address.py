"""Development-only wire test: address decisions by the ordinal of a recognizable fork."""
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
import zlib

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "data/benchmarks")]
import selector_hint_probe as replay
from pivot_train_bench import find_pivots, map_bytes
from pivot_train_data import OUT, material
from ilogs.vllm_coder import _varint, _read_varint


@njit
def fork_mask(tokens):
    eligible = np.zeros(len(tokens), np.bool_)
    for at in range(17, len(tokens) - 3):
        first = -1
        for distance in range(16, min(256, at - 1) + 1):
            source = at - distance
            if tokens[source - 1] == tokens[at - 1]:
                follower = tokens[source]
                if first == -1:
                    first = follower
                elif first != follower:
                    eligible[at] = True
                    break
    return eligible


def pack_labels(labels):
    # Both decoders can count forks. Each message ends at the literal-payload boundary.
    gap_bytes = bytearray()
    previous = -1
    for index in np.flatnonzero(labels):
        gap_bytes.extend(_varint(int(index) - previous - 1))
        previous = int(index)
    modes = [zlib.compress(gap_bytes), zlib.compress(np.packbits(labels, bitorder="little"))]
    mode = int(len(modes[1]) < len(modes[0]))
    payload = modes[mode]
    wire = b"IFO1" + bytes([mode]) + _varint(len(payload)) + payload
    return wire


def unpack_selected(wire, size):
    assert wire[:4] == b"IFO1"
    count, offset = _read_varint(wire, 5)
    assert len(wire) == offset + count
    payload = zlib.decompress(wire[offset:])
    if wire[4] == 1:
        assert len(payload) == (size + 7) // 8
        return np.flatnonzero(np.unpackbits(np.frombuffer(payload, np.uint8), bitorder="little", count=size))
    assert wire[4] == 0
    result = []
    previous = -1
    offset = 0
    while offset < len(payload):
        gap, offset = _read_varint(payload, offset)
        previous += gap + 1
        result.append(previous)
    return np.asarray(result, dtype=np.int64)


def main():
    start = time.perf_counter()
    dev = json.loads((OUT / "dev.json").read_text())
    ref = next(t for t in dev["trials"] if t["threshold"] == 0 and t["omit"] == 4)
    corpus, manifest = material("dev")
    assert manifest == json.loads((OUT / "dev_manifest.json").read_text())
    with patch.object(replay.bank, "docs", return_value=[t.encode() for t in corpus]):
        events, segments = replay.events("development")
    assert len(events) == dev["events"] and len(segments) == dev["segments"]
    starts, all_forks = [], []
    offset = 0
    last = -16
    for a, b, _ in segments:
        sequence = np.asarray(events[a:b], np.int64)
        forks = np.flatnonzero(fork_mask(sequence))
        good = find_pivots(sequence)
        for pos in np.flatnonzero(good >= 0):
            at = offset + int(pos)
            if at >= last + 16:
                starts.append(at)
                last = at
        all_forks.extend(offset + forks)
        offset += len(sequence) + 1
    direct_wire = map_bytes(offset + 1, starts, 4)
    assert len(starts) == ref["commands"] and len(direct_wire) == ref["side_bytes"]
    all_forks = np.asarray(all_forks)
    labels = np.isin(all_forks, starts).astype(np.uint8)
    wire = pack_labels(labels)
    selected = unpack_selected(wire, len(labels))
    assert np.array_equal(all_forks[selected], starts)
    # Equal framing comparison uses the ordinal positions in the original absolute-map writer.
    same_frame = map_bytes(len(labels), selected.tolist(), 4)
    result = dict(split="dev", threshold=0, commands=len(starts), events=len(events), eligible_forks=len(labels),
                  absolute_wire=len(direct_wire), same_frame_ordinal_wire=len(same_frame), ordinal_wire=len(wire),
                  original_body_saving=ref["old_payload_bytes_removed"], ratio=dev["original_bytes"] /
                  (dev["base_bytes"] - ref["old_payload_bytes_removed"] + len(wire)), exact_positions=True,
                  elapsed_s=time.perf_counter()-start)
    (OUT / "dev_fork_address.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
