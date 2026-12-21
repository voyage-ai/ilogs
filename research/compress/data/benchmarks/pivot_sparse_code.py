"""Enumerative location code for sparse four-event commands spaced by at least 16."""
import itertools
import json
from math import comb
from pathlib import Path
from random import Random

MAGIC = b"ISF4"


def varint(value):
    data = bytearray()
    while value >= 128:
        data.append(128 + (value & 127))
        value >>= 7
    data.append(value)
    return data


def read_varint(data, offset):
    result = 0
    for shift in range(0, 64, 7):
        if offset >= len(data):
            break
        b = data[offset]
        offset += 1
        result |= (b & 127) << shift
        if b < 128:
            return result, offset
    raise ValueError("incomplete or oversized varint")


def dimensions(size, count):
    if size < 0 or count < 0:
        raise ValueError("invalid size or count")
    universe = max(size - 3, 0) - 15 * max(0, count - 1)
    if universe < count:
        raise ValueError("too many commands for this segment layout")
    subsets = comb(universe, count)
    return universe, subsets, ((subsets - 1).bit_length() + 7) // 8


def pack(size, positions):
    count = len(positions)
    universe, _, width = dimensions(size, count)
    coordinates = [position - 15*i for i, position in enumerate(positions)]
    if any(not 0 <= b < universe for b in coordinates) or any(a >= b for a, b in zip(coordinates, coordinates[1:])):
        raise ValueError("invalid command starts")
    rank = sum(comb(b, i + 1) for i, b in enumerate(coordinates))
    return MAGIC + varint(size) + varint(count) + rank.to_bytes(width, "little")


def unpack(wire):
    if wire[:4] != MAGIC:
        raise ValueError("invalid signature")
    size, offset = read_varint(wire, 4)
    count, offset = read_varint(wire, offset)
    universe, subsets, width = dimensions(size, count)
    rank = int.from_bytes(wire[offset:], "little")
    if len(wire) - offset != width or rank >= subsets:
        raise ValueError("invalid subset rank")
    # For the j-th member, find the largest b with C(b,j) <= the remaining rank.
    positions = [0] * count
    stop = universe
    for j in range(count, 0, -1):
        lo, hi = j - 1, stop
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if comb(mid, j) <= rank:
                lo = mid
            else:
                hi = mid
        b = lo
        positions[j - 1] = b + 15 * (j - 1)
        rank -= comb(b, j)
        stop = b
    assert rank == 0
    return size, positions


def verify():
    folder = Path(__file__).resolve().parent / "results/train_pivots"
    rng = Random(41329)
    for size in range(40):
        for k in range(3):
            for starts in itertools.combinations(range(max(0, size - 3)), k):
                if all(b - a >= 16 for a, b in zip(starts, starts[1:])):
                    assert unpack(pack(size, starts)) == (size, list(starts))
    rows = []
    for split in ("dev", "check"):
        data = json.loads((folder / f"{split}.json").read_text())
        t = next(t for t in data["trials"] if t["omit"] == 4 and t["threshold"] == data["threshold"])
        n, k = data["events"] + data["segments"] + 1, t["commands"]
        universe, _, width = dimensions(n, k)
        header = len(MAGIC) + len(varint(n)) + len(varint(k))
        for _ in range(32):
            starts = [v + 15*i for i, v in enumerate(sorted(rng.sample(range(universe), k)))]
            wire = pack(n, starts)
            assert len(wire) == header + width and unpack(wire) == (n, starts)
        net = t["old_payload_bytes_removed"] - header - width
        rows.append(dict(split=split, positions=n, commands=k, frame_bytes=header, rank_bytes=width,
                         archive_bytes=data["base_bytes"] - net, net_saved=net, placement_checks=32))
    result = json.dumps(rows, indent=2) + "\n"
    (folder / "sparse_prices.json").write_text(result)
    print(result, end="")


if __name__ == "__main__":
    verify()
