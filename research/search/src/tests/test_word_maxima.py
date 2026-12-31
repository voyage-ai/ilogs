"""Check the optional table of BM25 bounds against every stored zone factor.

python tests/test_word_maxima.py SEGMENT
"""
from pathlib import Path
from struct import unpack_from
import mmap
import sys


def verify(path):
    with path.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:
        header = unpack_from("<15Qd", data)
        magic, terms, blocks, text, _, _, docs, rows, _, _, bits, _, _, _, stored, _ = header
        assert magic == 0x3464726F77736C69 and stored == 1

        def align(length):
            return (length + 63) // 64 * 64

        zones = docs // 4096 + 1
        stride = align(zones) + align(4 * zones)
        start = 128 + align(32 * terms) + align(4 * ((1 << bits) + 1)) + align(text) + align(16 * blocks)
        width = align((zones + 15) // 16)
        tail = len(data) - rows * width
        assert tail >= start + rows * stride
        for row in range(rows):
            pos = start + row * stride
            factors = data[pos : pos + zones]
            maxima = bytes(max(factors[i : i + 16]) for i in range(0, zones, 16))
            pos = tail + row * width
            assert data[pos : pos + width] == maxima.ljust(width, b"\x00"), row
        print(f"ok, {rows} rows, {zones} zones")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) / "words.bin")
