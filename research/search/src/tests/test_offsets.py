"""Read packed starts independently of the engine and compare with prepared parts."""

import json
import os
from pathlib import Path
from struct import iter_unpack, unpack_from
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ilogs_search/builders"), str(ROOT)]
import add
from archived import raw_input
from search import Search

CHECK = ROOT / "ilogs_search" / os.getenv("ILOGS_BIN", "build") / "ilogs_check"


def read(file, expected):
    data = file.read_bytes()
    if len(data) == len(expected) * 8:
        assert [x for (x,) in iter_unpack("<Q", data)] == expected
        return None
    assert len(data) < len(expected) * 8
    magic, n, wide, maximum = unpack_from("<8sQQQ", data)
    assert magic == b"idxoffA1" and n == len(expected) and maximum == expected[-1]
    end = 64 + 144 * ((n + 63) // 64)
    assert len(data) == end + 512 * wide
    decoded, seen = [], set()
    for start in range(64, end, 144):
        base, transitions, *low = unpack_from("<QQ64H", data, start)
        if base >> 63:
            index = base ^ (1 << 63)
            assert index < wide and index not in seen
            seen.add(index)
            decoded.extend(unpack_from("<64Q", data, end + 512 * index))
        else:
            assert base % 65536 == 0
            for value in low:
                decoded.append(base + value)
                if transitions & 1:
                    base += 65536
                transitions >>= 1
    assert len(seen) == wide and decoded[:n] == expected
    return wide


def check(path, n):
    src, dst = path / "sample.jsonl", path / "out"
    with src.open("w") as f:
        for i in range(n):
            # Large gaps inside a group need overflow storage. Gaps between groups do not.
            z = {3: 135000, 63: 147000, 167: 65536, 189: 65535}.get(i, 93)
            m = 143000 if i in (64, 127) else 49
            print(json.dumps(dict(text=f"item-{i} " + "a" * z, metadata={"detail": "mn"[i % 2] * m})), file=f)
    parts, _ = add.build([str(src)], str(dst), 4, again=True)
    assert len(parts) == 1
    for name in ("doff", "moff"):
        raw = Path(parts[0] + "." + name).read_bytes()
        starts = [x for (x,) in iter_unpack("<Q", raw)]
        assert len(starts) == n
        if name == "moff":
            starts.append(Path(parts[0] + ".meta").stat().st_size)
        file = dst / (name + ".bin")
        wide = read(file, starts)
        if n < 64:
            assert wide is None
        if n >= 257:
            assert wide == 1
        print(n, name, "wide groups", wide)
        if name == "doff":
            with raw_input(str(dst)) as folder:
                assert (Path(folder) / "doff.bin").read_bytes() == raw
        # A changed byte must be rejected by the integrity check.
        data = file.read_bytes()
        file.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        assert subprocess.run([CHECK, dst, "2"], capture_output=True).returncode != 0
        file.write_bytes(data)
        subprocess.run([CHECK, dst, "2"], capture_output=True, check=True)
    for ram in (True, False):
        s = Search(str(dst), ram=ram)
        assert s.count("item-") == n
        top = s.raw(text=b"item-", count=True, limit=10)
        assert list(map(int, top["top"])) == list(range(n - 1, n - 11, -1))
        del s


if __name__ == "__main__":
    for length in (62, 64, 65, 257, 319, 320):
        with tempfile.TemporaryDirectory() as folder:
            check(Path(folder), length)
