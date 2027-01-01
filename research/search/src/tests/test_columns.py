"""Column import, compressed frames, offline extraction, malformed frame boundaries and ranked reads."""

import os, sys, subprocess, json, tempfile
from pathlib import Path
import zstandard

src = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(src), str(src / "ilogs_search/builders")]
import add
from archived import column_data
from search import Search

binary = src / "ilogs_search" / os.getenv("ILOGS_BIN", "build") / "ilogs_open"


def exercise(root):
    idx = root / "segment"
    inp = root / "events.jsonl"
    n = 8001
    with inp.open("w") as f:
        for i in range(n):
            print(json.dumps(dict(text=f"magic alpha {i}", metadata=dict(session=str(i // 135)))), file=f)
    add.build([str(inp)], str(idx), 6)
    (idx / "sums.bin").unlink()
    (idx / "open.bin").unlink()
    scores = bytes(i % 7 for i in range(n))
    (idx / "scores.bin").write_bytes(scores)
    (idx / "scores.txt").write_text(f"priority uint8 0 {n} 0\n")
    for which in ("scores", "cols"):
        path = idx / (which + ".bin")
        data = bytes(column_data(str(idx), which))
        assert data == path.read_bytes()
        coded = idx / (which + ".zcol")
        z = zstandard.ZstdCompressor().compress(data)
        assert 0 < len(z) < len(data)
        coded.write_bytes(z)
        path.unlink()
        assert bytes(column_data(str(idx), which)) == data
        for bad in (z[:-1], b"", z + z, z[:15] + b"xxxxx"):
            coded.write_bytes(bad)
            result = subprocess.run([binary, "unpack-column", idx, which], capture_output=True)
            assert result.returncode != 0
        coded.write_bytes(z)
    add.finish([str(idx)], 4)
    for ram in (True, False):
        s = Search(str(idx), ram=ram)
        assert s.count("alpha") == n
        hit = s.raw(text=b"magic", rank="priority", limit=10)
        assert list(map(int, hit["top"])) == sorted(range(n), key=lambda i: (i % 7, i), reverse=True)[:10]
    print("offline raw, packed, malformed and rank OK")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        exercise(Path(folder))
