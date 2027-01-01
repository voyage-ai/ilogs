"""Check temporary storage with no budget, partial spill, and enough for all files."""

import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ilogs_search/builders"))
import add
import prepare


def contents(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir() if p.suffix in prepare.Writer.EXT}


def check(path):
    data = path / "source"
    data.mkdir()
    for i in range(7):
        with (data / f"sample{i}.jsonl").open("wb") as f:
            for j in range(800):
                f.write(
                    json.dumps({"text": str(j) + " Ω" * (j % 81), "tool": "test", "field": (j * 17 + i)}).encode()
                    + b"\n"
                )
            f.write(b'{"text": "cut')
    # Exercise appending to a partially written file, at a boundary or in the middle of a page.
    prepare.PIECE = 4096

    def make(folder, args):
        prepare.main(["--data_dir", str(data), "--out", str(folder), "--procs", "3", "--chunk_bytes", "50000", *args])
        return contents(folder)

    expected = make(path / "reference", [])
    assert len(expected) >= 28
    for limit in (0, 1, 112 * 1024, 512 * 1024, 16 << 20):
        folder = path / str(limit)
        more = ["--hold", "--hold_bytes", str(limit)]
        assert make(folder, more) == expected
        linked = [p for p in folder.iterdir() if p.is_symlink()]
        used = sum(p.stat().st_blocks * 512 for p in linked)
        if not limit:
            assert linked and all(p.suffix == ".text" for p in linked)
        else:
            assert used <= limit
            if limit == 1:
                assert used == 0
            if limit == 16 << 20:
                assert len(linked) == len(expected)
            if limit == 512 * 1024:
                assert 0 < len(linked) < len(expected)
        h = add.InMemory()
        add.release_parts(str(folder), h, used)
        assert sum(p.is_symlink() for p in folder.iterdir()) == len(linked)
        add.release_parts(str(folder), h, -1)
        assert not any(p.is_symlink() for p in folder.iterdir())
        assert contents(folder) == expected
        for fd in prepare.Hold.here:
            os.close(fd)
        prepare.Hold.here.clear()
        print("budget", limit, "held", used, "linked", len(linked), "exact")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
