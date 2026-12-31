"""Exercise both readers on both index formats, in disk and RAM modes.

python tests/test_open_tables.py OLD_SRC OLD_INDEX NEW_INDEX

Build both modules first. Supply two complete single-segment indexes built from
identical input with enough rows to enable the BM25 table (e.g. a few GB of logs).
This test reads them without modifying either. The old reader should warn about
the newer open.bin, fall back to making its own arrays, and answer identically.
"""
from pathlib import Path
from struct import unpack
import json
import subprocess
import sys

from test_word_maxima import verify


def answers(source, segment, ram):
    sys.path.insert(0, source)
    from search import Search

    s = Search(segment, ram=bool(int(ram)), threads=1)
    where = ["role", "Eq", "assistant"]
    requests = [
        s.raw(text="permission denied", count=True, limit=0),
        s.raw(regex=r"error.{1,12}test", limit=5),
        s.raw(text="test", where=where, limit=5),
        s.raw(rank="time", limit=3, count=True, where=where),
        s.rank_raw(["permission", "denied", "error"], limit=5),
        s.rank_raw(["tool", "file", "path"], where=where, limit=5),
    ]
    print(json.dumps([
        [a.get("events"), list(map(int, a["top"])), list(map(float, a.get("scores", []))),
         list(map(int, a.get("df", [])))] for a in requests
    ], allow_nan=False))


def compare(old_source, old, new):
    for segment, magic in [(old, 0x336E65706F6C6969), (new, 0x346E65706F6C6969)]:
        with (segment / "open.bin").open("rb") as f:
            assert unpack("<Q", f.read(8))[0] == magic
    with (old / "words.bin").open("rb") as f:
        assert not unpack("<15Qd", f.read(128))[14]
    verify(new / "words.bin")
    reference = None
    for ram in ("0", "1"):
        for source in (old_source, Path(__file__).resolve().parents[1]):
            for segment in (old, new):
                args = [sys.executable, __file__, "read", source, segment, ram]
                answer = json.loads(subprocess.check_output(args))
                if reference is None:
                    reference = answer
                assert reference == answer, (source, segment, ram)
    print("ok, both readers agree on both versions in both modes")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "read":
        answers(*sys.argv[2:])
    else:
        compare(*map(Path, sys.argv[1:]))
