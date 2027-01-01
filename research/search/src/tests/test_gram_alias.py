"""Exact ordinary trigram aliases across duplicate and long events.

Run python tests/test_gram_alias.py WORKDIR. Use a fresh directory on the
first run. Reuse it to test forced planner settings on the same index.
"""

import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

src = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(src), str(src / "ilogs_search/builders")]
from add import build  # noqa: E402
from search import Search  # noqa: E402

root = Path(sys.argv[1]).resolve()
root.mkdir(parents=True, exist_ok=True)
logs, index = root / "data.jsonl", root / "index"
n, start = 24576, 1800000000


def event(i):
    # Alternate zones with a few and many unique texts. Some unrelated
    # records have the same length and identical first and last bytes.
    zone = i // 4096
    k = (i * 547) % [63, 1025, 1651, 3072, 4096, 222][zone]
    parts = [
        "alpha" if k % 3 else "Alpha",
        "beta" if k % 2 else "Beta",
        "unique%04d" % k,
        "thunderclaim" if k % 5 == 1 else "quartzwindow",
    ]
    if k % 7 == 0:
        parts.append("excludeMe")
    if k % 19 == 0:
        parts.append("forbidden")
    if k % 17 == 0:
        parts.append("thunderclxim")
    if k % 11 == 0:
        parts.append("thunderXiXXm")
    if k % 89 == 1:
        parts.extend(
            [
                "ab" * 1922,
                "f" * 137,
                "middlingEdgeMARK longEdge%d/" % (k % 11),
                "xy" * 2160,
                "A" * 4794,
                "lastEdgeMARK",
            ]
        )
    else:
        parts.append("d" * (240 + k % 560))
    return json.dumps(dict(time=start + zone, body=" ".join(parts))).encode()


def source(i):
    return "left" if (i // 40) % 3 == 0 else "right"


data = [event(i) for i in range(n)]
if not index.exists():
    with logs.open("w") as out:
        for i, text in enumerate(data):
            row = dict(text=text.decode(), source=source(i), session=str(i // 40), line=i % 40)
            print(json.dumps(row), file=out)
    os.environ["GRAMS_ALL_KEYS"] = "1"
    build([str(logs)], str(index), 5, 0, (), several=True)
    grams = src / "ilogs_search" / os.getenv("ILOGS_BIN", "build") / "ilogs_grams"
    subprocess.run([grams, index, "4", "check"], check=True)

with (index / "grams.bin").open("rb") as stream:
    magic, ndocs, nz, size, part, first, starts, offset = struct.unpack("<8Q", stream.read(64))
    assert ndocs == n and nz >= 6 and offset
    widths = [0, 0, 0]
    for i in range(nz):
        stream.seek(offset + i * (64 + 512 + 8192))
        slots = struct.unpack("<I", stream.read(4))[0]
        assert 1 <= slots <= 4096
        widths[int(slots > 1024) + int(slots > 2048)] += 1
    assert min(widths) > 0, widths

cases = [
    dict(text=b"alpha", none=[b"excludeMe"]),
    dict(any=[b"Alpha", b"alpha"], none=[b"excludeMe", b"forbidden"]),
    dict(text=[b"alpha", b"Beta", b"thunderclaim"]),
    dict(text=[b"alpha", b"quartzwindow"], ignore_case=True),
    dict(text=b"middlingEdgeMARK"),
    dict(text=b"longEdge6/"),
    dict(text=b"lastEdgeMARK"),
    dict(text=b"f" * 32 + b" middlingEdgeMARK longEdge"),
    dict(text=b"A" * 62 + b" lastEdgeMARK"),
    dict(text=b"xyzabsent"),
    dict(text=b"unique0424", none=[b"forbidden"]),
    dict(regex="unique0[4-8].. .{0,12}window"),
    dict(regex="alpha.{1,90}unique0[1-8][0-9]1", ignore_case=True),
    dict(regex="middlingEdgeMARK (longEdge[1-7]|shortEdge)"),
    dict(regex="thundercl.im"),
    dict(fuzzy="thunderclaim", typos=1),
]


def has(q, text):
    if "fuzzy" in q:
        # The only two words in this corpus within one edit.
        return b"thunderclxim" in text or b"thunderclaim" in text
    if "regex" in q:
        flags = re.I if q.get("ignore_case") else 0
        return re.search(q["regex"].encode(), text, flags)
    if q.get("ignore_case"):
        text = text.lower()
    words = q.get("text", [])
    if isinstance(words, bytes):
        words = [words]
    alts = q.get("any", [])
    return (
        all(a in text for a in words)
        and (not alts or any(a in text for a in alts))
        and not any(a in text for a in q.get("none", []))
    )


checks = 0
for ram in (True, False):
    search = Search(str(index), ram=ram, threads=1)
    assert search.ix.text_slice(0, 0, search.ix.shard_n(0) - 1).split(b"\xff")[1:] == data
    for j, q in enumerate(cases):
        rows = [i for i, x in enumerate(data) if has(q, x)]
        for lo, hi in ((0, 6), (1, 2), (2, 5), (5, 6), (-1, 6)):
            if lo < 0:
                # Records sharing a physical slot can have different sources.
                where = ["source", "Eq", "left"]
                want = [i for i in reversed(rows) if source(i) == "left"]
            else:
                where = None if hi - lo == 6 else ["And", [["time", "Gte", start + lo], ["time", "Lt", start + hi]]]
                want = [i for i in reversed(rows) if lo <= i // 4096 < hi]
            for k in (1, 10, 100):
                for count in (True, False):
                    answer = search.raw(**q, where=where, limit=k, count=count, threads=1 if k == 1 else 4)
                    assert list(map(int, answer["top"])) == want[:k], (ram, j, lo, hi, k, count, answer["plan"])
                    if count:
                        assert answer["events"] == len(want), (ram, j, lo, hi, k, count, answer["plan"])
                    checks += 1

print("PASS", checks, "checks, zones by physical width", widths)
