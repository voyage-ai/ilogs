"""Exact newest exclusions including the tenth record boundary.

Run python tests/test_complement.py WORKDIR. Reuse WORKDIR to force other
planner modes on the same synthetic index.
"""

import json, os, sys
from pathlib import Path

src = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(src), str(src / "ilogs_search/builders")]
from add import build
from search import Search

root = Path(sys.argv[1]).resolve()
root.mkdir(parents=True, exist_ok=True)
logs, index = root / "data.jsonl", root / "index"
n, start = 24576, 1800000000


def event(i):
    pieces = ["alpha" if i % 3 else "Alpha", "beta" if i % 2 else "Beta", "ύúÿ"]
    for j, term in enumerate(("deny", "skip", "omit", "drop", "block"), 5):
        if i % j == 2:
            pieces.append(term)
    if i % 379 == 0 or i >= n - 20:
        pieces.extend(["ab" * 2050, "longMark", "xy" * 32769])
    return json.dumps({"time": start + i, "body": " ".join(pieces)}, ensure_ascii=False).encode()


data = list(map(event, range(n)))
if not index.exists():
    with logs.open("w") as stream:
        for i, text in enumerate(data):
            print(json.dumps(dict(text=text.decode(), source="demo", session=str(i // 40), line=i % 40)), file=stream)
    build([str(logs)], str(index), 4, 0, (), several=True)

cases = [
    ([b"alpha"], [b"deny"]),
    ([b"Alpha", b"alpha"], [b"deny", b"skip"]),
    ([b"alpha"], [b"deny", b"omit", b"skip", b"drop"]),
    ([b"alpha"], [b"deny", b"omit", b"skip", b"drop", b"block"]),
    ([b"alpha"], [b"alpha"]),
    ([b"Beta"], [b"Alpha"]),
    ([b"longMark"], [b"skip"]),
    ([b"alpha"], [b"xyxyxy"]),
    ([b"beta"], [b"unused"]),
    ([b"alpha"], [b"ip"]),
    ([b"alpha"], ["úÿ".encode()]),
    ([b"beta"], [b"deny", b"deny"]),
]
for marker in (b"\xfa", b"\xff"):
    for term in (marker + b"deny", b"deny" + marker, b"de" + marker + b"ny", marker + b'{"time"', b'"}' + marker):
        cases.extend([([b"alpha"], [term]), ([term], [b"skip"])])
filters = [(0, n), (n - 1, n), (n - 31, n - 9), (n - 101, n - 100)]
checks = fast = 0
for ram in (True, False):
    search = Search(str(index), ram=ram, threads=1)
    assert search.ix.text_slice(0, 0, search.ix.shard_n(0) - 1).split(b"\xff")[1:] == data
    for j, (positive, excluded) in enumerate(cases):
        for fold in [False, True] if j < 6 else [False]:

            def norm(x):
                return x.lower() if fold else x

            a, b = list(map(norm, positive)), list(map(norm, excluded))
            rows = [i for i, t in enumerate(map(norm, data)) if any(x in t for x in a) and not any(x in t for x in b)]
            for lo, hi in filters if j < 4 else filters[:1]:
                want = [i for i in reversed(rows) if lo <= i < hi]
                where = None if lo == 0 else ["And", [["time", "Gte", start + lo], ["time", "Lt", start + hi]]]
                for k in (0, 1, 9, 10, 11, 100):
                    for count in (False, True):
                        answer = search.raw(
                            any=positive,
                            none=excluded,
                            where=where,
                            ignore_case=fold,
                            count=count,
                            limit=k,
                            threads=1 if k % 2 else 4,
                        )
                        assert list(map(int, answer["top"])) == want[:k], (
                            ram,
                            j,
                            fold,
                            lo,
                            hi,
                            k,
                            count,
                            answer["plan"],
                        )
                        if count:
                            assert answer["events"] == len(want), (ram, j, fold, lo, hi, k, answer["plan"])
                        fast += "stored complement" in answer["plan"]
                        checks += 1
if os.getenv("CHECK_COMPLEMENT") and not any(k in os.environ for k in ("ILOGS_PLAN", "ILOGS_EXACT", "ILOGS_SMALL")):
    assert fast > 0
print("PASS", checks, "checks,", fast, "stored complements")
