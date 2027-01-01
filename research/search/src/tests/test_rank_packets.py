"""Rank limits, duplicate rows, ties and the last events of each rank tier.

Run python tests/test_rank_packets.py from src, then repeat with ILOGS_PLAN=1
and ILOGS_PLAN=2 to force the list and row routes respectively.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC), str(SRC / "ilogs_search"), str(SRC / "ilogs_search/builders")]
import add
from search import Search

# The builder keeps N // 16 ranks at this size. Cross both part-width changes.
N = 589824
TERMS = {8192: "orchard", 12288: "copper", 32768: "marigold", N // 16: "tungsten", 98304: "indigo"}
TWINS = ("saffron", "mustard")
# The kth hit in the tied column is at rank 17 + 36 * (k - 1).
# k=500 reaches 16 KiB parts, k=1000 reaches 128 KiB parts and
# k=1025 needs the first hit beyond the 36,864 stored ranks.
DEEP = range(17, 17 + 36 * 1300, 36)
BIN = SRC / "ilogs_search" / os.getenv("ILOGS_BIN", "build")
THREADS = min(8, len(os.sched_getaffinity(0)))


def build(root):
    raw = root / "events.jsonl"
    marks = {}
    with raw.open("w") as f:
        for i in range(N):
            rank = N - 1 - i
            role = "assistant" if i % 3 else "user"
            text = f"entry {i} " + "ordinary filler " * 7
            for stop, term in TERMS.items():
                if stop - 3 <= rank <= stop + 7:
                    pos = (4096, 16384, 32768, 131072)[rank % 4]
                    body = json.dumps(dict(role=role, content=""))
                    text = "x" * (pos - len(body) - 2) + term + " sapphire" + (" clay" if i % 2 else "")
                    marks[i] = (term, role)
                    break
            # Two equal-length events share the first and last 48 bytes. They
            # compete for a slot, with exact repeats and distinct IDs on both
            # sides of the change from 16 KiB to 128 KiB parts.
            if 32740 <= rank < 32760 or 32780 <= rank < 32800:
                role = "assistant"
                term = TWINS[(rank // 4) % 2]
                text = "x" * 16348 + term + " sapphire" + (" clay" if i % 2 else "") + "y" * 96
                marks[i] = (term, role)
            if rank in DEEP:
                if 33000 <= rank < 36000:
                    # Byte-identical long examples per role in the coarsest tier.
                    text = "z" * 65502
                text += " circuit "
            # Fixed row cardinalities with nonadjacent duplicate IDs, across the 1,024-row cut.
            for num in (1023, 1024, 1025, 4097):
                repeats = int(i < num // 2) * 2 + int(i == num // 2 and num % 2)
                text += (" packet" + str(num) + " ") * repeats
            body = json.dumps(dict(role=role, content=text))
            f.write(json.dumps(dict(text=body, metadata=dict(session="demo", source="synthetic"))) + "\n")
    idx = root / "segment"
    add.build([str(raw)], str(idx), THREADS)
    scores = {
        "tied": bytes([137]) * N,
        "reverse": bytes(255 - i * 256 // N for i in range(N)),
        "mixed": bytes((i * 59 + 17) % 256 for i in range(N)),
    }
    for name in ("open.bin", "sums.bin"):
        (idx / name).unlink(missing_ok=True)
    with (idx / "scores.txt").open("w") as desc, (idx / "scores.bin").open("wb") as data:
        for name, col in scores.items():
            desc.write(f"{name} uint8 {data.tell()} {N} 0\n")
            data.write(col)

    def run(name, *args):
        subprocess.run([BIN / ("ilogs_" + name), *map(str, args)], check=True)

    run("grams", idx, THREADS, "best")
    run("grams", idx, THREADS, "best", "check")
    run("open", idx, THREADS)
    run("check", "write", idx, THREADS)
    return idx, scores, marks


def verify(idx, scores, marks, ram):
    s = Search(str(idx), threads=THREADS, ram=ram)
    assert s.ix.ndocs() == N and set(s.ix.scored) == set(scores)
    cases = used = 0
    for rank, col in scores.items():
        for term in (*TERMS.values(), *TWINS):
            for probe in (
                dict(text=term),
                dict(text=[term, "sapphire"], none=["clay"]),
                dict(regex=term + r"\s+sapph[a-z]+"),
                dict(fuzzy=term + " sapphira", typos=1),
            ):
                for role in (None, "assistant", "user"):
                    ids = [i for i, (word, r) in marks.items() if word == term and (not role or r == role)]
                    if "none" in probe:
                        ids = [i for i in ids if not i % 2]
                    expect = sorted(((col[i], i) for i in ids), reverse=True)
                    where = ["role", "Eq", role] if role else None
                    for k, least in ((1, 0), (4, 0), (20, 0), (10, 137)):
                        a = s.raw(**probe, rank=rank, where=where, limit=k, least=least)
                        assert not a.get("regex_gave_up") and not a.get("regex_as_text")
                        got = [(int(v), int(i)) for v, i in zip(a["scores"], a["top"]) if int(v) >= least]
                        want = [p for p in expect if p[0] >= least][:k]
                        assert got == want, (rank, probe, role, k, least, a["plan"], got, want)
                        used += "best lists" in a["plan"]
                        cases += 1

    # Repeat the small limits after deep requests on the same open index.
    # Every result comes from the generated scores; no search plan is an oracle.
    rows = deep = 0
    for rank, col in scores.items():
        for nums in ((1023,), (1024,), (1025,), (4097,), (1023, 4097), (1024, 1025, 4097)):
            ids = range((max(nums) + 1) // 2)
            order = sorted(((col[i], i) for i in ids), reverse=True)
            terms = ["packet" + str(n) for n in nums]
            for least in (0, 137, 138, 255):
                want = [x for x in order if x[0] >= least]
                for k in (1, 2, 10, 63, 64, 65, 100, 500, 1000, 64):
                    a = s.raw(any=terms, rank=rank, limit=k, least=least)
                    check(a, want, rank, terms, k, least)
                    rows += "rank rare" in a["plan"]
                    cases += 1
        ids = [N - 1 - r for r in DEEP]
        order = sorted(((col[i], i) for i in ids), reverse=True)
        for term in ("cir", "circuit"):
            for least in (0, 137, 138, 255):
                want = [x for x in order if x[0] >= least]
                for k in (63, 64, 65, 500, 1000, 1024, 1025, 1300, 1301, 64):
                    a = s.raw(text=term, rank=rank, limit=k, least=least)
                    check(a, want, rank, term, k, least)
                    if rank == "tied" and k in (500, 1000) and least == 0:
                        deep += "best lists" in a["plan"]
                    cases += 1
    # One mandatory clause can rule out an event only if every alternative
    # implies an exclusion. A forbidden string that merely contains a term
    # is insufficient. Each probe here has a known event set.
    circuit = [N - 1 - r for r in DEEP]
    for name, col in scores.items():
        for query, ids in [
            (dict(text="circuit", none=["cir"]), ()),
            (dict(text="cir", none=["circuitXYZ"]), circuit),
            (dict(text="circuit", none=["CIR"], ignore_case=True), ()),
            (dict(text=["circuit", "packet"], none=["ket"]), ()),
            (dict(any=["circuit", "packet1023"], none=["cir", "ket"]), ()),
            (dict(any=["circuit", "packet1023"], none=["packet"]), circuit),
            (dict(any=["circuit", "packet1023"], none=["circuit"]), range(512)),
            (dict(text="packet", none=["packet1023"]), range(512, 2049)),
        ]:
            expected = sorted(((col[i], i) for i in ids), reverse=True)
            for limit in (10, 64, 65, 500, 1000):
                a = s.raw(**query, rank=name, limit=limit)
                check(a, expected, name, query, limit, 0)
                cases += 1
    if os.getenv("ILOGS_PLAN") == "2":
        assert rows
    if os.getenv("ILOGS_PLAN") == "1":
        assert used and deep == 4
    print("rank packets", "ram" if ram else "disk", cases, "cases", rows, "row plans", deep, "deep lists")


def check(answer, expected, rank, terms, k, least):
    assert not answer.get("regex_gave_up") and not answer.get("regex_as_text")
    pairs = zip(answer["scores"], answer["top"], strict=True)
    got = [(int(v), int(i)) for v, i in pairs if int(v) >= least]
    assert got == expected[:k], (rank, terms, k, least, answer["plan"])
    assert answer["events"] in (-1, len(expected)), (rank, terms, k, least, answer["events"])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        segment = build(Path(tmp))
        for ram in (False, True):
            verify(*segment, ram)
