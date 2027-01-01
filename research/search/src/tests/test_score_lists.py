"""Ranked text probes across score ties, part boundaries and the end of the stored prefix.

Run from src with python tests/test_score_lists.py and again with ILOGS_PLAN=1.
The synthetic score columns are read by the real builder. Expected hits come from
the generated events and scores, without asking another search plan.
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
    if os.getenv("ILOGS_PLAN") == "1":
        assert used
    print("score lists", "ram" if ram else "disk", cases, "cases", used, "from best lists")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        segment = build(Path(tmp))
        for ram in (False, True):
            verify(*segment, ram)
