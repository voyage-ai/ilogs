"""Reanalyze stored v12/v13 cold-count rows and bound reuse for exact literal ORs. CPU only."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
V13 = ROOT.parent / "results/agent/v13"


def cold_counts():
    before, after = [json.loads((V13 / f).read_text()) for f in ("v12_again_report_cold.json", "report_cold.json")]
    old, new = before["rows"], after["rows"]
    assert before["host"] == after["host"] and before["mode"] == after["mode"] == "cold"
    assert len(old) == len(new) and all(
        tuple(a[k] for k in ("cls", "len", "count")) == tuple(b[k] for k in ("cls", "len", "count"))
        for a, b in zip(old, new)
    )
    total = sum(r["s"] for r in new)
    out = {}
    for label, low, high in (("absent", 0, 0), ("rare", 1, 255), ("frequent", 256, math.inf)):
        times = [[1000 * r["s"] for r in rows if low <= r["count"] <= high] for rows in (old, new)]
        out[label] = {
            "n": len(times[1]),
            "median_ms": list(map(statistics.median, times)),
            "v13_time_share": sum(times[1]) / (1000 * total),
        }
    return out


def fold(terms):
    # Split the unordered set of literals as one unit, even when the written order differs.
    key = json.dumps(terms, ensure_ascii=True, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 5


def alternatives(path):
    sample = json.loads(path.read_text())
    counts = Counter()
    for row in sample:
        if row["cls"] != "alternatives" or row["ic"]:
            continue
        terms = tuple(sorted(set(row["alts"])))
        if 2 <= len(terms) <= 8 and all(
            t and t.isascii() and all(c.isalnum() or c in "_- /" for c in t) for t in terms
        ):
            counts[terms] += 1
    # Diagnostic only: no event sets, timestamps or query strings leave the manifest.
    totals = Counter()
    for i in range(5):
        train = {k: n for k, n in counts.items() if fold(k) != i}
        known = {term for k in train for term in k}
        groups = []
        for k in sorted(train, key=lambda k: (-train[k], k)):
            atoms = set(k)
            if any(atoms <= g for g in groups):
                continue
            candidates = [g for g in groups if g & atoms and len(g | atoms) <= 8]
            if candidates:
                max(candidates, key=lambda g: len(g & atoms)).update(atoms)
            elif len(groups) < 64:
                groups.append(atoms)
        for k, n in counts.items():
            if fold(k) != i:
                continue
            totals["total"] += n
            totals["all_literals_seen"] += n * set(k).issubset(known)
            totals["one_group_covers"] += n * any(set(k) <= g for g in groups)
    return {"sample": len(sample), "unique_eligible_sets": len(counts), **totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=ROOT / "data_root/data/alog/queries_grep.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = dict(cold=cold_counts(), literal_or=alternatives(args.queries))
    encoded = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(encoded)
    else:
        print(encoded, end="")
