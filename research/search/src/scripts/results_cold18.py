"""Verify the two cold-search rounds for v17 and v18, then print aggregate metrics only.

python3 results_cold18.py RAW > cold.json
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median, mean

KINDS = {
    "count": "Plain count", "newest": "Plain newest",
    "newest, tool": "Newest by tool", "newest, error": "Newest by error",
    "newest, days": "Newest by date", "newest, session": "Newest by session",
    "count, tool": "Count by tool", "absent count": "Missing string count",
    "two": "Both strings, newest", "two count": "Both strings, count",
    "any": "Any string, newest", "any count": "Any string, count"
}


def require(ok):
    if not ok:
        raise ValueError("A required comparison failed.")


def metric(a, b):
    return [round(a, 5), round(b, 5), round((b / a - 1) * 100, 2) if a else None]


def p99(v):
    return sorted(v)[int(len(v) * .99)]


def latencies(samples):
    old, new = samples
    require(len(old) == len(new) and all(0 < x < math.inf for s in samples for x in s))
    return dict(median_ms=metric(median(old), median(new)), p99_ms=metric(p99(old), p99(new)),
                mean_ms=metric(mean(old), mean(new)))


def summarize(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())
    sides, rounds = ("old", "new"), (1, 2)
    keys, literal = set(), []
    for side in sides:
        sizes = {name: int(size) for name, size in map(str.split, (root / f"files_{side}.txt").read_text().splitlines())}
        times = []
        for rnd in rounds:
            b = read(f"build_{side}{rnd}")
            require(b["threads"] == 128 and b["size"] == sum(sizes.values()) and b["files"] == sizes)
            keys.add((b["text"], b["events"], b["host"]))
            d = read(f"{side}_report_cold{rnd}")
            require(d["engine"] == "ilogs" and d["mode"] == "cold" and d["host"] == b["host"])
            rows = d["rows"]
            require(len(rows) == 600)
            signature = [(r["cls"], r["len"], r["count"]) for r in rows]
            if side == "old" and rnd == 1:
                shared = signature
            require(shared == signature)
            times.append([r["s"] * 1000 for r in rows])
        literal.append([mean(pair) for pair in zip(*times)])
    require(len(keys) == 1)
    runs = [read(f"cold_kinds{r}") for r in rounds]
    require(all(set(run) == set(KINDS) for run in runs))
    verified = counts = 0
    groups = {}
    for k, label in KINDS.items():
        data = [run[k] for run in runs]
        require(all(len(pair) == 2 and all(len(x) == 300 for x in pair) for pair in data))
        for pair in data:
            for old, new in zip(*pair):
                require(old[3] == new[3] and min(old[1], new[1]) >= 0)
                verified += 1
                if min(old[2], new[2]) >= 0:
                    require(old[2] == new[2])
                    counts += 1
        times = [[r[0] for pair in data for r in pair[j]] for j in (0, 1)]
        pages = [[r[1] for pair in data for r in pair[j]] for j in (0, 1)]
        round_change = [metric(*(median(x[0] for x in arm) for arm in pair))[2] for pair in data]
        slower = sum(a < b for a, b in zip(*times)) / len(times[0])
        groups[label] = dict(**latencies(times), median_4KiB_pages=metric(*map(median, pages)),
                             mean_4KiB_pages=metric(*map(mean, pages)),
                             median_pct_by_round=round_change, v18_slower_pct=round(100 * slower, 1))
    require(verified == 7200)
    return dict(
        basis="Triples give v17, v18 and relative change in percent. Positive values mean longer times or more reads.",
        method="Two rounds on one input. Literal count averages each request across rounds before computing percentiles. Family summaries pool both rounds, 300 cases each. p99 uses sorted index floor(0.99 n). Pages use process read_bytes divided by 4096.",
        checks=dict(paired_literal_counts=1200, matching_result_list_hashes=verified,
                    matching_available_counts=counts, unavailable_paired_counts=verified-counts),
        literal_count=latencies(literal), families=groups,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.raw), indent=2, allow_nan=False))
    except (OSError, IndexError, TypeError, ValueError, KeyError, ArithmeticError):
        parser.error("Cold-search controls are missing, incomplete or inconsistent.")


if __name__ == "__main__":
    main()
