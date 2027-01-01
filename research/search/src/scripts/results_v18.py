"""Aggregate two rounds from run_v18.sbatch after verifying the retained IDs and counts.

Run results_v18.py RAW DEST. The output contains per-request durations and aggregate
answer checks. Raw search results and query text stay out of the report files.
"""

import json
import shutil
from statistics import mean, median
from pathlib import Path
from sys import argv
from collections import Counter


def compare(raw, ready=False):
    root = Path(raw)

    def get(n):
        return json.loads((root / (n + ".json")).read_text())

    checked = Counter()
    failed = Counter()
    missing = Counter()

    def check(label, pairs):
        for a, b in pairs:
            checked[label] += 1
            failed[label] += a != b

    for r in (1, 2):
        for name in ("report", "agents", "types", "rx", "report_cold"):
            if not ready and not (root / f"new_{name}{r}.json").exists():
                continue
            a, b = (get(f"{side}_{name}{r}") for side in ("old", "new"))
            if name == "rx":
                check("regex number", ((x[0], y[0]) for x, y in zip(a, b, strict=True)))
                for x, y in zip(a, b, strict=True):
                    if min(x[2], y[2]) < 0:
                        missing["regex"] += 1
                    if max(x[2], y[2]) >= 0:
                        check("regex events", [(x[2], y[2])])
            elif name == "types":
                if not a or a.keys() != b.keys():
                    raise ValueError("Different or missing query groups")
                for k in a:
                    for x, y in zip(a[k], b[k], strict=True):
                        if "error" in x or "error" in y:
                            missing["type errors"] += 1
                        if x.get("gave_up") or y.get("gave_up"):
                            missing["types gave up"] += 1
                        check("type status", [(("error" in x, x.get("gave_up")), ("error" in y, y.get("gave_up")))])
                        if min(x.get("events", -1), y.get("events", -1)) >= 0:
                            check("type events", [(x["events"], y["events"])])
                        else:
                            missing["types without both counts"] += 1
            else:
                for field in ("top", "events", "occ") if name == "agents" else ("count",):
                    check(name + " " + field, ((x[field], y[field]) for x, y in zip(a["rows"], b["rows"], strict=True)))
        if ready or (root / f"cold_kinds{r}.json").exists():
            for k, (a, b) in get(f"cold_kinds{r}").items():
                for x, y in zip(a, b, strict=True):
                    check("cold identifier hashes", [(x[3], y[3])])
                    if min(x[2], y[2]) >= 0:
                        check("cold events", [(x[2], y[2])])
                    else:
                        missing["cold without both counts"] += 1
    return dict(checked=dict(checked), different=dict(failed), unavailable=dict(missing))


def release(raw, dest):
    """Build aggregate files from two rounds of benchmarks. Omit query text, hostnames, IDs and execution plans."""
    raw, dest = Path(raw), Path(dest)

    def read(name):
        return json.loads((raw / (name + ".json")).read_text())

    sides = {"v17": "old", "v18": "new"}
    rounds = (1, 2)

    def runs(side, kind):
        return [read(f"{side}_{kind}{i}") for i in rounds]

    def mid(rows):
        # Aggregate repeated timings only. Require matching case counts and do not publish individual identifiers.
        if isinstance(rows[0], list):
            return [mid(x) for x in zip(*rows, strict=True)]
        if isinstance(rows[0], dict):
            return {
                k: mid([x[k] for x in rows])
                for k in rows[0]
                if k not in {"host", "top", "error"} and not k.startswith("plan_")
            }
        if isinstance(rows[0], float):
            return median(rows)
        return rows[0]

    checks = compare(raw, True)
    expected = {
        "report count": 12000,
        "agents top": 4000,
        "regex number": 1900,
        "report_cold count": 1200,
        "cold identifier hashes": 7200,
    }
    if any(checks["checked"].get(k) != v for k, v in expected.items()):
        raise ValueError(f"Missing requests in the v18 benchmark: {checks}")
    if any(checks["different"].values()) or any(
        checks["unavailable"].get(k) for k in ("regex", "type errors", "types gave up")
    ):
        raise ValueError(checks)
    print(json.dumps(checks))

    def fit(side, i):
        row = read(f"build_{side}{i}")
        return {**row["seconds"], "cpu_seconds": row["cpu"], "peak_gb": row["peak_gb"]}

    pair = {
        "from": "scripts/run_v18.sbatch on 128 CPUs. Order v18, v17, v17, v18.",
        **{v: [fit(o, i) for i in rounds] for v, o in sides.items()},
    }
    result = {"pair": pair, "fit": {k: median(x[k] for x in pair["v18"]) for k in pair["v18"][0]}}
    inputs = set()
    totals = {}
    for version, o in sides.items():
        sizes = sum(int(line.split()[1]) for line in (raw / f"files_{o}.txt").read_text().splitlines())
        totals[version] = sizes
        for i in rounds:
            info = read(f"build_{o}{i}")
            if info["size"] != sizes or info["threads"] != 128:
                raise ValueError("Inconsistent build size or CPU count")
            inputs.add((info["text"], info["events"], info["host"]))
        for name in ("report", "report_cold", "agents", "types"):
            result[("" if o == "new" else "v17_again_") + name] = mid(runs(o, name))
    if len(inputs) != 1:
        raise ValueError("Builds used different hosts or inputs")
    text, events, _ = inputs.pop()

    def opening(o):
        rows = [s for r in runs(o, "open") for s in r]
        return {
            k: [
                round(median(s[k]["s"] for s in rows), 4),
                round(max(s[k]["s"] for s in rows), 4),
                round(median(s[k]["cpu_s"] for s in rows), 4),
            ]
            for k in ("cold", "cached")
        }

    cold = [read(f"cold_kinds{i}") for i in rounds]
    singles = {
        "from": "Two rounds on one host with v17 controls. Opening times in seconds. Cold reads and regular expressions in milliseconds.",
        "text": text,
        "events": events,
        "size": totals,
        "checks": checks,
        "cold": {
            "from": "Median time and pages read",
            **{
                k: {
                    v: [round(median(r[t] for x in cold for r in x[k][j]), 4) for t in (0, 1)]
                    for j, v in enumerate(sides)
                }
                for k in cold[0]
            },
        },
        "regex": {
            "from": "Mean of all regex timings in both rounds",
            **{v: round(mean(row[1] * 1000 for x in runs(o, "rx") for row in x), 3) for v, o in sides.items()},
        },
        "opening": {"from": "Median wall, maximum wall, median CPU", **{v: opening(o) for v, o in sides.items()}},
    }
    result["singles"] = singles
    dest.mkdir(parents=True, exist_ok=True)
    for k, v in result.items():
        (dest / (k + ".json")).write_text(
            json.dumps(v, indent=1 if k in ("singles", "pair", "fit") else None, allow_nan=False) + "\n"
        )
    for o, prefix in (("new", ""), ("old", "v17_again_")):
        shutil.copyfile(raw / f"files_{o}.txt", dest / (prefix + "files.txt"))


if __name__ == "__main__":
    release(*argv[1:])
