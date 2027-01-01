"""Validate paired trials of input expansion and v18 preparation with warm compressed inputs.

Run results_stage18.py ROOT stage19 [stage19b]. Each campaign contains six full
segments and rotates the three schedules through all six orders. Only aggregates
leave the experiment. These clocks cover two steps, not complete builds.
"""
import argparse
import hashlib
import itertools
import json
import math
import re
from pathlib import Path
from statistics import median


SEGMENTS = (0, 1, 3, 5, 6, 8)
MODES = ("disk", "ram", "overlap")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(root, folder, known):
    rows = {}
    expected = [digest(root / "tb18/frozen/rc18.manifest"), digest(folder / "stage.py")]
    for completed in folder.glob("*/done.json"):
        p = completed.parent
        k = int((p / "segment").read_text())
        assert k in SEGMENTS and k not in rows
        d = rows[k] = read(completed)
        assert (p / "inputs.sha").read_text().splitlines() == expected
        raw = read(root / "tb16/inputs" / str(k) / "ready.json")
        prior = read(root / "tb18/rc18" / str(k) / "build_rc18.json")
        assert raw["historical_match"] and raw["bytes"] == d["source"]
        assert d["events"] == prior["events"] == raw["docs"] + (k == 0)
        assert len(raw["files"]) == d["files"] and sum(raw["files"].values()) == d["expanded"]
        assert (d["threads"], d["decoders"]) == (32, 12)
        assert set(d["stats"]) == set(MODES) and list(d["stats"]) == d["order"]
        for mode, record in d["stats"].items():
            duration = record["wall_s"]
            assert 0 < duration < math.inf and 0 < record["cpu_s"] < math.inf
            if mode == "overlap":
                assert record["stage_s"] is None and 0 < record["expanded_limit"] <= 48_000_000_000
            else:
                assert 0 < record["stage_s"] < duration and record["expanded_limit"] == d["expanded"]
            mem = read(p / (mode + ".mem"))
            assert mem["samples"] > 0 and 0 < mem["peak_anon_shared_bytes"] == record["peak_bytes"]
            manifest = p / (mode + ".manifest")
            assert known.setdefault(k, digest(manifest)) == digest(manifest)
            files = read(manifest)
            assert len(files) == d["outputs"] == len(set(f[0] for f in files))
            assert all(n >= 0 and re.fullmatch("[0-9a-f]{64}", h) for _, n, h in files)
            def size(ext):
                return sum(n for name, n, _ in files if name.endswith(ext))

            assert size(".text") == prior["text"]
            assert size(".doff") == size(".moff") == 8 * prior["events"]
            assert size(".meta") > 0
    assert sorted(rows) == list(SEGMENTS)
    assert set(tuple(v["order"]) for v in rows.values()) == set(itertools.permutations(MODES))

    def field(key):
        return sum(r[key] for r in rows.values())

    def summarize(mode):
        values = [rows[k]["stats"][mode] for k in SEGMENTS]
        relative = [v["wall_s"] / rows[k]["stats"]["disk"]["wall_s"] for k, v in zip(SEGMENTS, values)]
        return dict(wall_s=sum(v["wall_s"] for v in values),
                    cpu_s=sum(v["cpu_s"] for v in values),
                    median_ratio_to_disk=median(relative), faster=sum(r < 1 for r in relative),
                    peak_bytes=max(v["peak_bytes"] for v in values),
                    max_expanded_bytes=max(v["expanded_limit"] for v in values),
                    stage_s=None if mode == "overlap" else sum(v["stage_s"] for v in values))

    return dict(segments=len(rows), events=field("events"), source=field("source"), expanded=field("expanded"),
                inputs=field("files"), checked_files=field("outputs"), stats={m:summarize(m) for m in MODES}), rows


def export(root, names):
    known = {}
    trials, orders = [], []
    for name in names:
        summary, rows = validate(root, root / name, known)
        trials.append(summary)
        orders.append([rows[k]["order"] for k in SEGMENTS])
    if len(names) == 2:
        assert orders[0] == [order[::-1] for order in orders[1]]
        assert {k:v for k,v in trials[0].items() if k != "stats"} == {k:v for k,v in trials[1].items() if k != "stats"}
    return trials


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("campaigns", nargs="+")
    args = parser.parse_args()
    assert args.campaigns in (["stage19"], ["stage19b"], ["stage19", "stage19b"])
    print(json.dumps(export(args.root, args.campaigns), indent=2, allow_nan=False))
