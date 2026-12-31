"""Verify individual build changes on the development segments and export aggregates.

Run with the root containing stage17, early17, cols17 and the earlier tb16 comparison.
"""

from pathlib import Path
from statistics import median
import argparse
import json
import math


def load(path):
    return json.loads(path.read_bytes())


def answers(path, count):
    rows = load(path)["rows"]
    assert len(rows) == 2000
    for x in rows:
        top = x["top"]
        assert x["occ"] >= x["events"] >= 0
        assert top == sorted(set(top), reverse=True) and len(top) == min(10, x["events"])
        assert all(0 <= d < count for d in top)
    return [(x["occ"], x["events"], x["top"]) for x in rows]


def pair(builds, threads):
    a, b = builds
    assert a["threads"] == b["threads"] == threads
    assert all(a[k] == b[k] for k in ("host", "text", "events"))
    assert all(x["size"] == sum(x["files"].values()) and x["seconds"]["all"] > 0 and x["cpu"] > 0 for x in builds)
    return dict(
        text=a["text"],
        events=a["events"],
        size=[x["size"] for x in builds],
        cpu=[x["cpu"] for x in builds],
        wall=[x["seconds"]["all"] for x in builds],
    )


def opens(folder, arms, count, reps):
    def point(arm, mode, i):
        b = load(folder / f"{arm}_open_{mode}_{i}.json")
        assert b["ndocs"] == count and b["mode"] == mode and 0 < b["seconds"] < math.inf
        return b

    result = {}
    for mode in ("ram", "disk"):
        for key in ("seconds", "RssAnon", "RssFile"):
            result[mode + "_" + key] = [median(point(v, mode, i)[key] for i in reps) for v in arms]
    return result


def full(root, kind, array, segments):
    result = {}
    for k in segments:
        base = root / kind
        prefix = "full" if kind == "cols17" else "test"
        log = (base / f"{prefix}_{array}_{k}.log").read_text().splitlines()
        assert log[-1] == "done" and "2000 queries matched" in log
        n, job, *_ = log[0].split()
        assert int(n) == k and log[2] == ("held base" if k % 2 else "base held")
        assert ("10 files matched" if kind == "early17" else "9 files matched") in log
        folder = base / job
        names = ("base", "held")
        a, b = [load(folder / f"{v}.json") for v in names]
        out = pair([a, b], 88)
        original = root / "tb16/bench/ilogs" / str(k)
        known = load(original / "build_rc16c.json")
        assert known["events"] == out["events"] and known["text"] == out["text"]
        ref = answers(original / "rc16c_1.json", out["events"])
        assert all(answers(folder / f"queries_{v}.json", out["events"]) == ref for v in names)
        out["step"] = [x["seconds"]["prepare" if kind == "stage17" else "open"] for x in (a, b)]
        out["peak"] = [max(row[4] + row[5] for row in x["memory"]) for x in (a, b)]
        assert min(out["peak"]) > 0
        if kind != "cols17":
            assert a["size"] == b["size"]
        else:
            assert "both columns exact" in log
            out["startup"] = opens(folder, names, out["events"], [1, 2])
        result[k] = out
    return result


def small(root):
    results = []
    paths = sorted((root / "cols17").glob("test_2732253_*.log"))
    assert [int(x.stem.rsplit("_", 1)[1]) for x in paths] == [0, 2, 3, 5]
    for path in paths:
        log = path.read_text().splitlines()
        assert log[-1] == "done" and "columns exact" in log and "paired 2000 exact" in log
    for file in sorted((root / "cols17").glob("*/build_dev17q.json")):
        folder = file.parent
        names = ("dev17p", "dev17q")
        a, b = [load(folder / f"build_{v}.json") for v in names]
        out = pair([a, b], 32)
        assert answers(folder / "dev17p.json", out["events"]) == answers(folder / "dev17q.json", out["events"])
        out["columns"] = [
            sum(x["files"][f"{v}.{ext}"] for v in ("scores", "cols")) for x, ext in ((a, "bin"), (b, "zcol"))
        ]
        out["startup"] = opens(folder, names, out["events"], range(1, 4))
        out["latency"] = {}
        for workload, seed in (("paired", 32619), ("mix", 53271)):
            trial = load(folder / f"{workload}.json")
            assert trial["rounds"] == 4 and trial["seed"] == seed
            assert trial["reference"] == names[0] and trial["variant"] == names[1]
            identities = []
            for mode in ("ram", "disk"):
                run = trial["modes"][mode]
                m = run["metrics"]["all"]
                n = len(run["labels"])
                assert m["n"] == n and n > 0 and run["equal_answers"] == 5 * n
                assert run["reference"]["ndocs"] == run["variant"]["ndocs"] == out["events"]
                assert run["reference"]["query_fingerprint"] == run["variant"]["query_fingerprint"]
                identities.append((run["reference"]["query_fingerprint"], run["answer_fingerprint"]))
                out["latency"][workload + "_" + mode] = dict(
                    n=n, p50=m["p50"][2], p99=m["p99"][2], total=m["sum_ratio"]
                )
            assert identities[0] == identities[1]
        results.append(out)
    assert len(results) == len(set(x["events"] for x in results)) == 4
    return results


def report(root, large_columns=False):
    data = dict(
        stage=full(root, "stage17", 2732103, [1, 4]), early=full(root, "early17", 2732193, [2, 5]), columns=small(root)
    )
    if large_columns:
        data["large_columns"] = full(root, "cols17", 2732272, [4])[4]
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--large-columns", action="store_true")
    args = parser.parse_args()
    print(json.dumps(report(args.root, args.large_columns), indent=2))
