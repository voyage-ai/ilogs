"""Recheck archive trials and export aggregate cost and correctness measurements.

Run results_archive18.py ROOT [VARIANT ...] or results_archive18.py ROOT --full in the environment holding
the individual trial outputs. Only aggregate values go to stdout.
"""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def read(p):
    return json.loads(p.read_bytes())


def measure(times):
    a, b = map(sorted, times)
    n = len(a)
    assert n == len(b) > 0 and 0 < min(a[0], b[0]) and max(a[-1], b[-1]) < math.inf
    return dict(n=n, median_us=[median(a), median(b)], p99_us=[a[int(.99*n)], b[int(.99*n)]],
                total_s=[sum(a)/1e6, sum(b)/1e6])


def validate(root, name, known, full=False):
    base = root / ("fullg19" if full else name)
    if full:
        assert name == "gather19"
        assert (base / "rc18.manifest").read_bytes() == (root / "tb18/frozen/rc18.manifest").read_bytes()
    parts = {}
    for marker in base.glob("*/done"):
        p = marker.parent
        k = int((p / "segment").read_text())
        assert k not in parts and marker.read_text().strip() == "done"
        parts[k] = p
    assert set(parts) == ({14, 19} if full else {0, 1, 3, 8}), name
    times = defaultdict(lambda: [[], []])
    reads = [0, 0]
    builds = []
    changes = 0
    for k, p in sorted(parts.items()):
        tag = ("rc18", name)
        logs = list(base.glob("test_*_" + str(k) + ".log"))
        assert len(logs) == 1 and logs[0].read_text().splitlines()[-1] == "done"
        assert "exact-recovery" in logs[0].read_text().splitlines()
        reference, variant = pair = [read(p / f"build_{v}.json") for v in tag]
        for key in ("host", "events", "text", "threads"):
            assert reference[key] == variant[key]
        assert variant["threads"] == (72 if full else 32)
        if full:
            prior = root / "tb18/rc18" / str(k)
            assert (prior / "done").is_file()
            assert (p / "q.sha").read_text().strip() == (prior / "q.sha").read_text().strip()
            assert (p / "order").read_text().split() == list(tag if k % 2 == 0 else tag[::-1])
            control = read(prior / "build_rc18.json")
            for key in ("files", "text", "events", "size"):
                assert reference[key] == control[key]
            for v in tag:
                manifest = (base / (v + ".manifest")).read_bytes()
                assert hashlib.sha256(manifest).hexdigest() == (p / (v + ".sha")).read_text().strip()
        assert reference["files"]["text.bin"] == variant["text"]
        if name in {"solo19", "dict19", "sub19", "sub19x", "combo19", "combo19x"}:
            dictionaries = 0 if name == "solo19" else min(511, math.ceil(variant["text"] / (1 << 26)))
            overhead = 48 + dictionaries * 65536
        else:
            overhead = 40
        assert variant["files"]["text.eix"] == overhead + 8 * variant["events"]
        assert "text.bin" not in variant["files"] and variant["files"]["text.ev"] > 0
        identity = []
        for v, info in zip(tag, pair):
            assert sum(info["files"].values()) == info["size"] and info["seconds"]["all"] > 0
            samples = read(p / (v + ".json"))
            assert samples["engine"] == "ilogs" and len(samples["rows"]) == 2000
            trial = []
            for row in samples["rows"]:
                ids = row["top"]
                assert row["occ"] >= row["events"] >= 0 and len(ids) == min(10, row["events"])
                assert ids == sorted(set(ids), reverse=True) and all(0 <= j < info["events"] for j in ids)
                trial.append((row["occ"], row["events"], ids))
            identity.append(trial)
        assert identity[0] == identity[1]
        if full:
            for engine in ("rc17", "rc18"):
                for repeat in (1, 2):
                    rows = read(prior / f"{engine}_{repeat}.json")["rows"]
                    assert [(r["occ"], r["events"], r["top"]) for r in rows] == identity[0]
        fingerprint = [reference["events"], reference["text"], reference["files"], identity[0]]
        builds.append(pair)
        seeds = {"mix": 39173 if full else 53271, "dev": 516941, "paired": 32619, "cold": 623751 if full else 235397}
        for label, seed in seeds.items():
            data = read(p / (label + ".json"))
            cold = label == "cold"
            assert data["seed"] == seed and data["host"] == reference["host"]
            assert (data["reference"], data["variant"]) == tag
            assert data["rounds"] == (2 if cold else 4) and data["block"] == (1 if cold else 32)
            assert set(data["modes"]) == ({"disk"} if cold else {"ram", "disk"})
            seen = []
            for mode in sorted(data["modes"]):
                group = data["modes"][mode]
                a, b = group["reference"], group["variant"]
                assert a["query_fingerprint"] == b["query_fingerprint"]
                assert a["ndocs"] == b["ndocs"] == reference["events"]
                assert a["cpu"] == b["cpu"] == data["cpu"]
                n = a["queries"]
                assert n == b["queries"] == len(group["clusters"]) == len(group["labels"])
                assert group["optional_count_audit"] and group["equal_answers"] == n * (2 if cold else 5)
                if cold:
                    assert n == 352 and not group["optional_count_changes"]
                else:
                    changes += len(group["optional_count_changes"])
                    for i, epoch, arm, x, y in group["optional_count_changes"]:
                        assert {x, y} == {-1, group["requested_counts"][str(group["clusters"][i])]}
                seen.append((a["query_fingerprint"], group["answer_fingerprint"], group.get("requested_counts")))
                assert len(group["query_ns"]) == 2
                for j, arm in enumerate(group["query_ns"]):
                    for fam, raw in zip(group["labels"], arm, strict=True):
                        assert len(raw) == data["rounds"] and min(raw) > 0
                        times[label + "_" + mode][j].append(median(raw)/1000)
                        if cold and fam in {"rank_popular", "expression_count"}:
                            times[fam][j].append(median(raw)/1000)
                    if cold:
                        sample = group["io_bytes"][j]
                        assert len(sample) == n and all(len(t) == 2 and min(t) >= 0 for t in sample)
                        reads[j] += sum(map(sum, sample))
            assert seen[0] == seen[-1]
            if full and not cold:
                check = "guard" if label == "dev" else label
                previous = read(prior / f"{check}.json")
                for group in previous["modes"].values():
                    assert seen[0] == (group["reference"]["query_fingerprint"], group["answer_fingerprint"],
                                       group.get("requested_counts"))
            fingerprint.append(seen[0])
        assert known.setdefault(k, fingerprint) == fingerprint, (name, k)

    def total(f):
        return [sum(f(pair[i]) for pair in builds) for i in range(2)]

    extra = {}
    if full:
        peaks = [[b["step_peak_bytes"] for b in pair] for pair in builds]
        assert all(0 < n <= 605 * (1 << 30) for values in peaks for n in values)
        extra = dict(peak_bytes=[max(v) for v in zip(*peaks)], optional_count_changes=changes,
                     per_pair=[dict(first="v18" if not k % 2 else "archive", source=pair[0]["text"],
                                    index_bytes=[b["size"] for b in pair], build_s=[b["seconds"]["all"] for b in pair])
                               for k, pair in zip(sorted(parts), builds)])
    return dict(**extra, segments=len(parts), literal_pairs=2000*len(parts), text=total(lambda b:b["text"])[0],
                index_bytes=total(lambda b:b["size"]), build_s=total(lambda b:b["seconds"]["all"]),
                cpu_s=total(lambda b:b["cpu"]), read_bytes=reads,
                timing={k:measure(v) for k,v in sorted(times.items())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("variants", nargs="*", default=[
        "arc19s", "batch19", "gather19", "gather19q", "gather19ql", "solo19", "dict19", "sub19", "sub19x", "combo19", "combo19x"
    ])
    parser.add_argument("--full", action="store_true", help="Check the two complete segments with batched templates")
    args = parser.parse_args()
    checks = {}
    if args.full:
        results = validate(args.root, "gather19", checks, True)
    else:
        results = {key:validate(args.root, key, checks) for key in args.variants}
    print(json.dumps(results, indent=2, allow_nan=False))
