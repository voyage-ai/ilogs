"""Recheck the paired development series and export only aggregate measurements.

Pass the private directory of recorded trials as ROOT. No query text, answers,
paths, machine identifiers or scheduler IDs are written to the published JSON.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median


# Each key names an experiment, never a user, query, or machine.
TRIALS = {
    "backtest17": "Backward references in event sets",
    "comb17": "Combined event sets and row codecs",
    "comb17c": "Add ranked tiers and vectorized columns",
    "comb17d": "Add compact word tables and shape partitions",
    "comb17rev": "Same combination, reversed order",
    "tierkey17": "Narrow counts and accumulator",
    "shortdir17": "Shorter offset directory",
    "comb17e": "Extra row and table changes",
    "comb17f": "Streaming rows and smaller anchors",
    "comb17fr": "Same streaming combination, reversed order",
    "comb17g": "Additional shared lists",
    "arc17f": "Map compressed events",
    "pieces17": "Copy several passages per event",
    "mixed17": "Passages, mixed request sample",
    "comb17h": "Compressed events with shared tables",
    "cold17h": "Same candidate on separate cold inputs",
    "xor17": "Fold three key bits by XOR",
    "side17": "Drop three key bits",
    "shelf17": "Fold keys only beyond rank 8,192",
    "hotdir17": "Resident event directory",
    "direct17i": "Revised archive access",
    "raw17i": "Keep plain text with revised tables",
    "scale17i": "Archive on complete segments",
    "raw17j": "List aliases and packed offsets",
    "scale17j": "Plain text on complete segments",
    "repeat17j": "Cold repeat with new requests",
    "exact17j": "Cold repeat with the original requests",
    "thin17": "Inline sparse ranking entries",
    "raw17k": "Directory aliases for event sets",
    "raw17l": "Alternative set references",
    "raw17n": "Dynamic row scheduling",
    "cols17": "Compress columns and scores",
    "tile18-10": "1 KiB tiles on aligned pages",
    "tile18-11": "2 KiB tiles on aligned pages",
    "few18": "Raise listing threshold to 96",
    "few18b": "Probe suffixes after pruning",
    "few18c": "Keep threshold 32 up to depth 10, then use 96",
    "dev18a": "One-hop suffix sharing and query limits",
    "dev18b": "Combined row and trigram changes",
    "ahead18": "Earlier parallel work",
    "raw18": "Unchanged control after stale compilation",
    "raw18a": "Enable sharing for raw event sets",
    "alias19": "Exact event copies, resident directory",
    "arc19x": "Exact event copies, mapped directory",
    "arc19b": "Templates within 1,536 bytes",
    "arc19s": "Full template search",
    "batch19": "Batch expression candidates",
    "batch19x": "Batch candidates, exact copies only",
    "batch19l": "Add event-list lookups",
    "gather19": "Batch template dependencies",
    "gather19p": "Restrict copies to longer passages",
    "gather19t": "Prefer nearby templates",
    "gather19q": "Limit literal reads",
    "gather19ql": "Also allow list search",
    "fullg19": "Template batching on complete segments",
    "solo19": "LZ4 per event",
    "dict19": "Add local dictionaries",
    "sub19": "Cap compressed event length",
    "sub19x": "Cap copy count and require space savings",
    "combo19": "Templates and LZ4 up to 2 KiB",
    "combo19x": "Templates and LZ4 up to 640 bytes",
}


def read(path):
    return json.loads(path.read_bytes())


def answers(path, events):
    values = read(path)["rows"]
    assert len(values) == 2000
    for r in values:
        assert 0 <= r["events"] <= min(events, r["occ"])
        assert len(r["top"]) == min(10, r["events"])
        assert sorted(set(r["top"]), reverse=True) == r["top"]
        assert all(0 <= v < events for v in r["top"])
    return [(r["occ"], r["events"], r["top"]) for r in values]


def summarize(values):
    left, right = map(sorted, values)
    n = len(left)
    assert n > 0 and len(right) == n
    return dict(n=n, median_us=[median(a) for a in (left, right)],
                p99_us=[a[int(n * .99)] for a in (left, right)],
                total_s=[sum(a) / 1e6 for a in (left, right)])


def check(root, key):
    pairs, identity, changes, literals = [], set(), 0, 0
    legacy = 0
    times = defaultdict(lambda: [[], []])
    samples = set()
    folder, _, shift = key.partition("-")
    for p in sorted((root / folder).iterdir()):
        if not p.name.isdigit() or not p.is_dir():
            continue
        if shift and (p / "done").read_text().split()[-1] != shift:
            continue
        files = [label for label in ("paired", "mix", "cold", "dev") if (p / (label + ".json")).exists()]
        if not files:
            continue
        named = read(p / (files[0] + ".json"))
        arms = named["reference"], named["variant"]
        a, b = [read(p / f"build_{v}.json") for v in arms]
        assert all(a[x] == b[x] for x in ("host", "threads", "text", "events"))
        for v in (a, b):
            assert sum(v["files"].values()) == v["size"] and min(v["cpu"], v["seconds"]["all"]) > 0
        identity.add((*arms, a["threads"]))
        assert (a["events"], a["text"]) not in samples
        samples.add((a["events"], a["text"]))
        pairs.append((a, b))
        if any((p / f"{arm}.json").is_file() for arm in arms):
            x, y = (answers(p / f"{arm}.json", a["events"]) for arm in arms)
            assert x == y
            literals += len(x)
        for label in files:
            data = read(p / (label + ".json"))
            assert (data["reference"], data["variant"]) == arms
            assert data["host"] == a["host"]
            assert set(data["modes"]) == ({"disk"} if label == "cold" else {"ram", "disk"})
            for mode, group in data["modes"].items():
                x, y = group["reference"], group["variant"]
                assert x["query_fingerprint"] == y["query_fingerprint"] and x["query_fingerprint"]
                n = x["queries"]
                assert n == y["queries"] == len(group["labels"])
                assert x["ndocs"] == y["ndocs"] == a["events"]
                assert group["equal_answers"] == n * (data["rounds"] + (label != "cold"))
                optional = group.get("optional_count_changes", [])
                if optional:
                    assert isinstance(optional, list) and group["optional_count_audit"]
                    for i, epoch, arm, left, right in optional:
                        assert min(left, right) == -1 and max(left, right) >= 0
                        if "requested_counts" in group:
                            requested = group["requested_counts"][str(group["clusters"][i])]
                            assert {left, right} == {-1, requested}
                        else:
                            assert group["labels"][i].endswith("_newest")
                            legacy += 1
                    changes += len(optional)
                assert len(group["query_ns"]) == 2
                for j, arm in enumerate(group["query_ns"]):
                    assert len(arm) == n
                    for row in arm:
                        assert len(row) == data["rounds"] and 0 < min(row) <= max(row) < math.inf
                        times[label + "_" + mode][j].append(median(row) / 1000)
    short = {"comb17": 3, "backtest17": 2, "scale17i": 2, "scale17j": 2, "fullg19": 2,
             "exact17j": 1, "repeat17j": 1, "tile18-10": 2, "tile18-11": 2}
    assert len(identity) == 1 and len(pairs) == short.get(key, 4), key
    assert literals == (0 if key in ("comb17", "backtest17") else 2000 * len(pairs))
    ref, candidate, threads = identity.pop()

    def totals(fn):
        return [sum(fn(p[j]) for p in pairs) for j in (0, 1)]

    return dict(trial=TRIALS[key], reference=ref, candidate=candidate, pairs=len(pairs), threads=threads,
                text=sum(a["text"] for a, b in pairs), index_bytes=totals(lambda b: b["size"]),
                build_s=totals(lambda b: b["seconds"]["all"]), cpu_s=totals(lambda b: b["cpu"]),
                literal_pairs=literals, optional_count_changes=changes, without_explicit_count=legacy,
                times={k: summarize(v) for k, v in times.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Validation requires assertions")
    print(json.dumps({key: check(args.root, key) for key in TRIALS}, indent=2, allow_nan=False))
