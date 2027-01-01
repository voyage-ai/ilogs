"""Validate fresh v17 and candidate pairs on individual segments, then export only aggregate statistics.
Run results_tb18.py ROOT CANDIDATE or add --check K to validate an individual segment before marking it done.
"""

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def read(file):
    return json.loads(file.read_bytes())


def verify_answers(rows, events):
    assert len(rows) == 2000
    for row in rows:
        top = row["top"]
        assert row["occ"] >= row["events"] >= 0
        assert top == sorted(set(top), reverse=True)
        assert len(top) == min(10, row["events"]) and all(0 <= x < events for x in top)
        assert all(0 < row[f] < math.inf for f in ("events_s", "count_s"))
    return [(x["occ"], x["events"], x["top"]) for x in rows]


def paired(folder, variant, name, events, output, host, families, startup):
    trial = read(folder / f"{name}.json")
    assert trial["reference"] == "rc17" and trial["variant"] == variant
    assert trial["seed"] == ({"paired": 32619, "mix": 39173, "guard": 516941}[name])
    assert trial["rounds"] == 4 and set(trial["modes"]) == {"ram", "disk"}
    assert trial["host"] == host and trial["block"] == 32 and trial["rank"] == (name in ("mix", "guard"))
    identity = []
    changes = 0
    for mode, run in trial["modes"].items():
        a, b = run["reference"], run["variant"]
        assert a["ndocs"] == b["ndocs"] == events
        assert a["query_fingerprint"] == b["query_fingerprint"] and a["cpu"] == b["cpu"]
        assert a["cpu"] == b["cpu"] == trial["cpu"]
        for j, sample in enumerate((a, b)):
            for field in ("open_s", "peak_open_rss_kib"):
                z = sample[field]
                assert 0 < z < math.inf
                startup[mode + "_" + field][j].append(z)
        n = a["queries"]
        assert n == b["queries"] == len(run["labels"]) == len(run["clusters"])
        assert run["equal_answers"] == 5 * n and len(run["query_ns"]) == 2
        if name == "paired":
            assert 1280 <= n <= 3840 and n % 8 == 0
        elif name == "guard":
            assert n == 360 and Counter(run["labels"]) == {"rank_k" + str(k): 40 for k in (1,10,50,63,64,65,500,1000,1025)}
        else:
            assert 480 <= n <= 1680
        identity.append((a["query_fingerprint"], run["answer_fingerprint"]))
        assert run["optional_count_audit"] is True
        assert run["blocks"] == 5 * ((n + 31) // 32)
        counts = run["requested_counts"]
        labels, clusters = run["labels"], run["clusters"]
        expected = set()
        for i, (label, cluster) in enumerate(zip(labels, clusters, strict=True)):
            if label.startswith("rank_"):
                assert name in ("mix", "guard") and str(cluster) not in counts
            elif label.endswith("_count"):
                assert labels[i + 1] == label[:-6] + "_newest" and clusters[i + 1] == cluster
                assert str(cluster) not in expected and 0 <= counts[str(cluster)] <= events
                expected.add(str(cluster))
            else:
                assert label.endswith("_newest") and i and labels[i - 1] == label[:-7] + "_count"
        assert set(counts) == expected
        seen, first = set(), {}
        for i, epoch, arm, x, y in run["optional_count_changes"]:
            assert 0 <= i < n and -1 <= epoch < 4 and arm in (0, 1)
            assert (i, epoch, arm) not in seen and first.setdefault(i, x) == x
            seen.add((i, epoch, arm))
            assert labels[i].endswith("_newest") and {x, y} == {-1, counts[str(clusters[i])]}
            changes += 1
        for j, series in enumerate(run["query_ns"]):
            assert len(series) == n and all(len(v) == 4 and 0 < min(v) <= max(v) < math.inf for v in series)
            samples = [median(v) / 1000 for v in series]
            output[name + "_" + mode][j].extend(samples)
            for label, z in zip(run["labels"], samples, strict=True):
                assert re.fullmatch("[a-z0-9_]+", label)
                families[name + "_" + mode + "/" + label][j].append(z)
    assert identity[0] == identity[1]
    for key in ("labels", "clusters", "requested_counts"):
        assert trial["modes"]["disk"][key] == trial["modes"]["ram"][key]
    return changes


def check(root, variant, k, completed=True):
    old = root / "tb16"
    original = old / "bench/ilogs" / str(k)
    raw = read(old / "inputs" / str(k) / "ready.json")
    p = root / "tb18" / variant / str(k)
    if completed:
        assert (p / "done").read_text().strip().isdigit()
    assert 0 <= k < 21 and raw["historical_match"]
    assert ("aaa_newline.jsonl" in raw["files"]) == (k == 0)
    docs = raw["docs"] + (k == 0)
    text = raw["bytes"] + docs + (k == 0)
    digest = (p / "q.sha").read_text().strip()
    assert len(digest) == 64 and digest == (original / "q.sha").read_text().strip()
    versions = ["rc17", variant]
    assert (p / "order").read_text().split() == (versions if k % 2 else versions[::-1])
    stamp = [digest]
    ref = verify_answers(read(original / "rc16c_1.json")["rows"], docs)
    assert ref == verify_answers(read(original / "rc16c_2.json")["rows"], docs)
    times = defaultdict(lambda: [[], []])
    startup = defaultdict(lambda: [[], []])
    families = defaultdict(lambda: [[], []])
    builds = []
    for j, v in enumerate(versions):
        manifest = (root / "tb18/frozen" / f"{v}.manifest").read_bytes()
        assert hashlib.sha256(manifest).hexdigest() == (p / f"{v}.manifest.sha").read_text().strip()
        stamp.append((p / f"{v}.sha").read_text())
        assert all(
            line.replace("  ilogs_", "  ilogs_search/build/ilogs_") in manifest.decode().splitlines()
            for line in stamp[-1].splitlines()
        )
        b = read(p / f"build_{v}.json")
        assert b["text"] == text and b["events"] == docs and b["threads"] == 88
        assert b["files"]["text.bin"] == text and b["size"] == sum(b["files"].values())
        assert re.fullmatch("[a-f0-9]{64}  ilogs_build2\n[a-f0-9]{64}  ilogs_search[.][^/\n]+[.]so\n", stamp[-1])
        assert {
            "scores.txt",
            "sums.bin",
            "cols.txt",
            "best.bin",
            "route.bin",
            "sets.bin",
            "rows.bin",
            "open.bin",
        } <= set(b["files"])
        for name in ("cols", "scores"):
            assert sum(name + ext in b["files"] for ext in (".bin", ".zcol")) == 1
        assert not any(f.endswith((".tmp", ".packed", ".cstage")) for f in b["files"])
        assert min(b["seconds"]["all"], b["cpu"], b["peak_gb"]) > 0
        if not j:
            archive = root / "tb17/rc17" / str(k)
            assert (archive / "done").is_file() and digest == (archive / "q.sha").read_text().strip()
            prior = read(archive / "build_rc17.json")
            assert b["size"] == prior["size"] and b["files"] == prior["files"]
            for name in ("paired", "mix"):
                archive_modes = read(archive / f"{name}.json")["modes"]
                new_modes = read(p / f"{name}.json")["modes"]
                for mode in ("ram", "disk"):
                    before, after = archive_modes[mode], new_modes[mode]
                    assert before["reference"]["query_fingerprint"] == after["reference"]["query_fingerprint"]
                    assert before["requested_counts"] == after["requested_counts"]
                    assert before["answer_fingerprint"] == after["answer_fingerprint"]
        builds.append(b)
        x, y = [read(p / f"{v}_{r}.json")["rows"] for r in (1, 2)]
        assert verify_answers(x, docs) == verify_answers(y, docs) == ref
        for f in ("events_s", "count_s"):
            times[f[:-2]][j].extend((a[f] + b[f]) * 5e5 for a, b in zip(x, y, strict=True))
    assert builds[0]["host"] == builds[1]["host"] and stamp[1] != stamp[2]
    changes = sum(
        paired(p, variant, name, docs, times, builds[0]["host"], families, startup) for name in ("paired", "mix", "guard")
    )
    return dict(
        source=raw["bytes"],
        events=docs,
        source_events=raw["docs"],
        text=text,
        stamp=stamp,
        builds=builds,
        times=times,
        families=families,
        startup=startup,
        optional_count_changes=changes,
    )


def summarize(rows):
    def totals(items):
        return [sum(v) for v in zip(*items, strict=True)]

    def values(f):
        return [[f(b) for b in row["builds"]] for row in rows]

    def metric(f):
        sample = values(f)
        ratios = [b / a for a, b in sample]
        return dict(
            total=totals(sample),
            improved=sum(b < a for a, b in sample),
            median_ratio=median(ratios),
            min_ratio=min(ratios),
            max_ratio=max(ratios),
        )

    def latency(name, source="times"):
        samples = [sorted(t for row in rows if name in row[source] for t in row[source][name][j]) for j in range(2)]
        n = len(samples[0])
        assert n == len(samples[1]) and n > 0
        return dict(
            n=n,
            median_us=[median(s) for s in samples],
            p99_us=[s[int(n * 0.99)] for s in samples],
            total_s=[sum(s) / 1e6 for s in samples],
        )

    files = [sum((Counter(row["builds"][i]["files"]) for row in rows), Counter()) for i in range(2)]

    def startup(name):
        return [median(t for row in rows for t in row["startup"][name][j]) for j in range(2)]

    memory = {}
    for field in ("step_peak_bytes", "step_shmem_bytes"):
        if all(b.get(field) is not None for r in rows for b in r["builds"]):
            pairs = values(lambda b: b[field])
            memory[field] = dict(maximum=[max(col) for col in zip(*pairs)], median=[median(col) for col in zip(*pairs)])
    return dict(
        segments=len(rows),
        source=sum(r["source"] for r in rows),
        events=sum(r["events"] for r in rows),
        bytes=metric(lambda b: b["size"]),
        wall_s=metric(lambda b: b["seconds"]["all"]),
        cpu_s=metric(lambda b: b["cpu"]),
        peak_gb=[max(col) for col in zip(*values(lambda b: b["peak_gb"]))],
        files=files,
        optional_count_changes=sum(row["optional_count_changes"] for row in rows),
        times={k: latency(k) for k in sorted(rows[0]["times"])},
        families={k: latency(k, "families") for k in sorted(set().union(*(r["families"] for r in rows)))},
        prepare_s=metric(lambda b: b["seconds"]["prepare"]),
        startup={k: startup(k) for k in rows[0]["startup"]},
        memory=memory,
    )


def length_groups(rows):
    """Sensitivity to input mix. Rank whole segments, keeping the same pairs for both versions."""
    ordered = sorted(rows, key=lambda r: r["source"] / r["source_events"])
    assert len(ordered) == 21 and sum(r["source_events"] for r in ordered) == 4554170930
    groups = []
    for i in range(0, len(ordered), 7):
        batch = ordered[i:i + 7]

        def totals(f):
            return [sum(f(r["builds"][j]) for r in batch) for j in range(2)]

        groups.append(dict(
            segments=len(batch), source=sum(r["source"] for r in batch),
            events=sum(r["source_events"] for r in batch), index=totals(lambda b: b["size"]),
            cpu_s=totals(lambda b: b["cpu"]), wall_s=totals(lambda b: b["seconds"]["all"]),
        ))
    return groups


def export(root, variant):
    rows = [check(root, variant, k) for k in range(21)]
    assert all(r["stamp"] == rows[0]["stamp"] for r in rows)
    assert sum(r["source"] for r in rows) == 1011494684966
    assert sum(r["events"] for r in rows) == 4554170931
    for r in rows:
        for b in r["builds"]:
            assert 0 <= b["step_shmem_bytes"] <= b["step_peak_bytes"] <= (629 << 30)
    staged = 0
    for k in range(len(rows)):
        source = root / "tb16/inputs" / str(k)
        sizes = read(source / "ready.json")["files"]
        assert {p.name[:-4] for p in source.glob("*.jsonl.zst")} == sizes.keys()
        assert all(n > 0 for n in sizes.values())
        staged += sum(sizes.values())
    return dict(
        staged_jsonl_bytes=staged,
        length_groups=length_groups(rows),
        all=summarize(rows),
        development=summarize(rows[:9]),
        transfer=summarize(rows[9:]),
        last_pair=summarize(rows[-1:]),
        candidate_first=summarize(rows[::2]),
        baseline_first=summarize(rows[1::2]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("variant")
    parser.add_argument("--check", type=int)
    args = parser.parse_args()
    if args.check is not None:
        sample = check(args.root, args.variant, args.check, completed=False)
        print("verified", args.check, sample["events"], sample["optional_count_changes"])
    else:
        print(json.dumps(export(args.root, args.variant), indent=2))
