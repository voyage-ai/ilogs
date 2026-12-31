"""Summarize verified paired 21-segment builds. Input is the private experiment root.
Run results_tb16.py ROOT. ROOT/inputs/K/ready.json has original bytes, docs,
sessions and historical_match. ROOT/bench/ilogs/K holds q.sha (SHA-256 of
bench_base.py q.bin), build_TAG.json (build_watch.py), TAG_1.json and
TAG_2.json (bench_base.py ilogs). TAG is control15 or rc16c. Even segments
build rc16c first. The first segment includes the extra synthetic newline.
Only aggregate statistics are written to stdout.
"""
import json
from collections import Counter
from pathlib import Path
from statistics import median
import sys


def percentiles(rows):
    times = sorted(rows)
    return [median(times), times[int(len(times) * .99)]]


def summarize(root):
    folder = root / "bench" / "ilogs"

    def read(p):
        return json.loads(p.read_bytes())

    def answers(rows):
        return [(r["occ"], r["events"], r["top"]) for r in rows]

    result = {}
    builds = {}
    digest = (folder / "0/q.sha").read_text().strip()
    assert len(digest) == 64 and int(digest, 16)
    inputs = [read(root / "inputs" / str(k) / "ready.json") for k in range(21)]
    assert all(d["historical_match"] for d in inputs)
    result.update(segments=len(inputs), source=sum(x["bytes"] for x in inputs), events=sum(x["docs"] for x in inputs),
                  sessions=sum(x["sessions"] for x in inputs))
    for version, tag in [("v15", "control15"), ("v16", "rc16c")]:
        builds[version] = []
        timings = {"count_s": [], "events_s": []}
        for k, raw in enumerate(inputs):
            d = folder / str(k)
            assert (d / "q.sha").read_text().strip() == digest
            b = read(d / f"build_{tag}.json")
            assert b["events"] == raw["docs"] + (k == 0) and b["text"] == raw["bytes"] + raw["docs"] + 2 * (k == 0)
            assert b["size"] == sum(b["files"].values()) and b["threads"] == 128
            builds[version].append(b)
            first, second = [read(d / f"{tag}_{r}.json")["rows"] for r in (1, 2)]
            assert len(first) == 2000 and answers(first) == answers(second)
            if version == "v16":
                assert answers(first) == answers(read(d / "control15_1.json")["rows"])
            for f in timings:
                timings[f].extend((x[f] + y[f]) / 2 for x, y in zip(first, second, strict=True))
        runs = builds[version]
        files = sum((Counter(b["files"]) for b in runs), Counter())
        result[version] = dict(
            bytes=sum(b["size"] for b in runs),
            build_s=sum(b["seconds"]["all"] for b in runs),
            cpu_s=sum(b["cpu"] for b in runs),
            peak_gb=max(b["peak_gb"] for b in runs),
            build_max_s=max(b["seconds"]["all"] for b in runs),
            files=dict(files.most_common()),
        )
        result[version]["segment_times"] = {f: percentiles(t) for f, t in timings.items()}
    pairs = list(zip(builds["v15"], builds["v16"], strict=True))
    assert all(a["host"] == b["host"] for a, b in pairs)
    for section, group in [("all", pairs), ("v16_first", pairs[::2]), ("v15_first", pairs[1::2]),
                           ("later", pairs[9:])]:
        def total(field, v):
            return sum(r[v]["seconds"][field] for r in group)

        result[section] = dict(
            n=len(group),
            wall=[total("all", v) for v in range(2)],
            prepare=[total("prepare", v) for v in range(2)],
            bytes=[sum(r[v]["size"] for r in group) for v in range(2)],
            faster=sum(new["seconds"]["all"] < old["seconds"]["all"] for old, new in group),
            smaller=sum(new["size"] < old["size"] for old, new in group)
        )
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
