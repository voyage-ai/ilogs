#!/usr/bin/env python3
"""Validate all 21 single-segment controls and two pairs of concurrent builds.

Run results_dual17.py from the benchmark directory containing tb16, tb17
and dual17. The default output is aggregate JSON on standard output.
"""
import argparse
import hashlib
import json
import math
import os
import tempfile
from decimal import Decimal
from pathlib import Path

HERE = ROOT = Path.cwd()
OLD = ROOT / "tb16"
PAIRED = ROOT / "tb17" / "rc17"
DUAL = ROOT / "dual17"
SEGMENTS = 21
QUERIES = 2000
GB, TB = 10**9, 10**12
SOURCE, EVENTS = 1011494684966, 4554170931
MODES = {"pre16": "v16_parallel", "rc17": "v17_parallel", "serial": "v17_serial"}
VERSIONS = {"pre16": "v16", "rc17": "v17"}


class Invalid(Exception):
    """Messages must never include measurements, paths or identifiers."""


def require(ok, message):
    if not ok:
        raise Invalid(message)


def read(path):
    return json.loads(path.read_text())


def valid_build(b, text, events, threads):
    files = b["files"]
    require(b["threads"] == threads, "Unexpected worker allocation.")
    require(b["text"] == text and b["events"] == events, "Input totals disagree.")
    require(files["text.bin"] == text and b["size"] == sum(files.values()), "File sizes disagree.")
    require({"sums.bin", "doff.bin", "sets.bin", "rows.bin", "route.bin", "scores.txt"} <= files.keys(),
            "An expected output file is missing.")
    require(not any(k.endswith((".tmp", ".packed", ".cstage")) for k in files), "Unfinished output.")
    require(0 < b["seconds"]["all"] < math.inf and b["cpu"] > 0, "Invalid standalone timing.")


def corpus():
    frozen = {v: hashlib.sha256((ROOT / "tb17" / "frozen" / (v + ".manifest")).read_bytes()).hexdigest()
              for v in VERSIONS}
    items = []
    for i in range(SEGMENTS):
        src = OLD / "inputs" / str(i)
        p = PAIRED / str(i)
        historical = OLD / "bench" / "ilogs" / str(i)
        raw = read(src / "ready.json")
        require(raw["historical_match"] and (p / "done").read_text().strip().isdigit(), "Incomplete source pair.")
        require(("aaa_newline.jsonl" in raw["files"]) == (i == 0), "Unexpected input normalization.")
        files = {f.name[:-4]: f.stat().st_size for f in src.glob("*.jsonl.zst")}
        require(files.keys() == raw["files"].keys() and min(files.values()) > 0, "Staged input is incomplete.")
        events = raw["docs"] + (i == 0)
        text = raw["bytes"] + events + (i == 0)
        digest = (p / "q.sha").read_text().strip()
        require(len(digest) == 64 and digest == (historical / "q.sha").read_text().strip(),
                "Historical and paired query manifests disagree.")
        row = dict(source=raw["bytes"], text=text, events=events, jsonl=sum(raw["files"].values()),
                   compressed=sum(files.values()))
        for v in VERSIONS:
            require((p / (v + ".manifest.sha")).read_text().strip() == frozen[v], "Build manifest mismatch.")
            b = read(p / ("build_" + v + ".json"))
            valid_build(b, text, events, 88)
            require(0 <= b["step_shmem_bytes"] <= b["step_peak_bytes"], "Missing memory measurement.")
            row[v] = b
        require(row["pre16"]["host"] == row["rc17"]["host"], "Standalone controls are unpaired.")
        items.append(row)
    require(sum(r["source"] for r in items) == SOURCE and sum(r["events"] for r in items) == EVENTS,
            "Corpus totals disagree with the original comparison.")
    return items


def answers(path, n):
    result = read(path)
    require(result["engine"] == "ilogs" and len(result["rows"]) == QUERIES, "Unexpected query count or engine.")
    out = []
    for q in result["rows"]:
        occ, ev, ids = q["occ"], q["events"], tuple(q["top"])
        require(occ >= ev >= 0 and ev <= n and len(ids) == min(10, ev)
                and len(set(ids)) == len(ids) and all(0 <= j < n for j in ids), "Invalid search result.")
        out.append((occ, ev, ids))
    return out


def verify_segment(p, i, row):
    historical = OLD / "bench" / "ilogs" / str(i)
    paired = PAIRED / str(i)
    control = read(historical / "build_rc16c.json")
    valid_build(control, row["text"], row["events"], 128)
    require(control["files"] == row["pre16"]["files"], "Historical v16 file sizes disagree.")
    ref = answers(historical / "rc16c_1.json", row["events"])
    for d, v in ((historical, "rc16c"), (paired, "pre16"), (paired, "rc17")):
        for trial in (1, 2):
            if d == historical and trial == 1:
                continue
            require(answers(d / f"{v}_{trial}.json", row["events"]) == ref, "Prior search answers disagree.")
    durations = {}
    for mode in MODES:
        expected = row["pre16" if mode == "pre16" else "rc17"]
        sizes = read(p / f"{mode}_sizes{i}.json")
        require(sizes == expected["files"], "Trial output differs in file names or sizes.")
        build = read(p / f"{mode}_{i}.json")
        if mode == "serial":
            valid_build(build, row["text"], row["events"], 128)
            require(build["files"] == sizes, "Serial file inventory disagrees.")
            durations[mode] = build["seconds"]["all"]
        else:
            require(0 < build["all"] < math.inf and build["cpu"] > 0, "Missing parallel build timing.")
            durations[mode] = build["all"]
        require(answers(p / f"{mode}_q{i}.json", row["events"]) == ref, "Trial search answers disagree.")
    return durations


def trials(items, n):
    completed = {}
    for marker in DUAL.glob("*/done"):
        pair = tuple(map(int, marker.read_text().split()))
        require(len(pair) == 2 and 1 <= pair[0] < SEGMENTS - 1 and pair[0] % 2 and pair[1] == pair[0] + 1,
                "Unexpected pairing in completion marker.")
        require(pair not in completed, "Duplicate complete pair. Resolve reruns before combining trials.")
        completed[pair] = marker.parent
    selected, per_pair = [], []
    for k in range(n):
        pair = (2 * k + 1, 2 * k + 2)
        require(pair in completed, "Requested pair count is not complete. Use --pairs 1 for the first trial.")
        p = completed[pair]
        times, prior = {}, 0
        for line in (p / "times").read_text().splitlines():
            mode, start, end = line.split()
            start, end = Decimal(start), Decimal(end)
            require(mode in MODES and mode not in times and prior <= start < end, "Overlapping or invalid timings.")
            times[mode] = float(end - start)
            prior = end
        order = list(MODES)
        require(list(times) == (order[::-1] if k % 2 else order), "Schedule order differs from the protocol.")
        durations = [verify_segment(p, i, items[i]) for i in pair]
        # The serial interval covers both bodies. Parallel intervals must
        # cover the longer body. The per-worker clock rounds to 0.01 s.
        for mode in MODES:
            body = (sum if mode == "serial" else max)(d[mode] for d in durations)
            require(body <= times[mode] + 0.02, "Elapsed time excludes part of a build.")
        rows = [items[i] for i in pair]
        selected.extend(rows)
        per_pair.append(dict(source_GB=sum(r["source"] for r in rows) / GB,
                             order=[MODES[m] for m in times], wall_s={MODES[m]: t for m, t in times.items()}))
    sums = {key: sum(trial["wall_s"][key] for trial in per_pair) for key in MODES.values()}
    return selected, per_pair, sums


def baseline(rows, v):
    seconds = math.fsum(r[v]["seconds"]["all"] for r in rows)
    cpu = sum(r[v]["cpu"] for r in rows)
    return dict(wall_s=seconds, cpu_s=cpu, average_logical_cpus=cpu / seconds,
                source_GB_per_h=sum(r["source"] for r in rows) * 3600 / GB / seconds,
                index_TB=sum(r[v]["size"] for r in rows) / TB,
                max_observed_anon_plus_shared_GB=max(r[v]["step_peak_bytes"] for r in rows) / GB)


def project(items, selected, times, tb, machines, disk):
    scale = tb * TB / SOURCE
    full = {label: baseline(items, v) for v, label in VERSIONS.items()}
    tested = {label: baseline(selected, v) for v, label in VERSIONS.items()}
    logical = sum(r["source"] for r in selected)
    storage = {k + "_TB": sum(r[k] for r in items) / TB * scale for k in ("jsonl", "compressed")}
    inputs = storage["jsonl_TB"]
    workers, schedules = {}, {}
    for v, stats in full.items():
        workers[v] = dict(worker_h=stats["wall_s"] * scale / 3600, cpu_h=stats["cpu_s"] * scale / 3600,
                          index_TB=stats["index_TB"] * scale)
    for mode, sec in times.items():
        v = mode.split("_", 1)[0]
        ratio = sec / tested[v]["wall_s"]
        schedules[mode] = dict(source_GB_per_h=logical * 3600 / GB / sec, ratio_to_selected_88=ratio,
                               trial_mix_h=sec * tb * TB / logical / 3600,
                               full_mix_h=workers[v]["worker_h"] * ratio)
    h, index = schedules["v17_parallel"]["full_mix_h"], workers["v17"]["index_TB"]
    volume = dict(index_only=index, with_local_staging=index + inputs, with_cold_input=index + 2 * inputs,
                  with_cold_input_and_export=2 * index + 2 * inputs)
    rates = {k: size * 1000 / (3600 * h) for k, size in volume.items()}
    floors = [dict(disk_GB_per_s=b, hours={k: size * 1000 / (3600 * b) for k, size in volume.items()}) for b in disk]
    fleet = [dict(machines=n, build_h=h / n, aggregate_export_GB_per_s=n * rates["index_only"],
                  aggregate_compressed_input_GB_per_s=n * storage["compressed_TB"] * 1000 / (3600 * h),
                  single_copy_TB_per_machine=index / n) for n in machines]
    return dict(corpus_88=full, trial_inputs_88=tested,
                projection=dict(source_TB=tb, segments=SEGMENTS * scale, inputs=storage,
                                standalone_88=workers, schedules=schedules,
                                v17_parallel=dict(ideal_two_workers_h=workers["v17"]["worker_h"] / 2,
                                                  two_observed_peak_sum_GB=2 * full["v17"]["max_observed_anon_plus_shared_GB"],
                                                  min_local_GB_per_s=rates, min_disk_hours=floors, fleet=fleet)))


def compare(args):
    items = corpus()
    selected, pair_rows, times = trials(items, args.pairs)
    parallel, serial, old = (times[k] for k in ("v17_parallel", "v17_serial", "v16_parallel"))
    count = len(selected) * QUERIES
    return dict(
        checks=dict(completed_pairs_used=args.pairs, segments_tested=len(selected),
                    queries_per_segment=QUERIES, matched_searches_per_schedule=count,
                    matched_results_across_three_schedules=3 * count,
                    search_fields=["occurrences", "distinct event count", "ordered newest ten"],
                    references="Two historical v16 and two paired runs of each version per segment.",
                    inventory="Every trial file name and size matched its version. File contents were not compared."),
        measurements=dict(pairs=pair_rows, source_GB=sum(r["source"] for r in selected) / GB,
                          wall_s=times, v17_parallel_wall_reduction_vs_serial_pct=100 * (1 - parallel / serial),
                          v17_parallel_throughput_gain_vs_serial_pct=100 * (serial / parallel - 1),
                          v17_parallel_wall_reduction_vs_v16_parallel_pct=100 * (1 - parallel / old)),
        **project(items, selected, times, args.tb, args.machines, args.disk_gbps),
        assumptions=[
            "Decimal units. Source is logical text before separators. All 21 segment sizes and their mix stay fixed.",
            "Wall times include completed local files and cleanup after warm input. Staging and remote export are extra.",
            "Parallel runs use two 88-thread workers with overlapping final writes. Serial runs use one 128-thread builder.",
            "One run per schedule per pair. Order reverses on alternate pairs. The comparison includes driver differences.",
            "trial_mix_h scales the measured pairs directly. full_mix_h multiplies the full 88-thread time by the schedule-to-88 ratio on those pairs. These are scenarios, not 100 TB measurements.",
            "The fleet splits work evenly with independent resources. Coordination, stragglers, retries and replication are excluded.",
            "Two observed peaks sum separate sampled maxima, including shared memory and excluding file cache. Concurrent memory use was not measured.",
            "Local I/O figures are cumulative floors. Add expanded JSONL writes for staging, one JSONL read for cold input, and one index read for export. Temporary I/O and checksum rereads are excluded.",
            "Disk floors overlap computation where possible. At minimum use the larger of the compute estimate and applicable I/O floor.",
        ])


def write_private(name, result):
    if name is None:
        print(result)
        return
    require(Path(name).name == name and name.endswith(".json"), "Choose a local JSON filename.")
    dest = HERE / name
    with tempfile.NamedTemporaryFile("w", dir=HERE, delete=False) as f:
        f.write(result + "\n")
    os.replace(f.name, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=int, default=2, choices=range(1, 11), help="Use the first N completed pairs.")
    parser.add_argument("--tb", type=float, default=100.0, help="Logical source text in decimal TB.")
    parser.add_argument("--machines", default="1,4,8,16,32", help="Comma-separated machine counts.")
    parser.add_argument("--disk-gbps", "--disk-GBps", default="0.5,1,1.5,2,3", help="Sustained disk rates in decimal GB/s.")
    parser.add_argument("--out", help="JSON filename in the working directory. Default is stdout.")
    args = parser.parse_args()
    try:
        args.machines = [int(x) for x in args.machines.split(",")]
        args.disk_gbps = [float(x) for x in args.disk_gbps.split(",")]
        require(all(0 < x < math.inf for x in [args.tb] + args.machines + args.disk_gbps), "Use positive finite inputs.")
        write_private(args.out, json.dumps(compare(args), indent=2, allow_nan=False))
    except Invalid as exc:
        parser.error(str(exc))
    except (OSError, ArithmeticError, ValueError, TypeError, KeyError, IndexError):
        parser.error("A required measurement was missing or malformed. No aggregate was written.")


if __name__ == "__main__":
    main()
