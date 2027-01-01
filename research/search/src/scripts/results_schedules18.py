"""Validate two v18 build schedules run in opposite orders on the same pair.

Usage: python3 results_schedules18.py PARALLEL_FIRST SERIAL_FIRST [TRANSFER_SERIAL_FIRST]

Each argument is a completed experiment directory three levels below the
directory with the paired reference results. Output is aggregate JSON. The
optional transfer run uses another pair on a different machine. Its result
appears separately in the transfer field.
"""
import argparse
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path

GB = 10**9
SCHEDULES = {"parallel": 56, "serial": 112}
N = 2000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def query_results(path, events):
    data = read(path)
    require(data["engine"] == "ilogs" and len(data["rows"]) == N, "Unexpected query count or engine")
    results = []
    for row in data["rows"]:
        top = tuple(row["top"])
        require(row["occ"] >= row["events"] >= 0 and events >= row["events"], "Invalid count")
        require(len(top) == min(10, row["events"]) and top == tuple(sorted(set(top), reverse=True))
                and all(0 <= x < events for x in top), "Invalid newest events")
        results.append((row["occ"], row["events"], top))
    return results


def build(path, threads, text, events):
    b = read(path)
    files = b["files"]
    require(b["threads"] == threads and b["events"] == events and b["text"] == text,
            "Unexpected allocation or input")
    require(files["text.bin"] == text and sum(files.values()) == b["size"] and files["sums.bin"] > 0,
            "Invalid output size or missing checksums")
    require({"doff.bin", "rows.bin", "sets.bin", "route.bin", "scores.txt"} <= files.keys()
            and not any(f.endswith((".tmp", ".packed", ".cstage")) for f in files), "Unfinished output")
    require(0 < b["seconds"]["sums"] < b["seconds"]["all"] < math.inf and b["cpu"] > 0,
            "Invalid build timings")
    return b


def trial(run, reverse, expected_ids=(1, 2)):
    run = Path(run).resolve()
    root = run.parents[2]
    ids = tuple(map(int, (run / "done").read_text().split()))
    require(ids == expected_ids, "Unexpected input pair")
    layout = read(run / "allocation.json")
    require(len(layout) == 2 and all(sum(group) == 56 and min(group) >= 0 for group in layout),
            "Expected two disjoint groups of 56 logical CPUs")
    mixed = sum(sum(cpu > 0 for cpu in group) > 1 for group in layout)
    times = {}
    last = Decimal(0)
    for line in (run / "times").read_text().splitlines():
        name, start, end = line.split()
        start, end = Decimal(start), Decimal(end)
        require(name in SCHEDULES and name not in times and last <= start < end, "Invalid schedule timing")
        times[name], last = float(end - start), end
    expected_order = list(SCHEDULES)[::-1] if reverse else list(SCHEDULES)
    require(list(times) == expected_order, "Unexpected execution order")
    q = (run / "q.sha").read_text().strip()
    require(len(q) == 64, "Missing query manifest")
    digests = {v: hashlib.sha256((root / "tb18" / "frozen" / f"{v}.manifest").read_bytes()).hexdigest()
               for v in ("rc17", "rc18")}
    require((run / "rc18.manifest.sha").read_text().strip() == digests["rc18"], "Trial manifest mismatch")

    machines, source, index = set(), 0, 0
    records = {s: [] for s in SCHEDULES}
    for i in ids:
        prior = root / "tb16" / "bench" / "ilogs" / str(i)
        raw = read(root / "tb16" / "inputs" / str(i) / "ready.json")
        ref = root / "tb18" / "rc18" / str(i)
        require(raw["historical_match"] and (ref / "done").read_text().strip().isdigit(), "Incomplete reference")
        require(all((p / "q.sha").read_text().strip() == q for p in (prior, ref)), "Query manifest mismatch")
        events = raw["docs"]
        text = raw["bytes"] + events
        source += raw["bytes"]
        expected = query_results(prior / "rc16c_1.json", events)
        require(query_results(prior / "rc16c_2.json", events) == expected, "Historical controls disagree")
        for v, digest in digests.items():
            require((ref / f"{v}.manifest.sha").read_text().strip() == digest, "Reference manifest mismatch")
            for repeat in (1, 2):
                require(query_results(ref / f"{v}_{repeat}.json", events) == expected, "Paired controls disagree")
        control = build(ref / "build_rc18.json", 88, text, events)
        index += control["size"]
        for name, threads in SCHEDULES.items():
            b = build(run / f"{name}_{i}.json", threads, text, events)
            machines.add(b["host"])
            require(b["files"] == read(run / f"{name}_sizes{i}.json") == control["files"],
                    "Trial and reference file inventories differ")
            require(query_results(run / f"{name}_q{i}.json", events) == expected, "Search answers differ")
            records[name].append(b)
    require(len(machines) == 1, "Schedules ran on different machines")
    schedules = {}
    for name, pair in records.items():
        clock = times[name]
        durations = [b["seconds"]["all"] for b in pair]
        lower = max(durations) if name == "parallel" else sum(durations)
        require(lower <= clock + 0.02, "Timing omits part of a build")
        if name == "parallel":
            require(clock < sum(durations), "No measured overlap")
        m = read(run / f"{name}.mem")
        peak = m["peak_anon_shared_bytes"]
        if peak is not None:
            require(m["samples"] > 0 and 0 < peak <= (905 << 30), "Invalid memory sample")
        schedules[name] = dict(
            workers=2 if name == "parallel" else 1,
            threads_per_worker=SCHEDULES[name],
            wall_s=clock,
            source_GB_per_hour=round(3600 * source / GB / clock, 2),
            builder_cpu_s=sum(b["cpu"] for b in pair),
            peak_anon_shared_GB=peak / GB if peak is not None else None,
        )
    return dict(source=source, index=index, order=list(times), mixed=mixed, schedules=schedules,
                identity=(root, machines, q, layout, ids), start=Decimal((run / "times").read_text().split()[1]),
                end=last)


def export(parallel_first, serial_first, transfer=None):
    a = trial(parallel_first, False)
    b = trial(serial_first, True)
    require(a["identity"] == b["identity"], "Different inputs, allocation or machine")
    require(a["end"] <= b["start"], "Trial clocks overlap or order is reversed")
    require(a["source"] == b["source"] and a["index"] == b["index"], "Inconsistent total sizes")
    result = summarize([a, b])
    if transfer is not None:
        other = trial(transfer, True, (13, 16))
        root, machine, digest, _, ids = other["identity"]
        require(root == a["identity"][0] and digest == a["identity"][2], "Different data or query sets")
        require(not machine.intersection(a["identity"][1]), "Expected a separate machine for transfer")
        require(set(ids).isdisjoint(a["identity"][4]), "Transfer repeats an original input")
        result["transfer"] = summarize([other])
    return result


def summarize(trials):
    first = trials[0]
    schedules, elapsed = {}, {}
    for name, threads in SCHEDULES.items():
        records = [x["schedules"][name] for x in trials]
        durations = [r["wall_s"] for r in records]
        elapsed[name] = sum(durations) / len(durations)
        peaks = [r["peak_anon_shared_GB"] for r in records]
        schedules[name] = dict(
            workers=2 if name == "parallel" else 1, threads_per_worker=threads,
            wall_s=[round(t, 3) for t in durations],
            mean_wall_s=round(elapsed[name], 3),
            source_GB_per_hour=round(3600 * first["source"] / GB / elapsed[name], 2),
            builder_cpu_s=[r["builder_cpu_s"] for r in records],
            peak_anon_shared_GB=[round(z, 2) if z is not None else None for z in peaks],
        )
    wall_reductions = [100 * (1 - r["schedules"]["parallel"]["wall_s"] / r["schedules"]["serial"]["wall_s"])
                       for r in trials]
    return dict(
        source_GB=round(first["source"] / GB, 4), index_GB=round(first["index"] / GB, 4),
        segments=2, logical_cpus=112, runs_per_schedule=len(trials),
        execution_order=[t["order"] for t in trials],
        parallel_workers_spanning_numa_nodes=first["mixed"],
        schedules=schedules,
        parallel_wall_reduction_by_round_pct=[round(x, 2) for x in wall_reductions],
        parallel_wall_reduction_pct=round(100 * (1 - elapsed["parallel"] / elapsed["serial"]), 2),
        parallel_throughput_gain_pct=round(100 * (elapsed["serial"] / elapsed["parallel"] - 1), 2),
        matching_searches_per_schedule_per_round=2 * N,
        matching_searches_per_schedule_including_repeats=2 * N * len(trials),
        checks="Occurrence counts, distinct events and ordered newest ten matched two prior runs each of v16, v17 and v18. All names and file sizes matched the v18 standalone builds. File contents were not compared byte for byte.",
        method=("Same two development segments and machine, both orders. " if len(trials) == 2 else
                "A separate pair on a different machine, serial first. ") +
               "Both schedules used the same driver with warm local JSONL. Timing includes startup, checksums, final writes and temporary input cleanup. Staging and validation are excluded. Throughput uses source bytes divided by mean elapsed time.",
        memory="Peak anonymous plus shared memory sampled across the allocation at half-second intervals, excluding disk cache.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parallel_first", type=Path)
    parser.add_argument("serial_first", type=Path)
    parser.add_argument("transfer", nargs="?", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(export(args.parallel_first, args.serial_first, args.transfer), indent=2, allow_nan=False))
    except (OSError, ValueError, ArithmeticError, TypeError, KeyError, IndexError):
        parser.error("Incomplete or inconsistent trials. No aggregate was produced.")
