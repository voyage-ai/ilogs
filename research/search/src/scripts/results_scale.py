"""Export comparisons on two complete segments, checking both controls against the 1 TB reference."""
import argparse
import json
import statistics
from pathlib import Path


def read(file):
    return json.loads(file.read_bytes())


def answers(file):
    rows = read(file)["rows"]
    assert len(rows) == 2000 and all(r["occ"] >= r["events"] >= 0 for r in rows)
    return [(a["occ"], a["events"], a["top"]) for a in rows]


def paired(folder, variant, mix, mode, events, cold_rounds=2):
    trial = read(folder / f"{mix}.json")
    assert trial["reference"] == "pre16" and trial["variant"] == variant
    run = trial["modes"][mode]
    a, b = run["reference"], run["variant"]
    assert a["ndocs"] == b["ndocs"] == events
    assert a["query_fingerprint"] == b["query_fingerprint"]
    n = a["queries"]
    assert n == b["queries"] == len(run["labels"])
    assert n == {"paired": 3840, "mix": 1680, "cold": 352}[mix]
    rounds = cold_rounds if mix == "cold" else 4
    assert trial["rounds"] == rounds and run["equal_answers"] == n * (rounds + int(mix != "cold"))
    optional = set()
    for i, epoch, arm, x, y in run["optional_count_changes"]:
        assert run["labels"][i].endswith("_newest") and min(x, y) == -1 and max(x, y) >= 0
        optional.add(i)
    times = []
    for series in run["query_ns"]:
        assert len(series) == n and all(len(v) == rounds and min(v) > 0 for v in series)
        times.append(sorted(statistics.median(v) for v in series))
    assert len(times) == 2
    nums = dict(n=n, rounds=rounds, optional=len(optional),
                p50_us=[statistics.median(t) / 1000 for t in times],
                p99_us=[t[int(n * .99)] / 1000 for t in times],
                sum_s=[sum(t) / 1e9 for t in times])
    if mix == "cold":
        # Identify the request defining the candidate p99 without recording its text.
        stamps = [statistics.median(v) for v in run["query_ns"][1]]
        i = sorted(range(n), key=stamps.__getitem__)[int(n * .99)]
        nums.update(tail_index=i, tail_family=run["labels"][i],
                    tail_ms=[[t / 1e6 for t in series[i]] for series in run["query_ns"]])
    return nums, (a["query_fingerprint"], run["answer_fingerprint"])


def compare(root, variant):
    folder = root / variant.replace("dev", "scale")
    logs = sorted(folder.glob("test_*.log"))
    assert len(logs) == 2
    assert {p.stem.split("_")[-1] for p in logs} == {"0", "3"}
    for file in logs:
        lines = file.read_text().splitlines()
        assert "paired 2000 exact" in lines and "byte identical" in lines and lines[-1] == "done"
    reference = root / "tb16/bench/ilogs"
    inputs = {read(reference / str(k) / "build_rc16c.json")["events"]: k for k in (0, 3)}
    assert len({(reference / str(k) / "q.sha").read_text().strip() for k in inputs.values()}) == 1
    out, stamps = {}, {}
    for d in folder.glob("27*"):
        builds = [read(d / f"build_{v}.json") for v in ("pre16", variant)]
        a, b = builds
        assert a["threads"] == b["threads"] == 88 and a["host"] == b["host"]
        k = inputs[a["events"]]
        assert k not in out
        ref = reference / str(k)
        c = read(ref / "build_rc16c.json")
        assert a["events"] == b["events"] == c["events"] and a["text"] == b["text"] == c["text"]
        assert a["size"] == c["size"]
        assert all(x["size"] == sum(x["files"].values()) for x in builds)
        assert ("text.eix" in b["files"]) == (variant == "dev17i")
        assert answers(d / "pre16.json") == answers(d / f"{variant}.json") == answers(ref / "rc16c_1.json")
        row = out[k] = dict(events=a["events"], text=a["text"], threads=88, regular=2000,
                            size=[x["size"] for x in builds], cpu_s=[x["cpu"] for x in builds],
                            wall_s=[x["seconds"]["all"] for x in builds])
        row["peak_gb"] = [x["peak_gb"] for x in builds]
        for mix in ("paired", "mix", "cold"):
            if mix == "cold" and variant == "dev17i":
                continue
            for mode in (["disk"] if mix == "cold" else ["ram", "disk"]):
                name = mix + "_" + mode
                row[name], stamps[k, name] = paired(d, variant, mix, mode, a["events"])
    assert set(out) == {0, 3}
    return out, stamps


def follow(root, name, previous, original):
    """Compare independently rebuilt controls with eight rounds of paired cold reads."""
    trial = root / name
    log, = trial.glob("test_*_3.log")
    lines = log.read_text().splitlines()
    assert lines[-1] == "done" and "paired 2000 exact" in lines and "byte identical" in lines
    folder, = trial.glob("27*")
    ref = root / "tb16/bench/ilogs/3"
    versions = ("pre16", "dev17j")
    builds = [read(folder / f"build_{v}.json") for v in versions]
    assert builds[0]["host"] == builds[1]["host"]
    assert [b["size"] for b in builds] == previous["size"]
    for v, b in zip(versions, builds):
        assert b["threads"] == 88 and b["events"] == previous["events"] and b["text"] == previous["text"]
        assert answers(folder / f"{v}.json") == answers(ref / "rc16c_1.json")
    result, fingerprints = paired(folder, versions[1], "cold", "disk", previous["events"], 8)
    is_repeat = name == "exact17j"
    assert (fingerprints[0] == original[0]) == is_repeat
    if is_repeat:
        assert fingerprints[1] == original[1]
        run = read(folder / "cold.json")["modes"]["disk"]
        i = previous["cold_disk"]["tail_index"]
        assert run["labels"][i] == "rank_regex"
        result["original_tail_ms"] = [[t / 1e6 for t in series[i]] for series in run["query_ns"]]
    return result


def export(root, archive_only=False, followup=False):
    archive, left = compare(root, "dev17i")
    if archive_only:
        return dict(archive=archive)
    plain, right = compare(root, "dev17j")
    for key in left:
        assert right[key] == left[key], key
    result = dict(archive=archive, plain=plain)
    if followup:
        result["cold_repeat"] = follow(root, "exact17j", plain[3], right[3, "cold_disk"])
        result["cold_fresh"] = follow(root, "repeat17j", plain[3], right[3, "cold_disk"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--archive-only", action="store_true")
    p.add_argument("--followup", action="store_true")
    args = p.parse_args()
    print(json.dumps(export(args.root, args.archive_only, args.followup), indent=2))
