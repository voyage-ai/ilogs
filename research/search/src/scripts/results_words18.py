"""Validate paired word-index component trials. Run with the private trial root, two forward runs and a reverse run."""
import argparse
import ast
import hashlib
import json
import re
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def check(root, job, segment=None):
    assert job.isdecimal()
    folder = root / "results/agent/build12" / job
    raw = root / ".build12"
    log = (raw / "tables" / (job + ".log")).read_text()
    if segment is not None:
        folder = folder / str(segment)
        start = log.index(f"staged {segment} ")
        end = log.find("staged ", start + 1)
        log = log[start:] if end < 0 else log[start:end]
    order = re.findall(r"^(base|group) ", log, re.M)
    expected = ["base", "group"]
    assert order == (expected if segment is None else expected[::-1])
    staged, = re.findall(r"^staged (\d+) (\d+) (\d+)$", log, re.M)
    k, n, events = map(int, staged)
    paired = raw / "tb18/rc18" / str(k)
    assert (paired / "done").is_file()
    ref = read(paired / "build_rc18.json")
    assert ref["text"] + 1 == n and ref["events"] == events
    rows = []
    for arm in ("base", "group"):
        x = read(folder / (arm + ".json"))
        line, = re.findall("^" + arm + r" (\{.*\})$", log, re.M)
        assert ast.literal_eval(line) == x
        assert x["text"] == n - 1 and x["events"] == events and min(x["wall"], x["cpu"]) > 0
        rows.append(x)
    before, after = rows
    assert before["bytes"] == ref["files"]["words.bin"]
    for key in ("words", "rare", "in_one", "events_of_words", "events_of_all_words", "bytes_blocks", "bytes_rare"):
        assert before[key] == after[key]
    verified, = re.findall(r"^terms (\d+) zones (\d+) blocks (\d+) rare (\d+) aliases (\d+) ones (\d+)$", log, re.M)
    terms, zones, blocks, rare, aliases, singletons = map(int, verified)
    assert (terms, blocks * 16, rare, aliases, singletons) == (
        before["words"], before["bytes_blocks"], before["rare"], 0, before["in_one"])
    nz = events // 4096 + 1
    top = (nz + 63) // 64 * 64
    lists, rem = divmod(before["bytes_zones"], top + (nz + 15) // 16 * 64)
    assert not rem and after["bytes_zones"] == lists * (top + (nz + 27) // 28 * 64)
    assert 0 < zones <= nz * lists
    directory = before["bytes_zones"] - after["bytes_zones"]
    gaps = before["bytes_data"] - after["bytes_data"]
    saved = before["bytes"] - after["bytes"]
    assert abs(saved - directory - gaps) <= 63 and saved > 0
    result = dict(text=n - 1, events=events, control_index=ref["size"], words=[x["bytes"] for x in rows],
                  directory_saving=directory, gap_saving=gaps, active_zones=zones, blocks=blocks,
                  wall_s=[x["wall"] for x in rows], cpu_s=[x["cpu"] for x in rows])
    return k, hashlib.sha256((folder / "words.patch").read_bytes()).digest(), result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("jobs", nargs=2)
    p.add_argument("reverse")
    args = p.parse_args()
    runs = sorted(check(args.root, job) for job in args.jobs)
    assert [k for k, _, _ in runs] == [0, 6] and runs[0][1] == runs[1][1]
    results = []
    for k, patch, d in runs:
        idx, other, reverse = check(args.root, args.reverse, k)
        assert idx == k and patch == other
        for key in ("wall_s", "cpu_s"):
            d["reverse_" + key] = reverse.pop(key)
        assert all(d[key] == val for key, val in reverse.items())
        results.append(d)
    print(json.dumps(results, indent=2, allow_nan=False))
