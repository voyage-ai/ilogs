"""Verify paired run outputs and summarize archived text pilots without exporting queries."""
import argparse
import json
import statistics
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def checked(root, variant):
    logs = sorted(root.glob("test_*.log"))
    assert len(logs) == 4
    for log in logs:
        lines = log.read_text().splitlines()
        assert "byte identical" in lines and "paired 2000 exact" in lines and lines[-1] == "done"
    pairs = []
    for folder in sorted(root.glob("27*")):
        old, new = [read(folder / f"build_{v}.json") for v in ("pre16", variant)]
        assert all(old[k] == new[k] for k in ("events", "text", "threads", "host"))
        assert old["threads"] == 32 and old["files"]["text.bin"] == old["text"]
        assert "text.bin" not in new["files"]
        assert new["files"]["text.eix"] == 40 + old["events"] * 8
        assert all(b["size"] == sum(b["files"].values()) for b in (old, new))
        a, b = [read(folder / f"{v}.json")["rows"] for v in ("pre16", variant)]
        assert len(a) == len(b) == 2000
        assert all(i[k] == j[k] for i, j in zip(a, b) for k in ("events", "occ", "top"))
        pairs.append((folder, old, new))
    assert len(pairs) == len({x["events"] for _, x, _ in pairs}) == 4
    return pairs


def build(pairs):
    def row(x):
        return dict(index=x["size"], wall_s=x["seconds"]["all"], cpu_s=x["cpu"],
                    directory=x["files"].get("text.eix", 0),
                    payload=x["files"].get("text.ev", x["files"].get("text.bin")))
    return [dict(text=a["text"], events=a["events"], baseline=row(a), candidate=row(b))
            for _, a, b in sorted(pairs, key=lambda p: p[1]["events"])]


def queries(pairs, name, mode, *, long_only=False):
    totals = [[], []]
    io = [0, 0]
    rounds = 2 if name == "cold" else 4
    cases = []
    for folder, old, _ in pairs:
        run = read(folder / (name + ".json"))
        assert run["rounds"] == rounds
        x = run["modes"][mode]
        n = len(x["labels"])
        assert x["reference"]["ndocs"] == x["variant"]["ndocs"] == old["events"]
        assert x["reference"]["query_fingerprint"] == x["variant"]["query_fingerprint"]
        assert x["equal_answers"] == n * (rounds + int(name != "cold"))
        assert x["metrics"]["all"]["n"] == n
        assert not x["optional_count_changes"]
        cases.append((old["events"], x["reference"]["query_fingerprint"], x["answer_fingerprint"]))
        for k in (0, 1):
            assert len(x["query_ns"][k]) == n
            for label, values in zip(x["labels"], x["query_ns"][k]):
                if long_only and not label.startswith("long"):
                    continue
                assert len(values) == rounds and min(values) > 0
                totals[k].append(statistics.median(values))
            if name == "cold":
                assert len(x["io_bytes"][k]) == n
                io[k] += sum(sum(v) for v in x["io_bytes"][k])
    count = len(totals[0])
    assert count and count == len(totals[1])
    result = dict(n=count, rounds=rounds, p50_us=[statistics.median(t)/1000 for t in totals],
                  p99_us=[sorted(t)[int(count*.99)]/1000 for t in totals],
                  total_s=[sum(t)/1e9 for t in totals])
    if name == "cold":
        assert min(io) > 0
        result["bytes_read"] = io
    return result, sorted(cases)


def export(root):
    warm = checked(root / "comb17h", "dev17h")
    cold = checked(root / "cold17h", "dev17h")
    assert len({a["events"] for _, a, _ in warm+cold}) == 8
    results = dict(builds=build(warm+cold))
    for mix in ("paired", "mix", "long"):
        for mode in ("ram", "disk"):
            key = mix + "_" + mode
            results[key], _ = queries(warm, "mix" if mix == "long" else mix, mode, long_only=mix == "long")
    results["cold"], cases = queries(cold, "cold", "disk")
    if (root / "hotdir17").exists() and len(list((root / "hotdir17").glob("27*/cold.json"))) == 4:
        second = checked(root / "hotdir17", "hotdir17")
        assert all((i["text"], i["events"], i["candidate"]["index"]) ==
                   (j["text"], j["events"], j["candidate"]["index"])
                   for i, j in zip(build(cold), build(second)))
        results["resident"], again = queries(second, "cold", "disk")
        assert again == cases
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(export(parser.parse_args().root), indent=2))
