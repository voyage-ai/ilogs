"""Check the full-build RAM and disk staging comparisons. Run with the private trial root."""
import argparse
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path


def read(p):
    return json.loads(p.read_bytes())


def verify(path, events):
    rows = read(path)["rows"]
    assert len(rows) == 2000
    for r in rows:
        assert 0 <= r["events"] <= min(events, r["occ"])
        assert len(r["top"]) == min(r["events"], 10)
        assert r["top"] == sorted(set(r["top"]), reverse=True)
        assert all(0 <= i < events for i in r["top"])
    return [(r["occ"], r["events"], r["top"]) for r in rows]


def collect(root, p):
    assert (p / "done").read_text().strip() == "done"
    k = int((p / "segment").read_text())
    assert k in (0, 5)
    old = root / "tb16/bench/ilogs" / str(k)
    paired = root / "tb18/rc18" / str(k)
    assert (paired / "done").is_file()
    assert len({(q / "q.sha").read_text().strip() for q in (old, paired, p)}) == 1
    assert len((p / "q.sha").read_text().strip()) == 64
    digest = hashlib.sha256((root / "tb18/frozen/rc18.manifest").read_bytes()).hexdigest()
    assert digest == (p / "rc18.sha").read_text().strip() == (paired / "rc18.manifest.sha").read_text().strip()
    control = read(paired / "build_rc18.json")
    raw = read(root / "tb16/inputs" / str(k) / "ready.json")
    assert raw["historical_match"] and raw["docs"] + (k == 0) == control["events"]
    assert control["text"] == raw["bytes"] + control["events"] + (k == 0)
    answers = verify(old / "rc16c_1.json", control["events"])
    for base, name in ((old, "rc16c"), (paired, "rc17"), (paired, "rc18")):
        for r in (1, 2):
            assert verify(base / f"{name}_{r}.json", control["events"]) == answers
    order = ["disk", "ram"] if not k else ["ram", "disk"]
    timing = {}
    last = Decimal(0)
    hosts = set()
    for line in (p / "times").read_text().splitlines():
        mode, *stamps = line.split()
        start, ready, end = map(Decimal, stamps)
        assert mode not in timing and 0 < start < ready < end and start >= last
        last = end
        b = read(p / f"build_{mode}.json")
        hosts.add(b["host"])
        assert b["threads"] == 88 and b["size"] == sum(b["files"].values())
        assert all(b[name] == control[name] for name in ("text", "events", "files", "size"))
        assert 0 < b["seconds"]["all"] < float(end - ready) + .02
        assert 0 < b["cpu"] < math.inf and 0 < b["step_peak_bytes"] <= 600 * (1 << 30)
        assert verify(p / f"{mode}.json", control["events"]) == answers
        timing[mode] = dict(stage_s=float(ready - start), build_s=float(end - ready),
                            total_s=float(end - start), peak_bytes=b["step_peak_bytes"])
    assert list(timing) == order and len(hosts) == 1
    logs = list(p.parent.glob(f"job_*_{k}.log"))
    assert len(logs) == 1 and logs[0].read_text().splitlines()[-1] == "done"
    lines = logs[0].read_text().splitlines()
    assert lines.count("files and queries matched") == 2 and all(t in lines for t in (p / "times").read_text().splitlines())
    return k, dict(first=order[0], source=raw["bytes"], index=control["size"],
                   expanded=sum(raw["files"].values()), **{name:[timing[v][name] for v in ("disk", "ram")]
                                                          for name in timing["disk"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    pairs = sorted(collect(root, p.parent) for p in (root / "stagefull").glob("*/done"))
    assert [i for i, _ in pairs] == [0, 5]
    print(json.dumps([r for _, r in pairs], indent=2, allow_nan=False))
