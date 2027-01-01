"""Recheck two build-only trials against fresh and frozen v18. Emits aggregate results only."""
import argparse
import json
import re
from pathlib import Path


def read(p):
    return json.loads(p.read_bytes())


def answers(p):
    a = read(p)["rows"]
    assert len(a) == 2000
    assert all(x["occ"] >= x["events"] >= 0 and len(x["top"]) == min(10, x["events"])
               and x["top"] == sorted(set(x["top"]), reverse=True) for x in a)
    return [(x["occ"], x["events"], x["top"]) for x in a]


def compare(folder):
    results = {}
    for marker in folder.glob("*/done"):
        d = marker.parent
        k = int((d / "segment").read_text())
        assert k in (3, 4) and k not in results
        log, = folder.glob("test_*_" + str(k) + ".log")
        lines = log.read_text().splitlines()
        assert lines[-1] == "done" and "14 files matched" in lines and "2000 queries matched" in lines
        control_first = k % 2 == 0
        assert (d / "order").read_text().strip() == ("base held" if control_first else "held base")
        ref = folder.parent / "tb18/rc18" / str(k)
        base, held = builds = [read(d / (v + ".json")) for v in ("base", "held")]
        assert base["host"] == held["host"] and base["threads"] == held["threads"] == 72
        for field in ("events", "text", "files", "size"):
            assert base[field] == held[field] == read(ref / "build_rc18.json")[field]
        assert answers(d / "queries_base.json") == answers(d / "queries_held.json") == answers(ref / "rc18_1.json")
        assert "[flat]" not in (d / "base.log").read_text()
        held_log = (d / "held.log").read_text()
        b, = re.findall(r"\[flat\] retaining (\d+) bytes", held_log)
        checked, = re.findall(r"checked (\d+) row blocks during tree pass", held_log)
        assert int(b) == 4 * (held["text"] + 1) and int(checked) == (held["text"] + 65536) // 65536
        results[k] = dict(text=base["text"], index=base["size"], control_first=control_first,
                          wall_s=[r["seconds"]["all"] for r in builds], cpu_s=[r["cpu"] for r in builds],
                          peak_bytes=[r["step_peak_bytes"] for r in builds], checks=2000)
    assert set(results) == {3, 4}
    return [results[k] for k in sorted(results)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.folder), indent=2, allow_nan=False))
