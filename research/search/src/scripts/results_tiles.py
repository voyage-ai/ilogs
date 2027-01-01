"""Summarize the four page-packed text trials from TILE_DIR.

All queries and per-event data stay in the source folders. Only aggregate
measurements are exported. The two block sizes use the same two inputs.
"""

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def read(p):
    return json.loads(p.read_bytes())


def latency(pair):
    n = len(pair[0])
    assert n == len(pair[1]) and n > 0
    return dict(
        n=n,
        median_us=[median(a) for a in pair],
        p99_us=[sorted(a)[int(n * 0.99)] for a in pair],
        total_s=[sum(a) / 1e6 for a in pair],
    )


def tuples(rows):
    assert len(rows) == 2000
    for x in rows:
        assert x["occ"] >= x["events"] >= 0
        assert x["top"] == sorted(set(x["top"]), reverse=True)
        assert len(x["top"]) == min(10, x["events"])
    return [(x["occ"], x["events"], x["top"]) for x in rows]


def check(root):
    jobs = {}
    for done in root.glob("*/done"):
        job, k, shift = map(int, done.read_text().split())
        if shift not in (10, 11) or k not in (0, 3):
            continue
        assert (shift, k) not in jobs and int(done.parent.name) == job
        jobs[shift, k] = done.parent
    assert len(jobs) == 4
    identity = {}
    results = {}
    for shift in [10, 11]:
        times = defaultdict(lambda: [[], []])
        io = [0, 0]
        builds = []
        for k in [0, 3]:
            p = jobs[shift, k]
            (log,) = [
                f.read_text()
                for f in root.glob(f"pair_*_{k + (shift - 10) * 10}.log")
                if f.read_text().startswith(f"{k} {shift} {p.name} ")
            ]
            assert "exact-recovery" in log and log.strip().endswith("done")
            assert log.index("paired 2000 exact") < log.index("exact-recovery")
            a, b = [read(p / f"build_{key}.json") for key in ("rc17", "tile18")]
            assert a["host"] == b["host"] and a["threads"] == b["threads"] == 32
            assert a["events"] == b["events"] > 0 and a["text"] == b["text"] == a["files"]["text.bin"]
            assert all(x["size"] == sum(x["files"].values()) for x in [a, b])
            assert "text.bin" not in b["files"]
            n = b["text"]
            assert b["files"]["text.eix"] == 48 + 8 * ((n - 1) // (1 << shift) + 1)
            assert b["files"]["text.ev"] % 4096 == 0
            (stats,) = re.findall(
                r"tiles shift (\d+) n (\d+) coded (\d+) padded (\d+) directory (\d+) aliases (\d+)",
                (p / "build_tile18.log").read_text(),
            )
            bits, size, payload, padded, table, shared = map(int, stats)
            assert (
                bits == shift
                and size == n
                and payload <= padded == b["files"]["text.ev"]
                and table == b["files"]["text.eix"]
            )
            builds.append(
                dict(
                    text=n,
                    events=b["events"],
                    coded=payload,
                    padded=padded,
                    directory=table,
                    aliases=shared,
                    size=[a["size"], b["size"]],
                    wall=[x["seconds"]["all"] for x in [a, b]],
                    cpu=[a["cpu"], b["cpu"]],
                )
            )
            answers = tuples(read(p / "rc17.json")["rows"])
            assert answers == tuples(read(p / "tile18.json")["rows"]) == identity.setdefault((k, "original"), answers)
            for name, seed, nq in [("paired", 32619, 3840), ("mix", 53271, 1680), ("cold", 235397, 352)]:
                d = read(p / f"{name}.json")
                cold = name == "cold"
                rounds = 2 if cold else 4
                assert (d["reference"], d["variant"]) == ("rc17", "tile18") and d["host"] == a["host"]
                assert d["seed"] == seed and d["rounds"] == rounds and d["block"] == (1 if cold else 32)
                assert set(d["modes"]) == ({"disk"} if cold else {"disk", "ram"})
                for mode, r in d["modes"].items():
                    assert r["reference"]["ndocs"] == r["variant"]["ndocs"] == a["events"]
                    assert r["reference"]["queries"] == r["variant"]["queries"] == nq
                    assert r["reference"]["query_fingerprint"] == r["variant"]["query_fingerprint"]
                    stamp = (r["reference"]["query_fingerprint"], r["answer_fingerprint"])
                    assert stamp == identity.setdefault((k, name), stamp)
                    assert r["equal_answers"] == nq * (rounds + (not cold)) and r["optional_count_audit"]
                    assert not r["optional_count_changes"]
                    for j, series in enumerate(r["query_ns"]):
                        assert len(series) == nq and all(
                            len(v) == rounds and 0 < min(v) <= max(v) < math.inf for v in series
                        )
                        times[name + "_" + mode][j].extend(median(v) / 1000 for v in series)
                        if cold:
                            reads = r["io_bytes"][j]
                            assert len(reads) == nq and all(len(v) == rounds and min(v) >= 0 for v in reads)
                            io[j] += sum(map(sum, reads))
        results[str(1 << shift)] = dict(builds=builds, timing={k: latency(v) for k, v in times.items()}, reads=io)
    return results


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
