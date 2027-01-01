"""Validate all real network responses against the single-segment runs and summarize client times."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def read(file):
    return json.loads(file.read_bytes())


def summary(values):
    values = sorted(values)
    assert all(math.isfinite(t) and t > 0 for t in values)
    return [median(values), values[int(len(values) * 0.99)]]


def export(folder, variant, smoke=False):
    """Use the same previous v16 single-segment answer files for both distributed trials."""
    directory = folder.parents[2] / "tb18"
    manifest = (directory / "frozen" / (variant + ".manifest")).read_bytes()
    for rank in range(4):
        assert (folder / f"frozen_{rank}.sha").read_text().strip() == hashlib.sha256(manifest).hexdigest()
    size, workers, requests, passes = (4, 2, 300, 2) if smoke else (21, 4, 2000, 3)
    original = folder.parents[1] / "bench/ilogs"
    inventory = [read(folder / f"node{k}.json") for k in range(workers)]
    assert len({r["addr"][0] for r in inventory}) == workers
    assert len({r["sha"] for r in inventory}) == 1
    builds = [read(folder / f"build_{k}.json") for k in range(size)]
    assert len({load["host"] for load in builds}) == workers
    assert len({load["threads"] for load in builds}) == 1
    ram = {r.get("ram", True) if smoke else r["ram"] for r in inventory}
    assert len(ram) == 1 and isinstance(next(iter(ram)), bool)
    if not smoke:
        assert sum(b["size"] for b in builds) > 0
        assert len({r["ids"][0] for r in inventory}) == workers
    assert [k for r in inventory for k in r["ids"]] == list(range(size))
    for host in inventory:
        assert host["docs"] == [builds[k]["events"] for k in host["ids"]]
        assert len({builds[k]["host"] for k in host["ids"]}) == 1
    bases = []
    docs = 0
    shards = []
    for k, build in enumerate(builds):
        bases.append(docs)
        docs += build["events"]
        if smoke:
            rows = read(folder / f"single_{k}.json")["rows"]
        else:
            ref = original / str(k)
            assert (ref / "done").is_file() and (ref / "q.sha").read_text().strip() == inventory[0]["sha"]
            initial = read(ref / "build_rc16c.json")
            assert build["threads"] == 64 and build["size"] == sum(build["files"].values())
            paired = read(directory / variant / str(k) / f"build_{variant}.json")
            assert build["size"] == paired["size"] and build["files"] == paired["files"]
            for field in ("events", "text"):
                assert build[field] == initial[field]
            rows = read(ref / "rc16c_1.json")["rows"]
            repeat = read(ref / "rc16c_2.json")["rows"]
            assert len(rows) == len(repeat) == requests
            assert all(a[f] == b[f] for a, b in zip(rows, repeat) for f in ("occ", "events", "top"))
        assert len(rows) >= requests
        shards.append(rows)
    if not smoke:
        assert not next(iter(ram))
        assert docs == 4554170931
        assert sum(b["text"] for b in builds) == 1011494684966 + 1 + docs
    net = read(folder / "network.json")
    assert len(net) == 1000
    measures = [read(folder / f"round{a}.json") for a in range(1, passes + 1)]
    for run in measures:
        assert len(run) == requests
        for i, row in enumerate(run):
            for field in ("occ", "events"):
                assert row[field] == sum(shard[i][field] for shard in shards), (i, field)
            top = [bases[k] + v for k in reversed(range(size)) for v in shards[k][i]["top"]][:10]
            assert row["top"] == top == sorted(set(top), reverse=True)
            assert len(top) == min(10, row["events"]) and all(0 <= x < docs for x in top)
            for method in ("count", "events"):
                assert 0 < row[method + "_max_s"] <= row[method + "_s"] < math.inf

    def times(key):
        return summary([median(run[i][key] for run in measures) for i in range(requests)])

    per_pass = [{key: summary(row[key] for row in run) for key in ("count_s", "events_s")} for run in measures]
    return dict(
        per_pass=per_pass,
        segments=size,
        workers=workers,
        documents=docs,
        requests=requests,
        passes=passes,
        ram=next(iter(ram)),
        threads_per_build=builds[0]["threads"],
        text_bytes=sum(b["text"] for b in builds),
        index_bytes=sum(b["size"] for b in builds),
        build_wall_sum_s=sum(b["seconds"]["all"] for b in builds),
        build_worker_max_s=max(sum(builds[k]["seconds"]["all"] for k in host["ids"]) for host in inventory),
        segments_per_worker=[len(r["ids"]) for r in inventory],
        echo_s=summary(net),
        timing={f: times(f) for f in ("count_s", "events_s", "count_max_s", "events_max_s")},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("variant")
    args = p.parse_args()
    print(json.dumps(export(args.folder.resolve(), args.variant), indent=2))
