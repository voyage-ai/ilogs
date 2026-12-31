"""Check the infini-gram benchmark snapshot and export only matched aggregates.

Run with the directory of a synchronized report.json, including each matched
engine, its reference measurements, and its local verification records.
"""

from pathlib import Path
import json
import math
import sys


def timing(arm, size):
    assert arm["threads"] and min(arm["threads"]) > 0
    assert arm[size] > 0 and 0 < arm["build_max_s"] <= arm["build_s"]
    out = dict(threads=arm["threads"], index=arm[size], build_s=arm["build_s"])
    assert arm["count_s"]["n"] == arm["count_max_s"]["n"] == 2000
    for label, field in [("serial", "count_s"), ("parallel", "count_max_s")]:
        a = arm[field]
        assert 0 < a["p50"] <= a["p99"] < math.inf
        out[label] = [a[param] * 1e6 for param in ["p50", "p99"]]
    return out


def export(path):
    doc = json.loads((path / "report.json").read_bytes())
    assert len(doc["query_digest"]) == 64
    out = dict(lost_s=doc["allocation"]["preempted_before_counts_s"])
    for eng in ("igm", "infinigram"):
        item = doc["engines"][eng]
        local, test, ref = item["local"], item["matched"], doc["subset_controls"][eng]
        assert test["query_digest"] == doc["query_digest"]
        ids = test["segments"]
        assert ids == ref["segments"] == local["segments_with_counts"] == sorted(set(ids))
        assert sorted(ids + local["missing_counts"]) == list(range(21))
        assert local["requested_segments"] == 21
        obs = local["observed"]
        n = obs["counts"]
        assert n == 2000 * len(ids) and n + local["counts_not_observed"] == 42000
        assert obs["enumerated"] + obs["timeout"] == obs["attempted"] <= 100 * len(ids)
        assert obs["attempted"] + local["enumerations_not_observed"] == 2100
        a, b = test["engines"][eng], test["engines"]["sa"]
        assert a["segments"] == b["segments"] == ids
        assert a["physical_events"] == b["physical_events"] == ref["v16"]["docs"] == obs["docs"]
        assert a["input_bytes"] == b["input_bytes"] == ref["sa"]["raw_jsonl_bytes"]
        assert b["text_bytes"] == ref["sa"]["text_bytes"] == ref["v16"]["text_bytes"]
        assert a["index_bytes"] == obs["index_bytes"] and b["index_bytes"] == ref["sa"]["bytes"]
        assert math.isclose(a["build_s"], item["allocation"]["completed_build_s_with_counts"])
        assert sorted(map(int, local["per_segment"])) == ids
        for key in ("counts", "attempted", "timeout", "enumerated", "index_bytes", "docs"):
            assert sum(s[key] for s in local["per_segment"].values()) == obs[key]
        assert all(s["counts"] == 2000 and s["attempted"] <= 100 for s in local["per_segment"].values())
        onsite, merged = {}, {}
        for key in ("occ", "events", "top"):
            compared, different = ref["native_local_vs_v16"][key]
            assert compared == (n if key == "occ" else obs["enumerated"])
            assert 0 <= different <= compared
            base = local["comparison"]["sa" if key == "occ" else "scan"][key]
            assert base["jointly_answered"] == compared and base["different"] == different
            onsite[key] = [different, compared]
            full = a["difference_vs_sa"][key]
            assert 0 <= full["unequal"] <= full["tested"] <= (2000 if key == "occ" else 100)
            merged[key] = [full["unequal"], full["tested"]]
        assert merged["occ"][1] == 2000
        result = dict(
            segments=ids,
            text=b["text_bytes"],
            attempted=obs["attempted"],
            timeout=obs["timeout"],
            missing=local["enumerations_not_observed"],
            local=onsite,
            merged=merged,
            measurements={
                eng: timing(a, "index_bytes"),
                "v16": timing(ref["v16"], "bytes"),
                "sa": timing(ref["sa"], "bytes"),
            },
        )
        out[eng] = result
    return out


if __name__ == "__main__":
    print(json.dumps(export(Path(sys.argv[1])), indent=2))
