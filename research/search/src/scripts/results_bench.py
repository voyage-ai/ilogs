"""Roll up the TB baseline runners' numeric measurements by physical shard.
Use the bench/ directory with ilogs/, cpp/out/, inf/, lines/out/ under it.
Use --seven for the C++ and line-based comparisons. Add --partial to inspect incomplete runs.
Before publishing, independently verify source manifests and physical event ordering.
"""
import argparse
import json
import statistics
from pathlib import Path
from collections import defaultdict

NAMES = ["scan", "trigram", "sa", "rg", "grep", "duckdb", "tantivy", "igm", "infinigram"]
TOKENS = {"tantivy", "infinigram"}


def get(p):
    return json.loads(p.read_bytes())


def quantiles(v):
    if not v:
        return None
    v = sorted(v)
    assert v[0] >= 0
    return [statistics.median(v), v[int(0.99 * len(v))]]


def source(root, name, k, catalog):
    if name in ("scan", "trigram", "sa"):
        folder = root / "cpp/out" / f"{k:02d}"
        path = folder / f"{name}.build.json"
        if not path.exists():
            return
        meta = get(path)
        assert meta["query_digest"] == catalog["query_digest"]
        assert meta["kind"] == name and int(meta["segment"]) == k
        rows = [json.loads(s) for s in (folder / f"{name}.jsonl").read_bytes().splitlines()]
    elif name in ("igm", "infinigram"):
        paths = sorted((root / "inf").glob(f"{name}.full.{k}.*/result.json"))
        if not paths:
            return
        paths = [x for x in paths if get(x)["status"] == 0]
        if not paths:
            return
        assert len(paths) == 1
        meta = get(paths[0])
        assert meta["status"] == 0 and meta["qhash"] == catalog["queries_sha256"]
        assert meta["bytes"] == sum(meta["files"].values())
        assert meta["segment"] == k and meta["engine"] == name
        rows = meta.pop("rows")
    else:
        path = root / "lines/out" / str(k) / f"{name}.json"
        if not path.exists():
            return
        meta = get(path)
        normalized = get(path.with_name("lines.json"))
        assert normalized["bytes"] == meta["input_bytes"] and normalized["docs"] == meta["events_indexed"]
        meta["prep_s"] = normalized["prepare_s"]
        assert meta["queries_sha256"] == catalog["queries_sha256"] and meta["segment"] == k
        assert meta["complete"] and not meta["smoke"]
        if name == "tantivy":
            assert sum(x.get("reason") == "no_tokens" for x in meta["rows"]) == 17
            assert not any(x.get("reason") == "parser" for x in meta["rows"])
        rows = meta.pop("rows")
    expected = {"scan": 100, "rg": 100, "grep": 40, "duckdb": 100}.get(name, 2000)
    assert len(rows) == expected
    if name == "sa":
        assert all((x["events"] == -1) == (x["occ"] > 20_000_000) for x in rows)
    if name in ("scan", "trigram"):
        assert all(x["early_agrees"] for x in rows)
    return meta, rows


def summarize(root, complete=True, seven=False):
    catalog = get(root / "lines/catalog.json")
    ref = []
    for k in range(21):
        d = root / "ilogs" / str(k)
        assert (d / "done").exists() and (d / "q.sha").read_text().strip() == catalog["query_digest"]
        a, b = [get(d / f"rc16c_{j}.json")["rows"] for j in (1, 2)]
        assert len(a) == len(b) == 2000
        for x, y in zip(a, b):
            for field in ("events", "occ", "top"):
                assert x[field] == y[field]
            for key in ("events_s", "count_s"):
                x[key] = (x[key] + y[key]) / 2
        ref.append((get(d / "build_rc16c.json"), a))
    result = {}
    mini_errors = defaultdict(lambda: defaultdict(set))
    if seven:
        cpp = get(root / "cpp/sets.json")
        assert cpp["sets"] == catalog["sets"] and cpp["query_digest"] == catalog["query_digest"]
    for name in (NAMES[:7] if seven else NAMES):
        totals = dict(shards=[], events=0, top=0, occ=0, diff_events=0, diff_top=0, diff_occ=0,
                      event_attempts=0, bytes=0, build_s=0, prep_s=0, missing_early=0)
        times = {key: [] for key in ("events_s", "count_s", "matched_events_s", "matched_count_s")}
        for k, (control, ref_rows) in enumerate(ref):
            item = source(root, name, k, catalog)
            if item is None:
                assert not complete, (name, k)
                continue
            meta, rows = item
            assert meta.get("docs", meta.get("events_indexed")) == control["events"]
            if name not in ("igm", "infinigram"):
                assert meta.get("text_bytes", meta["input_bytes"]) == control["text"]
            totals["shards"].append(k)
            for key in ("bytes", "build_s", "prep_s"):
                totals[key] += meta.get(key, 0)
            totals["missing_early"] += meta.get("early_mismatches", 0)
            threads = meta.get("threads", meta.get("cpus"))
            assert totals.setdefault("threads", threads) == threads and threads > 0
            totals["event_attempts"] += 100 if name in ("igm", "infinigram") else len(rows)
            for i, x in enumerate(rows):
                y = ref_rows[i]
                for key, timing in (("occ", "count_s"), ("events", "events_s"), ("top", None)):
                    if key == "occ" and name not in ("sa", "igm", "infinigram"):
                        continue
                    if key == "top" and x.get("events") in (-1, None):
                        continue
                    z = x.get(key)
                    if z in (-1, None):
                        continue
                    if key == "top":
                        assert len(z) == min(10, x["events"]) and z == sorted(set(z), reverse=True)
                        assert all(0 <= j < control["events"] for j in z)
                    totals[key] += 1
                    if z != y[key]:
                        totals["diff_" + key] += 1
                        if name == "igm":
                            assert key != "occ", (name, k, i, key)
                            mini_errors[k][key].add(i)
                        else:
                            assert name in TOKENS, (name, k, i, key)
                    if timing:
                        times[timing].append(x[timing])
                        times["matched_" + timing].append(y[timing])
        totals.update({k: quantiles(v) for k, v in times.items()})
        result[name] = totals
    # Explicitly account for every disagreement against both independent literal implementations.
    # Full runs must be audited before any results are exported.
    if complete and not seven:
        rows = get(root / "inf/check_mini.json")
        assert len(rows) == 21
        for k in range(21):
            assert rows[str(k)]["engine_stage"] == "result"
            other = rows[str(k)]["references"]
            for comparison in ("scan", "trigram"):
                for key in ("events", "top"):
                    audit = other[comparison][key]
                    assert audit["tested"] == 100 - rows[str(k)]["timeouts"]
                    assert set(audit["bad_qids"]) == mini_errors[k][key], (k, comparison, key)
            assert other["sa"]["occ"] == {"tested": 2000, "bad_qids": []}
        assert result["igm"]["events"] == 2100 - sum(r["timeouts"] for r in rows.values())
        assert not result["igm"]["diff_occ"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--seven", action="store_true", help="Only the C++ and line-based engines")
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, not args.partial, args.seven), indent=2))
