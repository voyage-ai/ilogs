"""Report 00's 10 MB view from real 10 MB archives (2026-12-14, ilogs-reports), replacing the interpolation between the small t1
run and the 64 MB run (long_bench_table.mb10_estimate) for the final release.

Reads the bench.jsonl rows tagged [mb10m] (slurm_scripts/il00_mb10.sh: the first 10 MB of rate_enwik8 / rate_pairlogs, one archive
per (version, segment, set), run twice; the last run is used, its first-use JIT paid by the first) and writes each (version,
segment)'s parts {set: [ratio, zip s, unzip s, exact]} (times with one model load; the ratio stays the interpolated one, which is
on the benchmark files: the first 10 MB of a rate set is other text, e.g. PairLogs' first sessions code at 17.9x against 14.3x for
the benchmark files at 8K, so only its times are used) into the "mb10" entries of
prn_gb_table_v21_1.json ("v21.1 <seg>") and prn_gb_table_v21_final_long.json ("v21v7l <seg>"), keeping the interpolated entry
under "interp". Run from research/compress: .venv/bin/python data/benchmarks/mb10_measured.py
"""
import json
import sys

sys.path.insert(0, "data/benchmarks")
import long_bench_table as L  # noqa: E402

TARGETS = {"ilogs-gpu-v21.1": (L.V21FINAL, "v21.1"), "ilogs-gpu-v21-long-window": (L.V21FINAL_LONG, "v21v7l")}


def main():
    last = {}
    for line in open(L.GBRES):
        if "[mb10m]" in line:
            r = json.loads(line)
            if r.get("version") in TARGETS and r["set"].startswith("rate_"):
                last[(r["version"], r["segment"], r["set"][5:])] = r
    for ver, (path, model) in TARGETS.items():
        d = json.loads(path.read_text())
        m10 = d.setdefault("mb10", {})
        for seg in sorted({s for v, s, _ in last if v == ver}):
            rs = {p: last.get((ver, seg, p)) for p in ("enwik8", "pairlogs")}
            if not all(rs.values()):
                continue
            key = f"{model} {seg}"
            old = m10.get(key)
            o = old.get("interp", old) if old else None
            if not o:
                continue
            parts = {p: [o["parts"][p][0], r["zip_s"] + (r.get("load_s") or 0), r["unzip_s"] + (r.get("load_s") or 0),
                         bool(r["roundtrip"]) and o["parts"][p][3]] for p, r in rs.items()}
            ratio, z, u = L.wmean({p: tuple(v) for p, v in parts.items()})
            m10[key] = dict(ratio=ratio, zip_s=z, unzip_s=u, exact=all(v[3] for v in parts.values()), parts=parts, measured=True,
                            jobs=sorted({r["job"] for r in rs.values()}), interp=o,
                            first10mb_ratio={p: r["ratio"] for p, r in rs.items()})
            print(f"{key:14} ratio {ratio:.3f} zip {z:.1f} s unzip {u:.1f} s"
                  + f"  (interpolated: {o['zip_s']:.1f} s, {o['unzip_s']:.1f} s)")
        path.write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
