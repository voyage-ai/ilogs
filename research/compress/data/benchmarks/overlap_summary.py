"""Print the overlap timelines (data/benchmarks/results/overlap/timeline_*.json): GPU idle per phase of zip and unzip.
Run: .venv/bin/python data/benchmarks/overlap_summary.py [FILE ...]"""
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def agg(spans):
    d = {}
    for n, a, b, t in spans:
        x = d.setdefault(n, [0, 0.0, a, b]); x[0] += 1; x[1] += b - a; x[2] = min(x[2], a); x[3] = max(x[3], b)
    return d


def show(f):
    r = json.load(open(f))
    z, u = r["zip"], r["unzip"]
    zs, us = agg(r["zip_spans"]), agg(r["unzip_spans"])
    g = zs.get("gains", [0, 0, 0, 0])
    zb = z["zip_bounds"]
    print(f"\n{r['set']} {r['mb']:g} MB  ratio {r['ratio']:.3f}  rt {r['roundtrip']}  sha {r['sha']}")
    print(f"  ZIP {z['wall']:.2f} s: gains {g[1]:.2f} (prep {r['zip_stats'].get('prep_s')} s under it, waited {r['zip_stats'].get('prep_wait_s')})"
          f" | CPU between gains and first zip call {zb[0] - g[3]:.2f} (pairs {zs.get('pairs', [0, 0])[1]:.2f})"
          f" | zip_bounds {zb[1] - zb[0]:.2f}: GPU busy {z['gpu_busy']:.2f}, host before 1st call {z['host_before_first_forward']:.2f},"
          f" idle between {z['idle_between_calls']['n']} calls {z['idle_between_calls']['sum']:.2f} (median {z['idle_between_calls']['median_ms']} ms),"
          f" after last {z['after_last_call_in_zip_bounds']:.2f} | after zip_bounds (encode, header) {z['wall'] - zb[1]:.2f}")
    d0, d1 = u["decode_span"]
    print(f"  UNZIP {u['wall']:.2f} s: header/setup before decode {d0:.2f} | decode {d1 - d0:.2f}: before 1st replay {u['first_replay'] - d0:.2f}"
          f" (CPU drafter fork {us.get('cpudraft_init', [0, 0])[1]:.2f}, graph captures {us.get('graph_capture', [0, 0])[1]:.2f} total),"
          f" GPU busy {u['gpu_busy_replays']:.2f} ({100 * u['busy_frac_decode']:.1f}% of first..last replay),"
          f" idle between {u['idle_between_chunks']['n']} chunks {u['idle_between_chunks']['sum']:.2f} (median {u['idle_between_chunks']['median_ms']} ms,"
          f" max {u['idle_between_chunks']['max_ms']} ms), in chunks {u['idle_in_chunk']['sum']:.3f}, after last replay {d1 - u['last_replay_end']:.2f}"
          f" | after decode (stream finish) {u['wall'] - d1:.2f} | drain {r['unzip_stats'].get('drain_s')} s, steady {r['unzip_stats'].get('steady_s')} s")


for f in (sys.argv[1:] or sorted(glob.glob(str(ROOT / "data/benchmarks/results/overlap/timeline_*.json")))):
    show(f)
