"""Tables of the v19 packing probe (data/benchmarks/pack_probe.py counts, data/benchmarks/pack_ab.py A/B, fk_step_prof zip
profile): prints text tables and writes data/benchmarks/results/pack/summary.json.
Run: .venv/bin/python data/benchmarks/pack_table.py"""
import json
from pathlib import Path

R = Path(__file__).resolve().parent / "results" / "pack"
SETS = ["t1_pairlogs", "t1_enwik8", "rate_pairlogs", "rate_enwik8", "heldout_agent", "heldout_syslog"]
pct = lambda a, b: 100 * (a / b - 1)  # noqa: E731
out = dict(counts={}, ab={})
print("A1. counts on v19's residual stream (before copy hints), 16K segments; events change vs the shipped 4,096 pairs")
print(f"{'set':15s} {'MB':>5s} {'packed%':>7s} {'ev/res':>7s} {'ev/KB':>6s} | {'8K':>6s} {'16K':>6s} {'32K':>6s} {'65K':>6s} | {'L2 4K':>6s} {'L2 16K':>6s} {'L2 65K':>6s} | {'arch4K':>6s} | even-run pairs")
for s in SETS:
    f = R / f"{s}.json"
    if not f.exists():
        continue
    d = json.loads(f.read_text()); D = d["dict"]; b = D["4096"]["events"]
    row = dict(bytes=d["bytes"], residual=d["residual"], packed_pct=D["4096"]["packed_tokens_pct"], ev_per_res=D["4096"]["events_per_residual"],
               ev_per_kb=D["4096"]["events_per_kb"], dict_pct={n: round(pct(v["events"], b), 2) for n, v in D.items()},
               l2_pct={n: round(pct(v["events"], b), 2) for n, v in d["level2"].items()}, arch_pct=round(pct(d["archive_top4096"]["events"], b), 2),
               greedy_is_max=d["runs_4096"]["max_pairs"] == d["runs_4096"]["greedy_pairs"],
               even_pair_share=round(100 * d["runs_4096"]["pairs_in_even_runs"] / d["runs_4096"]["greedy_pairs"], 1), zip=d["zip"])
    if "zip_ring" in d:
        row["zip_calls_sim"] = {k: v["calls"] for k, v in d["zip_ring"].items()}
    out["counts"][s] = row
    print(f"{s:15s} {d['bytes'] / 2**20:5.1f} {row['packed_pct']:7.2f} {row['ev_per_res']:7.4f} {row['ev_per_kb']:6.1f} | "
          + " ".join(f"{row['dict_pct'][n]:+6.1f}" for n in ("8192", "16384", "32768", "65536")) + " | "
          + " ".join(f"{row['l2_pct'][n]:+6.1f}" for n in ("4096", "16384", "65536")) + f" | {row['arch_pct']:+6.1f} | {row['even_pair_share']:.1f}% (greedy = max: {row['greedy_is_max']})")
print("\nB1. zip call packing at 16K segments, 16,384 rows per call, zip tile 64 queries")
print(f"{'set':15s} {'segs':>5s} {'<1K':>4s} {'calls':>5s} {'pieces':>6s} {'tilepad%':>8s} {'mkrows%':>7s} {'fill%':>6s}")
for s, row in out["counts"].items():
    z = row["zip"]
    print(f"{s:15s} {z['segments']:5d} {z['segs_lt_1k']:4d} {z['calls']:5d} {z['pieces']:6d} {z['tile_pad_pct']:8.3f} {z['marker_row_pct']:7.3f} {z['call_fill_pct']:6.2f}")
print("\nA2/B2. GPU A/B on v19 at 16K (one job per row group; ratio diff and events vs greedy in the same job)")
print(f"{'set':15s} {'arm':9s} {'ratio':>8s} {'(diff%)':>8s} {'ev/KB':>7s} {'(ev%)':>6s} {'zip_s':>6s} {'unzip_s':>7s} {'rt':>3s} sha")
for s in SETS:
    f = R / f"ab_{s}.json"
    if not f.exists():
        continue
    d = json.loads(f.read_text()); g = d["arms"][0]
    out["ab"][s] = dict(bits=d["bits"], arms=d["arms"], job=d.get("job"))
    for a in d["arms"]:
        print(f"{s:15s} {a['arm']:9s} {a['ratio']:8.4f} {pct(a['ratio'], g['ratio']):+8.2f} {a['events_per_kb']:7.2f} {pct(a['events'], g['events']):+6.2f} "
              f"{a['zip_s']:6.1f} {a.get('unzip_s', float('nan')):7.1f} {str(a.get('roundtrip', '-'))[:1]:>3s} {a['sha']}{' =' if a['sha'] == g['sha'] else ''}")
    b = d["bits"]
    print(f"{'':15s} pass-1 bits/event {b['bits_per_event']:.3f}: pair events {b['bits_per_pair_event']:.3f} ({100 * b['pair_events'] / b['events']:.1f}% of events, "
          f"{100 * b['pair_bits_share']:.1f}% of bits), single {b['bits_per_single_event']:.3f}")
print("\nB2. ILOGS_ZIP_SORT A/B (same job; mean of 2 alternated zips each; diff vs the reference zips)")
print(f"{'set':15s} {'calls':>11s} {'zip_s':>14s} {'zip GPU s':>15s} {'pass-1 GPU s':>15s} same sha")
m = lambda v: sum(v) / len(v)  # noqa: E731
out["zipsort"] = {}
for s in SETS:
    f = R / f"ab_{s}_zipsort.json"
    if not f.exists():
        continue
    d = json.loads(f.read_text()); A = d["arms"]
    ref = [a for a in A if a["arm"] in ("greedy2", "greedy3")]; srt = [a for a in A if a["arm"].startswith("zipsort")]
    r = {k: (m([a[k] for a in ref]), m([a[k] for a in srt])) for k in ("zip_s", "zip_gpu_s", "dp_pass1_gpu_s")}
    cn = out["counts"].get(s, {}).get("zip_calls_sim", {})
    r["same_sha"] = all(a["sha"] == A[0]["sha"] for a in A); r["job"] = d.get("job")
    out["zipsort"][s] = r
    print(f"{s:15s} {str(cn.get('grouped', '-')) + '->' + str(cn.get('sorted', '-')):>11s} " + " ".join(f"{r[k][0]:6.2f}>{r[k][1]:6.2f} ({pct(r[k][1], r[k][0]):+5.1f}%)" for k in ("zip_s", "zip_gpu_s", "dp_pass1_gpu_s")) + f" {r['same_sha']}")
p = R.parent / "fk" / "step_rate_pairlogs_v19s16k.json"
if p.exists():
    d = json.loads(p.read_text()); z = d["zip"]
    out["prof"] = dict(zip=z | {"prof": None}, zip_s=d["zip_s"], zip_gpu_s=d["zip_gpu_s"], unzip_s=d["unzip_s"])
    print(f"\nB3. zip profile rate_pairlogs v19 16K: {z['calls']} calls, {z['rows_total']} rows, {z['wall_s_calls']} s in calls ({z['us_per_row']} us/row), "
          f"full call {z['full_call_ms_median']} ms, idle in call {z['idle_in_call_ms']} ms; zip {d['zip_s']} s, zip GPU {d['zip_gpu_s']:.1f} s")
(R / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
