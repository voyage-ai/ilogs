"""Token-pair A/B summary (report 01b Table 0b): rows of one or more jobs in data/benchmarks/results/v15_gb/bench.jsonl,
grouped by set and arm tag (GB_TAG). Pair arms code events (one pair = one event); their steady unzip rate is converted to
ORIGINAL residual tokens/s with the archive's tokens per event (stats residual / events; the steady phase is taken to have the
archive's mix). Per-GB minutes use long_bench_table.gb_estimate on the converted row (zip GPU rate is already per original
token). Prints a table and writes data/benchmarks/results/pair_dict/ab_<jobs>.json.
Run: .venv/bin/python data/benchmarks/pairs_ab_table.py JOB [JOB ...]"""
import copy, json, statistics as S, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import long_bench_table as LB  # noqa: E402

jobs = sys.argv[1:]
rows = [json.loads(l) for l in open(ROOT / "data/benchmarks/results/v15_gb/bench.jsonl")]
rows = [r for r in rows if str(r.get("job")) in jobs]
by, order = defaultdict(lambda: defaultdict(list)), []
for r in rows:
    tag = r["arm"].split("[")[-1].rstrip("]")
    order += [tag] if tag not in order else []
    by[r["set"]][tag].append(r)


def orig(r):
    """The row with unzip counts in original residual tokens."""
    q = copy.deepcopy(r)
    tpe = (r.get("unzip_stats") or {}).get("tokens_per_event") or 1.0
    for k in ("steady_tokens", "tokens_total"):
        if q["unzip_stats"].get(k):
            q["unzip_stats"][k] = q["unzip_stats"][k] * tpe
    return q, tpe


out = {}
for s, arms in by.items():
    print(f"\n{s}")
    print(f"{'arm':12s} n  {'steady orig tok/s':>18s} {'ev/s':>8s} {'ms/step':>7s} {'acc':>5s} {'zipGPU':>7s} {'events':>9s} {'tok/ev':>6s} "
          f"{'zip':>5s} {'unzip':>5s} {'slots':>5s} {'ratio':>6s} {'zip/GB':>6s} {'unz/GB':>6s} rt")
    ref = None
    for tag in order:
        rs = arms.get(tag)
        if not rs:
            continue
        m = defaultdict(list)
        for r in rs:
            q, tpe = orig(r)
            u = r["unzip_stats"]
            ev_s = u["steady_tokens"] / u["steady_s"] if u.get("steady_s") else None
            e = LB.gb_estimate(q)
            m["steady"].append(ev_s * tpe if ev_s else 0); m["ev_s"].append(ev_s or 0)
            m["ms"].append(1000 * u["unzip_gpu_s"] / max(u["unzip_steps"], 1)); m["acc"].append(u.get("accepted_per_step") or 0)
            m["zip_gpu"].append(r["stats"].get("zip_gpu_s") or 0); m["events"].append(r["stats"].get("events") or r["stats"].get("residual"))
            m["tpe"].append(tpe); m["zip"].append(r["zip_s"]); m["unzip"].append(r["unzip_s"]); m["ratio"].append(r["ratio"])
            m["zip_gb_min"].append(e[0] / 60 if e else 0); m["unzip_gb_min"].append(e[1] / 60 if e else 0)
        a = {k: S.mean(v) for k, v in m.items()}
        a.update(n=len(rs), steady_sd=S.pstdev(m["steady"]), slots=rs[0].get("slots"), rt=all(r["roundtrip"] for r in rs),
                 sha=sorted({r.get("sha") for r in rs}), jobs=sorted({r["job"] for r in rs}),
                 pair_rec_bytes=rs[0]["stats"].get("pair_rec_bytes"), pair_n=rs[0]["stats"].get("pair_n"), saved_pct=rs[0]["stats"].get("events_saved_pct"))
        ref = ref or a
        d = lambda k: f"({100 * (a[k] / ref[k] - 1):+.1f}%)" if ref is not a and ref[k] else ""  # noqa: E731
        print(f"{tag:12s} {a['n']}  {a['steady']:9.0f}{d('steady'):>9s} {a['ev_s']:8.0f} {a['ms']:7.2f} {a['acc']:5.2f} {a['zip_gpu']:7.1f} "
              f"{a['events']:9.0f} {a['tpe']:6.3f} {a['zip']:5.0f} {a['unzip']:5.0f} {a['slots']!s:>5s} {a['ratio']:6.2f} "
              f"{a['zip_gb_min']:6.1f} {a['unzip_gb_min']:6.1f} {'ok' if a['rt'] else 'FAIL'}  sd {a['steady_sd']:.0f}")
        out.setdefault(s, {})[tag] = a
p = ROOT / "data/benchmarks/results/pair_dict" / f"ab_{'_'.join(jobs)}.json"
p.write_text(json.dumps(out, indent=1))
print(p)
