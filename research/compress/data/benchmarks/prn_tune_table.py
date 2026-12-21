"""Per-GB effect of speed-only engine knobs on ilogs-gpu-v20-p13-cand (slurm_scripts/il01b_prn_tune.sh): each tuning arm's
64 MB rate row (arm "... [tune-<arm>]") paired with P13's Table 1 row of the main bench job at the same segment
(prn_gb_table.py's jobs) in long_bench_table.gb_estimate; at 8K, where a 64 MB run never fills the slots, the steady rate comes
from the same arm at 4K and the drain from the 8K run (as gb_points). Weighted with wmean; J = 1.2 x zip + unzip (min per GB).
Bytes: every arm's sha must equal base's.
Run: .venv/bin/python data/benchmarks/prn_tune_table.py MAINJOB4K MAINJOB8K TUNEJOB4K TUNEJOB8K"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_bench_table as L  # noqa: E402

V = "ilogs-gpu-v20-p13-cand"
m4, m8, t4, t8 = sys.argv[1:5]
def _rows(f):  # skip a line another running job is still writing
    for l in open(f):
        try:
            yield json.loads(l)
        except json.JSONDecodeError:
            pass
R = list(_rows(L.GBRES))
t1 = {(r["segment"], r["set"][3:]): r for r in R if r.get("version") == V and r["job"] in (m4, m8) and r["set"].startswith("t1_")}
tune = {}
for r in R:
    if r.get("version") == V and r["job"] in (t4, t8) and "[tune-" in r["arm"]:
        tune[(r["segment"], r["arm"].split("[tune-")[1][:-1], r["set"][5:])] = r
arms = [a for a in dict.fromkeys(k[1] for k in tune) if a != "warm"]
out, base = [], {}
print(f"{'seg':>5} {'arm':6} {'slots':>5} {'zip':>6} {'unzip':>6} {'J':>6} {'dJ':>6}  same bytes  (PairLogs drain/steady s)")
for seg in (4096, 8192):
    for a in arms:
        d, ok, slots, info = {}, True, None, ""
        for part in ("enwik8", "pairlogs"):
            rate, a1 = tune.get((seg, a, part)), t1.get((seg, part))
            if not (rate and a1):
                continue
            ok &= rate["sha"] == tune.get((seg, "base", part), rate)["sha"] and rate["roundtrip"]
            slots = rate["slots"]
            src = rate
            if not L.gb_steady(rate):
                r4 = tune.get((4096, a, part)) or tune.get((4096, "base", part))
                u = rate["unzip_stats"]
                src = dict(r4, stats=rate["stats"], unzip_stats=dict(r4["unzip_stats"], drain_s=u.get("drain_s") or u["unzip_gpu_s"]))
            e = L.gb_estimate(a1, src)
            if e:
                d[part] = (a1["ratio"], e[0], e[1])
            if part == "pairlogs":
                info = f"{rate['unzip_stats'].get('drain_s')}/{rate['unzip_stats'].get('steady_s')}"
        if len(d) < 2:
            continue
        _, z, u = L.wmean(d)
        J = 1.2 * z / 60 + u / 60
        if a == "base":
            base[seg] = J
        print(f"{seg:>5} {a:6} {slots:>5} {z / 60:6.2f} {u / 60:6.2f} {J:6.2f} {J - base.get(seg, J):+6.2f}  {ok}  ({info})")
        out.append(dict(segment=seg, arm=a, slots=slots, zip_min=z / 60, unzip_min=u / 60, J=J, same_bytes=ok))
Path("data/benchmarks/results/v15_gb/prn_tune_table.json").write_text(json.dumps(dict(jobs=sys.argv[1:5], rows=out), indent=1))

# Slots (kv_gb): at 64 MB / 4K more slots leave no steady phase, so the PairLogs steady rate and drain come from the 128 MB runs
# of the r128 job (arms p13b / p13kv42 / p13kv50), zip and CPU per byte from the 64 MB base2 run; enwik8 from the 64 MB kv arms;
# 8K: steady from 4K, drain from the 8K 64 MB kv arm. Run with a 5th argument: the r128 job.
if len(sys.argv) > 5:
    r128 = sys.argv[5]
    b64 = {r["set"][5:]: r for r in R if r.get("job") == t4 and r["arm"].endswith("[tune-base2]")}
    t128 = {r["arm"].split("[t128-")[1][:-1]: r for r in R if r.get("job") == r128 and "[t128-" in r["arm"]}
    print("slots (kv_gb) per GB:")
    for seg, jt, jm in ((4096, None, m4), (8192, t8, m8)):
        for arm, kv in (("p13b", "base2"), ("p13kv42", "kv42"), ("p13kv50", "kv50")):
            d = {}
            for part in ("enwik8", "pairlogs"):
                if part == "pairlogs":
                    x, b = b64[part], t128[arm]
                    x = dict(x, slots=b["slots"], unzip_stats=b["unzip_stats"],
                             unzip_s=x["unzip_s"] - x["unzip_stats"]["unzip_gpu_s"] + b["unzip_stats"]["unzip_gpu_s"])
                else:
                    x = tune[(4096, kv, part)]
                if jt:
                    r8 = tune[(8192, kv, part)]
                    x = dict(x, stats=r8["stats"], unzip_stats=dict(x["unzip_stats"], drain_s=r8["unzip_stats"]["drain_s"]))
                a = next(r for r in R if r.get("job") == jm and r.get("version") == V and r["set"] == f"t1_{part}")
                e = L.gb_estimate(a, x)
                d[part] = (a["ratio"], e[0], e[1])
            _, z, u = L.wmean(d)
            print(f"{seg:>5} {arm:8} slots {x['slots']:>5}  zip {z / 60:.2f}  unzip {u / 60:.2f}  J {1.2 * z / 60 + u / 60:.2f}")
            out.append(dict(segment=seg, arm=arm, slots=x["slots"], zip_min=z / 60, unzip_min=u / 60, J=1.2 * z / 60 + u / 60, src="r128"))
    Path("data/benchmarks/results/v15_gb/prn_tune_table.json").write_text(json.dumps(dict(jobs=sys.argv[1:6], rows=out), indent=1))
