"""Report 01c validation results (release gate and Sec. 6.1) from data/benchmarks/results/v15_gb/bench.jsonl:
  1. Real 1 GB Loghub archive (gb_loghub, job il01c-gb_loghub) against the Fig. 2a per-GB estimator (long_bench_table.gb_estimate,
     as gb_points / loghub_points call it) fed with t1_loghubgb (8K) and rate_loghubgb (8K; 4K lends the steady rate) of the same
     job; measured / uncalibrated-estimate factors next to the enwik9 ones (recomputed here the same way for v19 at 8K, job 2677995).
  2. Blind transfer test (job il01c-blind): per agent and cohort (fresh = never-trained researcharena sessions, familiar = PairLogs
     rate_<agent> and t1_<agent>), ratio, zip / unzip s, exact round trip and J per GB for v19.9, v18.11-no-gains and v19, and the
     candidate / reference change per cohort.
Writes data/benchmarks/results/freeze/v19_9_validation.json and prints the tables.
Run: .venv/bin/python data/benchmarks/c01c_validate.py [--gb-job J] [--blind-job J]
"""
import argparse, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "benchmarks")); sys.path.insert(0, str(ROOT))
import long_bench_table as L  # noqa: E402

BENCH = ROOT / "data/benchmarks/results/v15_gb/bench.jsonl"
OUT = ROOT / "data/benchmarks/results/freeze/v19_9_validation.json"
AGENTS = ("claudecode", "codex", "opencode")
VERS = ("ilogs-gpu-v19.9", "ilogs-gpu-v18.11-no-gains", "ilogs-gpu-v19")
REF = "ilogs-gpu-v18.11-no-gains"


def estimate(a, rate8, rate4):
    """(zip s, unzip s, parts) per GB, uncalibrated and calibrated, as gb_points does at 8K."""
    e = L.gb_estimate(a, rate8)
    if not e and rate4:
        u = rate8["unzip_stats"]
        e = L.gb_estimate(a, dict(rate4, stats=rate8["stats"], unzip_stats=dict(rate4["unzip_stats"], drain_s=u.get("drain_s") or u["unzip_gpu_s"])))
    if not e:
        return None
    return dict(zip_cal=e[0], unzip_cal=e[1], zip_raw=e[0] / L.ZIP_CAL, unzip_raw=e[1] / L.UNZIP_CAL, parts=e[2])


def calib(gb, a, rate8, rate4):
    e = estimate(a, rate8, rate4)
    load = gb.get("load_s", 0.0)
    meas = dict(zip_s=gb["zip_s"], unzip_s=gb["unzip_s"], load_s=load, zip_s_with_load=gb["zip_s"] + load, unzip_s_with_load=gb["unzip_s"] + load,
                ratio=gb["ratio"], bytes=gb["bytes"], exact=gb["roundtrip"], job=gb["job"], sha=gb.get("sha"),
                in_sha256=gb.get("in_sha256"), restored_sha256=gb.get("restored_sha256"))
    # the estimator charges the model load once in each direction, so compare with measured time + load
    f = dict(zip=meas["zip_s_with_load"] / e["zip_raw"], unzip=meas["unzip_s_with_load"] / e["unzip_raw"]) if e else None
    mb = ((a.get("stats") or {}).get("mask_bytes") or 0) + ((a.get("stats") or {}).get("gains_bytes") or 0)
    ra = a["bytes"] / (a["bytes"] / a["ratio"] - mb * (1 - a["bytes"] / 1e9))
    return dict(measured=meas, estimate=e, factor=f, est_ratio=ra, t1_ratio=a["ratio"], rate_ratio=rate8["ratio"],
                jobs=sorted({gb["job"], a["job"], rate8["job"]} | ({rate4["job"]} if rate4 else set())))


def last(R, **kw):
    for r in reversed(R):
        if all((r.get(k) == v) if not callable(v) else v(r.get(k)) for k, v in kw.items()):
            return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gb-job"); ap.add_argument("--blind-job", nargs="*", help="the blind job and its overlap-sensitivity follow-up")
    a = ap.parse_args()
    R = [json.loads(l) for l in open(BENCH)]
    out = {}
    # enwik9 check of the method (v19 8K): gb row of job 2677995, Fig. 2a's v19 8K t1 / rate rows
    g = last(R, set="gb_enwik9", job="2677995")
    t = last(R, set="t1_enwik8", version="ilogs-gpu-v19", segment=8192, arm=lambda x: " [" not in x)
    if g and t:
        r8 = last(R, set="rate_enwik8", job=t["job"], arm=t["arm"]) or last(R, set="rate_enwik8", version="ilogs-gpu-v19", segment=8192, arm=t["arm"])
        r4 = last(R, set="rate_enwik8", version="ilogs-gpu-v19", segment=4096, arm=t["arm"], unzip_stats=lambda u: bool(u and u.get("steady_s")))
        out["enwik9_v19_8k"] = calib(g, t, r8, r4)
    J = dict(job=a.gb_job) if a.gb_job else {}
    g = last(R, set="gb_loghub", version="ilogs-gpu-v19.9", **J)
    if g:
        t = last(R, set="t1_loghubgb", version="ilogs-gpu-v19.9", job=g["job"], segment=8192)
        r8 = last(R, set="rate_loghubgb", version="ilogs-gpu-v19.9", job=g["job"], segment=8192)
        r4 = last(R, set="rate_loghubgb", version="ilogs-gpu-v19.9", job=g["job"], segment=4096)
        if t and r8:
            out["loghub_gb_v199_8k"] = calib(g, t, r8, r4)
    # blind transfer test
    jb = a.blind_job or [(last(R, set="fresh_codex") or {}).get("job"), (last(R, set="fresh_lowov") or {}).get("job")]
    known = {f"{c}_{x}" for c in ("fresh", "rate", "t1", "fresh_clean") for x in AGENTS} | {"fresh_lowov"}
    rows = {}
    for r in R:
        if r.get("job") in jb and r["set"] in known and "[01c]" in r["arm"]:
            rows[(r["set"], r["version"])] = r
    bl = {}
    for (s, v), r in rows.items():
        mb = r["bytes"] / 1e9
        bl.setdefault(s, {})[v] = dict(ratio=r["ratio"], bytes=r["bytes"], out_bytes=r["out_bytes"], zip_s=r["zip_s"], unzip_s=r["unzip_s"],
                                       exact=r["roundtrip"] and (r.get("in_sha256") == r.get("restored_sha256")),
                                       J_per_GB=(1.2 * r["zip_s"] + r["unzip_s"]) / 60 / mb, inputs=r["inputs"])
    coh = {}
    for c, sets in (("fresh", [f"fresh_{x}" for x in AGENTS]), ("fresh_clean", ["fresh_claudecode", "fresh_clean_codex", "fresh_opencode"]),
                    ("fresh_lowov", ["fresh_lowov"]), ("familiar_rate", [f"rate_{x}" for x in AGENTS]), ("familiar_long", [f"t1_{x}" for x in AGENTS])):
        for v in VERS:
            rs = [bl[s][v] for s in sets if s in bl and v in bl[s]]
            if len(rs) != len(sets):
                continue
            nb, ob = sum(x["bytes"] for x in rs), sum(x["out_bytes"] for x in rs)
            z, u = sum(x["zip_s"] for x in rs), sum(x["unzip_s"] for x in rs)
            coh.setdefault(c, {})[v] = dict(ratio=nb / ob, gm_ratio=math.exp(sum(math.log(x["ratio"]) for x in rs) / len(rs)), zip_s=z, unzip_s=u,
                                           J_per_GB=(1.2 * z + u) / 60 / (nb / 1e9), bytes=nb, exact=all(x["exact"] for x in rs))
        if c in coh and REF in coh[c]:
            ref = coh[c][REF]
            for v, x in coh[c].items():
                x["vs_ref"] = dict(ratio_rel=x["ratio"] / ref["ratio"] - 1, J_rel=x["J_per_GB"] / ref["J_per_GB"] - 1)
    for s, d in bl.items():
        if REF in d:
            for v, x in d.items():
                x["vs_ref"] = dict(ratio_rel=x["ratio"] / d[REF]["ratio"] - 1, J_rel=x["J_per_GB"] / d[REF]["J_per_GB"] - 1)
    out["blind"] = dict(job=jb, per_set=bl, cohorts=coh)
    OUT.write_text(json.dumps(out, indent=1, default=str) + "\n")
    for k in ("enwik9_v19_8k", "loghub_gb_v199_8k"):
        if k in out:
            x = out[k]; m, e = x["measured"], x["estimate"]
            print(f"{k}: measured zip {m['zip_s_with_load'] / 60:.2f} unzip {m['unzip_s_with_load'] / 60:.2f} min at {m['ratio']:.3f} exact {m['exact']}; "
                  f"estimate raw {e['zip_raw'] / 60:.2f} / {e['unzip_raw'] / 60:.2f}, calibrated {e['zip_cal'] / 60:.2f} / {e['unzip_cal'] / 60:.2f} at {x['est_ratio']:.3f}; "
                  f"factor zip {x['factor']['zip']:.3f} unzip {x['factor']['unzip']:.3f}; jobs {x['jobs']}")
    for c, d in coh.items():
        for v, x in d.items():
            print(c, v, f"ratio {x['ratio']:.3f} J {x['J_per_GB']:.2f} exact {x['exact']}", x.get("vs_ref"))
    print(OUT)


if __name__ == "__main__":
    main()
