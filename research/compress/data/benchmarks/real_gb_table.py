"""Summary of the real 1 GB archives (data/benchmarks/real_gb.py, job script slurm_scripts/il01b_real_gb.sh): per arm
(input, version, segment, rep) ratio, zip / unzip minutes end to end (fresh processes, load included), J = 1.2 zip + unzip,
exact round trip, archive sha, and the per-GB estimator's prediction (long_bench_table.gb_estimate, as c01c_validate.estimate
calls it: the arm's Table 1 cut with the 64 MB rate cut of the same version, segment and job, the 4K rate run lending its steady
rate when the long-segment run never fills the GPU) with measured / estimated factors (against the calibrated estimate, and
against the uncalibrated one as ZIP_CAL / UNZIP_CAL were fit). Then 16K against 8K per input on measured J and ratio.
Writes data/benchmarks/results/real_gb_v202/summary.json and prints a table.
Run: .venv/bin/python data/benchmarks/real_gb_table.py"""
import json, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "benchmarks")); sys.path.insert(0, str(ROOT))
import long_bench_table as L  # noqa: E402
from c01c_validate import estimate  # noqa: E402

D = ROOT / "data/benchmarks/results/real_gb_v202"
EST_SETS = {"gb_enwik9": ("t1_enwik8", "rate_enwik8"), "gb_loghub": ("t1_loghubgb", "rate_loghubgb")}
TAG = "gb48/128/marker [rgb]"


def rows():
    for l in open(ROOT / "data/benchmarks/results/v15_gb/bench.jsonl"):
        try:
            yield json.loads(l)
        except json.JSONDecodeError:
            pass


def last(R, **kw):
    for r in reversed(R):
        if all(r.get(k) == v for k, v in kw.items()):
            return r


def est_for(R, a, job):
    t1, rate = EST_SETS[a["set"]]
    k = dict(version=a["version"], arm=TAG, job=job)
    t = last(R, set=t1, segment=a["segment"], **k)
    r8 = last(R, set=rate, segment=a["segment"], **k)
    r4 = last(R, set=rate, segment=4096, **k)
    if not (t and r8):
        return None
    e = estimate(t, r8, r4)
    if not e:
        return None
    mb = ((t.get("stats") or {}).get("mask_bytes") or 0) + ((t.get("stats") or {}).get("gains_bytes") or 0)
    ra = t["bytes"] / (t["bytes"] / t["ratio"] - mb * (1 - t["bytes"] / 1e9))  # header charged once per GB, as c01c_validate
    z, u = e["zip_cal"] / 60, e["unzip_cal"] / 60
    return dict(ratio=ra, rate_ratio=r8["ratio"], zip_min=z, unzip_min=u, J=1.2 * z + u, zip_raw_min=e["zip_raw"] / 60,
                unzip_raw_min=e["unzip_raw"] / 60, J_raw=1.2 * e["zip_raw"] / 60 + e["unzip_raw"] / 60, job=job,
                steady_from=e["parts"]["rate_from"], rate4_used=not L.gb_steady(r8))


def main():
    R = list(rows())
    arms = []
    for f in sorted(D.glob("gb_*_r[1-9].json")):
        a = json.loads(f.read_text())
        if "unzip" not in a:
            continue
        z, u = a["zip"]["total_s"] / 60, a["unzip"]["total_s"] / 60
        m = dict(set=a["set"], version=a["version"], segment=a["segment"], rep=a["rep"], ratio=a["ratio"], zip_min=z, unzip_min=u,
                 J=1.2 * z + u, exact=a["exact"], sha=a["sha"], in_sha256=a["in_sha256"], restored_sha256=a["restored_sha256"],
                 bytes=a["bytes"], archive_bytes=a["archive_bytes"], host=a["host"], job=a["job"],
                 zip_parts={k: round(a["zip"][k], 2) for k in ("init_s", "load_s", "read_s", "zip_s")},
                 unzip_parts={k: round(a["unzip"][k], 2) for k in ("init_s", "load_s", "read_s", "unzip_s")})
        e = est_for(R, a, a["job"])
        if e:
            m["estimate"] = e
            m["factor"] = dict(ratio=m["ratio"] / e["ratio"], zip=z / e["zip_min"], unzip=u / e["unzip_min"], J=m["J"] / e["J"],
                               zip_vs_raw=z / e["zip_raw_min"], unzip_vs_raw=u / e["unzip_raw_min"])
        arms.append(m)
    # mean over reps per (set, version, segment); a rep-2 arm without its own estimator rows takes rep 1's estimate
    groups = {}
    for m in arms:
        groups.setdefault((m["set"], m["version"], m["segment"]), []).append(m)
    agg = []
    for (s, v, g), ms in sorted(groups.items()):
        e = next((m["estimate"] for m in ms if "estimate" in m), None)
        x = dict(set=s, version=v, segment=g, reps=len(ms), ratio=ms[0]["ratio"], same_sha=len({m["sha"] for m in ms}) == 1,
                 exact=all(m["exact"] for m in ms), **{k: statistics.mean(m[k] for m in ms) for k in ("zip_min", "unzip_min", "J")},
                 # rep-to-rep spread: (max - min) / mean per time, in percent (2 reps: the gap between them)
                 spread_pct={k: 100 * (max(m[k] for m in ms) - min(m[k] for m in ms)) / statistics.mean(m[k] for m in ms) for k in ("zip_min", "unzip_min", "J")},
                 per_rep={k: [round(m[k], 3) for m in sorted(ms, key=lambda m: m["rep"])] for k in ("zip_min", "unzip_min", "J")})
        if e:
            x["estimate"] = e
            x["factor"] = dict(ratio=x["ratio"] / e["ratio"], zip=x["zip_min"] / e["zip_min"], unzip=x["unzip_min"] / e["unzip_min"],
                               J=x["J"] / e["J"], zip_vs_raw=x["zip_min"] / e["zip_raw_min"], unzip_vs_raw=x["unzip_min"] / e["unzip_raw_min"])
        agg.append(x)
    cmp = {}
    for s in sorted({x["set"] for x in agg}):
        a16 = next((x for x in agg if x["set"] == s and x["version"] == "ilogs-gpu-v20.2" and x["segment"] == 16384), None)
        a8 = next((x for x in agg if x["set"] == s and x["version"] == "ilogs-gpu-v20.2" and x["segment"] == 8192), None)
        if a16 and a8:
            cmp[s] = dict(ratio_16k_vs_8k=a16["ratio"] / a8["ratio"] - 1, J_16k_vs_8k=a16["J"] / a8["J"] - 1,
                          better_J="16K" if a16["J"] < a8["J"] else "8K", better_ratio="16K" if a16["ratio"] > a8["ratio"] else "8K")
    out = dict(note="Real 1 GB archives, one H100 per job, zip and unzip each in a fresh process (interpreter start, CUDA init, model "
                    "load, input read, archive call and write included; kernels already compiled by the same job's estimator runs). "
                    "Times in minutes; J = 1.2 zip + unzip. Estimate = long_bench_table.gb_estimate (calibrated, ZIP_CAL 1.09 / UNZIP_CAL "
                    "0.93) from the same job's Table 1 and 64 MB rate cuts; factor = measured / estimated.",
               arms=arms, mean_over_reps=agg, segment_16k_vs_8k=cmp)
    (D / "summary.json").write_text(json.dumps(out, indent=1))
    readme(agg, cmp)
    f = lambda v: f"{v:.2f}"  # noqa: E731
    print("set        version           seg  rep ratio  zip   unzip  J      exact sha              | est ratio zip   unzip  J     | f_ratio f_zip f_unzip f_J")
    for m in arms:
        e, fc = m.get("estimate"), m.get("factor")
        print(f"{m['set']:<10} {m['version']:<17} {m['segment']//1024:>3}K {m['rep']} {f(m['ratio']):>6} {f(m['zip_min']):>5} {f(m['unzip_min']):>6} {f(m['J']):>6} "
              f"{'y' if m['exact'] else 'n':<5} {m['sha']} | " + (f"{f(e['ratio']):>6} {f(e['zip_min']):>5} {f(e['unzip_min']):>6} {f(e['J']):>6} | "
              f"{fc['ratio']:.3f}   {fc['zip']:.3f} {fc['unzip']:.3f}   {fc['J']:.3f}" if e else "(no estimate)"))
    print(json.dumps(cmp, indent=1))


def readme(agg, cmp):
    sv = lambda v: v.replace("ilogs-gpu-", "")  # noqa: E731
    L_ = ["# Real 1 GB archives: ilogs-gpu-v20.2 (16K, 8K) and ilogs-gpu-v19.10 (8K)", "",
          "Plan step 1 of `data/benchmarks/results/fable_overfit_critique.md` (Sec. 4): the per-GB numbers so far were estimates "
          "(`long_bench_table.gb_estimate`, 64 to 128 MB runs scaled with ZIP_CAL 1.09 / UNZIP_CAL 0.93). Here each arm zips a real "
          "10^9-byte input in one fresh process and unzips it in another, on one H100 per job (P4), with an exact round trip check "
          "(sha256 of the restored text and of the input lengths). Inputs: `gb_enwik9` (first 10^9 bytes of enwik9, 1 MB inputs cut at "
          "line ends) and `gb_loghub` (the 01c Loghub GB archive, `data/loghub/make_gb.py`). One job per input and rep, so v20.2 and "
          "its v19.10 control share a node; rep 2 ran the arms in reverse order. Times are end to end (interpreter start, CUDA init, "
          "model load, input read, archive call, write), in minutes per GB; J = 1.2 zip + unzip. Estimate = `gb_estimate` (calibrated) "
          "fed with the same job's Table 1 cut and 64 MB rate cut (4K rate lends the steady rate where needed); factor = measured / estimated.", "",
          "| input | version | seg | reps | ratio | zip min | unzip min | J | J per rep | J spread | exact | est. ratio | est. J | f ratio | f zip | f unzip | f J |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in agg:
        e, f = x.get("estimate"), x.get("factor")
        L_.append(f"| {x['set']} | {sv(x['version'])} | {x['segment'] // 1024}K | {x['reps']} | {x['ratio']:.2f} | {x['zip_min']:.2f} | "
                  f"{x['unzip_min']:.2f} | {x['J']:.2f} | {' / '.join(f'{j:.2f}' for j in x['per_rep']['J'])} | {x['spread_pct']['J']:.1f}% | "
                  f"{'y' if x['exact'] else 'n'}{'' if x['same_sha'] else ' (sha differs)'} | "
                  + (f"{e['ratio']:.2f} | {e['J']:.2f} | {f['ratio']:.3f} | {f['zip']:.3f} | {f['unzip']:.3f} | {f['J']:.3f} |" if e else "- | - | - | - | - | - |"))
    L_ += ["", "16K vs 8K (v20.2, measured):", ""]
    for s_, c in cmp.items():
        L_.append(f"- {s_}: ratio {100 * c['ratio_16k_vs_8k']:+.2f}%, J {100 * c['J_16k_vs_8k']:+.2f}% (16K vs 8K); better on J: {c['better_J']}, on ratio: {c['better_ratio']}")
    L_ += ["", "Notes: ratio and archive sha are identical across reps (deterministic). Rep 1 ran both inputs' jobs on one node, rep 2 on "
           "another (one GPU each, the two jobs side by side). v19.10's times moved by 0.5% between reps; v20.2's unzip moved by up to 14% "
           "(Loghub 16K: steady rate 332K vs 291K tokens/s; Loghub 8K and enwik9 8K: drain 42 -> 76 s and 54 -> 86 s), so its J spread is "
           "3.5 to 7.2% and a J difference under about 5% between v20.2 arms is not resolved by two reps. The estimate uses the rep 1 job's "
           "estimator runs for both reps. Factor f ratio > 1: the 1 GB archive beats the 6 to 8 MB Table 1 cut the estimator scales "
           "(more long-range copies); f J < 1: the calibrated estimator is conservative on both inputs.",
           "", "Files: `summary.json` (per arm and rep: shas, time parts, estimator parts; means and spreads), one `<set>_<version>_s<seg>_r<rep>.json` "
           "per arm. Code: `data/benchmarks/real_gb.py` (zip / unzip driver), `data/benchmarks/real_gb_table.py` (this summary), "
           "`slurm_scripts/il01b_real_gb.sh` (jobs). Archives: `/data20/chandan.singh/runs/real_gb_v202/`."]
    (D / "README.md").write_text("\n".join(L_) + "\n")


if __name__ == "__main__":
    main()
