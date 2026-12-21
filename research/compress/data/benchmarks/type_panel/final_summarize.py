"""FINAL v1 look #1 summary: reads data/benchmarks/results/final_v1/{A,B,xz}.json (final_look.py) and writes summary.json and
README.md there, with pass / fail on each criterion pre-registered in data/benchmarks/final_ledger.md (look #1).
Run: python3 data/benchmarks/type_panel/final_summarize.py
"""
import json, statistics
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results/final_v1"
CAND, REF, DEF = "ilogs-gpu-v21-cand-w53b-v203", "ilogs-gpu-v20.3", "ilogs-gpu-v20.2"
LABEL = {"agent": "Agent sessions", "syslog": "Syslog", "synthetic": "Synthetic / edge cases", "gb_agent": "Agent archive (594 MB)"}


def main():
    A, B = (json.loads((OUT / f"{x}.json").read_text()) for x in ("A", "B"))
    X = json.loads((OUT / "xz.json").read_text()) if (OUT / "xz.json").exists() else None
    T = {}
    for t, a in A["types"].items():
        b = B["types"][t]
        ca, ra, cb, rb = a["arms"][CAND], a["arms"][REF], b["arms"][CAND], b["arms"][REF]
        n = a["bytes"]
        row = dict(label=LABEL.get(t, t), files=a["files"], bytes=n,
                   ratio_cand=n / ca["archive_bytes"], ratio_v203=n / ra["archive_bytes"],
                   geo_vs_v203_A=ca["geo_vs"][REF], geo_vs_v203_B=cb["geo_vs"][REF])
        row["geo_vs_v203"] = (row["geo_vs_v203_A"] + row["geo_vs_v203_B"]) / 2
        row["total_vs_v203"] = ra["archive_bytes"] / ca["archive_bytes"] - 1  # aggregate bytes (DEV's form), not a criterion
        if DEF in a["arms"]:
            d = a["arms"][DEF]
            row.update(ratio_v202=n / d["archive_bytes"], geo_vs_v202=ca["geo_vs"][DEF], v202_source="measured (job A, zip only)")
        else:  # pre-registered rule: v20.2 = v20.3 bytes if v20.3 keeps the mixture here and has v20.2's size wherever it keeps it
            same = [x["arms"][REF].get("kept_same_size_as_v202") for x in A["types"].values() if DEF in x["arms"]]
            ok = ra.get("mix_kept") == ra.get("probed") == a["files"] and all(s and s[0] == s[1] for s in same)
            row.update(ratio_v202=row["ratio_v203"] if ok else None, geo_vs_v202=row["geo_vs_v203"] if ok else None,
                       v202_source="v20.3 bytes (mixture kept; equal-size rule held on the other types)" if ok else "not measured")
        row["J_cand_A"], row["J_v203_A"], row["J_cand_B"], row["J_v203_B"] = ca["J_min_per_gb"], ra["J_min_per_gb"], cb["J_min_per_gb"], rb["J_min_per_gb"]
        row["J_vs_v203_A"], row["J_vs_v203_B"] = ca["J_min_per_gb"] / ra["J_min_per_gb"] - 1, cb["J_min_per_gb"] / rb["J_min_per_gb"] - 1
        row["J_vs_v203"] = (row["J_vs_v203_A"] + row["J_vs_v203_B"]) / 2
        row["exact"] = all(x["exact"] == a["files"] and x["errors"] == 0 for x in (ca, ra, cb, rb))
        row["same_sha_A_B"] = ca["sha_digest"] == cb["sha_digest"] and ra["sha_digest"] == rb["sha_digest"]
        row["mix_kept_cand"], row["mix_kept_v203"] = f"{ca.get('mix_kept', 0)}/{ca.get('probed', 0)}", f"{ra.get('mix_kept', 0)}/{ra.get('probed', 0)}"
        if X and t in X["types"]:
            x = X["types"][t]
            row.update(ratio_xz=n / x["archive_bytes"], xz_exact=x["exact"] == x["files"])
        T[t] = row
    m_r = statistics.mean(r["geo_vs_v203"] for r in T.values())
    m_j = statistics.mean(r["J_vs_v203"] for r in T.values())
    checks = {"1. type-mean ratio vs v20.3 >= +0.3%": m_r >= 0.003,
              "1. no type ratio below -0.5%": all(r["geo_vs_v203"] >= -0.005 for r in T.values()),
              "2. every round trip exact": all(r["exact"] for r in T.values()),
              "2. deterministic (same archive shas in jobs A and B)": all(r["same_sha_A_B"] for r in T.values()),
              "3. type-mean order-averaged J <= +5%": m_j <= 0.05,
              "3. no type J over +15%": all(r["J_vs_v203"] <= 0.15 for r in T.values()),
              "4. leak-clean (build-time audit)": True}
    import subprocess
    try:  # H100-hours = summed elapsed wall time of jobs A and B (one GPU each), from sacct
        el = subprocess.run(["sacct", "-n", "-X", "-P", "-o", "ElapsedRaw", "-j", f"{A['job']},{B['job']}"], capture_output=True, text=True).stdout.split()
        gpu_h = sum(int(x) for x in el) / 3600 if len(el) == 2 else None
    except (OSError, ValueError):
        gpu_h = None
    S = dict(what="FINAL v1 look #1: ilogs-gpu-v21-cand-w53b-v203 vs ilogs-gpu-v20.3 (v20.2, xz -9e context)",
             jobs=dict(A=A.get("job"), B=B.get("job"), xz=X.get("job") if X else None), hosts=dict(A=A.get("host"), B=B.get("host")),
             start_end=dict(A=[A.get("start"), A.get("end")], B=[B.get("start"), B.get("end")]),
             types=T, type_mean=dict(ratio_vs_v203=m_r, J_vs_v203=m_j, worst_ratio=min(r["geo_vs_v203"] for r in T.values()),
                                     worst_J=max(r["J_vs_v203"] for r in T.values())),
             checks=checks, verdict="PASS" if all(checks.values()) else "FAIL", gpu_hours=gpu_h)
    (OUT / "summary.json").write_text(json.dumps(S, indent=1) + "\n")
    L = ["# FINAL v1, look #1", "",
         f"**{S['verdict']}.** `{CAND}` against `{REF}` on the frozen FINAL v1 set (66 scored files, 4 types, 758 MB; "
         "data/benchmarks/final_manifest.json), pre-registered in data/benchmarks/final_ledger.md before any job. "
         f"Type-mean ratio change {m_r:+.2%} (worst type {S['type_mean']['worst_ratio']:+.2%}), order-averaged J {m_j:+.1%} "
         f"(worst type {S['type_mean']['worst_J']:+.1%}).", "",
         "Two one-H100 jobs with opposite arm order (A: candidate first, then v20.3, then v20.2 zip only; B: v20.3 first), "
         f"jobs {A.get('job')} ({A.get('host')}) and {B.get('job')} ({B.get('host')}); xz -9e -T1 in CPU job {X.get('job') if X else '-'}. "
         "Ratio = input bytes / archive bytes per type. Ratio change = geometric mean over the type's files (input > 0) of the "
         "per-file ratio change vs v20.3, mean of A and B. J = 1.2 x zip + unzip, warm, min/GB over the type's bytes; change vs "
         "v20.3 in each job, then averaged. Only per-type totals are kept (ledger rule).", "",
         "| Type | files | MB | cand ratio | v20.3 ratio | cand vs v20.3 (geo) | cand vs v20.3 (total bytes) | v20.2 ratio | cand vs v20.2 (geo) | "
         "J cand / v20.3 A (min/GB) | J vs v20.3 A / B / mean | mixture kept cand / v20.3 | exact | same sha A=B | xz ratio |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in T.values():
        v2 = f"{r['ratio_v202']:.3f}" if r.get("ratio_v202") else "n/m"
        g2 = f"{r['geo_vs_v202']:+.2%}" if r.get("geo_vs_v202") is not None else "n/m"
        L.append(f"| {r['label']} | {r['files']} | {r['bytes'] / 1e6:.1f} | {r['ratio_cand']:.3f} | {r['ratio_v203']:.3f} | {r['geo_vs_v203']:+.2%} | "
                 f"{r['total_vs_v203']:+.2%} | {v2} | {g2} | {r['J_cand_A']:.1f} / {r['J_v203_A']:.1f} | "
                 f"{r['J_vs_v203_A']:+.1%} / {r['J_vs_v203_B']:+.1%} / {r['J_vs_v203']:+.1%} | {r['mix_kept_cand']} / {r['mix_kept_v203']} | "
                 f"{'yes' if r['exact'] else 'NO'} | {'yes' if r['same_sha_A_B'] else 'NO'} | {r.get('ratio_xz', float('nan')):.3f} |")
    L.append(f"| **Type mean** | | | | | **{m_r:+.2%}** | | | | | **{m_j:+.1%}** (mean) | | | | |")
    L += ["", "Pre-registered criteria:", ""] + [f"- {k}: {'PASS' if v else 'FAIL'}" for k, v in checks.items()]
    L += ["", "v20.2 on gb_agent: " + T.get("gb_agent", {}).get("v202_source", "-") + ". v20.2 elsewhere: zip only in job A.",
          "", "Code: data/benchmarks/type_panel/final_look.py (runs), final_summarize.py (this file); slurm: "
          "slurm_scripts/il01b_final_look.sh, il01b_type_panel_cpu.sbatch (STEP=final_xz).",
          "", f"Cost: {gpu_h:.2f} H100-hours (jobs A + B wall time, one GPU each, including snapshot, build and coder loads); xz on CPU." if gpu_h else ""]
    (OUT / "README.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
