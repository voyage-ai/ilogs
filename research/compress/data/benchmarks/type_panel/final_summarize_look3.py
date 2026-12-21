"""FINAL v1 look #3 summary: reads data/benchmarks/results/final_v1/look3_{A,B}.json (final_look.py) and writes look3_summary.json
and look3_README.md there, with pass / fail on each criterion pre-registered in data/benchmarks/final_ledger.md (look #3: the
long-window candidate ilogs-gpu-v21-cand-v7l vs ilogs-gpu-v21-cand-long-window; gb_agent skipped for both arms, 3 scored types).
Information only: a name-neutral total-bytes change (the candidate's coder name is 8 bytes shorter: 8 bytes charged per file; the
runner keeps per-type totals only, so the per-file geometric mean cannot be recomputed with the charge).
Run: .venv/bin/python data/benchmarks/type_panel/final_summarize_look3.py
"""
import json, statistics, subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results/final_v1"
CAND, REF = "ilogs-gpu-v21-cand-v7l", "ilogs-gpu-v21-cand-long-window"
PAD = 8
LABEL = {"agent": "Agent sessions", "syslog": "Syslog", "synthetic": "Synthetic / edge cases", "gb_agent": "Agent archive (594 MB)"}


def main():
    A, B = (json.loads((OUT / f"look3_{x}.json").read_text()) for x in ("A", "B"))
    T = {}
    for t, a in A["types"].items():
        if CAND not in a["arms"]:  # skipped type (gb_agent)
            continue
        b = B["types"][t]
        ca, ra, cb, rb = a["arms"][CAND], a["arms"][REF], b["arms"][CAND], b["arms"][REF]
        n = a["bytes"]
        row = dict(label=LABEL.get(t, t), files=a["files"], bytes=n, ratio_cand=n / ca["archive_bytes"], ratio_ref=n / ra["archive_bytes"],
                   geo_A=ca["geo_vs"][REF], geo_B=cb["geo_vs"][REF], total_vs_ref=ra["archive_bytes"] / ca["archive_bytes"] - 1,
                   total_vs_ref_name_neutral=ra["archive_bytes"] / (ca["archive_bytes"] + PAD * a["files"]) - 1)
        row["geo"] = (row["geo_A"] + row["geo_B"]) / 2
        row["J_cand_A"], row["J_ref_A"], row["J_cand_B"], row["J_ref_B"] = ca["J_min_per_gb"], ra["J_min_per_gb"], cb["J_min_per_gb"], rb["J_min_per_gb"]
        row["J_A"], row["J_B"] = ca["J_min_per_gb"] / ra["J_min_per_gb"] - 1, cb["J_min_per_gb"] / rb["J_min_per_gb"] - 1
        row["J"] = (row["J_A"] + row["J_B"]) / 2
        row["exact"] = all(x["exact"] == a["files"] and x["errors"] == 0 for x in (ca, ra, cb, rb))
        row["same_sha_A_B"] = ca["sha_digest"] == cb["sha_digest"] and ra["sha_digest"] == rb["sha_digest"]
        row["mix_kept"] = dict(cand=f"{ca.get('mix_kept', 0)}/{ca.get('probed', 0)}", ref=f"{ra.get('mix_kept', 0)}/{ra.get('probed', 0)}")
        T[t] = row
    m_r, m_j = statistics.mean(r["geo"] for r in T.values()), statistics.mean(r["J"] for r in T.values())
    checks = {"1. type-mean ratio vs the control >= +0.3%": m_r >= 0.003,
              "1. no type ratio below -0.5%": all(r["geo"] >= -0.005 for r in T.values()),
              "2. every round trip exact": all(r["exact"] for r in T.values()),
              "2. deterministic (same archive shas in jobs A and B)": all(r["same_sha_A_B"] for r in T.values()),
              "3. type-mean order-averaged J <= +5%": m_j <= 0.05,
              "3. no type J over +15%": all(r["J"] <= 0.15 for r in T.values()),
              "4. leak-clean (build-time audit)": True}
    try:  # H100-hours = summed elapsed wall time of jobs A and B (one GPU each), from sacct
        el = subprocess.run(["sacct", "-n", "-X", "-P", "-o", "ElapsedRaw", "-j", f"{A['job']},{B['job']}"], capture_output=True, text=True).stdout.split()
        gpu_h = sum(int(x) for x in el) / 3600 if len(el) == 2 else None
    except (OSError, ValueError):
        gpu_h = None
    S = dict(what=f"FINAL v1 look #3: {CAND} vs {REF} (gb_agent skipped)", jobs=dict(A=A.get("job"), B=B.get("job")),
             hosts=dict(A=A.get("host"), B=B.get("host")), start_end=dict(A=[A.get("start"), A.get("end")], B=[B.get("start"), B.get("end")]),
             skipped_types=[t for t in A["types"] if t not in T], types=T,
             type_mean=dict(ratio_vs_ref=m_r, J_vs_ref=m_j, worst_ratio=min(r["geo"] for r in T.values()), worst_J=max(r["J"] for r in T.values()),
                            total_vs_ref_name_neutral_info=statistics.mean(r["total_vs_ref_name_neutral"] for r in T.values())),
             checks=checks, verdict="PASS" if all(checks.values()) else "FAIL", gpu_hours=gpu_h)
    (OUT / "look3_summary.json").write_text(json.dumps(S, indent=1) + "\n")
    L = ["# FINAL v1, look #3", "",
         f"**{S['verdict']}.** `{CAND}` against `{REF}` (the current long-window version) on the frozen FINAL v1 set (65 scored files, "
         "3 types; the 594 MB gb_agent archive skipped for both arms, budget, as pre-registered), pre-registered in "
         f"data/benchmarks/final_ledger.md before any job. Type-mean ratio change {m_r:+.2%} (worst type {S['type_mean']['worst_ratio']:+.2%}), "
         f"order-averaged J {m_j:+.1%} (worst type {S['type_mean']['worst_J']:+.1%}).", "",
         f"Two one-H100 jobs with opposite arm order (A: candidate first; B: control first), jobs {A.get('job')} ({A.get('host')}) and "
         f"{B.get('job')} ({B.get('host')}). Ratio change = geometric mean over the type's files (input > 0) of the per-file ratio "
         "change vs the control, mean of A and B. J = 1.2 x zip + unzip, warm, min/GB over the type's bytes; change vs the control in "
         "each job, then averaged. Only per-type totals are kept (ledger rule).", "",
         "| Type | files | MB | cand ratio | control ratio | cand vs control (geo) | (total bytes) | (total, name-neutral) | J cand / control A (min/GB) | "
         "J vs control A / B / mean | mixture kept cand / control | exact | same sha A=B |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in T.values():
        L.append(f"| {r['label']} | {r['files']} | {r['bytes'] / 1e6:.1f} | {r['ratio_cand']:.3f} | {r['ratio_ref']:.3f} | {r['geo']:+.2%} | "
                 f"{r['total_vs_ref']:+.2%} | {r['total_vs_ref_name_neutral']:+.2%} | {r['J_cand_A']:.1f} / {r['J_ref_A']:.1f} | "
                 f"{r['J_A']:+.1%} / {r['J_B']:+.1%} / {r['J']:+.1%} | {r['mix_kept']['cand']} / {r['mix_kept']['ref']} | "
                 f"{'yes' if r['exact'] else 'NO'} | {'yes' if r['same_sha_A_B'] else 'NO'} |")
    L += [f"| **Type mean** | | | | | **{m_r:+.2%}** | | {S['type_mean']['total_vs_ref_name_neutral_info']:+.2%} | | **{m_j:+.1%}** (mean) | | | |", "",
          "Pre-registered criteria:", ""] + [f"- {k}: {'PASS' if v else 'FAIL'}" for k, v in checks.items()]
    L += ["", f"Name-neutral column (information): total bytes with {PAD} bytes charged to the candidate per file (its coder name is "
          f"{PAD} bytes shorter than the control's); the per-file geometric mean cannot be recomputed with the charge (per-type totals only).", "",
          "Code: data/benchmarks/type_panel/final_look.py (runs), final_summarize_look3.py (this file); slurm: slurm_scripts/il01b_final_look.sh.", "",
          f"Cost: {gpu_h:.2f} H100-hours (jobs A + B wall time, one GPU each, including snapshot, build and coder loads)." if gpu_h else "Cost: n/a"]
    (OUT / "look3_README.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
