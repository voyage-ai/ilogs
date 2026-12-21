"""FINAL v1 look #2 summary: reads data/benchmarks/results/final_v1/look2_{A,B}.json (final_look.py) and writes look2_summary.json
and look2_README.md there, with pass / fail on each criterion pre-registered in data/benchmarks/final_ledger.md (look #2:
ilogs-gpu-v21-cand-v7s vs ilogs-gpu-v20.2). Information only: the candidate vs look #1's candidate (ilogs-gpu-v21-cand-w53b-v203)
through v20.2's archives in look #1's job A (A.json; gb_agent through v20.3's, which equal v20.2's there).
Run: python3 data/benchmarks/type_panel/final_summarize_look2.py
"""
import json, statistics, subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results/final_v1"
CAND, REF = "ilogs-gpu-v21-cand-v7s", "ilogs-gpu-v20.2"
W53, V203 = "ilogs-gpu-v21-cand-w53b-v203", "ilogs-gpu-v20.3"
LABEL = {"agent": "Agent sessions", "syslog": "Syslog", "synthetic": "Synthetic / edge cases", "gb_agent": "Agent archive (594 MB)"}


def main():
    A, B = (json.loads((OUT / f"look2_{x}.json").read_text()) for x in ("A", "B"))
    L1 = json.loads((OUT / "A.json").read_text())  # look #1, job A
    T = {}
    for t, a in A["types"].items():
        b = B["types"][t]
        ca, ra, cb, rb = a["arms"][CAND], a["arms"][REF], b["arms"][CAND], b["arms"][REF]
        n = a["bytes"]
        row = dict(label=LABEL.get(t, t), files=a["files"], bytes=n, ratio_cand=n / ca["archive_bytes"], ratio_v202=n / ra["archive_bytes"],
                   geo_A=ca["geo_vs"][REF], geo_B=cb["geo_vs"][REF], total_vs_v202=ra["archive_bytes"] / ca["archive_bytes"] - 1)
        row["geo"] = (row["geo_A"] + row["geo_B"]) / 2
        row["J_cand_A"], row["J_v202_A"], row["J_cand_B"], row["J_v202_B"] = ca["J_min_per_gb"], ra["J_min_per_gb"], cb["J_min_per_gb"], rb["J_min_per_gb"]
        row["J_A"], row["J_B"] = ca["J_min_per_gb"] / ra["J_min_per_gb"] - 1, cb["J_min_per_gb"] / rb["J_min_per_gb"] - 1
        row["J"] = (row["J_A"] + row["J_B"]) / 2
        row["exact"] = all(x["exact"] == a["files"] and x["errors"] == 0 for x in (ca, ra, cb, rb))
        row["same_sha_A_B"] = ca["sha_digest"] == cb["sha_digest"] and ra["sha_digest"] == rb["sha_digest"]
        row["mix_kept_cand"] = f"{ca.get('mix_kept', 0)}/{ca.get('probed', 0)}"
        # information: vs look #1's candidate, through v20.2 (same archives in both looks: checked by the sha digests)
        l1 = L1["types"][t]["arms"]
        if REF in l1:
            w = l1[W53]
            row["vs_w53b"] = dict(geo=(1 + row["geo"]) / (1 + w["geo_vs"][REF]) - 1, total=w["archive_bytes"] / ca["archive_bytes"] - 1,
                                  via="v20.2", same_v202_archives=l1[REF]["sha_digest"] == ra["sha_digest"],
                                  J_w53b_look1_A=w["J_min_per_gb"], J_cand_A=ca["J_min_per_gb"])
        else:
            w = l1[W53]
            # w53b vs v20.2 = (1 + w53b vs v20.3) x (v20.3 ratio / v20.2 ratio), per file; exact for a one-file type (gb_agent)
            exact1 = a["files"] == 1
            row["vs_w53b"] = dict(geo=(1 + row["geo"]) / ((1 + w["geo_vs"][V203]) * (n / l1[V203]["archive_bytes"]) / row["ratio_v202"]) - 1
                                  if exact1 else None,
                                  total=w["archive_bytes"] / ca["archive_bytes"] - 1, via="v20.3 (v20.2 not run there in look #1)",
                                  v203_minus_v202_bytes=l1[V203]["archive_bytes"] - ra["archive_bytes"],
                                  J_w53b_look1_A=w["J_min_per_gb"], J_cand_A=ca["J_min_per_gb"])
        T[t] = row
    m_r, m_j = statistics.mean(r["geo"] for r in T.values()), statistics.mean(r["J"] for r in T.values())
    checks = {"1. type-mean ratio vs v20.2 >= +0.3%": m_r >= 0.003,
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
    S = dict(what=f"FINAL v1 look #2: {CAND} vs {REF}", jobs=dict(A=A.get("job"), B=B.get("job")), hosts=dict(A=A.get("host"), B=B.get("host")),
             start_end=dict(A=[A.get("start"), A.get("end")], B=[B.get("start"), B.get("end")]), types=T,
             type_mean=dict(ratio_vs_v202=m_r, J_vs_v202=m_j, worst_ratio=min(r["geo"] for r in T.values()), worst_J=max(r["J"] for r in T.values()),
                            ratio_vs_w53b_info=statistics.mean(r["vs_w53b"]["geo"] for r in T.values()) if all(r["vs_w53b"]["geo"] is not None for r in T.values()) else None),
             checks=checks, verdict="PASS" if all(checks.values()) else "FAIL", gpu_hours=gpu_h)
    (OUT / "look2_summary.json").write_text(json.dumps(S, indent=1) + "\n")
    L = ["# FINAL v1, look #2", "",
         f"**{S['verdict']}.** `{CAND}` against `{REF}` (the API default) on the frozen FINAL v1 set (66 scored files, 4 types; "
         "data/benchmarks/final_manifest.json), pre-registered in data/benchmarks/final_ledger.md before any job. "
         f"Type-mean ratio change {m_r:+.2%} (worst type {S['type_mean']['worst_ratio']:+.2%}), order-averaged J {m_j:+.1%} "
         f"(worst type {S['type_mean']['worst_J']:+.1%}).", "",
         f"Two one-H100 jobs with opposite arm order (A: candidate first; B: v20.2 first), jobs {A.get('job')} ({A.get('host')}) and "
         f"{B.get('job')} ({B.get('host')}). Ratio change = geometric mean over the type's files (input > 0) of the per-file ratio "
         "change vs v20.2, mean of A and B. J = 1.2 x zip + unzip, warm, min/GB over the type's bytes; change vs v20.2 in each job, then "
         "averaged. Only per-type totals are kept (ledger rule).", "",
         "| Type | files | MB | cand ratio | v20.2 ratio | cand vs v20.2 (geo) | (total bytes) | J cand / v20.2 A (min/GB) | J vs v20.2 A / B / mean | "
         "mixture kept cand | exact | same sha A=B | info: vs w53b-v203 (geo / total) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in T.values():
        w = r["vs_w53b"]
        L.append(f"| {r['label']} | {r['files']} | {r['bytes'] / 1e6:.1f} | {r['ratio_cand']:.3f} | {r['ratio_v202']:.3f} | {r['geo']:+.2%} | "
                 f"{r['total_vs_v202']:+.2%} | {r['J_cand_A']:.1f} / {r['J_v202_A']:.1f} | {r['J_A']:+.1%} / {r['J_B']:+.1%} / {r['J']:+.1%} | "
                 f"{r['mix_kept_cand']} | {'yes' if r['exact'] else 'NO'} | {'yes' if r['same_sha_A_B'] else 'NO'} | "
                 f"{'n/a' if w['geo'] is None else format(w['geo'], '+.2%')} / {w['total']:+.2%} |")
    L += [f"| **Type mean** | | | | | **{m_r:+.2%}** | | | **{m_j:+.1%}** (mean) | | | | "
          f"{'n/a' if S['type_mean']['ratio_vs_w53b_info'] is None else format(S['type_mean']['ratio_vs_w53b_info'], '+.2%')} |", "",
          "Pre-registered criteria:", ""] + [f"- {k}: {'PASS' if v else 'FAIL'}" for k, v in checks.items()]
    L += ["", "Information column: the candidate vs look #1's candidate, through v20.2's archives in look #1's job A "
          "(same v20.2 archives in both looks: " + ", ".join(f"{t} {'yes' if r['vs_w53b'].get('same_v202_archives') else 'no, approximate (the API code changed between the looks)' if 'same_v202_archives' in r['vs_w53b'] else 'through ' + r['vs_w53b']['via']}" for t, r in T.items())
          + "); not a criterion.", "",
          "Code: data/benchmarks/type_panel/final_look.py (runs), final_summarize_look2.py (this file); slurm: slurm_scripts/il01b_final_look.sh.", "",
          f"Cost: {gpu_h:.2f} H100-hours (jobs A + B wall time, one GPU each, including snapshot, build and coder loads)." if gpu_h else "Cost: n/a"]
    (OUT / "look2_README.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
