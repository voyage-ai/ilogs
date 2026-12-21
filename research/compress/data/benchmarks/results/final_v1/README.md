# FINAL v1, look #1

**FAIL.** `ilogs-gpu-v21-cand-w53b-v203` against `ilogs-gpu-v20.3` on the frozen FINAL v1 set (66 scored files, 4 types, 758 MB; data/benchmarks/final_manifest.json), pre-registered in data/benchmarks/final_ledger.md before any job. Type-mean ratio change +0.16% (worst type -0.22%), order-averaged J -0.9% (worst type +0.2%).

Two one-H100 jobs with opposite arm order (A: candidate first, then v20.3, then v20.2 zip only; B: v20.3 first), jobs 2684408 (voyage-gpu-4.eu-iceland1-a.compute.internal) and 2684409 (voyage-gpu-4.eu-iceland1-a.compute.internal); xz -9e -T1 in CPU job 2684410. Ratio = input bytes / archive bytes per type. Ratio change = geometric mean over the type's files (input > 0) of the per-file ratio change vs v20.3, mean of A and B. J = 1.2 x zip + unzip, warm, min/GB over the type's bytes; change vs v20.3 in each job, then averaged. Only per-type totals are kept (ledger rule).

| Type | files | MB | cand ratio | v20.3 ratio | cand vs v20.3 (geo) | cand vs v20.3 (total bytes) | v20.2 ratio | cand vs v20.2 (geo) | J cand / v20.3 A (min/GB) | J vs v20.3 A / B / mean | mixture kept cand / v20.3 | exact | same sha A=B | xz ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Agent sessions | 11 | 19.9 | 15.694 | 15.563 | -0.22% | +0.84% | 15.562 | -0.16% | 69.4 / 68.6 | +1.2% / -1.1% / +0.1% | 9/11 / 9/11 | yes | yes | 9.113 |
| Syslog | 2 | 6.3 | 10.228 | 10.186 | +0.25% | +0.41% | 10.174 | +0.67% | 74.1 / 73.2 | +1.3% / -1.6% / -0.2% | 1/2 / 1/2 | yes | yes | 11.015 |
| Synthetic / edge cases | 52 | 122.8 | 11.659 | 11.604 | -0.16% | +0.48% | 11.586 | +0.02% | 51.6 / 49.1 | +5.1% / -4.7% / +0.2% | 22/52 / 22/52 | yes | yes | 8.796 |
| Agent archive (594 MB) | 1 | 593.6 | 12.365 | 12.272 | +0.76% | +0.76% | 12.272 | +0.76% | 24.0 / 24.9 | -3.6% / -3.7% / -3.6% | 1/1 / 1/1 | yes | yes | 9.786 |
| **Type mean** | | | | | **+0.16%** | | | | | **-0.9%** (mean) | | | | |

Pre-registered criteria:

- 1. type-mean ratio vs v20.3 >= +0.3%: FAIL
- 1. no type ratio below -0.5%: PASS
- 2. every round trip exact: PASS
- 2. deterministic (same archive shas in jobs A and B): PASS
- 3. type-mean order-averaged J <= +5%: PASS
- 3. no type J over +15%: PASS
- 4. leak-clean (build-time audit): PASS

v20.2 on gb_agent: v20.3 bytes (mixture kept; equal-size rule held on the other types). v20.2 elsewhere: zip only in job A.

Code: data/benchmarks/type_panel/final_look.py (runs), final_summarize.py (this file); slurm: slurm_scripts/il01b_final_look.sh, il01b_type_panel_cpu.sbatch (STEP=final_xz).

Cost: 1.62 H100-hours (jobs A + B wall time, one GPU each, including snapshot, build and coder loads); xz on CPU.
