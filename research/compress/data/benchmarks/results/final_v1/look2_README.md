# FINAL v1, look #2

**PASS.** `ilogs-gpu-v21-cand-v7s` against `ilogs-gpu-v20.2` (the API default) on the frozen FINAL v1 set (66 scored files, 4 types; data/benchmarks/final_manifest.json), pre-registered in data/benchmarks/final_ledger.md before any job. Type-mean ratio change +0.67% (worst type +0.23%), order-averaged J +0.8% (worst type +5.3%).

Two one-H100 jobs with opposite arm order (A: candidate first; B: v20.2 first), jobs 2687235 (voyage-gpu-4.eu-iceland1-a.compute.internal) and 2687236 (voyage-gpu-4.eu-iceland1-a.compute.internal). Ratio change = geometric mean over the type's files (input > 0) of the per-file ratio change vs v20.2, mean of A and B. J = 1.2 x zip + unzip, warm, min/GB over the type's bytes; change vs v20.2 in each job, then averaged. Only per-type totals are kept (ledger rule).

| Type | files | MB | cand ratio | v20.2 ratio | cand vs v20.2 (geo) | (total bytes) | J cand / v20.2 A (min/GB) | J vs v20.2 A / B / mean | mixture kept cand | exact | same sha A=B | info: vs w53b-v203 (geo / total) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Agent sessions | 11 | 19.9 | 15.721 | 15.562 | +0.23% | +1.02% | 70.1 / 67.6 | +3.6% / +1.3% / +2.4% | 9/11 | yes | yes | +0.39% / +0.17% |
| Syslog | 2 | 6.3 | 10.266 | 10.174 | +0.92% | +0.91% | 75.9 / 71.5 | +6.2% / +0.2% / +3.2% | 1/2 | yes | yes | +0.24% / +0.37% |
| Synthetic / edge cases | 52 | 122.8 | 11.757 | 11.613 | +0.50% | +1.24% | 48.4 / 50.2 | -3.6% / -11.5% / -7.6% | 22/52 | yes | yes | +0.49% / +0.84% |
| Agent archive (594 MB) | 1 | 593.6 | 12.399 | 12.272 | +1.04% | +1.04% | 24.5 / 23.2 | +5.6% / +4.9% / +5.3% | 1/1 | yes | yes | +0.27% / +0.27% |
| **Type mean** | | | | | **+0.67%** | | | **+0.8%** (mean) | | | | +0.35% |

Pre-registered criteria:

- 1. type-mean ratio vs v20.2 >= +0.3%: PASS
- 1. no type ratio below -0.5%: PASS
- 2. every round trip exact: PASS
- 2. deterministic (same archive shas in jobs A and B): PASS
- 3. type-mean order-averaged J <= +5%: PASS
- 3. no type J over +15%: PASS
- 4. leak-clean (build-time audit): PASS

Information column: the candidate vs look #1's candidate, through v20.2's archives in look #1's job A (same v20.2 archives in both looks: agent yes, syslog yes, synthetic no, approximate (the API code changed between the looks), gb_agent through v20.3 (v20.2 not run there in look #1)); not a criterion.

Code: data/benchmarks/type_panel/final_look.py (runs), final_summarize_look2.py (this file); slurm: slurm_scripts/il01b_final_look.sh.

Cost: 1.54 H100-hours (jobs A + B wall time, one GPU each, including snapshot, build and coder loads).
