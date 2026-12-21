# FINAL v1, look #3

**PASS.** `ilogs-gpu-v21-cand-v7l` against `ilogs-gpu-v21-cand-long-window` (the current long-window version) on the frozen FINAL v1 set (65 scored files, 3 types; the 594 MB gb_agent archive skipped for both arms, budget, as pre-registered), pre-registered in data/benchmarks/final_ledger.md before any job. Type-mean ratio change +1.25% (worst type +0.42%), order-averaged J -4.8% (worst type +0.7%).

Two one-H100 jobs with opposite arm order (A: candidate first; B: control first), jobs 2687498 (voyage-gpu-48) and 2687499 (voyage-gpu-48). Ratio change = geometric mean over the type's files (input > 0) of the per-file ratio change vs the control, mean of A and B. J = 1.2 x zip + unzip, warm, min/GB over the type's bytes; change vs the control in each job, then averaged. Only per-type totals are kept (ledger rule).

| Type | files | MB | cand ratio | control ratio | cand vs control (geo) | (total bytes) | (total, name-neutral) | J cand / control A (min/GB) | J vs control A / B / mean | mixture kept cand / control | exact | same sha A=B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Agent sessions | 11 | 19.9 | 18.109 | 17.900 | +1.62% | +1.16% | +1.16% | 177.4 / 183.1 | -3.1% / +4.0% / +0.5% | 0/11 / 0/11 | yes | yes |
| Syslog | 2 | 6.3 | 10.911 | 10.852 | +0.42% | +0.54% | +0.54% | 197.6 / 188.4 | +4.9% / -3.6% / +0.7% | 0/2 / 0/2 | yes | yes |
| Synthetic / edge cases | 52 | 122.8 | 12.776 | 12.655 | +1.71% | +0.96% | +0.96% | 143.8 / 173.0 | -16.9% / -14.2% / -15.5% | 0/52 / 0/52 | yes | yes |
| **Type mean** | | | | | **+1.25%** | | +0.88% | | **-4.8%** (mean) | | | |

Pre-registered criteria:

- 1. type-mean ratio vs the control >= +0.3%: PASS
- 1. no type ratio below -0.5%: PASS
- 2. every round trip exact: PASS
- 2. deterministic (same archive shas in jobs A and B): PASS
- 3. type-mean order-averaged J <= +5%: PASS
- 3. no type J over +15%: PASS
- 4. leak-clean (build-time audit): PASS

Name-neutral column (information): total bytes with 8 bytes charged to the candidate per file (its coder name is 8 bytes shorter than the control's); the per-file geometric mean cannot be recomputed with the charge (per-type totals only).

Code: data/benchmarks/type_panel/final_look.py (runs), final_summarize_look3.py (this file); slurm: slurm_scripts/il01b_final_look.sh.

Cost: 1.93 H100-hours (jobs A + B wall time, one GPU each, including snapshot, build and coder loads).
