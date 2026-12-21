# Real 1 GB archives: ilogs-gpu-v20.2 (16K, 8K) and ilogs-gpu-v19.10 (8K)

Plan step 1 of `data/benchmarks/results/fable_overfit_critique.md` (Sec. 4): the per-GB numbers so far were estimates (`long_bench_table.gb_estimate`, 64 to 128 MB runs scaled with ZIP_CAL 1.09 / UNZIP_CAL 0.93). Here each arm zips a real 10^9-byte input in one fresh process and unzips it in another, on one H100 per job (P4), with an exact round trip check (sha256 of the restored text and of the input lengths). Inputs: `gb_enwik9` (first 10^9 bytes of enwik9, 1 MB inputs cut at line ends) and `gb_loghub` (the 01c Loghub GB archive, `data/loghub/make_gb.py`). One job per input and rep, so v20.2 and its v19.10 control share a node; rep 2 ran the arms in reverse order. Times are end to end (interpreter start, CUDA init, model load, input read, archive call, write), in minutes per GB; J = 1.2 zip + unzip. Estimate = `gb_estimate` (calibrated) fed with the same job's Table 1 cut and 64 MB rate cut (4K rate lends the steady rate where needed); factor = measured / estimated.

| input | version | seg | reps | ratio | zip min | unzip min | J | J per rep | J spread | exact | est. ratio | est. J | f ratio | f zip | f unzip | f J |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gb_enwik9 | v19.10 | 8K | 2 | 8.90 | 10.18 | 16.03 | 28.25 | 28.17 / 28.32 | 0.5% | y | 8.20 | 28.82 | 1.085 | 0.941 | 1.012 | 0.980 |
| gb_enwik9 | v20.2 | 8K | 2 | 8.94 | 9.43 | 15.77 | 27.08 | 26.60 / 27.56 | 3.5% | y | 8.16 | 28.16 | 1.095 | 0.941 | 0.978 | 0.962 |
| gb_enwik9 | v20.2 | 16K | 2 | 9.01 | 9.61 | 15.39 | 26.92 | 26.78 / 27.06 | 1.0% | y | 8.20 | 28.44 | 1.100 | 0.959 | 0.938 | 0.946 |
| gb_loghub | v19.10 | 8K | 2 | 26.42 | 8.68 | 13.51 | 23.92 | 23.86 / 23.99 | 0.5% | y | 24.29 | 27.51 | 1.088 | 0.868 | 0.870 | 0.870 |
| gb_loghub | v20.2 | 8K | 2 | 27.59 | 7.87 | 13.29 | 22.73 | 22.13 / 23.34 | 5.3% | y | 25.26 | 24.66 | 1.092 | 0.855 | 0.976 | 0.922 |
| gb_loghub | v20.2 | 16K | 2 | 29.09 | 8.06 | 13.94 | 23.62 | 22.77 / 24.47 | 7.2% | y | 26.56 | 25.03 | 1.095 | 0.875 | 0.998 | 0.944 |

16K vs 8K (v20.2, measured):

- gb_enwik9: ratio +0.84%, J -0.60% (16K vs 8K); better on J: 16K, on ratio: 16K
- gb_loghub: ratio +5.46%, J +3.90% (16K vs 8K); better on J: 8K, on ratio: 16K

Notes: ratio and archive sha are identical across reps (deterministic). Rep 1 ran both inputs' jobs on one node, rep 2 on another (one GPU each, the two jobs side by side). v19.10's times moved by 0.5% between reps; v20.2's unzip moved by up to 14% (Loghub 16K: steady rate 332K vs 291K tokens/s; Loghub 8K and enwik9 8K: drain 42 -> 76 s and 54 -> 86 s), so its J spread is 3.5 to 7.2% and a J difference under about 5% between v20.2 arms is not resolved by two reps. The estimate uses the rep 1 job's estimator runs for both reps. Factor f ratio > 1: the 1 GB archive beats the 6 to 8 MB Table 1 cut the estimator scales (more long-range copies); f J < 1: the calibrated estimator is conservative on both inputs.

Files: `summary.json` (per arm and rep: shas, time parts, estimator parts; means and spreads), one `<set>_<version>_s<seg>_r<rep>.json` per arm. Code: `data/benchmarks/real_gb.py` (zip / unzip driver), `data/benchmarks/real_gb_table.py` (this summary), `slurm_scripts/il01b_real_gb.sh` (jobs). Archives: `/data20/chandan.singh/runs/real_gb_v202/`.
