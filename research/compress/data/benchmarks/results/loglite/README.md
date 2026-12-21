# LogLite (Tang et al., VLDB '25, arXiv 2507.10337)

Code: github.com/benzhaotang/LogLite @ 68f851e (2025-09-24). Licence: no licence file in the repository.

Two variants: `<set>.json` = LogLite-BL (LogLite-B then LZMA level 6, the paper's best ratio; the paper runs lzbench
`-elzma,6`, here `xz --format=lzma -6` with the same liblzma level), `<set>_b.json` = LogLite-b (bit stream, no back end).
```
xorc-cli-B --compress --file-path in --com-output-path a.lite ; xz --format=lzma -6 a.lite
--- unzip
xz -d a.lite.lzma ; xorc-cli-B --decompress --file-path a.lite --decom-output-path back
```
Built with the README command (`g++ -Ofast -march=native -mavx512f`, g++ 11; a shim maps `<c++/10/new>` to `<new>`; only
Boost headers are needed). Generic: no format or templates needed. The decoder ends the output with a newline (all inputs
here already end with one). constants.h says its bit widths must be raised "for large dataset"; the default build crashes
(segfault or heap corruption) on PairLogs (JSON lines of 25 to 70 KB) and on enwik8 for LogLite-b, so on a crash the input
is rerun with a second build that has those commented values (LogLite-b: STREAM_ENCODER_COUNT and ORIGINAL_LENGTH_COUNT
+ 8; LogLite-B: HEAD_BIT_LEN and ORIGINAL_LENGTH_COUNT + 8; `build` field per file). LogLite-b still crashes on enwik8
with it (status.json).

Driver: `data/benchmarks/logcomp_bench.py` (repo commit in each result file's `commit`); tool builds: `data/benchmarks/logcomp/setup.sh`
(clones under `/data20/chandan.singh/tools/<tool>/src`, Python 3.10 venv `/data20/chandan.singh/venvs/logcomp`, 7-Zip 24.09 built from source).
Slurm: `slurm_scripts/il01_logcomp.sh` (CPU only, 8 cores, P4).

Sets: `enwik8` and `pairlogs` are Table 1's 1 MB files (`long_bench.inputs(part, "1m")`: 8 enwik8 slices, 6 PairLogsLong sessions);
`loghub` is t1_loghub (14 Loghub 2.0 systems, 384 KiB each, `/data20/chandan.singh/data/loghub/t1`).
Schema: as `results/cmix|nncp|ts_zip/<set>.json` (`data/benchmarks/bellard_bench.py`, itself modelled on `results/nacrith/enwik8.json`):
per-file `bytes, size, ratio, zip_s, unzip_s, roundtrip`, plus `size_archive` / `ratio_archive` (without side files),
`roundtrip_nows` (equal after deleting all whitespace) and `lines_equal` when not exact; top level `ratio_gm`, `ratio_pooled`,
`zip_s_per_MB`, `unzip_s_per_MB`, `zip_s_per_GB`, `unzip_s_per_GB`, `*_startup_s` (one stream: start-up + per byte x 1e9,
from a line through two sizes of each input, `fit_doc`: the main inputs and `<set>_rate.json`, which holds 4 MiB of each
Loghub system's rate text, or the first half of each enwik8 / PairLogs input), `roundtrip`, `cpu_s`. Inputs run one at a time
in the same job as their rate inputs; times are wall clock of the tool's own commands (process start included).
Status of each set: `status.json`.

## Audit (2026-12-13): no change

Harness matches the README (LogLite-B, then LZMA level 6 as the paper's lzbench `lzma,6`; round trip exact on every input
that runs). Author-implied knobs tried: (1) the commented "large dataset" constants are already the crash fallback; adding
+16 instead of +8 (multiples of 8, as the comment requires) still crashes LogLite-b on enwik8 / the 70 KB PairLogs session;
an ASan -O1 build runs enwik8_0 without error (ratio 1.01, so LogLite-b gives nothing there): the crash is undefined
behaviour in the -Ofast build. (2) MAX_LEN 10000 -> 100000 ("can influence the compression rate"): PairLogs sizes unchanged
(one session 16 bytes smaller). Nothing to add.
