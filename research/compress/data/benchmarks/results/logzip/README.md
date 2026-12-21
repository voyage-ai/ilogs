# Logzip (Liu et al., ASE '19, arXiv 1910.00409)

Code: github.com/logpai/logzip @ e366352 (2019-10-29). Licence: MIT.

The repository holds the compressor only: there is no decompressor, so no unzip time or round trip (status.json).
Its README says to make templates with a parser from logpai/logparser; data/benchmarks/logcomp/logzip_run.py runs Drain
(logparser @ d9d4180, MIT, its Loghub benchmark setting per system: log format, regexes, st, depth) and then
`Ziplog(logformat, kernel="bz2", level=3)` (level 3 = fields split and parameters indexed, the strongest; bz2 as in
LogShrink's logzip baseline; the "lzma" kernel does not write an archive). Zip time includes Drain. Generic text (enwik8,
PairLogs): format `<Content>`, Drain defaults (st 0.4, depth 4). Python 3.10 compatibility: logloader's
`re.sub(' +', '\s+', ...)` is an error on Python >= 3.7, so the driver gives logloader an `re` whose sub keeps the
literal `\s+` (Python 3.6 behaviour). Lossy by design even with a decoder: lines are split with `\s+` (whitespace runs
lost) and non-ASCII runs become `<NASCII>`.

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

## Kernel tweak (2026-12-13): `loghub_lzma.json`

The paper's Table II has logzip (lzma) ahead of logzip (bzip2) on all five datasets, but the code's lzma branch writes the
streams and never packs them (`files_to_tar` is never called). `logzip_run.py --kernel lzma` packs the same files the bz2
branch tars into a tar.xz (Python tarfile, xz preset 6), as the code does for gz / bz2. Loghub ratio (pooled) 13.67 -> 15.05
(gm 15.33 -> 17.12); zip time is dominated by Drain and template matching. Not run on enwik8 / PairLogs: the kernel does not
change the matching step that runs over 20 minutes there. Still no decompressor (ratio and zip time only). Paper also runs
logzip with many workers (Fig. 7); the released code has no worker option.
