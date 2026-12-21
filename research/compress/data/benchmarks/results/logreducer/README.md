# LogReducer (Wei et al., USENIX FAST '21, "On the Feasibility of Parser-based Log Compression in Large-Scale Cloud Systems")

Code: github.com/THUBear-wjy/LogReducer @ 4000541 (2021-11-11). Licence: Apache-2.0.

Commands (README), run from a fresh copy of the repository per input:
```
python3 training.py -I in/input.log -T tpl/ -L <header length>        # templates and head format from a 0.1% sample
python3 LogReducer.py -I in/input.log -T tpl/ -O out/                 # defaults -TL 0 -P L -D D -E Z -TN 4 -B 100000, 7za -m0=LZMA
7za a tpl.7z tpl/* -m0=LZMA                                           # templates are needed to decode: packed and counted
--- unzip
7za x tpl.7z -otpl ; python3 LogRestore.py -I out/ -T tpl/ -O back/input.log
```
Header length (tokens before the message): LogShrink's per-system table for LogReducer (exp_shell_scripts/run_logreducer.py)
for Loghub; training.py's default 4 for enwik8 / PairLogs. PairLogs sessions have 54 to 980 lines, fewer than the sampler's
minimum (50 runs of 20 lines), so there the whole input is the training sample (`training.py -m Sam`, its own option).
Size = out/*.7z + tpl.7z. Built with its makefile (g++ 11, no -O flags, as shipped).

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

## Audit and lossless fix (2026-12-13): `<set>_fix.json`

The round-trip failures were bugs in LogReducer's own code, not in our harness (header lengths, file naming, line endings and
the trailing newline were checked; the Loghub t1 files have no CR and end with a newline). Root causes, found by diffing
decoded and input lines on single files (e.g. Zookeeper 2399/2998: every failing line had trailing whitespace):
1. `util.list_write` (the segmenter in LogReducer.py) writes every line as `str(line).strip() + "\n"`, and re-encodes
   (reads ISO-8859-1, writes UTF-8); `restore.py load_log` also `strip()`s the raw failed lines: leading / trailing
   whitespace lost (Zookeeper, Linux, Mac, Proxifier, Hadoop, HealthApp).
2. THULR skips extra delimiters after each header field, while head.format keeps one delimiter per field: `Dec  9`,
   `Task:  Using`, `30002312| get...` came back with single delimiters (Linux, Mac, Hadoop, HealthApp).
3. Number columns (header numbers of variable length, template number columns via `atoi`) lose leading zeros and overflow:
   `00:00` -> `00:0`, `0040` -> `40` (HPC, Linux, Mac, Proxifier, Thunderbird).
4. The last line of a block without a template is written without its header; an input ending with an empty line gets an
   extra one; string variables are `strip()`ed on restore (a variable can be a whitespace token) (enwik8, PairLogs).
`data/benchmarks/logcomp/logreducer_lossless.patch` (tree `/data20/chandan.singh/tools/logreducer/fix`, built by setup.sh)
fixes these without changing the algorithm or settings: lines the decoder would not restore byte for byte go to the code's
own raw failed-line logs (as lines without a template already do), the segmenter / restore keep bytes verbatim. Result: exact
on all 28 inputs; Loghub ratio (pooled) 21.95 -> 20.64 (the old, higher ratio counted bytes the decoder did not give back),
PairLogs 2.99 -> 2.99, enwik8 2.70 -> 2.71. Other settings checked against the paper / README: the README commands are used
with their defaults (-TL 0 -P L -D D -E Z -TN 4 -B 100000); every input here is one 100,000-line block, so -TN does not act.
Timing: per-GB zip of the fix runs is higher (LogReducer Loghub 89 -> 137 s/GB, LogShrink 129 -> 372 s/GB), but a
same-node rerun of old and fixed code (job il01-logcomp-samejob, 2026-12-13, not kept) and local repeats show per-input
differences of +-1.5 s on 3 to 6 s runs in both directions: the two-size fit (start-up ~3 s, ~1 s per extra 4 MiB) is
noise-dominated for these tools, so treat per-GB as +-2x. Ratios also move by ~0.3 between runs (training.py samples at
random).
