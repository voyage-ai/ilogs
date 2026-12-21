# Denum (Yu et al., ASE '24, arXiv 2408.05760)

Code: github.com/gaiusyu/Denum @ a3a6975 (2025-04-15). Licence: Apache-2.0.

Zip: the C++ compressor with the README command (`./denum_compress <logname> 100000 1`: 100,000-line blocks, default Denum),
run in a directory holding `Logs/<logname>/<logname>.log` and an empty `output/` (the code does not create it). Archive =
`output/<logname>/compressed*.xz` (tar.xz of each block's streams). Built: `g++ -O3 -std=c++17 ... -lpthread -lpcre2-8`
(PCRE2 10.44 from source; README's -lboost_iostreams dropped, unused).
Unzip: the repository's only decoder, Denum_python_package/decompress.py, which reads the block files from
`../decompress_output/<logname>/<n>/`; we untar each block there and run it. The README warns it was written for Apache's
tags only. It does not restore the input: on every Loghub system only the first line matches (numbers and IPs come back
with separators dropped), and its own lossy_check.py also compares with whitespace removed. Times are reported, round trip no.
enwik8 / PairLogs: denum_compress only accepts the 16 Loghub log names (`Unknown logname` otherwise): not applicable.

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

## Audit (2026-12-13): no new result

Not a harness bug. The README says decompression was designed for Apache's tags only and that users must write a recovery
function per numeric tag (the separators inside a numeric tag such as `01:04:56` or an IP are not stored). Check: the Python
pair (`compress.py` + `decompress.py`) has the authors' machine path hard-coded (`/home/cyy-test/C++project/Logs/...`);
with that one line fixed it compresses Apache (ratio 55) but restores 1/4059 lines (`01:04:56` -> `10456`), so no exact
decoder exists in the repository, even for its own example. Writing tag recovery functions would be new decoder code, so
the C++ ratio / zip time stay marked "not exact". Timing note: denum_compress runs every 100,000-line block with
std::async (all blocks at once), so at 1 GB it would use all cores; each input here is one block.
