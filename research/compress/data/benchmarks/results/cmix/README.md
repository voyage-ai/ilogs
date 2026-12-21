# cmix v21 baseline

- Code: github.com/byronknoll/cmix @ e290217 (cmix version 21, 2024-09-10), GPL-3.0. Cloned to /data20/chandan.singh/tools/cmix/src.
- Build: `make CXX=g++` (target `all`; g++ 11.4, the makefile's flags: `-Ofast -march=native -DP1_MODE=2 -DP3_BATCH -DP2_FASTMATH -DLSTM_QUANT=8`) on an Intel Xeon Platinum 8468V node (all cluster nodes are the same model; `-march=native` archives may not decode on other CPUs, per cmix's README).
- Build note: `make cmix` alone skips the flags, which the makefile sets only on the `all` target. That unoptimized build ran about 9x slower (10 KB in 107 s instead of 12 s), and its archives differed by a byte from the optimized build's (2,995 vs 2,994 bytes), so cmix archives are tied to the build. The first cmix jobs used it and were cancelled; all results here are from the optimized build. The makefile names clang++-17, which is not installed here.
- Settings: `cmix -c dictionary/english.dic <in> <out>` and `cmix -d dictionary/english.dic <out> <back>` (cmix's own English dictionary, its standard enwik setting). Each process spends a fixed time on start-up (dictionary pretraining, `load_*`) before coding, and uses up to about 30 GB of RAM.
- Runner: `data/benchmarks/bellard_bench.py --tool cmix --set <enwik8|pairlogs|loghub> --workers 8` via `slurm_scripts/il01_bellard.sh` (CPU-only slurm job, 8 cores, 320 GB). Single-threaded per input, 8 inputs at once, as for the paq8px rows (long_bench.py run_classical).
- Timing: wall clock of each process (start and pretraining included). `load_zip_s` / `load_unzip_s` are the same commands on a one-line input. Per GB = load + (sum of times - inputs x load) / bytes x 1e9 / 8 workers; `*_per_GB_1stream` is the same without the division by 8. Round trip: decoded bytes compared with the input.
- Files: `<set>.json` (Table 1's 1 MB inputs; Loghub 384 KiB); `<set>_100k.json`: the first 100,000 bytes of each input, cut at a line end (the slices of the ts_zip CPU runs), `--max-bytes 100000 --tag 100k`.

## Audit 2026-12-13: dictionary choice and processes at once

- Command check: matches cmix's README / usage (`cmix -c [dictionary] in out`, built with the makefile's `-Ofast -march=native` flags, which the README recommends for speed). Single-threaded by design; the round trip is exact and decoding uses the same build. The ~148 s start-up is pretraining on the dictionary; per GB counts it once per process, which is right for a 1 GB stream cut across processes.
- No dictionary (`<set>_nodict.json`, `--tool cmix_nodict`, `cmix -c in out`): usage offers it next to the dictionary form, and english.dic is meant for English text. Start-up drops to ~3 s, but the ratio is lower on both log sets: pairlogs 10.66 vs 11.20, loghub 53.19 vs 54.48 (each input is lower). The words in logs and JSON keys are mostly English, so english.dic stays for every set.
- Processes at once (`enwik8_24proc.json`, `pairlogs_24proc.json`, `loghub_28proc.json`, `--copies`): one dictionary process peaks at 17.5-18.6 GB RSS (now recorded per file as `zip_rss_MB`), so a 176-core, ~944 GB node fits ~45 of them, not just 8. Each input ran 3, 4 or 2 times at once (24, 24 or 28 single-thread processes in one CPU job; identical archives, ratio unchanged). Per-process speed barely changed: zip 1453 / 1654 / 2042 s per MB vs 1586 / 1561 / 1917 with 8 processes. So per GB = load + per-byte x 1e9 / processes falls about 3x:
  | set | plotted, 8 procs: zip / unzip s per GB | audit: zip / unzip s per GB (procs) |
  |---|---|---|
  | enwik8 | 198k / 172k | 60.6k / 50.0k (24) |
  | pairlogs | 195k / 141k | 69.0k / 67.6k (24) |
  | loghub | 240k / 206k | 73.1k / 68.9k (28) |
  Nodes were shared with other jobs. With ~45 processes per node the times would drop roughly another 1.6x if per-process speed holds (not measured).
