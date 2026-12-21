# NNCP baseline

- Code: NNCP 2024-06-05 (https://bellard.org/nncp/, nncp-2024-06-05.tar.gz; the site's current release, called v3.3 there, a packaging update of the 2023-10-21 v3.2 model: "single libnc_cuda library for cuda 11 and 12"). nncp.c is MIT; LibNC (libnc.so, libnc_cuda.so) is a freely redistributable binary.
- Build: `make` in /data20/chandan.singh/tools/nncp/dl/nncp-2024-06-05 (gcc 11.4). Runs with the system CUDA 12.2 cuBLAS (cuBLAS 12.9 makes it exit with an empty archive).
- Settings: the readme's "current best model for enwik8": `nncp -q --cuda --profile enwik8 --preprocess 4096,512 c <in> <out>`; `nncp -q --cuda d <out> <back>`. Transformer trained online while coding; decompression repeats the training.
- Hardware: one NVIDIA H100 80GB per job, one input at a time.
- Runner: `data/benchmarks/bellard_bench.py --tool nncp --set <enwik8|pairlogs|loghub>` via `slurm_scripts/il01_bellard.sh`.
- Timing: wall clock of each process (start and CUDA init included); `load_*` = the same on a one-line input; per GB = load + per-byte time x 1e9. Round trip checked byte for byte.
- Exactness: the GPU and CPU paths give different archives (20 KB test: 7,604 vs 7,606 bytes), so archives are tied to the device type. `<set>_xdec.json` (if present): archives decoded on a different node.
- Default profile (not the headline): `nncp --cuda c` with no `--preprocess` (`--tool nncp_default`), on enwik8_0.xml only: ratio 2.96 at 86 s/MB each way (`enwik8_default_smoke.json`, job 2679699). That is worse than the enwik8 profile's 3.10 on the same file, so it was not run further. The enwik8 profile is tuned for 100 MB and learns little from a 1 MB input.
- Preprocessor hang: with `--preprocess 4096,512`, NNCP's word preprocessor never finishes on some inputs. Its merge loop stops only when the word count reaches n_words or equals the previous iteration's count. On Loghub OpenSSH.log the count cycles with period 6 (282, 280, 283, 279, 283, 280, ...; `nncp pc` run standalone, still cycling after 4 min). In the first jobs (2679562, 2679563), OpenSSH.log and PairLogs session entire-97a8457ea218b225 were still preprocessing after about 1.5 h, and those jobs were cancelled. The resumed jobs run `nncp --preprocess 4096,512 --dict d pc` first, untimed and limited to 300 s (PRECHECK_S). Inputs where it does not finish are coded with the same enwik8 profile without `--preprocess`, and their file records carry `preprocess: false` and a note. The per-set means include those inputs.

## Audit 2026-12-13: small-input profile (`<set>_lstm.json`, `<set>_lstm_fast.json`)

- Issue: the plotted setting is the readme's "current best model for enwik8", tuned for 100 MB (20-layer d1024 Transformer with retraining, `--preprocess 4096,512` whose min word frequency 512 keeps few words in 1 MB). It learns little from a 1 MB or 384 KiB input. NNCP ships smaller profiles for this: the readme says "Two models are available: Transformer (slower but best ratio) and LSTM (faster)", and `nncp -h` lists `default, enwik8, enwik9, lstm, lstm_fast`. Neither the readme nor the NNCP v2 paper gives other small-file advice.
- Screen on enwik8_0.xml (zip only, one H100, `enwik8_screen.json`, `slurm_scripts/il01_nncp_screen.sh`): `--profile lstm` 3.88 at 50 s; `lstm --preprocess 4096,16` 3.83 at 18 s; `lstm_fast` 3.09 at 7 s; `default --batch_size 4` 3.40 at 286 s; `default --preprocess 4096,16` 3.14 at 26 s; `enwik8` without `--preprocess` 3.01 at 480 s; plotted `enwik8 --preprocess 4096,512` 3.10 at 457 s; `default` 2.96 at 86 s. So `--preprocess 4096,512` helps the enwik8 profile slightly at 1 MB (3.10 vs 3.01), and the LSTM profile is better and 9x faster.
- Full runs: `NNCP_OPTS="--profile lstm" bellard_bench.py --tool nncp_opts --set <set> --tag lstm` (and `lstm_fast`), one process at a time on one H100, same timing and per-GB rule as the plotted runs; every round trip exact. `nncp d` reads the profile from the archive header.
  | set | plotted (enwik8 profile) | `--profile lstm` | `--profile lstm_fast` |
  |---|---|---|---|
  | enwik8 | 2.98, 467k / 466k s/GB | 3.71, 55.7k / 55.8k | 2.95, 6.2k / 7.0k |
  | pairlogs | 3.94, 463k / 460k | 5.71, 55.3k / 56.1k | 4.03, 7.0k / 6.9k |
  | loghub | 6.10, 220k / 219k | 16.26, 55.3k / 55.6k | 6.83, 7.6k / 7.8k |
  (ratio_gm, zip / unzip s per GB)
- Processes at once: 8 NNCP processes sharing one H100 (no MPS) each ran ~10x slower than one alone (500 s vs 56 s per MB; `enwik8_lstm_8proc.json`, same archives), so the per-GB numbers stay one stream per GPU.
- CPU path (`il01_nncp_cpu_probe.sh`, job 2680368, 100 KB slice): `lstm` 2.3 KB/s at -T 1 and slower with more threads, vs ~18 KB/s on the GPU; not used.
