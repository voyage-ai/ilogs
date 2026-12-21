# Fable review: overlap of communication and computation, Linux (ilogs-gpu-v20, one H100)

Written 2026-12-13 ET for the user request "Discuss more on Fable on any potential speedups for the linux setting, maybe
emphasizing overlapping communication and computation". Plan only: no engine code was changed.

## Summary

- **Where the GPU is idle (measured, job 2680023, 0.28 GPU-h).** Inside the GPU phases it is not idle: the zip pass waits for
  the host 0.08-0.15% of the time, the unzip steady phase 0.5-2.2%, the drain 1.8-2.4%. The idle time is in serial CPU phases
  around them: **zip prep before the first forward call (6.4-14.1% of zip wall, GPU at 0%)**, the zip pass set-up and the
  range-coding tail (3.0-3.5%), and the unzip post-processing tail (1.0-3.7%).
- **Host-to-device and device-to-host traffic is not a bottleneck anywhere.** The coder state (KV, range decoder, token log)
  never leaves the GPU; steady unzip moves about 160 MB/s host to device and under 1 MB/s back, all pinned, asynchronous and
  already double buffered. So copy pipelining against kernels has nothing left to hide in the loops. The overlap left to
  win is CPU work against GPU work.
- **New finding: the unzip host thread has no headroom left.** It spends 69-78% of the steady wall time in
  `CpuDrafter.pull` (`np.unique` over 400-450K rewritten rows per chunk) and waits for the GPU only 1.8-2.0 ms per 200 ms
  chunk. On PairLogs with 3,141 slots this already starves the GPU 2.15% of the steady phase. Any future GPU step speedup
  turns into host gating unless the handoff leaves the main thread.
- **The drain is not a loss.** With 1,073 live slots of 2,928 the drain costs 4.4 us per slot-step against 4.3 at full
  occupancy. Only the last ~1,500 steps (2-3 s per archive) are latency-bound. Drain levers are worth under 0.1 J.
- **Ranked exact levers** ([Sec. 3](#3-ranked-levers)): together about **-0.8 to -1.1 J of 21.96 (4-5%)**, about two thirds of it on the zip
  side. The upper bound of everything overlap can recover is about 1.7 J (7.5%); the remaining 92% of J is GPU kernels at
  98-100% utilization, which only a cheaper step or model can cut.

Reference point: ilogs-gpu-v20 (13 layers, 16K segments, kv_gb 42), per GB zip 8.22 min, unzip 12.09 min, ratio 12.59,
J = 1.2 x zip + unzip = 21.96.

## 1. Timelines read from the code

Files: `ilogs/engine/coder.py` (`_zip_bounds`, `_decode_spec`, `_graph_gate`, `_cpu_rows_h2d`), `ilogs/archive/gb.py`
(`_compress_archive`, `_decompress_archive`), `ilogs/engine/gate_fused.py` (`make_step`), `ilogs/engine/ngram_mix.py` (`ZipLazy`, unzip
rows kernel), `ilogs/engine/cpu_draft.py`, `ilogs/archive/unzip_stream.py`.

**Zip** (`gb_archive._compress_archive` -> `compress_tokens_many` -> `_zip_bounds`):

1. Prep on the CPU, stage after stage over the whole archive: hoist (forked workers), typed fields, tokenize (native,
   threads), copy parse (one thread), token pairs (one thread), copy list and vocabulary record. The GPU has nothing to do:
   the packed vocabulary (head columns), the field decisions and the copy parse are archive-global.
2. `_zip_bounds` set-up: concatenate all events, two pageable blocking H2D copies (`tin`, `ttg`, 16 bytes per event),
   call list, first batch of call arrays, `ZipLazy` start.
3. The pass: one forward + head + CDF bounds per call of about 16K rows (64 segments x 256 positions with the ring cache).
   Per call the host slices prebuilt index arrays (built per 64 calls on the host, pinned upload), waits for the n-gram
   mixture drafts of new segments (worker thread, pinned upload) and launches the kernels. No sync, no `.item()`.
4. One blocking D2H of all (lo, hi) at the end (16 bytes per event, pageable), then the range encoder per segment in a
   serial loop, then container assembly.

**Unzip** (`_decompress_archive` -> `_decode_spec`), per chunk of 16 steps:

1. Row table of the live slots to the GPU (pinned, non-blocking), 16 replays of the captured step graph queued; after
   replay 12 a gather of the done flags is queued with an event (`ILOGS_UNZIP_PIPE=4`).
2. While the GPU runs: last chunk's decoded tokens go to the 8 CPU-draft workers (`publish`), their rewritten table rows
   come back (`pull`: fancy-index copies + `np.unique`), are gathered into one of two pinned staging buffers
   (`_cpu_rows_h2d`) and scattered into the GPU table.
3. Wait on the flags event (the only wait), free finished slots, hand finished segments to the post-processing worker
   (`unzip_stream`, async gather), admit queued segments, next chunk.
4. The step graph itself has no host work: row build, GPU and CPU-table drafts, gate selection, n-gram mixture rows, 13
   layers, head, CDF search, range decoder, token log, all in one CUDA graph.
5. After the last step: `sm.finish()` waits for the post-processing worker (pair expansion, copy expansion, detokenize,
   field restore, unhoist).

Syncs in the loops: none in steady state besides event waits; two `torch.cuda.synchronize()` per new row bucket (graph
capture) and one at the drain start.

## 2. Measured idle map

Job 2680023 (P4, one H100 on voyage-gpu-4, 16 CPUs, 16 min 55 s = 0.28 GPU-h; the node ran six other jobs).
`data/benchmarks/overlap_prof.py` wraps functions from outside (no engine change): wall-time marks around `_zip_bounds` and
`_decode_spec`, a CUDA timing event at every `eng.forward` entry and every `ZipLazy.ready` entry (zip), before and after
every `CUDAGraph.replay` (unzip), wall timers on `publish` / `pull` / `_cpu_rows_h2d` / `Stream.on_done` /
`torch.cuda.Event.synchronize`, and nvidia-smi utilization every 100 ms. Hook overhead: PairLogs 16K decode 66.07 s with
hooks against 65.57 s plain (+0.8%); same archive sha; all round trips exact. Results:
`data/benchmarks/results/overlap_prof/*.json`, log `slurm_scripts/slurm_logs/il01b-overlap-prof_2680023.out`.

**Table 1. Zip, share of wall time by phase.** "gap" = GPU time between the end of one call's kernels and the next forward
(the GPU waiting for the host), from CUDA events; "util" = nvidia-smi.

| run (v20) | zip s | prep (GPU idle) | pass set-up (idle) | GPU pass | gap inside the pass | tail: range coding, assembly (idle) |
|---|---|---|---|---|---|---|
| PairLogs 104 MB, 16K | 36.99 | 5.21 s = 14.1% (util 0%) | 0.34 s = 0.9% | 30.7 s (util 96.6%) | 0.15% (mean 0.036 ms per 23.8 ms call) | 0.78 s = 2.1% |
| PairLogs 104 MB, 4K | 35.44 | 5.02 s = 14.2% | 0.34 s = 1.0% | 29.3 s (util 98.3%) | 0.07% | 0.77 s = 2.2% |
| enwik9 269 MB, 16K | 152.26 | 9.73 s = 6.4% (util 0.4%) | 1.33 s = 0.9% | 137.3 s (util 98.5%) | 0.08% (mean 0.026 ms per 33.9 ms call) | 3.90 s = 2.6% |

Prep by stage, seconds (PairLogs 104 MB / enwik9 269 MB): hoist 1.10 / 0.50, fields 1.79 / 2.14, tokenize 0.45 / 1.44,
copy parse 1.04 / 3.03, pairs 0.49 / 1.70, copy list + vocabulary 0.12 / 0.32, other 0.2 / 0.6. Host wait on mixture drafts:
0.05 / 0.06 s in total.

**Table 2. Unzip, share of wall time by phase** (graph capture excluded: 17-52 s here from a cold per-job Triton cache,
0.5-0.8 s warm). "gap" = GPU time between two step replays not spent in a step graph (idle plus the few host-launched
kernels); "host slack" = host time waiting on GPU events.

| run (v20) | start | steady: step, gap | steady: host per chunk of 16 steps | drain: steps, gap | post tail |
|---|---|---|---|---|---|
| PairLogs 104 MB, 16K (1,268 segments, no steady phase) | 0.46 s = 0.7% | - | - | 16,384 steps, 66.0 s, 3.93 ms, gap 2.4% (6-11% in the last 2,500 steps) | 2.57 s = 3.7% |
| PairLogs 104 MB, 4K (3,141 slots) | 0.46 s | 12.76 ms, **gap 2.15%** (util 98.5%) | GPU 204 ms; pull 159 ms, rows to GPU 21 ms, publish 0.5 ms, **slack 1.8 ms** | (cold JIT in this run) | 2.50 s |
| enwik9 269 MB, 16K (4,001 segments, 2,928 slots) | 0.94 s = 0.3% | 12.57 ms, **gap 0.53%** (util 99.8%) | GPU 201 ms; pull 140 ms, rows to GPU 19 ms, publish 0.5 ms, **slack 2.0 ms** | 15,296 steps, 72.8 s, 4.68 ms, gap 1.75% (18.5% in the last 1,500 steps = 0.5 s) | 2.86 s = 1.0% |

Readings:

- Zip: the pass is never host-gated; the idle time is the prep, the set-up and the tail. Per GB (linear in bytes):
  prep 50 s (PairLogs) / 36 s (enwik9), set-up + tail 10.8 s / 19.4 s. With Fig. 2a's weights (about 0.57 PairLogs) and
  the zip calibration 1.09: prep 0.80 min, set-up + tail 0.26 min, together **13% of the 8.22 min zip = 1.28 J**.
- Unzip steady: 4.3 us per slot-step. The host thread is at its limit: 140 ms of pull is still fine (gap 0.5%), 159 ms
  already costs 2.15%. The v19.7 measurement (2,449 slots, `unzip_knobs`) had 74-89 ms of pull and 20-36 ms of slack; v20's
  extra slots and shorter step used that up.
- Drain: the enwik9 drain is a second wave of 1,073 segments at one third of the slots for a full segment life, at
  4.4 us per slot-step, the same as steady. A fixed cost of about 1.0 ms per step shows only below ~300 live slots
  (1.03 ms per step at the end). The whole drain inefficiency is 2-3 s per archive.
- Post tail: 2.5-2.9 s in all three runs, about the same at 104 and 269 MB: the post-processing worker emits inputs in
  archive order, so everything behind the first input with a segment in the last wave waits for the end.
- Model load: 2.4 s warm (page cache), charged once each way by the estimator.

## 3. Ranked levers

All are exact: the archive bytes and the decoded text do not change. J gains are per GB at v20 16K, from the shares above
(calibrations 1.09 zip, 0.93 unzip). One run per set on one shared node: treat the gains as +-30%.

| # | lever | side | expected J | effort | risk |
|---|---|---|---|---|---|
| 1 | CPU-draft handoff off the unzip main thread | unzip | -0.15 (-0.05 to -0.25), and headroom for every later step speedup | flag test: none; full: 1-2 days | low |
| 2 | Pipelined zip edges: lazy token upload, streamed bounds, range coding during the pass | zip | -0.25 (bound -0.32) | 1-2 days | low |
| 3 | Zip prep as a CPU pipeline: tokenize, copy parse and pairs overlapped per input | zip | -0.15 to -0.22 | 2-3 days | medium (parse must be prefix-stable) |
| 4 | Body ahead of the head: GPU scores early segments while prep finishes | zip | -0.15 to -0.27 after 3; up to -0.5 more if fields stream | 1-2 weeks | high |
| 5 | Model load overlapped with prep / archive parse | both | -0.10 (accounting must count load once, end to end) | under 1 day | low |
| 6 | Unzip post tail: partial inputs and parallel post workers | unzip | -0.05 | 1-2 days | low |
| 7 | Admission order by predicted steps | unzip | -0.05 | under 1 day | low |

### 1. CPU-draft handoff off the unzip main thread

- Mechanism. Today the main thread does `pull` (per worker a fancy-index copy of the dirty ring, then `np.unique` over
  400-450K rows), `np.take` of three arrays into pinned staging and the scatter launch: 160-180 ms of a 200 ms chunk. Three
  steps, each measurable alone: (a) `ILOGS_CPU_FAST=2` (exists: no `np.unique`; a repeated row carries the same entry):
  pull was 2.6 ms instead of 74-89 ms in the v19.7 runs, at +20% rows uploaded; it showed no gain then only because the
  host had slack. (b) A helper thread owns pull + take + staging (numpy releases the GIL in all three) and hands the main
  thread a filled pinned buffer and its event; the main loop keeps only the replays, the flags and the admissions. (c)
  Workers write compact (row, tokens, scores, key) records into per-worker rings in shared memory that the main process
  registers as pinned (`cudaHostRegister`), so the host does no gather at all: one non-blocking copy per ring segment on a
  second CUDA stream, a scatter kernel on the main stream after an event.
- Exact because draft tables only choose which rows a step verifies; a late, repeated or torn row gives a draft that
  fails. The decoded tokens come from the integer CDF and the range decoder alone.
- Gain. Measured steady gap 2.15% (PairLogs, 3,141 slots) and 0.53% (enwik9, 2,928 slots); steady is about 86% of unzip:
  0.05 to 0.22 min, weighted about -0.15 J. The larger value: the host has 1% slack, so a 12-layer model, a faster kernel
  or a slower node moves the bottleneck to this thread one for one. An earlier report already saw PairLogs host-gated here
  on a slow node.
- Risk: more uploaded rows with (a) (+6 ms of scatter per chunk, hidden); (c) needs care with ring wrap and worker
  restarts. Test: `unzip_knobs.py` arms `fast1:CPU_FAST=1 fast2:CPU_FAST=2` on v20 at 4K (PairLogs 128 MB) and 16K
  (gb_enwik9 256 MB), with `UNZIP_IDLE=1`; go if the steady gap falls under 0.3%.

### 2. Pipelined zip edges

- Mechanism. (a) Set-up: upload `tin` / `ttg` in pinned pieces as the calls need them (as `ZIP_PREP_CHUNK` does for the
  index arrays) instead of two blocking pageable copies of 16 bytes per event, and start the first call before the rest
  of the call list exists. (b) Tail: the ring cache advances groups of 64 segments together, so a group's bounds are
  complete every 64 calls. Copy each finished group's (lo, hi) to a pinned buffer without a sync (second stream, event),
  and range-encode its segments in a worker thread (the native encoder; release the GIL around `encode_bounds`) while the
  GPU scores the next groups. Two pinned buffers alternate. At the end only the last group and the join remain. The 16
  bytes per event of GPU memory for `lo_all` / `hi_all` shrink to two groups.
- Exact because the same bounds reach the same encoder calls per segment, and the bodies are joined in the same order.
- Gain. Measured idle: set-up 0.34 s / 1.33 s and tail 0.78 s / 3.90 s per 104 MB PairLogs / 269 MB enwik9 = 10.8 /
  19.4 s per GB, weighted and calibrated 0.26 min of zip = 0.32 J; about 80% is recoverable: **-0.25 J**.
- Risk: low. First itemize the tail with one cProfile run (encoder, `np.ascontiguousarray`, assembly, byte counts of the
  texts); if the encoder is under half of it, the rest moves to a thread as well. Check: same sha on the six 64 MB sets.

### 3. Zip prep as a CPU pipeline

- Mechanism. After the fields stage the remaining prep is three serial stages: tokenize (0.45 / 1.44 s), copy parse
  (1.04 / 3.03 s, one thread) and pairs (0.49 / 1.70 s, one thread). The parse reads tokens left to right and maps each
  window hash to its latest earlier position, so it can consume inputs as the tokenizer finishes them, and the pair packer
  can follow the parse input by input. The three stages then overlap and the wall time is about the parse alone.
- Exact if the parse of a prefix equals the prefix of the parse. To prove before any code: `parse(G[:offs[i]])` against the
  first rows of `parse(G)` for every input boundary on the 64 MB sets (CPU only), with attention to a match that would
  extend past the boundary and to the near / far rule at the cut. If a bounded lookahead is needed, hold back that many
  tokens.
- Gain. Hides tokenize + pairs: 9.1 s (PairLogs) / 11.7 s (enwik9) per GB, weighted and calibrated 0.185 min = -0.22 J at
  best, **-0.15** expected.
- Risk: medium; the native parse needs an incremental entry point (state kept between calls). It is also the base of
  lever 4.

### 4. Body ahead of the head

- Mechanism. The head and the CDF need the archive's packed vocabulary, known only when the prep ends, but the 13 layers
  need only a segment's own events. Once events of early inputs are final (lever 3), the GPU runs the forward for those
  segments while the parse continues, and parks the body output rows (1 KB per row if stored after the final-norm
  requantization, 4 KB as int32). About 12 s of work at 410-470K rows/s is 5M rows = 5 to 20 GB: in spare GPU memory, or
  through two alternating pinned host buffers on a second stream (1.8 GB/s against a 20 GB/s link, the only place in
  ilogs where double-buffered copies against kernels pay). When the vocabulary is set, the parked rows go through the
  head in the ordinary 2,048-row chunks between the following calls. Pair events use the model's fixed 4,096-pair
  dictionary, so their input rows can be installed before the archive's pair record exists.
- Exact because the head sees the same integer rows and the same packed columns; only the time between forward and head
  changes.
- Gain. After lever 3 the serial time behind the fields stage is the parse plus the records, about 12.5 s per GB =
  0.23 min calibrated = -0.27 J at best, **-0.15 to -0.2** expected. Hoist + fields (28 s per GB PairLogs, 10 s enwik9,
  0.44 J) stay serial, because the "auto" rule drops a field kind by its share of the whole archive. If that decision is
  split from the extraction (shares per input in parallel, then extraction per input), inputs can stream through the whole
  chain and the body-ahead window covers most of the prep: up to -0.5 J more. That needs a check that no transform
  (lnum2, ncol, dec10) keeps state across inputs.
- Risk: high. `_zip_bounds` splits into two passes, memory accounting changes, and a failure mode (the parse holds back
  an input the GPU already scored) must be impossible by construction. Do it only after 2 and 3 are banked and the
  prefix proof holds.

### 5. Model load overlapped with prep and archive parse

- Mechanism. Zip prep needs only the tokenizer (already loaded in a thread by `INIT_PAR`). Start the engine build (CUDA
  context, weights, 2.4-4.7 s) in a thread while the forked prep workers run; on unzip, read and parse the archive
  (0.5-0.9 s) during the load. Exact: nothing in the coder changes.
- Gain. The estimator adds the load once to each side: (3.8 s x 1.09 x 1.2 + 0.9 s x 0.93) / 60 = **-0.10 J**, if the
  bench times load and prep together. Under 1 day in `api.py` / `cli.py`; needs the estimator to accept an end-to-end
  number.

### 6. Unzip post tail

- Mechanism. The post-processing worker gets an input when all its segments are in and emits inputs in archive order, so
  the last wave leaves a backlog (2.5-2.9 s measured, with the GPU idle). Send finished segments as soon as they form a
  prefix of their input, expand copies as far as the residual allows (the expander is already incremental), and run
  detokenize / field restore / unhoist of complete inputs on 4 worker processes. Exact: the same functions on the same
  tokens. Gain about 2-4 s per GB: **-0.05 J**.

### 7. Admission order by predicted steps

- Mechanism. At 16K nearly all segments hold 16,384 events, so "longest first" does not order them, and the drain lasts as
  long as the slowest segment of the last wave. Steps per segment are events minus accepted drafts; acceptance follows
  compressed bits per event, which the decoder reads from the container before it starts. Sort by predicted steps (fit
  online from the segments already finished), longest first, so the last wave holds the shortest segments. Exact: the
  order never changes the decoded tokens.
- Gain. Time is about 1.0 ms x steps + 4.3 us x slot-steps; slot-steps are fixed, so only the makespan in steps counts:
  3-5K steps saved = 3-5 s per GB: **-0.05 J**. Cheap, but small.

### Checked against the requested list, and not proposed

- **Double-buffered or multi-stream copies against kernels in the loops**: already in place for every per-chunk copy
  (pinned, non-blocking, two staging buffers, events). Volumes are 160 MB/s H2D and under 1 MB/s D2H in unzip. The only
  blocking pageable copies are the two at the zip edges (lever 2). A real use for a second stream is lever 4.
- **Asynchronous D2H of CDF bounds with events instead of syncs**: unzip sends no bounds to the host (the range decoder is
  on the GPU). Zip has one blocking copy at the end: lever 2.
- **Two half-batches that ping-pong between CPU and GPU**: stays dropped, now with numbers. The GPU waits for the host
  0.1-0.5% of the time once lever 1 lands, and a step's fixed cost is about 1.0 ms of 12.6 ms. A second half-batch pays
  that fixed cost again and can at best hide it under the other half's large kernels: bound 8%, realistic under 2%, for a
  second set of step buffers and graphs.
- **Overlapping the drain with the next part's start-up**: at 1 GB there is one archive and one drain, and the drain
  costs the same per slot-step as steady. For inputs over 1 GB (`gb_multi`), chunk k+1 could be admitted into the slots
  chunk k frees, but each archive has its own packed head, so a mixed step needs two head passes. Worth 2-3 s per extra
  GB plus the ~7 s per chunk reported earlier; nothing for J at 1 GB.
- **Zip prep / tokenization overlap**: levers 3 and 4. The earlier result that prep "cannot overlap the GPU exactly" holds
  for the head and for the fields stage, not for the body or for the stages after fields.
- **Pipelined archive writes**: lever 2 (encode and join during the pass). The write itself is one `bytes` join.
- Also measured and left alone: the n-gram mixture on zip (host waits 0.05 s per archive), the done-flags path (slack
  only), graph capture when warm (0.5-0.8 s). Cold, the Triton JIT costs 17-52 s per process with an empty cache; a
  shipped or prewarmed cache matters for first use, not for J.

## 4. Suggested order

1. Lever 1(a) as a flag A/B on v20 (one 1-GPU job, about 20 min), then 1(b).
2. Lever 2, with the tail itemized first.
3. The prefix-stability check for the copy parse (CPU only). If it holds: lever 3, then decide on 4 from the banked numbers.
4. Levers 5-7 as fillers.

Each is one version step (same bytes, sha checks on the 64 MB sets, per-GB estimate from the same job as its control).

## 5. Results of the implementation (2026-12-13 ET)

Same-job A/B on one H100 per job (`slurm_scripts/il01b_overlap_ab.sh`, table `data/benchmarks/overlap_ab_table.py`, results
`data/benchmarks/results/overlap_ab/<job>.json`). Each arm runs t1_pairlogs, t1_enwik8 and xcode (held-out code, 28 MB: the 1 MB
`h100eval/x1_code` and `/data20/chandan.singh/data/heldout/code*.txt`) once and the 64 MB rate sets twice in alternating order; the
per-GB numbers use the warm replicate. Every (set, segment) archive was byte-identical across arms and every round trip exact.

| lever | flags | job | 16K zip min/GB | 16K unzip | 16K J | 4K J | verdict |
|---|---|---|---|---|---|---|---|
| reference (v20) | none | 2680414 | 8.21 | 12.08 | 21.94 | 21.13 | |
| 2: pipelined zip edges | ILOGS_ZIP_STREAM=1, ILOGS_ZIP_UP32=1 | 2680414 | 7.95 (-3.2%) | 12.08 | 21.62 (-1.5%) | 20.81 (-1.5%) | banked as ilogs-gpu-v20.2 = v20.1 + coder zip_stream, zip_up32 |
| 1a: no np.unique | ILOGS_CPU_FAST=2 | 2680150 | 8.22 | 12.01 (+0.1%) | 21.88 (+0.1%) | 21.08 (+0.1%) | no gain, not banked |
| 1b: helper thread for the draft pull | + ILOGS_CPU_THREAD=1 | 2680414 | (zip flags on) | 12.11 (+0.2%) | | | no gain, not banked |
| 5: load overlapped with prep | | | | | | | not counted (below) |

**Lever 1, why no gain although the profile showed a saturated host.** The profile (job 2680023) ran on voyage-gpu-4 with six
other jobs on the node, where the pull took 140-159 ms per 200 ms chunk. The A/B jobs ran on voyage-gpu-7: there the 4K PairLogs
98 MiB steady rate was 287.7K tok/s without and 287.0K with CPU_FAST=2 (enwik8 268.7K / 268.1K), so the GPU step, not the host,
bounds the steady phase on a node whose CPUs are not shared. At 16K the 64 MB runs have no steady phase at all (the estimator
takes the steady rate from 4K) and the drain is GPU-latency bound. The flags stay in the code (off): re-test lever 1 only after a
GPU step speedup of 10% or more, or on a node with shared CPUs, and look at the steady gap (ILOGS_UNZIP_IDLE=1) before timing.

**Lever 5 does not move J as measured.** `long_bench_table.gb_estimate` charges the load once per side from the bench row's
`load_s`, which `gb_archive_bench.py` times on its own (coder build plus a tiny warm-up, before any zip). Overlapping the engine
build with prep in `api.py` would not change any input of the estimator; it would show only in a fresh-process end-to-end timing.
Not implemented.

**Lever 3 precondition (CPU only, `data/benchmarks/parse_prefix_check.py`, tokens from the p1 tokenizer).** `parse(G[:offs[i]])` equals the first
copies of `parse(G)` at every checked input boundary except where a copy runs over the boundary: rate_pairlogs 64 MB 4 of 266
boundaries, rate_enwik8 64 MB 1 of 65. In all five the prefix parse ends the last copy 3 tokens early (the last m_far - 1
positions of a prefix have no window), and copies cross inputs because the parse sees one token array. An incremental parse is
therefore exact if it pauses while a match touches the end of the tokens it has and while i > available - m_far, and resumes
with its table, prefix hashes and residual index kept; that needs a resumable `dedup_fast.c`. Expected gain stays -0.15 to
-0.22 J (under 1%), so it was not started.

*Design note for a resumable parse (deferred 2026-12-13 by the coordinator: under 1% J for about a day of C).*
- State in a capsule (`dedup_parse_new(S, m_far, m_near, W, cap_tokens)`): the token buffer (grown, or allocated for the
  archive's upper bound), prefix hashes P, residual index ridx (int32), the hash table (sized for cap_tokens, never full, so it
  answers exactly as today's), cursor i, residual count r, and the copies and keep mask written so far.
- `dedup_parse_feed(state, ids_chunk, final)`: append the chunk's tokens and extend P; then run today's loop body unchanged,
  but stop before position i when (a) `not final and i > n_avail - m_far` (the window at i is not complete yet), or (b) a match
  found at i extends to `n_avail` (`i + L == n_avail and not final`: its length is not known yet). In case (b) do not record
  the copy or touch the table; the next feed redoes position i from scratch. Every table update and decision is then made with
  exactly the tokens the one-shot parse sees, in the same order, so the copies and keep mask equal `parse(G)`.
- The prefetch distance PF_D must not read P or the table past `n_avail - m_far` (clamp PF to the available windows).
- Pipeline: the tokenizer emits inputs in order in chunks (e.g. 8 groups of inputs); a thread feeds each group as it finishes,
  and the pair packer can follow input by input behind the parse cursor. Check: copies, keep and archive sha equal to the one-shot
  parse on the six 64 MB sets and xcode, including the 5 known boundary-crossing copies (cuts 117, 166, 169, 260 of
  rate_pairlogs 64 MB; cut 47 of rate_enwik8), with `data/benchmarks/parse_prefix_check.py` extended to feed in chunks.

Size tiers (job 2680944, no GB_FMT0, so the (1, 4] MiB 8K tier and the <= 1 MiB 2K tier are used): ilogs-gpu-v20.1 and v20.2 give
the same archive sha on t1_pairlogs, t1_enwik8 and xcode at 0.9, 3 and 6 MB (9 of 9), all round trips exact.

Cost: jobs 2680150 (0.69 GPU-h), 2680414 (1.03), smoke and check jobs 2680172, 2680377, 2680944 (0.25), two jobs cancelled for
a script bug (2680192, 2680244: 0.60); 2.57 GPU-h in all.

## Reproducibility

Prompt for a coding agent: "In /data/chandan.singh/misc/ilogs (read AGENTS.md first), rerun the GPU idle map of
ilogs-gpu-v20: `sbatch -J il01b-overlap-prof -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G --time=45:00
--exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41
-o slurm_scripts/slurm_logs/%x_%j.out slurm_scripts/il01b_overlap_prof.sh`. It snapshots git HEAD's
`ilogs/`, then runs `data/benchmarks/overlap_prof.py` on rate_pairlogs (all sessions, 104 MB) at 16K with a plain run
first, on rate_pairlogs at 4K (steady phase with 3,141 slots) and on the first 256 MiB of enwik9 at 16K (steady phase and
drain). The script wraps `_zip_bounds`, `_decode_spec`, `eng.forward`, `ZipLazy.ready`, `CUDAGraph.replay`, the CPU
drafter's `publish` / `pull`, `_cpu_rows_h2d`, `Stream.on_done` and `torch.cuda.Event.synchronize` with timers and CUDA
timing events, samples nvidia-smi every 100 ms and writes `data/benchmarks/results/overlap_prof/<set>_<MB>_<segment>.json`
(phases, zip call gaps, unzip steps in 20 bins split at the drain). Tables 1 and 2 of
`data/benchmarks/results/fable_linux_overlap_plan.md` are read from those files; the per-GB shares scale each phase by
bytes, weight PairLogs 0.57 / enwik 0.43 and apply the estimator's calibrations (1.09 zip, 0.93 unzip) from
`data/benchmarks/long_bench_table.py`." Computational cost of this review: one job, 0.28 GPU-h (0.035 H100 node-hours).
