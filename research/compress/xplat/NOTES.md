# xplat handoff notes (cross-platform bit-exact ilogs coder for Qwen3-0.6B-Base)

Written 2026-12-07 by the session "ilogs-main-mac" so another agent can continue. Read this whole file first.

## 1. The ask (user's words, 2026-12-06)

"I want a version of your compression that works perfectly across systems, including linux and mac just for this
qwen model. This is hard I know, because of gpu determinism but I want you (in consultation with Fable) to solve this
problem. ... It's okay to slightly sacrifice compression ratio in order to make this perfectly deterministic."

Later (2026-12-07): "Yes, write this as 03_xcompatibility" -> the user approved a new report named
`reports/03_xcompatibility.html` (generator script needed, see Sec. 7). It is NOT written yet.

## 2. Rules and permissions specific to this work (on top of ilogs/AGENTS.md and ~/.claude/AGENTS.md)

- **Worktree exception**: the global rule says never use git worktrees, but the user explicitly approved one for this
  work: `/data20/chandan.singh/worktrees/ilogs-xplat`, branch `xplat` (of the repo `/data/chandan.singh/misc/ilogs`,
  branched from main at 30d9da4). Keep ALL xplat code, results and the 03 report here. Do not merge into main unless
  the user asks.
- **Do not touch paths owned by the other session "ilogs-main"** (in the main checkout): the sink-window sweep
  (slurm 2660669/2660670, `results/sink_sweep/job{1,2}`), report 01b Sec. 7 (`ilogs/report_01b_v5.py`), the
  dedup_window change (`ilogs/dedup.py`, `native/dedup.c`, the rebuilt `_native` .so, `vllm_coder.py`
  dedup_window/attn_sink), `ilogs/attn_sink.py`, `long_bench_table.py`'s v5 block. Slurm job names for this work:
  start with `il03-` (report 03) and never `il01b-sweep*`; use your own OUT dirs.
- **Mac**: `ssh -p 2222 home@localhost` (a tunnel to the user's MacBook Pro: Apple M5 Max, 18 cores, 48 GB,
  macOS 27.2.1). The user's ~/.ssh/config has `Host mac` but reading ~/.ssh is permission-denied, so always use the
  explicit form. `scp -P 2222 ... home@localhost:ilogs-xplat/...`. **Install / write only under `~/ilogs-xplat` on
  the Mac** (user's rule).
- Bash (incl. ssh/scp) is allowed without prompts (`"Bash"` in `permissions.allow` of ~/.claude/settings.json).
- Job rules (ilogs AGENTS.md): ask before >1 node or >~4 node-hours; P4 priority; `--exclude=voyage-gpu-[1-2]`;
  check running jobs hourly; times in ET.
- `/data` is nearly full: big files go to `/data20/chandan.singh/`.

## 3. Design (format "ilogs-int-v1", designed with Fable, agent af60579b0781f6577)

Determinism problem: float GPU kernels differ across devices (reduction order, fused ops, exp/log libm). Solution:
make the whole model integer-valued so every device computes the same integers.

- **GEMMs**: weights and activations are integers stored in fp32; activations are L2-normalized (integer
  normalize) and weight rows scaled so ||x||_2 * ||w_row||_2 <= 2^24. By Cauchy-Schwarz every partial sum of the
  dot product is an integer of magnitude <= 2^24, hence exact in fp32 in ANY summation order. So cuBLAS, MPS,
  Accelerate, MKL all give bit-identical results (TF32 must be off on CUDA; the model sets that).
  Checked by `xplat/gemm_exact_check.py`: 10M outputs per backend at the bound, 0 mismatches on numpy, torch-cpu,
  torch-cuda (H100), torch-mps, mlx-cpu; **mlx-gpu had 159 mismatches -> do not use MLX GPU**; a 2^27 control breaks
  every backend (shows the test is sensitive).
- **Everything else**: int64 torch ops only: add, multiply, arithmetic shift (rounding = add-half-then-shift),
  floor division of non-negative by positive, table lookups. No float exp/sqrt/pow/log at run time; tables (RoPE
  cos/sin Q1.14, sigmoid Q0.16, attention exp, CDF exp) are built once on Linux and shipped inside the model file.
- **Attention**: QK^T and PV are integer matmuls; on CPU/CUDA done in fp64 (exact: bounds < 2^53), on MPS (no fp64)
  split into 8-bit halves so each fp32 matmul stays under 2^24 (`mm_qk`, `mm_pv` "split" mode). Softmax:
  e = exp table[(max - acc) * M >> S], P = (e * floor(2^44 / E) + 2^27) >> 28.
- **Division on MPS**: int64 division is not trusted there, so `intops.idiv(generic=True)` takes an fp32 guess,
  refines with integer residuals, corrects +-1, then VERIFIES with integers (fallback: a bitwise loop). A float guess
  can never change a result, only cost time.
- **KV cache** int16. **Logits** int32 in Q.10. **CDF** (`intcdf.py`): integer, total 2^30, 2-count floor for every
  token, built from the exp_cdf table; `k = bitlen(C) - 32`.
- **Range coder** (`xcoder.py`): pure Python, 32-bit, Witten-Neal-Cleary renormalization, interval scaled by
  `(c * width) >> 30` (no float64 as in the main ilogs coder).
- **Ratio cost vs fp32 HF model** (`xplat/results/ratio_int_v1.json`, 10,240 tokens each, `test_int.py ratio`):
  enwik8 3.47784 vs 3.47772 bits/token (+0.004%); agent JSON 2.29339 vs 2.29273 (+0.029%); KL 0.00088
  bits/token; argmax flips 1.5%.

## 4. Files (all in /data20/chandan.singh/worktrees/ilogs-xplat/xplat/)

| File | What |
|---|---|
| `gemm_exact_check.py` | fp32 GEMM exactness check under the 2^24 bound, all backends on the machine; prints mismatches (no JSON yet) |
| `build_int_model.py` (Fable) | builds the integer model from HF Qwen3-0.6B-Base -> `/data20/chandan.singh/models/ilogs-int-v1/model.safetensors` (1.83 GB) + `.sha256` + `build_report.json`. Run on Linux only, once. |
| `intops.py` (Fable, edited) | bitlen, rshift_round, requant, idiv, isqrt, normalize, selftest; **new: defer()/failed()/_bad() deferred checks; isqrt from an fp32 sqrt guess + 1 Newton step; idiv(qbits=) sets refinement rounds** |
| `intmodel.py` (Fable, edited) | `IntModel(device, path=<file>, check=False, attn=None, generic=None, verify_sha=False)`; `new_cache(B, max_len)`, `forward(tokens[B,T], cache)` -> int64 hidden [B,T,1024], `logits(hid)` -> int32 [R,V], `prefill`, `step(tokens[B], cache)` -> logits [B,V]; attrs `exp_cdf`, `generic`, `dev`, `stat`. **new: forward() wraps _forward() with deferred checks + redo** |
| `intcdf.py` (Fable) | `cdf_rows(logits, tab, generic)` -> int64 [R, V+1]; `bounds_rows(logits, tokens, tab, generic)` -> (lo, hi) |
| `test_int.py` (Fable, edited) | `hash` / `tests` / `ratio` (`--device cpu|cuda|mps`); **new test_deferred_redo** |
| `xcoder.py` (mine) | portable range coder (Encoder / Decoder.window / take / decode) |
| `test_xcoder.py` (mine) | integer-only random CDF round trip; both platforms print `round trip ok 7562 bytes; sha256 d7724ade67ea8e55` |
| `xzip.py` (mine) | the compressor CLI (Sec. 5) |
| `prof_step.py` | per-step time split (forward / logits / cdf / search): `python xplat/prof_step.py <device> xplat` |
| `scripts/int_cuda.sbatch` | slurm job: enroot vLLM 0.31 container, mounts /data20, runs gemm check + test_int hash + tests on cuda (job name ilx-int-cuda; **rename to il03-... for new jobs**; log dir /data/chandan.singh/misc/ilogs/reports/slurm_scripts/slurm_logs/) |
| `results/ratio_int_v1.json` | ratio cost (Sec. 3) |
| `results/t8k.txt` | the 8,000-byte test input (head of data/sample_texts/pairlogs_cursor.jsonl) |

Model dir `/data20/chandan.singh/models/ilogs-int-v1/` also holds `tokenizer.json` (Qwen3 tokenizer, copied from the
HF snapshot `/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/`).
Env var `ILOGS_INT_MODEL` overrides the model dir (needed on the Mac).

**Expected hashes (must match on every device)**:
- model sha256 `db4acf6b5ee0b39603d86a9bf871a3acf3567ebc8c6d79d9fc529693e64704e3`
- logits sha256 `87f026f511ccc79bae769d5b82a665d802fd2092548c2f5086bf3852b369586c`
- bounds sha256 `fd5e02b4d8bbe1465675106966abe6f696b768682f8a9e3fff2261cbfe0c31d9`

## 5. xzip (the compressor)

Container `ILX1`: MAGIC b"ILX1" + model sha256[:8] + varint(S) + varint(n tokens) + per segment varint(len) + stream.
Text -> tokens (tokenizer.json; zip refuses text whose tokenizer round trip fails) -> segments of S tokens, each coded
independently with only the start token `<|endoftext|>` (151643) as context. Zip: one prefill per batch of up to 64
segments (padding with START after the end; causal so no effect). Unzip: all segments of a batch in lockstep with
`model.step`, CDF on device, search `s = ((cdf * w) >> 30 <= off).sum(1) - 1` on device, then `Decoder.take`.
No minify / hoist / dedup (the ilogs v5 preprocessing) yet.

```
python xplat/xzip.py zip  IN OUT [--segment 1024] [--device cpu|cuda|mps] [--batch 64]
python xplat/xzip.py unzip IN OUT [--device ...]
```

## 6. How to run things

Linux (login node CPU; no project venv, use uv):
```
cd /data20/chandan.singh/worktrees/ilogs-xplat
export ILOGS_INT_MODEL=/data20/chandan.singh/models/ilogs-int-v1
uv run --no-project --with torch,numpy,safetensors,tokenizers python xplat/test_int.py hash --device cpu
uv run --no-project --with torch,numpy,safetensors,tokenizers python xplat/test_int.py tests --device cpu
uv run --no-project --with torch,numpy,safetensors,tokenizers python xplat/xzip.py zip xplat/results/t8k.txt $CLAUDE_JOB_DIR/tmp/t8k.ilx --segment 512 --device cpu
```
Linux H100: `sbatch xplat/scripts/int_cuda.sbatch` (edit the bash -c line; inside the container use `python3`, the
container has torch 2.13 + tokenizers; GPU nodes cannot reach the Mac).

Mac layout `~/ilogs-xplat/`: `bin/uv`, `python/`, `cache/`, `venv/` (Python 3.12, torch 2.15 with MPS, mlx 0.32.5,
numpy, transformers, safetensors, tokenizers 0.23.3), `hf/` (Qwen3-0.6B-Base, for the ratio test), `repo/xplat/`
(a COPY of the xplat code, not a git checkout: re-scp files after every edit), `models/ilogs-int-v1/`
(model.safetensors, .sha256, build_report.json, tokenizer.json), test files `t8k.txt`, `t8k.ilx`, `t8k.mac.ilx` ...
```
scp -q -P 2222 xplat/*.py home@localhost:ilogs-xplat/repo/xplat/
ssh -p 2222 home@localhost 'cd ~/ilogs-xplat && export ILOGS_INT_MODEL=$HOME/ilogs-xplat/models/ilogs-int-v1 && venv/bin/python repo/xplat/test_int.py hash --device mps'
```
Pitfall: `export` the env var in the ssh command; `VAR=x cmd1 && cmd2` only sets it for cmd1.

**Since 2026-12-07 (session run on the Mac)**: `~/ilogs-xplat/ilogs` is a git clone of this worktree (branch xplat,
remote `linux` = `voyage-gpu-1:/data20/chandan.singh/worktrees/ilogs-xplat`; `ssh voyage-gpu-1` from the Mac, use
`bash -lc` for slurm commands). Code runs on the Mac from that clone (`../venv/bin/python xplat/...`). A Mac
background session cannot edit inside the clone (worktree guard), so edits are made in `~/ilogs-xplat/stage/<path>`
and `~/ilogs-xplat/sync.sh "msg" <path> ...` copies them to this worktree, commits here, and fast-forwards the clone.
`~/ilogs-xplat/repo/xplat` (the old scp copy) is superseded.

## 7. Results so far (all verified in-session)

Cross-device model check: identical logits/bounds hashes on Linux CPU (176 cores), H100 (slurm 2661195,
torch 2.13), Mac CPU and Mac MPS (torch 2.15); `tests` pass on all four (prefill == decode, batch invariance,
attention paths, CDF, and now deferred redo on Linux CPU, Mac CPU, Mac MPS; deferred redo not yet run on CUDA).

xzip round trips on t8k.txt (8,000 bytes, 2,421 tokens), cmp identical every time:

| zip on | S | ratio | unzip on | compressed sha256 |
|---|---|---|---|---|
| Linux CPU | 512 | 12.945 | Linux CPU, Mac CPU (52.7 s), Mac MPS (256 s, before the speedup) | 5825ec0d... |
| Mac MPS (2.4 s), Mac CPU (5.4 s) | 512 | 12.945 | - | 5825ec0d... (identical to Linux) |
| Mac MPS (3.4 s) | 1024 | 14.440 | Linux CPU (264.9 s) | 219b7460... |
| Linux CPU (47.2 s) | 1024 | 14.440 | - | 219b7460... (identical to Mac) |

(Times exclude model load; one run each; Linux = login node CPU, shared, noisy.)

Decode speed work (2026-12-07, commit 5a57a1f), time per decode step, B = 1 / B = 4, from `prof_step.py`:
- Mac MPS forward: 479 / 485 ms -> deferred checks 252 / 275 -> fp32-guess isqrt 109 / 128 -> qbits 91 / 114 ms.
  Hash unchanged after each change.
- Mac CPU before: 31 / 79 ms; Linux CPU before: 73 / 163 ms (not re-measured after the changes; the changes matter
  mostly for MPS because CPU uses native int64 division and host syncs are cheap there).
- Cause of the remaining 91 ms on MPS: ~79k tiny elementwise kernels per forward (torch profiler), GPU-execution
  bound. `torch.compile` of normalize on MPS was 34x SLOWER (14.6 ms vs 0.43 ms) -> rejected.
  Unzip time is about S * step time per batch (all segments in lockstep), so S = 1024 on MPS is ~95 s now.

## 7b. Step 1 re-timing after the speedup (2026-12-07, verified)

t8k.txt (8,000 bytes, 2,421 tokens), one run each, model load excluded. Compressed sha256 identical on all four
devices: S = 512 `5825ec0d...` (ratio 12.945), S = 1024 `219b7460...` (ratio 14.440); every round trip cmp ok.

| Device | S=512 zip / unzip | S=1024 zip / unzip |
|---|---|---|
| H100 (slurm 2662528, voyage-gpu-8, torch 2.13) | 0.9 / 55.8 s | 0.8 / 113.4 s |
| Mac M5 Max MPS (torch 2.15) | 1.9 / 64.1 s | 2.9 / 136.7 s |
| Mac M5 Max CPU | 5.6 / 53.7 s | 8.0 / 127.4 s |
| Linux login CPU (Xeon 8468V, shared) | 41.2 / 148.1 s | 63.4 / 285.7 s |

H100 job 2662528 also: gemm check 0 mismatches (numpy, torch-cpu, torch-cuda), same logits/bounds hashes, all 7
tests ok incl. test_deferred_redo on CUDA. Unzip is ~110 ms/step everywhere: per-step overhead (kernel count, host
sync, Python coder), not compute. (Jobs 2662493/2662511 failed: an edit dropped `enroot create`; fixed 020cdea.)

## 7c. Bench (step 2) and speed work (step 4), 2026-12-07 (verified)

Bench (`bench_xplat.py`, results `xplat/results/bench/<machine>_<device>/`): linux_cuda (slurm 2662620), mac_mps,
mac_cpu complete: 4 sets x S 256/512/1024, every compressed file byte-identical across the three, every round trip
ok; cross-decode on Mac: all identical. Ratios (S = 256/512/1024): loghub 7.30/10.46/14.32, swe_chat 6.43/7.13/7.86,
pairlogs 8.25/9.50/11.15, enwik8 8.15/8.81/9.21. linux_cpu: 16 cores far too slow (loghub S=512 unzip 3,045 s);
rerun as slurm 2662960 (64 cores, S 256/512 only, results land in the Linux worktree uncommitted; collect later).
The user asked (2026-12-07 ~13:30 ET) to stop ssh for now and work on the Mac only; Mac commits are local until
pushed (`git push linux xplat:xplat-mac`, then `git merge --ff-only xplat-mac` in the worktree).

Speed (all exact, same logits/bounds hash, all tests ok on Mac CPU + MPS); MPS step at B = 64 (`prof_fast.py`):
- 441 ms (original, split attention): attention was 76-88% of the forward at B = 64, because every step converted
  the whole int16 KV cache to int64 and fp32 halves.
- 135 ms: attention mode `cf32`: cache kept as fp32 K (exact, |k| < 2^15) and V halves (Vh, Vl); Q cut in three
  5-bit pieces (partial sums < 351 * 2^15 < 2^24); P in 8-bit halves against Vh / Vl in 512-key blocks. Default on
  cpu and mps; cuda still f64 (cf32 untimed there). Cost: KV memory 344 KB/token (3x int16).
- 100 ms: Metal kernel for `normalize` (mps_kernels.py, Metal `long` arithmetic, exact; 169 calls per forward
  replaced ~90 torch ops each).
- 64 ms (994 tokens/s; 1,124 at B = 128): Metal exact `idiv` (no fp32 guess) and cached kernel parameter tensors.
- xfast.py (vectorized range decoder + division-free CDF search): exact, but search + take cost < 5 ms anyway.
- B = 256 collapses (6.4 s/step) from memory: xzip now caps batches by XPLAT_KV_GB (default 16).
- t8k MPS unzip 64.1 -> 17.6 s (S = 512), 136.7 -> 36.7 s (S = 1024). CPU: step 654 -> 464 ms at B = 64.
Next: fused Metal kernels for qk_norm + RoPE, silu_mul, requant / lin epilogues, softmax; time cf32 on CUDA.

## 7d. MPS kernels round 2, 2026-12-07 (Mac only, verified; commits 0ed9f50 .. 0b105c8)

All exact: same model/logits/bounds hashes, `test_int.py tests` and `test_xfast.py --model` pass on MPS, and
`test_mps_kernels.py` compares every kernel with the torch / CPU reference (edge cases: zero rows, table knots,
aligned q = k = 2895 so q.k = 128 * 2895^2 just under 2^30, Sx up to 1536, offsets at the window ends).
`mps_kernels.py` now has: normalize_rows(_f) (fp32 output for GEMM inputs; simd reductions, int64 sums by 32-bit
shuffles), qk_rope, kv_put (RoPE'd K + clamped V straight into the int16 cache), silu_mul, lin_n / lin_n32 / lin_u /
lin_u_res (epilogues read the fp32 GEMM output; lin_u_res adds the residual and clamps), attn_decode, softmax_c,
cdf_search, div_floor. New attention mode **`mtl`** (MPS default when Metal is on): int16 cache (1/3 of cf32),
decode attention in one kernel (a simdgroup per key; q.k partial sums are over a subset of dims so
|.| <= ||q|| ||k|| < 2^30 by Cauchy-Schwarz and int32 simd_sum is exact; P.v in int64), prefill attention with the
cf32 fp32 GEMMs but scores -> P in one kernel (`attention_p`). `_forward_mtl` is the fused forward (~15 launches per
layer). `cdf_search`: s = number of j in [1, V-1] with cdf[j] <= T (monotone), counted per chunk after a prefix scan
of chunk sums; then two exact divisions. Memory: KV budget on MPS = min(16 GiB, 30% of
`torch.mps.recommended_max_memory()`), allocator cache freed per batch (S = 1024 unzip at batch 128 hit Metal OOM).

MPS step (prof_fast.py, 256 keys of context; measured while the Mac CPU bench ran, so noisy upper bounds):

| commit | change | B=64 ms | B=128 ms |
|---|---|---|---|
| 47725d2 | (before) | 64.4 | - |
| 0ed9f50 | qk_rope, silu_mul kernels | 61.1 | 142.9 |
| 077e3af | mtl: int16 cache + Metal decode attention | 43.5 | 66.2 |
| e567168 | lin epilogue kernels | 40.2 | 61.9 |
| 033cc46 | attn_decode v2 (simdgroup per key) | 30.4 | 43.9 |
| c261a18 | cdf_search kernel (4.7 -> 1.0 ms at B=128) | 28.3 | 40.4 |
| 00f2027 | _forward_mtl fused forward (B=1 14.9 -> 11.3 ms) | 27.1 | 43.6 |

Zip prefill (loghub S=1024, 19,900 tokens): 13.2 -> 5.9 s with attention_p. Bench rows (scratch run, files
byte-identical to the first mac_mps run): loghub zip / unzip S=256 11.4/114.3 -> 6.2/7.6 s, S=512 13.7/171.2 ->
6.6/12.2 s, S=1024 19.7/335.9 -> 7.7/22.7 s; swe_chat S=1024 6.7/187.3 -> 5.0/16.2 s.
Small sets have few segments (loghub S=1024: 21), so unzip = S steps at small B: the per-step floor (~9-11 ms at
B=1: ~420 launches, MPS matmul ~21 us each, normalize ~13 us) now matters most. The `mac_mps_v2` dir only has
loghub S=256/512 (its S=1024 unzip hit the OOM) and is superseded; rerun as v3 when the Mac is quiet. The v2 CPU run
overlapped this MPS work, so its times are not clean either.
Later the same day (commits e9eb01f .. 3a06dab, verified, all on a quiet Mac unless noted):
- `cdf_bounds` (cdf_search with the symbol given) for zip: bounds 0.66 -> 0.06 s on loghub S=1024.
- int16 GEMM with the lin_n epilogue (`gemm_lin_n`, int32 accumulation exact by the 2^24 bound): only wins while
  bandwidth bound (M <= 8: LM head 1.1 -> 0.56 ms at M=1); MPS fp32 matmul (matrix units) wins from M ~ 8, so it is
  used for the LM head at <= 8 rows only (extra 311 MB int16 copy of the head on MPS).
- attn_decode v3: P.V as int32 sums of P >> 8 and P & 255 over blocks of <= 256 keys. 1024-thread and 2-keys-per-
  step variants were not faster (rejected). MPS step (quiet): B=1 10.1, B=21 18.6, B=64 25.2, B=128 38.2 ms.
- Per-kernel GPU time at B=21 (28 layers): attention 3.5 ms (512 keys), 4 fp32 GEMMs ~7 ms, normalize x4 ~2 ms; the
  step is GPU bound (enqueue 3.2 ms CPU vs 11.9 ms GPU per forward). MPS fp32 GEMM for the LM head jumps from 1.1 ms
  (M=8) to 3.3 ms (M>=16): a kernel switch inside MPS, not fixable by layout or chunking.
- **CPU fused kernels** `cpu_kernels.cpp` / `cpu_kernels.py` (torch cpp_extension, built on first use into
  `xplat/build/` (git-ignored, XPLAT_BUILD_DIR to move), needs a C++ compiler + ninja (`uv pip install ninja` into the
  venv; the loader puts the venv's bin on PATH) and OpenMP: on macOS `-Xpreprocessor -fopenmp` + torch's own
  `lib/libomp.dylib` (without OpenMP, at::parallel_for from the header runs on ONE thread: attention was 3.5 ms
  instead of 0.9 ms per layer). XPLAT_CPU_EXT=0 disables it. Same API as mps_kernels; `intops.kernels(dev)` picks one.
- Attention mode `mtl` renamed **`fused`** (alias kept): default on MPS and CPU whenever a kernel module is there.
  `test_mps_kernels.py` became `test_kernels.py --device mps|cpu` (CPU reference for every kernel).
- Mac CPU step: B=1 32.6 -> 18.7 ms, B=21 242 -> 87, B=64 466 -> 149 ms (6 torch threads; 18 threads: 132 ms at
  B=64). The CPU is now GEMM bound (Accelerate sgemm, ~0.35 ms for [21,1024]x[1024,4096]; numpy no faster).
- Bench mac_mps_v3 (quiet, commit 800f762, before attn v3): all 12 files identical to the first run; zip 1.6-9.4 s,
  unzip 4.4-20.5 s (first run: 3.9-21.2 s and 44.7-369.0 s): mean speedup zip 2.4x, unzip 14.1x. mac_cpu_v3 running.
- report_03 reads `_v3` (Table 8 = newest rerun vs first run), Fig. 2 has 12 steps + CPU bars; preview renders clean.
- Linux: the C++ kernels should build with gcc (`-fopenmp`); untested there (no ssh).

## 7e. GPU round 3, 2026-12-07 (Mac MPS only, user: "focus mostly on gpu"; commits 4030965 .. fbd06a0, verified)

All exact: same logits/bounds hashes (87f026f5..., fd5e02b4...) on mps and cpu, `test_int.py tests` and
`test_kernels.py` pass.
- **Prefill attention** (`attention_p`, zip): causal query chunks of 256 (each chunk only against the keys it sees);
  K/V converted once per layer; P . V as ONE fp32 GEMM P . [vh | vl] over all keys with P unsplit (exact:
  sum_s P_s <= 2^16 + Sx/2 since P_s = (e_s r + 2^27) >> 28 with sum e_s r <= 2^44, so every partial sum of
  P |v piece| (|vh|, |vl| <= 2^7) is < 2^24 for Sx < 2^17; the old 512-key blocks and P >> 8 / P & 255 split were not
  needed); Metal `q_pieces` and `pv_combine` (writes the output layout); softmax_c caches the row's scores and exp
  values in threadgroup memory (one read of the three pieces). 113 -> 48 ms per layer at B=21, T=1024.
- LM head in chunks of 1024 rows (39 -> 31 ms per 1024 rows with fp32).
- **Half GEMMs on the matrix units** (`mps_kernels.gemm_h`, SRC_T): Metal 4 tensor ops (`#include
  <MetalPerformancePrimitives/MetalPerformancePrimitives.h>`, `matmul2d`) compile through `torch.mps.compile_shader`
  (macOS 26+ SDK; build tensors in the kernel with `tensor<device half, dextents<int32_t, 2>, tensor_inline>(ptr,
  extents)`; types must be int8_t/int32_t/half/float, not char/int). Measured on the M5 Max: int8 x int8 -> int32
  64 TOPS, half x half -> float 33-62 TFLOPS depending on tiles (64x32 tile on 1 simdgroup best for large M, 2 for
  M <= 256), fp32 MPS 14 TFLOPS. Exactness: half holds integers <= 2048; |w| <= 2048 except a few input dims D per
  Linear (weights: <= 23 dims) and |X| <= 2048 except the hot dims 2, 13, 35 of t_dm-normalized activations and at
  most 3 other entries per row (||X|| <= 2^12). D columns become 4 half columns each by a sign-magnitude split
  (|64a| + |b| = |X|, so the products' absolute values still add up to sum |X_k w_k| <= 2^24); the <= 3 clamped
  entries are fixed from an int16 w^T copy (`gemm_h_fix`, 2-D grid: 64-bit division in a kernel is emulated and was
  7x slower). int8 pieces would need 4 GEMMs for 13-bit operands (no gain). `XPLAT_HALF=0` turns it off; extra memory
  ~4 bytes per weight (half wc + int16 w^T; fp32 w still kept for the other paths).
- MPS decode step (prof_fast, 256 keys): B=21 16.5 -> 13.9, B=64 23.7 -> 18.1, B=128 35.7 -> 25.3 ms (5,064 tok/s).
  Zip loghub S=1024: prefill 5.75 -> 2.36 s, logits 0.79 -> 0.23 s.
- Decode at B=64: attention is now the largest part (5.1 ms at 256 keys, 12.2 ms at 768 keys, ~460 GB/s of int16
  KV: near the memory bandwidth), then the 4 GEMMs (~3 launches each: split_x, gemm, fix).

Ideas next: fewer launches (fuse normalize into the preceding epilogue where a row fits one threadgroup; one kernel
for silu + normalize; logits GEMM + epilogue), Metal bounds kernel for zip (bounds_rows 0.7 s of 7.7), more segments
per step for small inputs is impossible without shorter S (ratio cost), CPU path still cf32 (unchanged).

## 7f. GPU round 4, 2026-12-07 (Mac MPS only; commits f8b0bc8 .. 112fad3, verified)

Same hashes, `test_kernels.py --device mps` (now with test_gemm_h, test_attention_ph) and `test_int.py tests` pass.
- f8b0bc8: the half split (HX: Xc half, clamped list, D pieces) is written by the normalize kernels
  (`normalize_row_h`, `qkv_fused_h`, `lin_u_res_norm_h`, `gu_silu_norm_h`) and the clamp fix is done in the epilogues
  (`acc_fix`), so a Linear is one GEMM launch. `IntModel._forward_half` (B*T > 1; a single row keeps MPS fp32 GEMV).
- d561916: attn_decode v4: fp32 FMA on vh/vl (exact: same bound as prefill), a simdgroup per key, short4 loads.
- 4d7922b: tile rule `_gemm_h`: tiny 8x16 if M <= 16 or (M <= 64 and N <= 1024), small 64x32/2 sg if M <= 256.
- cefe821: `attention_ph` (prefill): q, k in 8-bit sign-magnitude pieces, one K=256 half GEMM with rows
  [qh|0], [ql|qh], [0|ql] against [kh|kl] (every sum <= 256*255^2 < 2^24), `softmax_ch` writes P as half ph/pl,
  batched `gemm_hb`, `pv_combine_h`. 48 -> 34.5 ms per layer (B=21, T=1024).
- 779533c: `rc_step` Metal kernel = the whole range-decoder update per step (xfast `_unzip_mps`).
- Bench mac_mps_v5 (tag v5 at 779533c): all 12 files identical to the first runs; zip 0.7-2.8 s, unzip 2.7-12.3 s
  (v3: 1.6-9.4 / 4.4-20.5 s). prof_fast: B=64 15.6 ms (forward 13.3), B=128 22.0 ms (5,816 tok/s).
- Rejected (no gain, reverted): more threads per row in normalize kernels; attn v5 (8 lanes per key); fused
  qkv+attention decode kernel; int8 score GEMM with int32 cooperative output + softmax_ci; speculative decoding
  (simulated lockstep on loghub: 589 of 1024 steps max at best, others worse; not worth the complexity).
- Where the time goes now: B=21 step ~11 ms is mostly ~10 dependent launches per layer (~10 us bubbles each);
  B=64/128 attention + GEMMs. Ideas: fewer launches per layer, exp table in threadgroup memory for softmax_ch,
  logits from the last layer's HX directly.

## 7g. GPU round 5, 2026-12-07 (Mac MPS only; commits 556eb2f, 6266d43, verified)

Same hashes; test_kernels (11 ok) and test_int hash pass.
- 556eb2f `divp(a, b)` (a >= 0, b > 0): float quotient + exact int64 remainder corrections (tested against Python on
  400k random/edge pairs up to 2^62); isqrt drops its Newton division (float start + correction loops). Used in
  norm_params, qk_rope, qkv_fused(_h), attn_decode. Metal has no 64-bit divide: ~1-2 us per kernel saved.
- 6266d43 split-K half GEMMs (`GEMM_HS`, `_gemm_h` returns [ks, M, N]; acc_fix adds the ks partials in int64 via
  `ksp = {ks, R N}`, one extra trailing buffer in the 3 _h epilogues). Rule: N <= 1024 (o, down) and M <= 512 -> ks 8
  (4 above 160 rows); else ks 1. Timed with the weights of all 28 layers in turn (a single layer's weights stay in the
  system cache and give > DRAM bandwidth): o / down at M = 21 28 / 42 -> 10 / 15 us; qkv, gu unchanged (~340-400 GB/s).
  B=21/64/128 step (prof_fast) 11.5/15.7/21.2 -> 10.2/14.6/20.2 ms; loghub S=1024 unzip 11.8 -> 10.7 s.
- Measured limits on the M5 Max: memory read ~495 GiB/s; empty dependent kernel ~4.5 us via torch (MLX 3.2 us);
  a software grid barrier in a persistent kernel (sense-reversing, device atomics + fences; correct, no deadlock at
  20-160 threadgroups of 256) costs 3.2-5.5 us. B=21 floor: weights 1.6 + KV 2.3 (avg ctx 512) + LM head 0.6 ms.
- Rejected (measured, reverted): persistent kernel for GEMM + epilogue (o projection: 29.4 vs 29.2 us per pair: the
  launch gap is not the cost, in-kernel latency is); kernel scalars as cached 1-element tensors (slower: each bound
  buffer costs ~0.2 us, a scalar ~0.6 us); register-resident rows in the norm epilogues (lin_u alone: no gain;
  with gu (12 int64 per thread) and normalize_rows_h: +1.5 ms, likely thread-private stack); skipping V rows with
  P = 0 in attn_decode (no change on real text); denser KV layout (K, V use the full int16 range: TQ 32704,
  VLIM 32767).
- 9f42d0f two-level CDF search (`cdf_bmax` / `cdf_bsum` / `cdf_find`, NB = 64 blocks per row; the condition is
  monotone in i, so only the block where it turns false is scanned element by element; with the symbol given the
  same scan gives the bounds). Equal to the old kernel on 1,920 random rows (both modes). R=21/128: 168/643 -> 66/291
  us. NB = 128 was slower at large R.
- e00c23c / 2f69ddf / 9896a09 / 46183e2: lin_u_res_norm_h and gu_silu_norm_h keep the new row in threadgroup memory
  (8 / 24 KB; normalize_row_h is templated on the pointer's address space), qkv_fused_h reduces by simdgroup (3
  barriers instead of 15), the normalize kernels write X fp32 only for the last layer (HX want_x; hp = {K2, nD, wx}),
  split-K 4 above 64 rows. Each 1-2% at B=128, ~0 at B=21.
- 263c908 `logits_h`: split_x + gemm_h + `lin_n32_fix_bmax` (fix + lin_n + CDF block maxima in one pass; the maxima
  ride along as `lg._cdf_bmax`, cdf_search falls back to cdf_bmax without them).
- prof_fast after 263c908: B=21 9.9, B=64 13.3, B=128 18.2 ms (7,022 tok/s).
- Timing noise: ctx.py at ctx=256 and B >= 64 varies by up to 30% between runs (prefill heat?); decide on ctx=16
  numbers or alternate runs.

## 7h. Prefill (zip) round, 2026-12-07 (Mac MPS; commits b53dbc6 .. 082bdc3, verified)

Same hashes; test_kernels 11 ok (attention_ph covers chunks of 88 / 44 / 70 queries, pos0 300 / 1000, batch steps).
Zip loghub S=1024 prefill (B=21, T=1024, zprof.py): 1.77 -> 1.15 s. attention_ph per layer 40 -> 20 ms.
- softmax_ch2 -> softmax_ci2: a simdgroup per score row (4 rows per threadgroup of 128, rows <= 1024 keys cached
  on chip), 32-bit index math, divp. The old kernel (256 threads per row, ~2.5 keys per thread, 64-bit div/mod)
  was 18 of 40 ms.
- kv_pieces: V transposed through a [256][33] threadgroup tile (coalesced runs of 32 positions).
- gemm_score (SRC_T): q . k as four K = 128 piece products [qh | ql] x [kh | kl] of a 16 x 32 tile (cooperative
  tensors, same layout), combined in int64 and written as int32 (|q . k| < 2^30); tiles past every query of the
  tile are skipped (causal). q_pieces_h writes [qh | ql] only. (Before: one K = 256 GEMM of [qh|0; ql|qh; 0|ql] with
  three fp32 outputs per score.) Cooperative-tensor index: get_multidimensional_index(i)[0] = column, [1] = row.
  Kernel templates need `op.template get_destination_cooperative_tensor<...>()`, `#pragma unroll` (not `full`).
- gemm_pv: P . V as four piece products ph.vh, ph.vl, pl.vh, pl.vl of a 32 x 32 tile, combined in int64 and written
  straight to the [B, T, 8, 2, 128] output; the K extent of a tile stops at its last query (causal).
- qkv_fused_h: a simdgroup per (row, head), lane holds dims l, l+32, l+64, l+96 (both RoPE pairs in the lane), no
  barriers. Prefill qkv epilogue 0.18 -> 0.07 s; decode B=128 10.0 -> 9.75 ms (ctx 16).
- Prefill GEMMs (M = 21504) are at the matrix-unit peak (~60 TFLOPS with 64 x 32 tiles; best tile 2% better).
- Prefill split now (pfb.py, syncs around calls): attention_ph 0.50 s (score 6.9, pv 6.2, softmax 4.6, q pieces 1.8,
  kv pieces 1.5 ms per layer), GEMMs 0.34, gu_silu_norm_h 0.12, qkv 0.07, lin_u 0.07, normalize 0.04 s.
- Not done yet: write q / k / v pieces straight from qkv_fused_h in prefill (saves the int64 q round trip,
  q_pieces_h and kv_pieces: ~3 ms per layer).
- Tried, no gain: gu_silu_norm_h with h in device memory again (occupancy is not its limit).
- Cost model at B=21 ctx 256 (marginal cost of an extra copy in the real forward): GEMMs 1.4, attention 1.4,
  lin_u_res_norm_h 1.1, gu_silu_norm_h 0.8, normalize_h 0.4, qkv_fused_h 0.4 ms per step. The small kernels cost
  14-30 us each in the forward vs ~7 us standalone (cold caches after each GEMM: dependent loads go to DRAM).

## 7i. Handoff, 2026-12-07 (state after b7fe0f3; read this first to continue GPU work)

**State.** Branch xplat, Mac clone ~/ilogs-xplat/ilogs (no worktrees; ssh runs paused by the user, Mac only; user
wants GPU speed, CPU is low priority). Bench v7 (HEAD 082bdc3) committed in xplat/results/bench/mac_mps_v7: 12/12
round trips, all 60 sha entries identical to v6. Zip 0.5-1.8 s (v6 0.7-2.8), unzip 2.2-11.4 s. Report 03
re-rendered for v7 and checked with Playwright (Fig. 2 step 19, Table 8). Untracked scratch result dirs
(results/bench/mac_mps_scr*, scratch*, v2) are throwaway: do not commit. Probe scripts are now in `xplat/probes/`
(run from the repo root with `ILOGS_INT_MODEL=~/ilogs-xplat/models/ilogs-int-v1 ../venv/bin/python
xplat/probes/X.py`; some insert `xplat` into sys.path and expect cwd = repo root).

**Zip profile (LogHub S=256, 19.9k tokens, warm: 1.42 s; probes/zprof2.py, zst.py, pfb.py).** It is all GPU time
(cProfile shows it inside `.to`/`torch.tensor` waits). The Python range coder is ~0.03 s; the tokenizer file load
(`from_file`, 0.07 s per compress_many) and `torch.mps.empty_cache` (0.05 s) are small fixed costs. Per batch:
- prefill 64 x 256: 0.68 s = gemm_hx 0.27 (at the ~60 TFLOPS half peak), attention_ph 0.16, gu_silu_norm_h 0.09,
  lin_u_res_norm_h 0.06, qkv_fused_h 0.06, normalize_h 0.03. Prefill 16 x 1024: 0.89 s (attention 0.39).
- logits + bounds: ~10 us/token (0.17 s per 16k rows; LM head GEMM is at peak).
So zip is near the FLOP floor except attention and the epilogues (~0.24 s per 16k tokens).

**int8 tensor ops (probes/i8.py).** MPP matmul2d supports int8 x int8 -> int32 (also int8 x half -> float). On the
M5 Max: int8 64x32 tiles (1 or 2 simdgroups) 100 TOPS, exact in int32; half best 51 TOPS in the same probe
(~60 in the real GEMMs). Weights need ~12 bits (|w| > 127 for 30% of qkv/gu, 14% of o, 27% of head; max ~2500),
so linear layers would need 2x2 int8 pieces: no gain there. **Attention is the fit:** gemm_score and gemm_pv
already do four byte-piece products in half; with a signed low byte they can run as int8 x int8 -> int32 (exact,
no 2^24 limit), ~2x faster. Expected: score+pv ~13 ms/layer at S=1024 -> ~7, i.e. ~0.15-0.2 s off zip at S=1024.
Not started.

**Decode (unzip) at B=21, ctx 256 (prof_fast mps 21):** forward 8.4, logits 1.0, search 0.3, take 0.4 -> step
10.1 ms (2,081 tok/s). Weight bandwidth floor is ~2.5 ms (0.88 GB linear weights + 0.31 GB head in half at
~495 GB/s). The gap is the ~112 small epilogue kernels (14-30 us each, cold caches) plus attention. Unzip at S=1024
has only ~20 segments per set (B ~ 20, 1024 dependent steps), so per-step latency is what matters for unzip.

**Next steps (GPU, in order).**
1. int8 gemm_score / gemm_pv (signed byte split in q_pieces_h / kv_pieces / the P split; int32 cooperative
   destination; keep the int64 combine). Check with test_kernels (export ILOGS_INT_MODEL, expect 11 ok) and
   `test_int.py hash` (hashes must not change), then probes/ab.sh for zip time.
2. Write q/k/v pieces straight from qkv_fused_h in prefill (~3 ms/layer; see 7h).
3. Decode latency: fewer dependent kernels per layer (e.g. fold normalize_h into attn_decode with a last-arriving
   threadgroup, ~2%; fold lin_u/gu epilogue reductions into the GEMM tail). Measure with prof_fast mps 21/64/128
   and add a step to results/speed_mps_b64.json + Fig. 2 when something lands.
4. After any kernel change: rerun bench_xplat (`--tag v8`), confirm same sha as v7, re-render report 03
   (`../venv/bin/python xplat/report_03.py`, Playwright with
   PLAYWRIGHT_BROWSERS_PATH=~/ilogs-xplat/cache/ms-playwright), commit.
5. Later (needs ssh, currently paused): Linux sync via xplat-mac ref, Linux CPU results, CUDA port, cross-decode.

## 7j. GPU round 6 + Linux sync, 2026-12-08 (Linux-driven session over ssh; commits 974d321 .. 3ef6b1e)

User: "focus your improvements on mac and use minimal H100 resources". Workflow: edit in the Linux worktree, scp to
the Mac clone, test there, commit on Linux, then on the Mac `git checkout -q -- xplat && git pull -q --ff-only linux
xplat` (delete untracked copies of newly committed files first).

**Linux results.** H100 bench v7 (slurm 2663435, code ff60277, 17 min): 12/12 round trips, all 48 containers
byte-identical to mac_mps_v7 (results/bench/linux_cuda_v7). The commit field was null (git failed on the compute
node); now filled in by hand, and bench_xplat falls back to $XPLAT_COMMIT. H100 unzip is slow (30-119 s, ~0.115 ms
per token-step; the fused kernels are Metal only). Linux CPU (job 2662960) only finished loghub S=256/512 (same
sha); the job then died ("B: unbound variable", no scratch dir with >= 45 GB). The CUDA speed port is parked, per
the user.

**Mac GPU changes (all with the same logits/bounds hashes, test_int tests, test_kernels):**
1. 974d321 attn_decode_nh: decode attention + normalize in one launch (the last of the 8 hk threadgroups per row
   normalizes, using a device atomic counter with seq_cst fences; probe: 0 bad rows of 19,200). B=64 step
   13.6-14.7 -> 13.2 ms. XPLAT_ATTN_NH=0 turns it off.
2. 2724de2 int8 attention scores in prefill: signed byte split x = 256*(x>>8) + ((x&255)-128) + 128, int8 x int8
   -> int32 matmul2d, int64 combine with the row sums. attention_ph per layer 16.6 -> 14.3 ms (B=21, T=1024),
   5.26 -> 4.71 (B=64, T=256). P.V stays in half (P needs 17 bits). XPLAT_SCORE_I8=0 turns it off.
3. e88765e decode without fresh MPS allocations: every decode kernel wrapper takes ws/key (mps_kernels._e caches a
   buffer per call site/shape/dtype in IntModel._ws). A fresh output tensor costs GPU time (normalize_rows_h 5.6 us
   preallocated vs 11.2 us; probes/alloc.py). step() also takes the LM head's split straight from the last layer
   (logits_hx; no int64 round trip, no split_x). prof_fast steps: B=21 10.0 -> 9.3 ms (2,266 tok/s), B=64 13.1 ->
   12.6 (5,072), B=128 17.8 -> 17.3 (7,403). Bench (scratch, same sha): unzip loghub S=1024 10.3 -> 9.6 s,
   pairlogs S=1024 8.3 -> 7.6 s. XPLAT_WS=0 turns it off.
4. 3ef6b1e + next commit: gu_silu_norm_h / lin_u_res_norm_h templated on threads per row (256/512/1024;
   XPLAT_NT_GU, XPLAT_NT_LURN). A/B, 3 interleaved repeats: 256/256 B=21 9.3, B=64 12.6 ms; 512/512 8.7-8.8,
   12.1-12.2; 1024/1024 8.7, 12.7. Default now 512/512. Same hashes at 512 and 1024.

**Measurement pitfalls found.** 200-call kernel chains are skewed by GPU clock ramp-up (use 2,000); fresh
allocations inside a timed loop add GPU time. **The Mac's ssh shell is zsh: `set -- $c` does not word-split**, so an
A/B loop passed XPLAT_NT_GU="256 256", XPLAT_NT_LURN="", mps_kernels failed to import and everything silently fell
back to torch ops (~12x slower; first blamed on battery power, wrongly). intops now prints the import error on
stderr when MPS is available. Run A/B loops under `bash -c`.

**Per-kernel cost at B=21, ctx 512 (probes/dose.py: each kernel run 3x, cost of one extra copy per step, 28
layers):** attn_decode_nh 2.8 ms, gemm_hx 1.2, lin_u_res_norm_h 1.0, gu_silu_norm_h 0.75, qkv_fused_h 0.3 (step
~8.9 ms at ctx 512). Attention is at KV bandwidth (int16 KV, 4 KB per token per layer); the epilogues are the
target (serial per-row reductions: hence the threads-per-row variants).

**Next (Mac GPU):** the NT A/B above; then bench `--tag v8` on power (expect sha equal to v7) and Fig. 2/Table 8;
then prefill q/k/v pieces straight from qkv_fused_h (7i step 2).

## 7k. Mac speed loop with Fable critiques, 2026-12-08 (commits d77c665 .. cf39d91 + probes)

User: "Stay on an iterative loop of improving zip/unzip ... sync your implementation to be closer to [ilogs-main]
... Have Fable critique and brainstorm after each round ... focusing on the Mac". Every change below: same logits
(87f026f5) and bounds (fd5e02b4) hashes, test_int tests, test_kernels; timings are interleaved A/B (the Mac drifts
10-20% over a session).

| Commit | Change | Effect |
|---|---|---|
| d77c665 | unzip lockstep cap 128 -> 512 segments | 215 segments 6.37 -> 5.11 s |
| 5acf6e1 | acc_fix sums split-K partials in int32; prefill epilogues 256 threads/row | B=21 step 7.64 -> 7.51 ms; prefill ~3% |
| 8374074 | decode attention skips V rows with P = 0 in both q heads | LogHub S=1024 unzip 9.0 -> 8.7 s |
| cbfebe8 | decode qkv / gu GEMMs split K in 2 (KS_WIDE) | B=21 7.57 -> 7.38 ms |
| 6598f90 | prefill P.V GEMM tiles 32x64 on 2 simdgroups | P.V 5.24 -> 4.78 ms/layer (B=21 T=1024) |
| aef2021 | prefill int8 score GEMM tiles 32x32 on 2 simdgroups | score 3.88 -> 3.50; attention_ph 14.0 -> 13.2 ms/layer |
| a862584 | tests: split-K GEMM + epilogues (ks 1-8), decode V skip | 25.5M values; clamp lists compared as sets (atomic order) |
| cf39d91 | prefill softmax writes P only up to its P.V tile's key limit | softmax 3.62 -> 3.45; attention_ph 13.15 -> 12.99 |

**Tried, not kept (all exact):**
- int16 q (half the q bytes in decode/prefill attention): no gain (prefill 64x256 548-598 vs 550-725 ms, noisy;
  decode 7.36-7.46 vs 7.39-7.44 ms).
- qkv_fused_h folded into attn_decode_nh (one launch, 4 of 16 simdgroups compute q/k/v units, then a device barrier):
  same unzip sha, but B=21 7.42 -> 7.50 ms, B=64 10.91 -> 11.16 (the other 12 simdgroups idle at the barrier; one
  launch saved is ~2 us x 28).
- High-byte K prefilter for decode attention (probes/kprefilter.py): only 0.7% of keys are provably dead (e = 0) from
  kh alone vs 29-33% truly dead (both heads) on LogHub / SWE-chat; not worth a pass.
- Coder kernels (probes/coder_cost.py): cdf_search + rc_step cost < 2% of unzip at S=1024, ~5% at S=256.

**ilogs-main sync.** Its recent engine work (e6c0e57 unzip tiles of 16 attention rows, eb3ac3a zip tiles per KV
head, split-K global attention) is Triton/CUDA for its 4- or 8-KV-head QAT model; the transferable idea (read each KV
head once for all its query heads) is already how attn_decode_core works (2 q heads per KV head threadgroup).

New probes: kprefilter.py, coder_cost.py, unzip_sha.py (sha256 + time of decompress_many for A/B of decode paths).

## 7l. Round 5 + determinism audit, 2026-12-08 (commits 08f89b3 .. a56e1cc)

- 08f89b3 decode attention drops 2 of 10 barriers: exact, within noise (B=21 7.42 -> 7.39 ms).
- d78a2a0 Fable round-4 test gaps closed (asymmetric V skip + graded scores; split_k used the wrong split rule at
  M = 65 and had no clamped entries: now 1,832; XPLAT_POISON + test_attention_ph_poison, mutation-checked).
- probes/attn_bw.py: decode attention reads K+V at 493-580 GB/s (a device copy reads at ~275): at bandwidth, so a
  [B, 8, maxlen, 128] KV layout has no headroom. Decode GEMMs ~ weight bandwidth too; epilogue parameter bytes ~5 us
  per step (packing m/sh would not pay). One-token decode at B=21 is near its floor.
- Batch compaction as segments finish: active fraction 0.85-0.97, ~0.08 ms per row at B=21: ~2%, not done.
- Determinism (user request; report 03b reports/03_gpu_determinism.html, xplat/report_03_determinism.py): Fable
  audit + probes/determinism.py. Every fault (model integer +1, truncation, bit flip, leaked attn_decode_nh counter)
  decodes silently to wrong bytes: the container has no checksum of the original. Fixed in 86d3d48: counters reset
  per unzip batch, TF32 pinned / override env var and autocast refused per forward, xzip CLI unzip batch 512.
  Open (needs the user): format v2 with sha256 + length of the original, model / tokenizer hashes.
- Speculative unzip (ilogs-main's main unzip lever): probes/spec_sim.py (n-gram copy drafts from the segment's own
  prefix; lockstep rounds = slowest segment): fewer steps x1.64 / x1.74 (k = 4 / 8) LogHub S=1024, x1.44 PairLogs
  1024, x1.05-1.11 SWE-chat / enwik8, x1.01-1.25 at S=256. probes/verify_cost.py: verify through today's prefill
  path costs 2.9-3.6x a step at B=21 (forward 25 ms for 5 tokens/row vs step 8.2; logits only 1.15 ms), so it
  needs a decode-style multi-query attention (k + 1 queries per row, per-row positions: the cache has one shared
  len today) before it can pay.
- Fable round 5 (design review): speculation pays only when the batch is starved of rows; a multi-query decode
  attention would put verify at ~1.25-1.8x a step. probes/spec_sim2.py (round-level simulation, cost a + b M with
  a = 5.7, b = 0.081 ms from the B = 21 / 64 steps, i.e. an IDEAL verify kernel): best x1.33 LogHub S=1024 (k = 2,
  deadline scheduling + cross-segment drafts), x1.33 PairLogs 1024, x1.05 SWE-chat 1024, < 1 enwik8 and every S=256
  cell (B = 25-85 rows already fill the GPU). Decision: not built (1-2 weeks of kernels and a new silent-corruption
  surface for ~1.3x on 2 of 12 cells); revisit after format v2 has a checksum, and only for long, repetitive logs.

## 7m. Format v2, self-check, other machines, 2026-12-08 (commits 09769a4 .. 51acefb; report 03b Sec. 6)

- Format v2 (ILX2): sha8 of the model bytes (checked against MODEL_SHA256), tokenizer.json sha[:4], S, n tokens,
  original length + sha256[:8]; strict reader; unzip raises CorruptContainer on a mismatch. +14 B per file; the coded
  streams are byte-identical to v1 (report 03 Table 8 compares payloads). ILX1 still decodes, with a warning.
- selfcheck.py: cached known-answer check of the model path before the first zip/unzip (MPS 3.5 s, Mac CPU 7.4 s, H100
  22.7 s, Linux CPU 70 s); load_model falls back MPS half -> MPS fp32 -> torch ops -> CPU, CUDA -> CPU. Failures are
  cached too; tiers whose effective path equals a failed one are skipped.
- Verified: H100 (2664017) and Linux CPU (2664018) write containers identical to the Mac's v10 and decode the Mac's.
  TF32 unpinned on the H100 changes the logits (117b83f0) - the pinning matters.
- torch 2.5.1 + tokenizers 0.19.1 (Mac venv ../venv_old): (1) no torch.mps.compile_shader -> zip crashed; now Metal only
  if the source compiles. (2) **MPS int64 `>>` on a permuted tensor is wrong** (contiguous is fine; torch 2.15 fine):
  Cache.put's V split broke the logits. intops.selftest now tests strided views; the self-check rejects MPS and the
  CPU writes identical containers; old torch decodes new-torch containers. (3) A stale cpp_extension `build/lock` hung
  the CPU-extension rebuild forever: build dir is now per torch/python/machine and locks > 10 min are removed.
- requirements-xplat.txt: deps + verified matrix.

## 8. Next steps (in order)

1. **Re-time** zip/unzip on Mac MPS/CPU and Linux CPU after the speedup (`xzip.py` on t8k, S = 512 and 1024) and
   run `test_int.py hash/tests` + an xzip round trip on H100 (`il03-` job, ~20 min, 1 GPU).
2. **Benchmark script** `xplat/bench_xplat.py` (not written): per (machine, device), for each dataset set of
   `data/benchmarks/datasets.py` (proposed: loghub-10k, swe_chat-10k, pairlogs-10k, enwik8-10k; per AGENTS.md one
   result file per set: `xplat/results/bench/<machine>_<device>/<set>.json`, skip existing) and S in
   {256, 512, 1024}: zip time, unzip time, ratio, compressed sha256, round-trip ok; plus the gemm check result and
   the logits/bounds hashes (make gemm_exact_check.py and test_int.py hash emit JSON). Then cross-decode: unzip the
   other machines' files (copied over scp) and record ok. The report checks that compressed sha256 agree across all
   machines. Keep it small: unzip on Linux login CPU is ~0.07-0.16 s/step.
   Compare ratios to ilogs-gpu-v5 / v1 numbers in report 01 Table 1 for the same sets if they exist (read
   `data/benchmarks/results/`), noting xplat has no minify/hoist/dedup and uses shorter segments.
3. **Report `reports/03_xcompatibility.html`** in the worktree, generated by `xplat/report_03.py` that reads the
   results JSON and reruns `reports/make_index.py` (add a CARDS entry for 03 there). Follow ilogs/AGENTS.md report
   rules exactly (summary box with numbers, ul.lead, numbered sections 1 Background / 2 Experiment design /
   3 Results / 4 Analysis / 5 Next steps, numbered tables with captions, ratio not size, zip/unzip time table,
   Computational cost and Reproducibility details at the bottom, theme.css, render with Playwright
   `PLAYWRIGHT_BROWSERS_PATH=/data20/chandan.singh/cache/ms-playwright` and look at the screenshot). Content: design
   (Sec. 3 here), GEMM exactness table per backend, hash agreement table per device, ratio cost table, round-trip
   matrix, timing table, speedup history, limitations (pure-Python range coder, no preprocessing, MPS kernel count).
   Also the user's memory rules: results also go in an HTML report; compression as ratio; expandables open next to
   their arrow.
4. **Speed** (after the report): fuse elementwise int ops on MPS (custom Metal kernel via
   `torch.mps.compile_shader`, or fewer ops in normalize/silu/requant), vectorize the Python range coder (numpy or
   a small C extension built per platform; must stay integer-only), batch more segments per lockstep step.
   **Ideas from ilogs-gpu-v8 (main, commits f492595 / 9c37070 / 730dcee / e19d44d; read 2026-12-07)**: v8 =
   ilogs-lm-0.02 (14-layer pruned Qwen3) on `ilogs/engine.py` (Triton kernels, fixed tiles so rows are invariant,
   exact only on one GPU type). Its unzip step is one CUDA graph (forward + logits + CDF search + range narrowing +
   next input; `ilogs/engine_coder.py` `_graph`), no host sync per step (segments advance 1 token/step, so the host
   knows when each ends; one sync per batch), 170-3,700 segments per step, range coder on GPU (`ilogs/gpu_range.py`,
   Triton port of native/range.c), two-level CDF (block sums of 512 tokens, search blocks then cumsum inside one
   block: `fused_cdf.py`, `decode_rows_block`). H100 step ~5 ms at 680 slots (attention 59%). Plan for xplat, all
   integer so device-exact: (a) range coder state in int64 tensors, vectorized narrowing/bit reads, no per-step
   host sync (sync per chunk of steps); (b) two-level integer block CDF instead of the full 151k cumsum each step;
   (c) many more segments per step (hundreds, not 64); (d) CUDA graphs on CUDA, fewer fused int64 ops on MPS/CPU;
   (e) later: per-input vocabulary in the header (format change; v8 probe: +2-4% ratio, LM-head FLOPs /7-20).
5. Optional: add ilogs preprocessing (minify, hoist, dedup: deterministic CPU code) in front of xzip for the ratio.

## 9. Lessons / pitfalls

- numpy float pow/exp differ between Linux and Mac: test inputs and anything in the format must be integer-only.
- mlx GPU matmul is not exact under the bound; use torch MPS.
- Pass the model FILE path to IntModel (`.../model.safetensors`), not the dir ("OSError: No such device").
- Compare files only at the same segment length (a 554 vs 618 byte "mismatch" was S = 1024 vs 512).
- Fable's original output is in `/home/chandan.singh/.claude/jobs/2bfe386c/tmp/fable_xplat/` (job dirs get cleaned;
  the worktree copies are authoritative).
- Memory file: `~/.claude/projects/-data-chandan-singh/memory/ilogs-xplat.md`.
