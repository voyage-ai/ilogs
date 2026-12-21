# Plan for the co-designed ilogs coder (after the hybrid heal)

Written 2026-12-08 00:50 ET by a Claude Fable agent for ilogs-finetune, with constraints from ilogs-main (engine) and ilogs-mac (xplat, ilogs-int-v1). Status: proposal, sent to ilogs-main for the engine check; nothing submitted from it. To be folded into report 02 Sec. 7.

**Recommendation.** Keep ilogs-main's numbering: v10 is the hybrid heal (ilogs-lm-0.03h on today's engine and fp8 format). The co-designed model takes the next number (v11, ilogs-lm-0.04). Its target is one checkpoint and one integer program, "ilogs-int-v2". This extends ilogs-int-v1, and both the from-scratch CUDA engine and the Metal/C++ kernels implement it, in one container (ILX2 plus preprocessing flags). The architecture stays that of the hybrid: 18 layers, 8 KV heads, 4 global layers, W=1024 with 4 sinks, full vocabulary. Three number-format changes do the reconciling: K/V as 1-byte integers on a static power-of-two grid, int8 weight rows with an integer requant (m, sh), and a two-pass integer table softmax. Integer-valued fp16/bf16 GEMMs on H100 tensor cores are exact at the 2^24 bound in every tile shape and K order tested, so the integer program can run at tensor-core speed, and the engine's "at most 32 MMA rows" rule goes away. Before any training, build the integer model from v9 with the existing xplat builder: post-training conversion of the base cost +0.004% to +0.03%. The code gap (+14.4%) is handled by the 20-layer arm and the Python continued heal, gated on a non-Python held-out set.

## 0. Measured, and not

- **Integer GEMM on H100** (job 2664020, 17 s, 1 GPU; `data/benchmarks/int_gemm_probe.py`, `data/benchmarks/results/v10_plan/int_gemm_h100.json`, commit 7928118).
  - Setup: integer operands carried in fp16 (|x| up to 2048) or bf16 (up to 256), fp32 accumulation in `tl.dot`, sum |a||w| at most 2^24.
  - Exactness: 0 mismatches against int64 in 12 cases (up to 1,048,576 outputs each), 4 tile shapes, original and permuted K order.
  - Speed at M=16,384, N=4,096, K=1,024: 294 us untuned, against 2,740 us for the fp32 cuBLAS GEMM of the xplat CUDA path and 187 us for bf16 cuBLAS.
  - `tl.dot` on int8 inputs does compile and is exact on H100 (int8 x int8 -> int32, native IMMA, with `out_dtype=tl.int32`); my probe's kernel was written for float accumulation and failed for that reason. See the correction below.
- **K/V format probe:** failed. Four 1-GPU jobs produced no number; the cause was not found, and the probe file was removed. This question is E1 below.
- **Probe cost:** about 0.14 node-hours.
- **Reused, not re-measured:**
  - From xplat: the ratio cost of ilogs-int-v1 (+0.004% enwik8, +0.029% agent JSON), the Mac step breakdown, spec_sim2 (at best 1.33x) and int8 tensor ops.
  - From ilogs-main: the H100 lever order, and 8 vs 4 KV heads.

> **Correction, 2026-12-08 (after ilogs-main's E5 measurements; `ilogs/engine/int_kernels.py`, `data/benchmarks/igemm_check.py`, `results/v11_int`).**
> The first version of this plan said `tl.dot` on int8 does not compile. That was wrong: it needs `out_dtype=tl.int32`, and then runs on the H100's integer MMA.
> - Exactness: 0 mismatches against float64 on every lm-0.03 GEMM shape at M = 1, 37, 265 and 1,024, including the all-127 worst case; 10 tile / split-K configurations agree; the requant epilogue matches xplat `intops.requant` bit for bit.
> - Speed at M = 265 in a CUDA graph, per layer: 38 us int8, 48 us the engine's exact bf16, 32 us cuBLAS bf16. LM head: 214 us against 146 us, bound by writing int32 logits, so the head and the table CDF should be fused (two-pass row max, then block sums) and logits never written.
> - Consequence for ilogs-int-v2: prefer int8 IMMA to bf16-carried integers wherever it fits: linear layers with int8 activations and weights, and q.k with int8 q and K (|sum| <= 127^2 x 128, exact in int32). P.V does not fit one IMMA with P wider than 8 bits: either 7-bit P with int8 V in one IMMA, or P as two int8 halves in two.
> - The table CDF uses K = 64 (cost under 0.0003% bits per token; `results/v11_lut`, commit e2b5042).
> - E1 therefore also measures 7-bit P and int8 GEMM inputs. The fp16/bf16-carried result of Sec. 0 stays valid as the fallback where int8 does not fit.

> **Update, 2026-12-08: strided global memory is out of the v11 target.** It was measured untrained on the hybrid (eval jobs il02-v11-stride2/4/8): s = 2 costs +12.6% on agent and +10.5% on syslog at 32K, s = 4 about +20%. No stride heal is planned. Read every "strided global memory" row below as "not used".
> **v10 held-out result** (`s2_main_h/merged`, sha 833a93a4): gap to base at 8K agent 0.1% +5.2, agent 1% +3.6, syslog +2.3, JSON +3.1, FineWeb +5.8, code +16.4, i.e. +1.2 to 1.7% over v9 per set and 2-2.5% at 32K.

> **ilogs-int-v2 formats after E1, 2026-12-08** (`research/compress/ilogs_research/finetune/intfmt.py`, table `results/v11/e1_formats.json`; v9 without training, % bits per token against a dense fp32 reference, every 5th held-out row, static power-of-two scales calibrated on validation splits; agent / syslog / code / JSON / FineWeb).
> - K: int8 of K / c with one step per layer, c[d] = max(|g_k[d]|, |g_k[d + 64]|) the k-norm gain of the RoPE pair, and q multiplied by c. +0.36 / +0.26 / +0.50 / +0.18 / +0.35. Plain int8 K with one step per layer is unusable (+480%: a few dims with |k| up to 672 set the grid).
> - q x c: int16 as two int8 halves is free (+0.36 with K / c, i.e. no added cost). One int8 half with a static step per layer costs +1.6 / +1.1 / +2.1 / +0.8 / +1.4 on its own. One int8 half with a power-of-two step per query row (token x head; the step only shifts that row's scores) costs +0.24 agent and +0.40 code over int16. Frozen: two halves in the spec; the single half with a per-row step is the E4 integer arm (`q=r8`) and replaces it if QAT closes the gap.
> - V: int8, one step per layer and channel. +0.02 / 0.00 / +0.04 / +0.02 / +0.02.
> - P: ilogs-main's cubic (`ilogs/engine/int_attn.py`, poly = (22671, 7610, 1327)): dd = (m - s) >> SH = 64 e + f, y = 32768 - ((f (C1 - ((f (C2 - ((f C3) >> 6))) >> 6))) >> 6), P = min(y >> 3, 4095) >> min(e, 31), sent to P.V as two int8 halves, output sum(P v) / sum(P). +0.04 / +0.03 / +0.06 / +0.04 / +0.02 (the 12-bit table: +0.02 / +0.01 / +0.08 / 0.00 / 0.00). Frozen; it replaces the table. 7-bit P fails (+18%).
> - GEMM inputs as int8 with one absmax / 127 scale per row: both RMSNorm outputs +0.25 / +0.09 / +0.34 / +0.12 / +0.31, the input of o +0.01, the input of down +0.25 / +0.16 / +0.19 / +0.15 / +0.19.
> - All together (K / c, q x c int16, V, cubic P, all GEMM inputs): +0.91 / +0.54 / +1.22 / +0.51 / +0.85; with the per-row int8 q: +1.18 / +0.72 / +1.59 / +0.64 / +1.10. This is over the 0.3% gate, so int-v2 needs QAT (E4). K / c and the two GEMM-input roundings carry almost all of it.
> - QAT simulator: `qwen3.set_qat("k=c8,q=r8,v=s8,x=int8,w=int8")` (tests/test_qat_int.py; the fp8 spec is unchanged). Its steps come from the absmax of the batch, and P is not simulated (the trainer's softmax is inside the attention kernel); the cubic P is added at eval time by intfmt.
> - E2 (int-v1 arithmetic on derivative checkpoints, `results/v11/xplat_builder_v2.patch` on xplat f24746b): integer v9 costs +0.03 / +0.02 / +0.03 / +0.03 / +0.03 against float on a held-out subset, integer v10 (windowed layers, rule k<=p&(k>=p-W+1|k<sinks)) +0.02 / 0.00 / +0.01 / +0.03 / +0.05; CUDA and CPU hashes agree (`results/v11/int_v9_test_vector.json`, `int_v10_test_vector.json`).

## 1. Target model

| item | choice | reason |
|---|---|---|
| layers | 18 (keep_drop10); 20 only if the 20-layer arm says code is capacity-limited | layers cost about linearly on Mac; third in H100's lever order |
| KV heads | 8, with 16 query heads and head dim 128 | 4 heads cost about 8 ratio points for 1.1-1.2x on H100. On Mac they would halve attention reads, but one checkpoint serves both |
| layout | 4 global layers (base 1, 6, 11, 21), the rest windowed | first in H100's lever order; windows cap Mac cost past 1K context |
| window, sinks | W=1024, 4 sinks, rule `k <= p and (k >= p - 1023 or k < 4)` | already in training, the engine and `tests/test_window_mask.py`; the integer model must use the identical rule |
| strided global memory | s=4 only if the evals show about 2% or less untrained | Mac prefers contiguous windows (strides coalesce worse), so it is an H100-only gain |
| vocabulary, tokenizer | full 151,936, Qwen3 tokenizer, hash in the container | truncation costs 10-15%; unzip is not head-bound |
| positions | RoPE theta 1e6 as Q1.14 tables to 32,768; every segment starts at [EOS], position 0 | xplat's table form; matches training and the engine |
| segment | up to 32,768 on H100, any shorter length on Mac | same model; training units are 512 to 32,768 |

| piece | ilogs-int-v2 | today on H100 | today in ilogs-int-v1 |
|---|---|---|---|
| weights | int8 per output row, requant `floor(acc*m/2^sh + 1/2)` | int8 rows with float scales, run as bf16 | about 13-bit integers in fp16 |
| activations into GEMMs | integer RMS-normalised, norm at most 4095 | bf16 | same as v2 |
| K, V cache | int8, static power-of-two scale per layer (K) and per layer and channel (V) | e4m3, no scale | int16 |
| q | int16 in two byte pieces, or int8 if E1 allows | bf16 | int16 pieces |
| softmax | integer max, exp table, P 16 bits in two byte pieces (two passes) | online float softmax | same as v2 |
| SiLU, norms, division | sigmoid table, integer isqrt and division | float | same as v2 |
| logits, CDF | Q.10 logits, exp_cdf table, total 2^30 | float exp then floor, total 2^30 | same as v2 |
| range coder | one 32-bit integer coder | GPU coder (`gpu_range.py`) | xcoder |

Why the three changes:
- **K/V int8, not e4m3.** e4m3 values span about 18 bits as integers, so sums of 128 products are not order-free in fp32. An int8 grid keeps every per-piece sum below 2^21: exact in any order, and one byte per value. Unzip is KV-read bound on both machines.
- **int8 weights with integer requant.** Base weights do not fit int8 (30% exceed 127), but v9 already trains int8 rows, so only the float scale must become (m, sh). On Mac this takes GEMM time from about 2.5 ms to about 1.3 ms per step.
- **Two-pass softmax.** The integer softmax needs the row maximum and sum. Pass 1 reads K and writes int32 scores and the row max; pass 2 reads V. That costs about 3% extra bytes.

## 2. Training and engine changes

**Training**
- QAT simulates the integer program, with straight-through rounding at each of these:
  - int8 rows with the scale snapped to (m, sh);
  - activation rounding at norm 4095;
  - the static int8 K/V grid (calibrated on validation splits, frozen when QAT starts);
  - the exp-table index and P rounding;
  - Q1.14 RoPE, the sigmoid table, and Q.10 logits.
- Teachers stay unquantised.
- `tests/test_qat_engine.py` compares the QAT forward with `xplat/intmodel.py` on the exported file, plus KL(integer || float) on the held-out sets.
- Keep the mask rule, [EOS] segment starts, unit lengths 512-32,768, `--one-layout` and `--balance-steps 64`.

**Engine**
- **Share from xplat:**
  - the builder, generalised to kept layers, windows and int8 rows;
  - `intmodel.py` as the hash reference;
  - `intops.py`, `intcdf.py`, `xcoder.py`, the ILX2 container and `selfcheck.py`;
  - the kernel decomposition.
- **Keep:** CUDA graphs per unzip step, segment-parallel unzip, the ring cache, and n-gram drafts with spec_adapt.
- **Drop:**
  - e4m3 and 4-bit V;
  - the 32-MMA-row rule and split-K variants with different bytes;
  - the learned draft head, vocabulary truncation and q/k dim cuts.
- Prefill equals decode by construction, so tiles can be any size and draft verification is exact.

## 3. Reconciling the GPU and Mac paths

One checkpoint (fp32 masters), one export (the integer file and its sha256) and one container. Two exports would mean files zipped on H100 that a Mac cannot open, two QAT targets, and H100 exactness that depends on Triton's MMA choice.

**Stages**
- **A, no training:** an integer v9 from the xplat builder, with int16 K/V.
- **B:** v10 ships on the fp8 engine.
- **C:** v11 with int-v2 QAT. The fp8 path is retired once the integer CUDA kernels reach its speed.

**Risks**
- Static int8 K/V may cost ratio.
- P.V needs two byte pieces on H100.
- Integer epilogues in Triton are new code.

## 4. Generalisation guard and the code gap

**Guard**
- Keep the frozen held-out sets: agent at the 0.1% rule as the gate, with 1% alongside.
- Keep the leakage flag, the position buckets and the 8K/32K segments.
- Add KL(integer || float) and the non-Python code set.
- Report integer-model bits, not float bits.

**Code**
- The 20-layer arm separates capacity from data.
- Raise the code share for the continued heal.
- Judge on non-Python code, so that a Python-only gain does not count.

## 5. Ranked experiments (P4, at most 2 nodes, each after ilogs-main's OK)

| # | experiment | cost (node-h) | decision |
|---|---|---|---|
| E1 | K/V and q format evals on v9 (static int8 K/V, int8 q, 12-bit P); fix the probe launcher first | about 0.1 | each at or under about 0.3%: no QAT needed for it |
| E2 | Integer v9 from the generalised builder; hashes on H100, Mac GPU and Mac CPU; held-out bits against float v9 | about 0.1 plus CPU | at or under 0.1%: ship as cross-device v9 |
| E3 | Queued: hybrid heal (v10), 20-layer arm, stride evals | queued | stride s=4 at or under 2%: fold into v11 |
| E4 | int-v2 QAT twin: 2,000 steps from v10, integer QAT against fp8 QAT | 2 x 0.8 | integer within 0.5% of fp8 on every set: proceed |
| E5 | Integer CUDA kernels against `intmodel` hashes; unzip step time against fp8 | about 0.1, engine work | within about 1.2x of fp8: retire fp8 |
| E6 | v11 heal from v10: mix with Python code, integer QAT in the last 25% | 3 to 4 | every set within about 3% of base except code; code judged on the non-Python set |
| E7 | Optional: 4 KV heads, a Mac-only checkpoint | 0.8 | only if two checkpoints are acceptable |

Order: E1 and E2 now; E4 when v10 lands; E5 in parallel on the engine side; E6 last.
