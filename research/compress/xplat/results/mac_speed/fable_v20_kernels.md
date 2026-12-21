# Fable consultation, 2026-12-13 (v20 Mac kernel plan; code read only, no Mac runs; estimates)

Framing: at ~1,500 rows/step (vs 490 profiled) per-row kernel work ~triples while host/encode (~4 ms) stays flat: the head
(GEMM + CDF over rows x 55-70K columns) and attention (3.9 rows per slot) move up; dispatch moves down.

Measure first on v20: step replay at a steady step (fix: pass dl so the mixed CDF is timed); IV_PROF per-layer attention;
counters (rows/step, rows per slot, rejected-draft fraction, share of columns / 64-col tiles with M - l >= 17407);
iv_hostblock / iv_encode at v20 rows (hidden syncs).

Ranked levers (exact):
1. head_cdf passes: max over t = a hm, then M; per-row threshold T* so far-below-max columns skip requant/clamp/table
   (monotone requant, hr > 0). Est. 25-40% of the CDF group. (implemented as IV_HTHR)
2. Fewer syncs/torch ops around the two head calls: one packed upload before step_rows (rt, rsl, rp, keys, rsel, dl), remap
   cols/ok in numpy after .cpu(); head2 one [S,4] upload. Est. 0.5-1.0 ms/step, zero risk.
3. Reuse head1's scan (scan[1024], M, C per row) in head2 for rows already scanned (rejected drafts). Est. 10-15% CDF.
4. Attention: K/V shared across a slot's rows: re-test IV_GRING=1 at v20; else single-pass attn_rvg (one threadgroup per
   slot run). 128-thread variant for small windows if per-layer profile is flat. Est. 0-30% attention.
5. Head GEMM epilogue fusion: int32 acc + per-tile max of a hm; head_cdf skips whole tiles <= T*. Est. 1-2 ms.
6. MLP GEMMs: int32 outputs and one K run for o (K = 2048); gemm_out int path under static norms; gate FUSEDOWN at M = 1,500;
   re-sweep MPPTN / execution_simdgroups at M = 1,500. Est. 3-6%.
7. Dead/wide stores: drop X16 twin under MPP8 (~280 MB/step), skip int64 O when A8 is written, Q as int16. Est. 0.5-1 ms.
8. Structural: GPU-side range decoder (5-8%, high risk); zip teacher pass pipelining (encode N+1 while N runs).
Threadgroup notes: norm/gu/req8 already coalesced; Hillis-Steele scan -> simd prefix (small); IV_FLUSH stays off.

Queue picked (exactness first, then): E0 v20 baseline profile; E1 HTHR (item 1); E2 head-call plumbing (item 2);
E3 IV_GRING=1 (item 4); E4 FUSEDOWN on v20 (item 6); E5 X16 drop (item 7); E6 head2 scan reuse (item 3).

## Round 2 (after the measured v20 profile, 2026-12-13)
Measured: 528 rows/step (1.4 per slot), 22.6 ms/step; de-biased shares (Fable, equal per-mark sync overhead assumed):
layer GEMMs 25%, attention 23%, head 17%, res_norm 13%, qkv_post 11%, gu_silu 8%. What paid so far: structure (FUSEDOWN
-4.3%, MPPTN 64 -6%) over arithmetic narrowing (HTHR -0.9%). Re-ranked:
1. MPP GEMM tile order, M fastest (IV_MFAST): consecutive threadgroups reuse one W slice from cache (9 row bands at 530 rows
   re-read W 9x today). 0 to -8%; exact (tile permutation).
2. Host encode 2.72 ms/step (~122 dispatches): cached per-layer call plan, R out of prm, merge embed8+norm8. -3 to -6%.
3. Attention: bandwidth floor check, then fewer barriers (18 -> ~10), uint32 final divide, put_o shortcut. -1 to -3%.
4. int32 MPP outputs + one K run for o + narrow gemm_out under static norms. -1 to -3%.
5. gate/up SiLU fused into the gu GEMM epilogue (W rows permuted); -2% to +2%, may lose.
Not worth it: res_norm in the o epilogue (row max spans 16 tiles), grouped ring attention, head scan reuse.
