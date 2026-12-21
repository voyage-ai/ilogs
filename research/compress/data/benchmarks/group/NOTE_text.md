# Group model pilot (report 01c Sec. 2.1), 2026-12-10

Template for `NOTE.md` (`data/benchmarks/group/summary.py --note` fills in the tables from the result JSONs).

**Summary.** Ten trained arms over three designs ran on 1 node each (3.4 H100 node-hours in total). None comes close to the bar. Mean bits per token on the 8K held-out GB streams range from 2.5x to 4.8x v18wd_long's. To compete with 4K segments (~1.24x speed for ~2.7% ratio) and spec gating (1.07-1.15x for 0%), mean bits would need ≤ ~1.05x at B2 or ≤ ~1.10x at B4. The best arm is far from that: MTP local at B2, 1.87x agent / 2.10x syslog after 1,000 steps (j = 1 alone 2.73x / 3.19x), against the 1.05x needed. The loss is not staleness that grows within a group. In every design the first position with any staleness already costs 2.5-4x, and later positions add little. Conclusion: with the body frozen or lightly healed and 1-2K training steps, a local decoder cannot recover per-token predictions. The group model is dropped for the unzip target.

## Setup
- **Code:** `research/compress/ilogs_research/finetune/group_model.py` (train / eval / check / headrank / headfit), `slurm_scripts/il02_group.sbatch`, this directory.
- **Body:** v18wd_long (`/data20/chandan.singh/runs/lp03_ft/v18wd_long/merged`; the briefed `v18wd_long_heal` path does not exist), 18 layers, QAT forward (`k=c8,q=r8,v=s8,x=int8,w=int8,h=int8,e=m63,a=s8`).
- **Data:** v18wd8k's data cache (`data_cache/db036cfd428eedd5.pkl`: mix v3, qwen3_zip32, CUTS logu:512:8192, T 16512, B 3), splice B (marker visible, unscored, ctx 8192, m_far 64).
- **Loss:** fused KD with target 0.5 onehot + 0.5 v18wd_long softmax on the same tokens. AdamW, lr 1e-3 on new parts, cosine, 100 warmup steps. 8 GPUs, 3 x 16,512 tokens per GPU per step (396K tokens per step).
- **Eval:** heldout_agent / heldout_syslog of `heldout_sets.json`, built as `splice_damage.py` builds them (GB parse m_far 64, m_near 192, marker B, 8K segments). Bits per non-marker token vs v18wd_long on the same tokens. The baseline reproduces v18wd_long's bpb_gb_llm exactly (0.41827 / 0.40573). PairLogs and enwik8 were not run (`--bench` exists).
- **Ratio** = group bits / v18wd_long bits (higher is worse; 1.10 means 10% more bits, i.e. a ratio of 1/1.10 of today's). Position j = position in the group, where j = 0 is the group's first position.

## Designs
1. **Pooled (the plan's design).** The body runs on one vector per group. Slot g = learned pool of the B inputs ending at position gB (per-position, per-channel weights initialised to the last input, plus a zero-init linear mix of the 256-d token embeddings). Rope position = group index; windows = window // B.
   - A 2 x 256 causal local decoder sees the body output (1024 -> 256) plus the group's true prefix.
   - Heads tried: rank r (logits = h_r (E P)^T, P from the SVD of E), and full rank (h = norm(o_g) + Up(local)).
   - Body frozen, or full-FT at lr 1e-5.
2. **Stale hidden (pivot 1).** The body runs token-level, unchanged. At unzip, the heavy update ingests the decoded group as B rows (exact token KV). Group g's state is the body's final hidden at position gB.
   - j = 0 is the body's own prediction by construction: 1.00x, checked, see the profiles.
   - j ≥ 1: h = og[j] o_g + cgain * Out(local 2 x 256), with the full tied head.
3. **MTP local (pivot 2).** As design 2, but the local is one full-width Qwen3 layer initialised from the body's top layer. Input = M [norm(o_g); norm(E x_p)] (the DeepSeek-V3 MTP depth-1 shape), causal over the group's prefix, then the body's final norm. lr 1e-4 on the copied layer, 1e-3 on M.

## Causality checks
- Float forward on 3 packed units (1,000 / 523 / 37 random tokens), perturbing 10 positions (j = 0, 1, 7, 8, 15, group and unit boundaries).
- Every earlier position and every other unit is bit-identical (max diff 0.0). Every position from the perturbed one to its group's end changes, and later groups change.
- Passes for the pooled model, with `--local-prev`, and with `--group-logits` (`check_B16*.json`).
- Design 2 is causal by construction: the frozen causal body at gB plus the same local decoder. Its j = 0 equals v18wd_long exactly on both sets.

## Head-rank probe (no grouping)
v18wd_long's own final hidden through a rank-r head (`headrank_*.json`):
- Fixed SVD projection of E: 6.0x / 10.4x (r 128), 5.0x / 9.4x (r 256), 4.0x / 8.3x (r 512).
- Learned P, S (600 steps on 1 GPU): +30.0% / +14.0% (r 128), +18.6% / +8.6% (r 256).
- So a pure rank-128/256 vocab GEMM alone exceeds the budget. The later arms use the full-rank head.

## Results: bits ratio vs v18wd_long, 8K held-out (agent | syslog)
{TABLE}

## Position-in-group profiles (last eval of each arm; ratio at j = 0 .. B-1)
{PROFILES}

## Cost model (ilogs-main's probes, 776 slots, v18wd_long int)
- **Today:** about 20.7 ms per step of 776 committed tokens (16.1 ms of GPU step, `v17_engine/group_cost_probe.json`).
- **Pooled:** heavy update 19.8 ms per group plus a local step of about 1.4 ms (rank-256 head 0.43, CDF 0.31, two 256 layers 0.16, glue about 0.5). Rank-1024 head 0.69 ms. B16 gives 2.64 ms per token (6.1x); B8 gives 3.87 ms (4.1x).
- **Stale / MTP:** the heavy update ingests B rows (`specx/verify_cost.json`: 1 row 20.0 ms, 2 rows 23.1, 4 rows 29.9, 8 rows 44.4, 16 rows 91.8) plus a local step of about 1.7-1.9 ms per token (full head):
  - B2: 13.5 ms per token (1.5x);
  - B4: 9.2 ms (2.25x);
  - B8: 7.3 ms (2.8x);
  - B16: 7.4 ms (2.8x).
  - The ceiling is zip's teacher-forced rate (~160K tok/s at 8K): ≈ 6.6 ms per token, 3.1x.
- **Local MACs per token:**
  - 2 x 256 layers: 1.70M, plus Up 256 -> 1024: 0.26M.
  - MTP 1024 layer: 17.8M (qkv 4.19M, o 2.10M, gate/up 6.29M, down 3.15M, M 2.10M).
  - Full tied head: 155.3M (98.7% of the 2 x 256 local's GEMM work, 89.7% of the MTP local's).
- **Break-even vs the alternatives:** mean bits ≤ ~1.05x at B2, ≤ ~1.10x at B4.

## Node-hours (H100 nodes; 8-GPU training on 1 node, P4; evals and probes on 1 GPU)
- Training: 3.26 node-h. The jobs were 2669829, 2669830, 2669850, 2669851, 2669876, 2669886-8 (first stale launch, wrong scale, cancelled), 2669897-9, 2669906-7 (MTP dtype crash), and 2669908-9.
- 1-GPU checks, probes and evals: about 0.12 node-h.
- Throughput: pooled about 85-100K tokens/s/GPU (teacher forward plus KD dominate); stale 190-205K; MTP about 175K.

## Conclusion
1. **Pooled body (the plan's design).** 3.3-4.8x at 1K steps, whether frozen or full-FT at lr 1e-5, with a rank-128 or a full-rank head, at B8, B16 or B32.
   - The profile is flat across j, so the body output carries little context.
   - A body that reads one pooled vector per 16 tokens has to be retrained at pretraining scale, not healed.
2. **Stale hidden (token-level body, B-row ingest).** j = 0 is exact (1.00x), but j = 1 costs 2.8x / 3.4x (B4, 2K steps), and the mean reaches 2.60x / 3.38x at B4 and 3.29x / 4.60x at B16.
   - The final hidden of the body is specialised for the next token. A 2 x 256 local reading it, plus the new token, stays near bigram quality.
3. **MTP local (one full-width layer from the body's top layer).** No better than the 2 x 256 local at B4 (2.68x / 3.51x at 1K steps against 2.67x / 3.49x for the stale arm).
   - At B2, mean 1.87x / 2.10x. The curves were still falling slowly (B2: 1.96 → 1.87 from 500 to 1,000 steps), but nowhere near the break-even of ≤ 1.05x at B2 or ≤ 1.10x at B4.
4. **Head rank.** Learned rank-128/256 heads alone cost +9% to +30% bits, so per-token heads below full rank are also out.
5. **Decision.** Stop the group model for the 25-30 min/GB unzip target. Pursue the alternatives already on the table (4K segments, spec gating). Revisiting would need a jointly trained body and local (MTP heads trained with the body from early on, as in DeepSeek-V3), at pretraining scale.
6. **Int path and engine (not pursued).** These would be needed only if a later design passes:
   - an integer local decoder (int8 GEMMs at 256 or 1024 width, static steps), and the full-rank int8 head plus fused CDF per token, as today;
   - for designs 2-3, a heavy step that ingests B rows per slot (the speculative-verify kernel path of `specx`: block-causal iattn over the B new rows, KV write for all B), then B local steps per slot with their own small KV (B keys) and no body KV traffic;
   - for design 1, pooled-input projection weights, group-unit windows (window // B) and rope at the group index in the fingerprint, with tail padding of the last group;
   - markers stay input-only rows in both paths.
