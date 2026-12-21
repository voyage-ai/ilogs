# Ratio prototypes on the v21.1 coder (2026-12-14, overnight)

## Question

Can cheap, exact, adaptive tricks on top of the language-model distribution raise the ratio of the released short-window
coder?

The ideas tested:
- secondary estimation;
- per-archive sharpening;
- caches;
- adaptive or conditioned n-gram mixture weights.

Every idea is integer and deterministic, so it would be exact on Linux and Mac. Every one works on any text and needs no
retraining. Released bytes are not touched.

## Method

1. `ratio_proto/dump_segs.py` runs the released API (`ilogs.api.compress`, coder ilogs-gpu-v21.1) on the release model
   files (ilogs-lm). It records every segment the coder hands to `_zip_bounds`. Those are the coded events after dedup,
   field and base64 side streams, xforms and token pairs, with markers included.
   - Six text types: code (1 MB), multilingual (1 MB), enwik8 (3 MB), PairLogs (3 MB), agent sessions (3 MB) and HDFS
     (0.3 MB).
   - The size tiers give 2K segments at 1 MiB or less and 8K up to 4 MiB.
2. `ratio_proto/score2.py` scores those segments with the integer reference model (`IntV3`). It records the exact code
   length from the integer CDF, plus float-softmax statistics at several temperatures. Marker targets are excluded.
3. `sim.py` and `sim_nmix.py` simulate the ideas offline. All adaptive state resets at every segment, as the decoder
   requires.
   - Gains are relative to the plain model's bits on those segments.
   - The model's bits are 70–100% of each archive (`lm_share`).
   - Header costs are charged.

Results: `real_segments.jsonl`. `raw_text_tokens.jsonl` holds a first pass on raw tokenized text, which is misleading;
see the last section.

## Results on the coder's real segments (% fewer bits; positive is better)

| Idea | code | multiling | enwik8 | PairLogs | agent | HDFS |
|---|---|---|---|---|---|---|
| Per-archive temperature (best of 0.85–1.2, 1-byte header) | 0.00 (T 1.0) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| APM / SSE on "token = model top-1", 33 stretch buckets x last 2 hits | −0.06 | −0.06 | −0.03 | +0.07 | +0.01 | −0.05 |
| Same, slower rate (0.005) | 0.00 | 0.00 | +0.01 | +0.08 | +0.05 | 0.00 |
| In-segment unigram cache mixed in (best weight per archive) | −0.16 | −0.11 | +0.07 | +0.08 | 0.00 | 0.00 |
| Released mixture table 1 vs plain model (reference) | −0.05 | −0.17 | +0.39 | +2.78 | +2.40 | +0.41 |
| Mixture weights refit per archive (18 values, 36-byte header) vs table 1 | +0.10 | +0.32 | +0.07 | +0.08 | +0.10 | +0.10 |
| Mixture weights split by "draft = model top-1" and "top-1 p > 0.5", refit (72 values) vs table 1 | −0.02 | +0.26 | +0.06 | +0.22 | +0.27 | −0.28 |
| Online mixture weights (per-segment gradient on log loss) vs table 1 | −0.71 | −0.77 | −1.17 | −1.06 | −1.46 | −0.39 |
| Cold start: excess bits of each segment's first 256 tokens, vs the segment's later mean | n/a (2K) | +0.48 | +0.49 | +1.40 | +1.27 | n/a |

## Reading

- **The model is calibrated on what it actually codes.**
  - The best temperature is exactly 1.0 on all six types.
  - Secondary estimation and caches land within ±0.1%, which is the noise of the simulation itself: float against exact
    differs by about 0.02%.
  - None is worth a format change.
- **The mixture's static table is hard to beat.**
  - Online adaptation loses 0.4–1.5%: an 8K segment is too short to learn 18 weights.
  - A per-archive refit wins 0.07–0.32%, but in-sample. Norm-gain tuning looked similar before it failed out of
    sample (report 01b), so it would need a held-out check first.
  - The confidence split is mixed: −0.28 to +0.27.
- **Cross-segment context is the one real headroom.**
  - The first 256 tokens of every segment cost 0.5–1.4% of all bits more than the segment's later tokens.
  - Priming a segment with the previous segment's tail is the known, previously dropped idea. It chains segments at
    unzip, so it costs speed; ilogs is speed-only since 2026-12-10.
  - A cheaper variant could give every segment a fixed, archive-level primer computed once at zip time and coded in the
    header. That keeps segments independent. The gain is bounded by roughly that 0.5–1.4%.

## Archive primer probe (cold start)

`score_primer2.py` gives every segment after the first the archive's first P coded events as a shared prefix:
`[start, primer, segment]`. The primer costs no header bytes, since segment 0 holds it already. Bits are counted over
the segment only.

Result: −0.11 / −0.27 / −0.09% at P = 256 and −0.02 / −0.34 / −0.16% at P = 1024 (enwik8 / PairLogs / agent), for 3% or 12%
extra model rows.

An earlier layout put the primer before the start row (`[primer, start, segment]`). It cost 0.5–48%, because the model
relies on its start row at position 0.

The archive's own head is not useful context for its other segments, and the model never saw such prefixes in training.
So the 0.5–1.4% cold-start headroom is out of reach without training for it.

## Why the raw-text pass was misleading

Scoring raw tokenized text instead of the coder's segments made the same ideas look like +1–3%. Examples: temperature
+2.4 to +3.5% at T 0.85, APM +1.2 to +2.2%, cache up to +2.5%.

Those gains come from timestamps, hex ids and base64 that the pipeline moves to side streams before the model sees
them. Any future ratio probe should score the coder's own segments; `dump_segs.py` does this.
