# Segment router oracle (report 01c Sec. 2.2), 2026-12-10 ET

Status: stopped at the oracle (the user's gate is at least 20% time saved at no more than 3% ratio loss; the router fails it). The predictor was skipped. The `rule`/`ranked`/`predictor` fields in oracle.json come from an unreviewed first pass (ridge fit on train_val). Do not cite them.

Setup: the 8K segments are built exactly as in splice_damage.py (marker B, gb_archive.parse 64/192). Bits come from the float QAT forward. v18wd_long reproduces damage_v18wd_long_B bpb exactly: 0.41827 agent, 0.40573 syslog. Sets: held-out agent and syslog, the first 64 MiB of rate_pairlogs and of rate_enwik8, and train_val (validation units of v18wd_long's data cache). Every segment is charged 1 flag bit.
Time model: an L-layer segment saves n * c * 0.75 * (1 - L/18), with c = (1.55 + 0.019*776 + 0.0045*776)/776 ms = 25.5 us per position. PPMd saves n * c (all GPU work, CPU in parallel). Time saved is a share of the 18-layer GPU decode time. The ratio loss is 1 - L0/(L0 + flags + extra), where L0 counts LLM bits only.

Structural cap: at 100% routing a 14-layer cheap model saves only 0.75*4/18 = 16.7%. So 20% needs a model of at most 12 layers (12L caps at 25% and needs 80% of positions routed; 10L caps at 33% and needs 60%).

Oracle time saved (%) at 1 / 3 / 5% ratio loss: agent | syslog | PairLogs | enwik8 | pooled
- v19l14_8k step 5000 (+6.4/+3.5/+7.5/+7.6% bits): 6.5/11.8/15.4 | 8.5/16.0/16.7 | 5.8/10.4/13.9 | 2.8/7.6/12.2 | 5.5/9.9/13.5
- lyr_l14a (14L, full attention, QAT; +2.6/+1.1/+3.4/+4.1%): 11.3/16.7/16.7 | 16.3/16.7/16.7 | 8.8/16.1/16.7 | 5.1/13.3/16.7 | 8.4/15.0/16.7
- heal_drop16 12L (float, no QAT; +14.5/+13.1/+13.0/+8.7%): 5.0/11.4/16.0 | 5.6/12.7/17.1 | 5.7/11.4/15.6 | 3.9/10.4/16.5 | 5.8/11.5/16.3
- PPMd order 6 per segment (CPU, about 2-3x the bits): 1.8/5.9/9.5 | 2.4/7.3/11.3 | 2.2/5.5/8.7 | 1.3/3.0/4.5 | 3.3/7.9/11.7
- untrained 10L drop of v18wd_long (+210 to +490% bits): 1.6% or less everywhere
- multi-mode (2-bit flag; lyr_l14a + 12L + PPMd): 11.1/18.3/21.6 | 16.1/21.5/24.2 | 9.7/17.3/20.8 | 4.2/13.0/19.4 | 9.0/15.5/21.0

Engine support (if revisited): segments are batched by mode, both models are resident (+1.2 GB of int weights for a 14L model, plus KV only for its own slots), two drains per archive, and the flag goes in the segment header.
Code: data/benchmarks/router/{router.py, oracle.py, score.sh}. Bits are in /data20/chandan.singh/router. Cost: 0.64 GPU-hours (12 one-GPU jobs), plus CPU for streams and PPMd.
