# Overfitting critique of ilogs-gpu-v20.2 and a revised 24 h plan

Written 2026-12-13 03:30 ET by Fable (review only: files read, no GPU job run). User request: "critique your current
experiments/results and potentially revise your plan. At this point, I want to focus on not overfitting and making sure your
solution generalizes to many cases."

## Summary

- **The headline (ratio 12.59, J 21.62 per GB) is an estimate for one workload mix, not a measurement.** It is 3/4 PairLogsLong
  (6 sessions, 5.9 MB) and 1/4 enwik8, with times scaled from 64 to 128 MB runs by factors fit on enwik9 with the v18.11 / v19
  engine. v20.2 has never zipped a real 1 GB archive. On the prose part alone the same table gives J 27.2 at ratio 8.20 (16K).
- **Every set we report has been used for decisions**, and so have the sets called held-out: heldout_agent and heldout_syslog fit
  the n-gram table and picked the field transforms, the ResearchArena "blind" cohort is now a panel domain that picks checkpoints,
  and the panel itself has a pass rule. There is no untouched test set today.
- **Measured precedents put the in-sample optimism of a PairLogs-tuned knob at about 1.8% ratio** (copy hints +1.9% familiar,
  +0.05% fresh; norm gains +1.8% in sample, -0.3% out). I estimate 0.5 to 1.5% of the PairLogs ratio and 1 to 3% of J in v20.2 are
  selection optimism of the same kind. That is small next to the workload effect (J differs 35% between prose and PairLogs) and the
  estimator uncertainty (about 10% of J).
- **Most text types have never been run end to end.** The panel scores model bits at 4K segments without the mixture, copies, side
  streams or timing. Base64, minified, very repetitive, CSV and chat inputs have no result at all, and above 64 KiB there is no
  fallback when xz would be smaller.
- **Plan:** spend the next 24 h on (1) real 1 GB archives for v20.2, (2) an end-to-end panel over 11 text types against v19.10, xz
  and zstd, (3) a hidden final set built from the 67 sources no model or knob has touched plus downloads dated after the freeze,
  and only then (4) promote v21. Stop knob sweeps on Table 1 and the rate sets.

Sources read: `research/compress/ilogs_research/report_01b_plan.py` (Sec. 0, Table 0, 0b, 0d), `ilogs/report_01c.py` (overfitting and unseen-archive
sections), `research/compress/ilogs_research/versions.py` (v19.5 to v21-cand), `data/benchmarks/long_bench_table.py` (`gb_estimate`, `gb_points`),
`data/benchmarks/results/freeze/*.json`, `results/gen_panel/*.json`, `results/ngram_mix/*.json`,
`results/v15_gb/prn_gb_table_r2_*.json`, `gen_panel.py`, `gen_panel_leak.py`, `ngram_mix.py`, `ngram_mix_fit.py`, `ilogs/api.py`,
`research/compress/ilogs_research/finetune/heldout_eval.py`, the v6-13L `args.json`.

## 1. Where choices were tuned on the sets we report

Ranked by my estimate of the optimistic bias in the headline, largest first. "Measured" means a number in the repo; "est." is my
judgement from the measured precedents and should be replaced by the checks of Sec. 2.

| # | Choice | Tuned on | Evidence | Optimistic bias |
|---|---|---|---|---|
| 1 | Workload weights of Fig. 2a (3/4 PairLogs, 1/4 enwik8) and every decision made on that composite | t1_pairlogs (6 sessions, 5.9 MB), t1_enwik8 (8 MB), rate sets | Measured per part, v20 16K: enwik8 ratio 8.20, zip 10.0 min, unzip 15.2 min, J 27.2; PairLogs 14.53, 7.6, 11.0, J 20.2. Fresh ResearchArena cohorts on v19.9 range from ratio 9.0 (OpenCode) to 38.2 (Codex) | Not a leak, but the largest gap for "many cases": J +26% and ratio -35% on prose against the headline; unknown on other types |
| 2 | Archive format knobs: copy thresholds 48/128, field list (auto, lnum2, ncol, dec10), vocabulary mask thresholds (1.75M tokens, 75%), pair count 4,096, hoist 64, compact layout under 32 MiB | rate_pairlogs, t1 sets, heldout_syslog | Two knobs of this family were tested out of sample and both lost their gain: copy hints +1.9% familiar, +0.05% fresh (01c blind test); norm gains +1.8% / +3.0% in sample, -0.3% / +2.4% out. The fields were picked for PairLogs unzip -13% and syslog -51% with enwik8 flat | est. 0.3 to 1.0% ratio on PairLogs; speed gains are type-dependent (0 to -51%) |
| 3 | Model selection: window map, short KV heads, which layers to drop, heal LR, pair model, checkpoint | "Fig. 2a bits" at 4K / 8K (enwik8 + PairLogs), about 40 variants in Table 0c | Differences that decided picks were 0.1 to 0.4% (drop 7 vs 5: -0.33%; 4+7 vs 4+5: -0.13%, one seed). Blind test: v19.9 vs v18.11 +0.13% familiar, -0.06% fresh. The v19 to v20 swap won the composite by -0.25% but the panel shows v20 about +1.0% bits on enwik8, +0.8% English web, +0.5% multilingual, +0.3% other code | est. 0.2 to 0.6% ratio on Fig. 2a; the composite hid a 0.5 to 1% loss on four general-text domains |
| 4 | Default segment 16K | Fig. 2a frontier (v20 curve) | 16K over 8K: PairLogs ratio +1.9%, enwik8 +0.4%, J +0.9%. The 16K times lean on 128 MB steady rates and an upper bound for the drain. At 10 MB, 16K costs J 41.5 s against 30.2 s at 4K (measured, v20.1 sweep), and v19.4's 10 MB tiebreaker had picked 8K | est. 0 to 1% ratio on text with few long repeats; 16K is a poor default from 4 MiB to about 100 MB |
| 5 | Small J levers banked one at a time (kv_gb 42: -0.10 to -0.17 J; DOWN_F64 -0.09; v20.2 -0.32) | rate sets, 1 to 2 reps | The same control (v19.11 8K) reads J 23.06 in one job and 22.80 in another (1.1%); zip reps differ by up to 2% (8.95 vs 8.76 min). Same-job A/Bs protect the sign, not the size | est. 0.5 to 1.5% of J cumulative winner's curse |
| 6 | Estimator calibration ZIP_CAL 1.09 / UNZIP_CAL 0.93 | enwik9, three runs of v18.11 and v19 | Real Loghub GB (v19.9 8K): measured / uncalibrated 0.95 zip, 0.87 unzip, so J 24.07 measured vs 26.57 estimated (-9.4%), ratio 26.42 vs 24.29 (+8.8%); enwik9 ratio 8.91 vs 8.20 estimated (+8.6%). PairLogs (3/4 of the headline) uses prose factors; zip changed a lot since (v19.9 kernels, v20.2 pipelining) | Direction looks conservative on logs, but it is fit on one file and an old engine: about +-10% of J is unknown, more than all of v20 to v20.2 |
| 7 | Size tiers (2K to 1 MiB, 8K to 4 MiB), 64 KiB xz fallback | enwik8 and PairLogs cuts of 1, 2, 4, 10 MB, n = 2 | Held-out check passed on three inputs (J -25 to -32%, ratio +0.8 to +4.8%), but PairLogs 2 MB flipped from +1.1% in the sweep to -1.35% in the API check | est. up to 1% ratio and 10% J between 1 and 4 MiB; none at 1 GB |
| 8 | Gate and engine thresholds: gate_k 0.25, spec 7, cpu_draft 8, zip_rows 16,384, BUCKET_STEP 256 | steady rates of rate_pairlogs / rate_enwik8 | Byte-identical, so no ratio bias. Acceptance per step differs by type (Table 1d: enwik8 39 min vs OpenCode 25 min unzip on v17.6) | est. up to 1% J on the tuned sets; untested on code, JSON, CSV |
| 9 | n-gram mixture: λ table, orders 32..1, distance cuts 256 / 2,048 | λ on heldout_agent + heldout_syslog + training FineWeb with the v19 model at 4K / 8K; structure on a rate_pairlogs / enwik8 / Loghub probe | In-sample oracle on PairLogs 8K saves 2.915% of model bits, the shipped table 2.823%: gap 0.09 points. Gain by type at 8K: enwik8 +0.6%, PairLogs +2.6%, Loghub +4.4% ratio | at most 0.1% from λ. Open risks: the table is used on another model (v20, v21) at 16K, there is no per-archive off switch, and a wrong draft at order 2 costs about 0.3 bits |
| 10 | Training overlap | Loghub OpenSSH vs webserver_logs_id (1.91% of windows) | In the panel OpenSSH moves -4.6% to -6.2% against v19 / v20 while other systems move +1 to +5%, so a leaked system is worth several percent. OpenSSH is 1 of 14 systems in t1_loghub and 6.2% of the Loghub GB archive. The scan covered 4% of rcaeval, 4.5% of freellms_honeypot, 26 to 36% of three CLP sources, and only Loghub was checked | est. up to 0.4% on t1_loghub, 0.3% on the Loghub GB ratio; unscanned remainder unknown |
| 11 | Base-model pretraining | enwik8, Loghub, numpy / pandas / sympy / networkx, MongoDB samples are all public and older than Qwen3 | Not measured. Does not affect comparisons between our versions; does affect the margin over xz, zstd, cmix | unknown, possibly several percent on enwik8 and public code |
| 12 | Generalization panel as a selection set | 10 domains, 47 MB, model bits at 4K | Picks between s22500 and s30000 and gates v21 (macro, no domain over +0.3%). It contains enwik8 (Table 1), Loghub rate files, heldout_agent / syslog (already used for rows 2 and 9) and the 01c blind cohort | under 0.1% now; grows with each look. The blind cohort is spent |

What is not at risk: byte-identical engine changes (v19.6, v19.7, v19.9, v20.2) cannot change the ratio, and their same-job A/Bs
are sound for the sign of the speed change. Exactness (H100 and Mac) is independent of all of the above.

Honest classification of every set today:

- TRAIN: mix v6 sources (131 + 20 in `v6_13l/args.json`).
- DEV (used for at least one decision): Table 1 files, rate sets, t1_loghub, Loghub GB, enwik9, heldout_agent, heldout_syslog,
  fineweb_val, heldout code / code2 / json, x1_code, x2_multiling, the ResearchArena cohort, the generalization panel.
- TEST: nothing.

## 2. Held-out and fresh-data checks across text types

One harness for all rows (extend `data/benchmarks/heldout_engine.py` or `gb_archive_bench.py`; one result file per set under
`results/xtypes/<set>.json`): the public API path (`ilogs.compress_file`, bytes as given), one H100, arms v19.10, v20.2, v20.2
with `nmix` off, the v21 candidate if it exists, then `xz -9e` and `zstd -19 --long=27` on the same node. Record ratio, zip and
unzip wall time (load reported separately), the round-trip sha, and J per GB from `gb_estimate` only for sets of 64 MB or more;
below that report seconds at the set's size. Before any scoring, run the 32-token fingerprint check of `gen_panel_leak.py` against
all 151 training sources without the 1B-token cap and drop any file with more than 0.1% shared windows.

Pass criteria used below:

- **Exact:** every round trip byte-identical.
- **Guardrail (from the freeze manifest):** v20.2 loses at most 0.5% ratio against v19.10 on the type.
- **Transfer:** averaged over types with equal weight, v20.2 keeps at least half of the gain claimed on Fig. 2a (+3.5% ratio,
  -6% J against v19.10).
- **Floor:** ratio at least 1.5x xz on natural text; never below xz on adversarial inputs (rows 8 to 11).
- **Speed:** J per GB of the type at most 1.35x the headline (prose is at 1.26x today); anything above is reported as a known
  weak type.

Each row costs under 0.5 GPU-h; rows 1 to 11 together are about 3 GPU-h (four model arms, about 12 sets, each set a model load
plus one to four minutes). All rows are DEV data once run.

| # | Type | Data | Measure | Pass |
|---|---|---|---|---|
| 1 | Code | On disk: `/data20/chandan.singh/data/heldout/code2_*.txt` and `code_*.py.txt` (DEV, already scored as bits). Fresh: source files added after 2025-06 in permissive repos (CPython, Go, Kubernetes, rust-lang/rust release tarballs, about 200 MB each, keep 32 MB by a seeded draw over languages incl. Rust, Kotlin, SQL, shell, which the panel lacks) | ratio, seconds, J estimate at 32 MB | exact; guardrail; at least 1.5x xz (on-disk xz reference: Go 4.35, numpy 5.79) |
| 2 | JSON | On disk: MongoDB collections not in the panel (`sample_guides.planets`, `sample_mflix.sessions`, `sample_mflix.users`). Fresh: one GH Archive hour dated after the freeze (gharchive.org, about 100 MB gz, keep 64 MB); also the same file pretty-printed with `jq .` | ratio, J; pretty vs compact | exact; guardrail; at least 1.5x xz (panel JSON xz about 4.9); pretty-printed ratio at least the compact ratio |
| 3 | CSV / TSV | Download: USGS earthquake feed `all_month.csv` (public domain, 2 MB, fresh by date), NOAA GHCN-Daily `by_year/2026.csv.gz` first 64 MB (public domain, numeric), Wikimedia hourly pageviews (CC0, space-separated, about 50 MB gz), Tatoeba sentences TSV (CC-BY) | ratio, J; note numeric columns | exact; guardrail; at least 1.2x xz on numeric tables, 1.5x on text tables. Numeric CSV is where I expect the first failure |
| 4 | Non-English | On disk: `h100eval/x2_multiling` (DEV). Fresh: Wikinews articles created after 2025-06 in ja, zh, ar, ru, hi, de, ko (dumps.wikimedia.org, CC-BY, about 20 MB per language, keep 4 MB each) | ratio per script, J | exact; guardrail; at least 1.5x xz per script (on-disk xz 3.14); no script worse than xz |
| 5 | Logs from unseen systems | On disk, never trained and in no held-out set: `zeek_iscx2017` (1.9 GB network logs), `proxy_http_traces` (441 MB), the rest of `clp_hadoop_part1` (535 MB). Download: Loghub Android and Windows (Zenodo, not among the 14 systems used) | ratio, J at 64 MB; one real 1 GB archive of zeek + proxy + Android + Windows | exact; guardrail; at least 1.2x xz (xz is strong on logs: Zookeeper GB tail 43x); measured GB J within 10% of the estimate |
| 6 | Markdown / docs | Download: python/peps (public domain), kubernetes/website `content/en` (CC-BY-4.0), rust-lang/book (MIT / Apache-2.0); keep 32 MB, prefer files changed after 2025-06 | ratio, J | exact; guardrail; at least 1.5x xz |
| 7 | Chat transcripts | Human chat: Ubuntu IRC logs for 2026-12 (irclogs.ubuntu.com, public domain, fresh by date, about 30 MB). LLM chat: OpenAssistant oasst2 (Apache-2.0, 64 MB of the JSONL). Agent chat from unseen sources on disk: `nebius_openhands` (8.5 GB), `openhands_evals` (4.6 GB), `swarmworld_repl` (5.9 GB), `amongus_x` (18.6 GB) | ratio, J; one real 1 GB agent archive of whole sessions from these four | exact; guardrail; at least 1.5x xz; the 1 GB agent archive gives the first real calibration for the 3/4 of the headline that has none |
| 8 | Binary-ish / base64 | Synthetic, seeded: (a) base64 of 16 MB of random bytes, (b) hex dump of the same, (c) base64 of a PNG and of a zip, (d) a 32 MB agent session with embedded base64 screenshots (build from row 7 plus (c)), (e) the Mozilla CA bundle (PEM) | ratio against the entropy bound (1.333 for (a), 2.0 for (b)), unzip seconds | exact; ratio at least 0.98x xz on every input and at least 1.30 on (a); J at most 2x the headline; (d) within 3% of coding its text and its blobs separately |
| 9 | Very repetitive | Synthetic: a 100 KB real log block repeated to 64 MB; one line repeated to 16 MB; a template log where only a counter and a timestamp change (64 MB) | ratio vs xz and zstd --long (both reach hundreds to thousands) | exact; archive at most 1.1x the xz bytes. Above 64 KiB there is no xz fallback today, so a miss here needs one |
| 10 | Minified | Download: minified JS / CSS bundles from cdnjs (react, three.js, bootstrap; MIT), 16 MB; plus one 16 MB JSON on a single line (no newline at all) | ratio, J, peak memory | exact; at least 1.5x xz; J at most 1.5x the prose J; the single-line file must not change the frame or field logic into a slow path |
| 11 | Very short and tier edges | 200 files cut from rows 1 to 7 at 0, 1, 10, 100 B, 1, 10 KB, 64 KiB +-1, 1 MiB +-1, 4 MiB +-1, 32 MiB +-1; also CRLF text, a file with 1% invalid UTF-8, a file with no trailing newline | archive bytes vs xz, warm and cold seconds | exact; never more than xz + 16 bytes under 64 KiB; across each tier edge ratio changes by under 2% and J does not rise by more than 20% |

Two more checks that reuse the same runs:

- **Mixture on / off by type** (the `nmix` off arm): pass if no type loses more than 0.2% ratio with the mixture on. If one does,
  add a per-archive off switch (table id 0 means plain) chosen by a rule fixed before the final set is opened.
- **Segment default by type**: 8K vs 16K on rows 1 to 7 at 32 to 64 MB and on the real GB archives. Keep 16K as the default only if
  it wins J at equal ratio on the type-balanced mean, not only on PairLogs.

## 3. Frozen final eval protocol

**Three tiers, written down.** TRAIN, DEV and FINAL as classified at the end of Sec. 1. Every set scored in Sec. 2 becomes DEV.
FINAL is never used to choose anything.

**How FINAL v1 is built** (one script, `data/benchmarks/final_eval_build.py`, run once by a session that does no tuning; CPU only):

1. On-disk part: a seeded draw over the 67 tokenizer-only sources that are in no training mix and no held-out set (for example
   `logitraj`, `denovoswe`, `sera_lite`, `nebius_sweagent`, `evolvebench`, `minicpm_harness`, `openrsi_logs`, `deepswe_failed`),
   whole sessions only, grouped by source. Sources named in Sec. 2 rows 5 and 7 are excluded so DEV and FINAL share no source.
   Half of the 67 stay in a reserve for FINAL v2.
2. Dated part: downloads whose content was created after the freeze date (GH Archive hours, IRC logs, USGS feed, Wikinews
   articles, pageviews, new commits of the code and docs repos). Content dated after the freeze cannot have been trained on, tuned
   on, or seen by the base model, and it can be drawn again at any time, so the final set is renewable.
3. Synthetic part: the adversarial generators of rows 8 to 11 with a new seed.
4. Three real 1 GB archives of unique whole files (agent logs, system logs, mixed general text and code), never padded by repeats.
5. Size: about 32 MB per type for 11 types plus the three GB archives. One version costs about 2.5 GPU-h, a paired reference run
   doubles it.
6. Audit before any scoring: sha and uncapped 32-token fingerprints against all training sources and all DEV sets; drop files over
   0.1% shared windows; record what was dropped.
7. Committed: `results/final_eval/manifest_v1.json` with per-file sha256, bytes, type and source labels and the sha of the ordered
   manifest. The texts live under `/data20/chandan.singh/data/final_eval_v1/` and are not read, sampled, tokenized or profiled by
   any tuning session. No per-file or per-segment output is written, only per-type and per-archive totals.

**When it is looked at.**

- Only for a named release candidate with a committed freeze manifest (`freeze_manifest.py`: commit, model and pair hashes, engine
  defaults, tier table, mixture table) made before the run. The harness refuses a dirty tree or a missing manifest.
- Always paired with the current default in the same job, two reps in alternating order, times measured on the real archives.
- Every look appends one line to `results/final_eval/ledger.jsonl` (date, commit, versions, who asked, result file) and the ledger
  is shown in the report.
- Budget: one look per release candidate, at most five looks for v1. After five looks, or after any look that changed a design
  choice, v1 is retired to DEV and v2 is drawn from the reserve and from newer dated content.

**How it is used.**

- Promotion is decided on DEV. FINAL only confirms: exact everywhere, the guardrail per type, and the transfer rule of Sec. 2.
- If a candidate fails on FINAL it is not shipped. The fix is developed on DEV and confirmed on v2, never on v1 again.
- Reports quote FINAL next to Fig. 2a: a type-balanced mean with a bootstrap interval over sources, the worst type, and measured
  GB times. Fig. 2a stays for continuity and is labelled as a development benchmark.
- Checkpoints are chosen by a rule fixed in advance (the last step of the schedule unless the panel macro is worse by more than
  0.2%), not by the best of several looks.

## 4. Revised plan for the next 24 h

Ranked. GPU costs are one-GPU hours; every benchmark point comes from one H100.

| # | Work | Cost | Decision it feeds |
|---|---|---|---|
| 1 | Real 1 GB archives with v20.2 and a v19.10 control in the same job: enwik9 and Loghub GB at 16K and 8K, two reps | about 3 GPU-h | Replaces ZIP_CAL / UNZIP_CAL with per-type measured factors for the current engine; the headline becomes a measurement; settles 16K vs 8K on real archives |
| 2 | Build the type panel of Sec. 2 (downloads, seeded cuts, uncapped fingerprint audit) and FINAL v1 of Sec. 3, including a real 1 GB agent archive and a real 1 GB unseen-system log archive | CPU, about 4 h, under 3 GB downloaded | Everything below |
| 3 | Run Sec. 2 rows 1 to 11 with arms v19.10, v20.2, v20.2 without mixture, xz, zstd | about 3 GPU-h | Which types fail the floor or the guardrail; mixture off switch; segment default; whether tiers are needed between 4 and 32 MiB |
| 4 | Fix what row 3 breaks, general rules only. My guesses in order: an xz (or stored) fallback per frame above 64 KiB when a quick xz pass beats the archive (rows 8, 9); a per-archive mixture switch; a tier or a segment rule for 4 to 100 MB | engineering, under 1 GPU-h of A/B | v20.3, bytes unchanged at 1 GB on Fig. 2a |
| 5 | v21 = v20.2 + v6-13L: finish the pending engine bench, add the v21 arm to row 3, then one FINAL look paired with v20.2 | about 1 GPU-h + 5 GPU-h for the look | Promote only if DEV passes and FINAL confirms. v21 is still +0.87% bits on enwik8 against v19, so state that next to the macro gain |
| 6 | Finish the leak audit: uncapped scan of the six partly scanned system-log sources, and the same check for agent, code and JSON panel domains | CPU, about 2 h | Whether more panel sources move to SEEN |
| 7 | Speed work that stays: byte-identical levers only, each with a same-job A/B of at least three alternating reps and a gain of 2% J or more; the Mac kernel queue as planned | as planned | Bank as v20.x only above the 2% bar; bundle smaller ones |

Stop doing:

- Knob sweeps on Table 1 files and rate sets (kv_gb, gate_k, copy thresholds, tier edges, segment defaults, mixture buckets). Each
  new sweep runs on the type panel with a type-balanced mean.
- Picking models or checkpoints on "Fig. 2a bits". Use the panel's macro mean with the fixed checkpoint rule, and report Fig. 2a
  after the pick.
- Banking levers under 1% J as versions (lever 5, model load overlap at -0.10 J, is below the 1.1% job-to-job spread).
- Calling the ResearchArena cohort blind, or heldout_agent / heldout_syslog held out, in report text. They are DEV.
- Quoting per-GB J without saying it is an estimate, until row 1 lands.
- New ratio-buying or speed-buying model heals judged before the type panel exists. The v6 runs already in flight finish; no new
  heal starts until row 3 says which domains need data.

What I would tell the user in one line: the speed work is sound in sign, the headline is unverified at its own size and tuned to
one workload, and one day of measurement on real archives and unseen types buys more than another 1% of J.
