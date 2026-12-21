# FINAL v1 look ledger

FINAL v1 is the frozen test set of `data/benchmarks/results/fable_overfit_critique.md` Sec. 3. Its files are listed (sha256,
bytes, type, source) in `data/benchmarks/final_manifest.json`; the texts live under `/data20/chandan.singh/data/final_eval_v1/`
and are not read, sampled, tokenized or profiled by any tuning session. Built once by `data/benchmarks/final_eval_build.py`
(CPU only; no coder was run on it). The only read after the build was the leak audit of
`data/benchmarks/type_panel/leak.py` (fingerprints against the training mixes v2-v6, DEV and the report 01 eval files; only
per-type totals and the list of dropped files are written).

Build history (before any look): the first draw (whole files, 70 files) failed the audit, 50 files over the window rule
(agent sessions copied or near-copied into training sources, synthetic files cut from them, base64 blobs made from DEV
downloads). v1 was rebuilt from 55,339 candidate whole sessions of the 16 v1 sources, each audited on its own (drop if more
than 0.5% of its sampled 32-token windows are in any training document of mixes v2-v6, uncapped, or more than 0.1% in at most 20
training documents, or more than 0.1% shared with DEV or the report 01 eval files); 49,373 sessions passed. The archive in
`gb/` holds every remaining clean session: 594 MB, not 1 GB (the clean pool of the v1 sources is that large). The
file-level audit of the rebuilt set is in `data/benchmarks/results/type_panel/leak.json` (`final`).

Rules (Sec. 3):

- A look is only for a named release candidate with a committed freeze manifest made before the run, paired with the current
  default in the same job (two reps, alternating order), and is scheduled by the coordinator (ilogs main session), not by the
  session that builds or tunes.
- Each look appends one row below: date (ET), commit, versions, who asked, result file. Only per-type and per-archive totals
  are written; no per-file or per-segment output.
- At most five looks for v1. After five looks, or after any look that changed a design choice, v1 is retired to DEV and v2 is
  drawn from the reserve sources (`reserve_sources_v2` in the manifest) and from content dated after the freeze.
- Promotion is decided on DEV; FINAL only confirms (exact everywhere, the per-type guardrail, the transfer rule).

| # | Date (ET) | Commit | Versions (candidate vs default) | Asked by | Result file | Outcome |
|---|---|---|---|---|---|---|
| 1 | 2026-12-13 08:41-09:31 EST | pre-registration 80bae6ac (tag pre-squash-2026-12-13; squashed into 5a85517a) | ilogs-gpu-v21-cand-w53b-v203 vs ilogs-gpu-v20.3 (v20.2, xz -9e context) | coordinator (ilogs main session) | data/benchmarks/results/final_v1/summary.json | **FAIL** (type-mean ratio +0.16% < +0.3%; all other criteria pass) |
| 2 | 2026-12-13 14:55-15:42 EST (pre-registered 14:50 EST) | pre-registration 76dcf114 | ilogs-gpu-v21-cand-v7s vs ilogs-gpu-v20.2 (current API default) | coordinator (ilogs main session) | data/benchmarks/results/final_v1/look2_summary.json | **PASS** (type-mean ratio +0.67% vs v20.2, worst type +0.23%; J +0.8%, worst type +5.3%) |
| 3 | 2026-12-13 16:12-17:10 EST (pre-registered 16:12 EST) | pre-registration 1b8dad10 | ilogs-gpu-v21-cand-v7l vs ilogs-gpu-v21-cand-long-window (long-window line; gb_agent skipped for budget) | coordinator (ilogs main session) | data/benchmarks/results/final_v1/look3_summary.json | **PASS** (type-mean ratio +1.25% vs the control, worst type +0.42%; J -4.8%, worst type +0.7%) |

## Look #1 pre-registration (written 2026-12-13 08:41 EST, before any job of this look was submitted)

- **Candidate:** `ilogs-gpu-v21-cand-w53b-v203` (research/compress/ilogs_research/versions.py: v20.3's rules on the mix-v6 13-layer w53b model with v20's
  attention windows). DEV bar passed (data/benchmarks/results/type_panel/README.md, v203_summary.json `w53b_bar`).
- **Asked by:** coordinator (ilogs main session). Run by a separate session that has not seen any FINAL output.
- **Arms:** the candidate; `ilogs-gpu-v20.3` (reference for every criterion); `ilogs-gpu-v20.2` (current API default, context only);
  xz -9e (context only).
- **Files:** the 66 scored files of data/benchmarks/final_manifest.json (68 listed minus `excluded_after_file_audit`), 4 types
  (agent 11, syslog 2, synthetic 52, gb_agent 1). Every one of the 68 files is hashed first and the run aborts if any sha256 or
  size differs from the manifest. No further filtering (every FINAL file was leak-audited at build time).
- **One look = two GPU jobs with opposite arm order**, code = git HEAD's `ilogs/` at submission (snapshot), one H100 each:
  - job A: `sbatch -J il01b-final-v1-A -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=200G --time=01:15:00
    --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41
    -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,LABEL=A,ARMS="ilogs-gpu-v21-cand-w53b-v203 ilogs-gpu-v20.3
    ilogs-gpu-v20.2",ZIP_ONLY=ilogs-gpu-v20.2,SKIP=ilogs-gpu-v20.2:gb_agent slurm_scripts/il01b_final_look.sh`
  - job B: same with `-J il01b-final-v1-B` and `--export=ALL,LABEL=B,ARMS="ilogs-gpu-v20.3 ilogs-gpu-v21-cand-w53b-v203"`
  - xz: CPU job `STEP=final_xz sbatch -J il01b-final-v1-xz -c 16 slurm_scripts/il01b_type_panel_cpu.sbatch`
  - runner: data/benchmarks/type_panel/final_look.py (per file: type_panel/bench.py `model_arm`, ilogs.api compress_file /
    decompress_file, warm coder, wall seconds, one rep). Writes only per-type totals to data/benchmarks/results/final_v1/A.json,
    B.json, xz.json.
- **Budget choices (1.5 H100-hour cap), fixed now:** v20.2 runs in job A only and zip only (ratio, no timing claims), and not on
  gb_agent (594 MB, about 6 min of zip). Its gb_agent ratio is taken equal to v20.3's if v20.3's probe keeps the mixture on that
  archive and v20.3 has v20.2's archive size on every other FINAL file where it keeps the mixture; otherwise it is reported as not
  measured. xz -9e runs on CPU in its own job (ratio only; its times are not compared with the GPU arms).
- **Pass criteria (all must hold; lower than DEV's bar, since gains are expected to shrink on fresh data):**
  1. Ratio: per type, the geometric mean over the type's files (input > 0 bytes) of the per-file ratio change, candidate vs
     v20.3 (= geometric mean of v20.3 archive bytes / candidate archive bytes, minus 1), averaged over jobs A and B. Mean over the
     4 types >= +0.3%, and no type below -0.5%.
  2. Exactness and determinism: every candidate and v20.3 round trip in both jobs exact (sha256 of the output equals the input),
     and every candidate and v20.3 archive has the same sha in job A and job B (each file zipped twice, on two jobs; checked per
     type by a digest of the ordered archive shas).
  3. Order-averaged J (J = 1.2 x zip + unzip seconds, per type summed over its files, in min/GB): the candidate's change vs v20.3
     in job A and in job B, averaged. Mean over the 4 types <= +5%, and no type over +15%.
  4. Leak-clean: met by construction (build-time audit); no further filtering.
- **Rerun rule:** a crash (not a bad number) allows one rerun of the identical command, noted here. No tuning, rerun or re-look
  after seeing FINAL numbers.

## Look #1 outcome (recorded 2026-12-13, after jobs 2684408 / 2684409 / 2684410 finished; no rerun)

- **FAIL.** Criterion 1 fails: the type-mean ratio change vs v20.3 is +0.16% (bar +0.3%). Per type (geometric mean over files,
  same in A and B): agent -0.22%, syslog +0.25%, synthetic -0.16%, gb_agent +0.76%; no type below -0.5% (pass).
- Criterion 2 passes: every candidate and v20.3 round trip exact in both jobs; all archive shas equal between jobs A and B.
- Criterion 3 passes: order-averaged J vs v20.3 agent +0.1%, syslog -0.2%, synthetic +0.2%, gb_agent -3.6%; type mean -0.9%.
- Criterion 4: met by construction.
- Context (not criteria): on total bytes per type the candidate is ahead on every type (+0.84%, +0.41%, +0.48%, +0.76%); the
  geometric mean is pulled down by the smaller files. v20.2 ratios equal v20.3's within 0.2%. xz -9e is ahead of every model
  arm on syslog (11.02 vs 10.23).
- Ran as pre-registered: jobs A (candidate first) and B (v20.3 first) on voyage-gpu-4, CPU xz job; 1.62 H100-hours (wall time of
  A + B with snapshot, build and loads), above the 1.5 h estimate. No crash, no rerun. Results:
  data/benchmarks/results/final_v1/ (A.json, B.json, xz.json, summary.json, README.md; final_summarize.py).
- Per the protocol nothing is tuned, rerun or looked at again on FINAL v1 because of this result.

## Look #2 pre-registration (written 2026-12-13 14:50 EST, before any job of this look was submitted)

- **Candidate:** `ilogs-gpu-v21-cand-v7s` (research/compress/ilogs_research/versions.py): `ilogs-gpu-v21-cand-final-eng-xz` (w53b + v20.3 rules, base64 side
  stream, no mixture probe at <= 1K segments, API xz pick) with the integer model swapped to v7s_lr12 (int sha256 eed7f465; the
  13-layer short-window model continued from w53b on the decontaminated mix v7, picked by the fixed selection rule). Its DEV type
  panel against `-final-eng-xz` runs in this same round; this look is run once whatever the DEV outcome, and both are reported.
- **Asked by:** coordinator (ilogs main session). Run by a session that has not seen any FINAL output of look #1 beyond the summary
  rows above (per-type totals); no FINAL file is read except by the runner.
- **Arms:** the candidate and `ilogs-gpu-v20.2` (current API default; the reference for every criterion). Both arms full (zip and
  unzip) in both jobs and on every type, gb_agent included. No v20.3 arm and no new xz run (look #1's xz.json stays the context).
- **Files:** the 66 scored files of data/benchmarks/final_manifest.json, 4 types (agent 11, syslog 2, synthetic 52, gb_agent 1),
  hashed first (abort on any sha256 or size difference), no further filtering. Same as look #1.
- **One look = two GPU jobs with opposite arm order**, code = git HEAD's `ilogs/` at submission (this commit), one H100 each:
  - job A: `sbatch -J il01b-rel-final-v1-look2-A -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=200G --time=01:30:00
    --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41
    -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,LABEL=look2_A,ARMS="ilogs-gpu-v21-cand-v7s ilogs-gpu-v20.2"
    slurm_scripts/il01b_final_look.sh`
  - job B: the same with `-J il01b-rel-final-v1-look2-B` and `--export=ALL,LABEL=look2_B,ARMS="ilogs-gpu-v20.2 ilogs-gpu-v21-cand-v7s"`
  - runner: data/benchmarks/type_panel/final_look.py, unchanged from look #1 (per-type totals only, to final_v1/look2_A.json,
    look2_B.json).
- **Pass criteria (identical to look #1, with v20.2 as the reference):**
  1. Ratio: per type, the geometric mean over the type's files (input > 0 bytes) of the per-file ratio change, candidate vs
     v20.2, averaged over jobs A and B. Mean over the 4 types >= +0.3%, and no type below -0.5%.
  2. Exactness and determinism: every candidate and v20.2 round trip in both jobs exact, and every candidate and v20.2 archive
     has the same sha in job A and job B (per-type digest of the ordered archive shas).
  3. Order-averaged J (1.2 x zip + unzip seconds, per type summed over its files, min/GB): the candidate's change vs v20.2 in
     job A and in job B, averaged. Mean over the 4 types <= +5%, and no type over +15%.
  4. Leak-clean: met by construction (build-time audit).
- **Known, fixed before the run:** the candidate is an unregistered coder, so each archive with a model frame carries its 22-byte
  name (24 header bytes) where v20.2 has a 1-byte id; this counts against the candidate on small files, as it did in look #1.
- **Information only (not criteria):** the candidate vs look #1's candidate `ilogs-gpu-v21-cand-w53b-v203`, through v20.2:
  look #1 job A has v20.2 archives (zip only) on agent, syslog and synthetic, so the per-type geometric ratio change cand vs
  w53b-v203 = (1 + geo cand vs v20.2, this look) / (1 + geo w53b-v203 vs v20.2, look #1) - 1, valid when v20.2's per-type sha
  digests match between the looks; gb_agent through v20.3 (equal to v20.2's bytes there).
- **Rerun rule:** a crash (not a bad number) allows one rerun of the identical command, noted here. No tuning, rerun or re-look
  after seeing FINAL numbers. This is the last planned look on v1 with a short-window candidate in this round.

## Look #2 run log

- 2026-12-13 14:51 EST: jobs 2687223 (A) and 2687224 (B) submitted as pre-registered. A crashed after 2 min in the runner's
  JIT warm-up of its first arm, before any FINAL file was coded: the warm-up passed the API-only archive option `xz_pick` (new in
  final-eng-xz, so absent in look #1's arms) to gb_archive (`TypeError: unexpected keyword argument 'xz_pick'`). B was cancelled
  at 2 min (it would hit the same warm-up at its second arm); it had written no output. No FINAL number was produced or seen.
- Fix (warm-up only, untimed, no effect on any measured archive or time): final_look.py's warm-up drops `api.API_OPTS` from the
  options it passes to gb_archive, as ilogs.api itself does. Checked on one GPU on synthetic warm-up text only.
- The crash rerun allowed by the rules: the identical commands, resubmitted 2026-12-13 14:54 EST.

## Look #2 outcome (recorded 2026-12-13, after jobs 2687235 / 2687236 finished; no further rerun)

- **PASS** on every pre-registered criterion (data/benchmarks/results/final_v1/look2_summary.json, look2_README.md;
  final_summarize_look2.py).
- Criterion 1: type-mean ratio change vs v20.2 +0.67% (bar +0.3%). Per type (geometric mean over files, same in A and B): agent
  +0.23%, syslog +0.92%, synthetic +0.50%, gb_agent +1.04%; no type below -0.5%.
- Criterion 2: every candidate and v20.2 round trip exact in both jobs; all archive shas equal between jobs A and B.
- Criterion 3: order-averaged J vs v20.2 agent +2.4%, syslog +3.2%, synthetic -7.6%, gb_agent +5.3%; type mean +0.8% (bar
  <= +5%, no type over +15%).
- Criterion 4: met by construction.
- Information (not criteria): vs look #1's candidate w53b-v203, through v20.2's archives of look #1 job A: agent +0.39%, syslog
  +0.24%, synthetic +0.49% (approximate: v20.2's synthetic archives differ between the looks, the API code changed in between),
  gb_agent +0.27% (through v20.3); total bytes +0.17%, +0.37%, +0.84%, +0.27%.
- Ran as pre-registered after the one crash rerun logged above: jobs A (candidate first) and B (v20.2 first) on voyage-gpu-4;
  1.54 H100-hours (plus 0.07 for the crashed first submission).

## Look #3 pre-registration (written 2026-12-13 16:25 EST, before any job of this look was submitted)

- **Candidate:** `ilogs-gpu-v21-cand-v7l` (research/compress/ilogs_research/versions.py): `ilogs-gpu-v21-cand-long-window` (the 20-layer long-window model's
  line on v20.3's rules: v18wc_long's architecture and windows, no token pairs, copies 64/192, kv_gb 48, per-archive mixture choice,
  small-archive layout) with the integer model swapped to v7l_lr6 (int sha256 c4fe32c5; v18wc_long healed on the decontaminated
  mix v7, picked by the fixed selection rule; DEV long panel 16K clean macro -1.02% bpb vs v18wc_long), plus the final-eng-xz
  archive options that apply to a model without pairs: base64 side stream, no mixture probe at <= 1K segments, API xz pick. Its
  DEV type panel against the control runs in this same round (job 2687495, already submitted); this look is run once whatever the
  DEV outcome, and both are reported.
- **Asked by:** coordinator (ilogs main session), for the long-window line of the release. Run by a session that has seen no FINAL
  output beyond the summary rows of looks #1 and #2 above (per-type totals); no FINAL file is read except by the runner.
- **Arms:** the candidate and `ilogs-gpu-v21-cand-long-window` (the current long-window version; the reference for every
  criterion). Both arms full (zip and unzip) in both jobs. No v20.2 arm and no new xz run.
- **Files:** the scored files of data/benchmarks/final_manifest.json, hashed first (abort on any sha256 or size difference), as in
  looks #1 and #2, **minus the gb_agent type** (one 594 MB archive), skipped for both arms in both jobs with the runner's SKIP
  option. Reason (budget, fixed now): the long-window model codes at about 130 min of zip + unzip per GB at 16K, so gb_agent alone
  would take about 77 min per arm per job, about 5 H100-hours for the look, over this round's 10 H100-hour budget. Scored: 3 types,
  65 files (agent 11, syslog 2, synthetic 52).
- **One look = two GPU jobs with opposite arm order**, code = git HEAD's `ilogs/` at submission (this commit), one H100 each:
  - job A: `sbatch -J il01b-rel-long-final-look3-A -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=200G --time=02:00:00
    --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41
    -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,LABEL=look3_A,ARMS="ilogs-gpu-v21-cand-v7l ilogs-gpu-v21-cand-long-window",SKIP="ilogs-gpu-v21-cand-v7l:gb_agent ilogs-gpu-v21-cand-long-window:gb_agent"
    slurm_scripts/il01b_final_look.sh`
  - job B: the same with `-J il01b-rel-long-final-look3-B`, `LABEL=look3_B` and `ARMS="ilogs-gpu-v21-cand-long-window ilogs-gpu-v21-cand-v7l"`
  - runner: data/benchmarks/type_panel/final_look.py, unchanged from look #2 (per-type totals only, to final_v1/look3_A.json,
    look3_B.json).
- **Pass criteria (as looks #1 and #2, with `ilogs-gpu-v21-cand-long-window` as the reference, over the 3 scored types):**
  1. Ratio: per type, the geometric mean over the type's files (input > 0 bytes) of the per-file ratio change, candidate vs the
     control, averaged over jobs A and B. Mean over the 3 types >= +0.3%, and no type below -0.5%.
  2. Exactness and determinism: every candidate and control round trip in both jobs exact, and every candidate and control archive
     has the same sha in job A and job B (per-type digest of the ordered archive shas).
  3. Order-averaged J (1.2 x zip + unzip seconds, per type summed over its files, min/GB): the candidate's change vs the control in
     job A and in job B, averaged. Mean over the 3 types <= +5%, and no type over +15%.
  4. Leak-clean: met by construction (build-time audit).
- **Known, fixed before the run:** both arms are unregistered coders, so each archive with a model frame carries the coder's name;
  the candidate's name (22 bytes) is 8 bytes shorter than the control's (30), a small credit to the candidate on small files. A
  name-neutral check (candidate charged 8 bytes per file) is reported as information, not a criterion.
- **Rerun rule:** a crash (not a bad number) allows one rerun of the identical command, noted here. No tuning, rerun or re-look
  after seeing FINAL numbers. This is the only planned look on v1 with the long-window candidate.

## Look #3 run log

- Correction: the pre-registration header above says "written 2026-12-13 16:25 EST"; it was in fact written and committed at about
  16:12 EST (commit 1b8dad10), and jobs 2687498 (A) and 2687499 (B) were submitted right after it, at 16:12:33 EST, exactly as
  pre-registered. No crash, no rerun.

## Look #3 outcome (recorded 2026-12-13, after jobs 2687498 / 2687499 finished; no rerun)

- **PASS** on every pre-registered criterion (data/benchmarks/results/final_v1/look3_summary.json, look3_README.md;
  data/benchmarks/type_panel/final_summarize_look3.py). 3 scored types, gb_agent skipped for both arms as pre-registered.
- Criterion 1: type-mean ratio change vs ilogs-gpu-v21-cand-long-window +1.25% (bar +0.3%). Per type (geometric mean over files,
  same in A and B): agent +1.62%, syslog +0.42%, synthetic +1.71%; no type below -0.5%.
- Criterion 2: every candidate and control round trip exact in both jobs; all archive shas equal between jobs A and B.
- Criterion 3: order-averaged J vs the control agent +0.5%, syslog +0.7%, synthetic -15.5%; type mean -4.8% (bar <= +5%, no type
  over +15%).
- Criterion 4: met by construction.
- Information (not criteria): total bytes per type +1.16%, +0.54%, +0.96%; name-neutral (8 bytes charged per candidate file) the
  same to two decimals. The n-gram mixture probe kept the mixture on no file in either arm.
- Ran as pre-registered: jobs A (candidate first) and B (control first) on voyage-gpu-48, 1.93 H100-hours.
