# Classic system-log candidates for the training mix (audit only)

Written 2026-12-08 ET by a data agent for ilogs-main. Status: audit, nothing added to `catalog.py`, `build.py` or `research/compress/ilogs_research/finetune/mix.py`, nothing trained. Numbers come from `data/agent_logs/syslog_candidates.py` (job arrays 2665967, 2665985, 2665989, 2666008; `results/syslog_candidates/<source>.json`, merged into `results/syslog_candidates.json`).

**Summary.** I audited 29 candidate sources of classic system and application logs. For the 11 already on disk or small enough to fetch, I measured Qwen3 bytes per token and the overlap with the eval sets. 8 sources are recommended, all CC-BY-4.0, CC0, MIT, Apache-2.0 or an explicit "freely redistributed" grant. Together they hold about 4 x 10^11 Qwen3 tokens, mostly Hadoop (204B), pkgforge (180B) and OpenStack (16B). A v14-size heal (4B tokens) would use only about 0.2B of that. Volume is not what the current training group lacks. It lacks plain-text system logs: its 13 sources (60B tokens) are mostly JSON microservice traces and honeypot payloads. So the proposal is to raise the syslog share from 10% to 14% and spread it over 21 sources. Each new source would then get about 27M tokens. Preprocessing would cost about 1 CPU node-hour.

- **Update (2026-12-08, [Sec. 8](#8-decision-and-build-2026-12-08-approved-by-ilogs-main)).** ilogs-main approved 6 of the 8 sources: clp_hadoop_part1 is excluded to keep the HDFS benchmark clean, and NASA / ClarkNet are excluded (user, 2026-12-09: do not use the "freely redistributed" grant). 4 of the 6 are built and tokenized (full Qwen3, `tokens/qwen3_min_tokonly`): 2.12B training tokens in all. The strict eval filter dropped 116 documents. Mix v3 sets syslog to 14% and agent to 31%. CAM-LDS and Multi-source are dropped (2026-12-09, user): Zenodo returns 403 to the whole cluster, and they are removed from `SYSLOG_TRAIN_R7` (mix v2 and v3 output unchanged).
- **Loghub, Loghub-2.0 and their Hugging Face re-uploads: excluded.** The LICENSE says "freely available for research or academic work". The Zenodo record is tagged CC-BY-4.0, but the same text restricts it, and Loghub is the source of the report 01 benchmark files.
- **Overlap.** The 32-token window fingerprints of every measured sample were compared with the report 01 eval files and the frozen `heldout_syslog` documents. Four sources had hits: beats_fixtures (OpenSSH_2k: 13; attackmate_robotdog: 26), witfoo_syslog (otrf_security: 41), pkgforge_logs (logdx_ci: 9) and security_small. All others had none. The existing strict build filter (`eval_overlap`, MIN_HITS = 1) drops such documents.
- **Two build bugs explain why sources already on disk never reached training.** `build.py` produced 0 sessions from clp_openstack and clp_mongodb, because member names like `x.log.2016-05-08-0` end in a date, which is not in `TEXT_EXT`. It also produced 0 sessions from pkgforge_logs, because py7zr 1.x has no `readall`, and some pkgforge `.xz` files are really 7z archives.

## 1. Rules and tooling (what the audit follows)

- **Licences** (`data/agent_logs/licenses.py`): `PERMISSIVE` = MIT, MIT-0, Apache-2.0, BSD-2/3, 0BSD, ISC, Unlicense, CC0, CC-BY-3.0/4.0, ODC-By, BSL-1.0, BlueOak, WTFPL, zlib, PSF, UPL, Artistic-2.0. **CC-BY-SA is not in it, so share-alike counts as not permissive and is never trained on.** Some CC-BY-SA repositories are listed in `catalog.TOKENIZER_ONLY` (for example security_small), but that list is only used for tokenizer statistics. `audit_licenses.py` reads each Hugging Face card, its licence tag and its licence files, and saves them for a manual verdict.
- **Are TOKONLY sources trained on?** Only those listed in `heldout_eval.SYSLOG_TRAIN`. The `syslog` domain is `("qwen3_min_tokonly", "SYSLOG_TRAIN")` (`prune_scan.DOMAINS`). `mix.py` puts those sources in `TOKONLY`, and `data.py` then reads them from the tokonly root (the comment there says "a tokenizer-only source cleared for training"). Every other `TOKENIZER_ONLY` source is used for tokenizer statistics only and is never trained on. A new log source must be added to either `SYSLOG_TRAIN` or `SYSLOG` (held out) before use, per the comment in `heldout_eval.py`.
- **Eval sets that must stay out of training:**
  - report 01 benchmark files (`data/benchmarks/datasets.py`): Loghub `Apache_2k`, `HDFS_2k`, `Linux_2k`, `OpenSSH_2k`, plus SWE-chat, PairLogs and enwik8;
  - `heldout_syslog` (frozen in `results/heldout_sets.json`, 43 documents): cowrie_honeypot, ctu_honey_llm, otrf_security, attackmate_robotdog, elastic_examples_logs, logdx_ci, nezha_rca, clp_postgresql, clp_hive;
  - `heldout_json` (MongoDB sample documents), and the code and FineWeb sets.

  By design, the training group has no auditd and no SSH-honeypot shell source.
- **Dedup and overlap plan for any source that is added:** (1) the strict check in `eval_overlap.py`, extended to the tokonly root for the new sources; (2) `heldout_eval`'s file-set test against the frozen held-out documents. Measured here on 32 MB samples ([Sec. 3](#3-measurements)).
- **Wikipedia guard** (`data.check_no_wikipedia`): applies to FineWeb-Edu. None of the candidates contains encyclopedic text. The raw build still runs `BENCH_CANARY`, and `audit_wikipedia.py` would be rerun only if FineWeb were rebuilt.

## 2. Ranked candidates

<a id="tab-1"></a>**Table 1.** Ranked candidates. Sizes are compressed / raw (decompressed) GB. "Tokens" are Qwen3 tokens of the raw text, estimated from measured bytes per token on a 32 MB seeded sample (`results/syslog_candidates/*.json`), or counted directly where a source is already tokenized. Overlap counts are shared sampled 32-token windows with the report 01 eval files (R01) and the frozen heldout_syslog documents (HS). "-" means not measured (not on disk).

| # | Source | Licence (evidence) | Size comp / raw | Tokens (bytes/tok) | Kind | Realism / diversity | Overlap | Rec. |
|---|---|---|---|---|---|---|---|---|
| 1 | [clp_openstack](https://zenodo.org/records/7094972) (YScope CLP) | CC-BY-4.0 (Zenodo rights field) | 2.21 / 35.4 | 15.95B (2.22) | OpenStack text logs, 24 h, 803 files | real deployment; many services | none | include |
| 2 | [pkgforge_logs](https://huggingface.co/datasets/pkgforge/build-logs) (3 repos) | MIT (card tag on all 3) | 15.7 / 316.4 | 180B (1.76) | CI package build logs (cargo, go, generic) | real builds of thousands of packages, 158k logs | HS logdx_ci 9 (CI boilerplate; logdx_ci is held out) | include |
| 3 | [clp_hadoop_part1](https://zenodo.org/records/7114847) | CC-BY-4.0 (Zenodo rights field) | 21.8 / 460.6 | 204B (2.25) | Hadoop / HDFS / YARN daemon logs, 5 nodes, 2 weeks | real cluster (HiBench); few templates, very repetitive | none in sample; same type as R01 HDFS_2k | include, capped |
| 4 | [CAM-LDS](https://zenodo.org/records/18390560) (AIT) | CC-BY-4.0 (record: "Creative Commons Attribution 4.0 International") | 7.4 / - | ~10-25B (guess) | Linux syslog, auth, Apache, cron, apt, Docker, Puppet, mail, Nextcloud, FTP; Wazuh / Suricata alerts | simulated users and attacks on real services; most varied Linux set | not measured; drop `audit.log` and AttackMate files (held-out types of attackmate_robotdog, same group) | include (needs a 7.4 GB download) |
| 5 | [Multi-source OpenStack](https://zenodo.org/records/3549604) (TU Berlin) | CC-BY-4.0 (record) | 0.65 / - | ~1-2B (guess) | OpenStack logs + traces + metrics, fault injection | real testbed | not measured | include (0.65 GB download) |
| 6 | [witfoo_syslog](https://huggingface.co/datasets/witfoo/syslog-to-artifact) | Apache-2.0 (card tag) | 0.03 / 0.34 | 0.127B (2.57) | syslog of 150+ device families (Cisco, PAN, Windows, ...) | real formats; most diverse per byte | HS otrf_security 41 (Windows event templates), others 1 | include (already tokenized) |
| 7 | [beats_fixtures](https://github.com/elastic/beats/tree/main/filebeat/module) | Apache-2.0 (LICENSE.txt: files "Outside of the x-pack folder" are Apache) | 0.02 / 0.02 | 0.010B (2.47) | test logs of 20 Filebeat modules (apache, nginx, mysql, postgresql, redis, kafka, haproxy, iis, traefik, system, ...) | real sample lines; very diverse, tiny | R01 OpenSSH_2k 13, HS attackmate 26, cowrie 1: drop module `auditd` and rely on the strict filter | include (tiny) |
| 8 | [nasa_http](https://ita.ee.lbl.gov/html/contrib/NASA-HTTP.html) | grant: "may be freely redistributed" (no SPDX id); US government server | 0.037 / 0.37 | 0.221B (1.69) | Common Log Format access logs, Jul-Aug 1995 | real; one format | none | include (confirm the grant is enough) |
| 9 | [clp_mongodb](https://zenodo.org/records/11075361) | CC-BY-4.0 (Zenodo rights field) | 1.59 / 69.6 | 26.2B (2.66) | MongoDB JSON server logs (YCSB) | real server, synthetic load; JSON like the CLP trio already in training | none (heldout_json is MongoDB documents, not logs) | maybe (low added variety) |
| 10 | [zeek_iscx2017](https://huggingface.co/datasets/Zenodo-ML/Zeek-Flows-ISCX-IDS-2017) | CC-BY-4.0 (mirror of Zenodo 21469685); the upstream CIC-IDS2017 page gives no licence ("publicly available for researchers") | 0.11 / 2.05 | 0.845B (2.20) | Zeek conn / http / dns / ssl TSV | real lab traffic; 35% duplicate documents | none | maybe (upstream terms) |
| 11 | [splunk attack_data](https://github.com/splunk/attack_data) | Apache-2.0 (GitHub licence and README) | >9 (Git LFS) / - | - | Sysmon, Windows Security, CrowdStrike per ATT&CK technique | real lab attacks; Windows-heavy | Windows / Sysmon is held-out otrf_security's type | maybe (subset of 2 GB or less) |
| 12 | [ctu_hornet65](https://zenodo.org/records/13920267) | CC-BY-4.0 (Zenodo rights field) | 0.94 / 20.6 | 8.67B (2.37) | Zeek logs of 9 SSH honeypots, 65 days | real internet traffic; Zeek only | none; the honeypot kind is held out, but these are Zeek, not shell sessions; 1 of 9 zips is corrupt | maybe |
| 13 | [clarknet_http](https://ita.ee.lbl.gov/html/contrib/ClarkNet-HTTP.html) | grant: "may be freely redistributed" | 0.042 / 0.34 | 0.209B (1.65) | CLF access logs of an ISP, 1995 | real; same format as NASA | none | maybe |
| 14 | [LANL unified host and network 2017](https://csr.lanl.gov/data/2017/) | CC0-1.0 ("has waived all copyright") | - | - | Windows host events (JSON) + netflow | real enterprise, anonymised | - | maybe: the download form asks for an email and the intended use (needs the user) |
| 15 | [LANL cyber1 2015](https://csr.lanl.gov/data/cyber1/) | CC0-1.0 | 12 / - | - | auth / process / flow / DNS CSV | real, anonymised tuples; little format variety | - | maybe (same form) |
| 16 | [Zanbil access logs](https://doi.org/10.7910/DVN/3QBYB5) (Harvard Dataverse) | CC0-1.0 (Dataverse API licence field) | 0.27 / 3.3 | - | nginx access logs of an e-commerce site, 2019 | real; client IPs not anonymised | - | maybe: the API download needs a guestbook (403), and the logs contain real IPs |
| - | security_small | mixed per repo (includes CC-BY-SA-4.0) | 0.017 / 0.07 | 0.036B (1.99) | Cowrie, CloudTrail, nginx, strace | small | HS cowrie 3; Cowrie is a held-out type | exclude as is |
| - | synthetic logs from permissive OSS ([Sec. 5](#5-synthetic-logs-from-permissive-software)) | our own output | any | any | Hadoop / Spark / ZooKeeper / Kafka / Postgres / nginx / OpenSearch / kind | real software, synthetic load | low | maybe later |
| - | small fixtures (otel-collector-contrib, lnav, fluent-bit tests) | Apache-2.0 / BSD-2-Clause | <0.003 | - | parser test logs | samples | - | negligible size |
| - | [Loghub](https://github.com/logpai/loghub) / [Zenodo 8196385](https://zenodo.org/records/8196385) | research or academic only (LICENSE: "freely available for research or academic work"); the Zenodo field says CC-BY-4.0 but the description restricts it | 6.0 / 77 | - | 16 systems | real | report 01 benchmark source | exclude |
| - | [Loghub-2.0](https://github.com/logpai/loghub-2.0) | same wording | - | - | 14 systems | real | high | exclude |
| - | Loghub re-uploads on HF (YvanCarre/Loghub_dataset "MIT", vaibhav2507/hdfs-logs and bgl-logs "Apache-2.0", honicky/hdfs-logs-encoded-blocks, ...) | re-tagged copies; the uploader cannot relicense Loghub | - | - | HDFS, BGL | real | high | exclude |
| - | Loghub upstreams: [USENIX CFDR](https://www.usenix.org/cfdr-data) (BGL, Thunderbird, Spirit, Liberty), LANL HPC (USRC) | no licence; CFDR is for "CFDR users", acknowledgement requested | - | - | HPC RAS / syslog | real | high | exclude |
| - | [AIT-LDS v1.1](https://zenodo.org/records/4264796) / [v2.0](https://zenodo.org/records/5789064) | CC-BY-NC-SA-4.0 | 6.7 / 130.6 | - | Apache, auth, syslog, audit, DNS, VPN, Suricata | realistic | - | exclude (non-commercial) |
| - | [GHALogs](https://zenodo.org/records/10154920) | CC-BY-SA-4.0 | 143 / - | - | GitHub Actions run logs | real CI | - | exclude (share-alike; also logs of third-party repos) |
| - | [elastic/integrations](https://github.com/elastic/integrations) sample logs, beats `x-pack/` | Elastic License 2.0 | - | - | hundreds of products | real samples | - | exclude |
| - | [vector](https://github.com/vectordotdev/vector) test data | MPL-2.0 (not in PERMISSIVE) | - | - | fixtures | - | - | exclude |
| - | [EVTX-ATTACK-SAMPLES](https://github.com/sbousseaden/EVTX-ATTACK-SAMPLES) / hayabusa-sample-evtx | GPL-3.0 / no licence | - | - | Windows EVTX | real | - | exclude |
| - | [vulcansiem/synthetic-syslog-1B](https://huggingface.co/datasets/vulcansiem/synthetic-syslog-1B) | MIT | 14.9 / - | - | generator-made RFC 5424 syslog | low realism, few templates | - | exclude |

<details><summary>Table 1 notes</summary>

- Zenodo's API returned 403 ("unusual traffic") from this host on 2026-12-08. Licences for the YScope records come from the round 6 audit in `catalog.R6`. The others were read on the record pages through a web fetch. I did not retry with a changed client.
- The YScope docs page lists the CLP sets (hadoop-14TB-part1, openstack-24hr, hive-24hr, mongodb, cockroachdb, elasticsearch, spark-event-logs, postgresql) without its own licence text. The Zenodo records carry CC-BY-4.0. Of these, clp_postgresql and clp_hive are held out, and elasticsearch, cockroachdb and spark-event-logs are already in `SYSLOG_TRAIN`.
- clp_hadoop_part1 was partly built in round 6 (25 documents, 201M tokens, 0.54 GB of text) because of the 8 GB `FILE_MAX` and the dated member names.
- Archive sha1s are in each `results/syslog_candidates/<source>.json`. Examples: clp_openstack `a9e0faa5...`, clp_mongodb `7f6c840e...`, NASA Jul95 `bf8322a5...`, Aug95 `cd5f5113...`, beats fixtures (hash of the 327 file hashes, commit 2e7e87c9) `c72c0b2b...`.
</details>

## 3. Measurements

<a id="tab-2"></a>**Table 2.** Inventory of the sources on disk. Members are files inside the archives (nested gzip decompressed). bytes/tok is Qwen3 on a seeded 32 MB reservoir of 256 KB member heads, or on the tokenized documents for sources already built.

<!-- measured:start -->
| Source | Files / members | Compressed GB | Raw GB | bytes/tok | Tokens (B) | Sample fingerprints | Overlap hits |
|---|---|---|---|---|---|---|---|
| clp_hadoop_part1 | 5 / 560 | 21.83 | 460.57 | 2.25 | 204.473 | 369,491 | none |
| pkgforge_logs | 29,919 / 158,145 | 15.69 | 316.44 | 1.76 | 179.932 | 437,649 | logdx_ci 9 |
| clp_mongodb | 1 / 260 | 1.59 | 69.58 | 2.66 | 26.154 | 124,424 | none |
| clp_openstack | 1 / 809 | 2.21 | 35.43 | 2.22 | 15.952 | 304,653 | none |
| ctu_hornet65 | 9 / 128,293 | 0.94 | 20.59 | 2.37 | 8.674 | 77,288 | none |
| zeek_iscx2017 | 3,239,594 docs (tokenized) | - | 2.05 | 2.20 | 0.845 | 395,273 | none |
| nasa_http | 2 / 2 | 0.04 | 0.37 | 1.69 | 0.221 | 16,699 | none |
| clarknet_http | 2 / 2 | 0.04 | 0.34 | 1.65 | 0.209 | 17,838 | none |
| witfoo_syslog | 155,304 docs (tokenized) | - | 0.34 | 2.57 | 0.127 | 247,147 | cowrie_honeypot 1, otrf_security 41, attackmate_robotdog 1, elastic_examples_logs 1 |
| security_small | 35,531 docs (tokenized) | - | 0.07 | 1.99 | 0.036 | 448,110 | code_numpy.py.txt 2, cowrie_honeypot 3, otrf_security 1, attackmate_robotdog 1 |
| beats_fixtures | 327 / 327 | 0.02 | 0.02 | 2.47 | 0.010 | 37,004 | OpenSSH_2k.log 13, cowrie_honeypot 1, attackmate_robotdog 26 |
<!-- measured:end -->

- **Bytes per token is lower than the 3.5-4 assumed in the brief.** It is 2.2-2.7 for daemon logs, 1.76 for CI build logs and 1.65-1.7 for web access logs, which are mostly IPs, dates and numbers. The minified tokenized CLP sets already in training measure 2.2-2.3. The token estimates use the measured values.
- **Overlap.** The sample check is format-independent, but it covers only 32 MB per source (for Hadoop, about 0.007% of the text). A full check at build time is required.

## 4. Proposed mix and token budget for the next heal

- Current: `syslog` = 10% of 4B tokens = 400M, water-filled over 13 sources, about 31M each. Volume available: 60B training tokens, of which 47B are in rcaeval and freellms_honeypot.
- Proposed (full Qwen3 vocabulary, `qwen3_*` roots, as directed for the next heal):
  - add the 8 recommended sources (#1-8 of [Table 1](#tab-1)) to `SYSLOG_TRAIN`;
  - raise `syslog` to 14%, taking the 4 points from `agent` (0.35 to 0.31), since the agent domain has far more data than it uses.
- Effect at 4B tokens: 560M syslog tokens over 21 sources is about 27M per source. The new sources get about 0.2B tokens (5% of the heal) and the old ones about 0.35B. beats_fixtures (10M) is used whole.
- If agent must stay at 35%, keep syslog at 10% instead: then 400M over 21 sources is 19M each, and the new sources get about 0.15B.
- **Tokenize capped samples, not whole sources.** 0.5-1B tokens per big source (1-2 GB of text) is 20-40 times what one heal uses. Hadoop needs no new tokenization (the round 6 build already has 201M tokens), unless the dated `.log.*` members are fixed and rebuilt to a cap.
- Tokens available for #1-8 with caps: openstack 1B, pkgforge 1B, hadoop 0.2-1B, CAM-LDS 1B, multisource 1B, witfoo 0.13B, beats 0.01B, NASA 0.22B, about 5B in all.

## 5. Synthetic logs from permissive software

- **What.** Run Apache-2.0 / BSD / PostgreSQL-licensed systems under test workloads on CPU nodes, without root: Hadoop + HDFS + YARN with HiBench or TeraSort, Spark, ZooKeeper and Kafka with their perf tools, PostgreSQL with pgbench at `log_min_messages=debug1` and `log_statement=all`, nginx with wrk (access and error logs), OpenSearch (Apache-2.0; not Elasticsearch, which is now under a non-permissive licence), and kind or k3s Kubernetes if a container runtime is allowed on the nodes. Add fault injection (killed nodes, full disks, network delay) to get warnings, errors and stack traces.
- **Effort.** About 2-4 days of agent time for 6-8 systems: tarball installs into `/data20`, configs, workloads, fault scripts, then rotation and collection into `raw_syslog_candidates/synthetic_*`.
- **Output.** At debug or info level, each system writes 1-10 GB per node-hour, so 10-50 GB in about 5-10 CPU node-hours.
- **Realism.** The templates and formats are the real ones, but the workloads are not, and failures happen only where we inject them. Each system has a few hundred templates, so the data is repetitive. That is close to what the CLP and Hadoop sets already give, so these would add little.
- **Licence.** Clean: the output is ours, and the software licences put no terms on its log output.
- **Recommendation.** Not now. Revisit if the held-out syslog loss shows a gap on a specific system, such as PostgreSQL (clp_postgresql is held out) or Kubernetes.

## 6. Preprocessing cost (CPU, if the recommended set is approved)

- **Fixes in `build.py`:**
  - treat members named `*.log.<date or number>` as text (clp_openstack, clp_mongodb, Hadoop);
  - read 7z with py7zr 1.x (`extractall(factory=BytesIOFactory)`, as in `syslog_candidates.members`), and sniff 7z magic in `.xz` files (pkgforge);
  - add a per-source text cap (1-2 GB);
  - drop `__MACOSX/` members.
- **Downloads:** CAM-LDS 7.4 GB and Multi-source 0.65 GB from Zenodo, once the 403 block clears.
- **Build and tokenize** (`build.py`, then `ilogs_research.finetune.prepare` into `tokens/qwen3_min_tokonly`): about 10-15 GB of text, or 5B tokens. At the round 6 pipeline rate (240.8B tokens built and tokenized in about 7.3 h on Dec 7, i.e. about 33B tokens per hour), this is about 0.2-0.3 CPU node-hours.
- **Checks:** the eval overlap scan for the new sources and the held-out file-set test take about 0.2 node-hours. Then rerun `tokonly_stats.py` for the new sources, and update `heldout_eval.SYSLOG_TRAIN` and `catalog.R7`.
- **Total:** about 0.5-1 CPU node-hour at P4, plus the downloads. This audit itself used 1.56 task-hours at 4 CPUs each (6.2 CPU-hours, about 0.04 node-hours of a 176-CPU node): 15 tasks of 1-29 min. The longest was pkgforge_logs (29 min), which decompressed 15.7 GB of 7z.

## 7. Decisions needed

1. Approve the 8 sources of [Table 1](#tab-1) (#1-8) for `SYSLOG_TRAIN`, and the 14% syslog share with agent at 31% (or keep 10%).
2. clp_hadoop_part1 is the same type as report 01's `HDFS_2k` (HDFS DataNode). No text overlaps in the sample, but training on it may lower the Loghub HDFS benchmark number by domain similarity. Should it be trained on (the brief lists Hadoop as wanted), or held out like clp_hive?
3. NASA / ClarkNet: the "freely redistributed" grant is not an SPDX licence. Is it acceptable?
4. LANL 2015 / 2017 (CC0) and Zanbil (CC0) need an email or guestbook form at download. Do you want to fill these in? I did not.
5. CAM-LDS download (7.4 GB) is within budget. It is blocked only by Zenodo's rate limit today.

## 8. Decision and build (2026-12-08, approved by ilogs-main)

- **Approved for training** (`heldout_eval.SYSLOG_TRAIN_R7`): clp_openstack, pkgforge_logs, CAM-LDS (without `audit.log` and the AttackMate files), Multi-source OpenStack, witfoo_syslog, and the beats Filebeat test logs (outside x-pack, without the auditd module).
- **Not trained on:**
  - **clp_hadoop_part1** is excluded to keep report 01's HDFS benchmark (`HDFS_2k`) clean.
  - **NASA-HTTP / ClarkNet** are excluded: the user decided on 2026-12-09 not to use the "freely redistributed" grant.
  - LANL and Zanbil: no download forms were submitted.
  - The "maybe" rows of [Table 1](#tab-1).
- **Zenodo** returned 403 to a plain client on every retry this afternoon (2026-12-08). So CAM-LDS and Multi-source OpenStack are in the list but not built yet. `mix.py` skips a listed source that has no tokens.
- **Changes to `build.py`, all opt-in per source:**
  - rotated log names (`x.log.<date>`) count as text (`ROTATED_SOURCES`);
  - py7zr 1.x is supported, and `.xz` files with 7z magic are read as 7z archives;
  - per-source caps (`SOURCE_CAP`): text bytes per source, 4 MB per archive member, and a seeded file subset;
  - `__MACOSX/` is skipped;
  - members are skipped per source (`MEMBER_SKIP`);
  - a strict eval filter runs at build time (`XF_SOURCES`, `syslog_xfilter`). It matches against every report 01 eval file (including the Loghub `Apache_2k`, `HDFS_2k`, `Linux_2k`, `OpenSSH_2k`), heldout code, heldout_json (MongoDB samples) and the 43 frozen heldout_syslog documents (`general2.syslog_eval`). A document is dropped when it has a matched hash found in at most 20 documents of its source (the `eval_overlap` rule).
- **Regression check** (job 2666098). `clp_spark_events` and `azure_sentinel_samples` were rebuilt with the new `build.py` into a scratch directory. Both are identical to the stored shards: 6,505 and 1,999 (session_id, text sha1) pairs, 0 differences (`results/syslog_build/regression.json`).
- **Tokens and filter** (full Qwen3 tokenizer, `tokens/qwen3_min_tokonly`, the usual 0.5% validation split by sha1): see [Table 3](#tab-3).

<a id="tab-3"></a>**Table 3.** Round 7 sources as built. Tokens are Qwen3 tokens of the minified text. "Dropped" counts the documents removed by the strict eval filter, with the eval target the dropped documents matched. "Kept with boilerplate hits" counts the documents whose only matches are hashes found in more than 20 documents of the source. These are kept, as in `eval_overlap.py`. Source: `results/syslog_build/<src>.json` and `tokens.json`.

| Source | Docs kept | Train tokens | Val tokens (docs) | bytes/tok | Dropped (targets) | Kept with boilerplate hits |
|---|---|---|---|---|---|---|
| clp_openstack | 711 | 983.3M | 9.2M (6) | 2.22 | 0 | 0 |
| pkgforge_logs | 2,866 | 1,007.4M | 3.7M (11) | 1.79 | 0 | 1,327 (13 hashes: cowrie_honeypot 1,308 docs, logdx_ci 178) |
| witfoo_syslog | 155,190 | 127.2M (2,928 secret-flagged docs excluded) | 0.8M (802) | 2.57 | 114 (attackmate_robotdog 57, otrf_security 36, cowrie_honeypot 12, elastic_examples_logs 9) | 7,014 (94 hashes: otrf_security 5,820, cowrie_honeypot 1,137, attackmate_robotdog 57) |
| beats_fixtures | 147 | 1.4M | 0 | 2.45 | 2 (OpenSSH_2k 1, cowrie_honeypot 1) | 0 |
| cam_lds, multisource_openstack | - | - | - | - | not built (Zenodo 403) | - |

- **Post-check on the tokens** (job 2666137, `syslog_candidates.py --post-check`). Every tokenized document was matched against the same fingerprints: 0 documents with a rare hit remain in any of the 4 sources (`results/syslog_build/<src>_tokens_check.json`).
  - The boilerplate hits in [Table 3](#tab-3) are common lines: Windows event templates for otrf_security, and shell or build lines for cowrie_honeypot.
  - Training on them may lower the held-out bits on those templates somewhat.
  - Dropping every document with any hit would cost 46% of pkgforge_logs and 4.5% of witfoo_syslog. This is a decision for ilogs-main.
- **Mix v3** (`python -m ilogs_research.finetune.mix --tokens 4e9 --version v3`; v2 output unchanged, compared byte for byte):
  - domains: agent 1,240M (31%), prose 800M (20%), code 600M (15%), structured 400M (10%), syslog 560M (14%), multilingual 400M (10%);
  - syslog is water-filled over 17 sources: edr_telemetry 28.5M (used whole), beats_fixtures 1.4M (whole), and 35.3M for each of the other 15, including clp_openstack, pkgforge_logs and witfoo_syslog;
  - once CAM-LDS and Multi-source are built, 19 sources share the 560M (about 31M each).
- **Cost:** build + tokenize job 2666098 ran 55 min with 96 CPUs on one node, about 0.55 node-hours of a 176-CPU node. That includes the regression rebuild and computing the eval fingerprints once. The post-check (job 2666137) ran 4 small tasks of under 2 min each.

<details><summary>Reproducibility</summary>

Prompt for a coding agent: "In /data/chandan.singh/misc/ilogs, audit classic system-log datasets for the ilogs training mix without changing it. Read `data/agent_logs/licenses.py` (PERMISSIVE), `catalog.py` (R6, TOKENIZER_ONLY), `research/compress/ilogs_research/finetune/heldout_eval.py` (SYSLOG, SYSLOG_TRAIN), `mix.py` and `data.py` (TOKONLY, check_no_wikipedia), and `data/benchmarks/datasets.py` (report 01 Loghub files). Download small public candidates into `/data20/chandan.singh/data/agent_logs/raw_syslog_candidates/<source>/`: the ITA NASA-HTTP and ClarkNet traces (`ftp://ita.ee.lbl.gov/traces/`), and a sparse checkout of elastic/beats `filebeat/module/*/*/test`. Run `sbatch slurm_scripts/il02_syslog_candidates.sbatch` (P4, CPU, array 0-10; `data/agent_logs/syslog_candidates.py --source <name>`), then `.venv/bin/python data/agent_logs/syslog_candidates.py --merge`. Check each licence on its Zenodo record, Hugging Face card, GitHub LICENSE or data page, and rank the sources by licence, variety, realism and overlap with the eval sets. Print no log text." Build step (Sec. 8): "Then add the approved sources (`heldout_eval.SYSLOG_TRAIN_R7`, `catalog.R7`), and run `sbatch slurm_scripts/il02_syslog_build.sbatch`. It runs a regression rebuild of clp_spark_events and azure_sentinel_samples, then `build.py` with `SOURCE_CAP` / `ROTATED_SOURCES` / `MEMBER_SKIP` / `XF_SOURCES`, then `ilogs_research.finetune.prepare`, then `mix --version v3 --tokens 4e9`. After that, run `syslog_candidates.py --post-check <src>` for each new source."
</details>
