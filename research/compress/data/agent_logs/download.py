"""Download the agent-log fine-tuning sources (report 02) into /data20/chandan.singh/data/agent_logs/raw/<name>/.
Each source in SOURCES is a Hugging Face dataset repo plus allow/ignore patterns (or a custom fetch function for
non-HF sources). Skips files already present (snapshot_download resumes). Uses HF_TOKEN for gated repos.
Run: env -u HF_HUB_CACHE HF_HOME=/data20/chandan.singh/.cache/huggingface .venv/bin/python data/agent_logs/download.py NAME [NAME ...]
     .venv/bin/python data/agent_logs/download.py --list
"""
import argparse, json, os, re, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import catalog  # noqa: E402  (round 5 / 6 / 7 sources: catalog.R5, catalog.R6, catalog.R7)
import general2 as G2  # noqa: E402  (catalog.GENERAL2: stackv2 shards, FineWeb-2 languages)
ROUNDS = {**catalog.R5, **catalog.R6, **catalog.R7}

RAW = Path("/data20/chandan.singh/data/agent_logs/raw")

# name -> dict(repo=..., allow=[...], ignore=[...]) ; sizes are the repo-file totals of the allowed files
SOURCES = {
    # coding-agent native session files (Claude Code, Codex, Gemini CLI, OpenCode, ...)
    "swe_chat": dict(repo="SALT-NLP/SWE-chat", allow=["transcripts/*", "transcripts1/*", "transcripts_subagent/*",
                                                       "sessions.parquet", "README.md"]),
    # PairLogs per-row conversations (tier A), Aider included (user, 2026-12-05; data/pairlogs drops it for the benchmark)
    "pairlogs": dict(repo="zanwenfu/PairLogs", allow=["conversations/*", "conversations_subagents/*", "data/*",
                                                      "README.md", "LICENSE.md"]),
    # GitHub cloud-agent sessions (Copilot / Claude / Codex), CC-BY-4.0; first 160 of 505 log shards (~20 GB of 63 GB)
    "agentlogs": dict(repo="risenlab/agentlogs", revision="1.0-20261008",
                      allow=["agent_session_logs/part_000[0-9][0-9]_*", "agent_session_logs/part_001[0-5][0-9]_*",
                             "agent_sessions/*", "agent_tasks/*", "README.md", "DATA_LICENSE", "docs/*"]),
    # multi-agent debate / coordination episodes (2-16 agents, open models), MIT
    # round 3 (search of 2026-12-05 evening): licences and canaries checked on the cards (catalog.py)
    "terminal_trials": dict(repo="VettoAI/terminal-tasks-open-trials", allow=["trials/*/*/agent/trajectory.json", "README.md"]),  # apache-2.0, ATIF
    "oneshot3d": dict(repo="cfahlgren1/oneshot-3d-bench-traces"),                                         # cc-by-4.0, 28 long native sessions
    "termgrade": dict(repo="ai-and/termgrade-trajectories", allow=["data/messages/*.parquet", "README.md"]),  # apache-2.0
    "agent_collusion": dict(repo="SALT-NLP/agent-collusion", allow=["README.md", "LICENSE"], prefix="traces/", every=3),  # MIT, 1/3 of traces
    "wildclaw_roller": dict(repo="Valen-Team/Roller-WildClawBench-Trajectories", allow=["README.md"], prefix="traces/", every=4),  # MIT, 1/4
    "wildclaw": dict(repo="internlm/WildClawBench-Trajectories", allow=["traces/**", "README.md"]),       # MIT, 12 models on OpenClaw
    "kernelbench_hard": dict(repo="Infatoshi/kernelbench-hard-traces", allow=["**/*.jsonl", "*.csv", "README.md"]),  # MIT
    "kernelbench_mega": dict(repo="Infatoshi/kernelbench-mega-traces", allow=["**/*.jsonl", "*.csv", "README.md"]),  # MIT
    "agent_waste": dict(repo="huiminz3/How_Do_AI_Agents_Waste_Your_Money"),                               # cc-by-4.0, 7 harnesses
    "swebl_traces": dict(repo="melissapan/swe-bench-lite-agent-traces-v14", allow=["traces/*/*/trace.jsonl", "README.md", "LICENSE*"]),  # cc-by-4.0
    "dataclaw_zw": dict(repo="zhiyaowang/dataclaw-zhiyaowang"),                                           # MIT, one developer
    "hcompany_cu": dict(repo="Hcompany/trajectories", allow=["data/**/*.json", "README.md"]),             # apache-2.0, computer use (no images)
    "codex_desktop": dict(repo="israellaguan/codex-tool-use-trajectories", allow=["traces/*.jsonl", "README.md"]),  # MIT, real Codex Desktop
    "pi_glm_rebench": dict(repo="whitecircle/swe-rebench-v2-glm-5.1-pi-agent-successful-traces"),         # cc-by-4.0, pi harness
    # general text (not agent logs) mixed in at ~20% of training tokens to limit forgetting (user, 2026-12-05); ODC-By;
    # educational web pages, 4 of 14 shards of sample/10BT (8.6 GB); wikipedia.org rows are dropped in build.py (test data)
    "fineweb_edu": dict(repo="HuggingFaceFW/fineweb-edu", allow=[f"sample/10BT/{i:03d}_00000.parquet" for i in range(14)] + ["README.md"]),  # all 14 shards of sample/10BT (2026-12-07; the first 4 since 2026-12-05). Rebuild + audit_wikipedia.py before training on the rest
    # deep-research / search agents with full search + page-visit tool outputs
    "bcp_search": dict(repo="liuqi6777/bcp_search_agent_trajectory"),                       # apache-2.0, 6 agents x 830 q
    "openresearcher": dict(repo="OpenResearcher/OpenResearcher-Dataset"),                   # MIT, 97,630 rows
    "hermes_traces": dict(repo="lambda/hermes-agent-reasoning-traces"),                     # apache-2.0, Kimi-K2.5 / GLM-5.1
    "nemotron_search": dict(repo="nvidia/Nemotron-SFT-Agentic-v2", allow=["data/search.jsonl", "README.md"]),  # cc-by-4.0
    # OpenTelemetry GenAI spans (observability log format); no licence stated
    # swarm of 1,000 DeepSeek-V4.1-Flash agents, one trace file per agent; every 5th agent file (200, ~6.7 GB of 33.5 GB)
    "pybot_swarm": dict(repo="HuggingFaceSwarms/pybot-traces", every=5, prefix="traces/",
                        allow=["traces/_manifest.jsonl", "README.md", "LICENSE"]),
    # 10-hour post-training tasks run by Claude Code / Codex / Gemini CLI; only the agent's stdout log per run
    "posttrainbench": dict(repo="aisa-group/PostTrainBench-Trajectories", allow=["*/solve_out.txt", "README.md"]),
    # real personal Claude Code / Codex sessions (DataClaw exports); per-day files, not the merged copy
    "dataclaw_pom": dict(repo="peteromallet/my-dataclaw-data", ignore=["conversations.jsonl"]),
    "dataclaw_woc": dict(repo="woctordho/dataclaw"),
    "trace_commons": dict(repo="trace-commons/agent-traces"),                # unmodified CLI session files, CC-BY-4.0
    "pi_sessions": dict(repo="MaxDevv/real-pi-coding-agent-traces-sessions"),  # licence "other"
    "ccbench": dict(repo="zai-org/CC-Bench-trajectories"),                   # Claude Code harness, MIT
    # SWE benchmark rollouts from many models / scaffolds (diversity of harness formats)
    "swe_rebench_lb": dict(repo="nebius/SWE-rebench-leaderboard-trajectories"),
    "longtail_swe": dict(repo="nebius/Longtail-SWE-trajectories"),
    # ---- swarms / multi-agent (second search, 2026-12-05)
    # 2-100 Claude Code / Codex agents sharing a forum on 12 h research tasks, CC-BY-4.0; whole runs: every 10th forum
    # run (all agents + forum posts), all orchestrator (1 planner + 9 workers) and 120 h chain runs (~4.4 GB gz of 42.7)
    "forum_swarm": dict(repo="junlinw/autoresearch-solo-vs-forum", runs=dict(forum=10, orch=1, longrun=1),
                        allow=["README.md", "manifest/*"]),
    # remainders of the two main swarm sources (user approval 2026-12-05, past the 100 GB budget): all forum and solo runs,
    # all 1,000 pybot agents; same local dirs, so already-downloaded files are skipped
    "forum_swarm_all": dict(repo="junlinw/autoresearch-solo-vs-forum", runs=dict(forum=1, orch=1, longrun=1, solo=1),
                            allow=["README.md", "manifest/*"], dir="forum_swarm",
                            run_files=["transcripts/*", "forum_posts.jsonl", "orch_messages.jsonl"]),
    "pybot_swarm_all": dict(repo="HuggingFaceSwarms/pybot-traces", every=1, prefix="traces/",
                            allow=["traces/_manifest.jsonl", "README.md", "LICENSE"], dir="pybot_swarm"),
    "charter_societies": dict(repo="zachmacsmith/charter-runs", allow=["raw/*", "catalog.*", "README.md"]),  # CC-BY
    "rh_swarm": dict(repo="BurnyCoder/agent-swarm-reward-hacking-epidemiology", allow=["raw/*", "rounds/*", "README.md"]),
    "subagent_study": dict(repo="cogito233/subagent-study-data", allow=["subagent_study_v56_supplement.tar.zst", "README.md"]),
    # swarm search round 2 (2026-12-05); licences checked on each card / repo
    # MoltBook: 10-30 OpenClaw agents on a Reddit-like board, one gateway log per agent (GPT-5, frontier-mixed, Kimi, GLM, Gemini,
    # base models); Apache-2.0 / MIT; the 2.3 GB "reanalysis" repo re-bundles the others
    "moltbook": dict(fetch=lambda n, s: fetch_multi(n, s), author_search=("Ayushnangia", "moltbook"),
                     skip=["Ayushnangia/moltbook-ayush-reanalysis-20260505"], repos=["agokrani/moltbook-entropy-collapse-canonical-48"]),
    "worldcup_claude": dict(repo="victor/claude-worldcup-2026-wallchart-traces"),  # CC-BY-4.0; Claude Code orchestrator + ~54 workers
    "widesearch_swarm": dict(repo="StevenKaseiyo/widesearch-dsh-swarm-trajectories"),  # MIT; DeepSeek Harness agent teams
    "mast": dict(repo="mcemri/MAST-Data"),  # CC-BY-4.0; 1,642 traces of 7 multi-agent frameworks (AG2, MetaGPT, ChatDev, ...)
    "societysim": dict(repo="polter-dev/societysim-games"),  # CC-BY-4.0; 10-player Werewolf games, mixed models
    "tidyup_tango": dict(fetch=lambda n, s: fetch_git(n, s), url="https://github.com/jwilger/tidyup-tango",
                         paths=[".claude-sessions"]),  # MIT; Claude Code agent teams (Opus 4.6)
    "sealed_swarm": dict(fetch=lambda n, s: fetch_git(n, s), url="https://github.com/killy-netsphere/sealed-swarm-transcripts"),  # CC0
    # ---- tokenizer-only sources (user, 2026-12-06): more openly licensed logs, tokenized for tokenizer / vocabulary pruning decisions,
    # NOT in the training mix (catalog.TOKENIZER_ONLY); smaller ones first. Licences and cards checked 2026-12-06 (no canaries)
    "chatdev": dict(fetch=lambda n, s: fetch_git(n, s), url="https://github.com/OpenBMB/ChatDev", branch="chatdev1.0", paths=["WareHouse"]),  # Apache-2.0
    "swarmworld_repl": dict(repo="apexfusion/swarmworld-replication-data", allow=["studies/**", "metadata/*", "README.md"]),  # Apache-2.0, 0.9 GB
    "swe_smith": dict(repo="SWE-bench/SWE-smith-trajectories"),                                   # MIT, 4.2 GB
    "swarmworld": dict(repo="lamm-mit/swarmworld-data", allow=["studies/**", "README.md"]),      # Apache-2.0, 7.8 GB
    "cybertron2": dict(repo="zachmacsmith/cybertron2-runs", allow=["runs/**/*.json", "runs/**/*.jsonl", "runs/**/*.md", "README.md"]),  # CC-BY-4.0; parquet state snapshots skipped
    "nemotron_swe": dict(repo="nvidia/Nemotron-SFT-SWE-v3"),                                      # CC-BY-4.0 (+ code licences), 11.7 GB
    "nanoswe": dict(repo="nanoswe/nanoswe-trajs-261002"),                                         # MIT, 15.5 GB
    "agenttrove": dict(repo="open-thoughts/AgentTrove"),                                          # Apache-2.0, 19.6 GB
    "mas_sys": dict(repo="MAS-Sys/MAS-Sys-Traces", allow=["raw/**", "README.md"]),               # Apache-2.0, raw traces 8.4 GB of 21
    "toucan": dict(repo="Agent-Ark/Toucan-1.5M"),                                                 # Apache-2.0, 21.8 GB
    "coderforge": dict(repo="togethercomputer/CoderForge-Preview", allow=["trajectories/*", "README.md"]),  # per-row licences, 22.8 GB untokenized
    # catalog.GENERAL2 (2026-12-07): Common Pile's openly licensed Stack v2 (per-file licences; ungated, unlike bigcode/the-stack*),
    # 18 of 764 shards (28 GB gz), shared by code_permissive and struct_{json,yaml,xml,csv}; FineWeb-2 (ODC-By), seeded row
    # groups of 15 languages (multiling_fw2, fetch_fw2)
    "stackv2_cp": dict(repo="common-pile/stackv2", allow=[f"documents/{i:05d}_stackv2.jsonl.gz" for i in G2.STACK_SHARDS] + ["README.md"]),
    # code_python (2026-12-08): the 9 Python-bearing shards general2.PY_SHARDS and the held-out shard of heldout_code2 (general2.HELDOUT_SHARDS)
    "stackv2_py": dict(repo="common-pile/stackv2", dir="stackv2_cp",
                       allow=[f"documents/{i:05d}_stackv2.jsonl.gz" for i in G2.PY_SHARDS + G2.HELDOUT_SHARDS]),
    "multiling_fw2": dict(fetch=lambda n, s: fetch_fw2(n, s)),
    # mix v6 (2026-12-13): code_python2's 14 new whole shards (general2.PY2_NEW) and multiling_fw2b (another seed, no row group of
    # multiling_fw2)
    "stackv2_py2": dict(repo="common-pile/stackv2", dir="stackv2_cp", allow=[f"documents/{i:05d}_stackv2.jsonl.gz" for i in G2.PY2_NEW]),
    "secrepo_logs": dict(fetch=lambda n, s: fetch_secrepo(n, s)),
    "splunk_attack_data": dict(fetch=lambda n, s: fetch_splunk(n, s)),
    "multiling_fw2b": dict(fetch=lambda n, s: fetch_fw2(n, s), seed=G2.FW2B_SEED, exclude="multiling_fw2"),
    "agentlogs_rest": dict(repo="risenlab/agentlogs", revision="1.0-20261008",                    # CC-BY-4.0, shards 160-504 (44 GB)
                           allow=["agent_session_logs/part_001[6-9][0-9]_*", "agent_session_logs/part_00[2-4][0-9][0-9]_*",
                                  "agent_session_logs/part_005[0-9][0-9]_*", "README.md", "DATA_LICENSE"]),
    "ultradata_agent": dict(repo="openbmb/UltraData-SFT-Agent-2609"),                             # Apache-2.0, 54 GB
    "open_swe": dict(repo="nvidia/Open-SWE-Traces"),                                              # CC-BY-4.0, 98 GB
    # round 5 (user, 2026-12-06 evening): remaining permissive candidates, also tokenizer-only
    "mas_sys_supp": dict(repo="MAS-Sys/MAS-Sys-Traces", allow=["supplementary/**"], dir="mas_sys"),  # Apache-2.0, rest of mas_sys (12.7 GB)
    "amongus_x": dict(repo="Among-us-X/AmongUs-X"),  # CC-BY-4.0, 18.6 GB; card asks not to train deception-capable agents: tokenizer statistics only
    # epoch.ai/data/benchmark_data.zip now holds only benchmark score tables (2.4 MB of CSV, checked 2026-12-06), not the Inspect logs: not taken
}


def forum_runs(spec):
    """Whole-run patterns: sorted run dirs data/<model>/<task>/<arm>/<run>/, every k-th per arm (k from spec['runs'])."""
    from huggingface_hub import HfApi
    runs = sorted({"/".join(f.path.split("/")[:5]) for f in HfApi().list_repo_tree(spec["repo"], repo_type="dataset",
                   recursive=True) if f.path.startswith("data/") and f.path.count("/") >= 5})
    out = []
    for arm, k in spec["runs"].items():
        out += [r + "/" + f for r in [r for r in runs if r.split("/")[3] == arm][::k] for f in spec.get("run_files", ["*"])]
    return out


def every_kth(spec):
    """Deterministic subset: sorted files under spec['prefix'] (manifest excluded), every k-th starting at 0."""
    from huggingface_hub import HfApi
    files = sorted(s.rfilename for s in HfApi().dataset_info(spec["repo"]).siblings
                   if s.rfilename.startswith(spec["prefix"]) and not s.rfilename.endswith("_manifest.jsonl"))
    return files[::spec["every"]]


def fetch_hf(name, spec):
    from huggingface_hub import snapshot_download
    out = RAW / spec.get("dir", name)
    allow = spec.get("allow")
    if "every" in spec:
        allow = allow + every_kth(spec)
    if "runs" in spec:
        allow = allow + forum_runs(spec)
    snapshot_download(spec["repo"], repo_type="dataset", local_dir=out, allow_patterns=allow,
                      ignore_patterns=spec.get("ignore"), max_workers=16, revision=spec.get("revision"))
    return out


def fetch_multi(name, spec):
    """Several Hugging Face dataset repos into raw/<name>/<repo name>/ (MoltBook family)."""
    from huggingface_hub import HfApi, snapshot_download
    repos = list(spec.get("repos", []))
    if "author_search" in spec:
        author, q = spec["author_search"]
        repos += sorted(r.id for r in HfApi().list_datasets(author=author, search=q) if r.id not in spec.get("skip", []))
    for r in repos:
        snapshot_download(r, repo_type="dataset", local_dir=RAW / name / r.replace("/", "__"), max_workers=16)
    return RAW / name


def fetch_url(name, spec):
    """One public file into raw/<name>/ (resumable wget)."""
    out = RAW / name; out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["wget", "-c", "-q", "-O", str(out / spec["url"].rsplit("/", 1)[-1]), spec["url"]], check=True)
    return out


def fetch_fw2(name, spec):
    """FineWeb-2 sample: per language (general2.FW2_LANGS), row groups of its train files drawn at random (seed FW2_SEED + language
    index; files with replacement, row groups without) until general2.FW2_BYTES of text; each written whole to
    raw/<name>/<lang>/<file>_rg<k>.parquet. Reads only those row groups (HTTP range reads), not the 5 GB files."""
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem
    fs, api = HfFileSystem(), HfApi()
    log = {}
    for li, lang in enumerate(G2.FW2_LANGS):
        out = RAW / name / lang
        out.mkdir(parents=True, exist_ok=True)
        files = sorted(f.path for f in api.list_repo_tree("HuggingFaceFW/fineweb-2", path_in_repo=f"data/{lang}/train", repo_type="dataset")
                       if f.path.endswith(".parquet"))
        rng, seen, got, picks = np.random.default_rng(spec.get("seed", G2.FW2_SEED) + li), set(), 0, []
        if spec.get("exclude"):  # row groups another source already holds (multiling_fw2b: those of multiling_fw2)
            for p in (RAW / spec["exclude"] / lang).glob("*_rg*.parquet"):
                stem, k = p.stem.rsplit("_rg", 1)
                seen |= {(f, int(k)) for f in files if Path(f).stem == stem}
        handles = {}
        while got < G2.FW2_BYTES:
            f = files[rng.integers(len(files))]
            if f not in handles:
                handles[f] = pq.ParquetFile(fs.open(f"datasets/HuggingFaceFW/fineweb-2/{f}", "rb"))
            pf = handles[f]
            k = int(rng.integers(pf.metadata.num_row_groups))
            if (f, k) in seen:
                continue
            seen.add((f, k))
            dst = out / f"{Path(f).stem}_rg{k:05d}.parquet"
            if not dst.exists():
                t = pf.read_row_group(k)
                pq.write_table(t, str(dst) + ".part", compression="zstd")
                os.replace(str(dst) + ".part", dst)
            got += pq.ParquetFile(dst).metadata.row_group(0).column(0).total_uncompressed_size  # text column bytes
            picks.append(dst.name)
        log[lang] = dict(files=len(files), row_groups=len(picks), text_bytes=got)
        print(f"{lang}: {len(picks)} row groups, {got / 1e6:.0f} MB text", flush=True)
    (RAW / name / "_download_log.json").write_text(json.dumps(log, indent=1))
    return RAW / name


def fetch_git(name, spec):
    """A public GitHub repo (sparse checkout of spec['paths'] when given) into raw/<name>/."""
    out = RAW / name
    if not out.exists():
        cmd = (["git", "clone", "--depth", "1", "--filter=blob:none"] + (["--sparse"] if spec.get("paths") else [])
               + (["--branch", spec["branch"]] if spec.get("branch") else []) + [spec["url"], str(out)])
        subprocess.run(cmd, check=True)
        if spec.get("paths"):
            subprocess.run(["git", "-C", str(out), "sparse-checkout", "set"] + spec["paths"], check=True)
    return out


# ---------------------------------------------------------------- mix v6 syslog (2026-12-13): secrepo.com's own samples
SECREPO = "https://www.secrepo.com/"
SECREPO_FILES = ["maccdc2012/" + f for f in ("conn.log.gz", "dhcp.log.gz", "dns.log.gz", "files.log.gz", "ftp.log.gz", "http.log.gz",
                                              "notice.log.gz", "signatures.log.gz", "smtp.log.gz", "ssl.log.gz", "tunnel.log.gz",
                                              "weird.log.gz", "maccdc2012_fast_alert.7z", "maccdc2012_full_alert.7z")] + \
    ["tg/tg_snort_fast.7z", "tg/tg_snort_full.7z", "squid/access.log.gz", "scada/scada_logs.zip"]
# not taken: auth.log (SSH brute force, close to the held-out SSH-honeypot type), honeypot/ (honeypot data), maccdc2012/ssh.log.gz
# (SSH sessions), tg/a-c.zip (undocumented), pe_static / domain / DGA files (not logs), and every third-party link on the page


def fetch_secrepo(name, spec):
    """secrepo.com's self-hosted samples (site licence CC-BY-4.0, page footer): SECREPO_FILES plus every self.logs/ web access log
    (the site's own Apache logs, crawled from the directory listings). One file each into raw/<name>/<path>; provenance in
    raw/<name>/_download_log.json (URL, bytes, sha1)."""
    import hashlib, urllib.request
    out = RAW / name
    def get(url):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        return urllib.request.urlopen(req, timeout=120).read()
    files, todo = list(SECREPO_FILES), ["self.logs/"]
    while todo:  # self.logs/ and its year subdirectories
        d = todo.pop()
        for h in re.findall(r'href="([^"?/][^"]*)"', get(SECREPO + d).decode("utf-8", "replace")):
            if h.startswith("http") or h.startswith("/"):
                continue
            (todo if h.endswith("/") else files).append(d + h)
    log = []
    for f in files:
        dst = out / f
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            b = get(SECREPO + f)
            Path(str(dst) + ".part").write_bytes(b); os.replace(str(dst) + ".part", dst)
        b = dst.read_bytes()
        log.append(dict(url=SECREPO + f, bytes=len(b), sha1=hashlib.sha1(b).hexdigest()))
    (out / "_download_log.json").write_text(json.dumps(dict(licence="CC-BY-4.0 (secrepo.com footer)", files=log), indent=1))
    print(f"{name}: {len(log)} files, {sum(x['bytes'] for x in log) / 1e9:.2f} GB", flush=True)
    return out


# splunk/attack_data (Apache-2.0, GitHub LICENSE / README), mix v6 syslog: a subset of the Git LFS files fetched from GitHub's media
# host (git-lfs is not installed): network, cloud, SaaS, EDR and server logs. Not taken: Windows event / Sysmon / PowerShell logs
# (held-out otrf_security's type), Linux auditd and Sysmon for Linux, honeypots/, archives, and tool dumps of attack frameworks.
SPLUNK_REPO, SPLUNK_REF = "splunk/attack_data", "master"
SPLUNK_TAKE = re.compile(r"(cisco_|cloudtrail|aws_|amazon_security_lake|asl_ocsf|azure-audit|azure-activity|azuread|github\.json|gws_|"
                         r"o365|okta|crowdstrike|carbon_black|osquery|zeek|suricata|splunkd|kern\.log|syslog\.log|server\.log|"
                         r"teamcity|stream_http|http\.log|nginx|apache|gcp_|kube|k8s|duo_|m365|bedrock|ollama|mcp)", re.I)
SPLUNK_SKIP = re.compile(r"(^|/)honeypots/|windows|sysmon|powershell|snapattack|(^|/)audit\.log$|mimikatz|powersploit|dsinternals|"
                         r"\.(tar\.gz|zip|gz|7z|yml|md|evtx|pcap)$", re.I)
SPLUNK_CAP = 5 << 30  # bytes in all; files in sorted path order until the cap (a file over 512 MB is skipped)


def fetch_splunk(name, spec):
    import hashlib, urllib.request
    out = RAW / name
    def req(url, method="GET"):
        return urllib.request.urlopen(urllib.request.Request(url, method=method, headers={"User-Agent": "Mozilla/5.0"}), timeout=300)
    tree = json.loads(req(f"https://api.github.com/repos/{SPLUNK_REPO}/git/trees/{SPLUNK_REF}?recursive=1").read())
    assert not tree.get("truncated"), "tree listing truncated"
    paths = sorted(t["path"] for t in tree["tree"] if t["type"] == "blob" and t["path"].startswith("datasets/")
                   and SPLUNK_TAKE.search(Path(t["path"]).name) and not SPLUNK_SKIP.search(t["path"]))
    got, log = 0, []
    for p in paths:
        url = f"https://media.githubusercontent.com/media/{SPLUNK_REPO}/{SPLUNK_REF}/{p}"
        dst = out / p
        if not dst.exists():
            n = int(req(url, "HEAD").headers.get("Content-Length") or 0)
            if n > 512 << 20 or got + n > SPLUNK_CAP:
                log.append(dict(path=p, skipped=n)); continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            Path(str(dst) + ".part").write_bytes(req(url).read()); os.replace(str(dst) + ".part", dst)
        b = dst.read_bytes(); got += len(b)
        log.append(dict(url=url, bytes=len(b), sha1=hashlib.sha1(b).hexdigest()))
    (out / "_download_log.json").write_text(json.dumps(dict(licence="Apache-2.0 (GitHub LICENSE)", ref=SPLUNK_REF, files=log), indent=1))
    print(f"{name}: {sum('url' in x for x in log)} files, {got / 1e9:.2f} GB ({sum('skipped' in x for x in log)} skipped at the cap)", flush=True)
    return out


# ---------------------------------------------------------------- round 5 (catalog.R5): checked, image-free downloads
PERMISSIVE = {"mit", "apache-2.0", "bsd", "bsd-2-clause", "bsd-3-clause", "isc", "cc0-1.0", "cc-by-4.0", "cc-by-3.0", "cc-by-2.0",
              "odc-by", "pddl", "unlicense", "cdla-permissive-2.0", "mit-0"}
NO_IMAGES = ["*.png", "*.jpg", "*.jpeg", "*.gif", "*.webp", "*.bmp", "*.mp4", "*.webm", "*.mov", "*.avi", "*.npy", "*.npz", "*.pt",
             "*.safetensors", "*.bin", "*.ckpt", "*.pdf"]
CANARY = re.compile(r"canary[^\n]{0,40}[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}|do not (use|train)[^\n]{0,40}train|"
                    r"not be used (for|in) (training|a training)", re.I)


def r5_check(api, repo):
    """(ok, reason, size bytes): licence tag permissive and no canary / no-training text on the card."""
    from huggingface_hub import hf_hub_download
    try:
        info = api.dataset_info(repo, files_metadata=True)
    except Exception as e:
        return False, f"info: {type(e).__name__}", 0
    lic = {t.split(":", 1)[1].lower() for t in (info.tags or []) if t.startswith("license:")}
    size = sum((x.size or 0) for x in info.siblings if not any(Path(x.rfilename).match(p) for p in NO_IMAGES))
    if not lic or not lic <= PERMISSIVE:
        return False, f"licence {sorted(lic) or 'none'}", size
    try:
        card = open(hf_hub_download(repo, "README.md", repo_type="dataset")).read()
        if CANARY.search(card) and "mcphunt" not in repo:  # mcphunt's "canary" tokens are planted data-flow markers
            return False, "canary / no-training text on the card", size
    except Exception:
        pass
    return True, "", size


def r5_size(name):
    from huggingface_hub import HfApi
    src = ROUNDS[name][0]
    if not isinstance(src, list):
        return 0
    api = HfApi()
    return sum(r5_check(api, r)[2] for r in src)


def fetch_r5(name, spec):
    from huggingface_hub import HfApi, snapshot_download
    src, out = ROUNDS[name][0], RAW / name
    if "git" in src if isinstance(src, dict) else False:  # fetch_git clones only into a missing directory
        fetch_git(name, dict(url=src["git"], paths=src.get("paths")))
        (out / "_download_log.json").write_text(json.dumps({src["git"]: dict(ok=True)}))
        return out
    out.mkdir(parents=True, exist_ok=True)
    log = {}
    if isinstance(src, list):
        api = HfApi()
        for r in src:
            ok, why, size = r5_check(api, r)
            log[r] = dict(ok=ok, reason=why, gb=round(size / 1e9, 3))
            if ok:
                try:
                    snapshot_download(r, repo_type="dataset", local_dir=out / r.replace("/", "__"), ignore_patterns=NO_IMAGES, max_workers=16)
                except Exception as e:
                    log[r].update(ok=False, reason=f"download: {type(e).__name__}: {str(e)[:120]}")
    elif "git" in src:
        fetch_git(name, dict(url=src["git"], paths=src.get("paths")))
        log[src["git"]] = dict(ok=True)
    else:  # Zenodo records: every file of the record
        import urllib.request
        for rec in src["url"]:
            if "/api/records/" not in rec:  # a plain file URL (round 6: lo2_sample, lo2v2_logs)
                subprocess.run(["wget", "-c", "-q", "-O", str(out / rec.rsplit("/", 1)[-1]), rec], check=True)
                log[rec] = dict(ok=True); continue
            meta = json.loads(urllib.request.urlopen(rec).read())
            for f in meta.get("files", []):
                link = f["links"].get("self") or f["links"].get("content")
                subprocess.run(["wget", "-c", "-q", "-O", str(out / f["key"]), link], check=True)
            log[rec] = dict(ok=True, licence=meta.get("metadata", {}).get("license", {}))
    (out / "_download_log.json").write_text(json.dumps(log, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--r5", action="store_true", help="all round 5 sources (catalog.R5), smallest first; failures are logged and skipped")
    ap.add_argument("--r6", action="store_true", help="all round 6 sources (catalog.R6), smallest first")
    a = ap.parse_args()
    if a.r6:
        sizes = {n: r5_size(n) for n in catalog.R6}
        print("round 6 sizes (GB):", json.dumps({n: round(v / 1e9, 2) for n, v in sorted(sizes.items(), key=lambda x: x[1])}), flush=True)
        a.names = sorted(catalog.R6, key=lambda n: sizes[n])
    if a.r5:
        sizes = {n: r5_size(n) for n in catalog.R5}
        print("round 5 sizes (GB):", json.dumps({n: round(v / 1e9, 2) for n, v in sorted(sizes.items(), key=lambda x: x[1])}), flush=True)
        a.names = sorted(catalog.R5, key=lambda n: sizes[n])
    if a.list:
        for k, v in SOURCES.items():
            print(k, json.dumps({a: b for a, b in v.items() if a != "fetch"}))
        return
    for n in a.names:
        spec = SOURCES.get(n) or dict(fetch=fetch_r5)
        try:
            out = spec["fetch"](n, spec) if "fetch" in spec else fetch_hf(n, spec)
        except Exception as e:
            print(f"{n}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            continue
        size = subprocess.run(["du", "-sb", "--exclude=.cache", str(out)], capture_output=True, text=True).stdout.split()[0]
        print(f"{n}: {int(size)/1e9:.2f} GB in {out}", flush=True)


if __name__ == "__main__":
    main()
