"""What was found for the agent-log fine-tuning corpus (report 02): metadata of every downloaded source and of the
candidates that were found but not downloaded, from the searches of 2026-12-05 (Hugging Face API sweeps of about 85
keywords, 45 organisations and the 1,064-repo `agent-traces` tag; web and GitHub searches for swarm projects).
Read by research/compress/ilogs_research/report_02.py.
"""

HF = "https://huggingface.co/datasets/"

# source -> (kind, repo URL, licence, agents / models, what was taken, note)
# PairLogs was a source until 2026-12-05 and is now excluded (EXCLUDED); its build / download entries stay for reproducibility
SOURCES = {
    "swe_chat": ("real coding sessions", HF + "SALT-NLP/SWE-chat", "ODC-By (gated); sessions kept only from permissively licensed repositories", "Claude Code, Codex, Gemini CLI, OpenCode, others",
                 "all 17,902 native transcripts (transcripts/, transcripts1/, subagent)", "real developers; benchmark sessions of report 01 excluded"),
    "agentlogs": ("real cloud-agent sessions", HF + "risenlab/agentlogs", "CC-BY-4.0", "GitHub Copilot cloud agent (44 models), Claude, Codex",
                  "first 160 of 505 log shards (18.6 of 63 GB)", "raw API event stream; GitHub logins present"),
    "dataclaw_pom": ("real coding sessions", HF + "peteromallet/my-dataclaw-data", "MIT", "Claude Code, Codex (one developer)",
                     "per-day files (merged copy skipped)", "about 1.4 MB per session"),
    "dataclaw_woc": ("real coding sessions", HF + "woctordho/dataclaw", "MIT", "Claude Code", "all", ""),
    "trace_commons": ("real coding sessions", HF + "trace-commons/agent-traces", "CC-BY-4.0", "Claude Code, Codex, pi, Cursor, OpenCode",
                      "all", "unmodified CLI session files"),
    "pi_sessions": ("real coding sessions", HF + "MaxDevv/real-pi-coding-agent-traces-sessions", "per upstream dataset (MIT / CC-BY kept; 'other' dropped)", "pi coding agent", "565 of 1,291 sessions (upstreams under MIT or CC-BY)", "compilation of 21 upstream datasets"),
    "posttrainbench": ("long benchmark runs", HF + "aisa-group/PostTrainBench-Trajectories", "Apache-2.0",
                       "Claude Code (Opus 4.6-Fable 5), Codex, Gemini CLI, GLM", "solve_out.txt of all 2,409 runs (10 h tasks)",
                       "CLI stdout; longest single logs (median 1.7 MB)"),
    "forum_swarm": ("swarm", HF + "junlinw/autoresearch-solo-vs-forum", "CC-BY-4.0",
                    "2-100 agents on a shared forum; Claude Code CLI (Qwen3.8-27B, DeepSeek-V4.1-Flash, GLM-5.2), Codex (GPT-5.6-sol)",
                    "all runs: forum, planner + 9 workers, 120 h chains and solo (transcripts, forum posts, orchestrator messages)", "full set downloaded after approval (44.5 GB gz)"),
    "pybot_swarm": ("swarm", HF + "HuggingFaceSwarms/pybot-traces", "Apache-2.0", "1,000 DeepSeek-V4.1-Flash agents",
                    "all 1,000 agent files (32.7 GB)", "one 30-90 MB trace per agent"),
    "charter_societies": ("swarm", HF + "zachmacsmith/charter-runs", "CC-BY-4.0", "3-29 Claude agents (Haiku/Sonnet/Opus 4.5-5.5)",
                          "all raw run tarballs (per-agent transcript.md, calls.jsonl, messages.md)", "societies that trade and write laws"),
    "rh_swarm": ("swarm", HF + "BurnyCoder/agent-swarm-reward-hacking-epidemiology", "CC-BY-4.0", "local LLM swarm on a shared board",
                 "raw LLM call logs, stdout logs, boards and rounds", "content is mostly reward hacking"),
    "subagent_study": ("swarm", HF + "cogito233/subagent-study-data", "CC-BY-4.0", "parallel subagents (GPT-5.6-6.1 Sol, Claude Code Opus 5.5)",
                       "v56 supplement archive (235 runs)", ""),
    "openresearcher": ("deep research", HF + "OpenResearcher/OpenResearcher-Dataset", "MIT", "gpt-oss-120b teacher", "all 97,630 rows",
                       "search / open / find tool outputs (72% of chars)"),
    "bcp_search": ("deep research", HF + "liuqi6777/bcp_search_agent_trajectory", "Apache-2.0",
                   "gpt-oss-120b, Tongyi-DR, Qwen3.5-35B, DeepSeek V4 Pro, Kimi K2.6, GLM 5.1", "all (6 agents x 830 questions)",
                   "about 450K chars per trajectory"),
    "hermes_traces": ("tool use", HF + "lambda/hermes-agent-reasoning-traces", "Apache-2.0", "Kimi-K2.5, GLM-5.1 (Hermes agent)", "all", "real execution"),
    "nemotron_search": ("deep research", HF + "nvidia/Nemotron-SFT-Agentic-v2", "CC-BY-4.0", "DeepSeek-V3.2, GLM-4.6", "data/search.jsonl only",
                        "other subsets have simulated tool outputs"),
    "ccbench": ("coding benchmark", HF + "zai-org/CC-Bench-trajectories", "MIT", "GLM and others in the Claude Code harness", "all", ""),
    "swe_rebench_lb": ("coding benchmark", HF + "nebius/SWE-rebench-leaderboard-trajectories", "CC-BY-4.0",
                       "30 models, 52 configs incl. Claude Code and Codex CLIs", "all", "most diverse harness formats"),
    "longtail_swe": ("coding benchmark", HF + "nebius/Longtail-SWE-trajectories", "CC-BY-4.0", "11 frontier models", "all", "250-560 KB each"),
    "tidyup_tango": ("swarm", "https://github.com/jwilger/tidyup-tango", "MIT", "Claude Code agent teams (Opus 4.6), named persona teammates",
                     "all .claude-sessions/ session files (lead, teammates, subagents)", "one developer's repository; secrets filtered as for all sources"),
    "worldcup_claude": ("swarm", HF + "victor/claude-worldcup-2026-wallchart-traces", "CC-BY-4.0", "Claude Code: Fable 5 orchestrator, ~54 Sonnet 4.6 workers",
                        "all session and subagent files", "small"),
    "moltbook": ("swarm", HF + "Ayushnangia", "Apache-2.0 / MIT", "10-30 OpenClaw agents per run: GPT-5, frontier mix (Opus / Sonnet 4.6, GPT-5, Gemini 3), Kimi K2.5, GLM-5, Gemini Flash Lite, base models",
                 "all MoltBook experiment repos of the author (29) and agokrani's canonical-48, except the 2.3 GB re-bundle", "one gateway log per agent; Reddit-like board"),
    "widesearch_swarm": ("swarm", HF + "StevenKaseiyo/widesearch-dsh-swarm-trajectories", "MIT", "DeepSeek-V4.1-Flash lead + teammates (DeepSeek Harness agent teams)",
                         "session and response logs of 10 tasks (workspaces skipped)", ""),
    "sealed_swarm": ("swarm", "https://github.com/killy-netsphere/sealed-swarm-transcripts", "CC0-1.0", "up to 16 agents per world: DeepSeek-V4.1-Flash, Qwen3.8 / 3.6, Laguna",
                     "all per-agent transcripts of 11 worlds (_superseded/ skipped)", "custom harness with look / board / submit tools"),
    "mast": ("multi-agent", HF + "mcemri/MAST-Data", "CC-BY-4.0", "AG2, MetaGPT, ChatDev, Magentic-One, AppWorld, HyperAgent, OpenManus with GPT-4o, Claude 3.x, Qwen",
             "all 1,642 traces", "older models; failure-annotated"),
    "societysim": ("multi-agent", HF + "polter-dev/societysim-games", "CC-BY-4.0", "10-player Werewolf: gpt-5-mini / nano, Gemini Flash, DeepSeek-V3.1, Qwen3-235B, Llama 4, gpt-oss",
                   "event logs of all 100 games (private reasoning and public actions)", "game engine, no tool protocol"),
    # round 3 (search of 2026-12-05 evening)
    "terminal_trials": ("long benchmark runs", HF + "VettoAI/terminal-tasks-open-trials", "Apache-2.0", "Claude Code (Fable 5.2, Opus / Sonnet / Haiku 5.5), Codex CLI (GPT-6.x), Antigravity (Gemini 4), Terminus-2, mini-swe-agent",
                        "trajectory.json of all 1,559 trials (terminal recordings skipped)", "frontier models on terminal tasks"),
    "oneshot3d": ("long benchmark runs", HF + "cfahlgren1/oneshot-3d-bench-traces", "CC-BY-4.0", "Claude Code, Codex, pi (Kimi K3.1, DeepSeek V4.1, MiniMax)",
                  "all 28 native sessions", "Blender modelling; 15-80 MB per session"),
    "termgrade": ("long benchmark runs", HF + "ai-and/termgrade-trajectories", "Apache-2.0", "Terminus-2 with DeepSeek-V4-Pro, GLM, Kimi, Qwen, Gemma",
                  "messages tables of the 6 main models", "terminal tasks with a 12 h cap"),
    "agent_collusion": ("multi-agent", HF + "SALT-NLP/agent-collusion", "MIT", "Gemini 3.x Flash, Claude Opus / Sonnet 4.6, GPT-5.6, DeepSeek V4, Qwen 3.6 / 3.8",
                        "every 3rd of 2,650 trace files (884)", "2 agents with tools over long horizons"),
    "wildclaw_roller": ("benchmark runs", HF + "Valen-Team/Roller-WildClawBench-Trajectories", "MIT", "OpenClaw, Codex, Claude Code, OpenCode, DeepSeek harness (4 open models)",
                        "every 4th of 1,680 traces (420)", "60 real-world agent tasks, many not coding"),
    "wildclaw": ("benchmark runs", HF + "internlm/WildClawBench-Trajectories", "MIT", "OpenClaw with 12 models (Claude Fable 5, Opus 4.8, GLM-5.2, others)", "all 720 traces", ""),
    "kernelbench_hard": ("benchmark runs", HF + "Infatoshi/kernelbench-hard-traces", "MIT", "Claude Code (Opus 4.8), Codex (GPT-5.5), OpenCode (open models)", "all", "GPU kernel writing"),
    "kernelbench_mega": ("benchmark runs", HF + "Infatoshi/kernelbench-mega-traces", "MIT", "as kernelbench_hard", "all", ""),
    "agent_waste": ("tool use", HF + "huiminz3/How_Do_AI_Agents_Waste_Your_Money", "CC-BY-4.0", "Kimi-K3 in 7 harnesses (opencode, kimicli, openclaw, hermes, openhands, mini-swe), Claude Fable 5.1, GPT-6",
                    "all 5,763 trajectories", "tau2, MCP-Atlas, claw-eval, SWE-bench"),
    "swebl_traces": ("benchmark runs", HF + "melissapan/swe-bench-lite-agent-traces-v14", "CC-BY-4.0", "Claude Code, Codex, pi (7 models)", "all 1,908 trace.jsonl", "native stream-json"),
    "dataclaw_zw": ("real coding sessions", HF + "zhiyaowang/dataclaw-zhiyaowang", "MIT", "Codex (GPT-5.4 / 5.5), Claude Code (Opus 4.6 / 4.7), Cursor, OpenCode", "all", "one developer, some Chinese text"),
    "hcompany_cu": ("computer use", HF + "Hcompany/trajectories", "Apache-2.0", "Holo4 27B / 35B", "all 7,366 task JSONs (screenshots skipped)", "short text per step"),
    "codex_desktop": ("real coding sessions", HF + "israellaguan/codex-tool-use-trajectories", "MIT", "Codex Desktop (Windows)", "all 437 sessions", ""),
    "pi_glm_rebench": ("benchmark runs", HF + "whitecircle/swe-rebench-v2-glm-5.1-pi-agent-successful-traces", "CC-BY-4.0", "pi harness, GLM-5.1", "all 3,889 rows", "successful SWE-rebench V2 runs"),
}

# general text (not agent logs), mixed into training at about 20% of tokens so the coder keeps its general text model
# (user, 2026-12-05); not counted in the agent-log tables. No Wikipedia (enwik8 is a report 01 test set).
GENERAL = {
    "fineweb_edu": ("general text", HF + "HuggingFaceFW/fineweb-edu", "ODC-By-1.0", "web pages with educational score >= 3 (Llama-3-70B annotator)",
                    "4 of 14 shards of sample/10BT (8.6 GB)", "Wikipedia and mirror URLs dropped in build.py; strict eval overlap filter"),
}

# second set of general sources (2026-12-07) for the next fine-tune's mix (code 15%, structured 10%, multilingual 10%); NOT in
# GENERAL, so no training script reads them yet. Filters (licence, Wikipedia, held-out code / MongoDB, eval fingerprints) in
# general2.py; counts in general2_filter.json. Same tuple format as GENERAL.
_CPS = ("common-pile/stackv2 (openly licensed Stack v2 subset; per-file detected_licenses), 18 of 764 shards (28 GB gz), "
        "sampled per language (general2.STACK_CAP)")
_CPL = ("per file: every detected repo licence in MIT / MIT-0 / Apache-2.0 / BSD-2/3-Clause / 0BSD / ISC / CC0-1.0 / CC-BY / "
        "Unlicense, else dropped")
GENERAL2 = {
    "code_permissive": ("code", HF + "common-pile/stackv2", _CPL, "about 40 languages (JavaScript, PHP, C++, C#, Python, Go, Java, "
                        "TypeScript, C, SQL, CSS, HTML, Ruby, Rust, ...)", _CPS,
                        "whole files; generated files, numpy / sympy / pandas / networkx repos and package dirs, Wikimedia paths dropped"),
    "code_python": ("code", HF + "common-pile/stackv2", _CPL, "Python (.py files only)",
                    "common-pile/stackv2, 9 more shards with Python (general2.PY_SHARDS, none of code_permissive's), Python files "
                    "sampled to 1.25 of 2.13 GB (seeded by blob id)",
                    "added 2026-12-08 against the coder's loss on held-out Python; generated and vendored files, .ipynb / .pyi, "
                    "numpy / sympy / pandas / networkx repos and package dirs, Wikimedia paths and copies of code_permissive files "
                    "(same blob id) dropped; any eval or held-out fingerprint drops a file (no boilerplate exemption). Shard 763 "
                    "(general2.HELDOUT_SHARDS) is held out: heldout_code2 comes from it"),
    "struct_json": ("structured", HF + "common-pile/stackv2", _CPL, "JSON files (and JSON5 / JSONLD / GeoJSON)", _CPS,
                    "MongoDB sample-set paths and fingerprints dropped; prepare.py minifies whole JSON documents"),
    "struct_yaml": ("structured", HF + "common-pile/stackv2", _CPL, "YAML files", _CPS, ""),
    "struct_xml": ("structured", HF + "common-pile/stackv2", _CPL, "XML files", _CPS, "SVG not taken"),
    "struct_csv": ("structured", HF + "common-pile/stackv2", _CPL, "CSV and TSV files", _CPS, ""),
    "multiling_fw2": ("multilingual text", HF + "HuggingFaceFW/fineweb-2", "ODC-By-1.0 (and CommonCrawl terms of use)",
                      "15 languages, 11 scripts: rus_Cyrl cmn_Hani jpn_Jpan kor_Hang arb_Arab hin_Deva tha_Thai ell_Grek heb_Hebr "
                      "kat_Geor deu_Latn fra_Latn spa_Latn tur_Latn vie_Latn",
                      "seeded row groups of the train files, about 300 MB of text per language (download.fetch_fw2)",
                      "Wikipedia hosts and copies dropped (build.WIKI_URL / WIKI_TEXT + localized wordings); any eval fingerprint drops a page"),
    # mix v6 (2026-12-13, corpus 2x v5): new directories, so the sources above (and mixes v2-v5) are unchanged
    "code_python2": ("code", HF + "common-pile/stackv2", _CPL, "Python (.py files only)",
                     "common-pile/stackv2: the Python files of general2.PY_SHARDS that code_python's sampling left out, plus every Python "
                     "file of 14 more whole shards (general2.PY2_NEW, 22.4 GB gz; none of STACK_SHARDS / PY_SHARDS / shard 763)",
                     "same filters as code_python; also exact copies (blob id) of code_python files dropped. Shard 763 stays held out"),
    "multiling_fw2b": ("multilingual text", HF + "HuggingFaceFW/fineweb-2", "ODC-By-1.0 (and CommonCrawl terms of use)",
                       "the 15 languages of multiling_fw2", "another seed (general2.FW2B_SEED), about 300 MB of text per language, no row "
                       "group of multiling_fw2 (download.fetch_fw2 exclude)", "same filters as multiling_fw2"),
}

# tokenizer-only sources (user, 2026-12-06): openly licensed logs downloaded and tokenized for tokenizer / vocabulary pruning
# decisions, NOT part of the training mix (train.py, prepare.py and prune_scan.py read only SOURCES and GENERAL). Smallest first.
# source -> (kind, repo URL, licence, agents / models, what was taken, note)
TOKENIZER_ONLY = {
    "chatdev": ("multi-agent software company", "https://github.com/OpenBMB/ChatDev/tree/chatdev1.0/WareHouse", "Apache-2.0", "ChatDev roles, GPT-3.5 / 4", "all WareHouse run logs", "one .log per project"),
    "swarmworld_repl": ("agent society simulation", HF + "apexfusion/swarmworld-replication-data", "Apache-2.0", "open models in SwarmWorld", "studies/", "replication of swarmworld"),
    "swe_smith": ("benchmark runs", HF + "SWE-bench/SWE-smith-trajectories", "MIT", "SWE-agent, Claude 3.7 and others", "all", "SWE-smith task rollouts"),
    "swarmworld": ("agent society simulation", HF + "lamm-mit/swarmworld-data", "Apache-2.0", "50-200 agents, open models", "studies/", "templated JSON decisions"),
    "cybertron2": ("agent society simulation", HF + "zachmacsmith/cybertron2-runs", "CC-BY-4.0", "LLM agents in a strategy world", "JSON / JSONL logs (parquet state snapshots skipped)", "mostly state, little text"),
    "nemotron_swe": ("synthetic SWE trajectories", HF + "nvidia/Nemotron-SFT-SWE-v3", "CC-BY-4.0 (code under its own permissive licences)", "OpenHands / SWE-agent style, open models", "all", ""),
    "nanoswe": ("benchmark runs", HF + "nanoswe/nanoswe-trajs-261002", "MIT", "nanoswe harness", "all", ""),
    "agenttrove": ("terminal agents", HF + "open-thoughts/AgentTrove", "Apache-2.0", "terminal agents, several models", "all", "30-37 KB each"),
    "mas_sys": ("multi-agent serving traces", HF + "MAS-Sys/MAS-Sys-Traces", "Apache-2.0", "multi-agent frameworks", "raw/ (8.4 of 21 GB)", ""),
    "toucan": ("MCP tool use", HF + "Agent-Ark/Toucan-1.5M", "Apache-2.0", "Kimi-K2, Qwen3, gpt-oss", "all", "short MCP tool-use chats"),
    "coderforge": ("benchmark runs", HF + "togethercomputer/CoderForge-Preview", "per-row: all rows MIT, BSD, Apache-2.0, ISC, PSF, HPND or CC0", "OpenHands", "trajectories/ (untokenized copy)", ""),
    "agentlogs_rest": ("real cloud-agent sessions", HF + "risenlab/agentlogs", "CC-BY-4.0", "GitHub Copilot cloud agent, Claude, Codex", "log shards 160-504", "rest of the training source agentlogs"),
    "ultradata_agent": ("agent SFT data", HF + "openbmb/UltraData-SFT-Agent-2609", "Apache-2.0", "mixed", "all", ""),
    "open_swe": ("synthetic SWE trajectories", HF + "nvidia/Open-SWE-Traces", "CC-BY-4.0", "5 harness formats", "all", ""),
}

# found but not downloaded: (name, URL, size, licence, reason)
CANDIDATES = [
    ("MAS-Sys/MAS-Sys-Traces", HF + "MAS-Sys/MAS-Sys-Traces", "21 GB", "Apache-2.0", "multi-agent serving traces; models not confirmed, check a sample first"),
    ("SwarmWorld replications (apexfusion, MattiAstedrone)", HF + "apexfusion/swarmworld-replication-data", "2 GB", "Apache-2.0", "50-agent societies of open models in a simulation engine, no tool protocol"),
    ("OpenBMB/ChatDev WareHouse logs", "https://github.com/OpenBMB/ChatDev/tree/chatdev1.0/WareHouse", "small", "Apache-2.0", "GPT-3.5 / 4 era multi-role logs"),
    ("risenlab/agentlogs (other 345 shards)", HF + "risenlab/agentlogs", "44 GB", "CC-BY-4.0", "100 GB download budget; first to add"),
    ("nvidia/Open-SWE-Traces", HF + "nvidia/Open-SWE-Traces", "98 GB", "CC-BY-4.0", "budget; synthetic benchmark rollouts, 5 harness formats"),
    ("togethercomputer/CoderForge-Preview", HF + "togethercomputer/CoderForge-Preview", "73 GB", "per-row permissive", "budget; OpenHands only"),
    ("nanoswe/nanoswe-trajs-261002", HF + "nanoswe/nanoswe-trajs-261002", "15.5 GB", "MIT", "budget"),
    ("open-thoughts/AgentTrove", HF + "open-thoughts/AgentTrove", "19.6 GB", "Apache-2.0", "budget; terminal agents, 30-37 KB each"),
    ("openbmb/UltraData-SFT-Agent-2609", HF + "openbmb/UltraData-SFT-Agent-2609", "54 GB", "Apache-2.0", "budget"),
    ("nvidia/Nemotron-SFT-SWE-v3 and SWE-Zero / SWE-Hero", HF + "nvidia/Nemotron-SFT-SWE-v3", "38 GB", "CC-BY-4.0", "budget"),
    ("SWE-bench/SWE-smith-trajectories", HF + "SWE-bench/SWE-smith-trajectories", "4.2 GB", "MIT", "budget"),
    ("lamm-mit/swarmworld-data", HF + "lamm-mit/swarmworld-data", "8.4 GB", "Apache-2.0", "swarm of 50-200 agents; templated JSON decisions"),
    ("zachmacsmith/cybertron2-runs", HF + "zachmacsmith/cybertron2-runs", "10.3 GB", "CC-BY-4.0", "mostly state snapshots, little text"),
    ("Among-us-X/AmongUs-X", HF + "Among-us-X/AmongUs-X", "18.6 GB", "CC-BY-4.0", "card asks not to train deception-capable agents"),
    ("sohampadianeu/who-rises-in-the-colony-runs", HF + "sohampadianeu/who-rises-in-the-colony-runs", "0.73 GB", "none", "no licence"),
    ("connacher-silicoase/MEAD-swarm-hackathon", HF + "connacher-silicoase/MEAD-swarm-hackathon", "0.63 GB", "CC-BY-NC-4.0", "non-commercial"),
    ("ZhuofengLi/MiroVerse-v0.1", HF + "ZhuofengLi/MiroVerse-v0.1", "4 GB", "CC-BY-NC-4.0", "non-commercial"),
    ("aidigestorg/ai-village", HF + "aidigestorg/ai-village", "about 25 GB of text (339 GB total)", "custom terms",
     "the only long-running frontier swarm with full LLM-call logs; terms forbid training without written permission"),
    ("Agent-Ark/Toucan-1.5M", HF + "Agent-Ark/Toucan-1.5M", "21.8 GB", "Apache-2.0", "short MCP tool-use chats"),
    ("PEARLS-Lab/TALES-Trajectories", HF + "PEARLS-Lab/TALES-Trajectories", "4.3 GB", "none", "no licence; text-game logs"),
    ("balrog-ai/experiments", "https://github.com/balrog-ai/experiments", "1.3 GB", "none", "no licence; game logs"),
    ("SWE-bench submissions bucket (s3://swe-bench-submissions)", "https://github.com/SWE-bench/experiments", "129 GB, ~140k runs",
     "none (per submitter)", "no licence; SWE-agent .traj files repeat the history at every step (10-50x redundant)"),
    ("Epoch AI Inspect logs, SWE-bench Verified", "https://epoch.ai/data/benchmark_data.zip", "69 GB, 34 runs", "CC-BY",
     "budget; median 53K chars per sample; overlaps naderalfares/epoch_ai_swebench_verified"),
    ("HAL traces (agent-evals/hal_traces)", HF + "agent-evals/hal_traces", "113 GB (17.8 GB SWE-bench)", "none",
     "encrypted against contamination; decrypted copies must not be redistributed"),
    ("Claude Code / Codex transcripts committed to GitHub", "https://github.com/search?q=parentUuid+extension%3Ajsonl&type=code",
     "87K Claude Code + 19K Codex files", "per repo, often none", "scattered, mixed licences, secrets risk"),
    ("harborframework/terminal-bench-2-leaderboard", HF + "harborframework/terminal-bench-2-leaderboard", "40 GB", "Apache-2.0",
     "budget; benchmark canaries in task files"),
]

# never use: the authors ask to keep them out of training corpora (canary strings) or the material is unlawful
EXCLUDED = [
    ("zanwenfu/PairLogs (downloaded, then removed from training)", "a report 01 benchmark source (PairLogs samples, PairLogsLong): removed whole so no PairLogs text reaches training or validation"),
    ("Exgentic/traces-v2 (downloaded, then removed)", "no licence stated, so no right to use it commercially; also observability spans rather than raw transcripts"),
    ("burtenshaw/swarmeval-results (downloaded, then removed)", "not agent traces: debate answers and messages between agents, no tools or environment"),
    ("copyleft or non-commercial sessions of pairlogs, swe_chat and pi_sessions (removed)", "GPL / AGPL / LGPL / MPL / CC-BY-SA, PolyForm-Noncommercial, Elastic, FSL, custom or missing licences, and pi upstreams with licence 'other' (data/agent_logs/licenses.py)"),
    ("zenml/mantiq-swarm-traces", "18 agents building a Lisp interpreter; canary GUID"),
    ("SakanaAI/coffeebench-trajectories", "multi-agent economy; canary GUID"),
    ("s7d11/swarm-kveritas-logs", "canary string in the card; card says private"),
    ("melissapan/harnesstax", "authors ask that it never be used in a training corpus"),
    ("METR / OpenAI-Hugging Face incident transcripts", "canary GUID; transcripts not released"),
    ("metr-evals/malt-public, malt-transcripts-public", "METR task transcripts; METR task data carries training canaries (not downloaded)"),
    ("GTA VI port swarms (Project Leonida forks)", "built on a leaked build, DMCA'd; no agent logs published"),
]

# swarm projects the user asked about, and what is public (searched 2026-12-05)
SWARM_PROJECTS = [
    ("P vs NP swarm (pequalnp.com, brilliant-hq/pequalnp-proofs)", "Lean proofs (2.6 GB, 89,751 commits, 191,637 PRs with one-line bodies) and a live agent roster; agents run on contributors' machines, so no transcripts"),
    ("GTA VI port swarms (Project Leonida, portwatch-vi.xyz)", "recompilation code from a leaked build, taken down by DMCA; forks hold only AGENTS.md; no logs"),
    ("Anthropic C compiler (claudes-c-compiler)", "code and task-lock files, CC0; the harness's agent_logs/ were not committed"),
    ("Cursor FastRender / self-driving codebases", "code and agent-written notes; logs (about 10M tool calls) stayed internal"),
    ("AI Village", "full LLM-call logs on Hugging Face (aidigestorg/ai-village), but training needs written permission"),
    ("HuggingFaceSwarms pybot", "full traces of 1,000 agents (taken, all)"),
    ("Autoresearch forum swarms (junlinw)", "full Claude Code / Codex transcripts of up to 100 agents per run (taken, all runs)"),
    ("Claude Code agent teams (jwilger/tidyup-tango)", "one developer's repository with every session of Claude Code agent teams committed (Opus 4.6; taken)"),
    ("MoltBook / OpenClaw societies (Ayushnangia)", "30 experiment repos of 10-30 OpenClaw agents on a Reddit-like board, one gateway log per agent (taken)"),
    ("Claude Code workflow (victor/claude-worldcup)", "orchestrator and ~54 worker transcripts of one Claude Code workflow (taken)"),
    ("DeepSeek Harness agent teams (widesearch)", "lead and teammate session logs of 10 wide-search tasks (taken)"),
    ("Sealed swarm (killy-netsphere)", "7,200 unedited per-agent transcripts of 68 runs in 11 worlds, CC0 (taken)"),
    ("zenml/mantiq-swarm-traces", "18 GPT-6 Luna agents building a Lisp interpreter, full recordings, but a canary GUID asks to stay out of training"),
    ("Apart Swarm Alignment sprint, rmems swarms", "logs published, but the cards ask not to train on them"),
    ("semianalysis cc-traces with subagents", "Claude Code with Opus 4.8 subagents, but only token counts and block hashes, no text"),
]

# round 5 (user, 2026-12-06 evening: "more openly permissive datasets on logs ... download them"): tokenizer-only as well.
# Found by an agent sweep of ~130 Hugging Face searches + GitHub / Zenodo (notes in the report); download.py re-checks every
# repo's licence tag and card (canary / no-training text) before fetching and skips the repo otherwise. Images are not downloaded.
# name -> (repos or {"git": url, "paths": [...]} / {"url": [...]}, licence on the card, kind, note)
_AN = "AgentNativeResearchLab/"
_MUSTIER = ["pi-for-excel", "pi-nes", "pi-mono", "pi-extensions", "economist-tui", "clean-slides", "pine-of-glass", "pi-session-hud",
            "pi-computer-use", "pi-symphony", "heypocket-reader", "codex-computer-use-mcp", "pi-auto-compact", "pinet", "superhuman-mail", "pi-queue-steer"]
R5 = {
    "cowrie_honeypot": (["ffatty/cowrie-honeypot-tty-sessions"], "CC0", "real attacker SSH sessions (honeypot)", "contains attacker payloads"),
    "logchunks": ({"url": ["https://zenodo.org/api/records/3632351"]}, "CC-BY-4.0", "real Travis CI build logs", "Zenodo"),
    "logdx_ci": (["eyuansu71/logdx-ci"], "CC-BY-4.0", "real CI failure logs", ""),
    "tau_bench_hist": ({"git": "https://github.com/sierra-research/tau-bench", "paths": ["historical_trajectories"]}, "MIT", "tau-bench trajectories", ""),
    "otel_demo": (["smithclay/otel-demo-telemetry"], "Apache-2.0", "OpenTelemetry logs, spans, metrics", "demo app"),
    "opentraces": (["OpenTraces/opentraces-devtime", "OpenTraces/opentraces-runtime"], "CC-BY-4.0", "agent traces (opentraces schema)", ""),
    "openhands_feedback": (["OpenHands/openhands-feedback"], "MIT", "real OpenHands user sessions", ""),
    "linuxarena": (["eval-aware/linuxarena-trajectories"], "MIT", "LinuxArena runs", ""),
    "cooperbench_team": (["CooperBench/team-trajectories"], "Apache-2.0", "two cooperating coding agents", ""),
    "nika": (["nika-bench/nika-incident-recordings", "nika-bench/nika-trajectories"], "MIT (auto-gated)", "network incidents and troubleshooting agents", "emulated"),
    "launchpad": (["AlexWortega/agent-launch-pad-trajectories"], "Apache-2.0", "agent runs on several benchmarks", ""),
    "pause_swe": (["pause-fse27-artifacts/PAUSE-trajectories"], "CC-BY-4.0", "SWE-agent with harness steering", ""),
    "deepswe11": (["kaitchup/DeepSWE1.1-trajectories-Qwen3.8-27B"], "Apache-2.0", "Mini-SWE / Claude Code / pi on DeepSWE 1.1", ""),
    "betterwright": (["ProCreations/betterwright-agent-traces"], "Apache-2.0", "browser agent on the live web", ""),
    "d3gym": (["osunlp/D3-Gym-Trajectories"], "MIT", "data-driven discovery agents", ""),
    "trajector": (["publicai-dev/Trajector-SWE-20K-sample"], "ODC-By", "real coding-agent sessions (open sample)", ""),
    "swe_next": (["TIGER-Lab/SWE-Next-SFT-Trajectories"], "MIT", "SWE trajectories", ""),
    "codex_swebenchpro": (["Inferact/codex_swebenchpro_traces"], "MIT", "Codex on SWE-bench Pro", ""),
    "liveclaw": (["Mosi-AI/LiveClawbench-trajectories"], "MIT", "OpenClaw assistant tasks", ""),
    "ranga_codex": (["RangaPrasath/coding-sessions"], "MIT", "real Codex sessions (one developer)", ""),
    "pupno_rebench": (["pupno/swe-rebench-v2.1-deepseek-v4.1-flash-pi-agent-successful-traces",
                       "pupno/swe-rebench-v2.1-deepseek-v4.1-flash-a11-agent-successful-traces"], "CC-BY-4.0", "DeepSeek V4.1 Flash in pi / a11", ""),
    "deepswe_kimi": (["SWE-Factory/DeepSWE-Agent-Kimi-K2-Trajectories-2.8K"], "MIT", "Kimi-K2 DeepSWE agent", ""),
    "edr_telemetry": (["DeceptionPro/EDR_Telemetry_Sample"], "CC-BY-4.0", "real EDR telemetry of malware sandbox runs", "security events"),
    "apex_tb21": (["mercor/ApexAgentsRecipe-TBench2_1-EvalTraces"], "MIT", "Qwen3.5/3.6 on Terminal-Bench 2.1", "benchmark canary risk: files with canary GUIDs dropped in build"),
    "inferencebench": (["aisa-group/InferenceBench-Trajectories"], "Apache-2.0", "CLI agents optimising LLM serving", ""),
    "distdebug": (["OrderLab/distdebug-bench-traces"], "MIT", "agents debugging distributed systems", ""),
    "tau2_monte": (["monte-inc/tau2-banking-baselines", "monte-inc/tau2-banking-eval-results", "monte-inc/tau2-banking-archived",
                    "monte-inc/tau2-airline-baselines"], "Apache-2.0", "tau2 transcripts", ""),
    "agentcap": (["dacorvo/hf-hub-session-captures", "dacorvo/transformers-coding-session-captures"] +
                 [f"dacorvo/{a}-{h}-traces" for a in ("hf-hub-session", "transformers-coding-session") for h in ("pi", "opencode", "goose", "hermes")],
                 "Apache-2.0", "HTTP captures of chat-completion calls and native sessions", ""),
    "harvey_glm": (["ShubyM/harvey-lab-glm-traces"], "MIT", "GLM tool-use traces on legal tasks", ""),
    "share_codex": (["nmuendler/share-codex"], "CC-BY-4.0", "real local Codex sessions", ""),
    "tb21_qwen": (["Lottolabs/terminal-bench-2.1-qwen3.8-27b-traces"], "MIT", "Qwen3.8-27B on Terminal-Bench 2.1", "benchmark canary risk"),
    "mcphunt": (["mcphunt-benchmark/mcphunt-agent-traces"], "CC-BY-4.0", "multi-server MCP agents", ""),
    "lego_review": (["Lego-X/SWE-Review-Traj", "Lego-X/LegoReview-Traj"], "Apache-2.0", "agentic code review", ""),
    "mirl_tb": (["Rtian/MiRL-TB2.1-trajectories"], "Apache-2.0", "Qwen3.5-4B terminal agents", "benchmark canary risk"),
    "mustier_pi": ([f"thomasmustier/{r}-sessions" for r in _MUSTIER], "MIT", "real pi / Amp sessions (one developer)", ""),
    "mindforge": (["centre-for-swe/MindForge-27B-Training-Trajectories"], "MIT", "program-synthesis agents", ""),
    "pkgforge_logs": (["pkgforge-cargo/build-logs", "pkgforge/build-logs", "pkgforge-go/build-logs"], "MIT", "real package build logs (CI)", "classic logs"),
    "ravine": (["sapphirex/RAVine-logs"], "Apache-2.0", "agentic search run logs", ""),
    "swe_lite_trace": (["JitaiHao/SWE-lite-trace100"], "Apache-2.0", "mini-SWE request logs", ""),
    "evolvebench": (["Icey444/evolvebench-agent-traces"], "CC-BY-4.0", "web-research agents", ""),
    "opencode_rollouts": (["sergiopaniego/opencode-rollout-trace", "sergiopaniego/smoldataenvs-opencode-rollouts"], "Apache-2.0 / MIT", "opencode rollouts", ""),
    "dtap": (["AI-Secure/DTap-Bench-Agent-Trajectories"], "Apache-2.0", "agents in red-team environments", ""),
    "yunjue": (["YunjueTech/Yunjue-Agent-Traces"], "Apache-2.0", "agent system logs", ""),
    "menvdata": (["ernie-research/MEnvData-SWE-Trajectory"], "Apache-2.0", "SWE trajectories", ""),
    "nebius_sweagent": (["nebius/SWE-agent-trajectories"], "CC-BY-4.0", "SWE-agent trajectories", ""),
    "hivetrace": (["anichkvv/hivetrace-agent-defense-bench"], "CC-BY-4.0", "OpenCode / Cursor under prompt injection", ""),
    "codetoolsmith": (["jwu323/CodeToolSmith-GPT55-Traces"], "Apache-2.0", "tool-creation traces", ""),
    "pankaj_swe": (["pankajmathur/nemotron-nano-swebench-verified-traj", "pankajmathur/devstral-24b-swebench-verified-traj",
                    "pankajmathur/devstral2-123b-swebench-verified-traj"], "MIT", "mini-swe-agent .traj files", ""),
    "c2a": (["observeai/c2a-bench-runs"], "MIT", "builder / support agent logs", ""),
    "almogtavor": (["almogtavor/agent-traces"], "CC-BY-4.0", "swarm SWE-bench / spider2 request logs", ""),
    "kwai_minisweplus": (["Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k"], "MIT", "mini-swe-agent-plus", ""),
    "swe_zero96k": (["AlienKevin/SWE-ZERO-96K"], "Apache-2.0", "execution-free rollouts of a 1.7B model", "low quality"),
    "si2ca": (["Self-Improving-Coding-Agents/SI2CA-Training-Trajectories"], "CC-BY-4.0", "coding-agent trajectories", ""),
    "o1_swe": (["AlexCuadron/SWE-Bench-Verified-O1-reasoning-high-results",
                "AlexCuadron/SWE-Bench-Verified-O1-native-tool-calling-reasoning-high-results"], "CC-BY-4.0", "OpenHands CodeAct with o1", ""),
    "tau2_uq": (["changdae/tau2-uq-artifacts"], "MIT", "tau2 trajectories with logprobs", ""),
    "toolathlon": (["hkust-nlp/Toolathlon-Trajectories"], "CC-BY-4.0 (auto-gated)", "long-horizon MCP tool use", ""),
    "nebius_openhands": (["nebius/SWE-rebench-openhands-trajectories"], "CC-BY-4.0", "OpenHands with Qwen3-Coder-480B", ""),
    "jackrong_cc": (["Jackrong/Agent-SWE-Traces-Qwen3.8-Flash"], "CC-BY-4.0", "Claude Code harness, Qwen3.8-Flash", ""),
    "logitraj": (["Linmumu009/LogiTraj-Trajectories"], "CC-BY-4.0", "open-model trajectories", ""),
    "redline_codex": (["arthrod/redline-bench-codex-muse-ab3"], "CC-BY-4.0", "Codex on contract redlining, with OTel", ""),
    "naturebench": (["FrontisAI/NatureBench-traces"], "CC-BY-4.0", "coding agents on science tasks", ""),
    "openhands_qwen8b": (["wjn922/swebench-openhands-outputs"], "Apache-2.0", "OpenHands output.jsonl", "no card"),
    "mcpmark": (["Jakumetsu/mcpmark-trajectory-log"], "MIT", "MCPMark runs", ""),
    "muse_glimmer": (["Satgoy152/Muse-Glimmer-SWE-Gym-2k"], "Apache-2.0", "mini-swe-agent and raw chat calls", ""),
    "sweagent_rl": (["sweagent/combo2-rl-rollouts", "sweagent/iter2-rl-rollouts"], "MIT", "GRPO rollouts of Qwen3.5-35B", ""),
    "rcaeval": (["phamquiluan/RCAEval"], "MIT", "microservice failures: logs, metrics, traces", "classic logs"),
    "agent_risk": (["yzhao062/agent-risk-logs"], "CC-BY-4.0", "Inspect logs and trajectories", ""),
    "pngwn_pi": (["pngwn/agent-framework-benchmark-pi-traces"], "Apache-2.0", "pi building one app in 12 frameworks", ""),
    "openrsi_logs": (["OpenRSI-Foundation/OpenRSI-AI-Infra-Bench-Logs"], "Apache-2.0", "frontier models tuning SGLang serving", ""),
    "yasha_cc": (["BeheraBoi/yasha-v200-traces"], "MIT", "native Claude Code sessions of from-scratch builds", ""),
    "scaffold_pi": (["Specific-Labs/Scaffold-Agent"], "CC-BY-4.0", "pi harness traces", ""),
    "tracetrial": (["TraceLite-AI/TraceTrial-Bench"], "MIT", "traces of several harnesses", ""),
    "efflora_runs": (["efflora/harmonyos-bench-runs", "efflora/android-bench-runs", "efflora/harmonyos-migration-bench-runs"], "Apache-2.0", "raw Harbor job directories", ""),
    "openhands_evals": (["OpenHands/openhands-evaluation-outputs"], "MIT", "official OpenHands eval outputs", "no card"),
    "agentnative": ([_AN + "oeb-scored-runs"] + [_AN + f"arc-agi3-codex-{m}-{g}" for m in ("gpt5.5", "gpt5.6sol")
                    for g in ("ft09", "ls20", "tr87", "su15", "r11l", "s5i5", "g50t", "ar25")], "CC-BY-4.0", "PostTrainBench runs; raw Codex sessions on ARC-AGI-3", ""),
    "researcharena": (["aisa-group/ResearchArena-Trajectories"], "Apache-2.0", "autonomous R&D agents", "some runs are deliberate sabotage"),
    "tales_cc": (["ccui46/tale_suite_trajectories"], "CC-BY-4.0", "text-adventure agents", ""),
    "harness_gen": (["harness-generalization/dataset"], "CC-BY-4.0", "harness-evolution rollouts", ""),
    "minicpm_harness": (["EngineeringWithJay/minicpm5-agent-harness-traces"], "CC-BY-4.0", "trajectories re-rendered into harness formats", "synthetic"),
    "discovery_eval": (["IMJOHNADAMS/discovery-agent-eval-trajectories"], "MIT", "discovery-agent runs", ""),
    "clasharness": (["yuxianglai117/CLASHarness"], "CC-BY-4.0", "multi-agent computer-use conflicts", ""),
    "sera_lite": (["allenai/SERA-4.6-Lite-Best-Subset"], "Apache-2.0", "SERA SWE trajectories", ""),
    "cooperbench_qwen9b": (["CooperBench/qwen9b-coop-mini-swe-agent", "CooperBench/qwen9b-solo-mini-swe-agent",
                            "CooperBench/qwen9b-coop-claude-code", "CooperBench/qwen9b-solo-claude-code"], "MIT", "cooperative coding agents", ""),
    "aos_bench": (["AOS-Bench/AOS-Bench-Trajectories-v2"], "MIT", "agents managing dynamic workloads", ""),
    "complexity_trap": (["JetBrains-Research/the-complexity-trap"], "Apache-2.0", "SWE-agent / OpenHands context management", ""),
    "denovoswe": (["AweAI-Team/DeNovoSWE-Trajectory-Raw"], "CC-BY-4.0", "long-horizon whole-repository builds", ""),
    "ciabench": (["superkaiba1/ciabench-trajectories"], "MIT", "Inspect .eval logs", ""),
    "freellms_honeypot": (["browtastic1/freellms-honeypot"], "CC-BY-4.0", "real MCP / LLM honeypot logs", "attacker payloads"),
    "codex_personal_pom": (["peteromallet/my-personal-codex-data"], "MIT", "real Codex sessions (one developer)", ""),
    "dataclaw_march": (["MRiabov/dataclaw-march-26"], "MIT", "real Claude Code sessions", ""),
    "anomod": ({"url": ["https://zenodo.org/api/records/18342898"]}, "CC-BY-4.0", "microservice logs / traces for RCA", "Zenodo"),
    "tau2_results": ({"git": "https://github.com/sierra-research/tau2-bench", "paths": ["data/tau2/results"]}, "MIT", "tau2 transcripts", ""),
    "otrf_security": ({"git": "https://github.com/OTRF/Security-Datasets", "paths": ["datasets"]}, "MIT", "Windows / Sysmon / Zeek logs of simulated attacks", "classic security logs"),
}
for _k, (_src, _lic, _kind, _note) in R5.items():
    _u = (HF + _src[0]) if isinstance(_src, list) else (_src.get("git") or _src["url"][0])
    TOKENIZER_ONLY[_k] = (_kind, _u, _lic, "", "round 5" + (f"; {len(_src)} repos" if isinstance(_src, list) and len(_src) > 1 else ""), _note)
TOKENIZER_ONLY["amongus_x"] = ("multi-agent social deduction games", HF + "Among-us-X/AmongUs-X", "CC-BY-4.0", "", "round 5",
                               "card asks not to train deception-capable agents: used for tokenizer statistics only")


# ---------------------------------------------------------------- round 6 (search of 2026-12-07): tokenizer-only, like R5
# Licences checked on the card / LICENSE / Zenodo record (permissive, commercial use; no canary or no-training text).
# Left out: lo2_full (47.6 GB), obs_masking_logs (50.6 GB), latent_horizons (60.8 GB), ghalogs (143 GB), splunk_attack_data (needs git lfs (over 9 GB)). Loghub and its re-uploads are excluded (research-only wording).
R6 = {
    'ctu_honey_llm': ({'url': ['https://zenodo.org/api/records/21108705']}, 'CC-BY-4.0 (Zenodo record)', 'SSH honeypot shell sessions as chats', '~0.006 GB; 284 conversations from real honeypot logs + 112 basic'),
    'attackmate_robotdog': ({'url': ['https://zenodo.org/api/records/18482763']}, 'CC-BY-4.0 (Zenodo record)', 'Linux auditd logs (attack and clean runs)', '~0.007 GB; robot-dog cyber-physical attack, 2 files'),
    'mimir_traces': (['kelikelibababian/mimir-agent-traces'], 'MIT', 'real production multi-agent system sessions', '~0.00847 GB; 9,841 sessions, 108k tool calls'),
    'atbench_codex': (['AI45Research/ATBench-Codex'], 'Apache-2.0', 'Codex trajectories labelled for safety', '~0.00998 GB; 6% png dropped'),
    'swegym_openhands': (['SWE-Gym/OpenHands-SFT-Trajectories'], 'MIT', 'OpenHands trajectories (SWE-Gym)', '~0.0104 GB'),
    'entity_native': (['rs545837/entity-native-agent-sessions'], 'MIT', 'coding-agent session logs, A/B on SWE-bench Verified', '~0.0107 GB'),
    'wmo_tau': (['experiential-labs/wmo-tau-bench-traces'], 'MIT', 'tau2-bench traces', '~0.0138 GB'),
    'rrma_lean': (['vincentoh/rrma-lean4-agent-traces'], 'Apache-2.0', 'multi-agent Lean 4 proof search', '~0.015 GB'),
    'clp_postgresql': ({'url': ['https://zenodo.org/api/records/10516402']}, 'CC-BY-4.0 (Zenodo record)', 'PostgreSQL JSON server logs', '~0.015 GB; YScope CLP benchmark set; 393 MB raw'),
    'security_small': (['elsiddik/cowrie-honeypot-ai-sample', 'logtriage/security-log-samples', 'AriaAICompany/cloudtrail-lab', 'varun17291729/cloudtraillogs', 'u-haru/malicious_logs', 'andrew000/straces'], 'CC-BY-4.0 / Apache-2.0 / CC-BY-SA-4.0 / MIT (per repo tag)', 'Cowrie, CloudTrail, nginx attack logs, strace syscall traces', '~0.0175 GB; tiny'),
    'snmp_agent': (['shaunak1234/snmp-diagnostic-agent-traces'], 'Apache-2.0', 'network diagnosis tool calls (ping, snmpwalk)', '~0.0184 GB; likely simulated tools'),
    'memgpt_calls': (['MemGPT/function-call-traces'], 'Apache-2.0', 'MemGPT function-call conversations', '~0.0197 GB'),
    'ocel_agent_traces': (['juliensimon/open-agent-traces'], 'MIT', 'OCEL event logs of agent workflows', '~0.0307 GB; synthetic (ocelgen)'),
    'agent_small': (['obaydata/mcp-agent-trajectory-benchmark', 'jedisct1/agent-traces-flashmania', 'jedisct1/agent-traces-zero', 'davanstrien/agent-race-traces', 'gabegoodhart/traces.claude-code.mlx-lm-granitemoehybrid', 'advanced-stack/opencode-traces', 'deburky/gpt-oss-claude-code', 'bytkim/deepseek-v4-pro-pi-reasoning-sample-traces', 'cfahlgren1/hermes-agent-trace-samples-2026-06-05', 'compsciencelab/traces_claude_chem_agent', 'quantranger/opensre-incident-trajectories', 'krzysztofwos/CodeAgent-Trajectories', 'OpenHandsCommunity/Devin-SWE-bench-output', 'OpenHandsCommunity/SWE-bench-devin-full', 'intelchen/claudecode-trace'], 'MIT / Apache-2.0 / CC-BY-4.0 (per repo tag)', 'small agent trace sets (ATIF, swival, opencode, Claude Code, Devin outputs)', '~0.0315 GB; Devin outputs from CognitionAI/devin-swebench-results (MIT)'),
    'weave_agent': (['jdpressman/weave-agent-traces-2025-11-05'], 'CC0-1.0', 'weave-agent long python agent traces', "~0.0319 GB; 'wikipedia' only in links on the card"),
    'witfoo_syslog': (['witfoo/syslog-to-artifact'], 'Apache-2.0', '100k+ syslog messages, 150+ families (Cisco, PAN, Windows, ...)', '~0.0335 GB; classic logs'),
    'mcp_universe': (['Shuibai12138/mcp-universe-trajectories'], 'Apache-2.0', 'MCP-Universe financial tasks, DeepSeek V4 Pro', '~0.0384 GB'),
    'mimo_cc': (['choucsan/mimo-claude-code-traces-1k'], 'MIT', 'Claude Code-style trajectories (MiMo)', '~0.0405 GB; ITLL and dacorvo copies skipped'),
    'eto_expert': (['agent-eto/eto-sft-trajectory'], 'Apache-2.0', 'WebShop / ScienceWorld / ALFWorld expert trajectories', '~0.0427 GB'),
    'elastic_examples_logs': ({'git': 'https://github.com/elastic/examples', 'paths': ['Machine Learning/IT Operations Recipes/service_response_change/data', 'Machine Learning/Security Analytics Recipes/suspicious_login_activity/data', 'Security Analytics/auditd_analysis', 'Miscellaneous/kafka_monitoring/filebeat_monitoring/logs', 'Common Data Formats']}, 'Apache-2.0 (GitHub LICENSE)', 'sample Apache access, auth.log, auditd, Kafka GC logs', '~0.05 GB; small; Elastic demo data'),
    'agenttracer': (['Motif-Technologies/agenttracer-tooluse'], 'Apache-2.0 + CC-BY-SA-4.0 + MIT (card tags)', 'tool-use SFT trajectories', '~0.0593 GB'),
    'scientist_world': (['zlab-princeton/scientist-world-traces'], 'CC-BY-4.0', 'AI-scientist agent traces', '~0.0615 GB'),
    'jetbrains_trajs': (['JetBrains-Research/agent-trajectories-swe-bench-test-minus-verified', 'JetBrains-Research/agent-trajectories-swesmith-random-subset'], 'MIT', 'SWE agent trajectories (gpt-5.x)', '~0.0657 GB; test-minus-Verified split'),
    'small_real_sessions': (['championswimmer/pi-coding-sessions', 'julien-c/pi-sessions', 'abidlabs/gradio-pi-sessions', 'abidlabs/trackio-pi-sessions', 'OmarRabhI/pi-sessions', 'junghanacs/pi-shell-acp-sessions', 'xhochy/conda-forge-agent-traces', 'vinhnx90/vtcode-sessions', 'crispwisp/wisp-claude-code-sessions', 'xio159/agentkit-sessions', 'samzong/recall-sessions', 'thomwolf/am-session-claude-code-1-c3cc0a'], 'MIT / CC-BY-4.0 / Apache-2.0 / BSD-3-Clause (per repo tag)', 'real pi / Claude Code / VTCode sessions (individual developers)', '~0.0747 GB; tiny native session files'),
    'cogym_real': (['SALT-NLP/cogym-real-trajectories'], 'CC-BY-SA-4.0', 'real human-agent collaboration trajectories', '~0.0747 GB; 228 sessions'),
    'fable5_cc': (['armand0e/claude-fable-5-claude-code'], 'MIT', 'Claude Code traces of Claude Fable 5', '~0.0751 GB'),
    'libredb_runs': (['libredb/database-agent-runs'], 'MIT', 'database agent runs with ledger events, 39 models', '~0.0823 GB'),
    'livesweagent': (['livesweagent/gpt-5-mini_swebench_verified_traj'], 'MIT', 'mini-swe-agent gpt-5-mini on SWE-bench Verified', '~0.0842 GB'),
    'gptoss_sweagent': (['zanderjiang/gpt-oss-120b-SWE-Agent'], 'Apache-2.0', 'SWE-agent execution traces, GPT-OSS 120B', '~0.0937 GB'),
    'zeek_iscx2017': (['Zenodo-ML/Zeek-Flows-ISCX-IDS-2017'], 'CC-BY-4.0', 'Zeek logs from CIC-IDS-2017 pcaps', '~0.111 GB; mirror of a Zenodo record'),
    'kimi_k2p6_swe': (['MemoryAsModality/swebench-verified-kimi-k2p6-traces'], 'MIT', 'mini-swe-agent Kimi K2.6 on SWE-bench Verified', '~0.118 GB'),
    'clp_hive': ({'url': ['https://zenodo.org/api/records/7094921']}, 'CC-BY-4.0 (Zenodo record)', 'Hive text logs, 24 h', '~0.128 GB; YScope CLP benchmark set; 2.07 GB raw'),
    'trainticket_anomalies': ({'url': ['https://zenodo.org/api/records/6979726']}, 'CC-BY-4.0 (Zenodo record)', 'microservice logs + Jaeger traces + KPIs', '~0.153 GB; train-ticket, 10 anomaly sets'),
    'clp_elasticsearch': ({'url': ['https://zenodo.org/api/records/10516227']}, 'CC-BY-4.0 (Zenodo record)', 'Elasticsearch JSON server logs', '~0.174 GB; YScope CLP benchmark set; 7.98 GB raw'),
    'swesmith_rs': (['AlienKevin/SWE-smith-rs-gpt-5-mini-trajectories', 'AlienKevin/SWE-bench-Multilingual-trajectories'], 'MIT', 'Rust SWE trajectories', '~0.174 GB'),
    'whistleblower': (['harmanjs/whistleblower-or-accomplice-live-sessions'], 'CC-BY-4.0', 'live code-review agent sessions', '~0.181 GB'),
    'tb2_yoonholee': (['yoonholee/terminalbench-trajectories'], 'Apache-2.0', 'Terminal-Bench 2.0 trajectories', '~0.221 GB; benchmark canary risk: drop files with canary GUIDs'),
    'clp_spark_events': ({'url': ['https://zenodo.org/api/records/10516346']}, 'CC-BY-4.0 (Zenodo record)', 'Spark JSON event logs', '~0.222 GB; YScope CLP benchmark set; 1.98 GB raw'),
    'dataclaw_more': (['tillg/dataclaw-tillg', 'athenaresearch/dataclaw', 'sunsun123new/dataclaw-sunsun123new', 'DJTRIXUK/dataclaw-DJTRIXUK', 'GolienHzmsr/dataclaw-GolienHzmsr', 'vaynelee/dataclaw-vaynelee', 'parani01/dataclaw-parani01', 'A99311/my-dataclaw-data', 'woctordho/dataclaw-windows', 'akenove/my-personal-codex-data', 'sinhaankur/my-personal-codex-data', 'wuuski/my-personal-codex-data', 'michaelwaves/my-personal-codex-data', 'wop/my-personal-codex-data', 'xuechengjiang/my-personal-codex-data', 'masterda/my-personal-codex-data', 'REXX-NEW/my-personal-codex-data'], 'MIT (card tag)', 'real Claude Code / Codex sessions (DataClaw exports)', '~0.222 GB; dedupe by session id: introvoyz041 copy of REXX-NEW skipped; 0.083 GB repos identical to dataclaw_pom skipped'),
    'afm_webagent': (['PersonalAILab/AFM-WebAgent-SFT-Dataset'], 'Apache-2.0', 'multi-agent web-agent trajectories', '~0.223 GB'),
    'soc_agent': (['alirezaaminzadeh/soc-agent-traces-100k'], 'Apache-2.0', 'SOC investigation agent traces', '~0.238 GB; synthetic'),
    'nezha_rca': ({'git': 'https://github.com/IntelligentDDS/Nezha', 'paths': ['construct_data', 'rca_data']}, 'MIT (GitHub LICENSE)', 'microservice logs, traces, metrics (OnlineBoutique / TrainTicket)', '~0.34 GB; fault-injection RCA data in repo; ~0.34 GB repo'),
    'omp_sessions': (['allallallal/alosslessdev-dell-optimizer-re-omp-sessions', 'allallallal/alosslessdev-gridcraft-omp-sessions', 'allallallal/alosslessdev-ilce-5000-research-omp-sessions', 'allallallal/alosslessdev-llama.cpp-omp-sessions', 'allallallal/alosslessdev-omp-advisor-consensus-omp-sessions', 'allallallal/alosslessdev-omp-archive-main-omp-sessions', 'allallallal/alosslessdev-omp-peak-gate-main-omp-sessions', 'allallallal/alosslessdev-openrgb-omp-sessions', 'allallallal/alosslessdev-pageflat-omp-sessions', 'allallallal/alosslessdev-panama-postal-codes-omp-sessions', 'allallallal/alosslessdev-pr-backlog-audit-omp-sessions', 'allallallal/alosslessdev-screenshot-app-omp-sessions', 'allallallal/alosslessdev-super-duper-chainsaw-omp-sessions', 'allallallal/alosslessdev-whisper.cpp-omp-sessions', 'allallallal/ejrydhfs-endlessrecording-omp-sessions', 'allallallal/ejrydhfs-j7elte-nura-parity-omp-sessions', 'allallallal/ejrydhfs-k668-re-omp-sessions', 'allallallal/ejrydhfs-lenovo-camera-switch-re-omp-sessions', 'allallallal/ejrydhfs-loquendo-tts7-re-omp-sessions', 'allallallal/ejrydhfs-panama-mining-maps-omp-sessions', 'allallallal/ejrydhfs-pbix-to-superset-converter-omp-sessions', 'allallallal/ejrydhfs-rose-petal-file-importer-omp-sessions', 'allallallal/ejrydhfs-san-miguelito-unmapped-buildings-omp-sessions', 'allallallal/ejrydhfs-sm-g532m-nura-parity-omp-sessions', 'allallallal/fran887-laboratorio-agente-cloud-omp-sessions', 'allallallal/lallolapalooza-archman-es-1-omp-sessions', 'allallallal/lallolapalooza-dragon16-re-omp-sessions', 'allallallal/lallolapalooza-neverclick-re-omp-sessions', 'allallallal/lallolapalooza-poco-f4-camera-re-omp-sessions', 'allallallal/lallolapalooza-poco-f4-gallery-ocr-re-omp-sessions', 'allallallal/lallolapalooza-xiaomi-notes-handwriting-session-omp-sessions'], 'MIT (card tag; untagged repos of the author left out)', 'real oh-my-pi coding-agent sessions', '~0.359 GB; 31 repos of one author'),
    'deepswe_failed': (['talismanic/deepswe-trajs'], 'CC-BY-4.0 (tag; empty card)', 'failed DeepSWE trajectories (zip)', '~0.366 GB; no card text'),
    'webserver_logs_id': ({'url': ['https://zenodo.org/api/records/20001206']}, 'MIT (Zenodo record)', 'real Apache / OpenLiteSpeed access logs', '~0.393 GB; two Indonesian public-sector orgs, anonymised; attack traffic'),
    'proxy_http_traces': (['sammshen/swebench-deepseek-traces', 'sammshen/swebench-deepseek-traces-2', 'sammshen/swebench-deepseek-traces-3', 'sammshen/taubench-gemini-traces', 'sammshen/taubench-sonnet-traces'], 'MIT', 'HTTP request/response logs of agent runs via reverse proxy', '~0.442 GB'),
    'azure_sentinel_samples': ({'git': 'https://github.com/Azure/Azure-Sentinel', 'paths': ['Sample Data']}, 'MIT (GitHub LICENSE)', 'security / cloud log samples (Syslog, CEF, Windows, Azure, AWS, ...)', '~0.548 GB; 1,647 files, 0.55 GB; sparse checkout'),
    'clp_cockroachdb': ({'url': ['https://zenodo.org/api/records/10516387']}, 'CC-BY-4.0 (Zenodo record)', 'CockroachDB JSON logs', '~0.555 GB; YScope CLP benchmark set; 9.79 GB raw'),
    'moonshiner': (['greghavens/kimi-k3-coding-and-debugging-traces', 'greghavens/glm-5.2-coding-and-debugging-traces', 'greghavens/fable-5-coding-and-debugging-traces'], 'CC-BY-4.0', 'coding / tool-use traces of Kimi K3, GLM 5.2, Claude Fable 5', '~0.997 GB; banner png dropped'),
    'lo2_sample': ({'url': ['https://zenodo.org/records/14257989/files/lo2-sample.zip', 'https://zenodo.org/records/14257989/files/README.md']}, 'CC-BY-4.0 (Zenodo record)', 'microservice (Light-OAuth2) container + Locust logs, metrics', '~1.07 GB; file URLs, not the record API (fetch_r5 expects record URLs); full set is lo2_full'),
    'deepresearchgym_logs': (['cx-cmu/deepresearchgym-agentic-search-logs'], 'CC-BY-4.0', '14M+ real agentic search API logs', '~1.21 GB; TSV'),
    'nemotron_terminal_pivot': (['nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1'], "CC-BY-4.0 ('ready for commercial or non-commercial use')", 'terminal-agent RL trajectories', '~1.37 GB'),
    'clp_mongodb': ({'url': ['https://zenodo.org/api/records/11075361']}, 'CC-BY-4.0 (Zenodo record)', 'MongoDB JSON logs', '~1.59 GB; YScope CLP benchmark set; 64.8 GB raw'),
    'ctu_hornet65': ({'url': ['https://zenodo.org/api/records/13920267']}, 'CC-BY-4.0 (Zenodo record)', 'Zeek logs of 9 SSH honeypots, 65 days', '~2.11 GB; network logs'),
    'clp_openstack': ({'url': ['https://zenodo.org/api/records/7094972']}, 'CC-BY-4.0 (Zenodo record)', 'OpenStack text logs, 24 h', '~2.21 GB; YScope CLP benchmark set; 33 GB raw'),
    'lo2v2_logs': ({'url': ['https://zenodo.org/records/18937117/files/light-oauth2-logs.zip']}, 'CC-BY-4.0 (Zenodo record)', 'microservice logs (LO2v2)', '~2.9 GB; logs-only archive of LO2v2 (file URL); full LO2v2.zip is 65.6 GB'),
    'multi_swe_trajs': (['ByteDance-Seed/Multi-SWE-bench_trajs'], 'CC0-1.0', 'all Multi-SWE-bench leaderboard trajectories and logs', '~4.73 GB; zips'),
    'nemotron_agentic': (['nvidia/Nemotron-Agentic-v1'], 'CC-BY-4.0', 'multi-turn tool-use conversations', '~5.79 GB; synthetic'),
    'netpreme_cc': (['netpreme/coding_agent_traces'], 'MIT', 'Claude Code traces (Opus, GPT-oss-120B) with raw texts', '~7.37 GB'),
    'nemotron_terminal': (['nvidia/Nemotron-Terminal-Corpus'], 'CC-BY-4.0', 'terminal-agent SFT trajectories', '~8.2 GB; synthetic'),
    'freeinference': (['harvardMadsys/freeinference_agentic_trace'], 'CC-BY-4.0', 'real gateway traces: 12k sessions, 14 harnesses, 1.2M LLM requests', '~8.93 GB; check that message text (not only hashes) is present before use'),
    'mini_coder_400k': (['ricdomolm/mini-coder-trajs-400k'], 'MIT', 'mini-swe-agent Qwen3-Coder-30B on SWE-smith', '~9.4 GB'),
    'cyberlab_honeynet': ({'url': ['https://zenodo.org/api/records/3687527']}, 'CC-BY-4.0 (Zenodo record)', 'Cowrie honeypot sessions, ~50 nodes, 10 months', '~10 GB; daily json.gz, IPs pseudonymised; attacker payloads'),
    'nocode_trajs': (['NoCode-bench/Trajs'], 'MIT', 'Agentless / agent runs on NoCode-bench', '~10.1 GB; zips'),
    'clp_hadoop_part1': ({'url': ['https://zenodo.org/api/records/7114847']}, 'CC-BY-4.0 (Zenodo record)', 'Hadoop text logs, 5 data nodes', '~21.8 GB; YScope CLP benchmark set; 429 GB raw'),
    'cooperbench_trajs': (['CooperBench/trajectories'], 'MIT', 'CooperBench coop / solo runs incl. .log files', '~27.1 GB; 100k files'),
}
for _k, (_src, _lic, _kind, _note) in R6.items():
    _u = (HF + _src[0]) if isinstance(_src, list) else (_src.get("git") or _src["url"][0])
    TOKENIZER_ONLY[_k] = (_kind, _u, _lic, "", "round 6" + (f"; {len(_src)} repos" if isinstance(_src, list) and len(_src) > 1 else ""), _note)
# Round 7 (2026-12-08): classic system logs for the syslog training group (data/agent_logs/results/syslog_candidates.md;
# approved by ilogs-main). Licences read on the Zenodo record / GitHub LICENSE. Built with build.py's per-source caps and
# strict eval filter (SOURCE_CAP, XF_SOURCES); trained through heldout_eval.SYSLOG_TRAIN_V3. Not included: clp_hadoop_part1
# (keeps report 01's HDFS benchmark clean), NASA / ClarkNet HTTP (licence grant awaits the user), LANL / Zanbil (download forms).
R7 = {
    'beats_fixtures': ({'git': 'https://github.com/elastic/beats', 'paths': ['filebeat/module']}, 'Apache-2.0 (LICENSE.txt: files outside x-pack/)',
                       'Filebeat module test logs (20 modules; auditd and *-expected.json skipped)', '~0.02 GB; sparse checkout'),
    'cam_lds': ({'url': ['https://zenodo.org/api/records/18390560']}, 'CC-BY-4.0 (Zenodo record)',
                'Linux testbed logs: syslog, auth, Apache, cron, apt, Docker, Puppet, mail (audit.log and AttackMate files skipped)', '~7.4 GB zips'),
    'multisource_openstack': ({'url': ['https://zenodo.org/api/records/3549604']}, 'CC-BY-4.0 (Zenodo record)',
                              'OpenStack logs + traces + metrics (TU Berlin)', '~0.65 GB zips'),
}
for _k, (_src, _lic, _kind, _note) in R7.items():
    _u = _src.get("git") or _src["url"][0]
    TOKENIZER_ONLY[_k] = (_kind, _u, _lic, "", "round 7", _note)

# ---------------------------------------------------------------- mix v5 (2026-12-12; user: "a larger corpus ... scaled up ~2x ... vet everything
# for licenses"): tokenizer-only agent sources PROMOTED to training (research/compress/ilogs_research/finetune/heldout_eval.AGENT_TRAIN_V5; mix.py --version v5).
# Nothing new was downloaded: each source is already in TOKENIZER_ONLY with the licence read on its card / LICENSE at download
# time (download.py re-checks the licence tag and the card for canary / no-training text before fetching). Re-checked
# 2026-12-12 against the Hugging Face API licence tag (all public, not gated) and the card text of the aggregated sets: all Apache-2.0,
# MIT, CC-BY-4.0, CC0-1.0, or (coderforge, no repo tag) a permissive licence on every row; no NC, no ShareAlike, no canary request.
# Dropped at this check: ultradata_agent (Apache-2.0 tag, but the card says it aggregates upstream data and that some samples carry no
# redistribution or training rights). Dropped after the eval filter: nemotron_terminal (every scanned document shares windows
# with the AgentTrove64 eval set; results/agent_train_v5_xfilter.json). Dropped after the build: harness_gen, hivetrace, efflora_runs,
# nocode_trajs (mostly sessions without tool calls, which data.Corpus drops) and agentnative (1M tokens left after the eval filter).
# Filters before training: data/agent_logs/agent_train_xfilter.py (strict 32-token fingerprint filter against report 01 eval files,
# rate_pairlogs, enwik9, agenttrove64, the frozen heldout_agent / heldout_syslog / fineweb_val documents, heldout code / json;
# results/agent_train_v5_xfilter.json) and prepare_zip.DROP_TEXT (Wikipedia markers, > 3 Wikipedia links, benchmark canaries).
# source -> (licence and evidence as recorded in TOKENIZER_ONLY, why it was taken)
TRAIN_V5 = {s: (TOKENIZER_ONLY[s][2], TOKENIZER_ONLY[s][1], TOKENIZER_ONLY[s][0]) for s in [
    "agentlogs_rest", "netpreme_cc", "jackrong_cc", "pngwn_pi", "opencode_rollouts", "agentcap",
    "nanoswe", "complexity_trap", "sweagent_rl", "coderforge", "multi_swe_trajs", "mini_coder_400k",
    "tracetrial", "cooperbench_trajs", "cooperbench_qwen9b", "muse_glimmer", "si2ca", "ciabench",
    "kwai_minisweplus", "open_swe", "nemotron_swe", "lego_review",
    "mas_sys", "aos_bench", "redline_codex"]}
_PERMISSIVE = ("Apache-2.0", "MIT", "CC-BY-4.0", "CC0-1.0", "per-row")
assert all(any(p in v[0] for p in _PERMISSIVE) and "SA" not in v[0] and "NC" not in v[0] for v in TRAIN_V5.values())

# ---------------------------------------------------------------- mix v6 (2026-12-13; user: "scale up the data by doubling it again then
# train on that"): 49 more tokenizer-only agent sources proposed for training, before the licence re-check
# (agent_train_v6_licences.py -> results/agent_train_v6_licences.json). Taken from TOKENIZER_ONLY rounds 5 / 6 (already downloaded,
# licence read at download time). Not proposed: the held-out heldout_eval.AGENT sources and their near-copies (swarmworld_repl;
# swesmith_rs, Rust SWE-smith tasks like held-out swe_smith; tau2_monte / tau2_uq / wmo_tau / tau_bench_hist, tau(2)-bench
# transcripts like held-out tau2_results), inferencebench and openrsi_logs (inferencebench is by aisa-group, the authors of the
# blind test cohort researcharena; openrsi_logs runs the same serving-tuning task), mix v5's exclusions (heldout_eval.AGENT_TRAIN_V5
# comment), trajector (ODC-By, not on the agent-source list), small_real_sessions (one repo BSD-3 / mixed tags), and sources with
# under 20% of tokens in sessions with tool calls (data.Corpus drops the rest): yunjue, clasharness, openrsi_logs,
# cooperbench_team, linuxarena, jetbrains_trajs, scientist_world, whistleblower, rrma_lean, chatdev, mimir_traces,
# swegym_openhands, atbench_codex, cybertron2.
TRAIN_V6_CANDIDATES = [
    "pause_swe", "deepswe11", "swe_next", "codex_swebenchpro", "liveclaw", "pupno_rebench", "deepswe_kimi", "share_codex", "mcphunt",
    "mustier_pi", "mindforge", "swe_lite_trace", "dtap", "menvdata", "codetoolsmith", "pankaj_swe", "c2a", "almogtavor", "o1_swe",
    "logitraj", "naturebench", "mcpmark", "agent_risk", "discovery_eval", "sera_lite", "denovoswe", "codex_personal_pom",
    "dataclaw_march", "launchpad", "opentraces", "d3gym", "entity_native", "snmp_agent", "memgpt_calls", "weave_agent",
    "mcp_universe", "mimo_cc", "eto_expert", "fable5_cc", "libredb_runs", "livesweagent", "gptoss_sweagent", "kimi_k2p6_swe",
    "dataclaw_more", "afm_webagent", "soc_agent", "omp_sessions", "moonshiner", "nemotron_agentic"]
# Promoted after the re-check of 2026-12-13 (all 49 repos public, ungated, licence tag MIT / Apache-2.0 / CC-BY-4.0 / CC0-1.0, no
# canary, non-commercial, ShareAlike, research-only or no-training wording on the card, no mention of ResearchArena / aisa-group).
# Dropped at the check: deepswe_kimi (MIT tag but an empty card, as mix v5 dropped tags without a card). Filters before training as
# mix v5 (agent_train_xfilter.py --version v6, with all of researcharena as an extra fingerprint target; prepare_zip.DROP_TEXT).
TRAIN_V6 = {s: (TOKENIZER_ONLY[s][2], TOKENIZER_ONLY[s][1], TOKENIZER_ONLY[s][0]) for s in TRAIN_V6_CANDIDATES if s != "deepswe_kimi"}
assert all(any(p in v[0] for p in _PERMISSIVE) and "SA" not in v[0] and "NC" not in v[0] for v in TRAIN_V6.values())
assert not set(TRAIN_V6) & set(TRAIN_V5) and "researcharena" not in TRAIN_V6 and "inferencebench" not in TRAIN_V6

# ---------------------------------------------------------------- mix v6 syslog (2026-12-13; user: "focus on logs, but try to add diverse log
# data however you can"; approved by the coordinator within the ~31 GB download total). Three more system-log sources for
# heldout_eval.SYSLOG_TRAIN_V6, built with build.py's per-source caps (SOURCE_CAP) and strict eval filter (XF_SOURCES). Per-file
# provenance (URL, bytes, sha1) in raw/<source>/_download_log.json. clp_mongodb is already in R6 (Zenodo record CC-BY-4.0, raw on disk).
# Searched and not added (licence or held-out reasons, data/agent_logs/results/syslog_candidates.md and the v6 report): ghalogs
# (CC-BY-SA), zeek_iscx2017 (upstream CIC-IDS2017 has no licence), ctu_hornet65 / cyberlab_honeynet (SSH-honeypot type, held out),
# lo2_full (same Light-OAuth2 system as lo2v2_logs), clp_hadoop_part1 (report 01 HDFS_2k), Loghub and re-uploads (research only),
# NASA / ClarkNet (user, 2026-12-09), LANL / Zanbil (download forms), AIT-LDS (NC), cam_lds / multisource_openstack (approved in
# round 7; Zenodo answers 403 to every host here), HF search of 50 log / telemetry queries (only small synthetic sets).
R8 = {
    "secrepo_logs": ({"url": ["https://www.secrepo.com/"]}, "CC-BY-4.0 (secrepo.com page footer: 'Creative Commons Attribution 4.0 "
                     "International License'; only the site's own samples, no third-party links)",
                     "MACCDC 2012 Zeek logs (conn, dns, http, files, ssl, smtp, ftp, notice, weird, ...), Snort alerts, squid proxy "
                     "access logs, SCADA Bro logs, the site's own Apache access logs (self.logs)",
                     "~0.7 GB; download.fetch_secrepo; auth.log (SSH brute force), honeypot data and ssh.log not taken"),
    "splunk_attack_data": ({"git": "https://github.com/splunk/attack_data"}, "Apache-2.0 (GitHub LICENSE and README)",
                           "Cisco endpoint / firewall / Duo / SD-WAN, AWS CloudTrail and Security Lake, Azure / Entra, GitHub audit, "
                           "Google Workspace, CrowdStrike, Carbon Black, osquery, Zeek, Suricata, splunkd, kernel and server logs",
                           "<= 5 GB of LFS files (download.fetch_splunk); Windows event / Sysmon / PowerShell, Linux auditd / Sysmon, "
                           "honeypots not taken"),
}
for _k, (_src, _lic, _kind, _note) in R8.items():
    TOKENIZER_ONLY[_k] = (_kind, _src.get("git") or _src["url"][0], _lic, "", "mix v6 syslog", _note)
