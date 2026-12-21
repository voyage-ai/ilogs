"""Download a reproducible subset of zanwenfu/PairLogs (gated: accept the terms on its Hugging Face page; uses HF_TOKEN).
Aider is skipped. For each other source, the K smallest conversations/<source>/ shards (all of openhands-feedback, which
is 6 MB) and the data/<source>/ shards with the same names (session metadata). Raw files go to
/data20/chandan.singh/data/pairlogs/raw (not the repo).
Run: env -u HF_HUB_CACHE HF_HOME=/data20/chandan.singh/.cache/huggingface .venv/bin/python data/pairlogs/download.py
"""
import collections
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

REPO, RAW, K = "zanwenfu/PairLogs", Path("/data20/chandan.singh/data/pairlogs/raw"), 3
SOURCES = ["openhands-feedback", "specstory", "dataclaw", "entire"]  # aider dropped

info = HfApi().dataset_info(REPO, files_metadata=True)
by = collections.defaultdict(list)
names = {s.rfilename: s.size for s in info.siblings}
for f, size in names.items():
    parts = f.split("/")
    if len(parts) >= 3 and parts[0] == "conversations" and parts[1] in SOURCES:
        by[parts[1]].append((size, f))
total = 0
for src in SOURCES:
    shards = sorted(by[src]) if src == "openhands-feedback" else sorted(by[src])[:K]
    for size, f in shards:
        hf_hub_download(REPO, f, repo_type="dataset", local_dir=RAW); total += size
        meta = "data/" + f[len("conversations/"):]
        if meta in names:
            hf_hub_download(REPO, meta, repo_type="dataset", local_dir=RAW); total += names[meta]
    print(src, len(shards), "conversation shards")
for f in ("README.md", "LICENSE.md"):
    hf_hub_download(REPO, f, repo_type="dataset", local_dir=RAW)
print(f"{total / 1e6:.0f} MB")
