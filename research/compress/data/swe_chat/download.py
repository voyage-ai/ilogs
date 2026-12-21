"""Download a reproducible subset of SALT-NLP/SWE-chat (gated: accept the terms on its Hugging Face page; uses HF_TOKEN).
sessions.parquet plus N transcripts (transcripts/<id>.jsonl) of at most MAX_BYTES each, seed 0, spread evenly over size
quantiles. Raw files go to /data20/chandan.singh/data/swe_chat/raw (not the repo).
Run: env -u HF_HUB_CACHE HF_HOME=/data20/chandan.singh/.cache/huggingface .venv/bin/python data/swe_chat/download.py
"""
import json, random
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

REPO, RAW, N, MAX_BYTES = "SALT-NLP/SWE-chat", Path("/data20/chandan.singh/data/swe_chat/raw"), 300, 1_000_000

info = HfApi().dataset_info(REPO, files_metadata=True)
files = sorted((s.size, s.rfilename) for s in info.siblings if s.rfilename.startswith("transcripts/") and s.size and s.size <= MAX_BYTES)
rng = random.Random(0)
step = len(files) / N
picked = [files[int(i * step) + rng.randrange(max(1, int(step)))][1] for i in range(N)]
hf_hub_download(REPO, "sessions.parquet", repo_type="dataset", local_dir=RAW)
for f in picked:
    hf_hub_download(REPO, f, repo_type="dataset", local_dir=RAW)
(RAW / "picked.json").write_text(json.dumps(picked, indent=0))
print(f"{len(picked)} transcripts of {len(files)} under {MAX_BYTES:,} bytes;", sum(s for s, f in files if f in set(picked)) / 1e6, "MB")
