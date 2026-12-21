"""Describe the PairLogsLong sessions (data/benchmarks/datasets.py, dataset pairlogs_long; report 01 Sec. 1): per session the agent,
repository, bytes, JSONL lines, SmolLM2-135M tokens, user messages, wall-clock span, models, line kinds and their byte shares, and
the top tools. Writes data/pairlogs/long_stats.json.
Run: env -u HF_HUB_CACHE HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 .venv/bin/python data/pairlogs/long_stats.py
"""
import json, sys, collections
from datetime import datetime
from pathlib import Path
sys.path.insert(0, 'data/benchmarks')
from datasets import DATASETS
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
out = []
for f in DATASETS["pairlogs_long"][1]:
    raw = Path(f).read_bytes(); lines = raw.decode().splitlines()
    h = json.loads(lines[0]); rows = [json.loads(l) for l in lines[1:]]
    kinds = collections.Counter(r["type"] for r in rows)
    users = [r for r in rows if r["type"] == "message" and r.get("role") == "user"]
    ts = [datetime.fromisoformat(r["timestamp"].replace("Z", "+00:00")) for r in rows if r.get("timestamp")]
    # bytes by kind
    kb = collections.Counter()
    for l, r in zip(lines[1:], rows): kb[r["type"]] += len(l.encode()) + 1
    ntok = len(tok(raw.decode(), add_special_tokens=False)["input_ids"])
    out.append(dict(file=Path(f).name, agent=h["agent"], repo=h["repo"], source=h["source"], bytes=len(raw), lines=len(lines), tokens=ntok,
                    user_msgs=len(users), kinds=dict(kinds.most_common()), bytes_by_kind={k: v for k, v in kb.most_common()},
                    span_h=round((max(ts) - min(ts)).total_seconds() / 3600, 2), start=min(ts).isoformat()[:16],
                    models=sorted({r["model"] for r in rows if r.get("model")}),
                    tools=collections.Counter(r.get("tool_name") for r in rows if r["type"] == "tool_call").most_common(5),
                    max_line=max(len(l.encode()) for l in lines)))
Path("data/pairlogs/long_stats.json").write_text(json.dumps(out, indent=1))
for o in out:
    print({k: o[k] for k in ("file", "agent", "repo", "bytes", "lines", "tokens", "user_msgs", "span_h", "start", "models", "max_line")})
    print("   kinds", o["kinds"]); print("   bytes", {k: round(v / o["bytes"], 3) for k, v in o["bytes_by_kind"].items()}); print("   tools", o["tools"])
