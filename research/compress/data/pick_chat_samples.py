"""Pick the chat sessions of report 01 Tables 5-6 (the 10k sets of data/benchmarks/datasets.py): from each dataset's 20-session
sample (data/{swe_chat,pairlogs}/sample, built by convert.py from that dataset's SAMPLE_AGENTS only), one session per sample
agent, the one closest to 24 KB among those of at least 20,000 bytes (the benchmark codes the first 10,000 bytes; zstd's
dictionary is trained on the bytes after them). Writes data/sample_texts/<dataset>_<agent>.jsonl and removes that dataset's
other files there.
Run: .venv/bin/python data/pick_chat_samples.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "sample_texts"
TARGET, MIN = 24_000, 20_000

for ds in ("swe_chat", "pairlogs"):
    agents = json.loads((HERE / ds / "stats.json").read_text())["sample_agents"]
    by_agent = {}
    for p in sorted((HERE / ds / "sample").glob("*.jsonl")):
        agent, size = json.loads(p.open().readline())["agent"], p.stat().st_size
        if size >= MIN:
            by_agent.setdefault(agent, []).append((abs(size - TARGET), p.name, p))
    for old in OUT.glob(f"{ds}_*.jsonl"):
        old.unlink()
    for agent in agents:
        _, name, p = min(by_agent[agent])
        dst = OUT / f"{ds}_{agent.lower().replace(' ', '_')}.jsonl"
        dst.write_bytes(p.read_bytes())
        print(f"{ds:9s} {agent:12s} {name} {p.stat().st_size:,} bytes -> {dst.name}")
