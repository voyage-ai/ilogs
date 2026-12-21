"""Distinct Qwen token ids present as text grows to 1 GB: enwik9 (first 10^9 bytes) and agent logs (PairLogs sessions, then
data/agent_logs files in sorted order). Counts at 16, 64, 256 and 1,000 MB; the compact (packed) head would cost ~ present / V."""
import sys, json, glob, os
from transformers import AutoTokenizer
import numpy as np
tok = AutoTokenizer.from_pretrained("/data20/chandan.singh/runs/lp03_ft/v20l14_heal/merged")
V = len(tok); MARKS = [16e6, 64e6, 256e6, 1e9]; out = {}
def stream(name):
    if name == "enwik9":
        f = open("/data20/chandan.singh/hutter/enwik9/enwik9", "rb")
        while (b := f.read(1 << 22)):
            yield b
    else:
        fs = sorted(glob.glob("/data20/chandan.singh/data/pairlogs/sessions/*.jsonl")) + sorted(glob.glob("/data20/chandan.singh/data/agent_logs/**/*.jsonl", recursive=True))
        for p in fs:
            b = open(p, "rb").read()
            for i in range(0, len(b), 1 << 22):
                yield b[i:i + (1 << 22)]
for name in ("agent_logs", "enwik9"):
    seen = np.zeros(V + 1024, bool); n = 0; mi = 0; out[name] = []
    for b in stream(name):
        seen[np.fromiter(tok(b.decode("utf-8", "replace"))["input_ids"], np.int64)] = True; n += len(b)
        while mi < len(MARKS) and n >= MARKS[mi]:
            out[name].append((int(MARKS[mi] / 1e6), int(seen.sum()))); print(name, out[name][-1], flush=True); mi += 1
        if mi == len(MARKS):
            break
    if mi < len(MARKS):
        out[name].append((round(n / 1e6), int(seen.sum()))); print(name, "end", out[name][-1], flush=True)
out["V"] = V
json.dump(out, open("data/benchmarks/results/v17_engine/vocab_growth.json", "w"), indent=1)
