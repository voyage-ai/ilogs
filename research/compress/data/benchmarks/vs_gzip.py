"""Compare ilogs (GPT-2 + arithmetic coding) with gzip, bz2 and xz.

Sizes are full serialized outputs (container headers included), and every
LM result is verified by a full decompress round trip.
Usage: python data/benchmarks/vs_gzip.py [--bytes 8000] [--streams 1 4 16]
"""
import argparse, bz2, gzip, json, lzma, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ilogs import ArithmeticCoder

ap = argparse.ArgumentParser()
ap.add_argument("--bytes", type=int, default=8000)
ap.add_argument("--streams", type=int, nargs="+", default=[1, 4, 16])
ap.add_argument("--model", default="gpt2")
ap.add_argument("--keep", type=int, default=None)
ap.add_argument("--match", action="store_true")
ap.add_argument("--files", nargs="+", default=None)
ap.add_argument("--out", default="data/benchmarks/results/vs_gzip.json")
args = ap.parse_args()

torch.set_num_threads(4)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
tok = AutoTokenizer.from_pretrained(args.model)
coder = ArithmeticCoder(model, tok, keep=args.keep, match=args.match)

files = [Path(f) for f in args.files] if args.files else sorted(Path("data/sample_texts").glob("*.log"))
rows = []
for f in files:
    raw = f.read_bytes()[: args.bytes]
    text = raw.decode("utf-8", errors="ignore")
    raw = text.encode()
    n_tok = len(tok.encode(text))
    row = {"file": f.name, "bytes": len(raw), "tokens": n_tok,
           "gzip": len(gzip.compress(raw, 9, mtime=0)),
           "bz2": len(bz2.compress(raw, 9)),
           "xz": len(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME))}
    for s in args.streams:
        t0 = time.perf_counter(); data = coder.compress(text, streams=s); t1 = time.perf_counter()
        ok = coder.decompress(data) == text; t2 = time.perf_counter()
        row[f"lm_s{s}"] = len(data)
        row[f"lm_s{s}_enc_s"] = round(t1 - t0, 2)
        row[f"lm_s{s}_dec_s"] = round(t2 - t1, 2)
        row[f"lm_s{s}_roundtrip"] = ok
    rows.append(row)
    print(json.dumps(row), flush=True)
Path(args.out).write_text(json.dumps({"model": args.model, "window": coder.window,
                                      "keep": coder.keep, "match": coder.match, "rows": rows}, indent=1))
