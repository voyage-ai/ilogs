"""Speed: gptzip (orig) vs ilogs sequential vs induction lookup coding.

Every result is round-trip verified. gptzip (orig) cannot exceed the model
context (it crashes past 1024 GPT-2 tokens), so it only runs on --short.
Usage: python data/benchmarks/speed.py --bytes 2000 --orig ; python data/benchmarks/speed.py --bytes 8000
"""
import argparse, json, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import ilogs

try:  # the original: pip install git+https://github.com/jxmorris12/gptzip@1c3a8e7
    import gptzip
except ImportError:
    gptzip = None

ap = argparse.ArgumentParser()
ap.add_argument("--bytes", type=int, default=2000)
ap.add_argument("--model", default="gpt2")
ap.add_argument("--orig", action="store_true", help="include gptzip (orig)")
ap.add_argument("--induction-lookup", type=int, nargs="+", default=[8, 16])
ap.add_argument("--out", required=True)
args = ap.parse_args()

torch.set_num_threads(4)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
tok = AutoTokenizer.from_pretrained(args.model)

def timed(fn, *a):
    t = time.perf_counter(); r = fn(*a); return r, time.perf_counter() - t

configs = []
if args.orig:
    c = gptzip.ArithmeticCoder(model, tok)
    configs.append(("gptzip (orig)", lambda s, c=c: c.encode(s), lambda d, c=c: c.decode(d), lambda d: len(d.data)))
for k in [0] + args.induction_lookup:
    c = ilogs.ArithmeticCoder(model, tok, induction_lookup=k)
    name = "ilogs sequential" if k == 0 else f"ilogs induction lookup K={k}"
    configs.append((name, c.compress, c.decompress, len))

rows = []
files = sorted(Path("data/sample_texts").glob("*.log"))
for f in files:
    text = f.read_bytes()[: args.bytes].decode("utf-8", "ignore")
    row = {"file": f.name, "bytes": len(text.encode()), "tokens": len(tok.encode(text))}
    for name, enc, dec, size in configs:
        code, te = timed(enc, text)
        back, td = timed(dec, code)
        row[name] = {"size": size(code), "enc_s": round(te, 2), "dec_s": round(td, 2), "roundtrip": back == text}
    rows.append(row)
    print(json.dumps(row), flush=True)
Path(args.out).write_text(json.dumps({"model": args.model, "rows": rows}, indent=1))
