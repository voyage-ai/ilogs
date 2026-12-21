"""Fig. 1's gptzip baseline on the Mac GPU (MPS): data/benchmarks/gptzip_estimate.py with the model on "mps" instead of "cuda"
(the same gptzip @ 1c3a8e7 coding loop: one forward per token with KV cache, float32 softmax, probabilities back to the CPU for
gptzip's CDF and range coder). Inputs: the 1 MB sets exported on Linux (long_bench.inputs(part, "1m"): <inputs>/<part>/<file>
and _order.json), sorted by name as there. One chunk per part by default (MPS is slower than the H100), zipped and unzipped.
Run: python xplat/mac_gptzip.py MODEL CHUNK INPUTS OUTDIR [CHUNKS_PER_FILE] [FILES_PER_PART]"""
import json, os, sys, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import gptzip

name, chunk, inp, outd = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
per_file = int(sys.argv[5]) if len(sys.argv) > 5 else 1
max_files = int(sys.argv[6]) if len(sys.argv) > 6 else 1
DEV = "mps"


def sync():
    torch.mps.synchronize()


class MPSCoder(gptzip.ArithmeticCoder):
    def __init__(self, lm, tok):
        super().__init__(lm, tok)
        self.lm = self.lm.to(DEV)

    def _probs(self, token, cache):
        with torch.inference_mode():
            out = self.lm(input_ids=torch.tensor([[token]], device=DEV), past_key_values=cache, use_cache=True)
            pdf = out.logits[0, -1].float().softmax(-1).cpu().numpy()
        return pdf, out.past_key_values


t0 = time.time()
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
if model.config.bos_token_id is None:
    model.config.bos_token_id = tok.eos_token_id
coder = MPSCoder(model, tok)
coder.encode("warm up " * 20)
sync(); load_s = time.time() - t0
res = dict(model=name, chunk_tokens=chunk, device="mps", load_s=load_s, parts={})
for part in ("enwik8", "pairlogs"):
    names = json.load(open(inp / part / "_order.json"))
    files = {n: (inp / part / n).read_bytes() for n in names}
    rows = []
    for fi, (fname, raw) in enumerate(sorted(files.items())[:max_files]):
        text = raw.decode("utf-8", "replace")
        ids = tok(text, add_special_tokens=False)["input_ids"]
        starts = [int(k * (len(ids) - chunk) / max(per_file - 1, 1)) for k in range(per_file)] if len(ids) > chunk else [0]
        for k, s in enumerate(starts):
            piece = tok.decode(ids[s:s + chunk - 8])
            nb = len(piece.encode())
            sync(); t = time.time(); enc = coder.encode(piece); sync(); z = time.time() - t
            size = len(enc.data) if hasattr(enc, "data") else len(enc)
            r = dict(file=fname, start_token=s, bytes=nb, tokens=len(tok(piece, add_special_tokens=False)["input_ids"]), size=size, zip_s=z)
            if fi == 0 and k == 0:
                t = time.time(); dec = coder.decode(enc); sync(); r["unzip_s"] = time.time() - t; r["roundtrip"] = dec == piece
            rows.append(r); print(part, r, flush=True)
    nb = sum(r["bytes"] for r in rows); z = sum(r["zip_s"] for r in rows)
    u1 = [r for r in rows if "unzip_s" in r]
    res["parts"][part] = dict(rows=rows, bytes=nb, ratio=nb / sum(r["size"] for r in rows),
                              zip_s_per_GB=load_s + z / nb * 1e9,
                              unzip_s_per_GB=load_s + sum(r["unzip_s"] for r in u1) / sum(r["bytes"] for r in u1) * 1e9,
                              tok_per_s=sum(r["tokens"] for r in rows) / z, roundtrip=all(r["roundtrip"] for r in u1))
    print(part, {k: v for k, v in res["parts"][part].items() if k != "rows"}, flush=True)
outd.mkdir(parents=True, exist_ok=True)
json.dump(res, open(outd / f"{os.environ.get('GZ_TAG') or name.rstrip('/').split('/')[-1]}_{chunk}.json", "w"), indent=1)
