"""Fig. 1's naive baseline: the original gptzip coding loop (jxmorris12/gptzip @ 1c3a8e7: one model forward per token with KV
cache, float32 softmax, integer CDF, range coder), run on one H100 on a small sample of Table 1's inputs, scaled to 1 GB.
No batching, so the time per token does not depend on how much is coded: per GB = model load (once) + time per byte x 10^9
(at the chunk length used). gptzip cannot run past the model context, so inputs are cut into independent chunks of CHUNK
tokens (GPT-2: 1,024 is its limit). Each sampled chunk is zipped; one chunk per part is also unzipped and checked.
gptzip refuses GPU models, so GPUCoder below is its singleton coder with the model on the GPU: each token's input goes to the
GPU and its probabilities come back to the CPU for gptzip's own CDF and range coder (what a direct GPU port of the loop does).
Run: .venv/bin/python data/benchmarks/gptzip_estimate.py MODEL CHUNK [CHUNKS_PER_FILE] [FILES_PER_PART]
Writes data/benchmarks/results/gptzip_estimate/<model>_<chunk>.json."""
import json, os, sys, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from long_bench import inputs, PARTS  # noqa: E402
import gptzip  # noqa: E402

name, chunk = sys.argv[1], int(sys.argv[2])
per_file = int(sys.argv[3]) if len(sys.argv) > 3 else 2
max_files = int(sys.argv[4]) if len(sys.argv) > 4 else 99
TAG = os.environ.get("GZ_TAG")  # result file name when MODEL is a local path


class GPUCoder(gptzip.ArithmeticCoder):
    """gptzip's coder (built on CPU, which its constructor requires), then the model moved to the GPU."""

    def __init__(self, lm, tok):
        super().__init__(lm, tok)
        self.lm = self.lm.cuda()

    def _probs(self, token, cache):
        with torch.inference_mode():
            out = self.lm(input_ids=torch.tensor([[token]], device="cuda"), past_key_values=cache, use_cache=True)
            pdf = out.logits[0, -1].float().softmax(-1).cpu().numpy()
        return pdf, out.past_key_values


t0 = time.time()
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
if model.config.bos_token_id is None:  # Qwen3 base has none: start from <|endoftext|> (gptzip needs a first token)
    model.config.bos_token_id = tok.eos_token_id
coder = GPUCoder(model, tok)
coder.encode("warm up " * 20)
torch.cuda.synchronize(); load_s = time.time() - t0
res = dict(model=name, chunk_tokens=chunk, device=torch.cuda.get_device_name(), load_s=load_s, parts={})
for part in PARTS:
    files = inputs(part, "1m")
    rows = []
    for fi, (fname, raw) in enumerate(sorted(files.items())[:max_files]):
        text = raw.decode("utf-8", "replace")
        ids = tok(text, add_special_tokens=False)["input_ids"]
        starts = [int(k * (len(ids) - chunk) / max(per_file - 1, 1)) for k in range(per_file)] if len(ids) > chunk else [0]
        for k, s in enumerate(starts):
            piece = tok.decode(ids[s:s + chunk - 8])  # a little under the limit: re-tokenizing may add a few tokens
            nb = len(piece.encode())
            torch.cuda.synchronize(); t = time.time(); enc = coder.encode(piece); torch.cuda.synchronize(); z = time.time() - t
            size = len(enc.data) if hasattr(enc, "data") else len(enc)
            r = dict(file=fname, start_token=s, bytes=nb, tokens=len(tok(piece, add_special_tokens=False)["input_ids"]), size=size, zip_s=z)
            if fi == 0 and k == 0:  # unzip one chunk per part, checked
                t = time.time(); dec = coder.decode(enc); torch.cuda.synchronize(); r["unzip_s"] = time.time() - t; r["roundtrip"] = dec == piece
            rows.append(r); print(part, r, flush=True)
    nb = sum(r["bytes"] for r in rows); z = sum(r["zip_s"] for r in rows)
    u1 = [r for r in rows if "unzip_s" in r]
    res["parts"][part] = dict(rows=rows, bytes=nb, ratio=nb / sum(r["size"] for r in rows),
                              zip_s_per_GB=load_s + z / nb * 1e9,
                              unzip_s_per_GB=load_s + sum(r["unzip_s"] for r in u1) / sum(r["bytes"] for r in u1) * 1e9,
                              tok_per_s=sum(r["tokens"] for r in rows) / z, roundtrip=all(r["roundtrip"] for r in u1))
    print(part, {k: v for k, v in res["parts"][part].items() if k != "rows"}, flush=True)
out = ROOT / "data/benchmarks/results/gptzip_estimate"; out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / f"{TAG or name.rstrip('/').split('/')[-1]}_{chunk}.json", "w"), indent=1)
