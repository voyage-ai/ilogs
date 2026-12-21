"""gptzip with its own batched API (audit tweak, data/benchmarks/results/baseline_audit.md): the same model, chunking, fp32
probabilities and range coder as data/benchmarks/gptzip_estimate.py, but chunks are coded B at a time with gptzip's
ArithmeticCoder.encode_batch / decode_batch (jxmorris12/gptzip @ 1c3a8e7: one forward per step for all rows, the "compact-fp32-v1"
batch profile; the batch frame is what gets stored). gptzip_estimate.py used the singleton loop (encode / decode), one forward
per token. The model is moved to the GPU after gptzip's CPU-only constructor check, as in gptzip_estimate.py.
Per part: the first FILES inputs are cut into chunks of CHUNK-8 tokens; the first NB batches of B chunks per input are zipped
and unzipped (token round trip and text round trip checked). per GB = load + (zip or unzip seconds / bytes coded) x 1e9.
Run: .venv/bin/python data/benchmarks/gptzip_batch.py MODEL CHUNK B [NB] [FILES]
Writes data/benchmarks/results/gptzip_estimate/<model>_<chunk>_batch<B>.json (schema of gptzip_estimate.py + tweak, note)."""
import json, os, sys, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from long_bench import inputs, PARTS  # noqa: E402
import gptzip  # noqa: E402

name, chunk, B = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
NB = int(sys.argv[4]) if len(sys.argv) > 4 else 1
FILES = int(sys.argv[5]) if len(sys.argv) > 5 else 1
TAG = os.environ.get("GZ_TAG")

_sel = DynamicCache.batch_select_indices
DynamicCache.batch_select_indices = lambda self, idx: _sel(self, idx.to("cuda"))  # gptzip passes CPU indices (CPU-only codec)


class GPUCoder(gptzip.ArithmeticCoder):
    def __init__(self, lm, tok):
        super().__init__(lm, tok)
        self.lm = self.lm.cuda()

    def _probs_batch(self, tokens, cache):
        with torch.inference_mode():
            out = self.lm(input_ids=torch.tensor(tokens, device="cuda").reshape(-1, 1), past_key_values=cache, use_cache=True)
            pdfs = out.logits[:, -1].float().softmax(-1).cpu().numpy()
        return pdfs, out.past_key_values


t0 = time.time()
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
if model.config.bos_token_id is None:
    model.config.bos_token_id = tok.eos_token_id
coder = GPUCoder(model, tok)
w = [tok.encode("warm up " * 20, add_special_tokens=False)] * 2
assert coder.decode_batch(coder.encode_batch(w)) == w
torch.cuda.synchronize(); load_s = time.time() - t0
mname = TAG or name.rstrip('/').split('/')[-1]
res = dict(model=name, chunk_tokens=chunk, batch=B, device=torch.cuda.get_device_name(), load_s=load_s, parts={},
           tweak="gptzip_batch", note=f"gptzip's own encode_batch / decode_batch with {B} chunks per batch (gptzip_estimate.py: singleton loop); same model, chunks, fp32 and coder",
           slurm_job=os.environ.get("SLURM_JOB_ID"))
L = chunk - 8
for part in PARTS:
    rows = []
    for fname, raw in sorted(inputs(part, "1m").items())[:FILES]:
        text = raw.decode("utf-8")
        ids = tok(text, add_special_tokens=False)["input_ids"]
        seqs = [ids[i:i + L] for i in range(0, len(ids), L)]
        for bi in range(min(NB, -(-len(seqs) // B))):
            batch = seqs[bi * B:(bi + 1) * B]
            nb = len(tok.decode(sum(batch, [])).encode())
            torch.cuda.synchronize(); t = time.time(); fr = coder.encode_batch(batch); torch.cuda.synchronize(); z = time.time() - t
            size = sum(len(c.data) for c in fr.codes)
            t = time.time(); back = coder.decode_batch(fr); torch.cuda.synchronize(); u = time.time() - t
            r = dict(file=fname, batch_index=bi, rows=len(batch), bytes=nb, tokens=sum(map(len, batch)), size=size, zip_s=z, unzip_s=u,
                     roundtrip=back == batch and tok.decode(sum(back, [])) == tok.decode(sum(batch, [])),
                     peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9)
            rows.append(r); print(part, r, flush=True)
    nb = sum(r["bytes"] for r in rows)
    res["parts"][part] = dict(rows=rows, bytes=nb, ratio=nb / sum(r["size"] for r in rows),
                              zip_s_per_GB=load_s + sum(r["zip_s"] for r in rows) / nb * 1e9,
                              unzip_s_per_GB=load_s + sum(r["unzip_s"] for r in rows) / nb * 1e9,
                              tok_per_s=sum(r["tokens"] for r in rows) / sum(r["zip_s"] for r in rows), roundtrip=all(r["roundtrip"] for r in rows))
    print(part, {k: v for k, v in res["parts"][part].items() if k != "rows"}, flush=True)
    out = ROOT / "data/benchmarks/results/gptzip_estimate"
    json.dump(res, open(out / f"{mname}_{chunk}_batch{B}.json", "w"), indent=1)
