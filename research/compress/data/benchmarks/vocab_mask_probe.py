"""Active-vocabulary mask (v15 header idea, report 01b Sec. 10.5): how many bits would an exact renormalization over the token ids
present in a chunk save? v14.1's float model scores the first 2 MB of sessions of a 1 GB probe set at 8,192-token windows; the
present set comes from the first PRESENT_MB megabytes of the same set (hoisted, tokenized as the coder does). Gain per token =
-log2(1 - p(absent ids)); reported against the model's own bits per token. Writes data/benchmarks/results/v15_gb/vocab_mask_<set>.json.
Run: .venv/bin/python data/benchmarks/vocab_mask_probe.py SET [PRESENT_MB]"""
import json, math, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import hoist as H  # noqa: E402
from ilogs_research import versions  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

s = sys.argv[1]; pmb = int(sys.argv[2]) if len(sys.argv) > 2 else 64
V = versions.VERSIONS["ilogs-gpu-v14.1"]
tok = AutoTokenizer.from_pretrained(V["model"])
m = AutoModelForCausalLM.from_pretrained(V["model"], torch_dtype=torch.bfloat16).cuda().eval()
docs = [H.hoist(d.decode("utf-8", "replace"), 64)[0] for d in G.docs(s, pmb << 20)]
ids = tok(docs, add_special_tokens=False)["input_ids"]
present = np.zeros(m.config.vocab_size, dtype=bool)
for t in ids:
    present[np.asarray(t)] = True
nb, sample = 0, []
for t, d in zip(ids, docs):
    sample.append(t); nb += len(d.encode())
    if nb >= 2 << 20:
        break
flat = [x for t in sample for x in t]
absent = torch.from_numpy(~present).cuda()
bits = gain = n = 0.0
W = 8192
with torch.no_grad():
    for a in range(0, len(flat) - 1, W):
        x = torch.tensor([tok.convert_tokens_to_ids("<|endoftext|>")] + flat[a:a + W], device="cuda")[None]
        lp = torch.log_softmax(m(x).logits[0, :-1].float(), -1)
        y = x[0, 1:]
        bits += float(-lp.gather(1, y[:, None]).sum()) / math.log(2)
        pa = lp[:, absent[:lp.shape[1]]].exp().sum(-1).clamp(max=1 - 1e-9)
        gain += float(-torch.log2(1 - pa).sum()); n += len(y)
r = dict(set=s, present_mb=pmb, present_ids=int(present.sum()), vocab=int(m.config.vocab_size), tokens=int(n), bits_per_token=bits / n,
         gain_bits_per_token=gain / n, gain_pct=100 * gain / bits)
print(json.dumps(r))
out = ROOT / "data/benchmarks/results/v15_gb"; out.mkdir(parents=True, exist_ok=True)
json.dump(r, open(out / f"vocab_mask_{s}.json", "w"), indent=1)
