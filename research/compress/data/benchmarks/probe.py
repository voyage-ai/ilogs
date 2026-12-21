"""Probe: speed, ideal-vs-coded bits, and >context behavior for gpt2."""
import time, math, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from ilogs import ArithmeticCoder

torch.set_num_threads(8)
m = AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32).eval()
tok = AutoTokenizer.from_pretrained("gpt2")
coder = ArithmeticCoder(m, tok)
text = open("data/sample_texts/Apache_2k.log").read()[:2000]
ids = tok.encode(text)
print("tokens", len(ids))
with torch.inference_mode():
    lp = m(torch.tensor([[tok.bos_token_id] + ids])).logits[0, :-1].float().log_softmax(-1)
ideal = -lp[torch.arange(len(ids)), torch.tensor(ids)].sum().item() / math.log(2)
t = time.perf_counter(); code = coder.encode(text); te = time.perf_counter() - t
print(f"ideal {ideal:.1f} bits, coded {code.bits} bits, overhead {code.bits-ideal:.1f}; encode {te:.2f}s ({len(ids)/te:.0f} tok/s)")
t = time.perf_counter(); assert coder.decode(code) == text; print(f"decode {time.perf_counter()-t:.2f}s")
long = open("data/sample_texts/Apache_2k.log").read()[:6000]
print("long tokens", len(tok.encode(long)))
try:
    c = coder.encode(long); assert coder.decode(c) == long; print("long ok", c.bits, "bits")
except Exception as e:
    print("long FAILED:", type(e).__name__, str(e)[:150])
