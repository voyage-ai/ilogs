import time, torch, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from ilogs import _native
from ilogs.cpu._range import Encoder
m = AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32).eval()
tok = AutoTokenizer.from_pretrained("gpt2")
ids = tok.encode(open("data/sample_texts/Apache_2k.log").read()[:1500])[:300]
def run(threads, batch=1):
    torch.set_num_threads(threads)
    cache=None; t=time.perf_counter()
    with torch.inference_mode():
        for i in ids:
            out = m(input_ids=torch.tensor([[i]]*batch), past_key_values=cache, use_cache=True); cache=out.past_key_values
            p = out.logits[:, -1].float().softmax(-1).numpy()
    return (time.perf_counter()-t)/len(ids)*1e3
for th in [1,2,4,8]: print(f"threads={th}: {run(th):.2f} ms/step")
torch.set_num_threads(4)
for b in [1,4,16,64]: print(f"batch={b}: {run(4,b):.2f} ms/step -> {run(4,b)/b:.3f} ms/token")
pdf = np.random.dirichlet(np.ones(50257)).astype(np.float32); e=Encoder()
t=time.perf_counter()
for _ in range(1000): e.encode_pdf(pdf, 123)
print(f"native encode_pdf: {(time.perf_counter()-t):.3f} ms/call")
t=time.perf_counter()
for _ in range(1000): _native.build_cdf(pdf)
print(f"native build_cdf (decode path): {(time.perf_counter()-t):.3f} ms/call")
# bit-identity of full forward vs incremental
with torch.inference_mode():
    full = m(torch.tensor([ids])).logits[0].float().softmax(-1)
    cache=None; inc=[]
    for i in ids:
        out=m(input_ids=torch.tensor([[i]]), past_key_values=cache, use_cache=True); cache=out.past_key_values; inc.append(out.logits[0,-1].float().softmax(-1))
    inc=torch.stack(inc)
print("full==incremental bitwise:", torch.equal(full, inc), "max abs diff", (full-inc).abs().max().item())
