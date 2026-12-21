"""Per-step time split of the vectorized unzip (xfast.py): forward / logits / search / take, at several batch sizes.

    python xplat/prof_fast.py mps [B ...]     # default B = 1 8 32 64; context 256 tokens prefilled, 8 timed steps
"""
import os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xfast  # noqa: E402
from intmodel import IntModel  # noqa: E402

dev = sys.argv[1]
Bs = [int(x) for x in sys.argv[2:]] or [1, 8, 32, 64]
m = IntModel(dev, path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"), attn=os.environ.get("XATTN"))
print("attention mode", m.attn)


def sync():
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


for B in Bs:
    cache = m.new_cache(B, 300)
    g = torch.Generator().manual_seed(0)
    m.prefill(torch.randint(0, 150000, (B, 256), generator=g).to(m.dev), cache)
    cur = torch.full((B,), 13, dtype=torch.int64, device=m.dev)
    dec = xfast.VecDecoder([bytes(range(256)) * 4] * B, m.dev)
    act = torch.ones(B, dtype=torch.bool, device=m.dev)
    tt = dict(forward=0.0, logits=0.0, search=0.0, take=0.0)
    n = 8
    for i in range(n + 1):
        sync(); t0 = time.time()
        h = m.forward(cur[:, None], cache); sync(); t1 = time.time()
        lg = m.logits(h[:, -1]); sync(); t2 = time.time()
        w, off = dec.window()
        s, lo, hi = xfast.search(lg, m.exp_cdf, w, off, m.generic); sync(); t3 = time.time()
        dec.take(lo, hi, act); sync(); t4 = time.time()
        cur = s
        if i:
            for k, v in zip(tt, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
                tt[k] += v / n
    tot = sum(tt.values())
    print(f"{dev} B={B}: " + " ".join(f"{k} {v * 1000:.1f}" for k, v in tt.items()) + f" | step {tot * 1000:.1f} ms, "
          f"{B / tot:.0f} tokens/s", flush=True)
