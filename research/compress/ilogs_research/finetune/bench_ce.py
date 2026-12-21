"""Cross-entropy kernel micro-benchmark for the fine-tune (report 02 Sec. 4): the chunked fused CE of qwen3.py (bf16
logits matmul, compiled softmax / gradient pass, gradient matmul; dL/dh computed in the forward) against quack's
scaled-exp linear cross-entropy (GEMM with a fused log-sum-exp epilogue, SM90), on one training step's tokens
(3 rows of 16,512) with Qwen3-0.6B's tied embedding (V = 151,936, d = 1,024). Prints time, loss and gradient agreement.
Run on 1 GPU: .venv/bin/python -m ilogs_research.finetune.bench_ce
"""
import json, os

import torch

from ilogs_research.finetune.bench_attn import timeit
from ilogs_research.finetune.qwen3 import FusedCE


def main():
    from quack.linear_cross_entropy import scaled_exp_linear_cross_entropy, scaled_exp_lce_supported
    torch.manual_seed(0)
    N, d, V = 3 * 16512, 1024, 151936
    W = (torch.randn(V, d, device="cuda") * 0.02).to(torch.bfloat16)
    h = torch.randn(N, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = torch.randint(0, V, (N,), device="cuda"); y[::50] = -100
    res = {}
    for name, chunk, fn in (("ours_4128", 4128, lambda c: FusedCE.apply(h, W, y, c)),
                            ("ours_8192", 8192, lambda c: FusedCE.apply(h, W, y, c)),
                            ("quack_4096", 4096, lambda c: scaled_exp_linear_cross_entropy(h, W, y, c, reduction="sum")),
                            ("quack_8192", 8192, lambda c: scaled_exp_linear_cross_entropy(h, W, y, c, reduction="sum"))):
        if name.startswith("quack") and not scaled_exp_lce_supported(h, W, chunk, "sum"):
            res[name] = "unsupported"; continue
        h.grad = None
        loss = fn(chunk); loss.backward()
        g = h.grad.float().clone()
        def step():
            h.grad = None
            fn(chunk).backward()
        t = timeit(step, n=10)
        res[name] = dict(ms=t * 1e3, loss=float(loss), grad=g)
        print(name, f"{t * 1e3:.2f} ms loss {float(loss):.2f}", flush=True)
    ref = res["ours_4128"]
    out = {}
    for k, v in res.items():
        if isinstance(v, dict):
            out[k] = dict(ms=v["ms"], loss_rel_diff=abs(v["loss"] - ref["loss"]) / ref["loss"],
                          grad_rel_err=float((v["grad"] - ref["grad"]).norm() / ref["grad"].norm()))
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
