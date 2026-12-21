"""Stock torch CPU ops vs row count: for each op and shape [T, D], how many single rows (x[i:i+1]) and 16-row slices
give a result different from the same rows of the full [T, D] call (exactness of the elementwise / row-reduction ops
that ilogs.cpu.invariant replaces). Writes data/benchmarks/results/invariant_ops_probe.json.
Usage: .venv/bin/python data/benchmarks/invariant_ops_probe.py
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

OPS = {"silu": F.silu, "sigmoid": torch.sigmoid, "exp": torch.exp, "softplus": F.softplus,
       "gelu_tanh": lambda x: F.gelu(x, approximate="tanh"), "cos": torch.cos,
       "rmsnorm": lambda x: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6),
       "layernorm": lambda x: F.layer_norm(x, x.shape[-1:]), "softmax": lambda x: x.softmax(-1)}
out = {"script": "data/benchmarks/invariant_ops_probe.py", "results": []}
for th in (1, 4, 8):
    torch.set_num_threads(th)
    for D in (64, 128, 1024, 3584):
        for T in (40, 200, 640, 2048):
            torch.manual_seed(0)
            x = torch.randn(T, D) * 3
            for name, f in OPS.items():
                full = f(x)
                rows = sum(not torch.equal(f(x[i:i + 1]), full[i:i + 1]) for i in range(T))
                blocks = sum(not torch.equal(f(x[i:i + 16]), full[i:i + 16]) for i in range(0, T - 15, 16))
                if rows or blocks:
                    out["results"].append(dict(threads=th, D=D, T=T, op=name, rows_differ=rows, blocks16_differ=blocks))
                    print(out["results"][-1], flush=True)
Path("data/benchmarks/results/invariant_ops_probe.json").write_text(json.dumps(out, indent=1))
