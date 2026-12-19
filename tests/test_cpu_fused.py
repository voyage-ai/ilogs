"""ilogs/mac/cpu_fused.py is the same integer program as the CPU engine's eager ops (cpu.py, iv2 / iv3): run its functions
uncompiled (fast) in place of the eager ops and compare every output. Compiled vs eager is checked at run time
(cpu.IV2CPU._try_fused) and by the CPU self-test."""
import os

import numpy as np
import pytest
import torch

MODELS = ["/data20/chandan.singh/models/ilogs-lm/model.safetensors",
          "/data20/chandan.singh/models/ilogs-lm-long/model.safetensors"]


@pytest.mark.parametrize("S", [1, 3])
@pytest.mark.parametrize("path", MODELS)
def test_fused_functions_equal_eager(path, S, monkeypatch):
    """S = 1: one row, one slot, one key in the first step (the padded calls of cpu_fused.Fused)"""
    if not os.path.exists(path):
        pytest.skip("model files not here")
    from ilogs.mac import cpu, cpu_fused as F, iv2
    monkeypatch.setattr(torch, "compile", lambda f, **kw: f)        # the plain functions
    m = iv2.load_model(path, "cpu")
    e = cpu.IV2CPU(m)
    rng = np.random.default_rng(0)
    Vid = getattr(m, "Vid", m.V)
    present = np.zeros(Vid, dtype=bool)
    present[rng.choice(m.V, 3000, replace=False)] = True
    if getattr(m, "pairs", None):
        present[m.pbase:] = True
    e.set_vpack(present)
    ids = torch.from_numpy(np.flatnonzero(present).astype(np.int64))
    fz = F.Fused(m)
    g = torch.Generator().manual_seed(0)
    E = 6
    res = []
    for f in (None, fz):
        g.manual_seed(0)
        c = e.new_rcache(S, 96, 40)
        e._fz = None
        outs = []
        for p0, n in ((0, 1), (1, 39), (40, 30), (70, E)):                  # prefill, then a step over cached keys
            tok = ids[torch.randint(0, ids.numel(), (S * n,), generator=g)]
            x = e._step_rows(tok, torch.arange(S).repeat_interleave(n), torch.arange(p0, p0 + n).repeat(S), c, f)
            outs.append(x)
        e._fz = f
        dl = torch.stack([torch.randint(-1, ids.numel(), (S * E,), generator=g), torch.randint(0, 60000, (S * E,), generator=g)], 1)
        bs = torch.randint(0, 1 << 30, (S * E,), generator=g)
        outs += [e.head_cdf(x, tok, 1, dl=dl), e.head_cdf(None, bs, 0, dl=dl), e.head_cdf(None, bs, 0)]
        outs += cpu._cache_tensors(c)
        res.append(outs)
    e._fz = None
    for i, (a, b) in enumerate(zip(*res)):
        assert torch.equal(a, b), i


def test_fused_isqrt_flags_misses():
    from ilogs.mac import cpu_fused as F, intops as O
    n = torch.tensor([0, 1, 2, 3, 4, 15, 16, 17, (1 << 40) + 12345, (1 << 59) - 1, 999999999999], dtype=torch.int64)
    s, bad = F.isqrt(n)
    assert not bool(bad)
    assert torch.equal(s, O.isqrt(n))
