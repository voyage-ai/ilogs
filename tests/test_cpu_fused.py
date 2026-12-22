"""ilogs/mac/cpu_fused.py is the same integer program as the CPU engine's eager ops (cpu.py, iv2 / iv3): run its functions
uncompiled (fast) in place of the eager ops and compare every output. Compiled vs eager is checked at run time
(cpu.IV2CPU._try_fused) and by the CPU self-test."""
import os

import numpy as np
import pytest
import torch

MODELS = ["/data20/chandan.singh/models/ilogs-lm/model.safetensors",
          "/data20/chandan.singh/models/ilogs-lm-long/model.safetensors"]


def _native(cpu_kern, m, lib):
    """the native layers, None for models outside their form (the compiled torch layers then)"""
    try:
        return cpu_kern.Native(m, lib)
    except NotImplementedError:
        return None


@pytest.mark.parametrize("kern", [False, True])
@pytest.mark.parametrize("S", [1, 3])
@pytest.mark.parametrize("path", MODELS)
def test_fused_functions_equal_eager(path, S, kern, monkeypatch):
    """S = 1: one row, one slot, one key in the first step (the padded calls of cpu_fused.Fused); kern: with the C
    kernels (cpu_kern: attention on the int8 cache, the head)"""
    if not os.path.exists(path):
        pytest.skip("model files not here")
    from ilogs.mac import cpu, cpu_fused as F, cpu_kern, iv2
    if kern and cpu_kern.load() is None:
        pytest.skip("no C compiler")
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
    fz.kern = cpu_kern.load() if kern else None
    fz.nat = _native(cpu_kern, m, fz.kern) if kern else None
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
        rv = np.arange(S * E)[::-1].copy()                              # head_cdf_np (decode_spec's numpy plumbing)
        outs += [torch.from_numpy(e.head_cdf_np(x, tok.numpy(), 1, None, dl.numpy())),
                 torch.from_numpy(e.head_cdf_np(None, bs.numpy()[rv], 0, rv, dl.numpy()[rv])),
                 torch.from_numpy(e.head_cdf_np(None, bs.numpy(), 0, None))]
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


@pytest.mark.parametrize("path", MODELS)
def test_kernel_attention_equal_torch(path, monkeypatch):
    """cpu_kern.attend on the i8 cache gives the torch attention's integers: 3 slots of different lengths (padded steps),
    E = 6 so the windowed layers are rings that wrap, every step's output and the caches (converted back) compared"""
    if not os.path.exists(path):
        pytest.skip("model files not here")
    from ilogs.mac import cpu, cpu_fused as F, cpu_kern, iv2
    kern = cpu_kern.load()
    if kern is None:
        pytest.skip(f"no C compiler: {getattr(cpu_kern.load, 'errors', '')}")
    monkeypatch.setattr(torch, "compile", lambda f, **kw: f)
    m = iv2.load_model(path, "cpu")
    e = cpu.IV2CPU(m)
    e.set_vpack(None) if not getattr(m, "pairs", None) else e.set_full_pack()
    g = torch.Generator().manual_seed(3)
    E, S = 6, 3
    lens = [0, 0, 0]
    plan = []
    for i in range(25):                                     # rows per slot per step (0: the slot sits the step out)
        plan.append([int(x) for x in torch.randint(0, E + 1, (S,), generator=g)])
    res = []
    for use in (False, True):
        fz = F.Fused(m)
        fz.kern = kern if use else None
        fz.nat = _native(cpu_kern, m, kern) if use else None
        c = e.new_rcache(S, 300, E)
        g.manual_seed(4)
        pos = [0] * S
        outs = []
        for rows in plan:
            if not any(rows):
                continue
            sl = torch.tensor([s for s in range(S) for _ in range(rows[s])])
            rp = torch.tensor([pos[s] + j for s in range(S) for j in range(rows[s])])
            for s in range(S):
                pos[s] += rows[s]
            tok = torch.randint(0, m.V, (len(sl),), generator=g)
            outs.append(e._step_rows(tok, sl, rp, c, fz))
        assert c.form == ("i8" if use else "f32")
        outs += cpu._cache_tensors(c)
        res.append(outs)
        lens = pos
    assert max(lens) > 62                                   # past the window-53 rings (4 sinks + 53 + E - 1 slots)
    assert any(c.ring)
    for i, (a, b) in enumerate(zip(*res)):
        assert torch.equal(a, b), i


def test_native_cache_struct_follows_new_cache(monkeypatch):
    """cpu_kern.Native.step keys its lcache_t array on the cache's generation (CCache.gen), not on pointers: a later cache
    that reuses some of a freed cache's addresses (here: the same K4 tensors) must not run on the old cache's V4 / KS / kp8 (a third unzip in
    one process read freed memory: wrong CDFs or a segfault)"""
    path = MODELS[0]
    if not os.path.exists(path):
        pytest.skip("model files not here")
    from ilogs.mac import cpu, cpu_fused as F, cpu_kern, iv2
    kern = cpu_kern.load()
    if kern is None:
        pytest.skip("no C compiler")
    monkeypatch.setattr(torch, "compile", lambda f, **kw: f)
    m = iv2.load_model(path, "cpu")
    e = cpu.IV2CPU(m)
    e.set_vpack(None) if not getattr(m, "pairs", None) else e.set_full_pack()
    fz = F.Fused(m)
    fz.kern, fz.nat = kern, _native(cpu_kern, m, kern)
    if fz.nat is None:
        pytest.skip("model outside the native form")
    tok = torch.randint(0, m.V, (4,), generator=torch.Generator().manual_seed(5))
    sl, rp = torch.zeros(4, dtype=torch.int64), torch.arange(4)
    c1 = e.new_rcache(1, 64, 4)
    e._step_rows(tok, sl, rp, c1, fz)
    c2 = e.new_rcache(1, 64, 4)
    c2.to_i8()
    c2.K4 = c1.K4                                           # same K4 addresses as the cache the struct was built for
    e._step_rows(tok, sl, rp, c2, fz)
    lc = fz.nat._ccache[1]
    for l in range(len(c2.K4)):
        assert (lc[l].V4, lc[l].KS, lc[l].kp8) == (c2.V4[l].data_ptr(), c2.KS[l].data_ptr(), c2.kp8[l].data_ptr()), l


@pytest.mark.parametrize("pack", [True, False])
def test_engine_step_equals_general_path(pack, monkeypatch):
    """engine_step / engine_head (a step's bookkeeping in C) against the separate entry points: growing steps, several rows a
    slot, both head modes, the mixture's drafts, a repeated query, and rows only the general path takes (a slot in two runs)"""
    path = MODELS[0]
    if not os.path.exists(path):
        pytest.skip("model files not here")
    from ilogs.mac import cpu, iv2
    m = iv2.load_model(path, "cpu")
    rng = np.random.default_rng(1)
    present = np.zeros(getattr(m, "Vid", m.V), dtype=bool)
    present[rng.choice(m.V, 5000, replace=False)] = True
    if getattr(m, "pairs", None):
        present[m.pbase:] = True
    ids = np.flatnonzero(present)
    outs = []
    for off in (True, False):
        monkeypatch.setattr(cpu, "ENGINE_OFF", off)
        rng = np.random.default_rng(2)
        e = cpu.IV2CPU(m)
        if pack:
            e.set_vpack(present)
        if not e.warm():
            pytest.skip("no C kernels here")
        c, pos, res, took = e.new_rcache(6, 200, 8), np.zeros(6, np.int64), [], []
        for step in range(14):
            slots = rng.permutation(6)[:1 + step % 6]
            n = rng.integers(1, 9 if step % 3 else 2, len(slots))
            rsl = np.repeat(slots, n).astype(np.int64)
            rp = np.concatenate([pos[s] + np.arange(k) for s, k in zip(slots, n)]).astype(np.int64)
            pos[slots] += n
            if step == 9 and len(rsl) > 2:                  # interleaved slots
                o = np.argsort(np.arange(len(rsl)) % 2, kind="stable"); rsl, rp = rsl[o], rp[o]
            tok = rng.choice(ids, len(rsl)).astype(np.int64)
            x = e.step_rows_np(tok, rsl, rp, c)
            took.append(x is e._ex)
            key = rng.choice(ids, len(rsl)).astype(np.int64); key[0] = 7
            dl = np.stack([rng.integers(-1, 4000, len(rsl)), rng.integers(0, 50000, len(rsl))], 1).astype(np.int64)
            rows = rng.permutation(len(rsl))[:max(1, len(rsl) // 2)].astype(np.int64)
            bs = rng.integers(0, 1 << 30, len(rows)).astype(np.int64)
            res += [x.numpy().copy(), e.head_cdf_np(x, key, 1, None, dl).copy(), e.head_cdf_np(None, bs, 0, rows, dl[rows]).copy(),
                    e.head_cdf_np(None, bs, 0, rows).copy(), e.head_cdf(None, torch.from_numpy(bs), 0, rows=torch.from_numpy(rows)).numpy().copy()]
        outs.append(res)
        assert any(took) != off
    assert len(outs[0]) == len(outs[1]) and all(np.array_equal(a, b) for a, b in zip(*outs))
