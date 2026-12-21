"""The windowed-layer attention rule (research/compress/ilogs_research/finetune/kernels.py: window_visible, fa4_window) against a dense reference mask.

Rule (engine and trainer): within a unit, the query at position p sees the key at k iff k <= p and (k >= p - 1023 or k < 4).
The window counts the query itself (1,024 keys), positions 0-3 are always visible. GPU tests are skipped without CUDA."""
import numpy as np
import pytest
import torch

from ilogs_research.finetune.kernels import SINKS, WINDOW, window_visible


def dense_mask(n, window=1024, sinks=4):
    """Reference written out from the rule, one (p, k) pair at a time."""
    m = np.zeros((n, n), bool)
    for p in range(n):
        for k in range(n):
            m[p, k] = k <= p and (k >= p - (window - 1) or k < sinks)
    return m


def test_constants():
    assert (WINDOW, SINKS) == (1024, 4)


@pytest.mark.parametrize("n,window,sinks", [(40, 8, 2), (300, 16, 4), (1500, 1024, 4)])
def test_rule_matches_dense_reference(n, window, sinks):
    p, k = np.arange(n)[:, None], np.arange(n)[None, :]
    assert np.array_equal(window_visible(p, k, window, sinks), dense_mask(n, window, sinks))


def test_rule_counts():
    n = 4096
    p, k = np.arange(n)[:, None], np.arange(n)[None, :]
    m = window_visible(p, k)
    vis = m.sum(1)
    assert all(vis[q] == q + 1 for q in range(1024))  # short context: plain causal
    assert vis[1023] == 1024 and vis[1024] == 1025 and vis[1026] == 1027 and vis[1027] == 1028 and vis[1028] == 1028
    assert all(vis[q] == 1028 for q in range(1027, n))  # 1,024 window keys (query included) + 4 sinks
    assert m[2000, 2000] and m[2000, 977] and not m[2000, 976] and m[2000, 3] and not m[2000, 4] and not m[2000, 2001]


def _dense_attention(q, k, v, lens, scale, window=1024):
    """Float64 masked softmax attention per unit with the dense reference mask; q [N, H, D], k / v [N, Hkv, D]."""
    out, a = [], 0
    g = q.shape[1] // k.shape[1]
    for n in lens:
        qq, kk, vv = q[a:a + n].transpose(0, 1), k[a:a + n].transpose(0, 1).repeat_interleave(g, 0), v[a:a + n].transpose(0, 1).repeat_interleave(g, 0)
        s = qq @ kk.transpose(1, 2) * scale
        s = s.masked_fill(~torch.from_numpy(dense_mask(n, window)).to(s.device), float("-inf"))
        out.append((torch.softmax(s, -1) @ vv).transpose(0, 1))
        a += n
    return torch.cat(out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashAttention 4 kernel needs a GPU")
@pytest.mark.parametrize("lens", [[1, 3, 4, 5, 700, 1023, 1024, 1025, 1028, 1029, 2500, 5000],  # packed units, as in a training row
                                  [9000, 300, 1024, 2049, 4097],  # sparse path, units ending on and off block edges
                                  [1, 300, 1024, 900]])           # no unit longer than the window: the causal path
def test_kernel_matches_dense_reference(lens):
    from ilogs_research.finetune.kernels import fa4_varlen, fa4_window
    torch.manual_seed(0)
    N, H, HKV, D = sum(lens), 4, 2, 64
    dev = torch.device("cuda")
    q, k, v = (torch.randn(N, h, D, device=dev, dtype=torch.float64) for h in (H, HKV, HKV))
    q, k = 3 * torch.nn.functional.normalize(q, dim=-1), 3 * torch.nn.functional.normalize(k, dim=-1)  # peaked attention
    cu = np.concatenate([[0], np.cumsum(lens)])
    cu = torch.tensor(np.concatenate([cu, [N] * (16 - len(cu))]), dtype=torch.int32, device=dev)  # padded with empty units, as train rows are
    qb, kb, vb = (x.to(torch.bfloat16).requires_grad_() for x in (q, k, v))
    qd, kd, vd = (x.detach().double().requires_grad_() for x in (qb, kb, vb))  # the reference sees the same rounded inputs
    ref = _dense_attention(qd, kd, vd, lens, 1.0)
    out = fa4_window(qb, kb, vb, cu, 8193, 1.0)
    err = (out.double() - ref).abs().max().item()
    full = (fa4_varlen(qb, kb, vb, cu, 8193, 1.0).double() - ref).abs()
    assert err < 0.03, err  # bf16 output rounding
    # the mask matters exactly where the rule says: plain causal attention agrees up to position 1023 of a unit and not after
    pos = torch.cat([torch.arange(n) for n in lens]).to(dev)
    assert full[pos < 1024].max().item() < 0.03
    if (pos >= 1100).any():
        assert full[pos >= 1100].mean().item() > 10 * (out.double() - ref).abs().mean().item()
    w = torch.randn_like(ref)
    gref = torch.autograd.grad((ref * w).sum(), (qd, kd, vd))
    gout = torch.autograd.grad((out.double() * w).sum(), (qb, kb, vb))
    for a, b in zip(gout, gref):
        rel = (a.double() - b).norm().item() / b.norm().item()
        assert rel < 0.03, rel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashAttention 4 kernel needs a GPU")
@pytest.mark.parametrize("window", [256, 512])
def test_kernel_other_window(window):
    """Per-layer windows (qwen3.set_layer_windows): fa4_window(..., window=W), forward and gradients, against the dense rule with W;
    a layer with W and a layer with 1,024 in the same step keep separate masks and block lists."""
    from ilogs_research.finetune.kernels import fa4_window
    torch.manual_seed(1)
    lens = [1, 200, window, window + 1, window + 5, 1024, 1500, 3000]
    N, H, HKV, D = sum(lens), 4, 2, 64
    dev = torch.device("cuda")
    q, k, v = (torch.randn(N, h, D, device=dev, dtype=torch.float64) for h in (H, HKV, HKV))
    q, k = 3 * torch.nn.functional.normalize(q, dim=-1), 3 * torch.nn.functional.normalize(k, dim=-1)
    cu = np.concatenate([[0], np.cumsum(lens)])
    cu = torch.tensor(np.concatenate([cu, [N] * (16 - len(cu))]), dtype=torch.int32, device=dev)
    qb, kb, vb = (x.to(torch.bfloat16).requires_grad_() for x in (q, k, v))
    qd, kd, vd = (x.detach().double().requires_grad_() for x in (qb, kb, vb))
    w = torch.randn(N, H, D, device=dev, dtype=torch.float64)
    for W in (window, 1024, window):  # alternate: the caches are per window
        ref = _dense_attention(qd, kd, vd, lens, 1.0, W)
        out = fa4_window(qb, kb, vb, cu, 8193, 1.0, window=W)
        assert (out.double() - ref).abs().max().item() < 0.03
        gref = torch.autograd.grad((ref * w).sum(), (qd, kd, vd))
        gout = torch.autograd.grad((out.double() * w).sum(), (qb, kb, vb))
        for a, b in zip(gout, gref):
            assert (a.double() - b).norm().item() / b.norm().item() < 0.03


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashAttention 4 kernel needs a GPU")
def test_kernel_ignores_keys_outside_the_rule():
    """Changing a key that the rule hides from a query must not change that query's output; changing a visible one must."""
    from ilogs_research.finetune.kernels import fa4_window
    torch.manual_seed(1)
    n, dev = 3000, torch.device("cuda")
    q, k, v = (torch.randn(n, h, 64, device=dev, dtype=torch.bfloat16) for h in (2, 1, 1))
    cu = torch.tensor([0, n], dtype=torch.int32, device=dev)
    base = fa4_window(q, k, v, cu, 8193, 0.125).float()
    for key in (0, 3, 4, 500, 1500, 2999):
        v2 = v.clone(); v2[key] += 50
        moved = ((fa4_window(q, k, v2, cu, 8193, 0.125).float() - base).abs().amax((1, 2)) > 0).cpu().numpy()
        vis = window_visible(np.arange(n), key)
        assert not moved[~vis].any(), key          # hidden keys have no effect at all
        assert moved[vis].mean() > 0.5, key        # visible keys do (not every query puts measurable weight on it)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashAttention 4 kernel needs a GPU")
@pytest.mark.parametrize("lens", [[1, 3, 4, 5, 700, 1023, 1024, 1025, 1028, 1029, 2500, 5000, 9000],
                                  [1024] * 3 + [1025] * 3 + [5] * 20,  # more than 16 units, boundaries at the window edge
                                  [1, 300, 1024, 900]])
def test_one_layout_matches_dense_reference_and_tight_arguments(lens):
    """train.py --one-layout: boundaries padded to a fixed length and max length 0 (kernels._tight). Output and gradients
    must equal those of the tight arguments (the output bit for bit), and the dense reference within bf16 rounding."""
    from ilogs_research.finetune import qwen3 as Q
    from ilogs_research.finetune.kernels import _tight, fa4_varlen, fa4_window
    torch.manual_seed(0)
    N, H, HKV, D = sum(lens), 4, 2, 64
    dev = torch.device("cuda")
    q, k, v = (torch.randn(N, h, D, device=dev, dtype=torch.float64) for h in (H, HKV, HKV))
    q, k = 3 * torch.nn.functional.normalize(q, dim=-1), 3 * torch.nn.functional.normalize(k, dim=-1)
    doc = torch.cat([torch.full((n,), i) for i, n in enumerate(lens)])[None].to(dev)  # one row, as make_row numbers its units
    tight, bound = Q.doc_cu_seqlens(doc)
    Q.CU_LEN = 256
    try:
        fixed, zero = Q.doc_cu_seqlens(doc)
    finally:
        Q.CU_LEN = 0
    assert zero == 0 and fixed.numel() == 256 and torch.diff(fixed).tolist()[:len(lens)] == lens
    cu2, bound2 = _tight(fixed, 0)
    assert torch.equal(cu2, tight) and bound2 == next(b for b in (8193, 16385, 32769) if max(lens) <= b)
    qb, kb, vb = (x.to(torch.bfloat16).requires_grad_() for x in (q, k, v))
    qd, kd, vd = (x.detach().double().requires_grad_() for x in (qb, kb, vb))
    ref = _dense_attention(qd, kd, vd, lens, 1.0)
    w = torch.randn_like(ref)
    gref = torch.autograd.grad((ref * w).sum(), (qd, kd, vd))
    for fn in (fa4_window, fa4_varlen):
        a, b = fn(qb, kb, vb, fixed, 0, 1.0), fn(qb, kb, vb, tight, bound2, 1.0)
        assert torch.equal(a, b)
        ga = torch.autograd.grad((a.double() * w).sum(), (qb, kb, vb))
        gb = torch.autograd.grad((b.double() * w).sum(), (qb, kb, vb))
        for x, y in zip(ga, gb):  # the kernel's backward is not bit-reproducible from call to call (dq differs in the last bits)
            assert (x.double() - y.double()).norm().item() <= 1e-3 * y.double().norm().item()
        if fn is fa4_window:
            assert (a.double() - ref).abs().max().item() < 0.03
            for x, y in zip(ga, gref):
                assert (x.double() - y).norm().item() / y.norm().item() < 0.03
