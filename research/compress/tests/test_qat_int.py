"""Integer QAT formats of ilogs-int-v2 (research/compress/ilogs_research/finetune/qwen3.py: set_qat k=c8,q=c8,v=s8,x=int8; int_grid, pair_gain). CPU."""
import pytest
import torch


def test_int_grid_values_and_gradient():
    from ilogs_research.finetune import qwen3 as Q
    torch.manual_seed(0)
    x = (torch.randn(3, 5, 2, 8) * torch.tensor([0.01, 1, 30, 700, 1, 1, 1, 1])).requires_grad_()
    y = Q.int_grid(x)                       # one step for the whole tensor
    s = 2.0 ** torch.ceil(torch.log2(x.detach().abs().max() / 127))
    lv = y.detach() / s
    assert torch.equal(lv, lv.round()) and lv.abs().max() <= 127 and lv.abs().max() > 63
    y.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))  # straight through
    z = Q.int_grid(x.detach(), dims=(0, 1))  # one step per trailing channel
    sc = 2.0 ** torch.ceil(torch.log2(x.detach().abs().amax((0, 1), keepdim=True) / 127))
    lz = z / sc
    assert torch.equal(lz, lz.round()) and bool((lz.abs().amax((0, 1)) > 63).all())
    assert float((z - x.detach()).abs().div(sc).max()) <= 0.5
    b = Q.int_grid(x.detach().to(torch.bfloat16))  # int8 level times a power of two is exact in bf16
    assert torch.equal(b.float() / s, (b.float() / s).round())


def test_pair_gain_keeps_scores_and_commutes_with_rope():
    from ilogs_research.finetune import qwen3 as Q
    torch.manual_seed(1)
    D = 16
    g = torch.rand(D) * 5 + 0.1
    c = Q.pair_gain(g)
    assert torch.equal(c[:D // 2], c[D // 2:]) and bool((c >= g).all())
    q, k = torch.randn(7, D, dtype=torch.float64), torch.randn(7, D, dtype=torch.float64) * g
    assert torch.allclose((q * c) @ (k / c).T, q @ k.T)
    ang = torch.rand(7, D // 2, dtype=torch.float64)
    rot = lambda x: torch.cat((x[:, :D // 2] * ang.cos() - x[:, D // 2:] * ang.sin(), x[:, D // 2:] * ang.cos() + x[:, :D // 2] * ang.sin()), -1)  # noqa: E731
    assert torch.allclose(rot(k) / c, rot(k / c))


def test_spec_parsing():
    from ilogs_research.finetune import qwen3 as Q
    try:
        for ok in ("k=fp8,v=fp8,w=int8", "v=int4", "k=c8,q=c8,v=s8,x=int8,w=int8", "k=c8,q=r8,v=s8,x=int8,w=int8", "k=c8,v=s8", None):
            Q.set_qat(ok)
        for bad in ("k=int8", "q=c8", "q=r8", "k=fp8,q=c8", "x=fp8", "z=int8"):
            with pytest.raises(AssertionError):
                Q.set_qat(bad)
    finally:
        Q.set_qat(None)


def test_layer_forward_with_integer_spec_is_close_and_trains():
    from ilogs_research.finetune import qwen3 as Q
    torch.manual_seed(2)
    cfg = dict(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16, intermediate_size=128, rms_norm_eps=1e-6)
    layer = Q.Layer(cfg, 0, 1, "flex").float()
    for p in layer.parameters():
        if p.dim() > 1:
            torch.nn.init.normal_(p, std=0.05)
        else:
            torch.nn.init.uniform_(p, 0.5, 2.0)
        p.requires_grad_(True)
    B, T = 2, 12
    x = torch.randn(B, T, 64)
    pos = torch.arange(T)[None].expand(B, T)
    inv = 1.0 / (1e6 ** (torch.arange(0, 16, 2).float() / 16))
    cos, sin = Q.rope_tables.__wrapped__(pos, inv, x.dtype)
    seen = {}

    def attn(q, k, v, **kw):  # stand-in for flex attention (dense causal), records what the kernel receives
        seen.update(q=q, k=k, v=v)
        g = q.shape[1] // k.shape[1]
        s = (q @ k.repeat_interleave(g, 1).transpose(-1, -2)) * kw["scale"]
        s = s.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf"))
        return s.softmax(-1) @ v.repeat_interleave(g, 1)

    old, Q.flex_attention = Q.flex_attention, attn
    try:
        ref = layer(x, cos, sin, None)
        Q.set_qat("k=c8,q=c8,v=s8,x=int8,w=int8")
        out8 = layer(x, cos, sin, None)
        for t in ("q", "k"):  # one power-of-two int8 grid per layer
            s = 2.0 ** torch.ceil(torch.log2(seen[t].detach().abs().max() / 127))
            assert torch.equal(seen[t].detach() / s, (seen[t].detach() / s).round())
        Q.set_qat("k=c8,q=r8,v=s8,x=int8,w=int8")
        out = layer(x, cos, sin, None)
        s = 2.0 ** torch.ceil(torch.log2(seen["q"].detach().abs().amax(-1, keepdim=True) / 127))  # q: one step per row
        lv = seen["q"].detach() / s
        assert torch.equal(lv, lv.round()) and bool((lv.abs().amax(-1) > 63).all())
        assert float((out8 - ref).norm() / ref.norm()) < 0.05
        sv = 2.0 ** torch.ceil(torch.log2(seen["v"].detach().abs().amax((0, 2), keepdim=True) / 127))  # [B, H, T, D]: per head and dim
        assert torch.equal(seen["v"].detach() / sv, (seen["v"].detach() / sv).round())
        assert float((out - ref).norm() / ref.norm()) < 0.05
        out.pow(2).sum().backward()
        assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in (layer.qkv.weight, layer.k_norm.weight, layer.down.weight))
    finally:
        Q.flex_attention = old
        Q.set_qat(None)
