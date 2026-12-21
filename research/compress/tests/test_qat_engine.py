"""QAT fake quantization of K and V (research/compress/ilogs_research/finetune/qwen3.py: engine_k, fake_quant "fp8") against the bytes the engine
writes to its KV cache (ilogs/engine/qwen3.py _qk_rope_cache, kv "fp8"), on a small random layer. Needs a GPU (Triton kernel)."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the engine's Triton kernel needs a GPU")


def test_fake_quant_equals_engine_cache_bytes():
    from ilogs.engine import qwen3 as E
    from ilogs_research.finetune import qwen3 as Q
    torch.manual_seed(0)
    dev = torch.device("cuda")
    M, NH, NKV, D, L, eps, theta = 4096, 4, 2, 128, 40000, 1e-6, 1e6
    qkv = (torch.randn(M, (NH + 2 * NKV) * D, device=dev) * torch.rand(M, 1, device=dev) * 4).to(torch.bfloat16)
    qn, kn = ((torch.rand(D, device=dev) * 3 + 0.2).to(torch.bfloat16) for _ in range(2))
    pos = torch.randint(0, L, (M,), device=dev, dtype=torch.int32)
    pos[:8] = torch.tensor([0, 1, 2, 3, 1023, 1024, 32767, 32768], device=dev)
    slots = torch.zeros(M, device=dev, dtype=torch.int32)
    inv = 1.0 / (theta ** (torch.arange(0, D, 2, dtype=torch.float64) / D))  # the engine's tables (engine.py, class init)
    ang = torch.arange(L, dtype=torch.float64)[:, None] * inv[None]
    cos, sin = ang.cos().float().to(dev).contiguous(), ang.sin().float().to(dev).contiguous()
    q = torch.zeros(M, NH, D, dtype=torch.bfloat16, device=dev)
    kc = torch.zeros(1, L, NKV, D, dtype=torch.float8_e4m3fn, device=dev)
    vc = torch.zeros(1, L, NKV, D, dtype=torch.float8_e4m3fn, device=dev)
    # distinct positions so every row has its own cache cell
    pos = torch.unique(pos.long()).to(torch.int32)
    M = len(pos)
    qkv, slots, q = qkv[:M].contiguous(), slots[:M], q[:M]
    E._qk_rope_cache[(M, NH + 2 * NKV)](qkv, qn, kn, cos, sin, pos, slots, q, kc, vc, qkv.stride(0), q.stride(0), q.stride(1),
                                         kc.stride(0), kc.stride(1), kc.stride(2), eps, NH=NH, NKV=NKV, D=D)
    torch.cuda.synchronize()
    heads = qkv.view(M, NH + 2 * NKV, D)
    kraw, vraw = heads[:, NH:NH + NKV], heads[:, NH + NKV:]
    c, s = Q.engine_tables(pos, theta=theta, hd=D)
    assert torch.equal(c, cos[pos.long()]) and torch.equal(s, sin[pos.long()])
    k = Q.engine_k(kraw, kn, c[:, None, :], s[:, None, :], eps)                     # [M, NKV, D] bf16
    v = Q.quant(vraw, "fp8")
    assert torch.equal(Q.fake_quant(vraw, "fp8").float(), v.float())  # the training value is the quantized one (-0 == 0)
    as_bytes = lambda t: t.to(torch.float8_e4m3fn).contiguous().view(torch.uint8)  # noqa: E731
    ek, ev = kc[0, pos.long()].contiguous().view(torch.uint8), vc[0, pos.long()].contiguous().view(torch.uint8)
    assert torch.equal(as_bytes(v), ev)
    diff = as_bytes(k) != ek
    bad = diff.float().mean().item()
    # the kernel's fp32 arithmetic (fused multiply-adds, reduction order) is not reproducible to the last bit in torch:
    # a few values per million land on the other side of a rounding boundary, always the neighbouring e4m3 value
    assert bad < 1e-5, f"{bad:.2e} of the K bytes differ from the engine's cache"
    ke, kt = kc[0, pos.long()].to(torch.bfloat16).float(), k.float()
    assert ((ke - kt).abs()[diff] <= 0.126 * ke.abs()[diff] + 1e-6).all()
    print(f"K bytes differing from the engine: {int(diff.sum())} of {diff.numel()}")


def test_straight_through_gradient():
    from ilogs_research.finetune import qwen3 as Q
    x = torch.randn(3, 5, 2, 64, dtype=torch.bfloat16, requires_grad=True)
    for kind in ("fp8", "int8", "int4"):
        y = Q.fake_quant(x, kind)
        (g,) = torch.autograd.grad(y.sum(), x)
        assert torch.equal(g, torch.ones_like(g)) and not torch.equal(y, x)
