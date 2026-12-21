"""ilogs-int-v3 QAT keys (qwen3.set_qat h / e / n / a / d): grids, gradients, and that the older specs are untouched."""
import torch

from ilogs_research.finetune import qwen3 as Q

CFG = dict(vocab_size=128, hidden_size=64, head_dim=16, num_attention_heads=4, num_key_value_heads=2, intermediate_size=96,
           num_hidden_layers=2, rms_norm_eps=1e-6, rope_theta=1e6)


def model(steps=None):
    torch.manual_seed(0)
    m = Q.Qwen3LoRA(CFG, 0, 0, attn="flex")
    with torch.no_grad():
        m.embed.copy_(torch.randn_like(m.embed.float()) * torch.rand(128, 1) * 0.1)
        for n, p in m.named_parameters():
            if n != "embed":
                p.copy_(torch.randn_like(p.float()) * 0.05 if p.dim() > 1 else torch.ones_like(p))
    if steps:
        for layer in m.layers:
            layer.steps = dict(steps)
    return m


def test_static_grid():
    x = torch.tensor([0.3, -0.3, 1000.0, -1000.0, 0.126], requires_grad=True)
    y = Q.static_grid(x, -2)
    assert y.tolist() == [0.25, -0.25, 31.75, -31.75, 0.25]
    y.sum().backward()
    assert x.grad.tolist() == [1, 1, 0, 0, 1]


def test_embed_rows():
    torch.manual_seed(1)
    W = torch.randn(200, 32) * torch.logspace(-3, 0, 200)[:, None]
    W[7] = 0
    q, s, m, e = Q.embed_rows(W, "int8")
    assert m is None and int(q.abs().amax(1)[8:].min()) == 127 and float((q.float() * s - W).abs().max()) <= float(s.max()) / 2 + 1e-9
    q, s, m, e = Q.embed_rows(W, "m63")
    assert int(m.min()) >= 1 and 31 < int(m.max()) <= 63 and torch.equal(s, m.float() * 2.0 ** e)
    assert bool(((q.float() * s - W).abs() <= s / 2 + 1e-9).all()) and int(q.abs().max()) <= 127


def test_keys_and_old_specs():
    for spec in ("k=fp8,v=fp8,w=int8", "k=c8,v=s8,x=int8,w=int8", "k=c8,q=r8,v=s8,x=int8,w=int8", "k=c8,v=s8,x=int8,w=int8,h=int8,e=m63,n=s8,a=s8,d=s8"):
        Q.set_qat(spec)
    Q.set_qat(None)
    try:
        Q.set_qat("h=int4"); raise RuntimeError("accepted")
    except AssertionError:
        Q.set_qat(None)


def test_static_keys_change_only_their_site():
    ids, pos = torch.randint(0, 128, (1, 24)), torch.arange(24)[None]
    doc = torch.zeros(1, 24, dtype=torch.int32)
    m = model(dict(x1=-6, x2=-6, a=-9, d=-9))
    mask = m.make_mask(doc, 24)
    try:
        Q.set_qat("k=c8,v=s8,x=int8,w=int8")
        base = m.hidden(ids, pos, mask).float()
        assert torch.equal(base, model().hidden(ids, pos, mask).float())  # steps without n / a / d keys: nothing changes
        outs = {}
        for key in ("n", "a", "d", "h"):
            Q.set_qat("k=c8,v=s8,x=int8,w=int8," + key + ("=int8" if key == "h" else "=s8"))
            outs[key] = m.hidden(ids, pos, mask).float()
            assert not torch.equal(outs[key], base)
        r = outs["h"] / (outs["h"].abs().amax(-1, keepdim=True) / 127)
        assert float((r - r.round()).abs().max()) < 0.5 and float((r - r.round()).abs().mean()) < 0.1  # an int8 grid per row, up to bf16 rounding of q * scale
        assert not Q.no_qat(model(dict(x1=-6, x2=-6, a=-9, d=-9))).hidden(ids, pos, mask).float().equal(outs["n"])
    finally:
        Q.set_qat(None)


def test_embed_qat_and_merge(tmp_path):
    import json
    from safetensors.torch import load_file
    m = model(dict(x1=-6, x2=-6, a=-9, d=-9))
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "config.json").write_text(json.dumps(CFG))
    try:
        Q.set_qat("k=c8,v=s8,x=int8,w=int8,h=int8,e=m63,n=s8,a=s8,d=s8")
        Q.embed_qat(m, "m63")
        Q.merge_and_save(m, tmp_path / "src", tmp_path / "out")
    finally:
        Q.set_qat(None)
    q8, cfg = load_file(str(tmp_path / "out" / "model_int8.safetensors")), json.loads((tmp_path / "out" / "config.json").read_text())
    assert cfg["ilogs_static_steps"] == dict(x1=[-6, -6], x2=[-6, -6], a=[-9, -9], d=[-9, -9]) and cfg["ilogs_qat"]["e"] == "m63"
    W = q8["model.embed_tokens.weight.int8"].float() * q8["model.embed_tokens.weight.m"].float() * 2.0 ** int(q8["model.embed_tokens.weight.log2step"])
    assert torch.equal(W.to(torch.bfloat16), load_file(str(tmp_path / "out" / "model.safetensors"))["model.embed_tokens.weight"])
    assert torch.equal(W.to(torch.bfloat16), m.embed.data)
