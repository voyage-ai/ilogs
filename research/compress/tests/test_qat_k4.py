"""QAT g=k4 (qwen3.k4_ints / k4_grid): the same integers as intv4_k4_draft.k4_quant, only on the global layers, older specs untouched."""
import torch

from ilogs_research.finetune import qwen3 as Q
from ilogs_research.finetune.intv4_k4_draft import F, k4_quant
from tests import test_qat_v3 as T3


def rows():
    torch.manual_seed(0)
    lim = 127 << F
    X = (torch.randn(4000, 8, 128) * torch.logspace(-1, 4.6, 4000)[:, None, None]).round().long().clamp(-lim, lim)
    X[0] = 0                      # T = 0: E = 0, m = 1
    X[1, :, :32] = 0              # a zero group
    X[2] = lim                    # saturated
    X[3, 0, 5] = 1                # a single unit
    for i, t in enumerate((1785, 1786, 3570, 3571, 7 * 255 * 16, 7 * 255 * 16 + 1, 7, 8)):  # the ceilings' edges
        X[4 + i] = 0
        X[4 + i, :, 40] = t
        X[4 + i, :, 100] = -(t // 3)
    return X


def test_k4_ints_equals_draft():
    X = rows()
    K4, m, E = Q.k4_ints(X)
    K4d, md, Ed = k4_quant(X)
    assert torch.equal(K4, K4d) and torch.equal(m, md) and torch.equal(E, Ed)
    assert int(K4.abs().max()) == 7 and int(m.max()) <= 255 and int(E.max()) == 5 and int(E.min()) == 0


def test_k4_grid_is_the_draft_rounding_of_x():
    torch.manual_seed(1)
    x = (torch.randn(2, 50, 8, 128) * torch.rand(2, 50, 8, 1) * torch.rand(128)).requires_grad_()
    y = Q.k4_grid(x)
    s = 2.0 ** torch.ceil(torch.log2(x.detach().abs().amax().double() / 127)) / 256          # X's unit
    X = torch.floor(x.detach().double() / s + 0.5).long()
    assert int(X.abs().max()) <= 127 << F and int(X.abs().max()) > 63 << F
    K4, m, E = k4_quant(X)
    want = (K4 * (m << E).repeat_interleave(32, -1)).double() * s
    assert torch.equal(y.detach().double(), want)                                         # exact in float32 (16 bits)
    assert float((y.detach() - x.detach()).abs().max()) <= float(((m << E).max() * s) / 2) + 1e-12
    y.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


def test_g_k4_only_on_global_layers():
    ids, pos = torch.arange(24)[None] % 128, torch.arange(24)[None]
    cfg, T3.CFG = T3.CFG, dict(T3.CFG, head_dim=32, num_attention_heads=2, num_key_value_heads=1)  # one K4 group per head
    try:
        m = T3.model()
    finally:
        T3.CFG = cfg
    mask = m.make_mask(torch.zeros(1, 24, dtype=torch.long), 24)
    try:
        Q.set_qat("k=c8,q=r8,v=s8,x=int8,w=int8")
        a = m.hidden(ids, pos, mask)
        Q.set_qat("k=c8,q=r8,v=s8,x=int8,w=int8,g=k4")
        assert torch.equal(a, m.hidden(ids, pos, mask))                                   # no hybrid: nothing changes
        m.layers[1].glob = True
        b = m.hidden(ids, pos, mask)
        assert not torch.equal(a, b)
        Q.set_qat("k=c8,q=r8,v=s8,x=int8,w=int8")
        assert torch.equal(a, m.hidden(ids, pos, mask))                                   # the flag alone changes nothing
    finally:
        Q.set_qat(None)


def test_marker_row_trains_alone_and_merges_on_the_grid(tmp_path):
    import json
    from safetensors.torch import load_file
    m = T3.model()
    ids, pos = (torch.arange(24)[None] * 5) % 120, torch.arange(24)[None]
    ids[0, 7] = ids[0, 15] = 127
    mask = m.make_mask(torch.zeros(1, 24, dtype=torch.long), 24)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "config.json").write_text(json.dumps(dict(T3.CFG, tie_word_embeddings=True)))
    try:
        Q.set_qat("k=c8,q=r8,v=s8,x=int8,w=int8,h=int8,e=m63")
        Q.embed_qat(m, "m63")
        a = m.hidden(ids, pos, mask)
        w = m.enable_marker(127)
        hid = torch.no_grad()(m.hidden)
        assert torch.equal(a, hid(ids, pos, mask))                      # the copy of the frozen row, on the same grid
        frozen = m.embed.data.clone()
        m.marker_value()[0].sum().backward()                            # straight through (flex attention has no CPU backward)
        assert torch.equal(w.grad, torch.ones_like(w)) and m.embed.grad is None
        with torch.no_grad():
            w.add_(torch.randn_like(w) * 0.02)
        b = hid(ids, pos, mask)
        assert not torch.equal(a, b) and torch.equal(m.embed.data, frozen)
        Q.merge_and_save(m, tmp_path / "src", tmp_path / "out")
        assert torch.equal(m.embed.data, frozen)                         # the training head keeps the frozen row
        sd, q8 = load_file(tmp_path / "out" / "model.safetensors"), load_file(tmp_path / "out" / "model_int8.safetensors")
        E, q, s, mm = sd["model.embed_tokens.weight"], q8["model.embed_tokens.weight.int8"], q8["model.embed_tokens.weight.scale"], q8["model.embed_tokens.weight.m"]
        assert torch.equal(E[:127], frozen[:127]) and not torch.equal(E[127], frozen[127])
        assert torch.equal(E, (q.float() * s).to(E.dtype)) and 1 <= int(mm[127]) <= 63
        assert float(s[127]) == float(mm[127]) * 2.0 ** int(q8["model.embed_tokens.weight.log2step"])
        assert json.loads((tmp_path / "out" / "config.json").read_text())["ilogs_input_rows"] == [127]
        m2 = T3.model()                                                  # a model with the merged embedding and no marker parameter
        m2.embed.data.copy_(E)
        for l2, l1 in zip(m2.layers, m.layers):
            l2.load_state_dict(l1.state_dict())
        m2.norm.load_state_dict(m.norm.state_dict())
        assert torch.equal(b, m2.hidden(ids, pos, mask))
    finally:
        Q.set_qat(None)
