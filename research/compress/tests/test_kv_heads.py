"""Per-layer KV heads (config "ilogs_kv_heads"; research/compress/ilogs_research/finetune/qwen3.py, kv_merge.py --layers). CPU."""
import json
import subprocess
import sys

import torch
from safetensors.torch import load_file, save_file

CFG = dict(hidden_size=32, num_attention_heads=8, num_key_value_heads=4, head_dim=8, intermediate_size=48, rms_norm_eps=1e-6,
           num_hidden_layers=3, vocab_size=50, rope_theta=1e6, tie_word_embeddings=True)


def write_ckpt(d, cfg=CFG, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: (torch.randn(*s, generator=g) * 0.2).to(torch.bfloat16)  # noqa: E731
    D, nh, hd, ff = cfg["hidden_size"], cfg["num_attention_heads"], cfg["head_dim"], cfg["intermediate_size"]
    kvh = cfg.get("ilogs_kv_heads") or [cfg["num_key_value_heads"]] * cfg["num_hidden_layers"]
    sd = {"model.embed_tokens.weight": r(cfg["vocab_size"], D), "model.norm.weight": torch.ones(D, dtype=torch.bfloat16)}
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        sd[p + "self_attn.q_proj.weight"], sd[p + "self_attn.o_proj.weight"] = r(nh * hd, D), r(D, nh * hd)
        sd[p + "self_attn.k_proj.weight"], sd[p + "self_attn.v_proj.weight"] = r(kvh[i] * hd, D), r(kvh[i] * hd, D)
        sd[p + "mlp.gate_proj.weight"], sd[p + "mlp.up_proj.weight"], sd[p + "mlp.down_proj.weight"] = r(ff, D), r(ff, D), r(D, ff)
        for n in ("input_layernorm", "post_attention_layernorm"):
            sd[p + n + ".weight"] = (1 + r(D)).to(torch.bfloat16)
        sd[p + "self_attn.q_norm.weight"], sd[p + "self_attn.k_norm.weight"] = (1 + r(hd)).to(torch.bfloat16), (1 + r(hd)).to(torch.bfloat16)
    d.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(d / "model.safetensors"), metadata={"format": "pt"})
    (d / "config.json").write_text(json.dumps(cfg))
    return sd


def dense_attn(q, k, v, **kw):  # stand-in for flex attention: dense causal GQA by head count
    T, g = q.shape[2], q.shape[1] // k.shape[1]
    s = (q.float() @ k.float().repeat_interleave(g, 1).transpose(-1, -2)) * kw["scale"]
    s = s.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf"))
    return (s.softmax(-1) @ v.float().repeat_interleave(g, 1)).to(q.dtype)


def hidden(Q, m, T=10):
    ids = (torch.arange(2 * T).reshape(2, T) * 7) % 50
    pos = torch.arange(T)[None].expand(2, T)
    return m.hidden(ids, pos, None)


def test_load_save_roundtrip_and_shapes(tmp_path, monkeypatch):
    from ilogs_research.finetune import qwen3 as Q
    monkeypatch.setattr(Q, "flex_attention", dense_attn)
    monkeypatch.setattr(Q, "doc_block_mask", lambda doc, T: None)
    write_ckpt(tmp_path / "a", dict(CFG, ilogs_kv_heads=[4, 2, 1]))
    m = Q.load(tmp_path / "a", 0, 0, "cpu")
    assert [l.nkv for l in m.layers] == [4, 2, 1] and [l.qkv.outs for l in m.layers] == [[64, 32, 32], [64, 16, 16], [64, 8, 8]]
    h = hidden(Q, m)
    assert bool(torch.isfinite(h.float()).all())
    Q.merge_and_save(m, tmp_path / "a", tmp_path / "b")
    cfg = json.loads((tmp_path / "b" / "config.json").read_text())
    assert cfg["ilogs_kv_heads"] == [4, 2, 1] and cfg["num_key_value_heads"] == 4
    sa, sb = load_file(str(tmp_path / "a" / "model.safetensors")), load_file(str(tmp_path / "b" / "model.safetensors"))
    assert sb["model.layers.1.self_attn.k_proj.weight"].shape == (16, 32) and sb["model.layers.2.self_attn.v_proj.weight"].shape == (8, 32)
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert torch.equal(hidden(Q, Q.load(tmp_path / "b", 0, 0, "cpu")), h)
    k = Q.load(tmp_path / "a", 0, 0, "cpu", keep=[0, 2])  # layer pruning keeps each layer's own count
    assert [l.nkv for l in k.layers] == [4, 1] and k.config["ilogs_kv_heads"] == [4, 1]
    try:  # the QAT paths take the per-layer head count
        for spec in ("v=fp8,w=int8", "k=c8,q=r8,v=s8,x=int8,w=int8"):
            Q.set_qat(spec)
            assert bool(torch.isfinite(hidden(Q, m).float()).all())
    finally:
        Q.set_qat(None)


def test_without_the_key_nothing_changes(tmp_path, monkeypatch):
    from ilogs_research.finetune import qwen3 as Q
    monkeypatch.setattr(Q, "flex_attention", dense_attn)
    monkeypatch.setattr(Q, "doc_block_mask", lambda doc, T: None)
    write_ckpt(tmp_path / "a")
    write_ckpt(tmp_path / "k", dict(CFG, ilogs_kv_heads=[4, 4, 4]))  # the same weights with the key spelled out
    m, mk = Q.load(tmp_path / "a", 0, 0, "cpu"), Q.load(tmp_path / "k", 0, 0, "cpu")
    assert "ilogs_kv_heads" not in m.config and [l.nkv for l in m.layers] == [4, 4, 4]
    assert torch.equal(hidden(Q, m), hidden(Q, mk))
    Q.merge_and_save(m, tmp_path / "a", tmp_path / "b")
    assert "ilogs_kv_heads" not in json.loads((tmp_path / "b" / "config.json").read_text())
    assert (tmp_path / "a" / "model.safetensors").read_bytes() == (tmp_path / "b" / "model.safetensors").read_bytes()


def test_fewer_heads_equal_duplicated_heads(tmp_path, monkeypatch):
    """A layer with 2 KV heads computes what a 4-head layer with each head stored twice computes."""
    from ilogs_research.finetune import qwen3 as Q
    monkeypatch.setattr(Q, "flex_attention", dense_attn)
    monkeypatch.setattr(Q, "doc_block_mask", lambda doc, T: None)
    sd = write_ckpt(tmp_path / "two", dict(CFG, ilogs_kv_heads=[4, 2, 4]))
    for n in ("k_proj", "v_proj"):
        w = sd[f"model.layers.1.self_attn.{n}.weight"]
        sd[f"model.layers.1.self_attn.{n}.weight"] = w.view(2, 1, 8, 32).expand(2, 2, 8, 32).reshape(32, 32).contiguous()
    (tmp_path / "four").mkdir()
    save_file(sd, str(tmp_path / "four" / "model.safetensors"), metadata={"format": "pt"})
    (tmp_path / "four" / "config.json").write_text(json.dumps(CFG))
    assert torch.equal(hidden(Q, Q.load(tmp_path / "two", 0, 0, "cpu")), hidden(Q, Q.load(tmp_path / "four", 0, 0, "cpu")))


def test_kv_merge_chosen_layers(tmp_path):
    sd = write_ckpt(tmp_path / "a")
    out = subprocess.run([sys.executable, "-m", "ilogs_research.finetune.kv_merge", "--model", str(tmp_path / "a"), "--out", str(tmp_path / "m"),
                          "--kv", "1", "--layers", "0,2"], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    cfg = json.loads((tmp_path / "m" / "config.json").read_text())
    assert cfg["ilogs_kv_heads"] == [1, 4, 1] and cfg["num_key_value_heads"] == 4
    new = load_file(str(tmp_path / "m" / "model.safetensors"))
    for k in sd:
        if ".layers.1." in k or "k_proj" not in k and "v_proj" not in k:
            assert torch.equal(sd[k], new[k]), k   # everything else, k_norm included, is untouched
    w = sd["model.layers.2.self_attn.k_proj.weight"].float().view(1, 4, 8, 32).mean(1).reshape(8, 32).to(torch.bfloat16)
    assert torch.equal(new["model.layers.2.self_attn.k_proj.weight"], w)
    from ilogs_research.finetune import train as TR
    base, kv = TR.flops_per_token(CFG, 0, True)[0], TR.flops_per_token(cfg, 0, True)[0]
    assert base - kv == 6 * 2 * 2 * 32 * 3 * 8  # two layers lose 3 heads of k and v rows
