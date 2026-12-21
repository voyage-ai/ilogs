"""Merge the key / value heads of a coder model in pairs (report 02 Sec. 7 sketch): Qwen3-0.6B has 16 query heads over 8
KV heads (grouped-query attention, 2 query heads per KV head); this writes an HF checkpoint with num_key_value_heads = 4
(4 query heads per KV head), which halves the KV cache and the k / v projections. The merged model must be healed
(il02_heal.sbatch with MODEL = this checkpoint and TEACHER = the model it came from); nothing here is quantized.

KV head i serves query heads i * (nh / nkv) ... (transformers repeat_kv), so merging KV heads (2j, 2j + 1) puts query
heads 4j .. 4j + 3 on one KV head. --init:
  mean  k_proj and v_proj rows of the two heads are averaged (k_norm, shared by all heads, renormalises the mean key).
        Every query head sees a perturbed key and value.
  keep  the first head of each pair is kept as is: query heads 4j, 4j + 1 compute exactly what they did, and the o_proj
        columns of query heads 4j + 2, 4j + 3 (whose KV head is gone) are zeroed, so the start point is the model with
        half its query heads pruned, with no wrong signal; healing regrows them.
Which start heals better is not known: score both unhealed with heldout_eval.py and heal the better one.
--layers 1,6,8,13 merges only those stored layers (v11 E9: fewer KV heads in the global layers of a hybrid): the other
layers keep their heads, num_key_value_heads is unchanged and config.json gets "ilogs_kv_heads", one entry per stored
layer (read by qwen3.load and the engine, research/compress/ilogs_research/engine_gkv.py).
Run: .venv/bin/python -m ilogs_research.finetune.kv_merge --model DIR --out DIR [--kv 4] [--init mean|keep] [--layers 1,6,8,13]
"""
import argparse, json, os, shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kv", type=int, default=4, help="KV heads after the merge (must divide the current count)")
    ap.add_argument("--init", default="mean", choices=["mean", "keep"])
    ap.add_argument("--layers", default=None, help="comma list of stored layer indices to merge (default: every layer)")
    a = ap.parse_args()
    src, out = Path(a.model), Path(a.out)
    cfg = json.loads((src / "config.json").read_text())
    nh, nkv, hd, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["hidden_size"]
    assert nkv % a.kv == 0 and nh % a.kv == 0, (nkv, a.kv)
    g = nkv // a.kv  # KV heads merged into one
    sd = {}
    for f in sorted(src.glob("*.safetensors")):
        sd.update(load_file(str(f)))
    sel = sorted(int(x) for x in a.layers.split(",")) if a.layers else list(range(cfg["num_hidden_layers"]))
    assert all(0 <= i < cfg["num_hidden_layers"] for i in sel) and not cfg.get("ilogs_kv_heads"), (sel, cfg.get("ilogs_kv_heads"))
    for i in sel:
        p = f"model.layers.{i}.self_attn."
        for n in ("k_proj", "v_proj"):
            W = sd[p + n + ".weight"]
            assert W.shape == (nkv * hd, d), W.shape
            W = W.float().view(a.kv, g, hd, d)
            sd[p + n + ".weight"] = (W.mean(1) if a.init == "mean" else W[:, 0]).reshape(a.kv * hd, d).to(torch.bfloat16).contiguous()
        if a.init == "keep":
            O = sd[p + "o_proj.weight"].clone().view(d, nh, hd)  # columns = query heads
            per = nh // nkv  # query heads per old KV head
            lost = [h for h in range(nh) if (h // per) % g != 0]
            O[:, lost] = 0
            sd[p + "o_proj.weight"] = O.view(d, nh * hd).contiguous()
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in sd.items()}, str(out / "model.safetensors"), metadata={"format": "pt"})
    for f in os.listdir(src):
        if os.path.isfile(src / f) and not f.endswith(".safetensors") and not f.endswith(".sha256"):
            shutil.copy(src / f, out / f)
    if a.layers:
        cfg["ilogs_kv_heads"] = [a.kv if i in sel else nkv for i in range(cfg["num_hidden_layers"])]
    else:
        cfg["num_key_value_heads"] = a.kv
    cfg["ilogs_kv_merge"] = dict(source=str(src), kv_heads_before=nkv, init=a.init, **(dict(layers=sel) if a.layers else {}))
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    import hashlib
    h = hashlib.sha256()
    with open(out / "model.safetensors", "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    (out / "model.safetensors.sha256").write_text(h.hexdigest() + "  model.safetensors\n")
    print(json.dumps(dict(out=str(out), layers=cfg["num_hidden_layers"], kv_heads=f"{nkv} -> {a.kv}", init=a.init, merged_layers=sel,
                          params=sum(v.numel() for v in sd.values()))))


if __name__ == "__main__":
    main()
