"""Stand-in checkpoints with fewer KV heads, for engine timing and exactness only (report 01b Sec. 10).

Mean-pools the k_proj / v_proj rows of ilogs-lm-0.02 over groups of KV heads (8 -> 4 or 2 KV heads, 16 query heads kept),
as GQA conversion does before training. The model is untrained for this, so only speed and bit-exactness are meaningful.
Writes /data20/chandan.singh/models/tmp/ilogs-lm-0.02-kv{N} (config, tokenizer, model.safetensors).

    python data/benchmarks/make_kv_pooled.py 4 2
"""
import json, shutil, sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

SRC = Path("/data20/chandan.singh/models/ilogs-lm-0.02")
OUT = Path("/data20/chandan.singh/models/tmp")


def main():
    cfg = json.load(open(SRC / "config.json"))
    w = load_file(str(SRC / "model.safetensors"))
    nkv, hd = cfg["num_key_value_heads"], cfg["head_dim"]
    for n in map(int, sys.argv[1:]):
        g = nkv // n
        o = {}
        for k, v in w.items():
            if k.endswith(("k_proj.weight", "v_proj.weight")):
                o[k] = v.view(n, g, hd, -1).float().mean(1).reshape(n * hd, -1).to(v.dtype).contiguous()
            elif k.endswith(("k_proj.bias", "v_proj.bias")):
                o[k] = v.view(n, g, hd).float().mean(1).reshape(-1).to(v.dtype).contiguous()
            else:
                o[k] = v
        d = OUT / f"ilogs-lm-0.02-kv{n}"
        d.mkdir(parents=True, exist_ok=True)
        c = dict(cfg, num_key_value_heads=n)
        json.dump(c, open(d / "config.json", "w"), indent=1)
        for f in SRC.iterdir():
            if f.name.startswith(("tokenizer", "vocab", "merges", "generation_config", "special_tokens")):
                shutil.copy(f, d / f.name)
        save_file(o, str(d / "model.safetensors"), metadata={"format": "pt"})
        print("wrote", d, flush=True)


if __name__ == "__main__":
    main()
