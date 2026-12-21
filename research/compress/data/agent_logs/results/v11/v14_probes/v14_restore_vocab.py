"""Post-v14 test: the v14 body with the full Qwen3 vocabulary restored from v12 (rows on the int8 m63 grid). python v14_restore_vocab.py <v14 merged> <v12 merged> <dst>"""
import json, os, shutil, sys
import torch
from safetensors.torch import load_file, save_file
from ilogs_research.finetune import qwen3 as Q
src, v12, dst = sys.argv[1:4]
os.makedirs(dst, exist_ok=True)
sd, e12 = load_file(src + "/model.safetensors"), load_file(v12 + "/model.safetensors")["model.embed_tokens.weight"]
q, s, m, e = Q.embed_rows(e12.float(), "m63")
sd["model.embed_tokens.weight"] = (q.float() * s).to(e12.dtype)
save_file(sd, dst + "/model.safetensors", metadata={"format": "pt"})
cfg, c12 = json.load(open(src + "/config.json")), json.load(open(v12 + "/config.json"))
for k in ("vocab_size", "bos_token_id", "eos_token_id", "pad_token_id"):
    if k in c12: cfg[k] = c12[k]
cfg.pop("ilogs_vocab_keep", None)
json.dump(cfg, open(dst + "/config.json", "w"), indent=2)
for f in os.listdir(v12):
    if f.startswith(("tokenizer", "vocab", "merges", "generation", "special", "added")):
        shutil.copy(os.path.join(v12, f), os.path.join(dst, f))
shutil.copy(src + "/model_int8.safetensors", dst + "/model_int8.safetensors")
print(dst, tuple(sd["model.embed_tokens.weight"].shape), "m range", int(m.min()), int(m.max()), "log2 step", e, sorted(os.listdir(dst)))
