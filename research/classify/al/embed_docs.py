"""Embed whole documents with Qwen3-Embedding-0.6B (the transformer baseline of Luxical 2.0 Table 2), timed.

-> WORK/emb/qwen3-emb-0.6b-docs/<task>/<split>.npy (float32, L2-normalized, last-token pooling as the model card)
and results/baselines/qwen3-emb-0.6b-docs/<task>.json (per split: documents, tokens, GPU seconds).
Documents are truncated to --max-len tokens (512; the paper does not state its length), sorted by length and batched
by a token budget, bf16 on one GPU. The MLP probe is then fit with al.run_probe (--head mlp --std 0), as for Luxical-Two.
Usage: python -m al.embed_docs --task goemotions
"""

import argparse
import json
import time

import numpy as np
import torch
from imodelsx.auglinear.fast import load_encoder

from al.run_api import ROOT
from al.tasks import SPLITS, TASKS, WORK, load_split

NAME = "qwen3-emb-0.6b-docs"


@torch.inference_mode()
def embed(enc, tok, texts, max_len, budget=262144):
    ids = tok(texts, add_special_tokens=True, truncation=True, max_length=max_len)["input_ids"]
    lens = np.array([len(x) for x in ids])
    order = np.argsort(-lens)
    out = np.empty((len(texts), enc.config.hidden_size), np.float32)
    pad = tok.pad_token_id
    i = 0
    while i < len(order):
        L = int(lens[order[i]])
        b = order[i: i + max(1, budget // L)]
        T = torch.full((len(b), L), pad, dtype=torch.long)
        for r, j in enumerate(b):
            T[r, : lens[j]] = torch.tensor(ids[j])
        n = torch.tensor(lens[b], device="cuda")
        # right padding after the pooled last token: causal attention never sees it, so no mask is needed
        h = enc(input_ids=T.cuda()).last_hidden_state
        e = torch.nn.functional.normalize(h[torch.arange(len(b), device="cuda"), n - 1].float(), dim=-1)
        out[b] = e.cpu().numpy()
        i += len(b)
    return out, int(lens.sum())


def main(a):
    tok, enc = load_encoder("Qwen/Qwen3-Embedding-0.6B", "cuda")
    embed(enc, tok, ["warm up"] * 8, a.max_len)
    d = WORK / "emb" / NAME / a.task
    d.mkdir(parents=True, exist_ok=True)
    info = {"task": a.task, "max_len": a.max_len, "gpu": torch.cuda.get_device_name()}
    for s in SPLITS:
        texts = load_split(a.task, s)[0]
        torch.cuda.synchronize()
        t0 = time.time()
        E, ntok = embed(enc, tok, texts, a.max_len)
        torch.cuda.synchronize()
        info[s] = {"docs": len(texts), "tokens": ntok, "sec": time.time() - t0}
        np.save(d / f"{s}.npy", E)
        print(json.dumps({s: info[s]}), flush=True)
    out = ROOT / "results" / "baselines" / NAME / f"{a.task}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--max-len", type=int, default=512)
    main(ap.parse_args())
