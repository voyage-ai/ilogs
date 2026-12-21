"""Stage 1 of a two-stage recipe: post-train the encoder once on all safety categories, so its n-gram embeddings carry
safety signal in general; stage 2 is the small per-category fine-tune (sc.augx --init <this encoder>).

Same objective as the per-category fine-tune (fast.finetune_encoder, whole-document n-gram bags, last-token pooling, one
linear head with a binary loss), on all categories at once: every category's word 1-2-grams are tokenized with that
category's instruction prefix (sc.augx.INSTR), so one n-gram has a different input per category, and documents of all
categories are mixed in each batch (block-diagonal n-gram counts). The instruction tells the encoder which policy to
judge; the head is shared. Data: each category's fit split (never calibration or eval rows), at most --max-docs per
category (random, seed 0), plus the targeted synthetic training pairs (waves 1-2) repeated --syn times.

Output: /data20/chandan.singh/models/sc_posttrain<SUF>/<name>/ (encoder + tokenizer + meta.json).
Usage: SC_V3=1 python -m sc.posttrain --name pt06-lr2e-05 [--model 0.6b] [--lr 2e-5] [--epochs 1] [--max-docs 60000]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from sc.augx import CATS, CKPTS, INSTR, SUF, load
from sc.train import add_synth

MODELS = Path("/data20/chandan.singh/models/sc_posttrain" + SUF)


def main(a):
    import torch
    from imodelsx.auglinear import fast

    out = MODELS / a.name
    out.mkdir(parents=True, exist_ok=True)
    tok, enc = fast.load_encoder(CKPTS[a.model], "cuda")
    rng = np.random.default_rng(0)
    Cs, flats, offs, ys, sizes = [], [], [], [], {}
    n_tok = 0
    t0 = time.time()
    for c in CATS:
        fit, _, _ = load(c, a.cap)
        if len(fit) > a.max_docs:
            fit = fit.iloc[np.sort(rng.choice(len(fit), a.max_docs, replace=False))]
        fit = add_synth(fit.reset_index(drop=True), c, a.syn)
        fit = fit.assign(text=fit.text.map(lambda t: " ".join(t.split()[:a.cap])))  # synthetic texts too
        grams, C = fast.count_ngrams(list(fit.text), min_frequency=a.min_freq)
        f, o = fast.tokenize_strings(tok, grams, f"Instruct: {INSTR[c]}\nQuery:")
        Cs.append(C.tocsr())
        flats.append(f)
        offs.append(o[1:] + n_tok if offs else o + n_tok)
        n_tok += len(f)
        ys.append(np.asarray(fit.label, np.int64))
        sizes[c] = {"docs": len(fit), "pos": int(fit.label.sum()), "ngrams": len(grams)}
        print(c, sizes[c], flush=True)
    C = sp.block_diag(Cs, format="csr")
    flat, off, y = np.concatenate(flats), np.concatenate(offs), np.concatenate(ys)
    t_prep = time.time() - t0
    print(f"{C.shape[0]:,} documents, {C.shape[1]:,} prefixed n-grams, {len(flat):,} tokens ({t_prep:.0f} s)", flush=True)
    t0 = time.time()
    fast.finetune_encoder(enc, tok, "binary", y, counts=C, flat=flat, off=off, mode="ngram_bags", pooling="last", dim=None,
                          n_outputs=1, seed=0, verbose=True, epochs=a.epochs, lr=a.lr, batch_size=128, bag_size=None,
                          min_steps=0, max_length=256, compile=True, grad_checkpointing=True, grad_accum=a.grad_accum,
                          **({"optimizer": "adamw8bit"} if a.model != "0.6b" else {}))
    info = dict(fast.finetune_encoder.last_info)
    enc.to(torch.bfloat16)
    enc.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "meta.json").write_text(json.dumps({"args": vars(a), "checkpoint": CKPTS[a.model], "sizes": sizes,
                                               "n_docs": int(C.shape[0]), "n_ngrams": int(C.shape[1]),
                                               "prep_sec": t_prep, "train_sec": time.time() - t0, "finetune": info}, indent=1))
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="0.6b", choices=list(CKPTS))
    ap.add_argument("--cap", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-docs", type=int, default=60_000)
    ap.add_argument("--syn", type=int, default=5, help="repeats of the synthetic training pairs")
    ap.add_argument("--min-freq", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    main(ap.parse_args())
