"""Fine-tune a base encoder on one task's TRAIN split (full documents), as Aug-Linear does before
embedding n-grams with the fine-tuned model. Validation is only scored for logging; test is never read.

Model: encoder + pooling (as in al.legacy.embed_ngrams) + linear head; CE (multiclass) or BCE (binary,
multilabel). AdamW, linear warmup (5%) and decay, bf16 autocast, 1 epoch, documents truncated to
--max-len tokens. Saves the encoder (no head) + tokenizer to /data20/chandan.singh/models/aug-linear/.

Usage: python -m al.legacy.finetune --task arxiv_subject --model qwen3-emb-0.6b [--max-train 400000]
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from al.legacy.embed_ngrams import H100_PEAK, MODELS, load_model, nonembedding_params, pad_batch, tokenize
from al.tasks import TASKS, load_split

CKPT_ROOT = Path("/data20/chandan.singh/models/aug-linear")
LR = {"qwen3-emb-0.6b": 2e-5, "voyage-4-nano": 3e-5, "qwen3-emb-4b": 2e-5,
      "qwen3-emb-8b": 1e-5}


def pool_hidden(h, mask, pool, dim):
    if pool == "last":
        e = h[:, -1]
    else:
        mf = mask.unsqueeze(-1).to(h.dtype)
        e = (h * mf).sum(1) / mf.sum(1)
    return e[:, :dim] if dim else e


def encode_targets(task, ys, labels):
    kind = TASKS[task][0]
    if kind == "binary":
        return torch.tensor(np.asarray(ys, np.float32)).unsqueeze(1)
    idx = {l: i for i, l in enumerate(labels)}
    if kind == "multiclass":
        return torch.tensor([idx[y] for y in ys])
    t = torch.zeros(len(ys), len(labels))
    for r, y in enumerate(ys):
        for l in y:
            if l in idx:
                t[r, idx[l]] = 1
    return t


def bag_pool(h, lens, mask, pool):
    """Pool each right-padded n-gram sequence: last real token (causal models) or masked mean."""
    if pool == "last":
        return h[torch.arange(h.shape[0], device=h.device), lens - 1]
    mf = mask.unsqueeze(-1).to(h.dtype)
    return (h * mf).sum(1) / mf.sum(1)


class NgramBags:
    """Samples K n-grams per document (with replacement, prob. proportional to count), so the mean of their
    embeddings is an unbiased estimate of the mean-pooled Aug-Linear feature of the document."""

    def __init__(self, task, model, split, rows, k, pad_id, max_tok=16, seed=0):
        import scipy.sparse as sp
        from al.tasks import WORK
        self.C = sp.load_npz(WORK / "ngrams" / f"{task}_n2" / f"counts_{split}.npz").tocsr()[rows]
        d = WORK / "tok" / model / task
        self.flat = np.load(d / "ngrams_ids.npy")  # in RAM: random gathers from an NFS mmap are slow
        self.off = np.load(d / "ngrams_off.npy")
        self.k, self.pad_id, self.max_tok = k, pad_id, max_tok
        self.rng = np.random.default_rng(seed)

    def batch(self, docs):
        docs = np.asarray(list(docs))
        st, en = self.C.indptr[docs], self.C.indptr[docs + 1]
        nn_ = en - st
        # concatenated count weights of the batch's documents and their running sum
        sel = np.concatenate([np.arange(a_, b_) for a_, b_ in zip(st, en)]) if nn_.sum() else np.zeros(0, np.int64)
        G = np.cumsum(self.C.data[sel].astype(np.float64))
        dstart = np.concatenate([[0], np.cumsum(nn_)[:-1]])
        base = np.where(dstart > 0, G[np.maximum(dstart - 1, 0)], 0.0)
        tot = np.where(nn_ > 0, G[np.maximum(dstart + nn_ - 1, 0)] - base, 1.0)
        u = self.rng.random((len(docs), self.k))
        tgt = base[:, None] + u * tot[:, None]
        pick = np.searchsorted(G, tgt.ravel(), side="right")
        pick = np.minimum(pick, np.repeat(dstart + np.maximum(nn_, 1) - 1, self.k))
        cols = self.C.indices[sel][pick] if len(sel) else np.zeros(len(docs) * self.k, np.int64)
        o0, o1 = self.off[cols], self.off[cols + 1]
        L = np.minimum(o1 - o0, self.max_tok)
        long_ = (o1 - o0) > self.max_tok  # keep the final (end-of-text) token for last-token pooling
        groups = []
        for lo, W in ((0, 4), (4, 8), (8, self.max_tok)):  # width buckets: little padding, few compiled shapes
            idx = np.flatnonzero((L > lo) & (L <= W))
            if len(idx) == 0:
                continue
            ar = np.arange(W)[None, :]
            pos = o0[idx, None] + ar
            lg = long_[idx]
            if lg.any():
                pos[lg, self.max_tok - 1] = o1[idx][lg] - 1
            m = ar < L[idx, None]
            T = np.where(m, self.flat[np.minimum(pos, len(self.flat) - 1)], self.pad_id).astype(np.int64)
            groups.append(tuple(torch.from_numpy(x).pin_memory() for x in (idx, T, m.astype(np.int64), L[idx].astype(np.int64))))
        return groups


def bag_forward(fwd, groups, n, pool, dim, device):
    """Embed the bucketed n-gram groups and scatter back to sampling order: [n, d]."""
    out = None
    for idx, T, m, L in groups:
        m_d = m.to(device, non_blocking=True)
        # causal model + last-token pooling: right padding sits after the pooled token, so no mask is needed
        # (lets SDPA use the flash causal kernel); bidirectional models need the mask
        kw = {} if pool == "last" else {"attention_mask": m_d}
        h = fwd(input_ids=T.to(device, non_blocking=True), **kw).last_hidden_state
        e = bag_pool(h, L.to(device, non_blocking=True), m_d, pool)
        e = e[:, :dim] if dim else e
        if out is None:
            out = torch.empty((n, e.shape[1]), dtype=e.dtype, device=device)
        out[idx.to(device, non_blocking=True)] = e
    return out


def main(a):
    torch.manual_seed(a.seed)
    device = torch.device("cuda")
    kind = TASKS[a.task][0]
    tok, enc, pool, dim = load_model(a.model, None, device)
    if a.optim == "ao8bit_bf16":  # 8B: bf16 weights and grads (fp32 ones alone take 64 GB), stochastic rounding
        enc.to(torch.bfloat16)
    else:
        enc.float()  # fp32 master weights; bf16 autocast for compute
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    def batchify(txts):
        b, m = pad_batch(tokenize(tok, txts, pool, a.max_len), pad_id, left=pool == "last")
        return {"input_ids": b.to(device), "attention_mask": m.to(device)}
    texts, ys = load_split(a.task, "train")
    rng = np.random.default_rng(a.seed)
    sel = rng.permutation(len(texts))[: a.max_train]
    texts = [texts[i] for i in sel]
    ys = [ys[i] for i in sel]
    if kind == "multiclass":
        labels = sorted(set(ys))
    elif kind == "multilabel":
        labels = sorted({l for y in ys for l in y})
    else:
        labels = ["1"]
    with torch.no_grad():
        d = enc(**tok(["x"], return_tensors="pt").to(device)).last_hidden_state.shape[-1]
    head = nn.Linear(dim or d, len(labels)).to(device)
    Y = encode_targets(a.task, ys, labels)
    params = list(enc.parameters()) + list(head.parameters())
    if a.grad_ckpt:
        enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if a.optim == "adam8bit":  # 8-bit AdamW states: lets a 4B model train on one 80 GB GPU with fp32 weights
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(params, lr=a.lr or LR[a.model], weight_decay=0.01, betas=(0.9, 0.98))
    elif a.optim == "ao8bit_bf16":  # torchao 8-bit AdamW; bf16 params updated with stochastic rounding
        from torchao.optim import AdamW8bit
        opt = AdamW8bit(params, lr=a.lr or LR[a.model], weight_decay=0.01, betas=(0.9, 0.98), bf16_stochastic_round=True)
    elif a.optim == "paged8bit":  # same 8-bit AdamW, states paged to CPU memory under GPU memory pressure (8B models)
        import bitsandbytes as bnb
        opt = bnb.optim.PagedAdamW8bit(params, lr=a.lr or LR[a.model], weight_decay=0.01, betas=(0.9, 0.98))
    else:
        opt = torch.optim.AdamW(params, lr=a.lr or LR[a.model], weight_decay=0.01, betas=(0.9, 0.98), fused=True)
    G = a.bs * a.accum  # documents per optimizer step (a.bs per micro-batch, a.accum micro-batches)
    steps = len(texts) // G if a.static else math.ceil(len(texts) / G)
    # --min-steps (bag mode): small train sets get several shuffled passes; each pass resamples every
    # document's n-grams. order[k] = row (within sel) of the k-th training example.
    order = np.arange(len(texts))
    if a.bag and a.min_steps and steps < a.min_steps:
        reps = math.ceil(a.min_steps * G / len(texts))
        order = np.concatenate([np.arange(len(texts))] + [rng.permutation(len(texts)) for _ in range(reps - 1)])
        steps = len(order) // G
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm))))
    nparams = nonembedding_params(enc)
    enc.train()
    t0 = time.time()
    n_tok = 0
    losses = []
    # Tokenize the next batches on a background thread while the GPU trains.
    from concurrent.futures import ThreadPoolExecutor

    from al.tasks import WORK
    pre = (WORK / "tok" / a.model / a.task / "train_off.npy").exists() and a.max_len == 256
    if pre:
        from al.legacy.pretokenize import load as load_tok
        train_ids = load_tok(a.task, a.model, "train", rows=sel)

    if a.bag:
        bags = NgramBags(a.task, a.model, "train", sel, a.bag, pad_id, seed=a.seed)

    def cpu_batch(s):
        sl = slice(s * a.bs, (s + 1) * a.bs)
        if a.bag:
            return bags.batch(order[sl])
        ids = train_ids[sl] if pre else tokenize(tok, texts[sl], pool, a.max_len)
        bt, m = pad_batch(ids, pad_id, left=pool == "last", width=a.max_len if a.static else None)
        return bt.pin_memory(), m.pin_memory()

    pool_ex = ThreadPoolExecutor(4)
    M = steps * a.accum  # micro-batches
    futs = {s: pool_ex.submit(cpu_batch, s) for s in range(min(8, M))}
    fwd = torch.compile(enc, dynamic=not a.static) if a.compile else enc
    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        for mi in range(s * a.accum, (s + 1) * a.accum):
            b = order[mi * a.bs : (mi + 1) * a.bs]
            got = futs.pop(mi).result()
            if mi + 8 < M:
                futs[mi + 8] = pool_ex.submit(cpu_batch, mi + 8)
            if len(b) == 0:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if a.bag:
                    nd = len(b)
                    e = bag_forward(fwd, got, nd * a.bag, pool, dim, device)
                    logits = head(e.view(nd, a.bag, e.shape[-1]).mean(1).float())
                    n_real = sum(int(g[3].sum()) for g in got)
                else:
                    bt, m = got
                    batch = {"input_ids": bt.to(device, non_blocking=True), "attention_mask": m.to(device, non_blocking=True)}
                    h = fwd(**batch).last_hidden_state
                    logits = head(pool_hidden(h, batch["attention_mask"], pool, dim).float())
                    n_real = int(batch["attention_mask"].sum())
            y = Y[torch.from_numpy(b)].to(device)
            loss = F.cross_entropy(logits, y) if kind == "multiclass" else F.binary_cross_entropy_with_logits(logits, y)
            (loss / a.accum).backward()
            n_tok += n_real
            losses.append(loss.item())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if s % 200 == 0 or s == steps - 1:
            el = time.time() - t0
            print(json.dumps({"step": s, "of": steps, "loss": float(np.mean(losses[-200:])), "sec": round(el),
                              "mfu": round(6 * nparams * n_tok / el / H100_PEAK, 3)}), flush=True)
    train_sec = time.time() - t0
    # quick validation score (accuracy / micro-F1 at 0.5) for sanity only
    enc.eval()
    vt, vy = load_split(a.task, "validation")
    vt, vy = vt[:5000], vy[:5000]
    preds = []
    if a.bag:
        vb = NgramBags(a.task, a.model, "validation", np.arange(len(vt)), a.bag, pad_id, seed=1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(vt), a.bs):
                nd = min(a.bs, len(vt) - i)
                e = bag_forward(enc, vb.batch(range(i, i + nd)), nd * a.bag, pool, dim, device)
                preds.append(head(e.view(nd, a.bag, e.shape[-1]).mean(1).float()).cpu())
    for i in (range(0, len(vt), 256) if not a.bag else []):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            batch = batchify(vt[i : i + 256])
            preds.append(head(pool_hidden(enc(**batch).last_hidden_state, batch["attention_mask"], pool, dim).float()).cpu())
    P = torch.cat(preds)
    VY = encode_targets(a.task, vy, labels)
    if kind == "multiclass":
        val = float((P.argmax(1) == VY).float().mean())
    else:
        pb = (P > 0).float()
        tp = (pb * VY).sum()
        val = float(2 * tp / (pb.sum() + VY.sum()))
    out = CKPT_ROOT / f"{a.model}__{a.task}{'_bag' if a.bag else ''}"
    out.mkdir(parents=True, exist_ok=True)
    enc.to(torch.bfloat16).save_pretrained(out)
    tok.save_pretrained(out)
    # save_pretrained does not copy remote code (voyage-4-nano's modeling_qwen3_bidirectional.py); copy it so the
    # checkpoint loads with trust_remote_code.
    import shutil
    from huggingface_hub import snapshot_download
    for f in Path(snapshot_download(MODELS[a.model][0], allow_patterns=["*.py"])).glob("*.py"):
        shutil.copy(f, out / f.name)
    info = {"task": a.task, "model": a.model, "n_train": len(texts), "steps": steps, "bs": a.bs, "accum": a.accum, "lr": a.lr or LR[a.model],
            "max_len": a.max_len, "bag": a.bag, "min_steps": a.min_steps, "optim": a.optim, "train_sec": train_sec, "tokens": n_tok,
            "mfu": 6 * nparams * n_tok / train_sec / H100_PEAK, "val_quick": val,
            "val_metric": "accuracy" if kind == "multiclass" else "micro-F1@0.5 (binary: F1)"}
    (out / "finetune_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--max-train", type=int, default=400_000)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--bag", type=int, default=0, help="K>0: train on bags of K sampled n-grams per document (the"
                    " Aug-Linear model end to end) instead of full documents; ckpt saved as <model>__<task>_bag")
    ap.add_argument("--optim", default="adamw", choices=["adamw", "adam8bit", "paged8bit", "ao8bit_bf16"])
    ap.add_argument("--accum", type=int, default=1, help="micro-batches of --bs per optimizer step (gradient accumulation)")
    ap.add_argument("--grad-ckpt", action="store_true", help="activation checkpointing (large models)")
    ap.add_argument("--min-steps", type=int, default=0, help="bag mode: repeat shuffled passes until this many steps")
    ap.add_argument("--static", action="store_true", help="pad every batch to [bs, max-len]; drop the last partial batch")
    main(ap.parse_args())
