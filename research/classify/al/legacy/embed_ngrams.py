"""Aug-Linear document embeddings over the n-gram dictionary: embed every n-gram seen in train with an LM, then
sum per document. Validation and test documents use only their n-grams found in this dictionary (unseen ones are
dropped), so no LM runs at test time.

One process per GPU; rank r embeds the train n-grams j with j % world == r, then computes its partial document
sums X_r = counts[:, shard] @ E_shard for every split. `merge` sums the partials into
WORK/emb/<out>/<task>/<split>[_tfidf].npy  (plain or TF-IDF-weighted sums)
plus WORK/emb/<out>/<task>/<split>_len.npy (number of dictionary n-gram occurrences per document).

Throughput: n-grams are sorted by token length and batched by a token budget, so padding is small.
MFU = 2 * non-embedding params * real tokens / time / 989 TFLOP/s (H100 dense BF16).

Usage: python -m al.legacy.embed_ngrams --task T --model qwen3-emb-0.6b [--ckpt DIR] --out NAME --rank R --world W
       python -m al.legacy.embed_ngrams --task T --out NAME --merge --world W
"""

import argparse
import json
import os
import time

import numpy as np
import pyarrow.parquet as pq
import scipy.sparse as sp
import torch
from transformers import AutoModel, AutoTokenizer

from al.tasks import SPLITS, WORK

H100_PEAK = 989e12

# key -> (hf id, pooling, output dim kept)
MODELS = {
    "qwen3-emb-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "last", None),
    # larger Qwen3 embedders, truncated to their 1,024-d Matryoshka prefix (same width as the models above)
    "qwen3-emb-4b": ("Qwen/Qwen3-Embedding-4B", "last", 1024),
    "qwen3-emb-8b": ("Qwen/Qwen3-Embedding-8B", "last", 1024),
    "voyage-4-nano": ("voyageai/voyage-4-nano", "mean", 1024),
}


def load_model(key: str, ckpt: str | None, device):
    hf_id, pool, dim = MODELS[key]
    path = ckpt or hf_id
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModel.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                      attn_implementation=os.environ.get("ATTN_IMPL", "eager")).to(device).eval()
    return tok, model, pool, dim


def nonembedding_params(model) -> int:
    n = 0
    for name, p in model.named_parameters():
        if "embed" in name or "wte" in name or "tok_embeddings" in name:
            continue
        n += p.numel()
    return n


def tokenize(tok, strings: list[str], pool: str, max_length: int = 64) -> list[list[int]]:
    ids = tok(strings, add_special_tokens=True, truncation=True, max_length=max_length)["input_ids"]
    if pool == "last" and tok.eos_token_id is not None:  # Qwen3-Embedding pools the appended <|endoftext|>
        eos = tok.convert_tokens_to_ids("<|endoftext|>")
        ids = [x if x and x[-1] == eos else (x[: max_length - 1] + [eos]) for x in ids]
    return ids


def pad_batch(ids: list[list[int]], pad_id: int, left: bool, width: int | None = None):
    maxlen = width or max(len(x) for x in ids)
    batch = np.full((len(ids), maxlen), pad_id, np.int64)
    mask = np.zeros((len(ids), maxlen), np.int64)
    for r, x in enumerate(ids):
        if left:
            batch[r, maxlen - len(x):] = x
            mask[r, maxlen - len(x):] = 1
        else:
            batch[r, : len(x)] = x
            mask[r, : len(x)] = 1
    return torch.from_numpy(batch), torch.from_numpy(mask)


@torch.inference_mode()
def embed_ids(model, ids: list[list[int]], pool: str, dim, device, pad_id: int, token_budget: int):
    """Embed token-id lists; returns bf16 [len(ids), d] on device, plus the real-token count.

    N-grams are bucketed by exact token length, so every batch is a dense [rows, L] block with no padding
    and no attention mask (mean pooling is then a plain mean; last-token pooling is position -1).
    """
    lens = np.fromiter((len(x) for x in ids), np.int64, len(ids))
    out = None
    n_tok = 0
    for L in np.unique(lens):
        idx = np.flatnonzero(lens == L)
        T = np.array([ids[k] for k in idx], dtype=np.int64).reshape(len(idx), L)
        rows = max(1, token_budget // int(L))
        Tt = torch.from_numpy(T).pin_memory()
        it = torch.from_numpy(idx).to(device)
        for r0 in range(0, len(idx), rows):
            b = Tt[r0 : r0 + rows].to(device, non_blocking=True)
            h = model(input_ids=b).last_hidden_state
            e = h[:, -1] if pool == "last" else h.mean(1)
            if dim:
                e = e[:, :dim]
            if out is None:
                out = torch.empty((len(ids), e.shape[1]), dtype=torch.bfloat16, device=device)
            out[it[r0 : r0 + rows]] = e.to(torch.bfloat16)
        n_tok += int(L) * len(idx)
    return out, n_tok


def tokenize_threaded(tok, strings, pool, chunk=200_000):
    """Tokenize in chunks on a thread pool (the Rust tokenizer releases the GIL)."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as ex:
        parts = ex.map(lambda i: tokenize(tok, strings[i : i + chunk], pool), range(0, len(strings), chunk))
        return [x for p in parts for x in p]


def run_rank(a):
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    src = WORK / "ngrams" / f"{a.task}_n{a.n}"
    part = WORK / "partial" / a.out / a.task
    part.mkdir(parents=True, exist_ok=True)
    tab = pq.read_table(src / "ngrams.parquet")
    V = tab.num_rows
    cols = np.arange(a.rank, V, a.world)
    cols = cols[tab["train_df"].to_numpy()[cols] > 0]  # the dictionary: n-grams seen in train
    strings = tab["ngram"].take(cols).to_pylist()
    tok, model, pool, dim = load_model(a.model, a.ckpt, device)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    if not a.no_compile:
        model = torch.compile(model, dynamic=True)
    t0 = time.time()
    pre = WORK / "tok" / a.model / a.task / "ngrams_off.npy"
    if pre.exists():
        from al.legacy.pretokenize import load as load_tok
        ids = load_tok(a.task, a.model, "ngrams", rows=cols)
    else:
        ids = tokenize_threaded(tok, strings, pool)
    t_tok = time.time() - t0
    # Warm up / compile on one sample per (length, full-batch) shape so timing below is steady state.
    torch.cuda.synchronize()
    tw = time.time()
    lens = np.fromiter((len(x) for x in ids), np.int64, len(ids))
    warm = [ids[i] for L in np.unique(lens) for i in np.flatnonzero(lens == L)[: max(1, a.token_budget // int(L)) + 1]]
    embed_ids(model, warm, pool, dim, device, pad_id, a.token_budget)
    torch.cuda.synchronize()
    t_warm = time.time() - tw
    t1 = time.time()
    E, n_tok = embed_ids(model, ids, pool, dim, device, pad_id, a.token_budget)
    torch.cuda.synchronize()
    t_emb = time.time() - t1
    nparams = nonembedding_params(model)
    stats = {"rank": a.rank, "ngrams": len(strings), "tokens": n_tok, "tokenize_sec": t_tok, "warmup_sec": t_warm, "embed_sec": t_emb,
             "tok_per_s": n_tok / t_emb, "ngrams_per_s": len(strings) / t_emb,
             "mfu": 2 * nparams * n_tok / t_emb / H100_PEAK, "nonemb_params": nparams}
    print(json.dumps(stats), flush=True)
    del model
    torch.cuda.empty_cache()
    if a.bench:
        return
    # Partial document sums, in column chunks so only a chunk of E is ever held in fp32.
    n_train_docs = sp.load_npz(src / "counts_train.npz").shape[0]
    idf = (np.log((1 + n_train_docs) / (1 + tab["train_df"].to_numpy()[cols])) + 1).astype(np.float32)
    for split in SPLITS:
        D = sp.load_npz(src / f"counts_{split}.npz")[:, cols].tocsc()
        # TF-IDF variant (as Luxical weights n-grams): sublinear tf x smoothed train idf.
        Dt = D.copy()
        Dt.data = ((1 + np.log(Dt.data)) * np.repeat(idf, np.diff(Dt.indptr))).astype(np.float32)
        for suffix, Dv in (("", D), ("_tfidf", Dt)):
            Ev = E
            res = torch.zeros((D.shape[0], E.shape[1]), dtype=torch.float32, device=device)
            for c0 in range(0, Dv.shape[1], a.col_chunk):
                blk = Dv[:, c0 : c0 + a.col_chunk].tocsr()
                t = torch.sparse_csr_tensor(torch.from_numpy(blk.indptr).to(device), torch.from_numpy(blk.indices).to(device),
                                            torch.from_numpy(blk.data.astype(np.float32)).to(device), size=blk.shape)
                res += t @ Ev[c0 : c0 + a.col_chunk].float()
            np.save(part / f"rank{a.rank}_{split}{suffix}.npy", res.cpu().numpy())
            del Ev, res
    stats["total_sec"] = time.time() - t0
    (part / f"rank{a.rank}_stats.json").write_text(json.dumps(stats))


def merge(a):
    src = WORK / "ngrams" / f"{a.task}_n{a.n}"
    part = WORK / "partial" / a.out / a.task
    out = WORK / "emb" / a.out / a.task
    out.mkdir(parents=True, exist_ok=True)
    stats = [json.loads((part / f"rank{r}_stats.json").read_text()) for r in range(a.world)]
    seen = pq.read_table(src / "ngrams.parquet", columns=["train_df"])["train_df"].to_numpy() > 0
    for split in SPLITS:
        D = sp.load_npz(src / f"counts_{split}.npz")
        np.save(out / f"{split}_len.npy", np.asarray(D[:, seen].sum(1)).ravel().astype(np.float32))
        for suffix in ["", "_tfidf"]:
            if not all((part / f"rank{r}_{split}{suffix}.npy").exists() for r in range(a.world)):
                continue
            X = sum(np.load(part / f"rank{r}_{split}{suffix}.npy") for r in range(a.world))
            np.save(out / f"{split}{suffix}.npy", X)
    tot = {"ngrams": sum(s["ngrams"] for s in stats), "tokens": sum(s["tokens"] for s in stats),
           "gpu_sec_embed": sum(s["embed_sec"] for s in stats), "max_rank_total_sec": max(s["total_sec"] for s in stats),
           "mfu_mean": float(np.mean([s["mfu"] for s in stats])), "world": a.world, "model": a.model, "ckpt": a.ckpt}
    (out / "embed_stats.json").write_text(json.dumps(tot, indent=1))
    for f in part.glob("rank*.npy"):
        f.unlink()
    print(json.dumps(tot))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--token-budget", type=int, default=65536)
    ap.add_argument("--col-chunk", type=int, default=1_000_000)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--bench", action="store_true", help="only embed (no sums), print throughput/MFU")
    a = ap.parse_args()
    merge(a) if a.merge else run_rank(a)
