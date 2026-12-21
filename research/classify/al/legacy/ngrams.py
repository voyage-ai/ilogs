"""Word n-gram extraction for Aug-Linear (Singh et al., Nat. Commun. 2023).

Each document is split into word tokens (unicode \\w+ runs and single punctuation characters, case kept so
code and proper nouns survive), and all 1..n-grams are counted. Output per task:
  ngrams.parquet           unique n-gram strings over train+validation+test (column `ngram`), plus
                           `train_df` (number of train docs containing it; 0 = unseen in train)
  counts_<split>.npz       scipy CSR (docs x ngrams) raw counts
Aug-Linear's document embedding is counts @ E, where E[j] is the LM embedding of n-gram j.

Usage: python -m al.legacy.ngrams --task arxiv_subject --n 2 [--procs 48]
"""

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import regex
import scipy.sparse as sp

from al.tasks import SPLITS, WORK, load_split

TOKEN_RE = regex.compile(r"\w+|[^\w\s]", regex.UNICODE)
CHUNK = 2000


def doc_ngrams(text: str, n: int) -> list[str]:
    toks = TOKEN_RE.findall(text)
    out = list(toks)
    for k in range(2, n + 1):
        out.extend(" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1))
    return out


def _chunk_counts(args):
    texts, n = args
    vocab: dict[str, int] = {}
    indptr = [0]
    indices: list[int] = []
    data: list[int] = []
    for text in texts:
        local: dict[int, int] = {}
        for g in doc_ngrams(text, n):
            j = vocab.setdefault(g, len(vocab))
            local[j] = local.get(j, 0) + 1
        indices.extend(local.keys())
        data.extend(local.values())
        indptr.append(len(indices))
    return list(vocab), np.asarray(indptr, np.int64), np.asarray(indices, np.int64), np.asarray(data, np.int32)


def build(task: str, n: int, procs: int) -> None:
    out = WORK / "ngrams" / f"{task}_n{n}"
    out.mkdir(parents=True, exist_ok=True)
    gvocab: dict[str, int] = {}
    stats = {"task": task, "n": n}
    t0 = time.time()
    mats = {}
    with Pool(procs) as pool:
        for split in SPLITS:
            texts, _ = load_split(task, split)
            chunks = [(texts[i : i + CHUNK], n) for i in range(0, len(texts), CHUNK)]
            rows = []
            for vocab, indptr, indices, data in pool.imap(_chunk_counts, chunks, chunksize=1):
                remap = np.fromiter((gvocab.setdefault(g, len(gvocab)) for g in vocab), np.int64, len(vocab))
                rows.append((indptr, remap[indices], data))
            # Stitch the chunk CSRs; the column count is fixed at the end.
            indptr = [np.zeros(1, np.int64)]
            off = 0
            for ip, _, _ in rows:
                indptr.append(ip[1:] + off)
                off += ip[-1]
            mats[split] = (
                np.concatenate([r[2] for r in rows]),
                np.concatenate([r[1] for r in rows]),
                np.concatenate(indptr),
            )
            stats[f"{split}_docs"] = len(texts)
            stats[f"{split}_nnz"] = int(off)
            stats[f"vocab_after_{split}"] = len(gvocab)
            print(f"{task} {split}: {len(texts):,} docs, vocab {len(gvocab):,}, {time.time()-t0:.0f}s", flush=True)
    V = len(gvocab)
    for split, (data, indices, indptr) in mats.items():
        m = sp.csr_matrix((data, indices, indptr), shape=(len(indptr) - 1, V))
        sp.save_npz(out / f"counts_{split}.npz", m, compressed=False)
        if split == "train":
            train_df = np.diff(m.tocsc().indptr).astype(np.int32)
    ngrams = pa.array(list(gvocab), pa.large_string())
    pq.write_table(pa.table({"ngram": ngrams, "train_df": train_df}), out / "ngrams.parquet")
    stats["vocab"] = V
    stats["train_vocab"] = int((train_df > 0).sum())
    stats["seconds"] = time.time() - t0
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--procs", type=int, default=48)
    a = ap.parse_args()
    build(a.task, a.n, a.procs)
