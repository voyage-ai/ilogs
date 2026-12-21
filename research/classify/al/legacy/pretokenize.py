"""Tokenize once on CPU (dev node) so GPU jobs never wait on the tokenizer.

Writes WORK/tok/<model>/<task>/{ngrams,train,validation}_{ids,off}.npy: flat int32 token ids and int64
offsets (row i = ids[off[i]:off[i+1]]). N-grams use max length 64, documents --max-len (default 256),
with the same special-token / appended-EOS rules as al.legacy.embed_ngrams.tokenize.

Usage: python -m al.legacy.pretokenize --task arxiv_subject --model voyage-4-nano [--procs 64]
"""

import argparse
import time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from al.legacy.embed_ngrams import MODELS, tokenize
from al.tasks import WORK, load_split

_tok = None
_pool = None


def _init(path, pool):
    global _tok, _pool
    _tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    _pool = pool


def _work(args):
    strings, max_len = args
    ids = tokenize(_tok, strings, _pool, max_len)
    lens = np.fromiter((len(x) for x in ids), np.int64, len(ids))
    flat = np.fromiter((t for x in ids for t in x), np.int32, int(lens.sum()))
    return flat, lens


def run(task, model, procs, max_len, chunk=20000):
    hf_id, pool, _ = MODELS[model]
    out = WORK / "tok" / model / task
    out.mkdir(parents=True, exist_ok=True)
    jobs = {"ngrams": (pq.read_table(WORK / "ngrams" / f"{task}_n2" / "ngrams.parquet", columns=["ngram"])["ngram"].to_pylist(), 64)}
    for split in ("train", "validation"):
        jobs[split] = (load_split(task, split)[0], max_len)
    with Pool(procs, initializer=_init, initargs=(hf_id, pool)) as p:
        for name, (strings, ml) in jobs.items():
            if (out / f"{name}_off.npy").exists():
                continue
            t0 = time.time()
            parts = p.map(_work, [(strings[i : i + chunk], ml) for i in range(0, len(strings), chunk)])
            flat = np.concatenate([f for f, _ in parts])
            off = np.concatenate([[0], np.cumsum(np.concatenate([l for _, l in parts]))]).astype(np.int64)
            np.save(out / f"{name}_ids.npy", flat)
            np.save(out / f"{name}_off.npy", off)
            print(f"{model} {task} {name}: {len(strings):,} rows, {len(flat):,} tokens, {time.time()-t0:.0f}s", flush=True)


def load(task, model, name, rows=None) -> list[list[int]]:
    d = WORK / "tok" / model / task
    flat = np.load(d / f"{name}_ids.npy", mmap_mode="r")
    off = np.load(d / f"{name}_off.npy")
    rows = range(len(off) - 1) if rows is None else rows
    return [flat[off[i] : off[i + 1]].tolist() for i in rows]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=256)
    a = ap.parse_args()
    run(a.task, a.model, a.procs, a.max_len)
