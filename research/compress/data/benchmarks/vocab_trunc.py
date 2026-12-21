"""Tokens per byte when Qwen's byte-level BPE keeps only its first N merges (v9 co-design: a smaller LM head).

Qwen3's tokenizer has ids 0-255 for the bytes and id 256 + i for merge i, so keeping merges[:N - 256] gives an N-token
tokenizer whose ids are a prefix of the full one; every text still tokenizes. Fewer merges mean more tokens (more decode
steps) but a smaller LM head and CDF per step. Writes data/benchmarks/results/v9_vocab/trunc.json.

Usage: .venv/bin/python data/benchmarks/vocab_trunc.py [--model DIR] [--sets a,b,..] [--sizes 16384,32768,..]
"""
import argparse, json, os, sys, time
from pathlib import Path

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import datasets as ds  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "v9_vocab" / "trunc.json"


def truncated(tok_json, n):
    t = json.loads(json.dumps(tok_json))
    m = t["model"]
    m["merges"] = m["merges"][:n - 256]
    m["vocab"] = {k: v for k, v in m["vocab"].items() if v < n}
    return Tokenizer.from_str(json.dumps(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data20/chandan.singh/models/ilogs-lm-0.02")
    ap.add_argument("--sets", default="pairlogs_long_min-1m,swe_chat_long-1m,enwik8_long-1m,code_long-1m,mongo_long-1m,loghub-full")
    ap.add_argument("--sizes", default="8192,16384,32768,49152,65536,98304,151643")
    a = ap.parse_args()
    tj = json.load(open(os.path.join(a.model, "tokenizer.json")))
    sizes = [int(s) for s in a.sizes.split(",")]
    toks = {n: truncated(tj, n) for n in sizes}
    res = json.load(open(OUT)) if OUT.exists() else {}
    for s in a.sets.split(","):
        texts = [b.decode("utf-8", "ignore") for b in ds.texts(s).values()]
        nbytes = sum(len(t.encode()) for t in texts)
        row = dict(bytes=nbytes, tokens={}, distinct={})
        t0 = time.time()
        for n in sizes:
            ids = [i for t in texts for i in toks[n].encode(t, add_special_tokens=False).ids]
            assert max(ids) < n
            row["tokens"][n] = len(ids); row["distinct"][n] = len(set(ids))
        full = row["tokens"][max(sizes)]
        print(s, nbytes, " ".join(f"{n}:{row['tokens'][n] / full:.3f}" for n in sizes), f"{time.time() - t0:.0f}s", flush=True)
        res[s] = row
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
