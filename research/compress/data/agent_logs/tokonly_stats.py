"""Statistics of the tokenizer-only sources (catalog.TOKENIZER_ONLY; report 02 Sec. 3.7), for tokenizer / vocabulary pruning decisions.

Per source: raw download size (files matched by build.py's globs), sessions, documents after exact deduplication (sha1), Qwen3
tokens and bytes of the minified text, and a token-id frequency count over the deduplicated documents (all 151,936 + specials ids).
Outputs: data/agent_logs/results/tokonly/stats.json and /data20/chandan.singh/data/agent_logs/tokens/qwen3_min_tokonly/<source>/counts.npy
(int64 count per token id). The training sources' counts are written the same way with --training (tokens/qwen3_min/<source>/counts.npy)
so the two can be compared.
Run: .venv/bin/python data/agent_logs/tokonly_stats.py [--procs 48] [--training]
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import catalog  # noqa: E402

ROOT = Path("/data20/chandan.singh/data/agent_logs")
OUT = HERE / "results" / "tokonly" / "stats.json"
V = 151936 + 8


def shard(args):
    """Token-id counts of the kept (first-seen) documents of one tokenized shard."""
    docs_f, keep = args
    d = np.load(docs_f)
    toks = np.fromfile(docs_f.replace(".docs.npy", ".bin"), dtype=np.uint32)
    sel = np.zeros(len(toks), bool)
    for o, n in zip(d["offset"][keep], d["ntok"][keep]):
        sel[o:o + n] = True
    return np.bincount(toks[sel], minlength=V)[:V]


def source_stats(src, tok_dir, procs):
    files = sorted(glob.glob(str(tok_dir / src / "*.docs.npy")))
    if not files:
        return None
    seen, jobs, n_docs, n_dup, ntok, nbytes = set(), [], 0, 0, 0, 0
    for f in files:  # exact deduplication by sha1 over the whole source (first copy kept)
        d = np.load(f)
        keep = np.zeros(len(d), bool)
        for i, h in enumerate(d["sha1"].tolist()):
            if h not in seen:
                seen.add(h); keep[i] = True
        n_docs += len(d); n_dup += int((~keep).sum())
        ntok += int(d["ntok"][keep].sum()); nbytes += int(d["nbytes"][keep].sum())
        jobs.append((f, keep))
    counts = np.zeros(V, np.int64)
    with Pool(procs) as p:
        for c in p.imap_unordered(shard, jobs):
            counts += c
    np.save(tok_dir / src / "counts.npy", counts)
    return dict(docs=n_docs, dup_docs=n_dup, tokens=ntok, bytes=nbytes, ids_used=int((counts > 0).sum()), shards=len(files))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=48)
    ap.add_argument("--training", action="store_true", help="also count the training sources (catalog.SOURCES and GENERAL)")
    a = ap.parse_args()
    import build  # build.py's file globs give the raw files each source uses
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    groups = [("tokenizer_only", catalog.TOKENIZER_ONLY, ROOT / "tokens" / "qwen3_min_tokonly")]
    if a.training:
        groups.append(("training", {**catalog.SOURCES, **catalog.GENERAL}, ROOT / "tokens" / "qwen3_min"))
    for group, srcs, tok_dir in groups:
        for s in srcs:
            st = source_stats(s, tok_dir, a.procs)
            if st is None:
                print(s, "not tokenized yet", flush=True)
                continue
            sess = sum(pq.read_metadata(f).num_rows for f in glob.glob(str(ROOT / "sessions" / s / "part-*.parquet")))
            raw = sum(os.path.getsize(f) for f in build.files_under(s, build.SOURCES[s][0])) if s in build.SOURCES else 0
            res[s] = dict(group=group, sessions=sess, raw_bytes=raw, **st)
            print(s, json.dumps(res[s]), flush=True)
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
