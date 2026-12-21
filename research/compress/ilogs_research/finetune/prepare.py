"""Tokenize the agent-log corpus (report 02) for fine-tuning: /data20/chandan.singh/data/agent_logs/sessions/<source>/part-*.parquet
-> /data20/chandan.singh/data/agent_logs/tokens/qwen3_min/<source>/part-NNNNN.{bin,docs.npy}
   (catalog.TOKENIZER_ONLY sources: tokens/qwen3_min_tokonly/<source>/, kept out of every training script's source list)
  Each session is first minified losslessly (data/agent_logs/minify.py: whitespace outside JSON strings removed; --no-minify
  keeps the stored text and writes tokens/qwen3), and flagged agentic if it has a tool call or a tool output (audit_traces.py).
  .bin       uint32 token ids of every document of the shard, concatenated (tokenizer.encode(text, add_special_tokens=False),
             exactly as ilogs/engine/vllm_coder.py encodes a text; documents over 4 MB are encoded in newline-aligned pieces)
  .docs.npy  one record per document: offset, ntok, nbytes, sha1 (first 8 bytes, int64), secret (bool), split (0 train, 1 val:
             sha1 of the text mod 1000 < 5, i.e. 0.5%), row (row in the parquet shard)
Duplicates (same sha1 across all sources) and secret-flagged documents are dropped at train time (research/compress/ilogs_research/finetune/data.py).
Run: .venv/bin/python -m ilogs_research.finetune.prepare [--sources a b] [--procs 64] [--model DIR]
"""
import argparse, glob, hashlib, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path("/data20/chandan.singh/data/agent_logs")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "data" / "agent_logs"))
from minify import minify  # noqa: E402  lossless JSON minification (report 02 Sec. 2)
from audit_traces import TOOL_CALL, TOOL_RESULT  # noqa: E402  agent-trace markers (tool calls / tool outputs)
import catalog  # noqa: E402
MODEL = "/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots"
DOC = np.dtype([("offset", "i8"), ("ntok", "i8"), ("nbytes", "i8"), ("sha1", "i8"), ("secret", "?"), ("split", "i1"), ("row", "i4"),
                ("nbytes_raw", "i8"), ("agentic", "?")])  # nbytes = bytes of the tokenized (minified) text; nbytes_raw = stored text
PIECE = 4 << 20
_tok = None


def tokenizer(model):
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(model)
    return _tok


def pieces(text):
    """Newline-aligned pieces of at most ~PIECE chars (tokenization of a huge single string is slow and memory hungry)."""
    if len(text) <= PIECE:
        return [text]
    out, s = [], 0
    while s < len(text):
        e = min(len(text), s + PIECE)
        if e < len(text):
            nl = text.rfind("\n", s + PIECE // 2, e)
            e = nl + 1 if nl > 0 else e
        out.append(text[s:e]); s = e
    return out


def work(args):
    src_file, out_base, model, do_min, force = args
    if not force and os.path.exists(out_base + ".docs.npy") and os.path.getmtime(out_base + ".docs.npy") > os.path.getmtime(src_file):
        return out_base, 0  # up to date (a rebuilt session shard is newer and gets re-tokenized)
    tok = tokenizer(model)
    f = pq.ParquetFile(src_file)
    docs = np.zeros(f.metadata.num_rows, DOC)
    os.makedirs(os.path.dirname(out_base), exist_ok=True)
    off, i = 0, 0
    with open(out_base + ".bin.part", "wb") as out:  # streamed: memory ~ one row batch + one piece
        for b in f.iter_batches(batch_size=16, columns=["text", "secrets", "n_bytes"]):
            for text, sec, nb in zip(b.column("text").to_pylist(), b.column("secrets").to_pylist(), b.column("n_bytes").to_pylist()):
                n, raw_nb = 0, nb
                agentic = bool(TOOL_CALL.search(text) or TOOL_RESULT.search(text))
                if do_min:
                    text = minify(text)[0]
                    nb = len(text.encode("utf-8"))
                for piece in pieces(text):
                    a = np.asarray(tok(piece, add_special_tokens=False)["input_ids"], dtype=np.uint32)
                    a.tofile(out); n += len(a)
                h = hashlib.sha1(text.encode("utf-8", "replace")).digest()
                docs[i] = (off, n, nb, int.from_bytes(h[:8], "little", signed=True), bool(sec),
                           1 if int.from_bytes(h[8:12], "little") % 1000 < 5 else 0, i, raw_nb, agentic)
                off += n; i += 1
    os.replace(out_base + ".bin.part", out_base + ".bin")
    np.save(out_base + ".docs.tmp.npy", docs)
    os.replace(out_base + ".docs.tmp.npy", out_base + ".docs.npy")
    return out_base, off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*")
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--model", default=None)
    ap.add_argument("--force", action="store_true", help="re-tokenize shards that are up to date (e.g. after a change to the trace markers)")
    ap.add_argument("--no-minify", action="store_true", help="tokenize the stored text as is (tokens/qwen3)")
    ap.add_argument("--keep-workers", action="store_true", help="do not replace a worker after each shard (2026-12-13: replacing one "
                    "failed with a SemLock FileNotFoundError on some nodes; same tokens)")
    a = ap.parse_args()
    model = a.model or sorted(glob.glob(MODEL + "/*/"))[0]
    name = "qwen3" if a.no_minify else "qwen3_min"  # Qwen3 family shares one tokenizer; _min = minified text
    sources = a.sources or sorted(s for s in {**catalog.SOURCES, **catalog.GENERAL} if (ROOT / "sessions" / s).is_dir())  # only sources kept in the catalog
    jobs = []
    for s in sources:
        for f in sorted((ROOT / "sessions" / s).glob("part-*.parquet")):
            sub = name + ("_tokonly" if s in catalog.TOKENIZER_ONLY else "")  # tokenizer-only sources live apart so no training code lists them
            jobs.append((str(f), str(ROOT / "tokens" / sub / s / f.stem), model, not a.no_minify, a.force))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # ProcessPoolExecutor raises BrokenProcessPool if a worker dies (multiprocessing.Pool would hang forever)
    with ProcessPoolExecutor(min(a.procs, len(jobs)), **({} if a.keep_workers else dict(max_tasks_per_child=1))) as ex:
        futs = [ex.submit(work, j) for j in sorted(jobs, key=lambda j: -os.path.getsize(j[0]))]  # largest first
        for fu in as_completed(futs):
            base, n = fu.result()
            if n:
                print(f"{base}: {n:,} tokens", flush=True)


if __name__ == "__main__":
    main()
