"""Convert FineWeb parquet shards into ~1 GB (text bytes) jsonl chunks, the input format of infini-gram mini's indexing.py.

Chunks are written in a fixed order (parquet file order, row order), so subsets are prefixes:
  data_root/data/fw10bt_jsonl/chunks/chunk_FF_KK.jsonl  (parquet file FF, part KK; ~1e9 bytes of UTF-8 text each, the last part of a file smaller)
  data_root/data/fw10bt_jsonl/s{K}g/ -> symlinks to the first K chunks (subsets used as datasets s1g, s10g, s45g, ...)
Each line keeps all parquet columns (FineWeb: text, id, url, dump, date, language, ...; FineWeb-Edu also score, int_score).
Usage: python scripts/make_jsonl.py --raw data_root/data/fineweb_raw/sample/10BT --out data_root/data/fw10bt_jsonl --subsets 1 10 all
"""
import argparse, glob, json, os
import multiprocessing as mp
import pyarrow.parquet as pq

CHUNK = 10**9


COLS = None  # every column of the parquet file (FineWeb: text, id, url, dump, date, ...; FineWeb-Edu adds score, int_score)


def convert(fi, f, cdir):
    """One parquet file -> chunk_{fi:02d}_{k:02d}.jsonl files of ~CHUNK text bytes each."""
    k, size, fout, docs, tot = 0, 0, None, 0, 0
    for batch in pq.ParquetFile(f).iter_batches(batch_size=8192, columns=COLS):
        for row in batch.to_pylist():
            if fout is None:
                fout = open(os.path.join(cdir, f"chunk_{fi:02d}_{k:02d}.jsonl"), "w", encoding="utf-8")
            b = len(row["text"].encode("utf-8"))
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            size += b; docs += 1; tot += b
            if size >= CHUNK:
                fout.close(); fout, size = None, 0; k += 1
    if fout is not None:
        fout.close()
    return docs, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subsets", nargs="+", default=["1", "10", "all"])
    a = ap.parse_args()
    cdir = os.path.abspath(os.path.join(a.out, "chunks"))
    os.makedirs(cdir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.raw, "*.parquet")))
    with mp.Pool(len(files)) as p:
        res = p.starmap(convert, [(i, f, cdir) for i, f in enumerate(files)])
    stats = {"docs": sum(r[0] for r in res), "text_bytes": sum(r[1] for r in res)}
    chunks = sorted(glob.glob(os.path.join(cdir, "chunk_*.jsonl")))
    for s in a.subsets:
        k = len(chunks) if s == "all" else int(s)
        d = os.path.join(a.out, f"s{k}g")
        os.makedirs(d, exist_ok=True)
        for c in chunks[:k]:
            dst = os.path.join(d, os.path.basename(c))
            if not os.path.exists(dst):
                os.symlink(c, dst)
    json.dump({**stats, "chunks": len(chunks)}, open(os.path.join(a.out, "stats.json"), "w"), indent=1)
    print("done", stats, len(chunks))


if __name__ == "__main__":
    main()
