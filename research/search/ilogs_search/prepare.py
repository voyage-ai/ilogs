"""ilogs prepare: input files (jsonl with a "text" field, or parquet with a "text" column) -> OUT/<name>.text/.doff/.meta/.moff,
one process per input file. A file whose text exceeds --chunk_bytes is split into parts <name>_pNN.

.text = for each document 0xFF + UTF-8 text (as infini-gram mini's prepare), .doff = u64 offset of each document's 0xFF,
.meta = one JSON line per document {"path", "linenum", "metadata"} (the same record infini-gram mini stores; linenum = line
or row number in the input file), .moff = u64 offsets of the lines. Prints the wall time.
Usage: python ilogs_search/prepare.py --data_dir DIR --out OUT [--procs N] [--chunk_bytes B]
"""

import argparse, glob, os, time
import multiprocessing as mp
import numpy as np
import orjson


def records(path):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4096):
            cols = batch.to_pydict()
            texts = cols.pop("text")
            for j, t in enumerate(texts):
                yield t, {k: v[j] for k, v in cols.items()}
    else:
        with open(path, "rb") as f:
            for line in f:
                d = orjson.loads(line)
                yield d.pop("text"), d


class Writer:
    def __init__(self, base):
        self.base = base
        self.text, self.meta, self.doff, self.moff = [], [], [], []
        self.t = self.m = 0

    def add(self, b, r):
        self.doff.append(self.t)
        self.moff.append(self.m)
        self.text.append(b)
        self.meta.append(r)
        self.t += len(b)
        self.m += len(r)

    def close(self):
        for ext, data in (
            (".text", b"".join(self.text)),
            (".meta", b"".join(self.meta)),
            (".doff", np.array(self.doff, np.uint64).tobytes()),
            (".moff", np.array(self.moff, np.uint64).tobytes()),
        ):
            with open(self.base + ext + ".tmp", "wb") as g:
                g.write(data)
        for ext in (".text", ".meta", ".doff", ".moff"):  # .moff last: its presence marks a finished part
            os.replace(self.base + ext + ".tmp", self.base + ext)


def one(path, rel, out, chunk_bytes, delete_input, split_key=""):
    name = os.path.join(out, os.path.basename(path).rsplit(".", 1)[0])
    if os.path.exists(name + ".done"):  # every part of this file is finished
        return
    for f in glob.glob(glob.escape(name) + ".*") + glob.glob(glob.escape(name) + "_p[0-9][0-9]*"):
        os.remove(f)  # parts of an interrupted run (a finished first part does not mean the file is done)
    parts, cur, nparts = [], {}, {}  # with split_key: one stream of parts per label, named NAME_k<label>_pNN
    for i, (text, meta) in enumerate(records(path)):
        lab = str(meta.get(split_key)) if split_key else None
        w = cur.get(lab)
        if w is None:
            k = nparts.get(lab, 0)
            nparts[lab] = k + 1
            w = cur[lab] = Writer(f"{name}_k{lab}_p{k:02d}" if split_key else f"{name}_p{k:02d}")
            parts.append(w)
        w.add(b"\xff" + text.encode("utf-8"), orjson.dumps({"path": rel, "linenum": i, "metadata": meta}) + b"\n")
        if w.t >= chunk_bytes:
            w.close()
            cur[lab] = None
    for w in cur.values():
        if w is not None:
            w.close()
    if len(parts) == 1 and not split_key:  # a file that fits one part keeps its own name
        for ext in (".text", ".meta", ".doff", ".moff"):
            os.replace(parts[0].base + ext, name + ext)
    open(name + ".done", "w").close()
    if delete_input:
        os.remove(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=mp.cpu_count())
    ap.add_argument("--chunk_bytes", type=int, default=1 << 62)
    ap.add_argument("--delete_input", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="only the first N input files (sorted)")
    ap.add_argument("--split_key", default="", help="metadata field (e.g. int_score): separate parts per value")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paths = sorted(
        glob.glob(os.path.join(a.data_dir, "**", "*.jsonl"), recursive=True)
        + glob.glob(os.path.join(a.data_dir, "**", "*.parquet"), recursive=True)
    )
    if a.limit:
        paths = paths[: a.limit]
    t = time.time()
    with mp.Pool(min(a.procs, len(paths))) as p:
        p.starmap(
            one,
            [(x, os.path.relpath(x, a.data_dir), a.out, a.chunk_bytes, a.delete_input, a.split_key) for x in paths],
            chunksize=1,
        )
    print(f"[step] prepare: {time.time() - t:.3f} s ({len(paths)} files)")


if __name__ == "__main__":
    main()
