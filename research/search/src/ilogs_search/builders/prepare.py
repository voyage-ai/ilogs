"""ilogs prepare: input files (jsonl with a "text" field, or parquet with a "text" column) -> OUT/<name>.text/.doff/.meta/.moff,
one process per input file. A file whose text exceeds --chunk_bytes is split into parts <name>_pNNNNN, and so is a jsonl
file when there are fewer files than processes (PIECE bytes for each part).

.text = for each document 0xFF + UTF-8 text (as infini-gram mini's prepare), .doff = u64 offset of each document's 0xFF,
.meta = one JSON line per document {"path", "linenum", "metadata"} (the same record infini-gram mini stores; linenum = line
or row number in the input file), .moff = u64 offsets of the lines. Prints the wall time.
Usage: python ilogs_search/builders/prepare.py --data_dir DIR --out OUT [--procs N] [--chunk_bytes B]
"""

import argparse, glob, json, os, time
import multiprocessing as mp
import numpy as np
import orjson


PIECE = 1 << 23  # bytes of a jsonl file that one process reads at a time


def line_of(x):
    """(text, metadata) of a line of a jsonl file, None for an empty line. Python's json writes what orjson refuses: NaN,
    and halves of characters that were cut in two, which no UTF-8 can hold ("?" takes their place)"""
    if not x.strip():
        return None
    try:
        d = orjson.loads(x)
    except orjson.JSONDecodeError:
        d = json.loads(x.decode("utf-8", "replace"), parse_constant=lambda _: None)
        d = orjson.loads(json.dumps(d, ensure_ascii=False).encode("utf-8", "replace"))
    text = d.pop("text", None)
    return text if isinstance(text, str) else "" if text is None else orjson.dumps(text).decode(), d


def records(path):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4096):
            cols = batch.to_pydict()
            texts = cols.pop("text")
            for j, t in enumerate(texts):
                yield "" if t is None else t, {k: v[j] for k, v in cols.items()}  # null: as in jsonl
    else:
        with open(path, "rb") as f:
            for line in f:
                yield line_of(line)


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

    def event(self, text, meta, rel, line):
        self.add(b"\xff" + text.encode("utf-8"), orjson.dumps({"path": rel, "linenum": line, "metadata": meta}) + b"\n")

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


def clear(name):
    """removes the parts of an earlier run, and what is kept next to them"""
    for f in glob.glob(glob.escape(name) + ".*") + glob.glob(glob.escape(name) + "_p[0-9][0-9]*"):
        os.remove(f)


def pieces(path, rel, out):
    """a jsonl file as pieces from line to line: (path, rel, name of the part, first byte, bytes, number of the first line)"""
    name, todo, a, line = os.path.join(out, os.path.basename(path).rsplit(".", 1)[0]), [], 0, 0
    clear(name)
    with open(path, "rb") as f:
        while x := f.read(PIECE):
            x += f.readline()
            todo.append((path, rel, f"{name}_p{len(todo):05d}", a, len(x), line))
            a += len(x)
            line += x.count(b"\n")
    return todo


def piece(path, rel, base, a, size, line):
    """one part from a piece of a jsonl file"""
    with open(path, "rb") as f:
        f.seek(a)
        lines = f.read(size).split(b"\n")
    w = Writer(base)
    for i, x in enumerate(lines if lines[-1] else lines[:-1]):
        if event := line_of(x):
            w.event(*event, rel, line + i)
    w.close()


def one(path, rel, out, chunk_bytes, delete_input, split_key=""):
    name = os.path.join(out, os.path.basename(path).rsplit(".", 1)[0])
    if os.path.exists(name + ".done"):  # every part of this file is finished
        return
    clear(name)  # parts of an interrupted run (a finished first part does not mean the file is done)
    parts, cur, nparts = [], {}, {}  # with split_key: one stream of parts per label, named NAME_k<label>_pNNNNN
    for i, event in enumerate(records(path)):
        if event is None:
            continue
        text, meta = event
        lab = str(meta.get(split_key)) if split_key else None
        w = cur.get(lab)
        if w is None:
            k = nparts.get(lab, 0)
            nparts[lab] = k + 1
            w = cur[lab] = Writer(f"{name}_k{lab}_p{k:05d}" if split_key else f"{name}_p{k:05d}")
            parts.append(w)
        w.event(text, meta, rel, i)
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=mp.cpu_count())
    ap.add_argument("--chunk_bytes", type=int, default=1 << 62)
    ap.add_argument("--delete_input", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="only the first N input files (sorted)")
    ap.add_argument("--split_key", default="", help="metadata field (e.g. int_score): separate parts per value")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    paths = sorted(
        glob.glob(os.path.join(a.data_dir, "**", "*.jsonl"), recursive=True)
        + glob.glob(os.path.join(a.data_dir, "**", "*.parquet"), recursive=True)
    )
    if a.limit:
        paths = paths[: a.limit]
    t = time.time()
    rel = lambda x: os.path.relpath(x, a.data_dir)
    large = []  # jsonl files whose pieces are read side by side, when there are fewer files than processes
    if not (a.delete_input or a.split_key) and 2 * len(paths) <= a.procs:
        large = [x for x in paths if x.endswith(".jsonl") and PIECE < os.path.getsize(x) <= a.chunk_bytes]
    whole = [(x, rel(x), a.out, a.chunk_bytes, a.delete_input, a.split_key) for x in paths if x not in large]
    cut = [y for x in large for y in pieces(x, rel(x), a.out)]
    if len(whole) + len(cut) == 1:
        [one(*x) for x in whole] or piece(*cut[0])
    else:
        with mp.Pool(min(a.procs, len(whole) + len(cut))) as p:
            p.starmap(one, whole, chunksize=1)
            p.starmap(piece, cut, chunksize=1)
    print(f"[step] prepare: {time.time() - t:.3f} s ({len(paths)} files)")


if __name__ == "__main__":
    main()
