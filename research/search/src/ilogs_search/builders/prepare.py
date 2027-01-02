"""ilogs prepare: input files (jsonl with a "text" field, also as .jsonl.zst or .jsonl.gz, or parquet with a "text" column) -> OUT/<name>.text/.doff/.meta/.moff,
one process per input file. A file whose text exceeds --chunk_bytes is split into parts <name>_pNNNNN, and so is a jsonl
file when there are fewer files than processes (PIECE bytes or more for each part). Compressed files are unpacked to
pieces in memory, of which AHEAD per process are there at a time, and never as a whole.

.text = for each document 0xFF + UTF-8 text (as infini-gram mini's prepare), .doff = u64 offset of each document's 0xFF,
.meta = one JSON line per document {"path", "linenum", "metadata"} (the same record infini-gram mini stores; linenum = line
or row number in the input file), .moff = u64 offsets of the lines. Prints the wall time.

A line that is no JSON object, as the last one of a run that was cut off, is an event too: its bytes are the text, and
it has no metadata. OUT/not_json.json tells their number and the first one. A file of which most lines are such is
refused.
Usage: python ilogs_search/builders/prepare.py --data_dir DIR --out OUT [--procs N] [--chunk_bytes B]
"""

import argparse, concurrent.futures, glob, gzip, json, mmap, os, resource, shutil, socket, sys, threading, time
import multiprocessing as mp
import numpy as np
import orjson

import processes
from add import memory_file, others_can_open, unpacked, unpacked_size

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.environ.get("ILOGS_BIN", "build"))
)
import ilogs_logs  # noqa: E402

PIECE = 1 << 23  # bytes of a jsonl file that one process reads at a time
UNPACKED = 1 << 26  # bytes of a compressed file, unpacked, that are one part
AHEAD = 2  # such pieces in memory per process: one that it reads, one that waits for it


class Odd:
    """The lines of a file, or of a piece of it, and which of them are no JSON objects"""

    def __init__(self, path):
        self.path, self.lines, self.number = path, 0, 0  # lines: without empty ones; number: no JSON objects
        self.first = self.last = self.end = -1  # the first and the last such line, the last line of all

    def event(self, x, line):
        """(text, metadata) of a line, None for an empty one"""
        if not x.strip():
            return None
        d = object_of(x)
        if d is None:
            self.number += 1
            self.first, self.last = line if self.first < 0 else self.first, line
            return x.rstrip(b"\r\n").decode("utf-8", "replace"), {}
        text = d.pop("text", None)
        return text if isinstance(text, str) else "" if text is None else orjson.dumps(text).decode(), d

    def raw(self, x, line):
        """the same as bytes, for the lines that logs.cpp leaves to Python"""
        if event := self.event(x, line):
            return event[0].encode("utf-8"), orjson.dumps(event[1])

    def add(self, o):
        """with the lines of the next piece"""
        self.lines, self.number = self.lines + o.lines, self.number + o.number
        self.first = o.first if self.first < 0 else self.first
        self.last, self.end = max(self.last, o.last), max(self.end, o.end)

    def refuse(self):
        """Why this file is no jsonl, or None. The last line does not count: it may be cut off, also in a file that has
        no other"""
        cut = self.number > 0 and self.last == self.end
        if 2 * (self.number - cut) > self.lines - cut:
            return (
                f"{self.number} of {self.lines} lines are no JSON objects, the first is line {self.first + 1}: "
                "this is no file of JSON lines"
            )
        return None


def object_of(x):
    """The JSON object of a line, or None. Python's json reads what orjson refuses: NaN, and halves of characters that
    were cut in two, which no UTF-8 can hold ("?" takes their place)"""
    try:
        d = orjson.loads(x)
    except orjson.JSONDecodeError:
        try:
            d = json.loads(x.decode("utf-8", "replace"), parse_constant=lambda _: None)
            d = orjson.loads(json.dumps(d, ensure_ascii=False).encode("utf-8", "replace"))
        except (ValueError, RecursionError):
            return None
    return d if isinstance(d, dict) else None


def records(path, odd):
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
            for i, line in enumerate(f):
                yield odd.event(line if i else line.removeprefix(b"\xef\xbb\xbf"), i)  # as logs.cpp


class Hold:
    """Texts that are only in memory, in files without a name (InMemory in add.py says why): this process holds open
    the files that its pool writes, and the parts have links to them, /proc/PID/fd/N. So this process has to stay as
    long as the texts are needed"""

    here = []  # what this process holds

    def __init__(self, budget=0):
        # Forked workers reserve the pages for all four files in a batch together.
        self.left = mp.get_context("fork").Value("q", budget) if budget else None
        self.get, self.give = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.fds = {}
        self.thread = threading.Thread(target=self.take, daemon=True)
        self.thread.start()

    def take(self):
        with self.get:  # (after an error nobody waits: it can not be sent to any more)
            while (got := socket.recv_fds(self.get, 100, 1))[0]:
                self.fds[got[0].decode()] = got[1][0]

    def reserve(self, amount):
        with self.left.get_lock():
            if amount > self.left.value:
                return False
            self.left.value -= amount
            return True

    def file(self, link):
        """in any process: a new file; `link` names it until links()"""
        fd = os.open("/dev/shm", os.O_RDWR | os.O_TMPFILE, 0o600)
        name = f"{os.getpid()}.{os.fstat(fd).st_ino}"
        socket.send_fds(self.give, [name.encode()], [fd])
        os.symlink(name, link)
        return os.fdopen(fd, "w+b")

    def links(self, folder):
        """when all is written: the links of the parts to what is held here"""
        self.give.close()
        self.thread.join()  # no process of the pool is there any more
        for f in glob.glob(glob.escape(folder) + "/*"):
            if not os.path.islink(f) or not f.endswith(Writer.EXT):
                continue
            fd = self.fds.pop(os.readlink(f))
            self.here.append(fd)
            os.remove(f)
            os.symlink(f"/proc/{os.getpid()}/fd/{fd}", f)
        for fd in self.fds.values():  # of parts that were removed again
            os.close(fd)


def can_hold(n):
    """whether this process can hold so many files for others; if not, it says why"""
    now, most = resource.getrlimit(resource.RLIMIT_NOFILE)
    why = ""
    if n > most:
        why = f"{n} open files are needed for them, and {most} are allowed (ulimit -Hn)"
    elif not others_can_open():
        why = "other processes can not open the files of this one through /proc"
    elif now < n:
        resource.setrlimit(resource.RLIMIT_NOFILE, (n, most))
    if why:
        print("ilogs: the texts go to the disk during the build, not only to memory:", why, file=sys.stderr, flush=True)
    return not why


class Writer:
    """the files of one part; they get their names when it is finished"""

    EXT = (".text", ".meta", ".doff", ".moff")  # .moff last: its presence marks a finished part

    hold = None  # Hold: the texts are only in memory

    def __init__(self, base):
        self.base = base
        files = [base + ext + ".tmp" for ext in self.EXT]
        self.staged = self.hold is not None and self.hold.left is not None
        self.files = [
            self.hold.file(f) if self.hold and (self.staged or f == files[0]) else open(f, "wb") for f in files
        ]
        self.t = self.m = 0

    def spill(self):
        """Drop the in-memory copy after moving this unfinished part to disk."""
        for i, ext in enumerate(self.EXT):
            name = self.base + ext + ".tmp"
            os.unlink(name)  # the temporary symlink, not its target
            old = self.files[i]
            old.seek(0)
            with old:
                dst = self.files[i] = open(name, "xb")
                shutil.copyfileobj(old, dst, length=1 << 20)
                old.truncate(0)  # the holder still owns a descriptor
        self.staged = False

    def add(self, b, r, starts, meta_starts):
        """events: their texts and records, and where each of them starts there"""
        if self.staged:
            page = os.sysconf("SC_PAGE_SIZE")

            def extra(f, n):
                at = f.tell() + page - 1
                return ((at + n) // page - at // page) * page

            sizes = (len(b), len(r), 8 * len(starts), 8 * len(meta_starts))
            if not self.hold.reserve(sum(extra(f, n) for f, n in zip(self.files, sizes))):
                self.spill()
        for f, x in zip(self.files, (b, r, starts + np.uint64(self.t), meta_starts + np.uint64(self.m))):
            f.write(x)
        self.t += len(b)
        self.m += len(r)

    def event(self, text, meta, rel, line):
        first = np.zeros(1, np.uint64)
        r = orjson.dumps({"path": rel, "linenum": line, "metadata": meta}) + b"\n"
        self.add(b"\xff" + text.encode("utf-8"), r, first, first)

    def lines(self, x, line, odd):
        """whole lines of a jsonl file, the first with the number `line`, noted in `odd`; returns how many"""
        head = orjson.dumps({"path": odd.path, "linenum": 0})[:-2]
        n, b, r, starts, meta_starts = ilogs_logs.cut(x, head, line, odd.raw)
        self.add(b, r, starts, meta_starts)
        if len(starts):
            odd.lines += len(starts)
            odd.end = line + (x.count(b"\n", 0, len(x.rstrip())) if odd.last >= line else n - 1)
        return n

    def close(self):
        for f in self.files:
            f.close()
        for ext in self.EXT:
            os.replace(self.base + ext + ".tmp", self.base + ext)


def clear(name):
    """removes the parts of an earlier run, and what is kept next to them"""
    for f in glob.glob(glob.escape(name) + ".*") + glob.glob(glob.escape(name) + "_p[0-9][0-9]*"):
        os.remove(f)


def lines_of(path, a, size):
    """(number of line breaks in these bytes, the place after the first one or None)"""
    n, first, room = 0, None, bytearray(min(PIECE, size))  # (new memory for each read would cost more than the count)
    with open(path, "rb") as f:
        f.seek(a)
        while size and (got := f.readinto(memoryview(room)[: min(len(room), size)])):
            if first is None and (at := room.find(b"\n", 0, got)) >= 0:
                first = a + at + 1
            n += int(np.count_nonzero(np.frombuffer(room, np.uint8, got) == 10))  # line breaks, faster than count()
            a += got
            size -= got
    return n, first


def pieces(files, size, out, starmap):
    """jsonl files as pieces of about `size` bytes, from line to line: (path, rel, name of the part, first byte, bytes,
    number of the first line). starmap: of a pool, or itertools.starmap"""
    look = [(path, a, size) for path, _ in files for a in range(0, os.path.getsize(path), size)]
    found, todo = iter(starmap(lines_of, look)), []
    for path, rel in files:
        name, end = os.path.join(out, os.path.basename(path).rsplit(".", 1)[0]), os.path.getsize(path)
        clear(name)
        starts, line = [(0, 0)], 0  # where a piece starts, and how many lines are before it
        for a in range(0, end, size):
            n, first = next(found)
            if a and first is not None and first < end:
                starts.append((first, line + 1))
            line += n
        for i, (a, first) in enumerate(starts):
            to = starts[i + 1][0] if i + 1 < len(starts) else end
            todo.append((path, rel, f"{name}_p{i:05d}", a, to - a, first))
    return todo


def piece(path, rel, base, a, size, line):
    """one part from a piece of a jsonl file; returns its Odd, as one() does"""
    w, odd = Writer(base), Odd(rel)
    with open(path, "rb") as f:
        f.seek(a)
        while size and (x := f.read(min(PIECE, size))):
            if x[-1:] != b"\n":
                x += f.readline()  # (the piece ends where a line does)
            line += w.lines(x, line, odd)
            size -= len(x)
    w.close()
    return odd


def unpack(path, rel, out, start, most):
    """The parts of a compressed file: it is unpacked piece by piece, each from line to line and in memory of its own,
    which other processes read: start(f, *args) gives the work to one. At most `most` pieces at a time. Returns the Odd of
    every part"""
    name = os.path.join(out, os.path.basename(rel).rsplit(".", 1)[0])
    clear(name)
    odd, going, rest, line, number, more = [], [], b"", 0, 0, True

    def finished(left):
        """takes the pieces that are done from `going`, and waits until at most `left` are not"""
        while True:
            if len(going) > left:
                concurrent.futures.wait([x[0] for x in going], return_when=concurrent.futures.FIRST_COMPLETED)
            for x in [x for x in going if x[0].done()]:
                going.remove(x)
                os.close(x[1])
                odd.append((x[2], x[0].result()))
            if len(going) <= left:
                return

    try:
        with unpacked(path) as f:
            while more:
                finished(most - 1)
                size = max(UNPACKED, 2 * len(rest))  # twice: for a line that is longer than a piece
                fd = memory_file()
                going.append((concurrent.futures.Future(), fd, 0))  # so that it is closed after an error
                os.ftruncate(fd, size)
                with mmap.mmap(fd, size) as m, memoryview(m) as v:
                    at = len(rest)
                    v[:at] = rest
                    while at < size and (k := f.readinto(v[at:])):
                        at += k
                    more = at == size
                    end = m.rfind(b"\n", 0, at) + 1 if more else at
                    rest = bytes(v[end:at])
                    lines = sum(
                        int(np.count_nonzero(np.frombuffer(v[a : min(end, a + PIECE)], np.uint8) == 10))
                        for a in range(0, end, PIECE)
                    )
                os.ftruncate(fd, end)
                going.pop()
                if not end:
                    os.close(fd)
                    continue
                place = f"/proc/{os.getpid()}/fd/{fd}"
                going.append((start(piece, place, rel, f"{name}_p{number:05d}", 0, end, line), fd, number))
                line, number = line + lines, number + 1
            finished(0)
    finally:
        for x, fd, _ in going:
            x.cancel()
            os.close(fd)
    return [x for _, x in sorted(odd, key=lambda x: x[0])]


def by_lines(path, odd, name, chunk_bytes):
    """the parts of a jsonl file"""
    parts, line = [], 0
    with open(path, "rb") as f:
        while x := f.read(min(PIECE, chunk_bytes)):
            x += f.readline()
            if not parts or parts[-1].t >= chunk_bytes:
                parts and parts[-1].close()
                parts.append(Writer(f"{name}_p{len(parts):05d}"))
            line += parts[-1].lines(x, line, odd)
    parts and parts[-1].close()
    return parts


def by_event(path, odd, name, chunk_bytes, split_key):
    """the parts of a file, with split_key a stream of parts per label, named NAME_k<label>_pNNNNN"""
    parts, cur, nparts = [], {}, {}
    for i, event in enumerate(records(path, odd)):
        if event is None:
            continue
        odd.lines, odd.end = odd.lines + 1, i
        text, meta = event
        lab = str(meta.get(split_key)) if split_key else None
        w = cur.get(lab)
        if w is None:
            k = nparts.get(lab, 0)
            nparts[lab] = k + 1
            w = cur[lab] = Writer(f"{name}_k{lab}_p{k:05d}" if split_key else f"{name}_p{k:05d}")
            parts.append(w)
        w.event(text, meta, odd.path, i)
        if w.t >= chunk_bytes:
            w.close()
            cur[lab] = None
    for w in cur.values():
        if w is not None:
            w.close()
    return parts


def one(path, rel, out, chunk_bytes, delete_input, split_key=""):
    name = os.path.join(out, os.path.basename(path).rsplit(".", 1)[0])
    odd = Odd(rel)
    if os.path.exists(name + ".done"):  # every part of this file is finished
        with open(name + ".done") as f:
            odd.__dict__.update(json.load(f))
        return odd
    clear(name)  # parts of an interrupted run (a finished first part does not mean the file is done)
    if split_key or path.endswith(".parquet"):
        parts = by_event(path, odd, name, chunk_bytes, split_key)
    else:
        parts = by_lines(path, odd, name, chunk_bytes)
    if len(parts) == 1 and not split_key:  # a file that fits one part keeps its own name
        for ext in Writer.EXT:
            os.replace(parts[0].base + ext, name + ext)
    if odd.refuse():
        clear(name)
        return odd
    with open(name + ".done", "w") as f:
        json.dump(vars(odd), f)
    if delete_input:
        os.remove(path)
    return odd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=mp.cpu_count())
    ap.add_argument("--chunk_bytes", type=int, default=1 << 62)
    ap.add_argument("--delete_input", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="only the first N input files (sorted)")
    ap.add_argument("--split_key", default="", help="metadata field (e.g. int_score): separate parts per value")
    ap.add_argument("--hold", action="store_true", help="the texts only in memory: held by this process while it runs")
    ap.add_argument(
        "--hold_bytes", type=int, default=0, help="cap on temporary text, metadata and offset files in memory"
    )
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    paths = sorted(
        glob.glob(os.path.join(glob.escape(a.data_dir), "**", "*.jsonl"), recursive=True)
        + glob.glob(os.path.join(glob.escape(a.data_dir), "**", "*.parquet"), recursive=True)
    )
    packed = sorted(f for x in (".jsonl.zst", ".jsonl.gz") for f in glob.glob(f"{glob.escape(a.data_dir)}/**/*{x}", recursive=True))
    if packed and (a.delete_input or a.split_key or a.limit):
        raise SystemExit("--delete_input, --split_key and --limit are not for compressed files")
    if a.limit:
        paths = paths[: a.limit]
    t = time.time()
    rel = lambda x: os.path.relpath(x, a.data_dir)
    # Jsonl files whose pieces are read side by side: all when there are fewer files than processes, else those that
    # take a process more than twice its share, as all others would wait for them
    share = sum(map(os.path.getsize, paths)) // max(1, a.procs)
    few = 2 * len(paths) <= a.procs
    size = min(max(PIECE, share // 4), a.chunk_bytes)
    large = []
    if not (a.delete_input or a.split_key):
        large = [x for x in paths if x.endswith(".jsonl") and os.path.getsize(x) > (size if few else 2 * share)]
    whole = [(x, rel(x), a.out, a.chunk_bytes, a.delete_input, a.split_key) for x in paths if x not in large]
    tasks = len(whole) + sum(os.path.getsize(x) // size + 1 for x in large)
    # (at most so many parts)
    parts = tasks + sum(map(os.path.getsize, paths)) // a.chunk_bytes
    parts += sum(unpacked_size(x) // UNPACKED + 2 for x in packed)
    descriptors = (4 if a.hold_bytes else 1) * parts
    Writer.hold = hold = Hold(a.hold_bytes) if a.hold and not a.split_key and can_hold(descriptors + 200) else None
    if len(paths) == 1 and not large and not packed:
        read = [one(*whole[0])]
    else:
        few = max(1, min(len(packed), a.procs // 3, 16))  # files that are unpacked at a time
        with (
            processes.Pool(a.procs if packed else min(a.procs, tasks)) as p,
            concurrent.futures.ThreadPoolExecutor(few) as threads,
        ):
            p.starmap(os.getpid, [()])  # its processes start before there are threads
            cut = pieces([(x, rel(x)) for x in large], size, a.out, p.starmap)
            done = p.later(piece, cut)
            read = p.starmap(one, sorted(whole, key=lambda x: -os.path.getsize(x[0]))) + done()
            most = AHEAD * a.procs // few + 1
            names = lambda x: (x, rel(x).rsplit(".", 1)[0], a.out, p.start, most)
            found = [threads.submit(unpack, *names(x)) for x in sorted(packed, key=lambda x: -os.path.getsize(x))]
            read += [odd for x in found for odd in x.result()]
    hold and hold.links(a.out)
    files = {}
    for odd in read:
        files.setdefault(odd.path, Odd(odd.path)).add(odd)
    odd = [files[x] for x in sorted(files) if files[x].number]
    refused = [(x.path, x.refuse()) for x in odd if x.refuse()][:1]
    with open(a.out + "/not_json.json", "w") as f:
        first = [odd[0].path, odd[0].first + 1] if odd else None
        json.dump({"lines": sum(x.number for x in odd), "first": first, "refused": refused}, f)
    if refused:
        raise SystemExit(": ".join(refused[0]))
    print(f"[step] prepare: {time.time() - t:.3f} s ({len(paths) + len(packed)} files)")


if __name__ == "__main__":
    main()
