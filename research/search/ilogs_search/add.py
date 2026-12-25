"""New logs as a new segment: build(files, out) writes a segment that Search.add attaches to an open index.

files: jsonl as for the main index ({"text", "metadata"} per line), or the prepared parts of other segments (paths
without extension), which merges them. This is the whole recipe of a segment: every builder program, each started
when the files it reads are there.
  python ilogs_search/add.py OUT FILE..."""

import glob, os, shutil, subprocess, sys, tempfile, threading, time, warnings

H = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("ILOGS_BIN", "build")
SHM = dict(ILOGS_DA_DIR="/dev/shm")  # the event of every row is kept in memory from the suffix array to the tree
# malloc of glibc takes memory from the system and gives it back in small steps, one thread at a time: with many
# threads that fill and free vectors, most of them wait (the sets took 3 times as long). So each thread's heap grows
# by 256 MB at once and keeps what is freed
MALLOC = dict(MALLOC_TOP_PAD_=str(1 << 28), MALLOC_TRIM_THRESHOLD_=str(1 << 36), MALLOC_MMAP_THRESHOLD_=str(1 << 25))


# a builder ends when this process ends, however it ends: one that is left behind would run on for hours
WITH_PARENT = ["setpriv", "--pdeathsig", "KILL"] if shutil.which("setpriv") else []


def run(*a, on_line=None, live=None, **env):
    """Runs a builder; on_line gets every line it prints, as it prints them; live: the set it is in while it runs"""
    env = {**MALLOC, **os.environ, "OMP_WAIT_POLICY": "passive", "ILOGS_Q8_T": "4096", **env}
    with tempfile.TemporaryFile("w+") as err:
        p = subprocess.Popen(WITH_PARENT + [str(x) for x in a], stdout=subprocess.PIPE, stderr=err, text=True, env=env)
        if live is not None:
            live.add(p)
        try:
            for line in p.stdout:
                if on_line:
                    on_line(line)
            p.wait()
        finally:
            if live is not None:
                live.discard(p)
            if p.poll() is None:
                p.kill()
        err.seek(0)
        if p.returncode:
            raise RuntimeError(f"{a[0]}: {err.read()[-500:]}")


class Steps:
    """Steps of a build that depend on each other: each starts, in a thread of its own, when the steps it needs are
    done. The first one that fails stops the builders that run and is raised by wait()"""

    def __init__(self):
        self.done, self.threads, self.failed, self.live = {}, [], [], set()

    def after(self, needs, name, fn):
        self.done[name] = threading.Event()

        def work():
            try:
                for n in needs.split():
                    self.done[n].wait()
                if not self.failed:
                    fn()
            except BaseException as e:
                self.failed.append(e)
                for p in list(self.live):
                    p.kill()
            finally:
                self.done[name].set()

        self.threads.append(threading.Thread(target=work, name=name))
        self.threads[-1].start()

    def wait(self):
        try:
            for t in self.threads:
                t.join()
        except BaseException as e:  # interrupted
            self.failed.append(e)
            for p in list(self.live):
                p.kill()
            raise
        if self.failed:
            raise self.failed[0]


def prepare(files, out, threads, step):
    """jsonl files to the text, offsets and metadata of the segment (prepare.py); returns the parts"""
    src = out + ".in"
    shutil.rmtree(src, ignore_errors=True)
    os.makedirs(src)
    for i, f in enumerate(files):
        os.symlink(os.path.abspath(f), f"{src}/{i:06d}.jsonl")
    prep = out + ".prep"
    step("prepare", sys.executable, H + "/prepare.py", "--data_dir", src, "--out", prep, "--procs", threads,
         "--chunk_bytes", 250000000)  # fmt: skip
    shutil.rmtree(src)
    return sorted(p[:-5] for p in glob.glob(prep + "/*.moff"))


def leave_out(parts, gone, to):
    """The prepared parts without the events `gone` (numbers in the order of the parts, ascending): a part that has some
    of them is written again, into the folder `to`. Returns the parts"""
    import numpy as np

    gone, first, new = np.asarray(gone, np.int64), 0, []
    for k, p in enumerate(parts):
        n = os.path.getsize(p + ".doff") // 8
        here = gone[np.searchsorted(gone, first) : np.searchsorted(gone, first + n)] - first
        first += n
        if not len(here):
            new.append(p)
            continue
        if len(here) == n:
            continue
        os.makedirs(to, exist_ok=True)
        q = f"{to}/rest_{k:06d}"
        kept = np.ones(n, bool)
        kept[here] = False
        for data, starts in ((".text", ".doff"), (".meta", ".moff")):
            x = np.fromfile(p + data, np.uint8)
            at = np.append(np.fromfile(p + starts, np.uint64).astype(np.int64), len(x))
            size = np.diff(at)
            x[np.repeat(kept, size)].tofile(q + data)
            (np.cumsum(size[kept]) - size[kept]).astype(np.uint64).tofile(q + starts)
        new.append(q)
    return new


def keep_text(out):
    """The text of the segment into the segment itself (text.bin), so that it can be moved and no longer needs the
    prepared parts. parts.txt names them, by their paths; the builders read them through it, until it is removed"""
    names = out + "/parts.txt"
    with open(out + "/text.bin", "wb") as to:
        for line in open(names):
            base, _, part = line.split(None, 2)
            to.seek(int(base))
            with open(part.strip() + ".text", "rb") as f:
                shutil.copyfileobj(f, to, 1 << 24)


def build(files, out, threads=16, mean=0, scores=(), several=False, gone=()):
    """Returns the prepared parts of the segment (only a merge reads them again) and the seconds of each step.

    mean: bytes per event of the index that the segment is added to, for the scores of words; scores: its classifiers.
    Without the ilogs package or its classifiers (ILOGS_PYTHON: a Python that has them) the new events get no such
    scores. several: the segment will be searched together with others, so it gets the bits (route.bin, 0.01 bytes per
    byte of text) by which a search skips the segments that cannot match; a search of one segment never reads them.
    gone: events of prepared parts to leave out (deleted ones, in a merge), as ascending numbers.

    The steps overlap: a builder starts when the files it reads are there. Those that read only the events run while
    the suffixes are sorted; of the others, those that read the same finished files run side by side. Every builder
    gets all the threads, as when they ran in turn (their files do not depend on what runs beside them). The seconds
    of the steps therefore add up to more than "all"."""
    files = [files] if isinstance(files, str) else list(files)
    X = os.path.join(H, BIN)
    t0 = time.time()
    took = {}
    steps = Steps()

    def step(name, *a, **env):
        t = time.time()
        run(*a, live=steps.live, **env)
        took[name] = round(time.time() - t, 2)

    def after(needs, name, *a, **env):
        steps.after(needs, name, lambda: step(name, *a, **env))

    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    parts = prepare(files, out, threads, step) if files[0].endswith(".jsonl") else leave_out(files, gone, out + ".prep")
    with open(out + ".plan", "w") as f:
        f.write(" ".join([out] + parts) + "\n")
    if not any(os.path.getsize(p + ".doff") for p in parts):
        shutil.rmtree(out)
        shutil.rmtree(out + ".prep", ignore_errors=True)
        raise ValueError("no events in " + ", ".join(map(str, files[:3])))
    small = sum(os.path.getsize(p + ".text") for p in parts) < 5e8
    da = SHM["ILOGS_DA_DIR"] + "/ilogs_da" + os.path.realpath(out).replace("/", "_")  # as da_name of builders.hpp
    DENSE = dict(ILOGS_DENSE=da + ".index")  # the text index with more stored places, in memory for the builders
    TEXT = dict(ILOGS_TEXT_ONLY="1")  # for the builders that open the segment before its text index is there

    # 1. The text index. ilogs_build2 says "[early]" when the events of the segment can be read, "[rows]" when the event
    # of every row and the frequent strings are in memory (SHM), and "[index]" when the index with the stored places of
    # rows for every 16th byte of the text is written; the one that stays, with fewer places, follows
    marks = {"[early]": "events", "[rows]": "places", "[index]": "index"}
    steps.done = {name: threading.Event() for name in marks.values()}

    def mark(line):
        if line.split(" ")[0] in marks:
            steps.done[marks[line.split(" ")[0]]].set()

    def text_index():
        try:
            step("index", X + "/ilogs_build2", "cpu", threads, 16, 1, out + ".plan", 1, 1024, **SHM,
                 on_line=mark)  # fmt: skip
            os.remove(out + ".plan")
        except BaseException as e:
            steps.failed.append(e)  # before the steps that wait for the events look
            raise
        finally:
            for name in marks.values():
                steps.done[name].set()

    steps.after("", "text index", text_index)

    # 2. What reads only the events (text, metadata), meanwhile: in three rows, one after the other in each, so that
    # they are done before the index and at most two hold much memory beside it (all at once took a third more memory
    # than the index alone)
    after("events", "anchors", X + "/ilogs_anchor", out, threads, 24, 24, **TEXT)
    after("anchors", "shapes", X + "/ilogs_shapes", out, threads, **TEXT)  # the events of the shapes of words

    def text():
        t = time.time()
        keep_text(out)
        took["text"] = round(time.time() - t, 2)

    steps.after("shapes", "text", text)
    after("events", "metadata", X + "/ilogs_ztext", out, 9, 1024, 0 if small else 64, threads, "meta", **TEXT)
    after("metadata", "fields", sys.executable, H + "/fields.py", out, "--procs", threads)
    after("fields", "patterns", X + "/ilogs_patterns", out, threads)  # the pattern of every event, for audits
    after("events", "words", X + "/ilogs_words", out, threads, WD_MEAN=repr(mean), **TEXT)
    after("words", "pieces", X + "/ilogs_grams", out, threads, **TEXT)

    def score():
        python = os.environ.get("ILOGS_PYTHON", sys.executable)
        try:
            step("scores", python, H + "/scores.py", out, "--classifiers", ",".join(scores), "--procs", threads,
                 ILOGS_BUILD=BIN, **TEXT)  # fmt: skip
        except (RuntimeError, OSError) as e:
            if steps.failed:
                raise
            why = str(e).strip().splitlines()[-1][:200]
            warnings.warn(f"the added events have no classifier scores: {why}")

    if scores:
        steps.after("fields", "scores", score)  # best.bin reads the columns
    if several:  # what its text and fields have: which segments a search can skip
        after("text fields" + (" scores" if scores else ""), "route", X + "/ilogs_route", out, threads, **TEXT)

    # 3. What reads the text index, with the stored places of rows for every 16th byte of the text
    if not small:  # 270 MB whatever the size of the segment; saves the first steps of a search
        after("index", "tables", X + "/ilogs_qtab", out, threads, **DENSE)
    else:
        steps.after("index", "tables", lambda: None)
    # the event of every row is in memory (SHM) for the tree and the rows; both keep it. The tree and the starts need
    # no text index. rows: the event of every row; starts: where a backward search starts; near: the newest events per
    # value of a field; sets: the events of the most frequent strings; counts: their numbers of events per class
    after("places", "tree", X + "/ilogs_heavy", out, threads, 256, 4096, "write", ILOGS_DA_KEEP="1", **SHM)
    after("tables", "rows", X + "/ilogs_rows", out, threads, ILOGS_DA_KEEP="1", **SHM, **DENSE)
    after("places", "starts", X + "/ilogs_starts", out, threads, **SHM)
    after("rows fields", "near", X + "/ilogs_near", out, threads, **DENSE)
    after("rows tree starts", "sets", X + "/ilogs_sets", out, threads, **DENSE)
    after("rows tree starts fields", "counts", X + "/ilogs_counts", out, threads, **DENSE)
    if not small:
        after("rows tree starts", "typos", X + "/ilogs_typos", out, threads, **DENSE)  # what search with typos needs

    def forget(f):
        if os.path.exists(f):
            os.remove(f)

    steps.after("rows tree", "events of the rows", lambda: forget(da))  # 4 bytes per byte of text, in memory
    try:
        steps.wait()
    finally:
        for f in (da, da + ".starts", da + ".nodes", out + ".plan"):
            forget(f)
        shutil.rmtree(DENSE["ILOGS_DENSE"], ignore_errors=True)
    os.remove(out + "/parts.txt")  # the text is in text.bin, the metadata in meta.zix: a search reads no part any more
    took["all"] = round(time.time() - t0, 2)
    return parts, took


if __name__ == "__main__":
    print(build(sys.argv[2:], sys.argv[1]))
