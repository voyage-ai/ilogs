"""New logs as a new segment: build(files, out) writes a segment that Search.add attaches to an open index.

files: jsonl as for the main index ({"text", "metadata"} per line), or the prepared parts of other segments (paths
without extension), which merges them. This is the whole recipe of a segment: every builder program, each started
when the files it reads are there.
  python ilogs_search/builders/add.py OUT FILE..."""

import atexit, contextlib, fcntl, glob, json, os, shutil, subprocess, sys, tempfile, threading, time, warnings

HERE = os.path.dirname(os.path.abspath(__file__))
H = os.path.dirname(HERE)  # ilogs_search, with the programs in build/
BIN = os.environ.get("ILOGS_BIN", "build")
SHM = dict(ILOGS_DA_DIR="/dev/shm")  # ilogs_build2 leaves lists of the frequent strings there for two builders
# malloc of glibc takes memory from the system and gives it back in small steps, one thread at a time: with many
# threads that fill and free vectors, most of them wait (the sets took 3 times as long). So each thread's heap grows
# by 256 MB at once and keeps what is freed
MALLOC = dict(MALLOC_TOP_PAD_=str(1 << 28), MALLOC_TRIM_THRESHOLD_=str(1 << 36), MALLOC_MMAP_THRESHOLD_=str(1 << 25))
MOST = 1 << 36  # bytes of text of a segment: several files hold places in the text in 36 bits
# Memory that a build needs at its peak, about: bytes per byte of text and per event (measured from 0.5 to 54 GB of text
# and up to 240 M events, with 48 and 128 threads)
PER_BYTE, PER_EVENT = 6, 350


# a builder ends when this process ends, however it ends: one that is left behind would run on for hours
WITH_PARENT = ["setpriv", "--pdeathsig", "KILL"] if shutil.which("setpriv") else []


def memory():
    """Bytes of memory that this process may use: all of the machine, or less if its control group has a limit"""
    most = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    with contextlib.suppress(OSError, IndexError):
        group = [x[3:].strip() for x in open("/proc/self/cgroup") if x.startswith("0::")][0]
        while group.strip("/"):
            with contextlib.suppress(OSError, ValueError):  # no file, or "max"
                most = min(most, int(open(f"/sys/fs/cgroup{group}/memory.max").read()))
            group = os.path.dirname(group)
    return most


def environment(env):
    # OPENBLAS: numpy starts a thread per CPU when it is imported, which took 5 CPU seconds each time and is not used
    return {
        **MALLOC,
        "OPENBLAS_NUM_THREADS": "1",
        **os.environ,
        "OMP_WAIT_POLICY": "passive",
        "ILOGS_Q8_T": "4096",
        **env,
    }


class Helper:
    """A process that runs the steps in Python (prepare.py, fields.py, scores.py) and stays for the next batch of logs
    (helper.py): starting Python and loading the classifiers takes longer than all else for a small batch. It has one
    job at a time; while all are busy, another one is started"""

    idle, lock = {}, threading.Lock()  # (this process, python) -> those with nothing to do

    def __init__(self, python):
        self.python, self.used = python, False
        self.p = subprocess.Popen(
            [python, HERE + "/helper.py"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=environment({})
        )

    @classmethod
    def get(cls, python):
        with cls.lock:
            free = cls.idle.get((os.getpid(), python))
            while free:
                h = free.pop()
                if h.p.poll() is None:
                    return h
                h.end()
        return cls(python)

    def back(self):
        with self.lock:
            self.idle.setdefault((os.getpid(), self.python), []).append(self)

    def end(self):
        self.p.kill()
        self.p.wait()
        for f in (self.p.stdin, self.p.stdout):
            with contextlib.suppress(OSError):  # a job that it did not read any more
                f.close()

    @classmethod
    def end_all(cls):
        with cls.lock:
            for (pid, _), free in cls.idle.items():
                while free and pid == os.getpid():
                    free.pop().end()

    def do(self, name, args, env, live):
        """Runs a step; False: this process had ended before, as it had nothing to do for long"""
        live.add(self.p)
        try:
            self.p.stdin.write(json.dumps({"step": name, "args": args, "env": env}) + "\n")
            self.p.stdin.flush()
            line = self.p.stdout.readline()
        except BrokenPipeError:
            line = ""
        finally:
            live.discard(self.p)
        if not line and self.used and not self.p.wait():
            return False
        self.used = True
        error = json.loads(line)["error"] if line else f"ended with {self.p.wait()}"
        if error:
            raise RuntimeError(f"{name}: {error[-500:]}")
        return True


atexit.register(Helper.end_all)


def run_python(python, name, *args, live, keep, **env):
    """Runs main(args) of a module here; keep: the process stays for the next one"""
    done = False
    while not done:
        h = Helper.get(python)
        try:
            done = h.do(name, [str(x) for x in args], environment(env), live)
        finally:
            if done and keep:
                h.back()
            else:
                h.end()


def run(*a, on_line=None, live=None, **env):
    """Runs a builder; on_line gets every line it prints, as it prints them; live: the set it is in while it runs"""
    env = environment(env)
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
        if p.returncode == -9 and not err.read(1):
            raise RuntimeError(f"{a[0]}: ended by the system, most likely as there was no more memory")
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


def prepare(files, out, threads, python):
    """jsonl files to the text, offsets and metadata of the segment (prepare.py); returns the parts"""
    src = out + ".in"
    shutil.rmtree(src, ignore_errors=True)
    os.makedirs(src)
    for i, f in enumerate(files):
        os.symlink(os.path.abspath(f), f"{src}/{i:06d}.jsonl")
    prep = out + ".prep"
    shutil.rmtree(prep, ignore_errors=True)  # of an earlier build, maybe of other files
    python("prepare", sys.executable, "prepare", "--data_dir", src, "--out", prep, "--procs", threads,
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


def in_memory(out):
    """how the files begin that the build of the segment `out` has in memory, as da_name of builders.hpp"""
    return SHM["ILOGS_DA_DIR"] + "/ilogs_da" + os.path.realpath(out).replace("/", "_")


def forget_lists(out):
    for x in (".starts", ".nodes", ".few", ".filter"):
        with contextlib.suppress(FileNotFoundError):
            os.remove(in_memory(out) + x)


def this_system():
    """The running system, as it is written into the lock of a segment: the name of the machine and the number that Linux
    draws at every start, which also differs between machines of the same name. Empty when it is not known"""
    with contextlib.suppress(OSError), open("/proc/sys/kernel/random/boot_id") as f:
        return f"{os.uname().nodename} {f.read().strip()}"
    return ""


@contextlib.contextmanager
def place(folder):
    """A new folder in `folder` for a segment. Its lock tells other processes that it is being made: the system gives it
    back when this process ends, however it does, and the next call then removes what is left of the segment, on the disk
    and in memory. One that was not finished because of an error is removed at once. What state.json names is never
    removed: such a segment was finished, and only its lock is left. Nor is what another machine began, or this one
    before it was started again: on some network drives a lock is only seen on the machine that has it"""
    os.makedirs(folder, exist_ok=True)

    def remove(out):
        state = ""
        with contextlib.suppress(FileNotFoundError), open(os.path.join(folder, "state.json")) as f:
            state = f.read()
        if os.path.basename(out) not in state:
            for d in (out, out + ".prep"):
                shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(in_memory(out) + ".texts", ignore_errors=True)
        forget_lists(out)
        for f in (out + ".plan", out + ".lock"):  # the lock last
            with contextlib.suppress(FileNotFoundError):
                os.remove(f)

    here, others = this_system(), False
    for f in glob.glob(glob.escape(folder) + "/new_*.lock"):
        with contextlib.suppress(FileNotFoundError), open(f, "r+") as lock:  # (NFS locks only what can be written)
            if not here or lock.read() != here:
                others = True
                continue
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:  # it is being made
                continue
            remove(f[: -len(".lock")])
    if others:
        warnings.warn(
            f"{folder} has segments (new_*.lock) that another machine is making, or that were left unfinished there or "
            "before a restart of this one. They stay: if nothing is adding to this index, delete each new_N.lock, and "
            "new_N and new_N.prep unless state.json names them"
        )
    out = os.path.join(folder, f"new_{time.time_ns()}")
    with open(out + ".lock.tmp", "w") as lock:
        lock.write(here)
        lock.flush()
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            os.rename(out + ".lock.tmp", out + ".lock")  # locked from the moment that it has this name
        except OSError:  # a file system without locks: what a killed process leaves stays there
            os.remove(out + ".lock.tmp")
        try:
            yield out
        except BaseException:
            remove(out)
            raise
        with contextlib.suppress(FileNotFoundError):
            os.remove(out + ".lock")


def build(files, out, threads=16, mean=0, scores=(), several=False, gone=()):
    """Returns the prepared parts of the segment (only a merge reads them again) and the seconds of each step.

    mean: bytes per event of the index that the segment is added to, for the scores of words; scores: its classifiers.
    Without the ilogs package or its classifiers (ILOGS_PYTHON: a Python that has them) the new events get no such
    scores. several: the segment will be searched together with others, so it gets the bits (route.bin, up to 0.05 bytes
    per byte of text) by which a search skips the segments that cannot match, and ranks.bin (0.04 to 0.16 bytes) with
    the highest score that each word can give in it; a search of one segment never reads them.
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

    def python(name, *a, **env):
        t = time.time()
        run_python(*a, live=steps.live, keep=small, **env)
        took[name] = round(time.time() - t, 2)

    def after(needs, name, *a, **env):
        steps.after(needs, name, lambda: step(name, *a, **env))

    small = sum(map(os.path.getsize, files if files[0].endswith(".jsonl") else [p + ".text" for p in files])) < 5e8
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    parts = (
        prepare(files, out, threads, python) if files[0].endswith(".jsonl") else leave_out(files, gone, out + ".prep")
    )
    with open(out + ".plan", "w") as f:
        f.write(" ".join([out] + parts) + "\n")
    size = sum(os.path.getsize(p + ".text") for p in parts)
    events = sum(os.path.getsize(p + ".doff") for p in parts) // 8
    need, there = PER_BYTE * size + PER_EVENT * events, memory()
    if not events or size >= MOST or need > there:
        shutil.rmtree(out)
        shutil.rmtree(out + ".prep", ignore_errors=True)
        os.remove(out + ".plan")
        if size >= MOST:
            raise ValueError(
                f"{size / 1e9:.0f} GB of text are too much for one segment (about 50 GB are best): split them"
            )
        if events:
            raise ValueError(
                f"a segment of {size / 1e9:.1f} GB of text and {events / 1e6:.1f} M events takes about "
                f"{need / 1e9:.0f} GB of memory to build, "
                f"and here are {there / 1e9:.0f} GB: split the logs, or build on a larger machine"
            )
        raise ValueError("no events in " + ", ".join(map(str, files[:3])))
    small = size < 5e8
    threads = min(threads, max(4, int(2.5 * (size / 1e6) ** 0.5)))  # more would only wait for each other
    da = in_memory(out)
    forget_lists(out)  # of an earlier build that was killed
    TEXT = dict(ILOGS_TEXT_ONLY="1")  # for the builders that open the segment before its text index is there

    # 1. The text index. ilogs_build2 says "[early]" when the events of the segment can be read, "[index]" when the text
    # index is written, with a stored place for every 1024th byte of the text, and "[rows]" when the event of every row
    # (rows.bin) is, and the frequent strings are in memory (SHM)
    marks = {"[early]": "events", "[index]": "index", "[rows]": "rows"}
    steps.done = {name: threading.Event() for name in marks.values()}

    def mark(line):
        if line.split(" ")[0] in marks:
            steps.done[marks[line.split(" ")[0]]].set()

    def text_index():
        try:
            step("index", X + "/ilogs_build2", "cpu", threads, 1024, 1, out + ".plan", 1, **SHM, on_line=mark)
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
    steps.after("metadata", "fields", lambda: python("fields", sys.executable, "fields", out, "--procs", threads))
    after("fields", "patterns", X + "/ilogs_patterns", out, threads)  # the pattern of every event, for audits
    after("events", "words", X + "/ilogs_words", out, threads, WD_MEAN=repr(mean), WD_RANKS=str(int(several)), **TEXT)
    after("words", "pieces", X + "/ilogs_grams", out, threads, **TEXT)

    def score():
        try:
            python("scores", os.environ.get("ILOGS_PYTHON", sys.executable), "scores", out, "--classifiers", ",".join(scores), "--procs", threads,
                 ILOGS_BUILD=BIN, **TEXT)  # fmt: skip
        except (RuntimeError, OSError) as e:
            if steps.failed:
                raise
            why = str(e).strip().splitlines()[-1][:200]
            warnings.warn(f"the added events have no classifier scores: {why}")
            return
        step("best", X + "/ilogs_grams", out, threads, "best", **TEXT)  # the 3 bytes of those with the highest scores
        step("peaks", X + "/ilogs_peaks", out, threads, **TEXT)  # the best events per value of a field

    if scores:
        steps.after("fields", "scores", score)  # best.bin reads the columns
    if several:  # what its text and fields have: which segments a search can skip
        after("text fields" + (" scores" if scores else ""), "route", X + "/ilogs_route", out, threads, **TEXT)

    # 3. What reads the text index or the events of the rows
    if not small:  # 270 MB whatever the size of the segment; saves the first steps of a search
        after("index", "tables", X + "/ilogs_qtab", out, threads)
    else:
        steps.after("index", "tables", lambda: None)
    # starts: where a backward search starts; tree: the frequent strings with their events, numbers of events per class
    # and sets of events, and the newest events per value of a field
    after("rows fields", "tree", X + "/ilogs_heavy", out, threads, 256, 4096, "write", **SHM)
    after("rows", "starts", X + "/ilogs_starts", out, threads, **SHM)
    after("tables tree" + (" scores" if scores else ""), "open", X + "/ilogs_open", out, threads)  # when all others are
    if not small:
        after("tables starts", "typos", X + "/ilogs_typos", out, threads, **SHM)  # what search with typos needs

    def forget(f):
        if os.path.exists(f):
            os.remove(f)

    try:
        steps.wait()
    finally:
        forget_lists(out)
        forget(out + ".plan")
    os.remove(out + "/parts.txt")  # the text is in text.bin, the metadata in meta.zix: a search reads no part any more
    took["all"] = round(time.time() - t0, 2)
    return parts, took


if __name__ == "__main__":
    print(build(sys.argv[2:], sys.argv[1]))
