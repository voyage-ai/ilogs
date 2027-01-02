"""New logs as a new segment: build(files, out) writes a segment that Search.add attaches to an open index.

files: jsonl as for the main index ({"text", "metadata"} per line), or the prepared parts of other segments (paths
without extension), which merges them. This is the whole recipe of a segment: every builder program, each started
when the files it reads are there.
  python ilogs_search/builders/add.py OUT FILE..."""

import atexit, contextlib, fcntl, glob, gzip, json, os, shutil, subprocess, sys, tempfile, threading, time, warnings, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
H = os.path.dirname(HERE)  # ilogs_search, with the programs in build/
BIN = os.environ.get("ILOGS_BIN", "build")
# malloc of glibc takes memory from the system and gives it back in small steps, one thread at a time: with many
# threads that fill and free vectors, most of them wait (the sets took 3 times as long). So each thread's heap grows
# by 256 MB at once and keeps what is freed
MALLOC = dict(MALLOC_TOP_PAD_=str(1 << 28), MALLOC_TRIM_THRESHOLD_=str(1 << 36), MALLOC_MMAP_THRESHOLD_=str(1 << 25))
MOST = 1 << 36  # bytes of text of a segment: several files hold places in the text in 36 bits
# Memory that a build needs at its peak, about: with few events for the sort of the text and the builders beside it
# (PER_BYTE), with many for the pass over the rows with its tables of all events (PER_BYTE_LATER, PER_EVENT). BESIDE:
# what other steps hold at the same time; and every thread reads 4096 events at once
PER_BYTE, PER_BYTE_LATER, PER_EVENT, BESIDE, PER_THREAD = 4.9, 3.3, 420, 10e9, 1e4
PER_BYTE_EARLY = 2.6  # the same while the prepared parts are in memory, besides these
# bytes of text from which a segment gets all files; tests make small ones large
LARGE = float(os.environ.get("ILOGS_LARGE", 5e8))


def memory_needed(size, events, threads):
    """bytes of memory that it takes to build a segment of `size` bytes of text, about"""
    most = max(PER_BYTE * size, PER_BYTE_LATER * size + PER_EVENT * events)
    return most + min(BESIDE, 5 * size) + threads * PER_THREAD * min(4096, size / max(1, events))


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


LOGS = (".jsonl", ".jsonl.zst", ".jsonl.gz")  # the files that prepare.py reads


def unpacked(path):
    """a file of LOGS to read the jsonl from"""
    if path.endswith(".zst"):
        import zstandard

        return zstandard.ZstdDecompressor().stream_reader(open(path, "rb"), read_across_frames=True, closefd=True)
    return (gzip.open if path.endswith(".gz") else open)(path, "rb")


def unpacked_size(path):
    """bytes of the jsonl of a file of LOGS; of a compressed one about, from its beginning"""
    size = os.path.getsize(path)
    if path.endswith(".jsonl"):
        return size
    raw = open(path, "rb")
    some = raw.read(1 << 22)
    raw.close()
    if path.endswith(".zst"):
        import zstandard

        try:
            whole = zstandard.frame_content_size(some)
        except zstandard.ZstdError:
            whole = -1
        if whole > size:  # (-1: not known; less: of the first frame of several)
            return whole
        x = zstandard.ZstdDecompressor().decompressobj()
    else:
        x = zlib.decompressobj(31)
    return max(size, int(size * len(x.decompress(some)) / max(1, len(some) - len(x.unused_data))))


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


def run_python(python, name, *args, live, keep, held=None, **env):
    """Runs main(args) of a module here; keep: the process stays for the next one; held (InMemory): it stays with the
    files that it holds in memory"""
    done = False
    while not done:
        h = Helper.get(python)
        try:
            done = h.do(name, [str(x) for x in args], environment(env), live)
        finally:
            if done and held:
                held.texts = h
            elif done and keep:
                h.back()
            else:
                h.end()


def run(*a, on_line=None, live=None, low=0, **env):
    """Runs a builder; on_line gets every line it prints, as it prints them; live: the set it is in while it runs;
    low: by how much it steps back (nice) for others that want the same CPUs"""
    env = environment(env)
    with tempfile.TemporaryFile("w+") as err:
        first = WITH_PARENT + (["nice", "-n", str(low)] if low else [])
        p = subprocess.Popen(first + [str(x) for x in a], stdout=subprocess.PIPE, stderr=err, text=True, env=env)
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


def others_can_open():
    """whether other processes of the same user can open what this one has open, as /proc/PID/fd/N: not without /proc,
    nor if Linux protects this process, as one with rights of its own (PR_SET_DUMPABLE): its folder is root's then"""
    try:
        return os.stat(f"/proc/{os.getpid()}/fd").st_uid == os.geteuid()
    except OSError:
        return False


def memory_file():
    """A new file in memory, without a name"""
    return os.open("/dev/shm", os.O_RDWR | os.O_TMPFILE, 0o600)


class InMemory:
    """Files of a build in memory (/dev/shm) without a name there: a process holds them open, others open them as
    /proc/PID/fd/N, and they are gone when it ends, however it does. With a name they could vanish during the build:
    systemd removes the files of a user there when the last login of this user on the machine ends (RemoveIPC in
    logind.conf). The process that prepared the texts of a segment holds them (prepare.py), this one holds the lists"""

    def __init__(self):
        self.lists, self.pieces, self.texts = [], [], None

    def list(self, name):
        """NAME=FILE for ILOGS_LISTS; nothing if others can not open it: who wants the list makes it itself then"""
        if not others_can_open():
            return ""
        self.lists.append(memory_file())
        return f"{name}=/proc/{os.getpid()}/fd/{self.lists[-1]}"

    def text(self, size):
        """ILOGS_TEXT for `size` bytes (TextPieces in index/text.hpp)"""
        if not others_can_open():
            return ""
        self.pieces = [memory_file() for _ in range(0, size, 1 << 28)]
        return " ".join(map(str, [os.getpid(), *self.pieces]))

    def forget_pieces(self):
        """text.bin is there. Who still reads the pieces keeps them; who opens them from now on finds empty ones"""
        if self.pieces:
            empty = memory_file()
            for fd in self.pieces:
                os.dup2(empty, fd)
            os.close(empty)

    def forget_texts(self):
        if self.texts:
            self.texts.end()
        self.texts = None

    def close(self):
        self.forget_texts()
        while self.lists:
            os.close(self.lists.pop())
        while self.pieces:
            os.close(self.pieces.pop())


class Live(set):
    """The processes of a build that run. One that starts when a step has just failed is stopped too: the others that it
    waits for do not come any more"""

    def __init__(self, failed):
        self.failed = failed

    def add(self, p):
        super().add(p)
        if self.failed:
            p.kill()


class Steps:
    """Steps of a build that depend on each other: each starts, in a thread of its own, when the steps it needs are
    done. The first one that fails stops the builders that run and is raised by wait(). What a step says is said at
    its end at the latest, also when it fails, or is left out as another one has failed: so nobody waits for ever"""

    def __init__(self):
        self.done, self.threads, self.failed = {}, [], []
        self.live = Live(self.failed)

    def after(self, needs, name, fn, says=()):
        """says: more names that others can need, which fn sets in self.done while it runs"""
        says = [name, *says]
        for x in says:
            self.done[x] = threading.Event()

        def work():
            try:
                for n in needs.split():
                    self.done[n].wait()
                if not self.failed:
                    fn()
            except BaseException as e:
                self.failed.append(e)  # before the steps that wait for this one look
                for p in list(self.live):
                    p.kill()
            finally:
                for x in says:
                    self.done[x].set()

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


def prepare(files, out, prep, held, threads, python, budget=0):
    """jsonl files to the text, offsets and metadata of the segment (prepare.py), in the folder prep; held (InMemory):
    the text or complete parts in memory. Returns them, and of the lines that are no JSON their number, the file and number of the
    first one"""
    src = out + ".in"
    shutil.rmtree(src, ignore_errors=True)
    os.makedirs(src)
    for i, f in enumerate(files):
        os.symlink(os.path.abspath(f), f"{src}/{i:06d}" + next(x for x in LOGS if f.endswith(x)))
    shutil.rmtree(prep, ignore_errors=True)  # of an earlier build, maybe of other files
    odd, name = {}, lambda x: files[int(x.split(".")[0])]
    try:
        python("prepare", sys.executable, "prepare", "--data_dir", src, "--out", prep, "--procs", threads,
             "--chunk_bytes", 250000000, *["--hold"] * bool(held),
             *(["--hold_bytes", budget] if budget else []), held=held)  # fmt: skip
    finally:
        shutil.rmtree(src)
        if os.path.exists(prep + "/not_json.json"):
            with open(prep + "/not_json.json") as f:
                odd = json.load(f)
        for x, why in odd.get("refused", ()):
            for d in (prep, out):
                shutil.rmtree(d)
            raise ValueError(f"{name(x)}: {why}") from None
    first = (name(odd["first"][0]), odd["first"][1]) if odd["lines"] else ()
    return sorted(p[:-5] for p in glob.glob(glob.escape(prep) + "/*.moff")), (odd["lines"], *first)


def not_json(lines, file, line):
    return f"ilogs: lines that are no JSON objects, indexed as plain text: {lines}; the first: {file}, line {line}"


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


def this_system():
    """The running system, as it is written into the lock of a segment: the name of the machine and the number that Linux
    draws at every start, which also differs between machines of the same name. Empty when it is not known"""
    with contextlib.suppress(OSError), open("/proc/sys/kernel/random/boot_id") as f:
        return f"{os.uname().nodename} {f.read().strip()}"
    return ""


def unnamed(out):
    """of the folder of the segment `out` and that of its prepared parts, those that state.json does not name"""
    state, name = "", os.path.basename(out)
    with contextlib.suppress(FileNotFoundError), open(os.path.join(os.path.dirname(out), "state.json")) as f:
        state = f.read()
    here = (out, (f'{name}"', f"{name}/")), (out + ".prep", (f"{name}.prep",))
    return [d for d, names in here if not any(x in state for x in names)]


def remove(out):
    """What there is of the segment `out` and its prepared parts, on the disk and in memory, but nothing that state.json
    names. Its lock goes last, and stays as long as a folder does: a network drive keeps those of open files"""
    left = unnamed(out)
    for d in left:
        shutil.rmtree(d, ignore_errors=True)
    left = [d for d in left if os.path.lexists(d)]
    for f in [out + ".plan", out + ".lock.tmp"] + [out + ".lock"] * (not left):
        with contextlib.suppress(FileNotFoundError):
            os.remove(f)
    return left


def discard(segments):
    """Removes segments that a merge has replaced: those that state.json, which that merge wrote, does not name now. One
    that cannot be deleted yet, as a search has it open on a network drive, or as this process is killed, has the lock of
    an unfinished segment, by which the next place() removes it. Returns the folders that are still there"""
    left = []
    for out in segments:
        if not os.path.exists(os.path.join(os.path.dirname(out), "state.json")):
            left.append(out)  # what is needed is not known
        elif gone := unnamed(out):
            if out in gone:
                with contextlib.suppress(OSError):
                    with open(out + ".lock.tmp", "w") as lock:
                        lock.write(this_system())
                    os.rename(lock.name, out + ".lock")  # an empty one would count as another machine's
                for f in ("text.bin", "wt.bin", "meta.zst"):  # the text of the events first
                    with contextlib.suppress(OSError):
                        os.remove(os.path.join(out, f))
            left += remove(out)
    return [d for d in left if os.path.lexists(d)]


def sweep(folder):
    """Removes the unfinished segments in `folder` that no process of this machine is making. Returns the folders that
    are still there, and whether there are segments of another machine, which stay"""
    here, others, left = this_system(), False, []
    for f in glob.glob(glob.escape(folder) + "/new_*.lock"):
        with contextlib.suppress(FileNotFoundError), open(f, "r+") as lock:  # (NFS locks only what can be written)
            if not here or lock.read() != here:
                others = True
                continue
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:  # it is being made
                continue
            left += remove(f[: -len(".lock")])
    return left, others


def sync_folder(folder):
    """brings the names in it to the disk"""
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextlib.contextmanager
def place(folder):
    """A new folder in `folder` for a segment. Its lock tells other processes that it is being made: the system gives it
    back when this process ends, however it does, and the next call then removes what is left of the segment, on the disk
    and in memory. One that was not finished because of an error is removed at once. What state.json names is never
    removed: such a segment was finished, and only its lock is left. Nor is what another machine began, or this one
    before it was started again: on some network drives a lock is only seen on the machine that has it"""
    os.makedirs(folder, exist_ok=True)

    here, (_, others) = this_system(), sweep(folder)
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
        if not os.path.exists(os.path.join(folder, "state.json")):
            # after a power loss a segment without its lock would count as one that was added (Search._finished)
            with contextlib.suppress(OSError):
                os.fsync(lock.fileno())
                sync_folder(folder)
        try:
            yield out
        except BaseException:
            remove(out)
            raise
        with contextlib.suppress(FileNotFoundError):
            os.remove(out + ".lock")


def finish(paths, threads=16):
    """Brings finished folders or files to the disk and writes their checksums as the last file (sums.bin, or FILE.sums;
    check.cpp): from then on they survive a power loss, and nothing else is taken for them"""
    if paths:
        run(os.path.join(H, BIN, "ilogs_check"), "write", *paths, min(threads, 8))  # more wait for each other


def write_early(folders, done, failed):
    """While a build runs: brings files to the disk that nobody writes any more, so that finish() has little to wait
    for. done: an Event that ends it. failed: gets what could not be written. Linux says so only once per file, so
    finish() would not hear of it, and the memory of the system has the bytes that the disk does not"""
    seen = {}
    while not done.wait(1):
        for f in [x for d in folders for x in glob.glob(glob.escape(d) + "/*")]:
            with contextlib.suppress(OSError):  # it is gone
                s = os.stat(f)
                if time.time() - s.st_mtime > 1 and seen.get(f) != s.st_mtime_ns and not done.is_set():
                    fd = os.open(f, os.O_RDONLY)
                    try:
                        os.fdatasync(fd)
                    except OSError as e:
                        failed.append(RuntimeError(f"cannot write to the disk: {f}: {e.strerror}"))
                    finally:
                        os.close(fd)
                    seen[f] = s.st_mtime_ns


def whole(parts, threads):
    """Compares prepared parts with their checksums, if they have some, before a merge makes a segment of them. What was
    found in their events is found again if its file is damaged; a damaged text ends the merge"""
    for ends in ((".fields", ".scores"), (".text", ".meta", ".doff", ".moff")):
        have = [p + x for p in parts for x in ends if os.path.exists(p + x)]
        todo = [f for f in have if os.path.exists(os.path.dirname(f) + "/sums.bin")]
        while todo:
            have = todo[:1000]  # Linux takes at most 2 MB of arguments, and there is a part for every small file
            try:
                run(os.path.join(H, BIN, "ilogs_check"), "used", *have, threads)
                todo = todo[1000:]
            except RuntimeError as e:
                bad = [f for f in have if f + " " in str(e)]
                if ends[0] == ".text" or not bad:
                    raise
                for f in bad:
                    os.remove(f)
                todo = [f for f in todo if f not in bad]


def build(files, out, threads=16, mean=0, scores=(), several=False, gone=(), again=False, last=True, tell=None):
    """Returns the prepared parts of the segment and the seconds of each step.

    again: the prepared parts will be read again (by a merge), so they stay, in OUT.prep, and those made of jsonl files
    get their checksums. For a temporary build we can instead hold text in memory. If a large input would have
    gone straight to disk, reserve space for whole parts within a budget. Spill to disk before sorting when needed.

    mean: bytes per event of the index that the segment is added to, for the scores of words; scores: its classifiers.
    Without the ilogs package or its classifiers (ILOGS_PYTHON: a Python that has them) the new events get no such
    scores. several: the segment will be searched together with others, so it gets the bits (route.bin, up to 0.05 bytes
    per byte of text) by which a search skips the segments that cannot match, and ranks.bin (0.04 to 0.16 bytes) with
    the highest score that each word can give in it; a search of one segment never reads them.
    gone: events of prepared parts to leave out (deleted ones, in a merge), as ascending numbers.
    last: False leaves the last step, finish([out]), to the caller. Before it nothing opens the segment.
    tell: for several builds at a time (segments.py). tell("read", bytes) is called when the logs are read and says what
    memory the rest takes; the build goes on when it returns. tell("late", bytes): it takes no more from now on.

    The steps overlap: a builder starts when the files it reads are there. Those that read only the events run while
    the suffixes are sorted; of the others, those that read the same finished files run side by side. Every builder
    gets all the threads, as when they ran in turn (their files do not depend on what runs beside them). The seconds
    of the steps therefore add up to more than "all".

    After an error nothing of the segment is left."""
    files = [files] if isinstance(files, str) else list(files)
    index = os.path.dirname(os.path.abspath(out))
    if os.path.exists(index + ".new/state.json"):
        warnings.warn(
            f"{index}.new has the segments that were added to an earlier index at this place: Search({index!r}) opens "
            "them with the new one. Remove that folder if their events are in the new one, too"
        )
    begun, held = [], InMemory()
    try:
        return _build(files, out, threads, mean, scores, several, gone, again, last, tell, begun, held)
    except BaseException as e:
        if begun:  # else what is there is an earlier one
            mine = out + ".prep"
            for d in (out, out + ".in", *([mine] * (not within(files, mine)))):
                shutil.rmtree(d, ignore_errors=True)
            with contextlib.suppress(FileNotFoundError):
                os.remove(out + ".plan")
        if held.texts and (code := held.texts.p.poll()) is not None and isinstance(e, Exception):
            raise RuntimeError(f"the process that held the texts of the segment in memory has ended ({code})") from e
        raise
    finally:
        held.close()


def within(files, folder):
    return any(os.path.dirname(os.path.realpath(f)) == os.path.realpath(folder) for f in files)


def stage_budget(size):
    """Budget for temporary prepared parts. The real sort size is known only after preparing."""
    free = shutil.disk_usage("/dev/shm").free
    cap = min(memory() // 5, free // 3, 2 * size)
    return cap if cap >= size else 0


def release_parts(folder, held, room):
    """Move temporary parts to ordinary files if the sort needs the reserved memory."""
    staged = [p for p in glob.glob(glob.escape(folder) + "/*") if os.path.islink(p)]
    if sum(os.stat(p).st_blocks * 512 for p in staged) <= room:
        return
    for p in staged:
        shutil.copyfile(p, p + ".disk")
        os.replace(p + ".disk", p)
    held.forget_texts()


def _build(files, out, threads, mean, scores, several, gone, again, last, tell, begun, held):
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

    logs = files[0].endswith(LOGS)
    size = sum(map(unpacked_size, files) if logs else (os.path.getsize(p + ".text") for p in files))
    small = size < LARGE
    if not logs:
        whole(files, threads)  # also: of this version
    begun.append(out)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    open(out + "/unfinished", "w").close()  # goes when sums.bin is there
    odd = (0,)
    prep = out + ".prep"
    if prep_new := logs:
        roomy = shutil.disk_usage("/dev/shm").free > 3 * size and memory() > 13 * size
        budget = stage_budget(size) if not (again or small or roomy) else 0
        passing = not again and not small and (budget > 0 or roomy)
        parts, odd = prepare(files, out, prep, held if passing else None, threads, python, budget)
    else:
        passing = False
        parts = leave_out(files, gone, out + ".prep")
    with open(out + ".plan", "w") as f:
        f.write("\t".join([out] + parts) + "\n")
    size = sum(os.path.getsize(p + ".text") for p in parts)
    events = sum(os.path.getsize(p + ".doff") for p in parts) // 8
    threads = min(threads, max(4, int(2.5 * (size / 1e6) ** 0.5)))  # more would only wait for each other
    need, there = memory_needed(size, events, threads), memory()
    if not events or size >= MOST or need > there:  # build() removes what is there, but not the parts it was given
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
    if tell:
        in_memory = sum(os.stat(p).st_size for p in glob.glob(glob.escape(prep) + "/*") if os.path.islink(p))
        need = max(need, in_memory + PER_BYTE_EARLY * size)
        tell("read", need)
    elif passing and budget:
        release_parts(prep, held, int(0.9 * there - need))
    # On short events per-worker lists compete with the event tables. Limit the team
    # after preparation, only where the estimated table cost exceeds the text cost.
    if 350 * events > size:
        threads = min(threads, max(64, int(1.25 * (size / 1e6) ** 0.5)))
    small = size < LARGE
    # One text in memory that all builders read until text.bin is there; those of the parts go as it is made
    pieces = "" if small else held.text(size)
    ONE = dict(ILOGS_TEXT=pieces) if pieces else {}
    TEXT = dict(ILOGS_TEXT_ONLY="1", **ONE)  # for the builders that open the segment before its text index is there

    LISTS = dict(ILOGS_LISTS=held.list("filter"))  # that ilogs_build2 leaves for ilogs_typos

    # Whole-event aliases and optional template edits. Keep the raw path for
    # every builder, publish the archive only at the normal checksum barrier.
    # A directory is at least 8 bytes per event. Keep raw text where
    # even a perfect archive could not fit or there is little headroom.
    extra = 40 * events + min(300 << 20, 2 * size)
    archive = os.getenv("ILOGS_EVENT_ARCHIVE") == "1" and size > 40 + 8 * events and there >= need + extra
    # 1. The text index. ilogs_build2 says "[early]" when the events of the segment can be read, "[index]" when the text
    # index is written, with a stored place for every 1024th byte of the text, and "[rows]" when the event of every row
    # (rows.bin) is, and "[done]" when all its files are: giving back its memory takes seconds more
    marks = {"[early]": "events", "[text]": "text", "[index]": "index", "[rows]": "rows", "[done]": "files"}

    def mark(line):
        if line.split(" ")[0] in marks:
            steps.done[marks[line.split(" ")[0]]].set()
        if tell and line.startswith("[rows]"):  # what is left keeps few CPUs busy, and takes no more memory
            tell("late", min(need, PER_BYTE_LATER * size + PER_EVENT * events))

    def text_index():
        step("index", X + "/ilogs_build2", "cpu", threads, 1024, 1, out + ".plan", 1, ILOGS_TREE="1", **LISTS,
             **ONE, **(dict(ILOGS_TEXT_TAKE="1") if pieces and passing else {}), on_line=mark)  # fmt: skip
        os.remove(out + ".plan")

    steps.after("", "text_index", text_index, says=marks.values())

    # What stands on the longest way through the steps (the text index and what follows from it) goes first; the steps
    # that nothing waits for take the CPUs that it leaves free. Those with much memory are to be done soon: else they
    # would hold it when the text index needs the most
    kept = ["--keep", int(not passing)]
    LAST, LATER = (dict(low=0), dict(low=0)) if small else (dict(low=19), dict(low=5))

    # 2. What reads only the events (text, metadata), meanwhile. Those that hold much memory while they read the text do
    # so one after the other, whatever each of them takes: a builder that has read it goes on with much less
    def reader(needs, name, *a, **env):
        """a step whose builder says "[read]" when it needs the text no more: this is the step NAME_read"""
        read = name + "_read"
        on_line = lambda x: x.startswith("[read]") and steps.done[read].set()
        steps.after(needs, name, lambda: step(name, *a, **env, on_line=on_line), says=[read])

    reader("events", "anchors", X + "/ilogs_anchor", out, threads, 26, 22, **LATER, **TEXT)

    after("events", "metadata", X + "/ilogs_ztext", out, 5, 1024, 0 if small else 64, threads, "meta", **TEXT)
    fields = (sys.executable, "fields", out, "--procs", threads, *kept)
    steps.after("metadata", "fields", lambda: python("fields", *fields, **ONE))
    # the pattern of every event, for audits
    after("fields text", "patterns", X + "/ilogs_patterns", out, threads, **LAST)
    reader("anchors", "words", X + "/ilogs_words", out, threads, **LATER, WD_MEAN=repr(mean),
           WD_RANKS=str(int(several)), **TEXT)  # fmt: skip
    # the events of the shapes of words
    # Read shapes from the published text. No prepared part needs to stay for this reader.
    reader("words text metadata", "shapes", X + "/ilogs_shapes", out, threads, **LATER, **TEXT)
    after("shapes text", "pieces", X + "/ilogs_grams", out, threads, **LATER, **TEXT)

    def score():
        try:
            python("scores", os.environ.get("ILOGS_PYTHON", sys.executable), "scores", out, "--classifiers",
                   ",".join(scores), "--procs", threads, "--nice", LAST["low"], *kept,
                   ILOGS_BUILD=BIN, **TEXT)  # fmt: skip
        except (RuntimeError, OSError) as e:
            if steps.failed:
                raise
            why = str(e).strip().splitlines()[-1][:200]
            warnings.warn(f"the added events have no classifier scores: {why}")
            return
        steps.done["fields"].wait()
        if steps.failed:
            return
        # the 3 bytes of those with the highest scores
        step("best", X + "/ilogs_grams", out, threads, "best", **LAST, **TEXT)
        step("peaks", X + "/ilogs_peaks", out, threads, **LAST, **TEXT)  # the best events per value of a field

    if scores:
        steps.after("text", "scores", score)
    if archive:
        after("text", "archive", X + "/ilogs_ztext", out, 1, 1024, 0, min(threads, 16), "archive", **LAST, **TEXT)

    def publish_events():
        # All readers of text.bin have finished. This directory remains
        # unfinished until the checksums cover both final files.
        for name in ("doff", "moff"):
            packed = out + "/" + name + ".packed"
            if os.path.isfile(packed):
                os.replace(packed, out + "/" + name + ".bin")
        if os.path.isfile(out + "/meta.run"):
            forget(out + "/moff.bin")
        for name in ("cols", "scores"):
            base = os.path.join(out, name)
            if os.path.isfile(base + ".cstage"):
                os.replace(base + ".cstage", base + ".zcol")
                os.unlink(base + ".bin")
        if not archive:
            return
        raw = out + "/text.bin"
        if os.path.getsize(out + "/packed.ev") + os.path.getsize(out + "/packed.eix") >= os.path.getsize(raw):
            os.unlink(out + "/packed.ev")
            os.unlink(out + "/packed.eix")
        else:
            os.replace(out + "/packed.ev", out + "/text.ev")
            os.replace(out + "/packed.eix", out + "/text.eix")
            os.unlink(raw)

    if several:  # what its text and fields have: which segments a search can skip
        # The router needs the text, fields and scores. Once suffix sorting is done it can
        # use spare cores while row IDs are being written.
        needs = "text fields" + ("" if small else " index") + (" scores" if scores else "")
        after(needs, "route", X + "/ilogs_route", out, threads, **LAST, **TEXT)

    if again and prep_new:  # a merge reads them; nobody writes them any more
        check = (X + "/ilogs_check", "write", prep, min(threads, 8))
        after("text fields" + (" scores" if scores else ""), "sums of parts", *check)

    # 3. What reads the text index or the events of the rows
    if not small:  # 270 MB whatever the size of the segment; saves the first steps of a search
        after("index", "tables", X + "/ilogs_qtab", out, threads)
    else:
        steps.after("index", "tables", lambda: None)
    # The shelf needs row IDs, raw offsets and columns. Overlap it with
    # the independent index writers only when memory allows it.
    early = not small and need + 96 * events + 4e9 <= 0.9 * there
    waits = "tables rows fields metadata text" if early else "tables files"
    after(
        waits + (" scores" if scores else ""),
        "open",
        X + "/ilogs_open",
        out,
        threads,
        "early" if early else "pack-offsets",
    )
    if not small:
        after("tables rows", "typos", X + "/ilogs_typos", out, threads, **LISTS)  # what search with typos needs

    def parts_read():
        # fields.py starts cols.bin once it has read them all
        while not (os.path.exists(out + "/cols.bin.tmp") or os.path.exists(out + "/cols.bin")):
            if steps.failed or steps.done["fields"].is_set():
                return
            time.sleep(0.1)
        shutil.rmtree(prep)
        held.forget_texts()

    steps.after("text", "text in its file", held.forget_pieces)
    if passing:
        steps.after("text anchors_read words_read metadata", "parts read", parts_read)

    def forget(f):
        if os.path.exists(f):
            os.remove(f)

    stage_sums = last and not small
    if stage_sums:
        # The text builder signals [done] after the final file write. Its process can
        # take several seconds to free memory. Use that time to compute checksums but
        # keep the directory unfinished until every writer exits successfully.
        ready = [event for name, event in steps.done.items() if name != "text_index"]

        def stage():
            for event in ready:
                event.wait()
            if not steps.failed:
                publish_events()
                os.remove(out + "/parts.txt")
                step("sums", X + "/ilogs_check", "stage", out, min(8, threads))

        steps.after("", "stage checksums", stage)

    built, unwritten = threading.Event(), []
    early = threading.Thread(target=write_early, args=([out, out + ".prep"], built, unwritten), daemon=True)
    early.start()
    try:
        steps.wait()
    finally:
        built.set()
        if passing:
            shutil.rmtree(prep, ignore_errors=True)
        forget(out + ".plan")
    early.join()
    if unwritten:
        raise unwritten[0]
    if stage_sums:
        if not os.path.isfile(out + "/unfinished"):
            raise RuntimeError(f"{out}: missing unfinished segment marker")
        os.replace(out + "/sums.bin.tmp", out + "/sums.bin")
        sync_folder(out)
        sync_folder(os.path.dirname(os.path.abspath(out)))
        os.remove(out + "/unfinished")
        sync_folder(out)
    else:
        publish_events()
        os.remove(out + "/parts.txt")
        if last:
            t = time.time()
            finish([out], threads)
            took["sums"] = round(time.time() - t, 2)
    took["all"] = round(time.time() - t0, 2)
    if odd[0]:
        took["not_json"] = odd
        print(not_json(*odd), file=sys.stderr)
    return parts, took


if __name__ == "__main__":
    print(build(sys.argv[2:], sys.argv[1]))
