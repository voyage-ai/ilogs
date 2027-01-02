"""Many segments on one machine: builds those of a list that are not there yet, as many at a time as there are cores and
memory for.

  python ilogs_search/builders/segments.py LIST OUT [--scores A,B] [--mean BYTES]

LIST: a line per segment, "NAME FILE.." (jsonl files, also .jsonl.zst and .jsonl.gz, * allowed); every machine gets a
list of its own. OUT/NAME is the finished segment (add.py), OUT/NAME.json the seconds of its steps and the CPU seconds of
all of them ("cpu"). OUT should be a local disk: the builders read again what they have written.
Every socket builds one segment, as its builds share caches and memory: two at a time on each took longer than one after
the other. The next one begins when the one before is at its last steps, which leave cores idle: it reads its logs, says
what memory it needs (memory_needed in add.py), and goes on when there is room for it.
A segment gets its name last, once it is on the disk, so the same command goes on after a stop with what is missing.
All else that a build writes is removed when its segment is finished, when it fails, when this program is stopped,
and (after a kill) when it starts again on the same machine. A build that fails is tried once more; the others go on."""

import argparse, contextlib, fcntl, glob, json, os, shutil, signal, subprocess, sys, threading, time

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
from add import LOGS, WITH_PARENT, memory, not_json, unpacked_size

SPARE = 0.06  # of the memory: for the system and its copies of files
# What add.py says that a build needs is an estimate: peaks were up to 10% above it. Builds side by side get this much more
MARGIN = 1.15

ONE = """import json, resource, sys
sys.path.insert(0, sys.argv[1])
from add import build
out, threads, mean, scores, files = json.loads(sys.argv[2])
def tell(*what):
    print(*what, flush=True)
    if what[0] == "read" and not sys.stdin.readline():
        sys.exit("segments.py is gone")
took = build(files, out, threads, mean, scores, several=True, tell=tell)[1]
used = resource.getrusage(resource.RUSAGE_CHILDREN)
took["cpu"] = round(used.ru_utime + used.ru_stime)
json.dump(took, open(out + ".json", "w"))"""


def sockets():
    """(number of the memory node, its CPUs that this process may use) of every socket"""
    mine, all = os.sched_getaffinity(0), []
    for d in sorted(glob.glob("/sys/devices/system/node/node[0-9]*")):
        cpus = set()
        for x in open(d + "/cpulist").read().strip().split(","):
            if x:
                a, _, b = x.partition("-")
                cpus |= set(range(int(a), int(b or a) + 1))
        if cpus & mine:
            all.append((int(d.rsplit("node", 1)[1]), sorted(cpus & mine)))
    return all or [(None, sorted(mine))]


def room():
    """bytes of memory for the builds: what is free now, up to the limit of this process"""
    free = memory()
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                free = min(free, int(line.split()[1]) * 1024)
    return free * (1 - SPARE)


def reading(files):
    """bytes of memory that it takes to read these logs, about: what is made of them is in memory until the build goes on"""
    return 1.1 * sum(map(unpacked_size, files)) + 2e9


def remove(part):
    """What the build of the segment `part` (a path that ends with .part) left"""
    for f in glob.glob(glob.escape(part) + "*"):
        if os.path.isdir(f):
            shutil.rmtree(f)
        elif os.path.exists(f):
            os.remove(f)


def forget(paths):
    """The system keeps what was read and written in memory until others need it, and then they wait while it looks for
    what it can give up. Nothing reads these files again soon"""
    for f in paths:
        with contextlib.suppress(OSError):
            fd = os.open(f, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)


def end(p):
    """Kills a build with all processes that it started, and waits for them: one that still ends could write a file
    after remove()"""
    try:
        while True:
            os.killpg(p.pid, signal.SIGKILL)
            p.poll()
            time.sleep(0.05)
    except ProcessLookupError:
        pass


class Build:
    """One segment, by a process of its own that is bound to its cores and ends with this one"""

    def __init__(self, queue, name, files, tries, place):
        self.queue, self.name, self.files, self.tries, self.place = queue, name, files, tries, place
        node, cpus = queue.places[place]
        # reading: its logs; read: it waits for memory and for its place; building; late: the last steps
        self.state, self.holds, self.need, self.began = "reading", queue.reading(files), 0, time.time()
        self.part = queue.path(name) + ".part"
        bound = ["numactl", f"--physcpubind={','.join(map(str, cpus))}"]
        bound += [] if node is None else [f"--preferred={node}"]  # the other socket's memory only when its own is full
        what = json.dumps([self.part, len(cpus), queue.mean, queue.scores, files])
        self.p = subprocess.Popen(
            (bound if shutil.which("numactl") else []) + WITH_PARENT + [sys.executable, "-c", ONE, H, what],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)  # fmt: skip
        self.errors = []
        self.listen = threading.Thread(target=lambda: self.errors.extend(self.p.stderr))
        self.listen.start()
        self.thread = threading.Thread(target=self.work)
        self.thread.start()

    def go(self):
        self.state, self.holds = "building", self.need
        try:
            self.p.stdin.write("go\n")
            self.p.stdin.flush()
        except OSError:  # it has ended
            pass

    def work(self):
        for line in self.p.stdout:
            what, *more = line.split()
            if what in ("read", "late"):
                if what == "read":
                    forget(f for f in self.files if f.endswith(LOGS))
                with self.queue.change:
                    self.state, self.need = what, MARGIN * float(more[0])
                    if what == "late":
                        self.holds = self.need
                    self.queue.change.notify()
        self.p.wait()
        end(self.p)
        self.listen.join()
        self.queue.ended(self)


class Queue:
    def __init__(self, segments, out, scores=(), mean=0):
        self.out, self.scores, self.mean = os.path.realpath(out), list(scores), mean
        self.places, self.room = sockets(), room()
        self.todo, self.failed, self.live, self.stopped = [], [], [], False
        self.change = threading.Condition()
        self.sizes = {}
        for name, files in segments:
            remove(self.path(name) + ".part")
            if not os.path.exists(self.path(name)):
                self.todo.append((name, files, 1))

    def path(self, name):
        return f"{self.out}/{name}"

    def say(self, *a):
        print(time.strftime("%F %T"), *a, flush=True)

    def reading(self, files):
        if files[0] not in self.sizes:
            try:
                self.sizes[files[0]] = reading(files)
            except Exception:  # its build will say what is wrong with them
                self.sizes[files[0]] = 0
        return self.sizes[files[0]]

    def step(self):
        """Starts what can start now. What fits is the sum of what all hold; but one build goes on in any case"""
        for b in [b for b in self.live if b.state == "read"]:
            others = [x for x in self.live if x is not b]
            if any(x.place == b.place and x.state == "building" for x in others):
                continue
            alone = not any(x.state in ("building", "late") for x in others)
            if alone or sum(x.holds for x in others) + b.need <= self.room:
                b.go()
                self.say(f"{b.name}: goes on after {time.time() - b.began:.0f} s, {b.need / 1e9:.0f} GB of memory")
        for place in range(len(self.places)):
            if self.todo and all(x.state == "late" for x in self.live if x.place == place):
                name, files, tries = self.todo[0]
                if self.live and sum(x.holds for x in self.live) + self.reading(files) > self.room:
                    return
                self.todo.pop(0)
                self.live.append(Build(self, name, files, tries, place))

    def ended(self, b):
        """A build has ended, with its segment or without it"""
        ok = b.p.returncode == 0 and not self.stopped
        if ok:
            try:
                os.replace(b.part + ".json", self.path(b.name) + ".json")
                os.rename(b.part, self.path(b.name))
            except OSError as e:
                ok, b.errors = False, [str(e)]
        remove(b.part)
        if ok:
            forget(glob.glob(glob.escape(self.path(b.name)) + "/*"))
        with self.change:
            if ok:
                self.say(f"{b.name}: finished in {time.time() - b.began:.0f} s on socket {b.place}")
            elif not self.stopped:
                why = "".join(b.errors).strip().split("\n")[-1][-500:]
                self.say(f"{b.name}: failed{', once more later' if b.tries else ''}: {why}")
                self.todo.append((b.name, b.files, 0)) if b.tries else self.failed.append(b.name)
            self.live.remove(b)
            self.change.notify()

    def run(self):
        """Returns, or raises, only when no thread writes or removes anything any more"""
        try:
            with self.change:
                while True:
                    self.step()
                    if not self.live and not self.todo:
                        return
                    self.change.wait()
        except BaseException:
            with self.change:
                self.stopped = True
                for b in self.live:
                    end(b.p)
                while self.live:
                    self.change.wait()
            raise


def main():
    a = argparse.ArgumentParser()
    a.add_argument("list")
    a.add_argument("out")
    a.add_argument("--scores", default="")
    a.add_argument("--mean", type=float, default=0)
    a = a.parse_args()
    segments = []
    for line in open(a.list):
        if line.strip():
            name, *files = line.split()
            if not files or "/" in name or ".part" in name or name.startswith("."):
                raise SystemExit("not a segment: " + line.strip())
            segments.append((name, [f for x in files for f in sorted(glob.glob(x)) or [x]]))
    os.makedirs(a.out, exist_ok=True)
    lock = open(a.out + "/.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # a second one here would remove what the first one builds

    def stopped(*_):
        raise SystemExit("stopped")

    signal.signal(signal.SIGTERM, stopped)  # as Slurm does before it kills
    q = Queue(segments, a.out, [x for x in a.scores.split(",") if x], a.mean)
    q.say(f"{len(q.todo)} of {len(segments)} segments to build, {len(q.places)} at a time, in {q.room / 1e9:.0f} GB")
    try:
        q.run()
    finally:
        for name, _ in segments:
            remove(q.path(name) + ".part")
    q.say(f"{len(segments) - len(q.failed)} of {len(segments)} segments are there")
    odd = []
    for name, _ in segments:
        if os.path.exists(q.path(name) + ".json"):
            with open(q.path(name) + ".json") as f:
                odd.append(json.load(f).get("not_json", (0,)))
    if odd := [x for x in odd if x[0]]:
        q.say(not_json(sum(x[0] for x in odd), *odd[0][1:]))
    sys.exit(bool(q.failed))


if __name__ == "__main__":
    main()
