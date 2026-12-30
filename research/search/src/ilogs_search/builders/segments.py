"""Many segments on one machine: builds those of a list that are not there yet, on every socket one after the other.

  python ilogs_search/builders/segments.py LIST OUT [--scores A,B] [--mean BYTES]

LIST: a line per segment, "NAME FILE.." (jsonl files, * allowed); every machine gets a list of its own. OUT/NAME is the
finished segment (add.py), OUT/NAME.json the seconds of its steps and the CPU seconds of all of them ("cpu").
A build has the CPUs and the memory of one socket (350 GB for 50 GB of text): with both sockets it is only a little
faster, as its threads then wait for each other and for the memory of the other socket.
A segment gets its name last, once it is on the disk, so the same command goes on after a stop with what is missing.
All else that a build writes is removed when its segment is finished, when it fails, when this program is stopped,
and (after a kill) when it starts again on the same machine. A build that fails is tried once more; the others go on."""

import argparse, fcntl, glob, json, os, queue, shutil, signal, subprocess, sys, threading, time

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
from add import WITH_PARENT, finish, not_json

ONE = """import json, resource, sys
sys.path.insert(0, sys.argv[1])
from add import build
out, threads, mean, scores, files = json.loads(sys.argv[2])
took = build(files, out, threads, mean, scores, several=True, last=False)[1]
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


def remove(part):
    """What the build of the segment `part` (a path that ends with .part) left"""
    for f in glob.glob(glob.escape(part) + "*"):
        if os.path.isdir(f):
            shutil.rmtree(f)
        elif os.path.exists(f):
            os.remove(f)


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


class Queue:
    def __init__(self, segments, out, scores=(), mean=0):
        self.out, self.scores, self.mean = os.path.realpath(out), list(scores), mean
        self.todo, self.failed, self.live, self.stopped = queue.Queue(), [], set(), False
        self.lock = threading.Lock()
        for name, files in segments:
            remove(self.path(name) + ".part")
            if not os.path.exists(self.path(name)):
                self.todo.put((name, files, 1))

    def path(self, name):
        return f"{self.out}/{name}"

    def say(self, *a):
        print(time.strftime("%F %T"), *a, flush=True)

    def build(self, name, files, node, cpus):
        """One segment, by a process of its own that is bound to a socket and ends with this one"""
        part = self.path(name) + ".part"
        bound = ["numactl", f"--physcpubind={','.join(map(str, cpus))}"]
        bound += [] if node is None else [f"--preferred={node}"]  # the other socket's memory only when its own is full
        what = json.dumps([part, len(cpus), self.mean, self.scores, files])
        with self.lock:  # not after stop() has looked at self.live
            if self.stopped:
                return
            p = subprocess.Popen(
                (bound if shutil.which("numactl") else []) + WITH_PARENT + [sys.executable, "-c", ONE, H, what],
                stderr=subprocess.PIPE, text=True, start_new_session=True)  # fmt: skip
            self.live.add(p)
        err = p.communicate()[1]
        end(p)
        self.live.discard(p)
        if p.returncode or self.stopped:
            raise RuntimeError(err.strip().split("\n")[-1][-500:])

    def finish(self, name):
        """To the disk, then the name"""
        part = self.path(name) + ".part"
        try:
            shutil.rmtree(part + ".prep", ignore_errors=True)
            finish([part])
            os.replace(part + ".json", self.path(name) + ".json")
            os.rename(part, self.path(name))
            self.say(f"{name}: finished")
        except (OSError, RuntimeError) as e:  # as a full disk
            self.say(f"{name}: not written: {e}")
            self.failed.append(name)
        remove(part)

    def work(self, node, cpus):
        """The builds of one socket, one after the other; each is written to the disk while the next one is built"""
        last = None
        while not self.stopped:
            try:
                name, files, tries = self.todo.get_nowait()
            except queue.Empty:
                break
            t = time.time()
            try:
                self.build(name, files, node, cpus)
                self.say(f"{name}: built in {time.time() - t:.0f} s on socket {node}")
                if last:
                    last.join()
                last = threading.Thread(target=self.finish, args=(name,))
                last.start()
            except Exception as e:
                remove(self.path(name) + ".part")
                if not self.stopped:
                    self.say(f"{name}: failed{', once more later' if tries else ''}: {e}")
                    self.todo.put((name, files, 0)) if tries else self.failed.append(name)
        if last:
            last.join()

    def stop(self):
        with self.lock:
            self.stopped = True
            live = list(self.live)
        for p in live:
            end(p)

    def run(self):
        """Returns, or raises, only when no thread writes or removes anything any more. The threads say so themselves:
        a join() that a signal interrupts can take a thread for finished that is not (Python 3.11)"""
        ends = []

        def work(ended, *x):
            try:
                self.work(*x)
            finally:
                ended.set()

        try:
            for x in sockets():
                ended = threading.Event()
                ends.append((ended, threading.Thread(target=work, args=(ended, *x))))
                ends[-1][1].start()
            for ended, _ in ends:
                ended.wait()
        except BaseException:
            self.stop()
            for ended, t in ends:
                if t.ident is not None:  # it was started
                    ended.wait()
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
    q.say(f"{q.todo.qsize()} of {len(segments)} segments to build")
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
