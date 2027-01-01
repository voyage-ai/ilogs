"""build_watch.py CODE CHUNKS OUT THREADS RESULT.json: a build by the code CODE; seconds, CPU seconds and largest memory of every step and of all
(own memory of all its processes + its lists in /dev/shm, each half second), sizes of the files"""

import glob, json, os, resource, sys, threading, time

code, chunks, out, T, res = sys.argv[1:]
os.chdir(code)
sys.path[:0] = ["ilogs_search/builders", "ilogs_search"]  # the second: v13 and older
import add

steps = res[:-5] + ".steps"
open(steps, "w").close()
log = open(res[:-5] + ".log", "w")
add.WITH_PARENT = add.WITH_PARENT + ["/usr/bin/time", "-a", "-o", steps, "-f", "%e %U %S %M %C"]
run0 = add.run


def run(*a, on_line=None, **k):
    name = os.path.basename(str(a[1] if "python" in str(a[0]) else a[0]))

    def line(l):
        log.write("%s %.1f %s" % (name, time.time() - start, l))
        log.flush()
        if on_line:
            on_line(l)

    return run0(*a, on_line=line, **k)


add.run = run
peak, at, stop = 0, 0, False
start = time.time()
trace = []
# The sum of process RSS counts shared mappings more than once and misses
# tmpfs files that are only held open. Also sample the isolated Slurm step.
group = None
job = os.environ.get("SLURM_JOB_ID")
if job:
    with open("/proc/self/cgroup") as groups:
        for line in groups:
            if line.startswith("0::") and f"/job_{job}/" in line:
                group = "/sys/fs/cgroup" + line.strip().split("::")[1] + "/memory.stat"
memory = []


def watch():
    global peak, at
    me = os.getpid()
    while not stop:
        kids = {}
        for p in os.listdir("/proc"):
            if p.isdigit():
                try:
                    kids.setdefault(int(open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[1]), []).append(int(p))
                except OSError:
                    pass
        todo, m = list(kids.get(me, [])), 0
        while todo:
            p = todo.pop()
            todo += kids.get(p, [])
            try:
                for l in open(f"/proc/{p}/status"):
                    if l.startswith(("RssAnon", "RssShmem")):
                        m += int(l.split()[1]) * 1024
            except OSError:
                pass
        tag = "ilogs_da" + os.path.realpath(out).replace("/", "_")
        for f in glob.glob("/dev/shm/" + tag + "*"):
            try:
                m += os.stat(f).st_blocks * 512
            except OSError:
                pass
        if group:
            try:
                with open(group) as info:
                    fields = {k: int(v) for k, v in map(str.split, info)}
                memory.append((fields["anon"], fields["shmem"]))
            except (OSError, KeyError):
                pass
        trace.append((round(time.time() - start, 1), round(m / 1e9, 1)))
        if m > peak:
            peak, at = m, time.time() - start
        time.sleep(0.5)


th = threading.Thread(target=watch)
th.start()
sc = [x.split()[0] for x in open("/data20/chandan.singh/fast-search/data/alog/scores.txt") if x.strip()]
try:
    _, t = add.build(sorted(glob.glob(chunks + "/*.jsonl")), out, int(T), scores=sc, several=True)
finally:
    stop = True
    th.join()
u = resource.getrusage(resource.RUSAGE_CHILDREN)
f = {os.path.basename(p): os.path.getsize(p) for p in glob.glob(out + "/*")}
with open(out + "/doff.bin", "rb") as offsets:
    packed = offsets.read(8) == b"idxoffA1"
    n = int.from_bytes(offsets.read(8), "little") if packed else f["doff.bin"] // 8
# Read the logical text size even if event payloads are shared.
if "text.eix" in f:
    with open(out + "/text.eix", "rb") as directory:
        directory.seek(8)
        text = int.from_bytes(directory.read(8), "little")
        assert int.from_bytes(directory.read(8), "little") == n
        assert int.from_bytes(directory.read(8), "little") == f["text.ev"]
else:
    text = f["text.bin"]
r = dict(
    host=os.uname().nodename,
    threads=int(T),
    seconds=t,
    cpu=round(u.ru_utime + u.ru_stime),
    system=round(u.ru_stime),
    peak_gb=round(peak / 1e9, 1),
    peak_at=round(at),
    step_peak_bytes=max((a + b for a, b in memory), default=None),
    step_shmem_bytes=max((b for a, b in memory), default=None),
    text=text,
    events=n,
    files=f,
    size=sum(f.values()),
    trace=trace[:: max(1, len(trace) // 200)],
)
json.dump(r, open(res, "w"))
print(
    "text %.1f GB events %.1f M | %.0f s, %d CPU-s = %.0f per GB (system %d) | peak %.0f GB = %.2f per GB | index %.2f per byte"
    % (
        r["text"] / 1e9,
        r["events"] / 1e6,
        t["all"],
        r["cpu"],
        r["cpu"] / r["text"] * 1e9,
        r["system"],
        peak / 1e9,
        peak / r["text"],
        r["size"] / r["text"],
    ),
    flush=True,
)
