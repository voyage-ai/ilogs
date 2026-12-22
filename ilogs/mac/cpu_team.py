"""One team per CPU socket: a machine with two (or more) sockets zips / unzips each socket's share of the segments in its own
process, forked for the pass.

Segments are independent (each has its own range-coded stream and starts from the start token alone), so a pass over a list
of segments gives the same integers however the list is split. One team over both sockets pays for every step's rows
crossing the sockets and for barriers over all the cores; two teams share nothing but the split and the join.
Fork, not threads: each worker has its own kernel placement state, OpenMP team and interpreter (the host side of the decode
loop runs in parallel too), and the weights come copy-on-write, then copied to the worker's own socket. libgomp's threads do
not survive a fork, but its pool belongs to the thread that made it: the worker computes on a new thread, so on a new pool.
A worker that fails, dies or never starts only costs time: the parent runs that share itself.
ILOGS_CPU_TEAMS=0: one team, as on one socket; ILOGS_CPU_TEAMS_MIN: tokens from which to split."""
import os
import pickle
import select
import signal
import struct
import sys
import threading
import time
import warnings

import torch

MIN_THREADS = 4                 # per socket
# tokens in a pass from which two teams win, (a, b, least): max(least, a + b cores). Each team streams all the weights every
# step, which few rows do not repay. 1 MB of code = 250 K tokens; Xeon 8468V: zip even at 256 KB on 20 + 20 cores and at
# 1 MB on 44 + 44; unzip (fewer rows a step) even at 380 KB on 20 + 20, but at 64 KB on 44 + 44, where one team's steps
# spend more on traffic between the sockets than on compute (512 KB: -23% with two)
MIN_TOKENS = dict(zip=(0, 2800, 0), unzip=(150_000, -1500, 25_000))
START_S = 60.0                  # a worker that has not finished its first parallel region this long after the fork is given up


def groups(n):
    """[[cpu, ..] per socket] of the n CPUs the kernels' team would use (cpu_kern.pin_cpus), or None: one socket, sockets
    with few or clearly different core counts (20 + 36: no gain), not Linux, placement or teams off"""
    from . import cpu_kern
    if os.environ.get("ILOGS_CPU_TEAMS", "1").strip() == "0" or os.environ.get("ILOGS_CPU_PIN", "1").strip() == "0":
        return None
    from ilogs.procs import can_fork
    cpus = cpu_kern.pin_cpus(n) if sys.platform.startswith("linux") and can_fork() else None
    if not cpus:
        return None
    by = {}
    for c in cpus:
        with open(f"/sys/devices/system/cpu/cpu{c}/topology/physical_package_id") as f:
            by.setdefault(f.read().strip(), []).append(c)
    gs = sorted(by.values(), key=len, reverse=True)
    if len(gs) < 2 or len(gs[-1]) < MIN_THREADS or 4 * len(gs[-1]) < 3 * len(gs[0]):
        return None
    return gs


def split(lens, w):
    """segment indices per group: longest first to the group with the least work per core (w: cores per group)"""
    load, out = [0.0] * len(w), [[] for _ in w]
    for i in sorted(range(len(lens)), key=lambda i: -lens[i]):
        g = min(range(len(w)), key=lambda g: ((load[g] + lens[i]) / w[g], g))
        load[g] += lens[i]; out[g].append(i)
    return [sorted(x) for x in out]


def _enter(e, cpus):
    """this thread and the team it starts: on `cpus`"""
    from . import cpu_kern
    os.sched_setaffinity(0, set(cpus))
    torch.set_num_threads(len(cpus))
    if e._th is not None:
        e._th = len(cpus)
    kern = e._fz.kern
    kern.pinned = None
    cpu_kern.pin(kern, len(cpus))
    kern.kern_numa_set(0, 0)


def _child(e, cpus, fn, k, idx, fd, res):
    try:
        with torch.no_grad():
            _enter(e, cpus)
            os.write(fd, b"S")                              # the team ran a parallel region (kern_pin)
            e.localize(tuple(cpus))
            res.append((True, fn(k, idx)))
    except BaseException as ex:  # noqa: BLE001
        res.append((False, f"{type(ex).__name__}: {ex}"))


def _worker(e, cpus, fn, k, idx, fd, ppid):
    """the forked process: never returns"""
    code = 1
    try:
        try:                                                # die with the parent
            import ctypes
            ctypes.CDLL(None).prctl(1, signal.SIGKILL)
        except (OSError, AttributeError):
            pass
        if os.getppid() == ppid:
            res = []
            t = threading.Thread(target=_child, args=(e, cpus, fn, k, idx, fd, res))
            t.start(); t.join()
            b = pickle.dumps(res[0], protocol=5)
            for part in (struct.pack("<Q", len(b)), b):
                v = memoryview(part)
                while v:
                    v = v[os.write(fd, v[:1 << 20]):]
            code = 0
    finally:
        os._exit(code)


def _read(fd, n):
    out = bytearray()
    while len(out) < n:
        b = os.read(fd, min(1 << 20, n - len(out)))
        if not b:
            raise EOFError("worker ended early")
        out += b
    return bytes(out)


def _result(fd, t0):
    if not select.select([fd], [], [], max(0.0, START_S - (time.time() - t0)))[0]:
        raise TimeoutError("worker did not start")
    if _read(fd, 1) != b"S":
        raise EOFError("bad worker reply")
    ok, r = pickle.loads(_read(fd, struct.unpack("<Q", _read(fd, 8))[0]))
    if not ok:
        raise RuntimeError(r)
    return r


def _on_thread(f):
    """f() on a new thread: its affinity, OpenMP pool and thread count are its own, the caller's stay as they are (a pool
    shrunk to one socket and grown again has unpinned threads sharing cores with pinned ones: 2.4 s lost in the next
    torch ops)"""
    err = []

    def g():
        try:
            f()
        except BaseException as ex:  # noqa: BLE001
            err.append(ex)
    t = threading.Thread(target=g, daemon=True)
    t.start(); t.join()
    if err:
        raise err[0]


def run(e, lens, fn, kind):
    """fn(teams, indices) -> one result per index, over all segments: one process per socket when that applies, else None (the
    caller runs one team). lens: tokens per segment; kind: "zip" or "unzip"."""
    if len(lens) < 2 or not hasattr(e, "warm"):
        return None
    e._threads()
    gs = groups(torch.get_num_threads())
    if gs is None:
        return None
    a, b, least = MIN_TOKENS[kind]
    if sum(lens) < float(os.environ.get("ILOGS_CPU_TEAMS_MIN") or max(least, a + b * sum(map(len, gs)))) or not e.warm():
        return None
    parts = split(lens, [len(g) for g in gs])
    kern = e._fz.kern
    th = e._th
    kids, out = [], [None] * len(lens)

    def own(kids, out):
        with torch.no_grad():
            _enter(e, gs[0])
            e.localize(tuple(gs[0]))
            for i, x in zip(parts[0], fn(len(gs), parts[0])):
                out[i] = x
            for _, r, idx, t0 in kids:
                try:
                    xs = _result(r, t0)
                except (OSError, EOFError, TimeoutError, RuntimeError, pickle.UnpicklingError) as ex:
                    print(f"ilogs: CPU socket worker failed ({type(ex).__name__}: {str(ex)[:200]}); redoing its share", file=sys.stderr)
                    xs = fn(len(gs), idx)
                for i, x in zip(idx, xs):
                    out[i] = x
    try:
        for g, idx in zip(gs[1:], parts[1:]):
            if not idx:
                continue
            r, w = os.pipe()
            ppid, t0 = os.getpid(), time.time()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)     # fork in a process with threads: see above
                pid = os.fork()
            if pid == 0:
                os.close(r)
                _worker(e, g, fn, len(gs), idx, w, ppid)
            os.close(w)
            kids.append([pid, r, idx, t0])
        _on_thread(lambda: own(kids, out))
    finally:
        for pid, r, *_ in kids:
            os.close(r)
            try:
                os.kill(pid, signal.SIGKILL)                # done (or no longer wanted)
            except ProcessLookupError:
                pass
            os.waitpid(pid, 0)
        e._th = th
        kern.pinned = None                                  # the next pass places its own team
    return out
