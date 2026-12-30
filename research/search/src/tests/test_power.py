"""An index that logs are added to, merged, tabulated and deleted from, while its process is killed (kill -9) at random
times: opened again it has all that was finished, and of the call that was cut off all or nothing. With POWER=1 also as
after a power loss, as far as that can be played without one: of everything that was not brought to the disk (fsync)
by then, a random part is gone: files are cut off, have zeros or old bytes, or their names are missing (power.c).
  SEED=1 POWER=1 python tests/test_power.py LOGS.jsonl WORKDIR [KILLS]"""

import collections, contextlib, glob, json, os, random, shutil, signal, subprocess, sys, time

from common import HERE

sys.path.insert(0, os.path.join(HERE, "..", "ilogs_search", "builders"))
seed, power = int(os.environ.get("SEED", 1)), os.environ.get("POWER") == "1"
logs, work = sys.argv[1], os.path.abspath(sys.argv[2])
kills = int(sys.argv[3]) if len(sys.argv) > 3 else 20
LINES = [x for x in open(logs, "rb").read().splitlines() if 100 < len(x) < 20000][:3000]
OPS = 100000


def step(j):
    """call number j of the index: what, and with which numbers"""
    r = random.Random(seed * 7919 + j)
    x = r.random()
    if x < 0.5:
        n = r.choice([1, 5, 60, 400])
        at = r.randrange(len(LINES) - n)
        return "add", (at, n)
    if x < 0.65:
        return "delete", [r.random() for _ in range(r.choice([1, 3]))]
    if x < 0.85:
        return "merge", (r.choice([0, 0, 2, 3]), r.random() < 0.3)
    return "tabulate", r.random() < 0.3


def texts(j, at, n):
    out = []
    for i, x in enumerate(LINES[at : at + n]):
        d = json.loads(x)
        d["text"] = f"op{j}line{i}x {d['text']}"
        out.append(json.dumps(d))
    return out


def expected(state, j):
    """the state after call j: [[segment, op, line, deleted], ..] of all added events"""
    kind, a = step(j)
    v = [list(x) for x in state]
    if kind == "add":
        v += [[j, j, i, False] for i in range(a[1])]
    elif kind == "delete":
        for x in a if v else []:
            v[int(x * len(v))][3] = True
    elif kind == "merge":
        last, drop = a
        segments = list(dict.fromkeys(x[0] for x in v))[-last:]
        if len(segments) > 1 or (drop and any(x[3] and x[0] in segments for x in v)):
            if drop:
                v = [x for x in v if not (x[3] and x[0] in segments)]
            for x in v:
                if x[0] in segments:
                    x[0] = segments[-1]
    return v


def seen(S, base):
    """the events that a search finds, as (op, line), and the deleted ones among them"""
    out = []
    dead = S.dead
    for d in range(base, S.ix.ndocs()):
        t = S.ix.doc_text(d)[:40].decode("utf-8", "replace")
        op, line = t.split("x ")[0][2:].split("line")
        out.append((int(op), int(line), d in dead))
    return out


def child():
    from search import Search

    say = os.fdopen(int(os.environ["POWER_FD"]), "w")
    j = int(os.environ["POWER_FROM"])
    S = Search(f"{work}/base", threads=4)
    base = S.ix.ndocs() - sum(os.path.getsize(p + ".doff") // 8 for _, x in S.new for p in x)
    while j < OPS:
        kind, a = step(j)
        say.write(f"begin {j}\n")
        say.flush()
        if kind == "add":
            with open(f"{work}/in.jsonl", "w") as f:
                f.write("\n".join(texts(j, *a)) + "\n")
            S.add(f"{work}/in.jsonl", threads=4)
        elif kind == "delete":
            n = S.ix.ndocs() - base
            if n:
                S.delete([base + int(x * n) for x in a])
        elif kind == "merge":
            S.merge(threads=4, last=a[0], drop=a[1])
        else:
            S.tabulate(threads=4, new=a)
        say.write(f"done {j}\n")
        say.flush()
        j += 1


def builders():
    """processes that work for one that was killed"""
    out = []
    for p in glob.glob("/proc/[0-9]*/environ"):
        with contextlib.suppress(OSError), open(p, "rb") as f:
            if f"POWER_WORK={work}\0".encode() in f.read():
                out.append(int(p.split("/")[2]))
    return out


def lose_power(r, new, log):
    """what a power loss may leave of the folder `new`: see above"""
    synced, folders, moved = {}, {}, {}
    for x in open(log).read().splitlines() if os.path.exists(log) else []:
        kind, *x = x.split(" ")
        if len(x) != {"F": 3, "D": 2, "B": 3, "R": 3}.get(kind):
            continue  # none, or cut off by the kill: before a B the rename has not begun, and an R only repeats its B
        if kind == "F":
            synced[x[2]] = int(x[0]), int(x[1])
        elif kind == "D":
            folders[x[1]] = int(x[0])
        elif kind == "R" or not os.path.lexists(x[1]):  # (B: killed after the rename, before it was written down)
            moved[x[2]] = int(x[0])
            if x[1] in synced:
                synced[x[2]] = synced[x[1]]
    n = 0
    for folder, dirs, files in list(os.walk(new, topdown=False)):
        for f in files:
            p = f"{folder}/{f}"
            if f.endswith(".was"):
                continue
            st = os.stat(p)
            if p in moved and moved[p] > folders.get(folder, 0) and r.random() < 0.5:
                if os.path.exists(p + ".was"):
                    os.replace(p + ".was", p)
                else:
                    os.remove(p)
                n += 1
                continue
            if synced.get(p) == (st.st_size, st.st_mtime_ns):
                if p not in moved and st.st_ctime_ns > folders.get(folder, 0) and r.random() < 0.3:
                    os.remove(p)
                    n += 1
                continue
            how = r.choice(["cut", "zeros", "gone", "whole", "empty"])
            n += how != "whole"
            if how == "gone":
                os.remove(p)
            elif how != "whole":
                size = 0 if how == "empty" else r.randrange(st.st_size + 1) // 4096 * 4096
                os.truncate(p, size)
                if how == "zeros":
                    os.truncate(p, st.st_size)
        for d in dirs:
            p = f"{folder}/{d}"
            made = min([os.stat(f"{p}/{f}").st_ctime_ns for f in os.listdir(p)], default=1 << 62)
            if made > folders.get(folder, 0) and r.random() < 0.3:
                shutil.rmtree(p)
                n += 1
    for folder, _, files in os.walk(new):
        for f in files:
            if f.endswith(".was"):
                os.remove(f"{folder}/{f}")
    # What is left is on the disk: the next loss must not take it as not synced, or as a rename that can be undone
    with open(log, "w") as o:
        for folder, _, files in os.walk(new):
            for f in files:
                st = os.stat(f"{folder}/{f}")
                o.write(f"F {st.st_size} {st.st_mtime_ns} {folder}/{f}\n")
            o.write(f"D {time.time_ns()} {folder}\n")
    return n


def main():
    from add import build
    from search import Search

    r = random.Random(seed)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    with open(f"{work}/first.jsonl", "wb") as f:
        f.write(b"\n".join(LINES[:200]) + b"\n")
    build([f"{work}/first.jsonl"], f"{work}/base", 4)
    base = Search(f"{work}/base").ix.ndocs()
    env = {**os.environ, "POWER_WORK": work}
    if power:
        subprocess.run(
            ["gcc", "-shared", "-fPIC", "-O1", "-o", f"{work}/power.so", f"{HERE}/power.c", "-ldl"], check=True
        )
        env |= {"LD_PRELOAD": f"{work}/power.so", "POWER_LOG": f"{work}/power.log"}
    state, j, lost, calls, half, slow = [], 0, 0, 0, {}, 0
    for kill in range(kills):
        a, b = os.pipe()
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), logs, work], pass_fds=[b], start_new_session=True,
                             env={**env, "POWER_FD": str(b), "POWER_FROM": str(j)}, stderr=open(f"{work}/err.txt", "w"))  # fmt: skip
        os.close(b)
        said = b""
        # so long after a call has begun: most of them take 0.1 to 3 s
        end = None
        wait = r.randrange(1, 5)
        os.set_blocking(a, False)
        while p.poll() is None:
            try:
                said += os.read(a, 1 << 16)
            except BlockingIOError:
                pass
            if end is None and said.count(b"begin") >= wait:
                end = time.time() + r.choice([0.01, 0.1, 1, 2, 3]) * r.random()
            if end and time.time() >= end:
                break
            time.sleep(0.0005)
        if p.poll() is not None:
            print(open(f"{work}/err.txt").read()[-2000:])
            raise SystemExit(f"FAIL: the process ended by itself at call {j}, seed {seed}")
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        end = time.time() + 60
        while still := builders():  # they end with it, but on a busy machine not at once, and may finish a file before
            assert time.time() < end, f"seed {seed}, kill {kill}: {still} still run"
            time.sleep(0.01)
        try:
            while x := os.read(a, 1 << 16):
                said += x
        except BlockingIOError:
            pass
        os.close(a)
        begun = None
        for x in said.decode().splitlines():
            what, n = x.split()
            if what == "done":
                state, j, begun, calls = expected(state, int(n)), int(n) + 1, None, calls + 1
            else:
                begun = int(n)
        if power:
            lost += lose_power(r, f"{work}/base.new", f"{work}/power.log")
        S = Search(f"{work}/base")
        # the events, and how many each segment has: a merge that drops nothing changes only that, and the next one
        # then takes other segments
        got = seen(S, base), [sum(os.path.getsize(p + ".doff") // 8 for p in x) for _, x in S.new]
        key = lambda v: (
            [(op, line, dead) for _, op, line, dead in v],
            list(collections.Counter(x[0] for x in v).values()),
        )
        if got != key(state):
            after = expected(state, begun) if begun is not None else None
            if after is None or got != key(after):
                raise SystemExit(f"FAIL: seed {seed}, kill {kill}, call {begun} {step(begun or 0)[0]}: {len(got[0])} events, "
                                 f"{len(state)} before it, {len(after or [])} after it")  # fmt: skip
            state, j = after, begun + 1
        # the searches agree with the texts
        live = [x for x in got[0] if not x[2]]
        for op in {x[0] for x in live[:50] + live[-50:]}:
            assert S.count(f"op{op}line") == sum(x[0] == op for x in live), f"seed {seed}, kill {kill}: count of {op}"
        if begun is not None:
            half[step(begun)[0]] = half.get(step(begun)[0], 0) + 1
        del S
    print(f"seed {seed}: {kills} kills, {calls} calls finished, cut off {half}, "
          f"{len(state)} events at the end" + (f", {lost} files or names lost with the power" if power else ""))  # fmt: skip


if __name__ == "__main__":
    child() if "POWER_FD" in os.environ else main()
