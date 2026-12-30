"""bench_cold.py OUT N CODE_OLD INDEX_OLD CODE_NEW INDEX_NEW [KINDS]: the same searches on two indexes on the local disk, each with none of its pages in
memory, in turns (the order alternates). ms, pages read (/proc/self/io), and whether the answers are equal"""

import sys, os, subprocess, json, time

if sys.argv[1] == "work":
    code, idx, n = sys.argv[2], sys.argv[3], int(sys.argv[4])
    sys.path[:0] = [code, os.path.dirname(os.path.abspath(__file__))]
    os.chdir(code)
    import ctypes, glob, gc
    from search import Search
    from bench_cold_kinds import kinds

    S = Search(idx, ram=False)
    import ilogs_search as M

    K = kinds(S, n)
    libc = ctypes.CDLL(None)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    maps = [
        (int(l.split("-")[0], 16), int(l.split("-")[1].split()[0], 16))
        for l in open("/proc/self/maps")
        if idx + "/" in l
    ]
    fds = [os.open(f, os.O_RDONLY) for f in glob.glob(idx + "/*")]

    def drop():
        for a, e in maps:
            libc.madvise(a, e - a, 4)
        for f in fds:
            os.posix_fadvise(f, 0, 0, os.POSIX_FADV_DONTNEED)
        M.forget_pages()

    def read():
        return int([l for l in open("/proc/self/io") if l.startswith("read_bytes")][0].split()[1])

    for q in K["count"][:20] + K["two"][:5]:
        S.raw(**q)
    gc.disable()
    print("ready", flush=True)
    for line in sys.stdin:
        k, i = json.loads(line)
        q = K[k][i]
        drop()
        b = read()
        t = time.perf_counter()
        a = S.raw(**q)
        t = time.perf_counter() - t
        print(json.dumps([t * 1e3, (read() - b) / 4096, a["events"], hash(tuple(a["top"])), a["plan"]]), flush=True)
    sys.exit()
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
out, n = sys.argv[1], int(sys.argv[2])
W = [
    subprocess.Popen(
        [sys.executable, __file__, "work", c, i, str(n)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    for c, i in (sys.argv[3:5], sys.argv[5:7])
]
for w in W:
    while w.stdout.readline().strip() != "ready":
        assert w.poll() is None
kinds = (
    sys.argv[7].split("|")
    if len(sys.argv) > 7
    else [
        "count",
        "newest",
        "newest, tool",
        "newest, error",
        "newest, days",
        "count, tool",
        "newest, session",
        "absent count",
        "two",
        "two count",
        "any",
        "any count",
    ]
)
res = {}
for k in kinds:
    R = [[], []]
    for i in range(n):
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            W[j].stdin.write(json.dumps([k, i]) + "\n")
            W[j].stdin.flush()
            R[j].append(json.loads(W[j].stdout.readline()))
    bad = sum(a[3] != b[3] or (a[2] != b[2] and a[2] >= 0 and b[2] >= 0) for a, b in zip(*R))
    res[k] = R
    f = lambda c: " -> ".join(
        "%.2f/%.2f/%.1f" % (np.median(v), np.mean(v), np.percentile(v, 99)) for v in ([r[c] for r in x] for x in R)
    )
    print("%-16s ms median/mean/p99 %s | pages %s | different answers %d" % (k, f(0), f(1), bad), flush=True)
json.dump(res, open(out, "w"))
