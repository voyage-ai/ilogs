"""GNU grep and ripgrep (one file at a time) on the expressions where ripgrep over all files and the index disagreed: rx_referee.py LINES QUERIES_GREP"""

import glob, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

fs, env = sorted(glob.glob(sys.argv[1] + "/*")), {**os.environ, "LC_ALL": "C"}
Q = [
    x["q"]
    for x in json.load(open(sys.argv[2]))
    if x["cls"] == "regex" and x["q"].startswith(("CL/cl.h|OpenCL", "def .*inspect|inspect"))
]


def run(cmd, q):
    f = lambda p: int(subprocess.run(cmd + ["--", q, p], capture_output=True, text=True, env=env).stdout or 0)
    return list(ThreadPoolExecutor(100).map(f, fs))


for q in dict.fromkeys(Q):
    g, r = (
        run(["grep", "-c", "-a", "-h", "-E"], q),
        run(["rg", "-c", "-a", "--no-filename", "--no-config", "--no-unicode"], q),
    )
    d = [(os.path.basename(p), a, b) for p, a, b in zip(fs, g, r) if a != b]
    print(
        "REFEREE",
        repr(q[:24]),
        "grep",
        sum(g),
        "ripgrep, one file at a time",
        sum(r),
        "files that differ",
        len(d),
        d[:3],
    )
