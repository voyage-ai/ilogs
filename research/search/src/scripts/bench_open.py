"""bench_open.py CODE INDEX OUT.json [N]: seconds until an index on a local disk can be searched, N times: with none of its files in memory, and at
once again, with those in memory that the first time read; CPU seconds, and the memory that the program itself holds then. ram = False, a new process each time"""

import glob, json, os, subprocess, sys, time

if sys.argv[1] == "one":
    code, index = sys.argv[2:4]
    sys.path[:0] = [code]
    os.chdir(code)
    from search import Search

    c, t = time.process_time(), time.perf_counter()
    S = Search(index, ram=False)
    t, c = time.perf_counter() - t, time.process_time() - c
    own = [int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("RssAnon")][0] / 1e6
    print(json.dumps(dict(s=t, cpu_s=c, own_gb=own)))
    sys.exit()
code, index, out = sys.argv[1:4]
rows = []
for _ in range(int(sys.argv[4]) if len(sys.argv) > 4 else 5):
    for f in glob.glob(index + "/*"):
        d = os.open(f, os.O_RDONLY)
        os.posix_fadvise(d, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(d)
    one = [sys.executable, os.path.abspath(__file__), "one", code, index]
    rows.append({k: json.loads(subprocess.run(one, capture_output=True, text=True, check=True).stdout) for k in ("cold", "cached")})
json.dump(rows, open(out, "w"), indent=1)
print(", ".join(f"{k} {sorted(r[k]['s'] for r in rows)[len(rows) // 2]:.2f} s" for k in ("cold", "cached")))
