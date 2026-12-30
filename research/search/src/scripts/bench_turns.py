"""Repeatable speed of the query types of the ilogs search index, for one build or for two in turns (README.md). Runs on the node, through bench2.sh.
A controller (no index) drives one worker process per build. Work is a chunk: about 75 queries of one type in one column (newest 10 on 1 thread, count on 16 threads, ..). Before each chunk the
CPU caches are emptied, so no column profits from the one before it; the order of columns and queries is new in each of the REPS rounds; with two builds each chunk runs in both, one right after the other.
No query text is written anywhere: times, plans, numbers of events and hashes of the answers only"""
import argparse, collections, ctypes, gc, hashlib, json, os, random, re, resource, statistics, subprocess, sys, threading, time
T = time.perf_counter
CORE = {"new1": ("k", 10, 1), "new16": ("k", 10, 16), "count1": ("count", 0, 1), "count16": ("count", 0, 16), "tools1": ("tools", 0, 1), "tools16": ("tools", 0, 16)}
MORE = {"k100_1": ("k", 100, 1), "k100_16": ("k", 100, 16), "k1000_1": ("k", 1000, 1), "k1000_16": ("k", 1000, 16), "search1": ("search", 10, 1), "search16": ("search", 10, 16)}
COLS = {**CORE, **MORE}; RANKED = ("ranking by 3 words", "events like one event")
NAME = {"new1": "newest 10, 1 thread", "new16": "newest 10, 16 threads", "count1": "count, 1 thread", "count16": "count, 16 threads", "tools1": "per tool, 1 thread", "tools16": "per tool, 16 threads", "k100_1": "newest 100, 1 thread", "k100_16": "newest 100, 16 threads",
        "k1000_1": "newest 1000, 1 thread", "k1000_16": "newest 1000, 16 threads", "search1": "search(), 1 thread", "search16": "search(), 16 threads"}
HERE = os.path.dirname(os.path.abspath(__file__)); TYPES = "/data20/chandan.singh/fast-search/exp/r5/base/search/scripts/bench_types.py"  # the query types come from here, for every build


def has(kind, col, q):
    """is this column measured for this type"""
    what = COLS[col][0]
    if kind in RANKED: return what in ("k", "search")
    return not (what in ("count", "tools") and "rank" in q or what == "tools" and kind not in ("text", "regular expression", "filter only, tool = Bash"))


# ---------------------------------------------------------------------------------------------------------------- worker: one build, one index
def types(Search, scripts, index, queries, n):
    """the queries of bench_types.py, by running its own lines up to the first measurement: {type: [query]}"""
    src = open(TYPES).read().split("\n"); cut = next(i for i, x in enumerate(src) if x.startswith('if os.environ.get("ONLY")')); g = {"__file__": os.path.join(scripts, "bench_types.py"), "__name__": "types"}; old = sys.argv
    sys.argv = ["", index, queries, "", str(n)]; exec("\n".join(src[:cut]), g); li = next(i for i, x in enumerate(src) if x.startswith("long = ")); exec("\n".join(src[li:next(i for i in range(li, len(src)) if src[i].startswith("]") or i == li and src[i].rstrip().endswith("]")) + 1]), g); sys.argv = old; K = g["K"]
    K[RANKED[0]], K[RANKED[1]] = [dict(words=q.split()) for q in g["long"]], [dict(like=d) for d in g["some"]]; return g["S"], K


def populate():
    """maps every page of the index files into this process (no copy: all processes share the page cache)"""
    libc = ctypes.CDLL(None, use_errno=True); libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]; todo = []; bad = []
    for x in open("/proc/self/maps"):
        f = x.split(None, 5)
        if len(f) < 6 or f[1] != "r--s" or not f[5].startswith("/"): continue  # shared and read only: only the index is mapped so (its files may be links to other places)
        a, b = (int(y, 16) for y in f[0].split("-")); todo += [(y, min(b, y + (1 << 28)) - y) for y in range(a, b, 1 << 28)]
    def go():
        while True:
            try: a, n = todo.pop()
            except IndexError: return
            if libc.madvise(a, n, 22): bad.append(os.strerror(ctypes.get_errno()))  # MADV_POPULATE_READ
    t = [threading.Thread(target=go) for _ in range(16)]; [x.start() for x in t]; [x.join() for x in t]
    if bad: print("populate:", collections.Counter(bad), file=sys.stderr)


class Flush:
    """empties the L2 of every core that is ours and the L3: each core reads its own part of 320 MB"""
    def __init__(self):
        import numpy as np
        self.cpus = sorted(os.sched_getaffinity(0)); self.a = np.ones(320 << 17, dtype=np.int64); self.go = [threading.Semaphore(0) for _ in self.cpus]; self.done = threading.Semaphore(0); self.at = np.random.default_rng(1).integers(0, len(self.a), 20000)
        for i in range(len(self.cpus)): threading.Thread(target=self.work, args=(i,), daemon=True).start()
    def work(self, i):
        os.sched_setaffinity(0, {self.cpus[i]}); part = self.a[len(self.a) // len(self.cpus) * i:][:len(self.a) // len(self.cpus)]
        while True: self.go[i].acquire(); part.sum(); self.done.release()
    def __call__(self): [x.release() for x in self.go]; [self.done.acquire() for _ in self.go]
    def gauge(self):
        """the state of the node: ns of a read from a random place in memory, ns of a step of a plain loop"""
        t = T(); self.a[self.at].sum(); t1 = T(); sum(range(20000)); return (t1 - t) / 20000 * 1e9, (T() - t1) / 20000 * 1e9


def digest(a, texts=False):
    h = hashlib.blake2b(digest_size=8)
    if "hits" in a: h.update(repr([(x["id"], x.get("score"), hashlib.blake2b(x["text"].encode("utf-8", "replace")).digest()) for x in a["hits"]]).encode())
    else: h.update(repr((list(a["top"]), list(a.get("scores", ())), sorted(a["groups"].items(), key=repr) if "groups" in a else None)).encode())
    return h.hexdigest()


def worker(o):
    out = os.fdopen(os.dup(1), "w"); os.dup2(2, 1); say = lambda x: (out.write(json.dumps(x) + "\n"), out.flush()); t0 = T()  # what the engine prints goes to stderr
    d = os.path.join(o.dir, "search"); os.environ["ILOGS_BUILD"] = o.build; sys.path.insert(0, d); import search as mod
    cls = mod.Search; mod.Search = lambda index: cls(index, ram=o.ram); S, K = types(mod.Search, os.path.join(d, "scripts"), o.index, o.queries, o.n)
    if not o.ram: populate()
    info = {"load_s": round(T() - t0, 1), "types": {k: {"n": len(v), "digest": hashlib.blake2b(repr(v).encode(), digest_size=6).hexdigest(), "cols": [c for c in COLS if v and has(k, c, v[0])]} for k, v in K.items()}}
    flush = Flush(); gc.collect(); gc.freeze(); gc.disable(); say(info)
    def one(kind, col, q):
        what, k, th = COLS[col]
        if "words" in q:
            if what == "search": return lambda: {"hits": S._hits(S.rank_raw(q["words"], threads=th))}
            return lambda: S.rank_raw(q["words"], limit=k, threads=th)
        if "like" in q: return (lambda: S.like(q["like"], threads=th)) if what == "search" else (lambda: S.like_raw(q["like"], limit=k, threads=th))
        if what == "search": kw = {"typed": False, **q, "threads": th}; return lambda: S.search(**kw)
        kw = {**q, "threads": th, **{"k": {} if k == 10 else {"limit": k}, "count": {"limit": 0, "count": True}, "tools": {"limit": 0, "by": "tool"}}[what]}; return lambda: S.raw(**kw)
    ru = lambda: resource.getrusage(resource.RUSAGE_SELF)
    for line in sys.stdin:
        c = json.loads(line); R = []; qs = K[c["type"]]; gc.collect(); time.sleep(0.006)  # the helpers of the last chunk are asleep (they spin for 5 ms)
        g = flush.gauge(); flush()
        other = [i for i in range(len(qs)) if i not in set(c["ids"])] or c["ids"]
        try: one(c["type"], c["col"], qs[random.choice(other)])()  # not timed: brings the code itself back into the caches
        except Exception: pass
        for i in c["ids"]:
            if c["gap"]: time.sleep(c["gap"] / 1e3)
            f = one(c["type"], c["col"], qs[i]); r0 = ru(); t = T()
            try: a = f(); t = T() - t
            except Exception as e: R.append([i, None, type(e).__name__]); continue  # not its message, which could hold the query
            r1 = ru(); R.append([i, t, a.get("plan", ""), a["events"] if COLS[c["col"]][0] == "count" else -1, digest(a), r1.ru_minflt - r0.ru_minflt, r1.ru_majflt - r0.ru_majflt, r1.ru_nvcsw - r0.ru_nvcsw, r1.ru_nivcsw - r0.ru_nivcsw, round((r1.ru_utime + r1.ru_stime - r0.ru_utime - r0.ru_stime) * 1e6), int(a.get("regex_gave_up") or 0)]); del a
        say([g, R])


# ---------------------------------------------------------------------------------------------------------------- controller
class Build:
    def __init__(self, o, d, build, env, index):
        self.name = os.path.basename(os.path.abspath(d)) + ("" if build == "build" else "/" + build) + (" " + env if env else ""); e = {**os.environ, **dict(x.split("=", 1) for x in env.split())}; e.pop("ONLY", None)
        a = [sys.executable, os.path.abspath(__file__), "--worker", "--dir", os.path.abspath(d), "--build", build, "--index", index, "--queries", o.queries, "--n", str(o.n)] + (["--ram"] if o.ram else [])
        self.p = subprocess.Popen(["numactl", "--interleave=all"] + a, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=e); self.res = {}; self.gauge = {}
    def read(self):
        x = self.p.stdout.readline()
        if not x: sys.exit(f"the worker of {self.name} ended (exit {self.p.wait()})")
        return json.loads(x)
    def run(self, c): self.p.stdin.write(json.dumps(c) + "\n"); self.p.stdin.flush(); return self.read()


def pick(types_, want):
    if not want: return list(types_)
    w = [x.strip() for x in want.split(";")]; o = [k for k in types_ if any(k == x[1:] if x[:1] == "=" else x in k for x in w)]
    return o or sys.exit("no such type; there are: " + "; ".join(types_))


class Kind:
    """one query type: rounds of all its columns and queries, in chunks"""
    def __init__(self, o, builds, r, name, ty):
        self.o, self.builds, self.r, self.name, self.n = o, builds, r, name, ty["n"]; self.cols = [c for c in o.cols if c in ty["cols"]]; self.rep, self.used, self.late, self.gauge = 0, 0, False, [[] for _ in builds]; self.more = []; self.cost = collections.Counter()
        for b in builds: b.res[name] = [{} for _ in range(self.n)]
    def round(self, cols):
        work = []; o, r = self.o, self.r; t0 = T()
        for c in cols: ids = list(range(self.n)); r.shuffle(ids); work += [(c, ids[i:i + 75]) for i in range(0, self.n, 75)]
        r.shuffle(work)
        for c, ids in work:
            t1 = T(); self.late = self.used + t1 - t0 > o.limit * len(self.builds)
            if self.late: return
            for j in (0, 1)[:len(self.builds)] if r.random() < .5 else range(len(self.builds))[::-1]:
                g, rows = self.builds[j].run({"type": self.name, "col": c, "ids": ids, "gap": o.gap}); self.gauge[j].append(g)
                for i, t, *x in rows:
                    q = self.builds[j].res[self.name][i]
                    if t is None: q["error"] = x[0]; continue
                    plan, ev, dig, *use = x; q.setdefault("all_" + c, []).append(round(t, 8)); q["plan_" + c] = plan; q.setdefault("use_" + c, []).append(use)
                    if q.setdefault("ans_" + c, [ev, dig]) != [ev, dig]: q["changing"] = c
            self.cost[c] += T() - t1
        self.used += T() - t0
    def sweep(self):
        """a round of all columns, and two more of the quick ones, whose small times need more repeats"""
        self.round(self.cols); self.rep += 1
        if self.rep == 1: self.more = [c for c in self.cols if self.cost[c] < 1.5 * len(self.builds)]
        for _ in range(2):
            if self.more and not self.late: self.round(self.more)
    def report(self):
        for j, b in enumerate(self.builds):
            R = b.res[self.name]; b.gauge[self.name] = g = [round(statistics.median(x[i] for x in self.gauge[j]), 2) for i in (0, 1)]
            for q in R:
                for c in self.cols:
                    if "all_" + c in q: v = q["all_" + c]; q[c] = min(v); q["med_" + c] = statistics.median(v)
            show(self.name, R, self.cols, (b.name if len(self.builds) > 1 else "") + f"  repeats {self.rep}" + (f" ({3 * self.rep}: {'all' if self.more == self.cols else ', '.join(self.more)})" if self.more else "") + f"  node: memory {g[0]:.0f} ns, loop {g[1]:.1f} ns")
            if self.late: print(f"  time limit of {self.o.limit:.0f} s: at least {min(len(q.get('all_' + c, ())) for q in R for c in self.cols)} repeats of {self.o.reps}")
        if len(self.builds) == 2: versus(self.name, *(b.res[self.name] for b in self.builds), self.cols)
        print(end="", flush=True)


def measure(o, builds):
    """the rounds of a type are spread over the whole run, so that a busy minute of the node does not hit all repeats of it"""
    info = [b.read() for b in builds]; r = random.Random(o.seed); kinds = []
    print("; ".join(f"{b.name}: index ready in {x['load_s']} s" for b, x in zip(builds, info)), flush=True)
    for k in pick(info[0]["types"], o.types):
        ty = info[0]["types"][k]
        if any(x["types"].get(k) != ty for x in info): print("not the same queries in both:", k)
        else: kinds.append(Kind(o, builds, r, k, ty))
    kinds = [k for k in kinds if k.cols]
    for sweep in range(o.reps):
        for k in kinds:
            if k.late: continue
            k.sweep()
            if k.late or sweep == o.reps - 1: k.report()
    return info


at = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan")
ms = lambda v: "%.3f / %.2f / %.2f / %.1f" % tuple(1e3 * at(v, p) for p in (.5, .9, .99, 1))


def single(R, c):
    """p99 of a run that times each query once: middle, lowest and highest of the rounds"""
    m = min((len(q["all_" + c]) for q in R if "all_" + c in q), default=0); v = sorted(at([q["all_" + c][i] for q in R if "all_" + c in q], .99) for i in range(m)); return (v[len(v) // 2], v[0], v[-1]) if v else (float("nan"),) * 3


def show(kind, R, cols, name=""):
    err = collections.Counter(q["error"] for q in R if "error" in q); two = [q for q in R if "changing" in q]; ab = wrong(R)
    print(f"\n{kind}  {name}  n {len(R)}" + (f"  errors {dict(err)}" if err else "") + (f"  ANSWERS CHANGE BETWEEN REPEATS: {len(two)}" if two else "") + (f"  ANSWERS DIFFER BY THREADS: {ab}" if ab else ""))
    print(f"  {'ms':24s} {'median / p90 / p99 / slowest':>34s} {'same, median of repeats':>34s}  p99 timed once (lowest, highest)  {'faults':>7s} {'waits':>6s} {'forced':>6s} {'cores':>5s} {'jolts':>6s}")
    for c in cols:
        g = [q for q in R if c in q]
        if not g: continue
        u = [x for q in g for x in q["use_" + c]]; t = sum(sum(q["all_" + c]) for q in g); s = single(g, c); m = len(u)
        print(f"  {NAME[c]:24s} {ms([q[c] for q in g]):>34s} {ms([q['med_' + c] for q in g]):>34s}  {s[0] * 1e3:10.2f} ({s[1] * 1e3:.2f}, {s[2] * 1e3:.2f}){'':10s} {sum(x[0] + x[1] for x in u) / m:7.1f} {sum(x[2] for x in u) / m:6.2f} {sum(x[3] for x in u) / m:6.2f} {sum(x[4] for x in u) / 1e6 / t:5.1f} {100 * sum(y > q[c] + 1e-3 for q in g for y in q['all_' + c]) / m:5.1f}%")


def wrong(R):
    """queries whose answer is not the same on 1 and 16 threads"""
    return sum(any(q.get("ans_" + a) != q.get("ans_" + b) for a, b in (("new1", "new16"), ("count1", "count16"), ("tools1", "tools16"), ("k100_1", "k100_16"), ("k1000_1", "k1000_16"), ("search1", "search16")) if "ans_" + a in q and "ans_" + b in q) for q in R)


def versus(kind, A, B, cols):
    """B against A, by the minimum of each query. A query is faster or slower when all its times in one build are below all those in the other, by 10% or more and by 2 us"""
    for c in cols:
        z = [(a, b) for a, b in zip(A, B) if c in a and c in b]
        if not z: continue
        u, v = [a[c] for a, b in z], [b[c] for a, b in z]; sure = lambda a, b: max(a["all_" + c]) < min(b["all_" + c]) and b[c] > 1.1 * a[c] and b[c] - a[c] > 2e-6
        k = max(1, len(z) // 33); top = lambda w: sum(sorted(w)[-k:]) / k * 1e3; bad = sum(a["ans_" + c] != b["ans_" + c] for a, b in z); worst = sorted((x for x in z if sure(*x)), key=lambda x: x[0][c] - x[1][c])[:3]
        print(f"  B / A, {NAME[c]:24s} median {at(v, .5) / at(u, .5):5.2f}  p90 {at(v, .9) / at(u, .9):5.2f}  p99 {at(v, .99) / at(u, .99):5.2f}  slowest 3% {top(u):8.3f} -> {top(v):8.3f} ms  sum {sum(u) * 1e3:7.1f} -> {sum(v) * 1e3:7.1f} ms  faster {sum(sure(b, a) for a, b in z):3d} slower {sum(sure(a, b) for a, b in z):3d}"
              + (f"  DIFFERENT ANSWERS: {bad}" if bad else "  answers equal") + ("  worst: " + "; ".join(f"{a[c] * 1e3:.2f} > {b[c] * 1e3:.2f} {a['plan_' + c]} > {b['plan_' + c]}" for a, b in worst) if worst else ""))


def main():
    p = argparse.ArgumentParser(); a = p.add_argument
    a("--dir", default=os.environ.get("X", ".")); a("--build", default="build"); a("--env", default="", help='"NAME=1 OTHER=2" for the first build'); a("--b", help="directory of a second build, measured in turns with the first"); a("--build-b"); a("--env-b", default="")
    a("--types", default="", help="parts of names, separated by ;  =NAME: exactly this one"); a("--cols", default="core", help="core, more, all or names: " + " ".join(COLS)); a("--n", type=int, default=300); a("--reps", type=int, default=5); a("--limit", type=float, default=120, help="seconds per type"); a("--gap", type=float, default=0, help="ms of rest before each query")
    a("--seed", type=int, default=None); a("--ram", action="store_true", help="copy the index into the process (220 GB) as Search does by default, not shared with the page cache"); a("--index"); a("--index-b", help="other index files for the second build"); a("--queries", default=os.environ.get("G")); a("--out"); a("--saved", nargs=2, help="compare two results that were saved with --out"); a("--worker", action="store_true"); o = p.parse_args()
    if o.worker: return worker(o)
    if o.saved:
        x, y = [json.load(open(f)) for f in o.saved]
        for k in y:
            if k in x and k != "_info":
                if len(x[k]) != len(y[k]): print("\n" + k + ": not the same number of queries"); continue
                print("\n" + k + "  node, memory and loop ns: " + " -> ".join(str(z["_info"][0].get("node_ns", {}).get(k)) for z in (x, y))); versus(k, x[k], y[k], [c for c in COLS if any(c in q for q in y[k])])
        return
    o.cols = list({"core": CORE, "more": MORE, "all": COLS}.get(o.cols) or o.cols.replace(",", " ").split()); o.seed = o.seed if o.seed is not None else time.time_ns() % 10 ** 6
    builds = [Build(o, o.dir, o.build, o.env, o.index)] + ([Build(o, o.b or o.dir, o.build_b or o.build, o.env_b, o.index_b or o.index)] if o.b or o.build_b or o.env_b or o.index_b else []); t = T(); info = measure(o, builds)
    for i, b in enumerate(builds):
        if o.out: f = o.out if len(builds) == 1 else re.sub(r"(\.json)?$", f"_{'ab'[i]}.json", o.out, count=1); json.dump({**b.res, "_info": [{"build": b.name, "node": os.uname().nodename.split(".")[0], "reps": o.reps, "n": o.n, "ram": o.ram, "gap": o.gap, "seed": o.seed, "cpus": len(os.sched_getaffinity(0)), "node_ns": b.gauge, "types": info[i]["types"]}]}, open(f, "w")); print("saved", f)
        b.p.stdin.close(); b.p.wait()
    print(f"{T() - t:.0f} s with loading")


if __name__ == "__main__": main()
