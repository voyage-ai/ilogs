"""Batch counting throughput (queries / s): N substrings of 5-50 bytes (no bytes < 0x20) sampled from chunk_00_00, counted
with T threads. igm: concurrent.futures threads calling Engine.count (it releases the GIL); fsx: Index.count_many (OpenMP,
early verification) and, as qps_il, Index.count_many_il (16 searches in lockstep per thread with prefetching). Index in RAM (--mode ram) or mmapped and warm (--mode mmap, one untimed pass first).
Writes results/throughput/<engine>_<set>_<mode>.json with queries/s per thread count and the count checksum.
"""
import argparse, json, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "data_root", "data", "fw10bt_jsonl", "chunks", "chunk_00_00.jsonl")


def make_queries(n, seed=0, src=SRC):
    rng = random.Random(seed)
    docs = []
    with open(src, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 20000:
                break
            docs.append(json.loads(line)["text"].encode("utf-8"))
    out = []
    while len(out) < n:
        d = rng.choice(docs)
        L = rng.randint(5, 50)
        if len(d) <= L:
            continue
        s = rng.randrange(len(d) - L)
        q = d[s:s + L]
        if any(c < 32 for c in q):
            continue
        try:
            out.append(q.decode("utf-8"))
        except UnicodeDecodeError:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["igm", "fsx"], required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--mode", choices=["ram", "mmap"], default="ram")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 128])
    ap.add_argument("--tag", default="")
    ap.add_argument("--src", default=SRC, help="jsonl file the queries are cut from")
    a = ap.parse_args()
    qs = make_queries(a.n, src=a.src)
    if a.engine == "igm":
        sys.path.insert(0, "/data20/chandan.singh/fast-search/src/infini-gram-mini/engine/src")
        import cpp_engine
        e = cpp_engine.Engine([a.index], a.mode == "ram", False)

        def run(T):
            if T == 1:
                return [e.count(q).count for q in qs]
            with ThreadPoolExecutor(T) as ex:
                return [r.count for r in ex.map(e.count, qs, chunksize=16)]
    else:
        sys.path.insert(0, os.path.join(HERE, "..", "fsx", os.environ.get("FSX_BUILD", "build")))
        import fsx
        e = fsx.Index(a.index, a.mode == "ram")
        bq = [q.encode() for q in qs]

        def run(T):
            return e.count_many(bq, T)

        def run_il(T):  # interleaved: 16 searches in lockstep per thread with prefetching (fsx >= v2)
            return e.count_many_il(bq, T, 16)
    if a.mode == "mmap":
        run(max(a.threads))
    res = {"engine": a.engine + a.tag, "set": a.set, "mode": a.mode, "n": len(qs), "host": os.uname().nodename,
           "date": time.strftime("%Y-%m-%d %H:%M"), "qps": {}}
    for T in a.threads:
        t = time.perf_counter()
        c = run(T)
        dt = time.perf_counter() - t
        res["qps"][T] = len(qs) / dt
        res["checksum"] = sum(c)
        print(a.engine, a.set, a.mode, "threads", T, f"{len(qs) / dt:.0f} q/s", "sum", sum(c), flush=True)
        if a.engine == "fsx" and hasattr(e, "count_many_il"):
            t = time.perf_counter()
            c2 = run_il(T)
            dt = time.perf_counter() - t
            assert c2 == c
            res.setdefault("qps_il", {})[T] = len(qs) / dt
            print("  interleaved", f"{len(qs) / dt:.0f} q/s", flush=True)
    os.makedirs(os.path.join(HERE, "..", "results", "throughput"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "..", "results", "throughput", f"{a.engine}{a.tag}_{a.set}_{a.mode}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
