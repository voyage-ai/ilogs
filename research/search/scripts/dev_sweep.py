"""Dev sweep of fsx query parameters (fsx.set_param) on one index: count latency per query length, each configuration on
its own fresh query set (so lines cached in L3 by one configuration do not flatter the next), every count checked against
the configuration "chunk=0" (the search of report 01). Cold = index mmapped and evicted before every query (bench_query).
  python scripts/dev_sweep.py INDEX --qdir DIR --configs "chunk=0" "chunk=12,chunk_rmax=32" --mode ram --out results/dev/x.json
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fsx", os.environ.get("FSX_BUILD", "build")))
sys.path.insert(0, HERE)
import fsx  # noqa: E402
from bench_query import evict  # noqa: E402

LENS = ["5", "10", "20", "50", "100", "200", "500", "1000"]


def setp(cfg):
    for kv in cfg.split(","):
        k, v = kv.split("=")
        fsx.set_param(k, int(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index")
    ap.add_argument("--qdir", required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--mode", choices=["ram", "cold"], default="ram")
    ap.add_argument("--nq", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=10)
    ap.add_argument("--op", default="count_il", help="count_il or snippets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lens", nargs="+", default=LENS)
    a = ap.parse_args()
    cold = a.mode == "cold"
    t0 = time.time()
    ix = fsx.Index(a.index, not cold)
    print(f"load {time.time() - t0:.1f} s", flush=True)
    files = ix.files() if cold else None
    base = "chunk=0,chunk_rmax=32,chunk_max=8,early_delay=4"
    for k in sorted({kv.split("=")[0] for c in a.configs for kv in c.split(",")}):  # every parameter a config sets is reset
        if k + "=" not in base:  # (older modules do not know the newer parameters, so only those used)
            base += f",{k}=0"
    res = {"index": a.index, "mode": a.mode, "op": a.op, "configs": {}}
    for ci, cfg in enumerate(a.configs):
        qs = json.load(open(os.path.join(a.qdir, f"q{a.seed0 + ci}.json")))
        r, bad = {}, 0
        for L in a.lens:
            ts = []
            for q in qs[L][:a.nq]:
                qb = q.encode()
                setp(base); setp(cfg)
                if cold:
                    evict(files)
                t = time.perf_counter()
                c = ix.count_il(qb) if a.op == "count_il" else ix.snippets(qb, 1, 500)[0]
                ts.append(time.perf_counter() - t)
                setp(base)
                bad += c != ix.count_il(qb)
            r[L] = sum(ts) / len(ts)
        mean = sum(r.values()) / len(r) * 1e3
        res["configs"][cfg] = {"per_len_s": r, "mean_ms": mean, "mismatch": bad, "qset": a.seed0 + ci}
        print(f"{cfg:40s} mean {mean:8.4f} ms  mismatch {bad}  " + " ".join(f"{L}:{r[L] * 1e6:.1f}" for L in a.lens), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
