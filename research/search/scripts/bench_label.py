"""Filtered search on an index split by a document label (fsx_build.py --split_key): per query, wall time of
  all    = count_il(q)                      (every shard, the unfiltered count)
  sel    = count_label(q, LABELS)           (only the shards of the selected labels, e.g. FineWeb-Edu int_score >= 4)
  bylab  = count_by_label(q)                (every shard, counts per label in one pass)
in ram and cold modes (as bench_query.py), on the queries of results/queries_<set>.json. Also records the counts per label
of a fixed list of probe phrases (n-gram class statistics). Writes results/label/<set><tag>_<mode>.json.
"""
import argparse, json, os, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench_query import evict, timed  # noqa: E402

PROBES = ["photosynthesis", "the mitochondria", "In this lesson, students", "Pythagorean theorem", "click here",
          "buy now", "free shipping", "casino", "celebrity", "Terms of Service", "peer-reviewed", "climate change"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--mode", choices=["ram", "cold"], required=True)
    ap.add_argument("--labels", nargs="+", default=["4", "5"])
    ap.add_argument("--queries", required=True)
    ap.add_argument("--nq", type=int, default=100)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(HERE, "..", "fsx", os.environ.get("FSX_BUILD", "build_dev5")))
    import fsx
    ix = fsx.Index(a.index, a.mode == "ram")
    cold = a.mode == "cold"
    files = ix.files()
    labs = ix.labels
    sel_bytes = sum(ix.shard_n(i) for i, l in enumerate(labs) if l in a.labels)
    qs = json.load(open(a.queries))
    out = {"set": a.set, "tag": a.tag, "mode": a.mode, "labels": a.labels, "shards": len(labs),
           "shards_sel": sum(l in a.labels for l in labs), "n": ix.n, "n_sel": sel_bytes, "time": {}, "agree": True}
    for L, ql in qs.items():
        ql = ql[:a.nq]
        if not cold:
            for q in ql:
                ix.count_il(q.encode())
        r = {}
        for name, fn in [("all", lambda q: ix.count_il(q)), ("sel", lambda q: ix.count_label(q, a.labels)),
                         ("bylab", lambda q: ix.count_by_label(q))]:
            ts, res = [], []
            for q in ql:
                t, v = timed(lambda: fn(q.encode()), files, cold)
                ts.append(t); res.append(v)
            r[name] = {"mean": statistics.mean(ts), "median": statistics.median(ts)}
            r[name + "_res"] = res
        for i in range(len(ql)):  # consistency: sel = sum of bylab over the labels; all = sum of bylab
            by = r["bylab_res"][i]
            if r["all_res"][i] != sum(by.values()) or r["sel_res"][i] != sum(by.get(l, 0) for l in a.labels):
                out["agree"] = False
        out["time"][L] = {k: v for k, v in r.items() if not k.endswith("_res")}
        print(L, {k: round(v["mean"] * 1e3, 3) for k, v in out["time"][L].items()}, flush=True)
    out["probes"] = {p: ix.count_by_label(p.encode()) for p in PROBES}
    d = os.path.join(HERE, "..", "results", "label")
    os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, f"{a.set}{a.tag}_{a.mode}.json"), "w"), indent=1)
    print("agree", out["agree"], "shards", out["shards_sel"], "/", out["shards"])


if __name__ == "__main__":
    main()
