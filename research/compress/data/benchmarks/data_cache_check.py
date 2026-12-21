"""Profile and verify the --data-cache build of research/compress/ilogs_research/finetune/train.py (2026-12-08, "parallelize the data cache jobs").

Rebuilds the cache entry of an earlier run (its OUT/args.json: the same data spec, so the same entry name) into a SCRATCH
directory with --data-cache-only, optionally under cProfile, and compares the new entry with the stored one: sha1 of the
pickle bytes and, field by field, of the unpickled content. Never writes into the stored cache directory.
Writes data/benchmarks/results/data_cache/<tag>.json (wall time, CPUs, top functions by cumulative time, hashes).
Run (CPU): .venv/bin/python data/benchmarks/data_cache_check.py --args-json RUN/args.json --scratch DIR --tag NAME [--profile] [-- extra train args]
"""
import argparse, cProfile, hashlib, io, json, os, pickle, pstats, sys, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "data" / "benchmarks" / "results" / "data_cache"
DATA_ARGS = ["model", "sources", "caps", "T", "B", "seed", "tok_root", "general", "general_share", "cuts", "cap_units",
             "tokonly_sources", "eval_tokens", "eval_only"]


def argv_of(a, out, cache):
    v = ["--out", str(out), "--data-cache", str(cache), "--data-cache-only"]
    for k in DATA_ARGS:
        x = a.get(k)
        f = "--" + k.replace("_", "-")
        if isinstance(x, bool):
            v += [f] if x else []
        elif isinstance(x, list):
            v += [f] + [str(i) for i in x]
        elif x is not None:
            v += [f, str(x)]
    return v


def digest(x):
    """Stable sha1 of a cache field (arrays by bytes and dtype, containers recursively)."""
    h = hashlib.sha1()
    def walk(y):
        if isinstance(y, np.ndarray):
            h.update(str(y.dtype).encode()); h.update(str(y.shape).encode()); h.update(np.ascontiguousarray(y).tobytes())
        elif isinstance(y, dict):
            for k in sorted(y, key=str):
                h.update(repr(k).encode()); walk(y[k])
        elif isinstance(y, (list, tuple)):
            h.update(f"{type(y).__name__}{len(y)}".encode())
            for z in y:
                walk(z)
        else:
            h.update(repr(y).encode())
    walk(x)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--args-json", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--profile", action="store_true")
    a, extra = ap.parse_known_args()
    extra = [x for x in extra if x != "--"]
    run = json.loads(Path(a.args_json).read_text())
    stored_dir = Path(run["data_cache"])
    scratch = Path(a.scratch)
    assert scratch.resolve() != stored_dir.resolve(), "scratch must differ from the stored cache directory"
    scratch.mkdir(parents=True, exist_ok=True)
    sys.argv = ["train"] + argv_of(run, scratch / "out", scratch / "cache") + extra
    from ilogs_research.finetune import train
    t0 = time.time()
    if a.profile:
        pr = cProfile.Profile(); pr.enable()
    train.main()
    wall = time.time() - t0
    top = []
    if a.profile:
        pr.disable()
        s = io.StringIO(); st = pstats.Stats(pr, stream=s)
        for (f, line, fn), (cc, nc, tt, ct, _) in sorted(st.stats.items(), key=lambda kv: -kv[1][3])[:45]:
            top.append(dict(fn=f"{Path(f).name}:{line}:{fn}", calls=nc, tottime=round(tt, 2), cumtime=round(ct, 2)))
    new = sorted((scratch / "cache").glob("*.pkl"), key=os.path.getmtime)[-1]
    old = stored_dir / new.name
    r = dict(tag=a.tag, entry=new.name, wall_s=round(wall, 1), cpus=len(os.sched_getaffinity(0)), extra=extra,
             new_sha1=hashlib.sha1(new.read_bytes()).hexdigest(), stored=str(old) if old.exists() else None)
    if old.exists():
        r["stored_sha1"] = hashlib.sha1(old.read_bytes()).hexdigest()
        r["bytes_identical"] = r["stored_sha1"] == r["new_sha1"]
        A, B = pickle.loads(old.read_bytes()), pickle.loads(new.read_bytes())
        r["fields"] = {k: dict(stored=digest(A.get(k)), new=digest(B.get(k)), same=digest(A.get(k)) == digest(B.get(k)))
                       for k in sorted(set(A) | set(B))}
        r["content_identical"] = all(v["same"] for v in r["fields"].values())
    r["top"] = top
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"{a.tag}.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps({k: v for k, v in r.items() if k not in ("top", "fields")}))
    for t in top[:30]:
        print(t)


if __name__ == "__main__":
    main()
