"""Shared helpers for the LLM-coding baselines run with their authors' code (llmzip_bench.py, adams_bench.py, yan_bench.py).

Sets (one result file per method and set, data/benchmarks/results/<method>/<set>.json, schema as finezip / nacrith):
  enwik8     Table 1's 8 enwik8 slices (long_bench inputs("enwik8", "1m"), ~1 MB each)
  pairlogs   Table 1's 6 PairLogsLong sessions (inputs("pairlogs", "1m"), ~1 MB each)
  t1_loghub  the 14 Loghub systems, 384 KiB each (/data20/chandan.singh/data/loghub/t1, data/loghub/make_sets.py)
Each job writes one record per file to RUNS/<method>/<set>/<file>.json (so several one-GPU jobs can share a set), then
merge() rebuilds the set JSON from all records. Records with mode "exact" were zipped and really unzipped (byte-compare);
records with mode "ratio_only" were only zipped (their ratio is real, their time is not used); per-MB / per-GB times come
from the exact records only, and the summary says how many files they cover.
This module is imported by the benchmark scripts under each baseline's own venv, so it only needs numpy."""
import json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "data/benchmarks/results"
RUNS = Path("/data20/chandan.singh/runs/llm_baselines")
LOGHUB_T1 = Path("/data20/chandan.singh/data/loghub/t1")
SETS = ("enwik8", "pairlogs", "t1_loghub")


def load_set(set_id):
    """{name: bytes} for one set, in sorted name order."""
    if set_id == "t1_loghub":
        return {p.name: p.read_bytes() for p in sorted(LOGHUB_T1.glob("*.log"))}
    sys.path.insert(0, str(ROOT / "data/benchmarks"))
    from long_bench import inputs
    return dict(sorted(inputs(set_id, "1m").items()))


def gpu_name():
    r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"], capture_output=True, text=True)
    return r.stdout.strip()


def git_head(d):
    return subprocess.run(["git", "-C", str(d), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def job_id():
    return os.environ.get("SLURM_JOB_ID", "local")


def rec_dir(method, set_id, tag=""):
    return RUNS / method / (f"{set_id}_{tag}" if tag else set_id)


def done(method, set_id, name, tag="", mode=None):
    f = rec_dir(method, set_id, tag) / f"{name}.json"
    if not f.exists():
        return False
    r = json.loads(f.read_text())
    return mode is None or r.get("mode") == mode or r.get("mode") == "exact"


def record(method, set_id, name, rec, tag=""):
    d = rec_dir(method, set_id, tag)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.rename(d / f"{name}.json")
    print(name, json.dumps(rec), flush=True)


def save_load(method, set_id, load_s, tag=""):
    d = rec_dir(method, set_id, tag)
    d.mkdir(parents=True, exist_ok=True)
    f = d / "_load.json"
    cur = json.loads(f.read_text()) if f.exists() else {}
    cur[job_id()] = load_s
    f.write_text(json.dumps(cur, indent=1))


def merge(method, set_id, meta, tag=""):
    """Rebuild results/<method>/<set>[_<tag>].json from the per-file records; returns the summary dict."""
    import numpy as np
    d = rec_dir(method, set_id, tag)
    names = list(load_set(set_id))
    recs = {n: json.loads((d / f"{n}.json").read_text()) for n in names if (d / f"{n}.json").exists()}
    loads = json.loads((d / "_load.json").read_text()) if (d / "_load.json").exists() else {}
    res = dict(meta, set=set_id, files=recs, load_s_jobs=loads)
    if not recs:
        return res
    fs = list(recs.values())
    ex = [f for f in fs if f.get("mode", "exact") == "exact"]
    res["load_s"] = float(np.median(list(loads.values()))) if loads else 0.0
    res["slurm_job"] = sorted({str(f.get("slurm_job")) for f in fs})
    res["ratio_gm"] = float(np.exp(np.mean([np.log(f["ratio"]) for f in fs])))
    res["ratio_pooled"] = sum(f["bytes"] for f in fs) / sum(f["size"] for f in fs)
    res["n_files"], res["n_files_set"], res["n_exact"] = len(fs), len(names), len(ex)
    res["ratio_from"] = ("all files" if len(fs) == len(names) else
                         f"subset: {len(fs)} of {len(names)} files ({', '.join(sorted(recs))}); the other files were not run")
    if ex:
        nb = sum(f["bytes"] for f in ex)
        res["ratio_gm_exact"] = float(np.exp(np.mean([np.log(f["ratio"]) for f in ex])))
        res["zip_s_per_MB"] = sum(f["zip_s"] for f in ex) / nb * 1e6
        res["unzip_s_per_MB"] = sum(f["unzip_s"] for f in ex) / nb * 1e6
        res["zip_s_per_GB"] = res["load_s"] + sum(f["zip_s"] for f in ex) / nb * 1e9
        res["unzip_s_per_GB"] = res["load_s"] + sum(f["unzip_s"] for f in ex) / nb * 1e9
        res["roundtrip"] = all(f["roundtrip"] for f in ex)
        if all(f.get("tokens") for f in ex):
            res["tok_per_s_zip"] = sum(f["tokens"] for f in ex) / sum(f["zip_s"] for f in ex)
            res["tok_per_s_unzip"] = sum(f["tokens"] for f in ex) / sum(f["unzip_s"] for f in ex)
        res["times_from"] = ("all files, each zipped and unzipped" if len(ex) == len(names) else
                             f"subset: {len(ex)} of {len(names)} files zipped and unzipped exactly "
                             f"({', '.join(sorted(f for f, r in recs.items() if r.get('mode', 'exact') == 'exact'))}); "
                             "per-MB / per-GB times extrapolated from them")
    res["done"] = len(fs) == len(names)
    out = RESULTS / method / (f"{set_id}_{tag}.json" if tag else f"{set_id}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.rename(out)
    print(json.dumps({k: v for k, v in res.items() if k != "files"}, indent=1), flush=True)
    return res


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t


META_KEYS = ("method", "paper", "code", "commit", "model", "config", "hardware", "torch", "tensorflow", "transformers", "jax", "train",
             "subset", "prefix_bytes", "files_per_part", "extrapolation", "note")

if __name__ == "__main__":
    # re-merge an existing set from its records, keeping the stored metadata: python llm_baselines.py <method> <set> [tag]
    m, s, tg = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "")
    old = json.loads((RESULTS / m / (f"{s}_{tg}.json" if tg else f"{s}.json")).read_text())
    merge(m, s, {k: old[k] for k in META_KEYS if k in old}, tg)
