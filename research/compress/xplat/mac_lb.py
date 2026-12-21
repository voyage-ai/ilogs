"""Mac stand-in for data/benchmarks/llm_baselines.py: the same helpers (load_set, record, done, save_load, merge, gpu_name,
job_id, git_head) and the same result schema, so the Mac baseline runners (mac_<method>_bench.py) stay close copies of the
Linux ones. Inputs: Table 1's 1 MB files under ~/ilogs-xplat/macinputs/lb1m/<part>; results in results/mac_baselines/<method>/,
per-file records in results/mac_baselines/_records/. Only numpy is needed."""
import json, os, platform, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "mac_baselines"
RUNS = RESULTS / "_records"
INP = Path.home() / "ilogs-xplat" / "macinputs" / "lb1m"
SETS = ("enwik8", "pairlogs")
ROOT = HERE.parent


def load_set(set_id):
    """{name: bytes} for one set, in sorted name order (the same 1 MB files as long_bench.inputs(set_id, "1m"))."""
    return {p.name: p.read_bytes() for p in sorted((INP / set_id).iterdir()) if not p.name.startswith(".")}


def gpu_name():
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    return f"{chip} GPU (MPS/Metal), macOS {platform.mac_ver()[0]}"


def git_head(d):
    return subprocess.run(["git", "-C", str(d), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def job_id():
    return os.environ.get("MAC_JOB", "mac")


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


def merge(method, set_id, meta, tag="", decode_path_only=False):
    """llm_baselines.merge, field for field, plus ratio (= ratio_gm), platform and decode_path_only."""
    import numpy as np
    d = rec_dir(method, set_id, tag)
    names = list(load_set(set_id))
    recs = {n: json.loads((d / f"{n}.json").read_text()) for n in names if (d / f"{n}.json").exists()}
    loads = json.loads((d / "_load.json").read_text()) if (d / "_load.json").exists() else {}
    res = dict(meta, set=set_id, files=recs, load_s_jobs=loads, platform="mac", decode_path_only=decode_path_only)
    if not recs:
        return res
    fs = list(recs.values())
    ex = [f for f in fs if f.get("mode", "exact") == "exact"]
    res["load_s"] = float(np.median(list(loads.values()))) if loads else 0.0
    res["ratio_gm"] = res["ratio"] = float(np.exp(np.mean([np.log(f["ratio"]) for f in fs])))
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
                             f"subset: {len(ex)} of {len(names)} files zipped and unzipped exactly; per-MB / per-GB times extrapolated from them")
    res["done"] = len(fs) == len(names)
    out = RESULTS / method / (f"{set_id}_{tag}.json" if tag else f"{set_id}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.rename(out)
    print("MAC_MERGED", method, set_id, json.dumps({k: v for k, v in res.items() if k != "files"})[:600], flush=True)
    return res


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t
