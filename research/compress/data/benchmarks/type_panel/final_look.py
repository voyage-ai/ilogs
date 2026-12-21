"""FINAL v1 look runner (data/benchmarks/final_ledger.md; protocol in data/benchmarks/results/fable_overfit_critique.md Sec. 3).

    final_look.py run LABEL      # one H100: ARMS (order given), ZIP_ONLY (arms timed for zip only), writes
                                 # data/benchmarks/results/final_v1/<LABEL>.json
    final_look.py xz             # CPU: xz -9e -T1 per type, writes data/benchmarks/results/final_v1/xz.json
Summary (pass / fail per pre-registered criterion): final_summarize.py, written after the runs, reads A.json, B.json, xz.json.

Before any coder runs, every file of data/benchmarks/final_manifest.json is hashed and compared with its manifest sha256; the run
aborts on any difference. Scored files: the manifest's files minus excluded_after_file_audit. Types run in manifest order of first
appearance, the arms of a type in ARMS order, the files of a type in manifest order. Per file and arm the measurement is
type_panel/bench.py's model_arm (ilogs.api.compress_file / decompress_file, warm coder, wall seconds, one rep, node-local disk).
Per the ledger rules only per-type totals are written: bytes, archive bytes, the geometric mean over files (input > 0 bytes) of
the per-file archive-size ratio against each other arm, zip / unzip seconds, exact count, and a digest of the ordered archive
shas (equal digests across the two jobs = every archive zipped twice with the same sha).
"""
import hashlib, json, math, os, shutil, statistics, sys, time
from pathlib import Path

HERE = Path(__file__).absolute().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402  (type panel helpers: sha_file, model_arm, cli_arm, warm_text)

ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MAN = ROOT / "data/benchmarks/final_manifest.json"
OUT = ROOT / "data/benchmarks/results/final_v1"
CAND, REF, DEF = "ilogs-gpu-v21-cand-w53b-v203", "ilogs-gpu-v20.3", "ilogs-gpu-v20.2"
GB = 1e9


def files():
    man = json.loads(MAN.read_text())
    root = Path(man["root"])
    bad = []
    for f in man["files"]:
        p = root / f["file"]
        if not p.exists() or p.stat().st_size != f["bytes"] or bench.sha_file(p) != f["sha256"]:
            bad.append(f["file"])
    if bad:
        sys.exit(f"ABORT: {len(bad)} FINAL file(s) differ from final_manifest.json: {bad}")
    ex = set(man["excluded_after_file_audit"]["files"])
    fs = [f for f in man["files"] if f["file"] not in ex]
    assert len(fs) == man["scored_files"], (len(fs), man["scored_files"])
    print(f"manifest verified: {len(man['files'])} files, sha256 equal; {len(fs)} scored", flush=True)
    return root, fs


def zip_only(api, coder, src):
    arc = bench.SCR / "z.ilog"
    t = time.time()
    api.compress_file(src, arc, coder=coder, force=True)
    r = dict(archive_bytes=os.path.getsize(arc), zip_s=time.time() - t, archive_sha=bench.sha_file(arc)[:16])
    cur = getattr(api, "_cur", None)
    if cur is not None and cur[2].get("nmix_probe"):
        r["nmix_probe"] = cur[1].stats.get("nmix_probe")
    arc.unlink(missing_ok=True)
    return r


def run(label):
    import torch
    from ilogs import api
    arms = os.environ["ARMS"].split()
    zonly = set(os.environ.get("ZIP_ONLY", "").split())
    skip = set(os.environ.get("SKIP", "").split())  # "arm:type" pairs not run (budget), e.g. ilogs-gpu-v20.2:gb_agent
    root, fs = files()
    bench.SCR.mkdir(parents=True, exist_ok=True)
    types = list(dict.fromkeys(f["type"] for f in fs))
    res = dict(label=label, skip=sorted(skip), host=os.uname().nodename, gpu=torch.cuda.get_device_name(), job=os.environ.get("SLURM_JOB_ID"),
               cpu=open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": "), arms=arms, zip_only=sorted(zonly),
               start=time.strftime("%Y-%m-%d %H:%M:%S %Z"), load_s={}, jit_warmup_s={}, types={})
    warm = set()
    for typ in types:
        tf = [f for f in fs if f["type"] == typ]
        per = {}  # arm -> list of per-file results (kept in memory only)
        tarms = [a for a in arms if f"{a}:{typ}" not in skip]
        for coder in tarms:
            t = time.time()
            api.decompress(api.compress(b"warm up\n" * 4000, coder=coder))
            res["load_s"].setdefault(coder, []).append(time.time() - t)
            if coder not in warm:  # first use: every size tier once (512 KB, 2 MB, 6 MB), both decode paths of the probe
                t = time.time()
                for n in (512 << 10, 2 << 20, 6 << 20):
                    api.decompress(api.compress(bench.warm_text(n), coder=coder))
                    if api._cur[2].get("nmix_probe"):
                        from ilogs.archive import gb as gb_archive
                        api._model_call(coder, lambda c, o: gb_archive.decompress_archive(
                            c, gb_archive.compress_archive(c, [bench.warm_text(n).decode()], **{k: v for k, v in dict(o, nmix=None, nmix_probe=False).items() if k not in api.API_OPTS})))  # API-only options (xz_pick) are not gb_archive options
                res["jit_warmup_s"][coder] = time.time() - t
                warm.add(coder)
            per[coder] = []
            t0 = time.time()
            for f in tf:
                src = root / f["file"]
                r = zip_only(api, coder, src) if coder in zonly else bench.model_arm(api, coder, src, f["bytes"])
                per[coder].append(r)
            print(f"{typ} {coder}: {len(tf)} files in {time.time() - t0:.0f} s", flush=True)
        n = sum(f["bytes"] for f in tf)
        T = dict(files=len(tf), bytes=n, arms={}, skipped=[a for a in arms if a not in tarms])
        for coder in tarms:
            P = per[coder]
            a = dict(archive_bytes=sum(r["archive_bytes"] for r in P), zip_s=sum(r["zip_s"] for r in P),
                     sha_digest=hashlib.sha256("".join(r["archive_sha"] for r in P).encode()).hexdigest()[:16])
            if coder not in zonly:
                a.update(unzip_s=sum(r["unzip_s"] for r in P), exact=sum(bool(r["exact"]) for r in P),
                         errors=sum(1 for r in P if "error" in r))
                a["J_min_per_gb"] = (1.2 * a["zip_s"] + a["unzip_s"]) / n * GB / 60
            pr = [r.get("nmix_probe") for r in P if r.get("nmix_probe")]
            if pr:
                a["mix_kept"], a["probed"] = sum(1 for p in pr if p.get("keep")), len(pr)
            a["geo_vs"] = {}
            for o in tarms:
                if o != coder:  # geometric mean over files (input > 0) of ratio(coder) / ratio(o) - 1
                    lg = [math.log(per[o][i]["archive_bytes"] / P[i]["archive_bytes"]) for i, f in enumerate(tf) if f["bytes"] > 0]
                    a["geo_vs"][o] = math.exp(statistics.mean(lg)) - 1
            if DEF in tarms and coder == REF:  # where v20.3 keeps the mixture, is its archive v20.2's size? (count of files)
                kept = [i for i, r in enumerate(P) if (r.get("nmix_probe") or {}).get("keep")]
                a["kept_same_size_as_v202"] = [sum(1 for i in kept if per[DEF][i]["archive_bytes"] == P[i]["archive_bytes"]), len(kept)]
            T["arms"][coder] = a
        res["types"][typ] = T
        res["end"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{label}.json").write_text(json.dumps(res, indent=1) + "\n")  # rewritten after each type
    shutil.rmtree(bench.SCR, ignore_errors=True)


def xz():
    root, fs = files()
    bench.SCR.mkdir(parents=True, exist_ok=True)
    res = dict(host=os.uname().nodename, job=os.environ.get("SLURM_JOB_ID"), start=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
               cpu=open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": "), types={})
    for typ in dict.fromkeys(f["type"] for f in fs):
        tf = [f for f in fs if f["type"] == typ]
        P = [bench.cli_arm("xz -9e", root / f["file"], f["bytes"]) for f in tf]
        res["types"][typ] = dict(files=len(tf), bytes=sum(f["bytes"] for f in tf), archive_bytes=sum(r["archive_bytes"] for r in P),
                                 zip_s=sum(r["zip_s"] for r in P), unzip_s=sum(r["unzip_s"] for r in P), exact=sum(r["exact"] for r in P))
        print(typ, "xz done", flush=True)
    res["end"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "xz.json").write_text(json.dumps(res, indent=1) + "\n")
    shutil.rmtree(bench.SCR, ignore_errors=True)


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2]), "xz": xz}[sys.argv[1]]()
