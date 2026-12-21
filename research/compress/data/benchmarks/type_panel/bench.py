"""DEV type panel, end to end through the public API (plan step 3 of data/benchmarks/results/fable_overfit_critique.md).

    bench.py TYPE [TYPE ...]     # one H100; writes data/benchmarks/results/type_panel/<TYPE>.json per type (skips existing)
    ARMS="ilogs-gpu-v21-cand-s30000 ilogs-gpu-v20.2" CLI_ARMS=0 TP_TAG=_v21 bench.py TYPE ...   # an added arm with a same-job
                                 v20.2 control, into <TYPE>_v21.json
    ARMS="ilogs-gpu-v20.3 ilogs-gpu-v20.2" CLI_ARMS=0 TP_PREFIX=v203_ TP_TWICE=ilogs-gpu-v20.3 bench.py TYPE ...   # v20.3 (type
                                 panel fixes), its archives zipped twice (same sha), into v203_<TYPE>.json

Arms, all in this process on the same node:
  ilogs-gpu-v20.2, ilogs-gpu-v20.2-nomix (n-gram mixture off), ilogs-gpu-v19.10: ilogs.api.compress_file / decompress_file
      (format 2 frames, size tiers, 64 KiB xz choice, UTF-8 patches exactly as shipped; bytes as given). Each coder is loaded
      once by a warm-up call before its files (load_s, includes the self-test); zip_s / unzip_s are wall seconds of one
      compress_file / decompress_file call with the coder loaded (warm), one rep, archive and output on node-local disk.
  xz -9e (-T1) and zstd -19 --long=27: the CLI on the same node, wall seconds, median of 3 for inputs under 4 MiB, else 1.
Per file and arm: input and archive bytes, ratio, zip_s, unzip_s, exact (sha256 of the round trip equal), archive sha prefix.
The model arms of a type run in the order given by ARMS, the files of a type in manifest order.
"""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).absolute().parents[3]  # not resolve(): in a job snapshot ROOT is the snapshot (its ilogs/ is git HEAD's)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RES = ROOT / "data/benchmarks/results/type_panel"
MODEL_ARMS = os.environ.get("ARMS", "ilogs-gpu-v20.2 ilogs-gpu-v20.2-nomix ilogs-gpu-v19.10").split()
CLI = {"xz -9e": (["xz", "-9e", "-T1", "-c"], ["xz", "-d", "-c"]), "zstd -19 --long": (["zstd", "-19", "--long=27", "-c", "-q"],
                                                                                   ["zstd", "-d", "--long=27", "-c", "-q"])}
SCR = Path(os.environ.get("TP_SCRATCH", f"/scratch/{os.environ.get('USER', 'x')}/type_panel_{os.environ.get('SLURM_JOB_ID', os.getpid())}"))


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def cli_arm(name, src, n):
    z, u = CLI[name]
    reps = 3 if n < (4 << 20) else 1
    arc, back = SCR / "cli.arc", SCR / "cli.out"
    zs, us = [], []
    for _ in range(reps):
        t = time.time()
        with open(src, "rb") as i, open(arc, "wb") as o:
            subprocess.run(z, stdin=i, stdout=o, check=True)
        zs.append(time.time() - t)
        t = time.time()
        with open(arc, "rb") as i, open(back, "wb") as o:
            subprocess.run(u, stdin=i, stdout=o, check=True)
        us.append(time.time() - t)
    out = os.path.getsize(arc)
    ok = sha_file(back) == sha_file(src)
    return dict(archive_bytes=out, zip_s=sorted(zs)[len(zs) // 2], unzip_s=sorted(us)[len(us) // 2], reps=reps, exact=ok)


def model_arm(api, coder, src, n):
    arc, back = SCR / "m.ilog", SCR / "m.out"
    for p in (arc, back):
        p.unlink(missing_ok=True)
    t = time.time()
    api.compress_file(src, arc, coder=coder, force=True)
    zs = time.time() - t
    t = time.time()
    try:
        api.decompress_file(arc, back, force=True)
        us = time.time() - t
        ok = sha_file(back) == sha_file(src)
        err = None
    except Exception as e:  # noqa: BLE001  (record a failed round trip instead of stopping the panel)
        us, ok, err = time.time() - t, False, f"{type(e).__name__}: {e}"[:300]
    r = dict(archive_bytes=os.path.getsize(arc), zip_s=zs, unzip_s=us, exact=ok, archive_sha=sha_file(arc)[:16])
    if err:
        r["error"] = err
    cur = getattr(api, "_cur", None)
    if cur is not None and cur[2].get("nmix_probe"):  # v20.3 mixture switch: the probe's decision (zip side)
        r["nmix_probe"] = cur[1].stats.get("nmix_probe")
    if coder in os.environ.get("TP_TWICE", "").split():  # determinism: zip again (untimed), same archive sha
        arc2 = SCR / "m2.ilog"
        api.compress_file(src, arc2, coder=coder, force=True)
        r["same_sha_twice"] = sha_file(arc2)[:16] == r["archive_sha"]
        arc2.unlink(missing_ok=True)
    return r


WARM = {}


def warm_text(n):
    """n bytes of mixed text (log lines, JSON, prose words) from a fixed generator; not a panel file"""
    import random
    r = random.Random(n)
    w = "the of and request user error agent tool result cache disk retry token session value index file path".split()
    out, k = [], 0
    while k < n:
        s = (f"2026-12-12T{r.randrange(24):02d}:{r.randrange(60):02d}:00Z INFO " + " ".join(r.choice(w) for _ in range(12)) +
             f' {{"id": {r.randrange(10**6)}, "ok": true}}\n')
        out.append(s); k += len(s)
    return "".join(out).encode()[:n]


def main():
    import torch
    from ilogs import api
    man = json.loads((RES / "dev_manifest.json").read_text())
    root = Path(man["root"])
    SCR.mkdir(parents=True, exist_ok=True)
    for typ in sys.argv[1:]:
        outp = RES / f"{os.environ.get('TP_PREFIX', '')}{typ}{os.environ.get('TP_TAG', '')}.json"  # TP_TAG: a later arm set (e.g. _v21) in its own files
        if outp.exists():
            print("skip", typ); continue
        fs = [f for f in man["files"] if f["type"] == typ]
        res = dict(type=typ, host=os.uname().nodename, gpu=torch.cuda.get_device_name(), job=os.environ.get("SLURM_JOB_ID"),
                   cpu=open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": "),
                   start=time.strftime("%Y-%m-%d %H:%M:%S %Z"), arms=MODEL_ARMS + (list(CLI) if os.environ.get("CLI_ARMS", "1") == "1" else []), load_s={}, files={})
        for f in fs:
            res["files"][f["file"]] = dict(bytes=f["bytes"], sha256=f["sha256"], source=f["source"], arms={})
        for coder in MODEL_ARMS:
            t = time.time()
            api.decompress(api.compress(b"warm up\n" * 4000, coder=coder))  # loads the coder (and its self-test)
            res["load_s"][coder] = time.time() - t
            if coder not in WARM:  # first use in this process: run every size tier once (2 MB, 6 MB; TP_WARM3=1: also 512 KB, the
                t = time.time()        # <= 1 MiB tier) so no timed file pays JIT
                for n in ((512 << 10,) if os.environ.get("TP_WARM3") == "1" else ()) + (2 << 20, 6 << 20):
                    api.decompress(api.compress(warm_text(n), coder=coder))
                    if api._cur[2].get("nmix_probe"):  # v20.3: the probe may pick either decode path, so warm the plain one too
                        from ilogs.archive import gb as gb_archive
                        api._model_call(coder, lambda c, o: gb_archive.decompress_archive(
                            c, gb_archive.compress_archive(c, [warm_text(n).decode()], **dict(o, nmix=None, nmix_probe=False))))
                WARM[coder] = time.time() - t
                res["jit_warmup_s"] = dict(res.get("jit_warmup_s", {}), **{coder: WARM[coder]})
            print(f"{typ} {coder} loaded in {res['load_s'][coder]:.1f} s", flush=True)
            for f in fs:
                src = root / f["file"]
                r = model_arm(api, coder, src, f["bytes"])
                res["files"][f["file"]]["arms"][coder] = r
                print(f"  {f['file']} {coder}: ratio {f['bytes'] / max(1, r['archive_bytes']):.3f} zip {r['zip_s']:.2f} s "
                      f"unzip {r['unzip_s']:.2f} s exact {r['exact']}", flush=True)
        for name in (CLI if os.environ.get("CLI_ARMS", "1") == "1" else []):
            for f in fs:
                r = cli_arm(name, root / f["file"], f["bytes"])
                res["files"][f["file"]]["arms"][name] = r
            print(f"{typ} {name} done", flush=True)
        res["end"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
        outp.write_text(json.dumps(res, indent=1) + "\n")
    shutil.rmtree(SCR, ignore_errors=True)


if __name__ == "__main__":
    main()
