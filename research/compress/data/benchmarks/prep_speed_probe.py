"""Zip prep speed probe (prep-speed work on ilogs-gpu-v19.6, 2026-12-12), CPU only.

For SET (first MB MiB) it runs v19.6's zip prep through gb_archive.compress_archive(prep_only=True) with band_probe's stub
coder (no GPU) and prints the stage times; with PROFILE=fields|post|all it also runs cProfile over that part. With
CHECK=path it pickles a digest of the prep state (texts after fields, side streams, residual events, copy list, vocabulary
record, pair record) to path, or compares against an existing digest: same digest = same archive bytes up to the GPU coding.
Run (16 cores as a slurm job): taskset -c 0-15 .venv/bin/python data/benchmarks/prep_speed_probe.py SET MB"""
import cProfile, hashlib, json, os, pickle, pstats, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
os.environ.setdefault("BAND_VERSION", "ilogs-gpu-v19.6")
import band_probe as BP  # noqa: E402  (reads SET MB from argv)
from ilogs.archive import gb as gb_archive
from ilogs.archive import fields as gb_fields  # noqa: E402


def digest(S):
    h = hashlib.sha256()
    for k in ("fside", "mb", "prec", "cb"):
        h.update(bytes(S[k]))
    for k in ("counts", "offs", "copies"):
        h.update(np.ascontiguousarray(S[k]).tobytes())
    for r in S["res"]:
        h.update(np.asarray(r, dtype=np.int64).tobytes())
    for m in S["mk"] or []:
        h.update(np.asarray(m, dtype=np.int64).tobytes())
    h.update(repr(S["flags"]).encode())
    return h.hexdigest()[:16]


def main():
    c = BP.stub()
    texts = [d.decode("utf-8", "replace") for d in BP.GH.docs(BP.gset, int(BP.MB * (1 << 20)))]
    kw = {k: v for k, v in BP.AR.items() if k in ("vmask_min_tokens", "vmask_max_frac", "vpack", "pairs", "fields", "m_far", "m_near", "marker", "vmask")}
    prof = os.environ.get("PROFILE")
    if prof == "fields":
        from ilogs.archive import hoist as H
        ht = [H.hoist(x, c.hoist)[0] for x in texts]
        pr = cProfile.Profile(); t = time.time(); pr.enable()
        gb_fields.extract(ht, tuple(kw["fields"]))
        pr.disable(); print("fields", round(time.time() - t, 2))
        pstats.Stats(pr).sort_stats("cumulative").print_stats(30)
        return
    pr = cProfile.Profile() if prof else None
    t = time.time()
    if pr:
        pr.enable()
    S = gb_archive.compress_archive(c, texts, prep_only=True, **kw)
    if pr:
        pr.disable()
    wall = time.time() - t
    st = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in S["st"].items() if k.endswith("_s")}
    r = dict(set=BP.gset, mb=BP.MB, bytes=sum(S["in_bytes"]), wall_s=round(wall, 2), digest=digest(S), **st)
    print(json.dumps(r), flush=True)
    chk = os.environ.get("CHECK")
    if chk:
        if Path(chk).exists():
            ref = json.loads(Path(chk).read_text())
            print("CHECK", "same" if ref["digest"] == r["digest"] else "DIFFERENT", ref["digest"], r["digest"])
        else:
            Path(chk).write_text(json.dumps(r))
    if pr:
        pstats.Stats(pr).sort_stats("tottime").print_stats(35)


if __name__ == "__main__":
    main()
