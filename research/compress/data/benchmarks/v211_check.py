"""ilogs-gpu-v21.1 (batched mixture probe) against ilogs-gpu-v21, one H100, one process (probe agent, 2026-12-13).

  api: ilogs.api.compress of DEV files in every API size tier (<= 1 MiB: 2K segments, <= 4 MiB: 8K, larger: the coder's 16K)
       with coder="ilogs-gpu-v21" and coder="ilogs-gpu-v21.1"; the archives must be equal after the 6-byte format-3 header
       (v21 has coder id 8, v21.1 is written by name), and v21.1's must decode. -> results/v15_gb/v211_api_sha.json
  dev: zip time per segment length on large DEV type panel files of different types: one coder per segment (SEGS, default
       1024 2048 4096 8192; v21's coder with that segment), every file zipped as one archive with the version's archive options
       (the size tiers and compact layout off, so the segment is the one given), in balanced order v21, v21.1, v21.1, v21
       (zip wall seconds of one compress_archive call, model load excluded; the first zip of a file can be cold, so compare
       each version's second zip). Both versions' archives must be equal,
       and v21.1's is decoded once (round trip). -> results/v15_gb/v211_dev_seg.json

V211_OUT: another result file name in results/v15_gb (round 2: the encoder child, v211_*_r2.json).
Run: .venv/bin/python data/benchmarks/v211_check.py api|dev
"""
import hashlib, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RES = ROOT / "data/benchmarks/results/v15_gb"
MAN = json.loads((ROOT / "data/benchmarks/results/type_panel/dev_manifest.json").read_text())
DEV = Path(MAN["root"])
A, B = "ilogs-gpu-v21", "ilogs-gpu-v21.1"
# one large DEV file per type (the largest that is not a Table 1 reference set), 2-32 MB
DEV_FILES = os.environ.get("V211_FILES", "short/log_33554433.txt json/gharchive_8m.jsonl repetitive/template_counter.log "
                           "minified/one_line.json csv/ghcn_2026_6m.csv logs/zeek_iscx2017.log binary/b64_random.txt "
                           "code/cpython_c.txt docs/peps.rst chat/oasst2_4m.jsonl multiling/wikinews_ja.txt").split()
# API inputs: one per size tier and type mix (bytes: tier <= 1 MiB, <= 4 MiB, above)
API_FILES = os.environ.get("V211_API", "logs/zeek_iscx2017.log:200000 code/cpython_c.txt:900000 chat/oasst2_4m.jsonl:3000000 "
                           "json/gharchive_8m.jsonl:3900000 csv/ghcn_2026_6m.csv:6291428 docs/peps.rst:4194288").split()


def sha(b):
    return hashlib.sha256(b).hexdigest()[:16]


def api_check():
    from ilogs import api
    rows = []
    coders = os.environ.get("V211_CODERS", f"{A} {B}").split()  # V211_CODERS: one coder (e.g. v21.1 only: shas recorded, no pair)
    if any(v not in api.CODERS for v in coders):  # ilogs 1.0 ships v21.1 and v21-long-window only; others (the v21 control) are research coders
        os.environ["ILOGS_RESEARCH"] = "1"
    for spec in API_FILES:
        f, n = spec.split(":")
        data = (DEV / f).read_bytes()[:int(n)]
        r = dict(file=f, bytes=len(data))
        for v in coders:
            t = time.time(); blob = api.compress(data, coder=v); r[f"zip_s {v}"] = round(time.time() - t, 2)
            r[f"sha {v}"] = sha(blob[6:]) if blob[5] != 255 else sha(blob[6 + 1 + blob[6]:])  # frames only (after the header)
            r[f"header {v}"] = blob[:6 + (1 + blob[6] if blob[5] == 255 else 0)].hex()
            if v == coders[-1]:
                t = time.time(); r["roundtrip"] = api.decompress(blob) == data; r["unzip_s"] = round(time.time() - t, 2)
        r["same"] = len({r[f"sha {v}"] for v in coders}) == 1
        print(json.dumps(r), flush=True)
        rows.append(r)
    (RES / os.environ.get("V211_OUT", "v211_api_sha.json")).write_text(json.dumps(dict(job=os.environ.get("SLURM_JOB_ID"), rows=rows), indent=1))
    return all(r["same"] and r["roundtrip"] for r in rows)


def dev_check():
    import torch
    from ilogs.archive import gb as gb_archive
    from ilogs.engine.coder import EngineCoder
    from ilogs_research.versions import VERSIONS
    from ilogs.api import API_OPTS
    va, vb = VERSIONS[A], VERSIONS[B]
    assert va["model"] == vb["model"] and va["coder"] == vb["coder"]
    opts = {}
    for v in (A, B):
        o = {k: x for k, x in VERSIONS[v]["archive"].items() if k not in API_OPTS and k not in ("fmt", "compact_max_bytes", "size_tiers")}
        opts[v] = o
    texts = {f: (DEV / f).read_bytes().decode("utf-8", "replace") for f in DEV_FILES}
    out = RES / os.environ.get("V211_OUT", "v211_dev_seg.json")
    res = json.loads(out.read_text()) if out.exists() else dict(rows=[])
    res.setdefault("jobs", []).append(os.environ.get("SLURM_JOB_ID"))
    done = {(r["file"], r["segment"]) for r in res["rows"]}
    for seg in [int(s) for s in os.environ.get("SEGS", "1024 2048 4096 8192").split()]:
        c = EngineCoder(va["model"], **dict(va["coder"], segment=seg))
        c.decompress_many(c.compress_many(["hello\n" * 50]))
        gb_archive.compress_archive(c, [texts[DEV_FILES[-1]][:200000]], **opts[B])  # warm the archive path's kernels
        for f in DEV_FILES:
            if (f, seg) in done:
                continue
            r = dict(file=f, type=f.split("/")[0], segment=seg, bytes=len(texts[f].encode()), zip_s={A: [], B: []}, sha={}, probe={})
            for v in (A, B, B, A):
                torch.cuda.synchronize(); t = time.time()
                a = gb_archive.compress_archive(c, [texts[f]], **opts[v]); torch.cuda.synchronize()
                r["zip_s"][v].append(round(time.time() - t, 3))
                s = sha(a)
                assert r["sha"].setdefault(v, s) == s, f"{v} not deterministic on {f}"
                r["probe"][v] = c.stats.get("nmix_probe") if seg > opts[v].get("nmix_skip_seg", 0) else None
                r["gpu_s " + v] = round(c.stats.get("zip_gpu_s", 0.0), 3)
                if v == B and "roundtrip" not in r:
                    r["ratio"] = r["bytes"] / len(a)
                    t = time.time(); (y,) = gb_archive.decompress_archive(c, a); r["unzip_s"] = round(time.time() - t, 2)
                    r["roundtrip"] = y == texts[f]
            r["same"] = r["sha"][A] == r["sha"][B]
            print(json.dumps(r), flush=True)
            res["rows"].append(r)
            out.write_text(json.dumps(res, indent=1))
        del c
        import gc
        gc.collect(); torch.cuda.empty_cache()  # (the shell runs one segment per process: a second coder may not fit)
    return all(r["same"] and r["roundtrip"] for r in res["rows"])


if __name__ == "__main__":
    ok = {"api": api_check, "dev": dev_check}[sys.argv[1]]()
    print("V211", sys.argv[1], "OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)
