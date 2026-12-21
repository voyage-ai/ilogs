"""Same-job A/B of engine changes switched by environment variables: the int-v3 engine (EngineCoder with v13's coder
settings; model and int file from argv or the v14 probe) zips and unzips one benchmark part; prints and appends one JSON
line per run to data/benchmarks/results/v17_engine/ab.jsonl with the tag, slots, times, container sha and round trip.
Run: TAG=x [ENV=..] .venv/bin/python data/benchmarks/engine_ab_env.py PART SIZE SEG [REPEATS]"""
import hashlib, json, os, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
if os.environ.get("AB_CODE"):  # a frozen copy of the ilogs package (slurm_scripts/v17_ab.sh), so edits during a job cannot leak in
    sys.path.insert(0, os.environ["AB_CODE"])
    import ilogs  # noqa: E402,F401  (bind the frozen copy before long_bench puts the repo first on sys.path)
    assert ilogs.__file__.startswith(os.environ["AB_CODE"]), ilogs.__file__
from long_bench import inputs  # noqa: E402
from ilogs_research.minify import minify_exact  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

part, sz, seg = sys.argv[1], sys.argv[2], int(sys.argv[3])
rep = int(sys.argv[4]) if len(sys.argv) > 4 else 1
MODEL = os.environ.get("AB_MODEL", "/data20/chandan.singh/runs/lp03_ft/v14_p1_v12")
INT = os.environ.get("AB_INT", "/data20/chandan.singh/models/ilogs-int-v3-probe/model.safetensors")
if part.startswith("gb:"):  # gb:<set>:<MB>: sessions of a 1 GB probe set (data/benchmarks/gb_header_probe.py); speed only
    import gb_header_probe as G
    _, gset, mb = part.split(":")
    x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(float(mb) * (1 << 20)))]
else:
    x = [minify_exact(t)[0].decode() for t in inputs(part, sz).values()]
c = EngineCoder(MODEL, **dict(versions.VERSIONS["ilogs-gpu-v13"]["coder"], int_model=INT, segment=seg, **json.loads(os.environ.get("AB_OPTS", "{}"))))
c.decompress_many(c.compress_many(["hello\n" * 50]))
zs, us = [], []
for _ in range(rep):
    torch.cuda.synchronize(); t = time.time(); b = c.compress_many(x); torch.cuda.synchronize(); zs.append(time.time() - t)
    t = time.time(); y = c.decompress_many(b); torch.cuda.synchronize(); us.append(time.time() - t)
r = dict(tag=os.environ.get("TAG", "?"), env={k: v for k, v in os.environ.items() if k.startswith("ILOGS_") or k == "AB_OPTS"}, part=part, size=sz,
         segment=seg, slots=c.slots, zip_s=min(zs), unzip_s=min(us), ratio=sum(map(len, x)) / sum(map(len, b)), roundtrip=y == x,
         sha=hashlib.sha256(b"".join(b)).hexdigest()[:16], mem_gb=torch.cuda.max_memory_allocated() / 1e9,
         job=os.environ.get("SLURM_JOB_ID"))
print(json.dumps(r), flush=True)
out = ROOT / "data/benchmarks/results/v17_engine"; out.mkdir(parents=True, exist_ok=True)
open(out / "ab.jsonl", "a").write(json.dumps(r) + "\n")
