"""The int-v3 engine end to end before the v14 heal: v13 against the provisional ilogs-int-v3 probe model (v12 remapped to the
pruned vocabulary p1, static norm8 / A8 steps, int8 q, int8 head; no heal, so its ratio is not v14's) with v13's coder
settings, in one job: zip / unzip seconds, ratio, exact round trip. Writes data/benchmarks/results/v14_int/probe_<part>_<seg>.json."""
import hashlib, json, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from long_bench import inputs  # noqa: E402
from ilogs_research.minify import minify_exact  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

part, sz, seg = sys.argv[1], sys.argv[2], int(sys.argv[3])
PROBE = dict(model="/data20/chandan.singh/runs/lp03_ft/v14_p1_v12", int_model="/data20/chandan.singh/models/ilogs-int-v3-probe/model.safetensors")
raw = list(inputs(part, sz).values())
x = [minify_exact(t)[0].decode() for t in raw]
nbytes = sum(map(len, raw))
res = dict(part=part, size=sz, segment=seg, bytes=nbytes)
for tag in ("v13", "v14probe"):
    v = versions.VERSIONS["ilogs-gpu-v13"]
    kw = dict(v["coder"], segment=seg)
    model = v["model"]
    if tag == "v14probe":
        model, kw["int_model"] = PROBE["model"], PROBE["int_model"]
    c = EngineCoder(model, **kw)
    c.decompress_many(c.compress_many(["hello\n" * 50]))
    torch.cuda.synchronize(); t = time.time(); b = c.compress_many(x); torch.cuda.synchronize(); zs = time.time() - t
    t = time.time(); y = c.decompress_many(b); torch.cuda.synchronize(); us = time.time() - t
    res[tag] = dict(zip_s=zs, unzip_s=us, ratio=nbytes / sum(map(len, b)), roundtrip=y == x, config=c.config,
                    tokens=sum(len(c.encode_text(t)) for t in x[:2]), sha=hashlib.sha256(b"".join(b)).hexdigest()[:16])
    print(part, seg, tag, {k: v for k, v in res[tag].items() if k != "config"}, flush=True)
    del c; torch.cuda.empty_cache()
out = ROOT / "data/benchmarks/results/v14_int"; out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / f"probe_{part}_{seg}.json", "w"), indent=1)
