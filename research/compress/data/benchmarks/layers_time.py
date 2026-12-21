"""Engine timing of fewer-layer models (finetune session's 18/16/14-layer heals) against ilogs-gpu-v14.1, same job: the first MB
megabytes of AgentTrove sessions (data/benchmarks/gb_header_probe.py) zipped and unzipped per input with v14.1's coder at the given
segment lengths, the int model swapped. Ratio = input bytes / output bytes; zip and unzip seconds (model load excluded, one run);
round trip. Appends one JSON line per (model, segment) to data/benchmarks/results/layers/time.jsonl.
Run: .venv/bin/python data/benchmarks/layers_time.py NAME=MERGED_DIR:INT_FILE[:k4] ... [--mb 16] [--seg 8192 32768]"""
import argparse, json, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="+"); ap.add_argument("--mb", type=float, default=16); ap.add_argument("--set", default="agenttrove")
ap.add_argument("--seg", type=int, nargs="+", default=[8192, 32768]); ap.add_argument("--job", default="")
a = ap.parse_args()
x = [d.decode("utf-8", "replace") for d in G.docs(a.set, int(a.mb * (1 << 20)))]
nb = sum(len(t.encode()) for t in x)
out = ROOT / "data/benchmarks/results/layers"; out.mkdir(parents=True, exist_ok=True)
base = versions.VERSIONS["ilogs-gpu-v14.1"]["coder"]
for seg in a.seg:
    for spec in a.models:
        name, paths = spec.split("=", 1)
        merged, intf, *flags = paths.split(":")  # NAME=MERGED:INT[:k4]
        c = EngineCoder(merged, **dict(base, segment=seg, int_model=intf, **({"k4": True} if "k4" in flags else {})))
        c.decompress_many(c.compress_many(["hello\n" * 50]))
        torch.cuda.synchronize(); t = time.time(); b = c.compress_many(x); torch.cuda.synchronize(); z = time.time() - t
        t = time.time(); y = c.decompress_many(b); torch.cuda.synchronize(); u = time.time() - t
        L = json.load(open(Path(merged) / "config.json"))["num_hidden_layers"]
        r = dict(model=name, layers=L, segment=seg, set=a.set, mb=a.mb, inputs=len(x), bytes=nb, ratio=nb / sum(map(len, b)),
                 zip_s=z, unzip_s=u, roundtrip=y == x, slots=c.slots, job=a.job)
        print(json.dumps(r), flush=True)
        open(out / "time.jsonl", "a").write(json.dumps(r) + "\n")
        del c; torch.cuda.empty_cache()
