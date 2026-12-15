"""CPU unzip speed vs drafts per step (coder.SPEC; the bytes do not depend on it): v21.1, API config, the first N KB of
x1_code/0000.txt. usage: python cpu_spec_bench.py SPEC KB OUT.json"""
import json, os, sys, time
import torch
from ilogs import api
from ilogs.archive import gb
from ilogs.mac import coder as MC
spec, kb, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
R = "/data20/chandan.singh/runs/cpucheck/m"
v = api._versions()["ilogs-gpu-v21.1"]
c = MC.MacCoder(os.path.join(R, "v7s", "merged"), **dict(v["coder"], int_model=os.path.join(R, "ilogs-lm", "model.safetensors")), device="cpu")
opts = {k: x for k, x in v.get("archive", {}).items() if k not in api.API_OPTS}
x = open("/data20/chandan.singh/data/h100eval/x1_code/0000.txt", "rb").read()[:kb * 1024].decode("utf-8", "ignore")
t = time.time(); blob = gb.compress_archive(c, [x], **opts); z = time.time() - t
MC.SPEC = spec
t = time.time(); (y,) = gb.decompress_archive(c, blob); u = time.time() - t
r = dict(spec=spec, kb=kb, zip_s=round(z, 1), unzip_s=round(u, 1), exact=y == x, ratio=round(len(x.encode()) / len(blob), 4), threads=torch.get_num_threads())
json.dump(r, open(out, "w")); print("SPEC_BENCH", json.dumps(r), flush=True)
