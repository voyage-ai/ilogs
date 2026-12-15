"""API self-test archives (ilogs.api.SELFTEST) through MacCoder(device="cpu") on this machine's CPU."""
import os, sys, time, json
import torch
name = sys.argv[1]
if len(sys.argv) > 2: torch.set_num_threads(int(sys.argv[2]))
R = "/data20/chandan.singh/runs/cpucheck/m"
md, idir = {"ilogs-gpu-v21.1": ("v7s", "ilogs-lm"), "ilogs-gpu-v21-long-window": ("v7l", "ilogs-lm-long")}[name]
from ilogs import api
from ilogs.mac.coder import MacCoder
v = api._versions()[name]
t = time.time()
c = MacCoder(os.path.join(R, md, "merged"), **dict(v["coder"], int_model=os.path.join(R, idir, "model.safetensors")), device="cpu", log=print)
print("load", round(time.time() - t, 1), "fp", c.fp.hex(), flush=True)
t = time.time()
got = api._selftest_hashes(c, dict(v.get("archive", {})))
want = list(api.SELFTEST[name][1])
print(json.dumps(dict(name=name, got=got, want=want, match=got == want, s=round(time.time() - t, 1), threads=torch.get_num_threads())), flush=True)
print("CPU_SELFTEST", name, "OK" if got == want else "FAIL", flush=True)
