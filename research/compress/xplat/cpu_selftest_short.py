"""The API's CPU first-load archive (ilogs.api.CPU_SELFTEST: variant 0 of the first CPU_SELFTEST_CHARS characters of the
self-test text) through MacCoder(device="cpu"). usage: python cpu_selftest_short.py CODER"""
import json, os, sys, time
import torch
from ilogs import api
from ilogs.mac.coder import MacCoder
name = sys.argv[1]
R = "/data20/chandan.singh/runs/cpucheck/m"
md, idir = {"ilogs-gpu-v21.1": ("v7s", "ilogs-lm"), "ilogs-gpu-v21-long-window": ("v7l", "ilogs-lm-long")}[name]
v = api._versions()[name]
c = MacCoder(os.path.join(R, md, "merged"), **dict(v["coder"], int_model=os.path.join(R, idir, "model.safetensors")), device="cpu")
t = time.time()
got = api._selftest_hashes(c, dict(v.get("archive", {})), 0, api._selftest_text()[:api.CPU_SELFTEST_CHARS])
want = api.CPU_SELFTEST[name][1]
print(json.dumps(dict(name=name, got=got, want=want, s=round(time.time() - t, 1), threads=torch.get_num_threads())), flush=True)
print("CPU_SHORT", name, "OK" if got == [want] else "FAIL", flush=True)
