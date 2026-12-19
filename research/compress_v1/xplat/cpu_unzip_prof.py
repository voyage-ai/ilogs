"""CPU engine profile of a real round trip (v21.1, API config): the first KB of x1_code/0000.txt zipped and unzipped with
MacCoder(device="cpu"); prints zip / unzip seconds, the decode log (steps, tokens per step, engine vs host seconds, steady
vs drain) and the top functions of the unzip by own time.  usage: python cpu_unzip_prof.py KB OUT.json [--prof]"""
import cProfile, json, os, pstats, sys, time
import torch
from ilogs import api
from ilogs.archive import gb
from ilogs.mac import coder as MC
kb, out = int(sys.argv[1]), sys.argv[2]
if os.environ.get("SPEC"):                                         # drafts per unzip step (the bytes do not depend on it)
    from ilogs.mac import cpu as _cpu
    _cpu.IV2CPU.spec = int(os.environ["SPEC"])
R = "/data20/chandan.singh/runs/cpucheck/m"
v = api._versions()["ilogs-gpu-v21.1"]
c = MC.MacCoder(os.path.join(R, "v7s", "merged"), **dict(v["coder"], int_model=os.path.join(R, "ilogs-lm", "model.safetensors")), device="cpu")
opts = {k: x for k, x in v.get("archive", {}).items() if k not in api.API_OPTS}
x = open("/data20/chandan.singh/data/h100eval/x1_code/0000.txt", "rb").read()[:kb * 1024].decode("utf-8", "ignore")
t = time.time(); blob = gb.compress_archive(c, [x], **opts); z = time.time() - t
pr = cProfile.Profile() if "--prof" in sys.argv else None
t = time.time()
if pr: pr.enable()
(y,) = gb.decompress_archive(c, blob)
if pr: pr.disable()
u = time.time() - t
lg = c.stats.get("unzip_log") or []
lg = [{k: d.get(k) for k in ("slots", "spec", "steps", "rows", "tokens", "tokens_per_step", "s", "gpu_calls_s", "host_s",
                             "steady_s", "steady_steps", "drain_s", "first_step_s")} for d in lg]
r = dict(kb=kb, zip_s=round(z, 1), unzip_s=round(u, 1), exact=y == x, ratio=round(len(x.encode()) / len(blob), 4), engine_threads=getattr(c.eng.engine(), "_th", None),
         threads=torch.get_num_threads(), log=lg, fused=type(getattr(c, "eng", None)).__name__)
json.dump(r, open(out, "w"), indent=1); print("UNZIP_PROF", json.dumps(r), flush=True)
if pr:
    pstats.Stats(pr).sort_stats("tottime").print_stats(25)
