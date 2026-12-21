"""In-place cost of the coder kernels in a real unzip: decompress_many of one bench set at S with cdf_search /
rc_step replaced by cached results / a no-op (the decoded bytes are then garbage; only the time counts).
    ILOGS_INT_MODEL=... python xplat/probes/coder_cost.py SET S"""
import os, sys, time, torch
sys.path.insert(0, "xplat")
import xzip, xfast, mps_kernels as MK
from intmodel import IntModel
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
s, S = sys.argv[1], int(sys.argv[2])
d = f"xplat/results/bench/mac_mps_v8/ilx/{s}/S{S}"
blobs = [open(os.path.join(d, n), "rb").read() for n in sorted(os.listdir(d))]
xzip.decompress_many(blobs[:1], m)
def run():
    torch.mps.synchronize(); t0 = time.time()
    try:
        xzip.decompress_many(blobs, m)
    except Exception:
        pass
    torch.mps.synchronize(); return time.time() - t0
cs, rc = MK.cdf_search, MK.rc_step
cache = {}
def cs_cached(lg, *a, **k):
    if "r" not in cache: cache["r"] = cs(lg, *a, **k)
    return cache["r"]
def rc_nop(*a, **k):
    return None
for r in range(2):
    base = run()
    MK.cdf_search = cs_cached; t1 = run(); MK.cdf_search = cs; cache.clear()
    MK.rc_step = rc_nop; t2 = run(); MK.rc_step = rc
    print(f"{s} S={S}: unzip {base:.2f} s; without cdf_search {t1:.2f} s; without rc_step {t2:.2f} s", flush=True)
