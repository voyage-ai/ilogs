"""Time one ilogs-int-v2 unzip step (IntV2Step, 130 slots at 4,096 context, random int8 cache) and its kernel breakdown; compare with data/benchmarks/engine_prof.py --S 130 --P 4096 on ilogs-lm-0.03h (FP8 engine)."""
import sys, json, torch, time
sys.path.insert(0, "/data/chandan.singh/misc/ilogs")
from ilogs.engine.intv2 import IntV2Step, tiles_for
import os
if os.environ.get("FAST"):
    from ilogs.engine.intv2_fused import IntV2Fast as IntV2Step
S, P = 130, 4096
m = IntV2Step("/data20/chandan.singh/models/ilogs-int-v2-e4/model.safetensors", slots=S, max_len=P + 64)
for c in m.kc + m.vc: c.random_(-127, 127)
tok = torch.randint(0, 30000, (S,), device="cuda")
rs, rp, tl_ = tiles_for(list(range(S)), [P] * S, [1] * S, 8)
f = lambda: m.forward_rows(tok, rs, rp, tl_, 8)
for _ in range(3): f()
torch.cuda.synchronize(); t0 = time.time()
for _ in range(10): f()
torch.cuda.synchronize(); print("int-v2 eager step ms", (time.time() - t0) / 10 * 1000, flush=True)
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as p:
    for _ in range(5): f()
    torch.cuda.synchronize()
agg = {}
for ev in p.key_averages():
    t = getattr(ev, "device_time_total", 0) or 0
    if t: agg[ev.key[:60]] = (t / 5 / 1000, ev.count // 5)
tot = sum(v[0] for v in agg.values())
print("GPU ms per step", round(tot, 3), "kernels", sum(v[1] for v in agg.values()))
for k, v in sorted(agg.items(), key=lambda x: -x[1][0])[:12]: print("  ", round(v[0], 3), v[1], k)
