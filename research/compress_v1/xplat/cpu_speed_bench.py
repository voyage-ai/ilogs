"""CPU engine speed bench (ilogs/mac/cpu.py) with a digest of every output, so an optimisation is checked bit for bit
against the previous code in seconds (the release gate is still the SELFTEST table on CPU, cpu_selftest_times.py).

Unzip-shaped steps: S slots x E rows (E = spec + 1) at ~CTX positions, head mode 1 over every row with n-gram drafts, then
mode 0 (b* search) on one row per slot; zip-shaped steps: ZS slots x 128 rows, head mode 1 over every row. The head runs
under a packed vocabulary like an archive's (PRESENT ids of the model's vocabulary plus the token pairs).

    python cpu_speed_bench.py [--model .../ilogs-lm/model.safetensors] [--threads 32] [--profile] [--out res.json]
"""
import argparse
import cProfile
import hashlib
import json
import pstats
import time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/data20/chandan.singh/models/ilogs-lm/model.safetensors")
ap.add_argument("--threads", type=int, default=32)
ap.add_argument("--slots", type=int, default=64)
ap.add_argument("--rows", type=int, default=3)
ap.add_argument("--ctx", type=int, default=1000)
ap.add_argument("--zslots", type=int, default=16)
ap.add_argument("--present", type=int, default=30000)
ap.add_argument("--steps", type=int, default=4)
ap.add_argument("--profile", action="store_true")
ap.add_argument("--synth", action="store_true", help="cache as in real unzip (E = rows: ring windows W + rows - 1) filled with random int8 keys / values, not by model steps")
ap.add_argument("--tprof", action="store_true", help="torch.profiler of one unzip and one zip step (ops by input shape)")
ap.add_argument("--out")
a = ap.parse_args()
torch.set_num_threads(a.threads)

from ilogs.mac import cpu, iv2  # noqa: E402

t0 = time.time()
m = iv2.load_model(a.model, "cpu")
e = cpu.IV2CPU(m)
load_s = time.time() - t0
g = torch.Generator().manual_seed(0)
rng = np.random.default_rng(0)
Vid = getattr(m, "Vid", m.V)
present = np.zeros(Vid, dtype=bool)
present[rng.choice(m.V, a.present, replace=False)] = True
if getattr(m, "pairs", None):
    present[m.pbase:] = True
e.set_vpack(present)
ids = torch.from_numpy(np.flatnonzero(present).astype(np.int64))
P = ids.numel()
dig = hashlib.sha256()


def tok(n):
    return ids[torch.randint(0, P, (n,), generator=g)]


def note(t):
    dig.update(t.detach().contiguous().numpy().astype("<i8").tobytes())


S, E = a.slots, a.rows
if a.synth:                                                       # real unzip's cache shape, random int8 contents
    c = e.new_rcache(S, a.ctx + 64, E)
    c.to_f32()                                                    # filled in fp32 form (converted at the first step)
    for l in range(m.L):
        c.Kt[l].copy_(torch.randint(-127, 128, c.Kt[l].shape, generator=g).float())
        c.V[l].copy_(torch.randint(-127, 128, c.V[l].shape, generator=g).float())
        pos = torch.arange(a.ctx)
        kp = torch.full((c.n[l],), -1, dtype=torch.int64).scatter_reduce(0, c.slot_of(l, pos), pos, "amax")
        c.kpos[l].copy_(kp.expand_as(c.kpos[l]))
else:
    c = e.new_rcache(S, a.ctx + 64, 125)                 # E >= the rows of a slot in one step (ring caches)
    for p0 in range(0, a.ctx, 125):                               # fill each slot to ctx positions
        n = min(125, a.ctx - p0)
        e.step_rows(tok(S * n), torch.arange(S).repeat_interleave(n), torch.arange(p0, p0 + n).repeat(S), c)


def unzip_step(p):
    tk = tok(S * E)
    x = e.step_rows(tk, torch.arange(S).repeat_interleave(E), torch.arange(p, p + E).repeat(S), c)
    note(x)
    dl = torch.stack([torch.randint(-1, P, (S * E,), generator=g), torch.randint(0, 40000, (S * E,), generator=g)], 1)
    r1 = e.head_cdf(x, tk, 1, dl=dl)
    note(r1)
    bst = torch.randint(0, 1 << 30, (S,), generator=g)
    r0 = e.head_cdf(None, bst, 0, rows=torch.arange(0, S * E, E), dl=dl[::E])
    note(r0)


times = dict(load_s=round(load_s, 1))
ts = []
for i in range(a.steps):
    t = time.time(); unzip_step(a.ctx + i * E); ts.append(time.time() - t)
times["unzip_step_s"] = [round(v, 3) for v in ts]
if a.profile:
    pr = cProfile.Profile(); pr.enable(); unzip_step(a.ctx + a.steps * E); pr.disable()
    pstats.Stats(pr).sort_stats("tottime").print_stats(18)
if a.tprof:
    from torch.profiler import profile
    with profile(record_shapes=True) as tp:
        unzip_step(a.ctx + (a.steps + 1) * E)
    print("unzip step ops:"); print(tp.key_averages(group_by_input_shape=True).table(sort_by="self_cpu_time_total", row_limit=30, max_name_column_width=40, max_shapes_column_width=70))

ZS, ZR = a.zslots, cpu.ZIP_ROWS
cz = e.new_rcache(ZS, 2 * ZR + 8, ZR)
ts = []
for i in range(2):
    tk = tok(ZS * ZR)
    t = time.time()
    pr = cProfile.Profile() if (a.profile and i == 1) else None
    if pr:
        pr.enable()
    x = e.step_rows(tk, torch.arange(ZS).repeat_interleave(ZR), torch.arange(i * ZR, (i + 1) * ZR).repeat(ZS), cz)
    r = e.head_cdf(x, tk, 1)
    ts.append(time.time() - t)
    if pr:
        pr.disable(); print("zip step:"); pstats.Stats(pr).sort_stats("tottime").print_stats(14)
    if a.tprof and i == 1:
        from torch.profiler import profile
        with profile(record_shapes=True) as tp:
            e.step_rows(tk, torch.arange(ZS).repeat_interleave(ZR), torch.arange(i * ZR, (i + 1) * ZR).repeat(ZS), cz); e.head_cdf(x, tk, 1)
        print("zip step ops:"); print(tp.key_averages(group_by_input_shape=True).table(sort_by="self_cpu_time_total", row_limit=25, max_name_column_width=40, max_shapes_column_width=70))
    note(x); note(r)
times["zip_step_s"] = [round(v, 3) for v in ts]
times["unzip_tok_per_s_upper"] = round(S * E / min(times["unzip_step_s"]), 1)
times["zip_tok_per_s"] = round(ZS * ZR / min(ts), 1)
times["digest"] = dig.hexdigest()[:16]
times["inexact_steps"] = getattr(e, "inexact_steps", None)
print(json.dumps(times), flush=True)
if a.out:
    json.dump(times, open(a.out, "w"))
