"""Selector-ceiling probe (report 01c, Sec. 4.2 "first screen"): log the gated unzip step's candidates at sampled steady steps.

Off by default. ILOGS_SEL_LOG=<dir> turns it on (gate_k unzip with the fused step only); the decoder then calls after_step()
after every step replay and finish() once all streams are decoded. A sampled chunk is every ILOGS_SEL_EVERY-th chunk (default 8)
at full occupancy (queue not empty, the row bucket = every slot), after ILOGS_SEL_WARM steps (default 256); all its steps are
logged (16 consecutive steps, so per-slot recent hit rates can be formed offline). Per step and slot row: stream, decoded count
before the step, ok / ok2, the GPU n-gram chain before the CPU override (gfull) and its matched order (ordb), the CPU chain
(ctk, -1 = none) and its scores (csc), the chain the gate used (full) and its cumulative P(accept) (pr), the CPU-override flag
(usec), the integer top-K scores (sco), the marker flag / limit, drafts taken (d) and accepted (acc), and the calibrated table
cp[order, depth] of the step. finish() adds truth[r, j] = the stream's decoded event at nb + j (j = 0..Dm; -1 past its end) and
writes one .npz per unzip call to the directory. Drafts never change decoded bytes, so archives and round trips are unchanged;
only the instrumented run's timing is (one host sync per logged step).

Offline replay: data/benchmarks/selector/replay.py."""
import os
import sys

import numpy as np
import torch

EVERY = int(os.environ.get("ILOGS_SEL_EVERY", "8"))
WARM = int(os.environ.get("ILOGS_SEL_WARM", "256"))
_steps, _calls = [], [0]
KEYS = ("s", "nb", "ok", "ok2", "usec", "mk", "mkl", "lim", "d", "acc", "ordb", "gfull", "full", "ctk", "csc", "pr", "sco")


def after_step(c, R, cap, replays, steady, chunk):
    b = getattr(c, "_sel_bufs", {}).get(R)
    if b is None or not steady or R != cap or replays <= WARM or ((replays - 1) // chunk) % EVERY:
        return
    rec = {k: b[k].clone() for k in KEYS}
    rec["cp"] = b["cp"].clone()
    rec = {k: v.cpu().numpy() for k, v in rec.items()}
    for k in ("s", "nb", "lim", "d", "acc", "ordb", "mkl", "gfull", "full", "ctk"):
        rec[k] = np.clip(rec[k], -2**31, 2**31 - 1).astype(np.int32)
    rec.update(step=replays, K=b["K"], R=R)
    _steps.append(rec)


def finish(c, g):
    if not _steps:
        return
    Dm = c.spec
    off, cnt, tok = g.off, g.count, g.tok
    jj = torch.arange(Dm + 1, device=tok.device)
    for rec in _steps:
        s = torch.from_numpy(rec["s"]).long().to(tok.device)
        nb = torch.from_numpy(rec["nb"]).long().to(tok.device)
        sc = s.clamp(min=0)
        at = nb[:, None] + jj[None]
        okp = (s[:, None] >= 0) & (at < cnt[sc][:, None])
        idx = torch.where(okp, off[sc][:, None] + at, torch.zeros_like(at))
        rec["truth"] = torch.where(okp, tok[idx].long(), torch.full_like(at, -1)).cpu().numpy().astype(np.int32)
    out = {}
    for k in _steps[0]:
        out[k] = np.stack([np.asarray(r[k]) for r in _steps])
    d = os.environ["ILOGS_SEL_LOG"]
    os.makedirs(d, exist_ok=True)
    tag = os.environ.get("GB_TAG", "x")
    st = sys.argv[1] if len(sys.argv) > 1 else "set"
    fn = os.path.join(d, f"{st}_{tag}_{os.environ.get('SLURM_JOB_ID', 'local')}_{_calls[0]}.npz")
    np.savez_compressed(fn, marker=getattr(c, "marker", -1) or -1, start=c.start, spec=Dm, cap=_steps[0]["R"], **out)
    print(f"sel_log: {len(_steps)} steps -> {fn}", flush=True)
    _calls[0] += 1
    _steps.clear()
