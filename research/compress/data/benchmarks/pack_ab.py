"""Packing A/B on ilogs-gpu-v19 at 16K segments (2026-12-12), one GPU, one process per job.

Per SET (first MB MB of data/benchmarks/gb_header_probe.docs), the archive of data/benchmarks/gb_archive_bench.py's arm
48/128/mk with v19's archive options (pairs model 4,096, fields, vpack, copy hints):
  greedy   v19 as shipped (zip + unzip); pass 1 of the copy hints (copy_dp._score) is captured: real per-event bits, split
           into pair events and single-token events, and mean bits per event id (the prices of the priced parse)
  greedy2  the same zip again (timing repeat; sha must match)
  zipgraph the same zip with ILOGS_ZIP_GRAPH=8 (zip forward calls replayed from CUDA graphs; sha must match)
  dp       ilogs/pairs.DP_PRICES = (pass-1 prices, lam 0): each run of packable dictionary positions takes the parse of least
           priced bits (may pack fewer pairs); zip + unzip, round trip
  dpc      the same with lam 1000 bits per event: as many pairs as greedy, only the choice inside even-length runs moves
  zipsort  (PACK_ARMS=zipsort) ILOGS_ZIP_SORT=1 zips alternated with the reference (greedy2, zipsort1, greedy3, zipsort2); sha must match
Prices are in-sample (the same archive's pass 1): an upper bound for what a fixed price table could give.
Writes data/benchmarks/results/pack/ab_<SET>[_PACK_TAG].json.
Run: .venv/bin/python data/benchmarks/pack_ab.py MB SET [SET ...]"""
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("AB_CODE", str(ROOT))); sys.path.insert(1, str(ROOT)); sys.path.insert(2, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as GH  # noqa: E402
from ilogs.archive import gb as gb_archive
from ilogs.archive import copy_dp
from ilogs.archive import pairs as P
from ilogs.engine import coder as engine_coder  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

MB = float(sys.argv[1]); SETS = sys.argv[2:]
ARMS = os.environ.get("PACK_ARMS", "greedy2,zipgraph,dp,dpc").split(",")  # after the greedy reference; "zipsort" = ILOGS_ZIP_SORT A/B
TAG = os.environ.get("PACK_TAG", "")
VER = "ilogs-gpu-v19"; SEG = 16384; MARKER = 151669
V = versions.VERSIONS[VER]
VM = {k: v for k, v in V["archive"].items() if k in ("vmask_min_tokens", "vmask_max_frac", "vpack", "pairs", "fields", "copy_dp_on")}
t0 = time.time()
c = EngineCoder(V["model"], **dict(V["coder"], segment=SEG))
c.decompress_many(c.compress_many(["hello\n" * 50]))
LOAD_S = time.time() - t0
CAP = dict(on=False, segs=None, bits=None)
_score0 = copy_dp._score


def _score(coder, segs, segm):
    r = _score0(coder, segs, segm)
    if CAP["on"] and CAP["segs"] is None:
        CAP["segs"] = [np.asarray(s, dtype=np.int64) for s in segs]; CAP["bits"] = r[1]
    return r


copy_dp._score = _score


def zip_(x):
    torch.cuda.synchronize(); t = time.time()
    a = gb_archive.compress_archive(c, x, 48, 128, None, vmask=True, marker=MARKER, **VM)
    torch.cuda.synchronize()
    return a, time.time() - t, dict(c.archive_stats)


def unzip_(a):
    torch.cuda.synchronize(); t = time.time()
    y = gb_archive.decompress_archive(c, a); torch.cuda.synchronize()
    return y, time.time() - t, {k: c.stats.get(k) for k in ("steady_s", "steady_tokens", "drain_s", "unzip_steps", "accepted_per_step")}


def row(name, nb, a, z, st, x=None, unzip=True):
    r = dict(arm=name, ratio=round(nb / len(a), 4), out_bytes=len(a), sha=hashlib.sha256(a).hexdigest()[:16], zip_s=round(z, 2),
             zip_gpu_s=round(st.get("zip_gpu_s") or 0, 2), dp_pass1_gpu_s=st.get("dp_pass1_gpu_s"), events=st.get("events"),
             residual=st.get("residual"), pairs_packed=st.get("pairs_packed"), pair_s=st.get("pair_s"), prep_s=st.get("prep_s"),
             events_per_kb=round(1024 * (st.get("events") or 0) / nb, 3))
    if unzip:
        y, u, ust = unzip_(a)
        r.update(unzip_s=round(u, 2), roundtrip=y == x, unzip_stats=ust)
    print(json.dumps(r), flush=True)
    return r


for gset in SETS:
    x = [d.decode("utf-8", "replace") for d in GH.docs(gset, int(MB * (1 << 20)))]
    nb = sum(len(t.encode()) for t in x)
    res = dict(set=gset, mb=MB, bytes=nb, inputs=len(x), version=VER, segment=SEG, load_s=round(LOAD_S, 1),
               job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"), arms=[])
    CAP.update(on=True, segs=None, bits=None)
    a0, z, st = zip_(x)
    CAP["on"] = False
    res["arms"].append(row("greedy", nb, a0, z, st, x))
    # pass-1 bits by event class
    ev = np.concatenate(CAP["segs"]); bt = np.concatenate(CAP["bits"])
    isp = ev >= P.BASE
    res["bits"] = dict(events=int(len(ev)), pair_events=int(isp.sum()), bits_total=float(bt.sum()),
                       bits_per_event=float(bt.mean()), bits_per_pair_event=float(bt[isp].mean()) if isp.any() else None,
                       bits_per_single_event=float(bt[~isp].mean()), pair_bits_share=float(bt[isp].sum() / bt.sum()),
                       bits_per_byte_pass1=float(bt.sum() / nb))
    # prices: mean pass-1 bits per event id (singles by token id, pairs by rank); unseen pairs = sum of their tokens' prices
    pr = P.file_pairs(c.eng)[:int(V["archive"]["pairs"]["n"])]
    ptok = np.full(P.BASE, float(bt[~isp].mean()))
    s_ids, s_inv = np.unique(ev[~isp], return_inverse=True)
    ptok[s_ids] = np.bincount(s_inv, weights=bt[~isp]) / np.bincount(s_inv)
    ppair = ptok[pr[:, 0]] + ptok[pr[:, 1]]
    if isp.any():
        p_ids, p_inv = np.unique(ev[isp] - P.BASE, return_inverse=True)
        ppair[p_ids] = np.bincount(p_inv, weights=bt[isp]) / np.bincount(p_inv)
    if "zipsort" in ARMS:  # ILOGS_ZIP_SORT: length-sorted ring groups; alternated with the reference zip, twice
        for rep in (2, 3):
            a1, z, st = zip_(x)
            res["arms"].append(row(f"greedy{rep}", nb, a1, z, st, unzip=False))
            engine_coder.ZIP_SORT = True
            try:
                a2, z, st = zip_(x)
            finally:
                engine_coder.ZIP_SORT = False
            res["arms"].append(row(f"zipsort{rep - 1}", nb, a2, z, st, unzip=False))
    if "greedy2" in ARMS:
        a1, z, st = zip_(x)
        res["arms"].append(row("greedy2", nb, a1, z, st, unzip=False))
    if "zipgraph" in ARMS:
        engine_coder.ZIP_GRAPH = 8
        try:
            a2, z, st = zip_(x)
        finally:
            engine_coder.ZIP_GRAPH = 0
        res["arms"].append(row("zipgraph", nb, a2, z, st, unzip=False))
    for name, lam in [(n, l) for n, l in (("dp", 0.0), ("dpc", 1000.0)) if n in ARMS]:
        P.DP_PRICES = (ptok, ppair, lam)
        try:
            a3, z, st = zip_(x)
        finally:
            P.DP_PRICES = None
        res["arms"].append(row(name, nb, a3, z, st, x))
    out = ROOT / "data/benchmarks/results/pack" / f"ab_{gset}{'_' + TAG if TAG else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
