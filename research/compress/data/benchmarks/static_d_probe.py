"""Static d on v19 = kvw16_B (2026-12-12, probe for ilogs-main): unhealed bits only.

v19 quantizes the down-projection input d = SiLU(gate) * up with QAT d=b128 (a power-of-two step per row and 128-channel
block, from that block's max: dynamic). The engine timing probe ILOGS_PROBE_STATIC_D=2 (engine_intv3.py, commits 7e00f41 /
4957df2) replaces it by ONE constant shift for the whole layer (d8 = clamp((h + 128) >> 8, +-127): no row max, no exponents)
and a plain int8 down GEMM (rowscale 1 / 0, the step folded into the down epilogue's m / sh). A per-layer static step is what
that kernel times. A static step per 128-channel block (not per row) cannot use the plain down GEMM: its block shifts differ,
so the K-block sum with shifts (_igemm_down_b) stays; it only drops the row max in the gu epilogue. Measured anyway (cheap).

Arms (float QAT forward of v19 with the d site replaced; everything else as the checkpoint's QAT, static int-file K / V
steps seed_code.fixed_kv_grids):
  ref       d=b128 (v19 as is)
  s8_mse    one step per layer, the power of two with the least squared rounding + clamping error on calibration data
  s8_amax   one step per layer, the smallest power of two that clamps nothing on calibration data (absmax / 127)
  blk_mse   one step per layer and 128-channel block, MSE-optimal
  blk_amax  one step per layer and 128-channel block, absmax
Calibration: d (before rounding, under v19's QAT) on random training units of v19's heal data cache (spliced B and
pair-packed as in training; never the eval sets). Eval: quality_diag sets, unpacked event segments of 4,096 / 8,192 events,
Fig. 2a = geometric mean, 3/4 PairLogs + 1/4 enwik8. Saturation: share of d values beyond +-127.5 steps, per layer, on the
8K eval segments (and on the calibration data).

  calib            -> results/static_d/calib.json (steps, absmax, saturation on calibration data)
  full SEG ARM ... -> results/static_d/full_<ARM>_<SEG>.json
  table            -> results/static_d/summary.json
Run (1 GPU): slurm_scripts/il02_static_d.sbatch (RUNS lines)
"""
import json, math, pickle, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
import quality_diag as QD  # noqa: E402
import seed_code as SC  # noqa: E402

OUT = ROOT / "data/benchmarks/results/static_d"
MODEL, CACHE = SC.MODEL, SC.CACHE
NL, FF, BLK = 14, 3072, 128
NB = FF // BLK
SETS = QD.SETS
SEXP = list(range(-16, 17))
ARMS = ["ref", "s8_mse", "s8_amax", "blk_mse", "blk_amax"]


def fig2a(b):
    return math.exp(0.75 * math.log(b["pairlogs"]) + 0.25 * math.log(b["enwik8"]))


class M:
    model = tok = pd = None


def load():
    if M.model is None:
        M.model, M.tok, M.pd, spec, cfg, _ = QD.load_model(SimpleNamespace(model=MODEL, qat=None, master=None))
        assert spec.endswith("d=b128"), spec
        M.grids = SC.fixed_kv_grids(M.model)
    return M.model


from ilogs_research.finetune import qwen3 as Q  # noqa: E402
ORIG_BG = Q.block_grid
HOOK = dict(mode="ref", log2=None, sat=None, calib=None, valid=None)


def d_site(x, *a, **k):
    """Replaces qwen3.block_grid (called only at the d site under d=b128). Layer index from seed_code's pre-hook."""
    i = SC._LAYER[0]
    if HOOK["calib"] is not None:
        HOOK["calib"](i, x)
    if HOOK["mode"] == "ref":
        return ORIG_BG(x, *a, **k)
    e = HOOK["log2"][i]  # [NB] log2 steps (per layer arms: all equal)
    s = torch.pow(2.0, torch.tensor(e, dtype=torch.float32, device=x.device))
    d = x.detach().float().unflatten(-1, (NB, BLK))
    q = torch.round(d / s[:, None]).clamp(-127, 127) * s[:, None]
    if HOOK["sat"] is not None:
        HOOK["sat"][i][0] += d.numel(); HOOK["sat"][i][1] += int((d.abs() > 127.5 * s[:, None]).sum())
    return q.reshape(x.shape).to(x.dtype) + (x - x.detach())


Q.block_grid = d_site


def cmd_calib(n_units=400, T=32768):
    from ilogs_research.finetune import pairs as PP
    from ilogs_research.finetune.splice import row_tokens
    from ilogs_research.finetune.train import FileCorpus
    m = load()
    eos = M.tok.eos_token_id
    c = pickle.loads(Path(CACHE).read_bytes())
    corpus, units = FileCorpus(c["files"], c["counts"]), c["units"]
    rng = np.random.default_rng(7)
    pick = rng.choice(np.flatnonzero(units[:, 2] >= 256), n_units, replace=False)
    grid = PP.PairDict(QD.DICT)
    spl = dict(mode="B", rate=1.0, seed=45, ctx=16384, m_far=64)
    evs = []
    for ui in pick:
        ev, _ = grid.pack(np.asarray(row_tokens(corpus, units, [int(ui)], spl)[0][0], np.int64))
        evs.append(ev[:8192])
    dev = "cuda"
    amax = torch.zeros(NL, NB, dtype=torch.float64, device=dev)
    err = torch.zeros(NL, len(SEXP), NB, dtype=torch.float64, device=dev)
    cnt = [0]
    sv = torch.tensor([2.0 ** e for e in SEXP], device=dev)

    def cal(i, x):
        d = x.detach().float().reshape(-1, NB, BLK)[HOOK["valid"]]
        amax[i] = torch.maximum(amax[i], d.abs().amax((0, 2)).double())
        for j, s in enumerate(sv):
            err[i, j] += (torch.round(d / s).clamp(-127, 127) * s - d).pow(2).sum((0, 2)).double()
        if i == 0:
            cnt[0] += d.shape[0]
    HOOK.update(mode="ref", calib=cal)
    rows, cur, used = [], [], 0
    for e in evs:
        if used + len(e) + 1 > T:
            rows.append(cur); cur, used = [], 0
        cur.append(e); used += len(e) + 1
    rows.append(cur)
    t0 = time.time()
    for row in rows:
        ids = np.full(T, eos, np.int64); pos = np.zeros(T, np.int64); doc = np.zeros(T, np.int32)
        o = 0
        for k, e in enumerate(row):
            ids[o + 1:o + 1 + len(e)] = e; pos[o:o + len(e) + 1] = np.arange(len(e) + 1); doc[o:o + len(e) + 1] = k
            o += len(e) + 1
        doc[o:] = len(row); pos[o:] = np.arange(T - o)
        v = np.zeros(T, bool); v[:o] = True
        HOOK["valid"] = torch.from_numpy(v).to(dev)
        with torch.no_grad():
            ids_t, pos_t, doc_t = (torch.from_numpy(x)[None].to(dev) for x in (ids, pos, doc))
            m.hidden(ids_t, pos_t, m.make_mask(doc_t, T, pos_t))
    HOOK.update(calib=None, valid=None)
    pw = lambda a: int(math.ceil(math.log2(max(float(a), 1e-20) / 127)))  # noqa: E731
    am = amax.cpu().numpy(); er = err.cpu().numpy()
    steps = dict(
        s8_amax=[[pw(am[i].max())] * NB for i in range(NL)],
        s8_mse=[[SEXP[int(np.argmin(er[i].sum(1)))]] * NB for i in range(NL)],
        blk_amax=[[pw(am[i, b]) for b in range(NB)] for i in range(NL)],
        blk_mse=[[SEXP[int(np.argmin(er[i, :, b]))] for b in range(NB)] for i in range(NL)])
    res = dict(model=MODEL, cache=CACHE, units=len(evs), positions=cnt[0], rows=len(rows), splice=spl, sexp=[SEXP[0], SEXP[-1]],
               absmax_layer=[float(am[i].max()) for i in range(NL)], absmax_block=am.tolist(),
               mse_layer_rel={str(e): [float(er[i, j].sum() / er[i].sum(1).min()) for i in range(NL)] for j, e in enumerate(SEXP)},
               steps=steps, checkpoint_static_d=json.loads((Path(MODEL) / "config.json").read_text())["ilogs_static_steps"]["d"],
               seconds=round(time.time() - t0))
    (OUT / "calib.json").write_text(json.dumps(res, indent=1) + "\n")
    print("calib", cnt[0], "positions;", {k: [v[i][0] for i in range(NL)] for k, v in steps.items() if k.startswith("s8")},
          "absmax", [round(a, 1) for a in res["absmax_layer"]], flush=True)


_SEG = {}


def measure(arm, seg):
    load()
    st = json.loads((OUT / "calib.json").read_text())["steps"]
    HOOK.update(mode="ref" if arm == "ref" else "static", log2=None if arm == "ref" else st[arm],
                sat=None if arm == "ref" else [[0, 0] for _ in range(NL)])
    eos = M.tok.eos_token_id
    r = {}
    for name in SETS:
        if (name, seg) not in _SEG:
            _SEG[(name, seg)] = QD.segments(name, M.tok, seg, "ev", M.pd)
        s, nbytes = _SEG[(name, seg)]
        bits, _ = SC.fwd(M.model, [np.concatenate([[eos], e]) for e in s], [np.ones(len(e), bool) for e in s])
        r[name] = dict(bits=float(sum(b.sum() for b in bits)), bytes=nbytes, segments=len(s))
    sat = None if HOOK["sat"] is None else [c / max(n, 1) for n, c in HOOK["sat"]]
    HOOK.update(mode="ref", sat=None)
    return r, sat


def cmd_full(seg, arms):
    for arm in arms:
        f = OUT / f"full_{arm}_{seg}.json"
        if f.exists():
            continue
        t0 = time.time()
        r, sat = measure(arm, seg)
        f.write_text(json.dumps(dict(arm=arm, seg=seg, model=MODEL, kv_grids="seed_code.fixed_kv_grids (int file steps)",
                                     res=r, saturation_per_layer=sat, seconds=round(time.time() - t0)), indent=1) + "\n")
        print(arm, seg, {k: round(v["bits"] / v["bytes"], 5) for k, v in r.items()},
              None if sat is None else [f"{x:.2e}" for x in sat], round(time.time() - t0), flush=True)


def cmd_table():
    cal = json.loads((OUT / "calib.json").read_text())
    rows = []
    for seg in (4096, 8192):
        f0 = OUT / f"full_ref_{seg}.json"
        if not f0.exists():
            continue
        r0 = json.loads(f0.read_text())["res"]
        b0 = {s: r0[s]["bits"] / r0[s]["bytes"] for s in SETS}
        for arm in ARMS:
            f = OUT / f"full_{arm}_{seg}.json"
            if not f.exists():
                continue
            d = json.loads(f.read_text())
            b = {s: d["res"][s]["bits"] / d["res"][s]["bytes"] for s in SETS}
            dp = {s: round(100 * (b[s] / b0[s] - 1), 3) for s in SETS}
            dp["fig2a"] = round(100 * (fig2a(b) / fig2a(b0) - 1), 3)
            rows.append(dict(arm=arm, seg=seg, bpb={k: round(v, 5) for k, v in b.items()}, fig2a_bpb=round(fig2a(b), 5),
                             delta_pct=dp, saturation_per_layer=d["saturation_per_layer"], seconds=d["seconds"]))
    out = dict(model=MODEL, metric="bits per original byte, quality_diag sets, unpacked event segments, static int-file K/V steps; "
               "fig2a = geometric 3/4 PairLogs + 1/4 enwik8; delta vs ref (d=b128, v19 as is), unhealed",
               kill_rule="unhealed fig2a > +3% -> kill", steps={k: v for k, v in cal["steps"].items()},
               absmax_layer=cal["absmax_layer"], rows=rows)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{'arm':9} {'seg':>5} " + " ".join(f"{s:>9}" for s in SETS + ["fig2a"]))
    for r in rows:
        print(f"{r['arm']:9} {r['seg']:5d} " + " ".join(f"{r['delta_pct'][s]:9.3f}" for s in SETS + ["fig2a"]))
    print("s8 steps mse ", [v[0] for v in cal["steps"]["s8_mse"]]); print("s8 steps amax", [v[0] for v in cal["steps"]["s8_amax"]])
    for r in rows:
        if r["saturation_per_layer"] and r["seg"] == 8192:
            print("sat", r["arm"], [f"{x:.1e}" for x in r["saturation_per_layer"]])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "calib":
        cmd_calib()
    elif cmd == "full":
        cmd_full(int(rest[0]), rest[1:])
    elif cmd == "table":
        cmd_table()
