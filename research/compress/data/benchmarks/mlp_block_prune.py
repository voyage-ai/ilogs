"""MLP width pruning in 128-neuron blocks on v19 = kvw16_B (2026-12-12, probe for ilogs-main): unhealed bits only.

v19's MLP is 3,072 = 24 blocks of 128 per layer, 14 layers. The int-v3 engine takes per-layer MLP widths in multiples of
128 (config "ilogs_intermediate"; qwen3.Layer / load / merge_and_save already carry it, mlp_prune.py, commit 96f0fa8).

Differences from mlp_prune.py (v18wc_long, 20 layers, 2026-12-10): model v19; widths in 128-blocks (QAT d=b128 scales
SiLU(gate) * up per block of 128 channels, so a kept block is a whole quantization block); neuron score includes the
down-projection column norm; eval = quality_diag-style bits per original byte on 4K and 8K unpacked event segments with
static int-file K/V steps (seed_code.fixed_kv_grids, seed_code.fwd packing), Fig. 2a weighting, instead of GB-stream
splice_damage at 16K / 32K.

Neuron stats: the down_proj input a = SiLU(gate) * up (after d=b128 rounding, what down sees), under v19's QAT, over
training events: random units of v19's heal data cache, spliced (B) and pair-packed as in training (seed_code primers).
Criteria per neuron j of a layer:
  mag     mean|a_j| * ||W_down[:, j]||   (the asked criterion)
  energy  mean a_j^2                     (plain activation energy)
  act     mean|a_j|                      (mlp_prune.py's criterion)
Permutation: each layer's neurons are reordered by score, descending (gate / up rows and down columns together), so that
dropping trailing 128-blocks keeps the top neurons. With d=b128 the reorder alone changes which neurons share a quantization
block, so the "perm" arm (24 blocks, reordered, nothing dropped) is measured against ref.

  stats                 -> results/mlp_block/stats.pt (+ stats_meta.json)
  scan                  per-layer sensitivity on a sample (every SAMPLE_K-th 8K segment): layer i alone at 24 - k blocks,
                        k in SCAN_K, mag criterion -> scan.json; also the criteria at u20 / u18 on the sample
  full ARM [ARM ...]    4K and 8K bits on all four sets -> full_<ARM>.json
  table                 -> summary.json (tables printed)
  write ARM OUT         permuted / pruned merged checkpoint at OUT (heal start)
Arms: ref, perm, <crit>_u<blocks> (uniform), g<blocks> (greedy budget from scan.json, mag), s<layer>_<k> (scan arms).
Run (1 GPU): slurm_scripts/il02_mlpw.sbatch (RUNS lines)
Jobs (2026-12-12 ET): 2679076 (stats, scan, full ref; cancelled after ref), 2679119 (full energy_u20 energy_u18 mag_u20 g18,
table): 1.02 GPU-h = 0.13 node-h. Result (Fig. 2a delta at 8K, unhealed): energy_u20 +8.44%, mag_u20 +13.71%, energy_u18
+14.03%, g18 (mag, greedy on the scan) +22.38%; sample: act_u20 +11.46%, mag_u18 +22.73%, perm +0.00%. Best -4 blocks is above
the ~+6% heal bar: no-go, no start dirs written. Static-step clamp share 8.3e-5 (ref) vs 7.7e-5 (pruned): no recalibration.
"""
import json, math, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
import quality_diag as QD  # noqa: E402
import seed_code as SC  # noqa: E402

OUT = ROOT / "data/benchmarks/results/mlp_block"
MODEL = SC.MODEL
CACHE = SC.CACHE
NL, FF, D, BLK = 14, 3072, 1024, 128
NB = FF // BLK
SETS = QD.SETS
SEGS = [4096, 8192]
SAMPLE_K = 12
SCAN_K = [3, 6, 9, 12]
MAC_LAYER_QKVO, MAC_LAYER_MLP, MAC_BODY = 6.29e6, 3 * D * FF, 220e6


def fig2a(b):
    return math.exp(0.75 * math.log(b["pairlogs"]) + 0.25 * math.log(b["enwik8"]))


class M:
    model = tok = pd = orig = None


def load():
    if M.model is None:
        M.model, M.tok, M.pd, spec, cfg, _ = QD.load_model(SimpleNamespace(model=MODEL, qat=None, master=None))
        M.grids = SC.fixed_kv_grids(M.model)
        M.orig = [(l.gate_up.weight.data.clone(), l.down.weight.data.clone()) for l in M.model.layers]
        assert all(l.ff == FF and l.gate_up.r == 0 for l in M.model.layers)
    return M.model


def apply(keep):
    """keep: per layer a LongTensor of neuron indices in the order to keep (None = original order, full width)."""
    m = load()
    for layer, (gu0, dn0), idx in zip(m.layers, M.orig, keep):
        if idx is None:
            gu, dn, f = gu0, dn0, FF
        else:
            idx = idx.to(gu0.device)
            gu, dn, f = torch.cat([gu0[idx], gu0[FF + idx]]), dn0[:, idx].contiguous(), len(idx)
        assert f % BLK == 0
        layer.gate_up.weight = nn.Parameter(gu, requires_grad=False)
        layer.down.weight = nn.Parameter(dn, requires_grad=False)
        layer.gate_up.outs, layer.ff = [f, f], f
    m.config["ilogs_intermediate"] = [l.ff for l in m.layers]


def scores(crit):
    st = torch.load(OUT / "stats.pt")
    out = []
    for i in range(NL):
        a1, a2 = st["abs"][i], st["sq"][i]
        wn = M.orig[i][1].float().norm(dim=0).cpu() if M.orig else st["down_norm"][i]
        out.append(dict(mag=a1 * wn, energy=a2, act=a1)[crit])
    return out


def blocks_of(arm):
    """(criterion, blocks per layer) or None for ref."""
    if arm == "ref":
        return None
    if arm == "perm":
        return "mag", [NB] * NL
    if arm[0] == "s":  # s<layer>_<k>: layer alone at NB - k
        i, k = (int(x) for x in arm[1:].split("_"))
        return "mag", [NB - k if j == i else NB for j in range(NL)]
    if arm[0] == "g":
        return "mag", greedy(NB * NL - int(arm[1:]) * NL)
    crit, u = arm.rsplit("_u", 1)
    return crit, [int(u)] * NL


def keep_of(arm):
    b = blocks_of(arm)
    if b is None:
        return [None] * NL
    crit, nb = b
    sc = scores(crit)
    return [torch.argsort(s, descending=True)[:n * BLK] for s, n in zip(sc, nb)]


def greedy(remove):
    """Blocks per layer removing `remove` blocks in all: per-layer cost curves from scan.json (Fig. 2a delta % on the sample,
    linear between the scanned k, 0 at k = 0, capped at max(SCAN_K)), greedily the cheapest next block."""
    sc = json.loads((OUT / "scan.json").read_text())["layers"]
    ks = [0] + SCAN_K
    curve = [np.interp(np.arange(max(SCAN_K) + 1), ks, [0] + [sc[str(i)][str(k)]["fig2a_pct"] for k in SCAN_K]) for i in range(NL)]
    cut = [0] * NL
    for _ in range(remove):
        cand = [(curve[i][cut[i] + 1] - curve[i][cut[i]], i) for i in range(NL) if cut[i] < max(SCAN_K)]
        _, i = min(cand)
        cut[i] += 1
    return [NB - c for c in cut]


_SEG = {}


def segs_of(name, seg, sample):
    key = (name, seg)
    if key not in _SEG:
        _SEG[key] = QD.segments(name, M.tok, seg, "ev", M.pd)
    s, nbytes = _SEG[key]
    if sample:
        s = s[::SAMPLE_K]
        return s, None
    return s, nbytes


def measure(arm, sample, segs=SEGS):
    load()
    apply(keep_of(arm))
    eos = M.tok.eos_token_id
    r = {}
    for seg in segs:
        for name in SETS:
            s, nbytes = segs_of(name, seg, sample)
            bits, _ = SC.fwd(M.model, [np.concatenate([[eos], e]) for e in s], [np.ones(len(e), bool) for e in s])
            r.setdefault(str(seg), {})[name] = dict(bits=float(sum(b.sum() for b in bits)), bytes=nbytes, segments=len(s))
    return r


def rel(r, r0):
    """{seg: {set: delta %, fig2a: delta %}} (bits ratio; on the sample there are no bytes, the ratio is the same)."""
    out = {}
    for seg in r:
        d = {s: 100 * (r[seg][s]["bits"] / r0[seg][s]["bits"] - 1) for s in SETS}
        b = {s: r[seg][s]["bits"] for s in SETS}; b0 = {s: r0[seg][s]["bits"] for s in SETS}
        d["fig2a"] = 100 * (fig2a(b) / fig2a(b0) - 1)
        out[seg] = {k: round(v, 3) for k, v in d.items()}
    return out


def cmd_stats(n_units=3000, T=32768):
    import pickle
    from ilogs_research.finetune import pairs as PP
    from ilogs_research.finetune.splice import row_tokens
    from ilogs_research.finetune.train import FileCorpus
    m = load()
    eos = M.tok.eos_token_id
    c = pickle.loads(Path(CACHE).read_bytes())
    corpus, units = FileCorpus(c["files"], c["counts"]), c["units"]
    rng = np.random.default_rng(1)
    pick = rng.choice(np.flatnonzero(units[:, 2] >= 256), n_units, replace=False)
    grid = PP.PairDict(QD.DICT)
    spl = dict(mode="B", rate=1.0, seed=45, ctx=16384, m_far=64)
    evs, src = [], []
    for ui in pick:
        t2 = row_tokens(corpus, units, [int(ui)], spl)[0][0]
        ev, _ = grid.pack(np.asarray(t2, np.int64))
        evs.append(ev[:8192]); src.append(c["files"][int(units[ui][0])][0])
    acc1 = [torch.zeros(FF, dtype=torch.float64, device="cuda") for _ in range(NL)]
    acc2 = [torch.zeros(FF, dtype=torch.float64, device="cuda") for _ in range(NL)]
    valid = [None]

    def hook(i):
        def f(mod, inp):
            a = inp[0].reshape(-1, FF)[valid[0]].float()
            acc1[i].add_(a.abs().sum(0).double()); acc2[i].add_(a.pow(2).sum(0).double())
        return f
    hooks = [l.down.register_forward_pre_hook(hook(i)) for i, l in enumerate(m.layers)]
    rows, cur, used = [], [], 0
    for e in evs:
        if used + len(e) + 1 > T:
            rows.append(cur); cur, used = [], 0
        cur.append(e); used += len(e) + 1
    rows.append(cur)
    n = 0
    for row in rows:
        ids = np.full(T, eos, np.int64); pos = np.zeros(T, np.int64); doc = np.zeros(T, np.int32)
        o = 0
        for k, e in enumerate(row):
            ids[o + 1:o + 1 + len(e)] = e; pos[o:o + len(e) + 1] = np.arange(len(e) + 1); doc[o:o + len(e) + 1] = k
            o += len(e) + 1
        doc[o:] = len(row); pos[o:] = np.arange(T - o)
        v = np.zeros(T, bool); v[:o] = True
        valid[0] = torch.from_numpy(v).cuda()
        with torch.no_grad():
            ids_t, pos_t, doc_t = (torch.from_numpy(x)[None].cuda() for x in (ids, pos, doc))
            m.hidden(ids_t, pos_t, m.make_mask(doc_t, T, pos_t))
        n += o
    for h in hooks:
        h.remove()
    torch.save(dict(abs=torch.stack([(a / n).float().cpu() for a in acc1]), sq=torch.stack([(a / n).float().cpu() for a in acc2]),
                    down_norm=torch.stack([dn.float().norm(dim=0).cpu() for _, dn in M.orig])), OUT / "stats.pt")
    srcs = dict(zip(*[x.tolist() for x in np.unique(src, return_counts=True)]))
    (OUT / "stats_meta.json").write_text(json.dumps(dict(model=MODEL, cache=CACHE, units=len(evs), positions=n, rows=len(rows),
                                                         splice=spl, pairs=QD.DICT, sources=srcs,
                                                         note="down_proj input after QAT d=b128, v19 QAT on, train-mode splice B + pair packing"), indent=1) + "\n")
    print("stats", len(evs), "units", n, "positions", len(rows), "rows", flush=True)


def cmd_scan():
    f = OUT / "scan.json"
    res = json.loads(f.read_text()) if f.exists() else dict(sample_every=SAMPLE_K, seg=8192, layers={}, criteria={})
    t0 = time.time()
    if "ref" not in res:
        res["ref"] = measure("ref", True, [8192])
    r0 = res["ref"]
    for i in range(NL):
        for k in SCAN_K:
            d = res["layers"].setdefault(str(i), {})
            if str(k) in d:
                continue
            r = measure(f"s{i}_{k}", True, [8192])
            d[str(k)] = dict(rel(r, r0)["8192"], fig2a_pct=rel(r, r0)["8192"]["fig2a"])
            f.write_text(json.dumps(res, indent=1) + "\n")
        print("layer", i, {k: res["layers"][str(i)][str(k)]["fig2a_pct"] for k in SCAN_K}, round(time.time() - t0), flush=True)
    for arm in ["perm", "mag_u20", "energy_u20", "act_u20", "mag_u18", "energy_u18", "act_u18", "g18"]:
        if arm not in res["criteria"]:
            res["criteria"][arm] = dict(rel(measure(arm, True, [8192]), r0)["8192"], blocks=blocks_of(arm)[1])
            f.write_text(json.dumps(res, indent=1) + "\n")
            print(arm, res["criteria"][arm], flush=True)
    res["clamp"] = clamp_check(["ref", "mag_u18", "g18"])
    res["seconds"] = round(time.time() - t0)
    f.write_text(json.dumps(res, indent=1) + "\n")


def clamp_check(arms):
    """Share of static-step (n = x1 / x2, a) inputs clamped at +-127 steps, per arm on the sample (8K): do the static steps need
    recalibration after pruning? (d = b128 is dynamic per block: nothing to recalibrate.)"""
    from ilogs_research.finetune import qwen3 as Q
    orig = Q.static_grid
    cnt = {}

    def sg(x, log2s):
        s = 2.0 ** float(log2s)
        cnt["n"] = cnt.get("n", 0) + x.numel(); cnt["c"] = cnt.get("c", 0) + int((x.detach().abs() > 127.5 * s).sum())
        return orig(x, log2s)
    Q.static_grid = sg
    out = {}
    try:
        for arm in arms:
            cnt.clear()
            measure(arm, True, [8192])
            out[arm] = cnt["c"] / max(cnt["n"], 1)
    finally:
        Q.static_grid = orig
    print("clamp", out, flush=True)
    return out


def cmd_full(arms):
    for arm in arms:
        f = OUT / f"full_{arm}.json"
        if f.exists():
            continue
        t0 = time.time()
        r = measure(arm, False)
        b = blocks_of(arm)
        f.write_text(json.dumps(dict(arm=arm, model=MODEL, blocks=None if b is None else b[1], criterion=None if b is None else b[0],
                                     kv_grids="seed_code.fixed_kv_grids (int file steps)", qat="checkpoint ilogs_qat (static x1/x2/a steps, d=b128)",
                                     res=r, seconds=round(time.time() - t0)), indent=1) + "\n")
        print(arm, {s: {k: round(v["bits"] / v["bytes"], 5) for k, v in r[s].items()} for s in r}, round(time.time() - t0), flush=True)


def cmd_table():
    ref = json.loads((OUT / "full_ref.json").read_text())["res"]
    rows = []
    for f in sorted(OUT.glob("full_*.json")):
        d = json.loads(f.read_text())
        nb = d["blocks"] or [NB] * NL
        saved = 3 * D * BLK * sum(NB - x for x in nb)
        rows.append(dict(arm=d["arm"], criterion=d["criterion"], blocks=nb,
                         bpb={s: {k: v["bits"] / v["bytes"] for k, v in d["res"][s].items()} for s in d["res"]},
                         delta_pct=rel(d["res"], ref), macs_saved_per_event=saved, macs_saved_pct_body=round(100 * saved / MAC_BODY, 2),
                         mlp_width_cut_pct=round(100 * (1 - sum(nb) / (NB * NL)), 2)))
    for r in rows:
        f2 = r["delta_pct"]["8192"]["fig2a"]
        r["fig2a_pct_per_pct_body_macs_8k"] = round(f2 / r["macs_saved_pct_body"], 3) if r["macs_saved_pct_body"] else None
    sc = json.loads((OUT / "scan.json").read_text()) if (OUT / "scan.json").exists() else None
    out = dict(model=MODEL, metric="bits % vs v19 (kvw16_B), quality_diag sets, unpacked event segments of 4,096 / 8,192 events, "
               "static int-file K/V steps; fig2a = geometric 3/4 PairLogs + 1/4 enwik8", rows=rows,
               macs=dict(body_per_event=MAC_BODY, mlp_per_layer=MAC_LAYER_MLP, per_block_per_layer=3 * D * BLK),
               scan=sc)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{'arm':12} {'cut%':>5} {'MMAC':>6} " + " ".join(f"{s[:6]+'_'+str(g//1024)+'k':>10}" for g in SEGS for s in SETS + ['fig2a']))
    for r in rows:
        print(f"{r['arm']:12} {r['mlp_width_cut_pct']:5.1f} {r['macs_saved_per_event'] / 1e6:6.1f} " +
              " ".join(f"{r['delta_pct'][str(g)][s]:10.3f}" for g in SEGS for s in SETS + ['fig2a']))
    if sc:
        print("scan (fig2a % on sample, layer alone at 24-k blocks):")
        for i in range(NL):
            print(i, [sc["layers"][str(i)][str(k)]["fig2a_pct"] for k in SCAN_K])
        for a, v in sc["criteria"].items():
            print(a, {k: v[k] for k in SETS + ["fig2a"]}, v["blocks"])
        print("clamp", sc.get("clamp"))


def cmd_write(arm, out):
    from ilogs_research.finetune import qwen3 as Q
    load()
    apply(keep_of(arm))
    Q.merge_and_save(M.model, MODEL, out)
    c2 = json.loads((Path(out) / "config.json").read_text())
    print("wrote", out, c2.get("ilogs_intermediate"), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "stats":
        cmd_stats()
    elif cmd == "scan":
        cmd_scan()
    elif cmd == "full":
        cmd_full(rest)
    elif cmd == "table":
        cmd_table()
    elif cmd == "write":
        cmd_write(*rest)
