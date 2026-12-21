"""V4 probe (il02-v4): bit cost of 4-bit V cache values on v19 = kvw16_B with no healing. Measurement only, no training.

Today V is int8 with one static power-of-two step per layer and channel (QAT v=s8; the int file's steps, 2^ev with
ev = pow2_exp(stats v)). Here the float QAT forward (quality_diag.py's scoring: one unpacked segment per forward, [EOS]
first, markers inputs only, p4096_a1bg events) runs with every K / V step fixed to the int file's (seed_code.fixed_kv_grids,
so scores do not depend on the batch) and V replaced on chosen layers by:
  a16     V4 per channel, step = int8 step x 16 (covers the int8 range), values in [-7, 7]
  amse    V4 per channel, step = int8 step x 2^j, j in 0..6 per channel minimising the V MSE on calibration data, [-7, 7]
  amse8   as amse with values in [-8, 7]
  g       V4 with groups like the K4 keys (intv4_k4_draft / qwen3.k4_ints): X = V on the int8 step with 8 more fraction bits,
          then per (token, KV head) one exponent E and per 32 channels one uint8 multiplier m, values in [-7, 7]
on layers 3 and 10 (the long-window layers, "L310") or on all 14 ("all"). K stays int8 (k=c8).
Calibration (amse): 32 training units of kvw16_B's heal data cache (never the eval sets), spliced and packed as in training,
up to 8,192 events each.
Metric: bits per original byte per set; Fig. 2a weighting = geometric mean, 3/4 PairLogs + 1/4 enwik8; % vs the reference
(int8 V, same fixed steps). Stop rule (ilogs-main): > +1% unhealed -> STOP for that variant.
Bytes: V bytes read per decode step (every cached slot of every layer and KV head: windows + 4 sinks, per-KV-head windows on
layers 3 / 10), int8 = 128 B per slot and head; V4 = 64 B; g = 64 + 4 m + 1 E = 69 B (as the K4 keys); per-channel steps are
static (1 byte per channel and layer in the model file, nothing per slot).
Run (1 GPU): slurm_scripts/il02_v4_probe.sbatch (v4_probe.py run --seg 8192 [--variants ...]); CPU: v4_probe.py bytes | summary
Writes data/benchmarks/results/v4/.
"""
import argparse, json, math, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
OUT = ROOT / "data/benchmarks/results/v4"
MODEL = "/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged"
INT = "/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors"
CACHE = "/data20/chandan.singh/runs/lp03_ft/data_cache/f227608b52fe6b2b.pkl"  # kvw16_B's heal data
SETS = ["enwik8", "pairlogs", "agent", "syslog"]
LONG = [3, 10]
JS = list(range(7))
VARIANTS = ["ref", "a16_L310", "amse_L310", "g_L310", "a16_all", "amse_all", "g_all", "amse8_L310"]
_LAYER = [None]
STATE = dict(mode={}, j=None, cal=None)  # mode: {layer: kind}; j: [layers, 2 ranges, C] chosen shifts; cal: error sums


def install(model):
    """qwen3.int_grid with the int file's fixed steps (seed_code.fixed_kv_grids) and the V4 variants on STATE['mode'] layers."""
    from safetensors import safe_open
    from ilogs_research.finetune import qwen3 as Q
    from ilogs_research.finetune.intv2_tools import pow2_exp
    with safe_open(INT, "pt") as f:
        stats = json.loads(f.metadata()["ilogs"])["stats"]
    assert len(stats) == len(model.layers)
    steps = [(2.0 ** int(pow2_exp(s["kc"])), torch.pow(2.0, pow2_exp(torch.tensor(s["v"])).float()).cuda()) for s in stats]
    orig = Q.int_grid

    def grid(x, n=127, dims=None):
        i = _LAYER[0]
        if i is None or dims not in (None, (0, 1)):
            return orig(x, n, dims)
        sk, sv = steps[i]
        d = x.detach().float()
        if dims is None:
            return (torch.round(d / sk).clamp(-n, n) * sk).to(x.dtype) + (x - x.detach())
        sv = sv.reshape(1, 1, *sv.shape).to(x.device)  # [1, 1, H, D]
        if STATE["cal"] is not None:  # accumulate per-channel V4 squared error for each shift j and range
            for r, lo in enumerate((-7, -8)):
                for j in JS:
                    s = sv * 2.0 ** j
                    e = (torch.round(d / s).clamp(lo, 7) * s - d).pow(2).sum((0, 1))
                    STATE["cal"][i, r, j] += e.double()
        kind = STATE["mode"].get(i)
        if kind is None:
            y = torch.round(d / sv).clamp(-n, n) * sv
        elif kind in ("a16", "amse", "amse8"):
            lo = -8 if kind == "amse8" else -7
            j = torch.full_like(sv, 4.0) if kind == "a16" else STATE["j"][i, 1 if kind == "amse8" else 0].to(x.device).reshape(sv.shape).float()
            s = sv * torch.pow(2.0, j)
            y = torch.round(d / s).clamp(lo, 7) * s
        elif kind == "g":
            X = torch.floor(d.double() * 256 / sv.double() + 0.5).clamp(-(127 << 8), 127 << 8).long()
            K4, m, E = Q.k4_ints(X)
            y = (K4 * (m << E).repeat_interleave(Q.K4_GROUP, -1)).double() * sv.double() / 256
        else:
            raise ValueError(kind)
        return y.to(x.dtype) + (x - x.detach())
    Q.int_grid = grid
    for i, layer in enumerate(model.layers):
        def pre(mod, args, i=i):
            _LAYER[0] = i
        layer.register_forward_pre_hook(pre)
    return [dict(k_log2=int(math.log2(k)), v_log2=[int(torch.log2(v).min()), int(torch.log2(v).max())]) for k, v in steps]


def calibrate(model, tok, eos, n_units=32):
    import pickle
    import quality_diag as QD
    from ilogs_research.finetune import pairs as PP
    from ilogs_research.finetune.splice import row_tokens
    from ilogs_research.finetune.train import FileCorpus
    c = pickle.loads(Path(CACHE).read_bytes())
    corpus, units = FileCorpus(c["files"], c["counts"]), c["units"]
    rng = np.random.default_rng(1)
    pick = rng.choice(np.flatnonzero(units[:, 2] >= 4096), n_units, replace=False)
    grid = PP.PairDict(QD.DICT)
    spl = dict(mode="B", rate=1.0, seed=45, ctx=16384, m_far=64)
    L, H, D = len(model.layers), model.layers[0].nkv, model.layers[0].hd
    STATE["cal"] = torch.zeros(L, 2, len(JS), H, D, dtype=torch.float64, device="cuda")
    ev_n = 0
    for ui in pick:
        ev, _ = grid.pack(np.asarray(row_tokens(corpus, units, [int(ui)], spl)[0][0], np.int64))
        ev = ev[:8192]; ev_n += len(ev)
        QD.bits_of(model, ev, eos)
    cal = STATE["cal"]; STATE["cal"] = None
    j = cal.argmin(2)  # [L, 2, H, D]
    STATE["j"] = j.reshape(L, 2, H * D).cpu()
    hist = {f"range{lo}": torch.bincount(j[:, r].flatten().cpu(), minlength=len(JS)).tolist() for r, lo in enumerate((-7, -8))}
    rel = {f"range{lo}": {str(jj): float(cal[:, r, jj].sum() / cal[:, r, 4].sum()) for jj in JS} for r, lo in enumerate((-7, -8))}
    best = {f"range{lo}": float(cal[:, r].min(1).values.sum() / cal[:, r, 4].sum()) for r, lo in enumerate((-7, -8))}
    return dict(units=len(pick), events=ev_n, j_hist=hist, mse_vs_j4_uniform=rel, mse_best_vs_a16=best)


PART_B = dict(
    k4_ab="v25k4 vs v17.4-s4k ABAB (job 2672797, 64 MB): zip GPU 65.6 -> 72.7 / 69.8 s PairLogs, 69.4 -> 73.6 / 73.9 s enwik8 "
          "(+6 to +11%); unzip was SLOWER too, not faster: unzip_s 151.5 -> 163.5 PairLogs, 192.9 -> 206.5 enwik8, steady rate "
          "127.2K -> 118.0K tok/s (the '-7.2%' in 2729e2e is the steady rate). cap_slots 2,019 -> 2,244.",
    zip_cause="engine_int_attn._iattn zip tiles (qt 64, G 2: R = 128 rows, RECOMP=1: scores computed in pass 1 and again in pass 2, "
              "lines 172-194 and 240-246) use K4V_ZIP=1 (line 333) = _k4_scores2 (lines 80-95): nibble unpack + join/permute, "
              "an int32 multiply K4 * m_g per element, split into 64 A + B and TWO 128-channel int8 dots where K8 does one "
              "(line 187). Score MMAs double and ALU work is added, twice per block, in a compute-bound kernel: k4_attn_bench "
              "(v14_int/k4_attn_bench.json) zip 3.43 -> 5.86 ms per ring layer per 16K rows; x 2 layers x ~1,060-1,100 calls "
              "per 64 MB = +5.2-5.4 s, the measured zip GPU delta. Write-side K4 pack in engine_intv3._qkrope3 (lines 186-213: "
              "per-group max, int64 divisions (2|x|+S)//(2S)) is a small extra; today K4 layers also lose _qkrope3n int32 and "
              "the QKFUSE GEMM epilogue (line 862 / 936) and the head-major cache (line 832), which did not exist at the A/B.",
    v4_zip="Per-channel static V4 (variants a) keeps the PV MMA count: V is the right operand of ph.V / pl.V (lines 288-292), "
           "and with step = int8 step x 16, V4 << 4 is exactly the int8 value (low nibble: b << 4, high: b & 0xF0, one op), "
           "so the kernel is unchanged after a 1-op unpack, done once per block (V is read only in pass 2). Other shifts j: "
           "use V4 unshifted in the MMA and apply << j per channel in the epilogue (spec change). Group V4 (variant g) "
           "puts a per-token scale inside the token reduction of P.V, so it cannot be factored out: needs m-scaled V "
           "(> int8, split into two int8 operands = 2x PV MMAs) or P x m per group (4 P tiles) -> the same failure as K4 on zip. "
           "Cheapest: zip keeps its int8 V cache holding values on the V4 grid (V4 << j), unchanged kernel, no time cost, "
           "no zip memory saving; only the decode cache packs nibbles (unpack 1 op per byte).",
)


def set_variant(v):
    if v == "ref":
        STATE["mode"] = {}
        return
    kind, where = v.split("_")
    STATE["mode"] = {i: kind for i in (LONG if where == "L310" else range(14))}


def fig2a(b):
    return math.exp(0.75 * math.log(b["pairlogs"]) + 0.25 * math.log(b["enwik8"]))


def cmd_run(a):
    import quality_diag as QD
    from ilogs_research.finetune.splice import MARKER
    model, tok, pd, spec, cfg, _ = QD.load_model(SimpleNamespace(model=MODEL, qat=None, master=None))
    eos = tok.eos_token_id
    grids = install(model)
    OUT.mkdir(parents=True, exist_ok=True)
    fj = OUT / "scores.json"
    res = json.loads(fj.read_text()) if fj.exists() else dict(model=MODEL, int_file=INT, qat=spec, kv_grids=grids, scores={})
    t0 = time.time()
    res["calibration"] = calibrate(model, tok, eos)
    torch.save(STATE["j"], OUT / "j_shifts.pt")
    print("calibration", json.dumps(res["calibration"]), round(time.time() - t0), flush=True)
    for seg in a.seg:
        segs = {s: QD.segments(s, tok, seg, "ev", pd) for s in SETS}
        for v in a.variants:
            key = f"{v}/ev{seg}"
            if key in res["scores"] and not a.force:
                continue
            set_variant(v)
            t1 = time.time()
            r = {}
            for s in SETS:
                ss, nbytes = segs[s]
                bits = sum(float(QD.bits_of(model, e, eos).sum()) for e in ss)
                r[s] = dict(bits=round(bits, 1), bytes=nbytes, bpb=bits / nbytes)
            r["fig2a_bpb"] = fig2a({s: r[s]["bpb"] for s in SETS})
            r["seconds"] = round(time.time() - t1)
            res["scores"][key] = r
            print(key, {s: round(r[s]["bpb"], 6) for s in SETS}, round(r["fig2a_bpb"], 6), r["seconds"], flush=True)
            fj.write_text(json.dumps(res, indent=1) + "\n")
    cmd_summary(a)


def v_bytes():
    """V bytes read per decode step per variant (and per-channel step metadata, static)."""
    cfg = json.loads((Path(MODEL) / "config.json").read_text())
    W, H, D, SINK = cfg["ilogs_windows"], 8, 128, 4
    hw = {(l, h): w for l, h, w, _ in cfg["ilogs_head_windows"]}
    slots = [[hw.get((l, h), W[l]) + SINK for h in range(H)] for l in range(len(W))]
    per = dict(int8=D, v4=D // 2, g=D // 2 + D // 32 + 1)
    out = dict(windows=W, head_windows=cfg["ilogs_head_windows"], sinks=SINK, kv_heads=H, head_dim=D,
               slots_per_layer=[sum(s) for s in slots], bytes_per_slot_head=per)
    ref = sum(sum(s) for s in slots) * per["int8"]
    l310 = sum(sum(slots[l]) for l in LONG)
    out["v_bytes_int8"] = ref
    out["k_bytes_int8"] = ref
    out["long_layers_share_of_v"] = l310 * per["int8"] / ref
    rows = {}
    for v in VARIANTS[1:]:
        kind, where = v.split("_")
        ls = LONG if where == "L310" else range(len(W))
        b = ref - sum(sum(slots[l]) for l in ls) * (per["int8"] - (per["g"] if kind == "g" else per["v4"]))
        rows[v] = dict(v_bytes=b, saved=ref - b, saved_pct_of_v=100 * (ref - b) / ref, saved_pct_of_kv=100 * (ref - b) / (2 * ref),
                       static_step_metadata_bytes=0 if kind == "g" else len(ls) * H * D,
                       per_slot_metadata_bytes=(D // 32 + 1) if kind == "g" else 0)
    out["variants"] = rows
    return out


def cmd_bytes(a):
    OUT.mkdir(parents=True, exist_ok=True)
    b = v_bytes()
    (OUT / "bytes.json").write_text(json.dumps(b, indent=1) + "\n")
    print(json.dumps(b, indent=1))


def cmd_summary(a):
    res = json.loads((OUT / "scores.json").read_text())
    by = v_bytes()
    S = res["scores"]
    tab = {}
    for key, r in S.items():
        v, seg = key.split("/")
        ref = S.get(f"ref/{seg}")
        if ref is None:
            continue
        pct = 100 * (r["fig2a_bpb"] / ref["fig2a_bpb"] - 1)
        tab[key] = dict(per_set_pct={s: 100 * (r[s]["bpb"] / ref[s]["bpb"] - 1) for s in SETS}, fig2a_pct=pct,
                        fig2a_bpb=r["fig2a_bpb"], verdict=None if v == "ref" else ("STOP" if pct > 1 else "pass (< +1%)"),
                        v_bytes_saved_per_step=by["variants"].get(v, {}).get("saved", 0),
                        saved_pct_of_v=by["variants"].get(v, {}).get("saved_pct_of_v", 0))
    out = dict(stop_rule="> +1% Fig. 2a bits unhealed -> STOP", reference="int8 V on the int file's fixed steps (same scoring)",
               calibration=res.get("calibration"), table=tab, bytes=by, part_b=PART_B, node_h=dict(job=2678858, elapsed_min=27.7, node_h=round(27.7 / 60 / 8, 3)))
    (OUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, t in tab.items():
        print(f"{k:18s} fig2a {t['fig2a_pct']:+.3f}%  " + " ".join(f"{s} {p:+.3f}" for s, p in t["per_set_pct"].items())
              + f"  saved {t['v_bytes_saved_per_step']} B ({t['saved_pct_of_v']:.1f}% of V)  {t['verdict']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run"); p.add_argument("--seg", type=int, nargs="+", default=[8192])
    p.add_argument("--variants", nargs="+", default=VARIANTS); p.add_argument("--force", action="store_true")
    sub.add_parser("bytes"); sub.add_parser("summary")
    a = ap.parse_args()
    dict(run=cmd_run, bytes=cmd_bytes, summary=cmd_summary)[a.cmd](a)


if __name__ == "__main__":
    main()
