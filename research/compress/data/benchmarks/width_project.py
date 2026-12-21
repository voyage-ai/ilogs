"""Narrower students by residual-stream projection (SliceGPT-style, one global basis), from v18wd_long (2026-12-10).

Why: the speed plan (25-30 min/GB unzip vs 1.74 h) may need a narrower model (hidden 1024 -> 768, 10 layers in Fable's plan).
This measures what a width cut costs before and after a short heal.

Method (all in float64, saved as bf16 / used under the checkpoint's own QAT forward):
  1. stats: v18wd_long under its QAT on ROWS = 40 packed heal-mix rows of T = 16,512 tokens (v18wd_long's data cache, plain rows:
     about 660K tokens, as mlp_prune.py). Hooks collect (a) the residual stream at the 37 RMSNorm inputs (both norms of the
     18 layers + the final norm), each token normalised to RMS 1 (what the norm sees), summed into one covariance C;
     (b) per MLP channel mean |silu(gate) * up| (mlp_prune.py's score); (c) per query head the mean norm of its
     contribution to the residual, |a_h W_o[:, h]^T|.
  2. basis: U = top-d eigenvectors of C. Inside span(U) the basis is free, so it is rotated to diagonalise U^T diag(g_f) U
     (g_f the final-norm gain): Q = U V, Lambda diagonal. The tied head then needs no extra matrix (logits use E Q).
  3. fold + project: every RMSNorm gain g is folded into the linear layer that reads it, and a new diagonal gain s (the RMS
     of g along each new axis, times sqrt(1024 / d) for the norm's mean over d instead of 1,024 dims) is put back so the
     int8 GEMM inputs keep a similar range:  W_in' = W_in diag(g) Q diag(1 / |g Q_j|)  (q, k, v, gate, up),
     s = sqrt(1024 / d) |g Q_j|;  writers W_out' = Q^T W_out (o, down);  embedding E' = E Q (tied: also the head);
     final norm gain = sqrt(1024 / d) Lambda. Exact for d = 1024 (the 'r1024' arm checks it).
  4. heads (arms f*): GQA groups (1 KV head + its 2 query heads) are kept whole, the top nkv' = 8 d / 1024 groups of each layer
     by the summed contribution norm of their query heads; rows of q / k / v and columns of o follow; q / k norms (per
     head, head_dim 128 unchanged) stay. Pruning rather than merging pairs: the kept heads stay exact (no averaged
     keys / RoPE-incompatible mixing), KV cache and the per-layer int8 steps of a / k / v stay valid, and the heal can
     recover the lost heads' work; merging two heads' q/k is not exact either because the scores are bilinear.
  5. MLP (arms m*, f*): the top 3 d channels by score (mlp_prune.py).

Arms: ref (v18wd_long as loaded), r1024 (fold + full-rank rotation: exactness check), h<d> (hidden only: 16 / 8 heads,
MLP 3,072), m<d> (hidden + MLP 3 d), f<d> (hidden + heads + MLP 3 d), d in 896, 768, 640, 512.
GB-stream bits: splice_damage.py (marker B, gb_archive dedup, bpb_gb_llm) at S = 8K on heldout_agent / heldout_syslog.

  stats                 STATS (/data20) + results/width/stats_meta.json
  run ARM [ARM ...]     results/width/damage_<ARM>_B.json (skips existing)
  write ARM OUT         a projected merged checkpoint (int8 weights + model_int8.safetensors) at OUT
  table                 results/width/width_v18wd_long.json + printed table (bits, MACs, int8 weight bytes, KV bytes)
Run: slurm_scripts/il02_width.sbatch (CMD=stats|run|write|table, ARMS=...)

Result (2026-12-10, results/width_v18wd_long.json): r1024 +0.2% (the fold is exact up to int8 / bf16 rounding); untrained f768
+71% agent / +38% syslog; the 500-step heal of f768 (w768f_probe: KD v18wd_long, 8K cuts, lr 3e-5 cosine) reaches +22.7 / +10.9%
at step 250 and +21.3 / +10.4% at step 500, i.e. it flattens. Extrapolated to 7.5K steps (layer-drop calibration v18wc -> v18wd:
-25% of the gap per doubling of steps from 2.5K to 5K, an optimistic rate for this run): about +7% agent / +3.4% syslog at best,
+17% / +8.5% at the probe's own rate. No-go at d = 768 for the +3% bar with this recipe.
Follow-up w768fe_probe (embedding / head trained too, lr 1e-4, 1,000 steps): +15.7 / +7.9% at step 500, +13.3 / +6.4% at 1,000
(still falling, about -15% of the gap per doubling; 7.5K extrapolation about +6 to +9% agent). Misses the +8% agent bar at 1,000: width is dropped.
"""
import json, math, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODEL = "/data20/chandan.singh/runs/lp03_ft/v18wd_long/merged"
CACHE = "/data20/chandan.singh/runs/lp03_ft/data_cache/c8b1ca76082f4f6c.pkl"  # v18wd_long's data cache (log.jsonl event data_cache)
OUT = ROOT / "data/benchmarks/results/width"
STATS = Path("/data20/chandan.singh/runs/lp03_ft/width_stats/stats.pt")  # 8 MB (C, scores): kept off /data
NL, D, FF, NH, NKV, HD, ROWS, T = 18, 1024, 3072, 16, 8, 128, 40, 16512
VROWS = 151680  # int head rows (151,669 coded + marker, padded to 64)
DS = (896, 768, 640, 512)


def arm_spec(arm):
    """-> (d, kv heads per layer, MLP width) or None for ref."""
    if arm == "ref":
        return None
    if arm == "r1024":
        return D, NKV, FF
    d = int(arm[1:])
    return d, (NKV * d // D if arm[0] == "f" else NKV), (3 * d if arm[0] in "mf" else FF)


def stats():
    import pickle
    import torch
    from ilogs_research.finetune import data as Dd, qwen3 as Q
    from ilogs_research.finetune.train import FileCorpus
    from ilogs_research.finetune import prepare as P
    cfg = json.loads((Path(MODEL) / "config.json").read_text())
    c = pickle.loads(Path(CACHE).read_bytes())
    corpus, units = FileCorpus(c["files"], c["counts"]), c["units"]
    rows = [r for _, rs in c["batches"] for r in rs if int(units[r, 2].sum()) + len(r) <= T][:ROWS]
    eos = P.tokenizer(MODEL).eos_token_id
    m = Q.load(MODEL, 0, 0, torch.device("cuda"), attn="fa4")
    spec = ",".join(f"{k}={v}" for k, v in cfg.get("ilogs_qat", {}).items())
    Q.embed_qat(m, dict(x.split("=") for x in spec.split(","))["e"])
    Q.set_qat(spec)
    Q.MAX_UNIT = 32769
    dev = "cuda"
    C = torch.zeros(D, D, dtype=torch.float64, device=dev)
    mlp = [torch.zeros(FF, dtype=torch.float64, device=dev) for _ in range(NL)]
    head = [torch.zeros(NH, dtype=torch.float64, device=dev) for _ in range(NL)]
    Cpt = torch.zeros(2 * NL + 1, dtype=torch.float64, device=dev)  # trace share per hook point (sanity)

    def cov_hook(j):
        def f(mod, inp):
            x = inp[0].reshape(-1, D).float()
            n = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
            C.add_((n.T @ n).double())
            Cpt[j] += n.pow(2).sum().double()
        return f

    def mlp_hook(i):
        def f(mod, inp):
            mlp[i].add_(inp[0].reshape(-1, mod.weight.shape[1]).float().abs().sum(0).double())
        return f

    def head_hook(i):
        def f(mod, inp):
            a = inp[0].reshape(-1, NH, HD).float()
            W = mod.weight.float().view(D, NH, HD)
            for h in range(NH):
                head[i][h] += (a[:, h] @ W[:, h].T).norm(dim=-1).sum().double()
        return f

    hooks = []
    for i, l in enumerate(m.layers):
        hooks += [l.input_layernorm.register_forward_pre_hook(cov_hook(2 * i)), l.post_attention_layernorm.register_forward_pre_hook(cov_hook(2 * i + 1)),
                  l.down.register_forward_pre_hook(mlp_hook(i)), l.o.register_forward_pre_hook(head_hook(i))]
    hooks.append(m.norm.register_forward_pre_hook(cov_hook(2 * NL)))
    ntok = 0
    for r in rows:
        ids, pos, doc, lab = Dd.make_row(corpus, units, r, T, eos)
        ids_t, pos_t, doc_t = (torch.from_numpy(x)[None].cuda() for x in (ids, pos, doc))
        with torch.no_grad():
            m.hidden(ids_t, pos_t, m.make_mask(doc_t, T, pos_t))
        ntok += T
    for h in hooks:
        h.remove()
    real = int(sum(units[r, 2].sum() + len(r) for r in rows))
    STATS.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(C=(C / (ntok * (2 * NL + 1))).cpu(), mlp=torch.stack([(a / ntok).float().cpu() for a in mlp]),
                    head=torch.stack([(a / ntok).float().cpu() for a in head])), STATS)
    (OUT / "stats_meta.json").write_text(json.dumps(dict(model=MODEL, cache=CACHE, rows=len(rows), T=T, tokens=ntok, real_tokens=real, qat=spec,
                                                         hook_points=2 * NL + 1), indent=1) + "\n")
    print("stats", len(rows), "rows,", real, "real tokens", flush=True)


def basis(d, gf):
    """Q [1024, d] (float64): top-d PCA directions of the normalised residual, rotated so that Q^T diag(gf) Q is diagonal."""
    import torch
    C = torch.load(STATS)["C"].double()
    ev, U = torch.linalg.eigh(C)
    U = U[:, torch.argsort(ev, descending=True)[:d]]
    lam, V = torch.linalg.eigh(U.T @ torch.diag(gf.double().cpu()) @ U)
    return U @ V, lam, float(ev.sort(descending=True).values[:d].sum() / ev.sum())


def project(m, arm):
    """Apply arm to a loaded Qwen3LoRA (r = 0) in place; returns m."""
    import torch
    import torch.nn as nn
    sp = arm_spec(arm)
    if sp is None:
        return m
    d, nkv, ff = sp
    st = torch.load(STATS)
    dev = m.embed.device
    P = lambda t: nn.Parameter(t.to(torch.bfloat16).contiguous(), requires_grad=False)  # noqa: E731
    Qm, lam, var = basis(d, m.norm.weight.float())
    Qm = Qm.to(dev)
    sc = math.sqrt(D / d)
    with torch.no_grad():
        m.embed = P(m.embed.double() @ Qm)
        m.norm.weight = P(sc * lam.to(dev))
        for i, L in enumerate(m.layers):
            # heads: keep whole GQA groups by summed query-head contribution norm
            grp = NH // L.nkv
            hs = st["head"][i].view(L.nkv, grp).sum(-1)
            kg = torch.argsort(hs, descending=True)[:nkv].sort().values.tolist()
            qh = [g * grp + j for g in kg for j in range(grp)]
            qrows = torch.tensor([h * HD + t for h in qh for t in range(HD)], device=dev)
            kvrows = torch.tensor([g * HD + t for g in kg for t in range(HD)], device=dev)
            Wq, Wk, Wv = L.qkv.weight.split([L.nh * HD, L.nkv * HD, L.nkv * HD])
            Wq, Wk, Wv, Wo = Wq[qrows], Wk[kvrows], Wv[kvrows], L.o.weight[:, qrows]
            # MLP channels
            ch = torch.argsort(st["mlp"][i], descending=True)[:ff].sort().values.to(dev)
            Wg, Wu = L.gate_up.weight.split([L.ff, L.ff])
            Wg, Wu, Wd = Wg[ch], Wu[ch], L.down.weight[:, ch]

            def fold(norm, Ws):
                g = norm.weight.double()
                GQ = g[:, None] * Qm  # diag(g) Q
                r = GQ.pow(2).sum(0).sqrt().clamp(min=1e-12)  # |g Q_j|
                norm.weight = P(sc * r)
                return [W.double() @ GQ / r for W in Ws]
            Wq, Wk, Wv = fold(L.input_layernorm, [Wq, Wk, Wv])
            Wg, Wu = fold(L.post_attention_layernorm, [Wg, Wu])
            L.qkv.weight = P(torch.cat([Wq, Wk, Wv]))
            L.o.weight = P(Qm.T @ Wo.double())
            L.gate_up.weight = P(torch.cat([Wg, Wu]))
            L.down.weight = P(Qm.T @ Wd.double())
            L.nh, L.nkv, L.ff = len(qh), nkv, ff
            L.qkv.outs, L.o.outs, L.gate_up.outs, L.down.outs = [len(qh) * HD, nkv * HD, nkv * HD], [d], [ff, ff], [d]
    m.config.update(hidden_size=d, intermediate_size=ff, num_attention_heads=2 * nkv, num_key_value_heads=nkv)
    m.config.pop("ilogs_intermediate", None)
    m.config.pop("ilogs_kv_heads", None)
    m.width_meta = dict(arm=arm, d=d, nkv=nkv, nh=2 * nkv, ff=ff, var_kept=round(var, 5))
    print("projected", m.width_meta, flush=True)
    return m


def damage(arm, args):
    sys.path.insert(0, str(ROOT / "data/benchmarks"))
    import splice_damage as SD
    load = SD.Q.load
    SD.Q.load = lambda *a, **k: project(load(*a, **k), arm)
    sys.argv = ["splice_damage.py"] + args
    SD.main()


def run(arms):
    for arm in arms:
        if (OUT / f"damage_{arm}_B.json").exists():
            print("skip", arm, flush=True)
            continue
        subprocess.run([sys.executable, __file__, "_damage", arm, "--model", MODEL, "--name", arm, "--marker", "B", "--S", "8192",
                        "--out", str(OUT)], check=False)


def costs(d, nh, nkv, ff, nl=NL):
    """Per token: linear MACs (layers + int8 head over VROWS rows), attention MACs per visible key per layer (QK + PV),
    int8 weight bytes (layers + tied embedding), KV bytes per key per layer (int8 K and V)."""
    layer = d * (nh + 2 * nkv) * HD + nh * HD * d + 3 * d * ff
    return dict(mac_linear=nl * layer + VROWS * d, mac_attn_per_key_layer=2 * nh * HD, weight_bytes=nl * layer + VROWS * d,
                kv_bytes_per_key_layer=2 * nkv * HD)


def write(arm, out):
    import torch
    from ilogs_research.finetune import qwen3 as Q
    cfg = json.loads((Path(MODEL) / "config.json").read_text())
    m = project(Q.load(MODEL, 0, 0, torch.device("cuda"), attn="fa4"), arm)
    Q.set_qat(",".join(f"{k}={v}" for k, v in cfg.get("ilogs_qat", {}).items()) or None)  # w=int8: also model_int8.safetensors
    Q.merge_and_save(m, MODEL, out)
    c2 = json.loads((Path(out) / "config.json").read_text())
    c2["ilogs_width"] = dict(m.width_meta, source=MODEL, method="data/benchmarks/width_project.py")
    (Path(out) / "config.json").write_text(json.dumps(c2, indent=2))
    assert c2["hidden_size"] == m.width_meta["d"] and c2.get("ilogs_windows") == cfg.get("ilogs_windows"), c2
    print("wrote", out, {k: c2[k] for k in ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads")}, flush=True)


def probe(ref):
    """The 500-step heal of f768 (w768f_probe) at 8K vs v18wd_long, and the layer-drop calibration (v18wc -> v18wd, 16K)."""
    pct = lambda d, r, s, S: round(100 * (d["sets"][s][S]["bpb_gb_llm"] / r["sets"][s][S]["bpb_gb_llm"] - 1), 2)  # noqa: E731
    sets = ("heldout_agent", "heldout_syslog")
    out = dict(run="/data20/chandan.singh/runs/lp03_ft/w768f_probe", steps={})
    for st, tag in ((0, "f768"), (250, "w768f_probe_merged_step250"), (500, "w768f_probe_merged")):
        f = OUT / f"damage_{tag}_B.json"
        if f.exists():
            out["steps"][st] = {s.split("_")[1]: pct(json.loads(f.read_text()), ref, s, "8192") for s in sets}
    out["full_embed"] = dict(run="/data20/chandan.singh/runs/lp03_ft/w768fe_probe", recipe="full FT incl. the tied embedding / head (train.py --train-embed), lr 1e-4 cosine, warmup 50, 1,000 steps",
                             steps={0: out["steps"].get(0)})
    for st, tag in ((500, "w768fe_probe_merged_step500"), (1000, "w768fe_probe_merged")):
        f = OUT / f"damage_{tag}_B.json"
        if f.exists():
            out["full_embed"]["steps"][st] = {s.split("_")[1]: pct(json.loads(f.read_text()), ref, s, "8192") for s in sets}
    V = ROOT / "data/benchmarks/results/v15_splice"
    wc = json.loads((V / "damage_v18wc_B.json").read_text())
    cal = {0: json.loads((OUT.parent / "v18_kv/layerdrop/damage_d3_16_B.json").read_text()), 2500: json.loads((V / "damage_v18wdmid2500_B.json").read_text()),
           5000: json.loads((V / "damage_v18wd_B.json").read_text())}
    out["layerdrop_calibration_16k"] = dict(what="v18wc minus stored layers 3, 16 (untrained), healed 5,000 steps (v18wd_heal: lr 3e-5 cosine, KD v18wc): GB bits % vs v18wc at 16K",
                                            steps={st: {s.split("_")[1]: pct(d, wc, s, "16384") for s in sets} for st, d in cal.items()})
    return out


def table():
    ref = json.loads((OUT / "damage_ref_B.json").read_text())
    rows = []
    c0 = costs(D, NH, NKV, FF)
    for f in sorted(OUT.glob("damage_*_B.json")):
        arm = f.name[len("damage_"):-len("_B.json")]
        if arm.startswith("w768"):
            continue  # the healed probe (probe section below)
        dd = json.loads(f.read_text())
        sp = arm_spec(arm) or (D, NKV, FF)
        c = costs(sp[0], 2 * sp[1], sp[1], sp[2])
        bits = {s.split("_")[1]: round(100 * (dd["sets"][s]["8192"]["bpb_gb_llm"] / ref["sets"][s]["8192"]["bpb_gb_llm"] - 1), 2) for s in dd["sets"]}
        rows.append(dict(arm=arm, d=sp[0], q_heads=2 * sp[1], kv_heads=sp[1], ff=sp[2], bits_pct_8k=bits,
                         bpb_gb_llm_8k={s: dd["sets"][s]["8192"]["bpb_gb_llm"] for s in dd["sets"]}, **c,
                         rel={k: round(c[k] / c0[k], 4) for k in c}))
    order = {"ref": 0, "r1024": 1}
    rows.sort(key=lambda r: (order.get(r["arm"], 2), -r["d"], "hmf".index(r["arm"][0]) if r["arm"][0] in "hmf" else 0))
    (OUT.parent / "width_v18wd_long.json").write_text(json.dumps(dict(
        model=MODEL, metric="GB-stream bits % vs v18wd_long at S 8K (splice_damage.py marker B, deduped, bpb_gb_llm), untrained projection",
        costs="per token: mac_linear = 18 layers + int8 head (151,680 rows); weight_bytes int8 (layers + tied embedding); attention MACs and KV bytes per visible key per layer",
        rows=rows, probe=probe(ref)), indent=1) + "\n")
    print(f"{'arm':6} {'d':>5} {'qh/kv':>6} {'ff':>5} {'agent%':>8} {'syslog%':>8} {'MAC_lin M':>10} {'wbytes MB':>10} {'KV B/key/l':>10}")
    for r in rows:
        print(f"{r['arm']:6} {r['d']:5} {r['q_heads']:>3}/{r['kv_heads']:<2} {r['ff']:5} {r['bits_pct_8k']['agent']:8.2f} {r['bits_pct_8k']['syslog']:8.2f} "
              f"{r['mac_linear'] / 1e6:10.1f} {r['weight_bytes'] / 1e6:10.1f} {r['kv_bytes_per_key_layer']:10}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "stats":
        stats()
    elif cmd == "run":
        run(sys.argv[2:])
    elif cmd == "_damage":
        damage(sys.argv[2], sys.argv[3:])
    elif cmd == "write":
        write(sys.argv[2], sys.argv[3])
    elif cmd == "table":
        table()
