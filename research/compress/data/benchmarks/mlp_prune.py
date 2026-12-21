"""Untrained MLP-width probes on v18wc_long (2026-12-10): prune the MLP intermediate width (3,072) of some or all stored
layers by activation magnitude, then GB-stream bits (splice_damage.py, marker B, deduped GB stream, bpb_gb_llm) vs v18wc_long.

Channel score: mean |silu(gate) * up| per intermediate channel (the input of down_proj) over training rows of the heal
mix (v18wc_long's data cache: the first ROWS packed rows of T = 16,512 tokens, plain rows, about 2 MB of text), under the
checkpoint's QAT. A pruned layer keeps its top-f channels: those rows of gate and up and those columns of down.
Config "ilogs_intermediate" (one width per stored layer) carries the widths (qwen3.load / merge_and_save; intv3_ref build).

Arms (widths per stored layer; 20 layers, globals included):
  ref          no pruning (the same forward)
  u2560 u2048  every layer at 2,560 / 2,048
  h2560 h2048  upper half (stored 10..19) at 2,560 / 2,048
  s<i>         stored layer i alone at 2,048 (sensitivity sweep, S 16K only)
  g<n>         greedy: the n least sensitive layers (by the s<i> sweep, mean agent/syslog at 16K) at 2,048; g10 = the
               channels of u2560 (10 x 1,024 = 20 x 512) spent on the 10 least sensitive layers
Saved measures (per token, vs v18wc_long): layer GEMM FLOPs = layer weight bytes (int8; the MLP is 9.44M of 15.73M
weights per layer); total = layer weights + the full int8 head (vocab x 1,024). KV reads do not change.

  score                     results/v18_kv/mlp_prune/scores.pt (one float32 [3072] per layer)
  run ARM [ARM ...]         splice_damage on each arm -> results/v18_kv/mlp_prune/damage_<ARM>_B.json (S: 16K, + 32K for non-s arms)
  table                     results/v18_kv/mlp_prune_v18wc_long.json and the ranking (printed)
  write ARM OUT             a pruned merged checkpoint (heal start) at OUT
Run: slurm_scripts/il02_mlp_prune.sbatch (ARMS="ref u2560 ...")
"""
import json, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = "/data20/chandan.singh/runs/lp03_ft/v18wc_long/merged"
CACHE = "/data20/chandan.singh/runs/lp03_ft/data_cache/0cd9d3ea0332dfd7.pkl"  # v18wc_long's data cache (event data_cache)
OUT = ROOT / "data/benchmarks/results/v18_kv/mlp_prune"
NL, FF, D, ROWS = 20, 3072, 1024, 40
LAYER_W = 2 * 1024 * 2048 + 2 * 1024 * 1024 + 3 * 1024 * FF  # weights per layer (qkv + o + MLP)


def widths(arm):
    if arm == "ref":
        return [FF] * NL
    if arm[0] == "u":
        return [int(arm[1:])] * NL
    if arm[0] == "h":
        return [FF] * 10 + [int(arm[1:])] * 10
    if arm[0] == "s":
        return [2048 if i == int(arm[1:]) else FF for i in range(NL)]
    if arm[0] == "g":
        sens = json.loads((OUT / "sensitivity.json").read_text())  # {layer: mean bits %}, written by table
        low = sorted(range(NL), key=lambda i: sens[str(i)])[:int(arm[1:])]
        return [2048 if i in low else FF for i in range(NL)]
    raise ValueError(arm)


def prune(m, ws):
    """Keep the top-ws[i] channels (scores.pt) of layer i's MLP, in place (r = 0 or LoRA: lora_B rows / lora_A columns follow)."""
    import torch
    import torch.nn as nn
    sc = torch.load(OUT / "scores.pt")
    for i, (layer, f) in enumerate(zip(m.layers, ws)):
        if f >= layer.ff:
            continue
        idx = torch.argsort(sc[i], descending=True)[:f].sort().values.to(layer.down.weight.device)
        gu, dn, ff = layer.gate_up, layer.down, layer.ff
        with torch.no_grad():
            gu.weight = nn.Parameter(torch.cat([gu.weight[idx], gu.weight[ff + idx]]), requires_grad=False)
            dn.weight = nn.Parameter(dn.weight[:, idx].contiguous(), requires_grad=False)
            if gu.r:
                gu.lora_B = nn.Parameter(torch.cat([gu.lora_B[idx], gu.lora_B[ff + idx]]))
                dn.lora_A = nn.Parameter(dn.lora_A[:, idx].contiguous())
        gu.outs, layer.ff = [f, f], f
    m.config["ilogs_intermediate"] = [layer.ff for layer in m.layers]
    return m


def score():
    import pickle
    import torch
    sys.path.insert(0, str(ROOT))
    from ilogs_research.finetune import data as Dd, qwen3 as Q
    from ilogs_research.finetune.train import FileCorpus
    from ilogs_research.finetune import prepare as P
    cfg = json.loads((Path(MODEL) / "config.json").read_text())
    c = pickle.loads(Path(CACHE).read_bytes())
    corpus, units = FileCorpus(c["files"], c["counts"]), c["units"]
    T = 16512
    rows = [r for _, rs in c["batches"] for r in rs if int(units[r, 2].sum()) + len(r) <= T][:ROWS]  # plain rows (no long rows)
    eos = P.tokenizer(MODEL).eos_token_id
    m = Q.load(MODEL, 0, 0, torch.device("cuda"), attn="fa4")
    spec = ",".join(f"{k}={v}" for k, v in cfg.get("ilogs_qat", {}).items())
    if "e=" in spec:
        Q.embed_qat(m, dict(x.split("=") for x in spec.split(","))["e"])
    Q.set_qat(spec or None)
    Q.MAX_UNIT = 32769  # as splice_damage.py
    acc = [torch.zeros(FF, dtype=torch.float64, device="cuda") for _ in range(NL)]
    cnt = [0]
    def hook(i):
        def f(mod, inp):
            acc[i].add_(inp[0].reshape(-1, FF).float().abs().sum(0).double())  # returns None: the input is unchanged
        return f
    hooks = [l.down.register_forward_pre_hook(hook(i)) for i, l in enumerate(m.layers)]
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
    torch.save(torch.stack([(a / ntok).float().cpu() for a in acc]), OUT / "scores.pt")
    (OUT / "scores_meta.json").write_text(json.dumps(dict(model=MODEL, cache=CACHE, rows=len(rows), T=T, real_tokens=real,
                                                          qat=spec, score="mean |silu(gate) * up| per channel (down_proj input)")) + "\n")
    print("scored", len(rows), "rows,", real, "real tokens", flush=True)


def damage(ws, args):
    sys.path.insert(0, str(ROOT / "data/benchmarks"))
    import splice_damage as SD
    load = SD.Q.load
    SD.Q.load = lambda *a, **k: prune(load(*a, **k), ws)
    sys.argv = ["splice_damage.py"] + args
    SD.main()


def run(arms):
    for arm in arms:
        if (OUT / f"damage_{arm}_B.json").exists():
            print("skip", arm, flush=True)
            continue
        S = ["16384"] if arm[0] == "s" else ["16384", "32768"]
        print("arm", arm, widths(arm), flush=True)
        subprocess.run([sys.executable, __file__, "_damage", ",".join(map(str, widths(arm))), "--model", MODEL, "--name", arm,
                        "--marker", "B", "--S", *S, "--out", str(OUT)], check=False)


def table():
    ref = json.loads((OUT / "damage_ref_B.json").read_text())
    old = json.loads((ROOT / "data/benchmarks/results/v15_splice/damage_v18wc_long_B.json").read_text())  # il02-kv-dmg-v18wc_long
    V = int(json.loads((Path(MODEL) / "config.json").read_text())["vocab_size"])
    rows, sens = [], {}
    for f in sorted(OUT.glob("damage_*_B.json")):
        arm = f.name[len("damage_"):-len("_B.json")]
        if arm.startswith("wcL_") or (arm[0] == "g" and not (OUT / "sensitivity.json").exists()):
            continue  # wcL_g6w*: window arms (window_rows)
        d, ws = json.loads(f.read_text()), widths(arm)
        bits = {f"{s.split('_')[1]}_{int(S) // 1024}k": round(100 * (d["sets"][s][S]["bpb_gb_llm"] / ref["sets"][s][S]["bpb_gb_llm"] - 1), 3)
                for s in ("heldout_agent", "heldout_syslog") for S in d["sets"][s]}
        b16 = round((bits["agent_16k"] + bits["syslog_16k"]) / 2, 3)
        cut = 3 * D * sum(FF - w for w in ws)
        layer_pct = round(100 * cut / (NL * LAYER_W), 2)
        tot_pct = round(100 * cut / (NL * LAYER_W + V * D), 2)
        if arm[0] == "s":
            sens[arm[1:]] = b16
        rows.append(dict(arm=arm, widths=ws, bits_pct=bits, bits_pct_16k_mean=b16, layer_flops_saved_pct=layer_pct,
                         weight_bytes_saved_pct=layer_pct, total_flops_saved_pct=tot_pct,
                         bits_per_saved_16k=round(b16 / layer_pct, 3) if layer_pct else None,
                         bpb_gb_llm={s: {S: r["bpb_gb_llm"] for S, r in v.items()} for s, v in d["sets"].items()}))
    kr = json.loads((OUT.parent / "kv_real.json").read_text())
    for f in sorted(OUT.glob("damage_wcL_g6w*_B.json")):  # (b) global stored 6 windowed: saved = real KV reads (kv_real.py, gb rows)
        arm, d = f.name[len("damage_"):-len("_B.json")], json.loads(f.read_text())
        bits = {f"{s.split('_')[1]}_{int(S) // 1024}k": round(100 * (d["sets"][s][S]["bpb_gb_llm"] / ref["sets"][s][S]["bpb_gb_llm"] - 1), 3)
                for s in ("heldout_agent", "heldout_syslog") for S in d["sets"][s]}
        kv = {f"{s.split('_')[1]}_{int(S) // 1024}k": round(100 * (1 - kr[s][S]["gb"]["configs"]["v18wc_" + arm[4:]]["total"] / kr[s][S]["gb"]["configs"]["v18wc"]["total"]), 2)
              for s in ("heldout_agent", "heldout_syslog") for S in ("16384", "32768")}
        b16, k16 = round((bits["agent_16k"] + bits["syslog_16k"]) / 2, 3), round((kv["agent_16k"] + kv["syslog_16k"]) / 2, 2)
        rows.append(dict(arm=arm, windows_override={"6": int(arm.split("w")[-1])}, bits_pct=bits, bits_pct_16k_mean=b16, kv_real_saved_pct=kv,
                         layer_flops_saved_pct=0.0, weight_bytes_saved_pct=0.0, total_flops_saved_pct=0.0,
                         bits_per_saved_16k=round(b16 / k16, 3), saved_measure="real KV reads at 16K"))
    if len(sens) == NL:
        (OUT / "sensitivity.json").write_text(json.dumps(sens, indent=1) + "\n")
    rows.sort(key=lambda r: (r["bits_per_saved_16k"] is None, r["bits_per_saved_16k"] or 0))
    check = {s: {S: [ref["sets"][s][S]["bpb_gb_llm"], old["sets"][s][S]["bpb_gb_llm"]] for S in ref["sets"][s]} for s in ref["sets"]}
    (OUT.parent / "mlp_prune_v18wc_long.json").write_text(json.dumps(dict(
        model=MODEL, metric="GB-stream bits % vs v18wc_long (splice_damage.py marker B, deduped, bpb_gb_llm), untrained MLP pruning",
        saved="layer GEMM FLOPs = layer int8 weight bytes per token; total adds the full head (vocab x 1024)",
        bits_per_saved_16k="mean agent/syslog bits % at 16K / layer FLOPs saved %", ref_vs_dmg=check, rows=rows), indent=1) + "\n")
    print(f"{'arm':7} {'agent16':>8} {'agent32':>8} {'sys16':>8} {'sys32':>8} {'b16':>7} {'saved%':>7} {'tot%':>6} {'b/saved':>8}")
    for r in rows:
        b = r["bits_pct"]
        print(f"{r['arm']:7} {b['agent_16k']:8.3f} {b.get('agent_32k', float('nan')):8.3f} {b['syslog_16k']:8.3f} "
              f"{b.get('syslog_32k', float('nan')):8.3f} {r['bits_pct_16k_mean']:7.3f} {r['layer_flops_saved_pct']:7.2f} "
              f"{r['total_flops_saved_pct']:6.2f} {r['bits_per_saved_16k'] or 0:8.3f}")
    for r in rows:
        if "kv_real_saved_pct" in r:
            print(r["arm"], "KV cut", r["kv_real_saved_pct"])


def write(arm, out):
    import torch
    from ilogs_research.finetune import qwen3 as Q
    cfg = json.loads((Path(MODEL) / "config.json").read_text())
    m = prune(Q.load(MODEL, 0, 0, torch.device("cuda"), attn="fa4"), widths(arm))
    Q.set_qat(",".join(f"{k}={v}" for k, v in cfg.get("ilogs_qat", {}).items()) or None)  # w=int8: also model_int8.safetensors (intv3_ref build)
    Q.merge_and_save(m, MODEL, out)
    c2 = json.loads((Path(out) / "config.json").read_text())
    assert c2.get("ilogs_intermediate") == widths(arm) and c2.get("ilogs_windows") == cfg.get("ilogs_windows"), c2.get("ilogs_intermediate")
    print("wrote", out, c2["ilogs_intermediate"], flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "score":
        score()
    elif cmd == "run":
        run(sys.argv[2:])
    elif cmd == "_damage":
        damage([int(x) for x in sys.argv[2].split(",")], sys.argv[3:])
    elif cmd == "table":
        table()
    elif cmd == "write":
        write(sys.argv[2], sys.argv[3])
