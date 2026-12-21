"""Untrained layer-drop probes on v18wc (ilogs-main, 2026-12-10): which stored layers can go (fewer weight reads and FLOPs per
token, after the KV-read cuts of kv_probes.py), ranked by GB-stream bits lost (splice_damage.py, marker B, deduped GB stream,
bpb_gb_llm) at S 16K and 32K, vs v18wc with all 20 layers.

v18wc: 20 stored layers; globals stored 6, 14 (full) and 1, 8 (windowed at 2,048); lower 8 windowed layers (0,2,3,4,5,7,9,10)
at 256, upper 8 (11,12,13,15..19) at 1,024 (+4 sinks); 8 KV heads everywhere. An arm removes stored layers after loading
(the remaining layers keep their own windows, static QAT steps and norms; the residual stream skips the dropped blocks):
  ref       no drop (the same forward as the arms)
  d<i>      drop stored layer i (every layer but the globals 1, 6, 8, 14)
  d<i>_<j>  drop stored layers i and j (pairs picked from the best singles)
KV reads per token at context S as in kv_probes.py (2 x KV heads x visible positions; windowed: min(S, W + 4 sinks)).
  run ARM [ARM ...]   splice_damage on each arm (S 16384 32768, marker B) -> results/v18_kv/layerdrop/damage_<ARM>_B.json
  table               results/v18_kv/layerdrop_<LD_BASE>.json and the ranking (printed)
  write SRC I,J OUT   a merged checkpoint SRC without stored layers I, J (qwen3.load keep=, merge_and_save under SRC's QAT spec:
                      windows, KV heads, static steps and kept_layers subset; recalibrate static steps after: static_steps.py)
Run: slurm_scripts/il02_layerdrop.sbatch (ARMS="ref d0 d2" ...)
"""
import json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# LD_BASE=v18wd (2026-12-10): the same probes on v18wd (v18wc without stored 3, 16; 18 layers). Arms use v18wd's stored
# indices; the table labels each arm in v18wc numbering too (WC[i] = v18wc index of v18wd layer i).
BASE = os.environ.get("LD_BASE", "v18wc")
if BASE == "v18wd":
    MODEL = "/data20/chandan.singh/runs/lp03_ft/v18wd_heal/merged"
    OUT = ROOT / "data/benchmarks/results/v18_kv/layerdrop_wd"
    REF_DMG = ROOT / "data/benchmarks/results/v15_splice/damage_v18wd_B.json"  # il02-kv-dmg-v18wd
    WC = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19]
    GLOBALS, NL = [1, 5, 7, 13], 18
    FLOPS = (3261333504, (3450077184 - 3261333504) // 2)  # train.py flops_per_token of v18wd; per stored layer (v18wc - v18wd) / 2
else:
    MODEL = "/data20/chandan.singh/runs/lp03_ft/v18wc_heal/merged"
    OUT = ROOT / "data/benchmarks/results/v18_kv/layerdrop"
    REF_DMG = ROOT / "data/benchmarks/results/v15_splice/damage_v18wc_B.json"  # il02-kv-dmg-v18wc
    WC, GLOBALS, NL = list(range(20)), [1, 6, 8, 14], 20
    FLOPS = (3450077184, (3450077184 - 3261333504) // 2)
SINKS = 4
SINGLES = [i for i in range(NL) if i not in GLOBALS]


def drops(arm):
    return [] if arm == "ref" else [int(x) for x in arm[1:].split("_")]


def kv_reads(drop, S):
    cfg = json.loads((Path(MODEL) / "config.json").read_text())
    w, hk = cfg["ilogs_windows"], cfg.get("ilogs_kv_heads") or [8] * NL
    return sum(2 * h * (S if W == 0 else min(S, W + SINKS)) for i, (W, h) in enumerate(zip(w, hk)) if i not in drop)


def damage(drop, args):
    """splice_damage.main with qwen3.load wrapped to remove the stored layers in drop."""
    import torch.nn as nn
    sys.path.insert(0, str(ROOT / "data/benchmarks"))
    import splice_damage as SD
    load = SD.Q.load

    def load_drop(*a, **k):
        m = load(*a, **k)
        m.layers = nn.ModuleList([l for i, l in enumerate(m.layers) if i not in drop])
        print("dropped", drop, "->", len(m.layers), "layers", flush=True)
        return m
    SD.Q.load = load_drop
    sys.argv = ["splice_damage.py"] + args
    SD.main()


def run(arms):
    for arm in arms:
        if (OUT / f"damage_{arm}_B.json").exists():
            print("skip", arm, flush=True)
            continue
        print("arm", arm, drops(arm), flush=True)
        subprocess.run([sys.executable, __file__, "_damage", ",".join(map(str, drops(arm))), "--model", MODEL, "--name", arm,
                        "--marker", "B", "--S", "16384", "32768", "--out", str(OUT)], check=False)


def table():
    ref = json.loads((OUT / "damage_ref_B.json").read_text())
    old = json.loads(REF_DMG.read_text())
    rows = []
    for f in sorted(OUT.glob("damage_*_B.json")):
        arm = f.name[len("damage_"):-len("_B.json")]
        d, dr = json.loads(f.read_text()), drops(arm)
        bits = {f"{s.split('_')[1]}_{S // 1024}k": round(100 * (d["sets"][s][str(S)]["bpb_gb_llm"] / ref["sets"][s][str(S)]["bpb_gb_llm"] - 1), 3)
                for s in ("heldout_agent", "heldout_syslog") for S in (16384, 32768)}
        mean = round(sum(bits.values()) / 4, 3)
        rows.append(dict(arm=arm, drop=dr, drop_v18wc=[WC[i] for i in dr], layers=NL - len(dr),
                         flops_saved_pct=round(100 * len(dr) * FLOPS[1] / FLOPS[0], 2), bits_pct=bits, bits_pct_mean=mean,
                         bits_pct_per_layer=round(mean / len(dr), 3) if dr else None,
                         kv_saved_pct_16k=round(100 * (1 - kv_reads(dr, 16384) / kv_reads([], 16384)), 2),
                         kv_saved_pct_32k=round(100 * (1 - kv_reads(dr, 32768) / kv_reads([], 32768)), 2),
                         bpb_gb_llm={s: {S: r["bpb_gb_llm"] for S, r in v.items()} for s, v in d["sets"].items()}))
    if BASE == "v18wd":  # real-row KV cut (kv_real.py configs v18wd_d<v18wc idx>, gb rows) and the same layer's cost as a single drop on v18wc
        kr = json.loads((OUT.parent / "kv_real.json").read_text())
        wc1 = {tuple(r["drop"]): r["bits_pct_mean"] for r in json.loads((OUT.parent / "layerdrop_v18wc.json").read_text())["rows"]}
        for r in rows:
            if len(r["drop"]) == 1:
                c = f"v18wd_d{r['drop_v18wc'][0]}"
                r["kv_real_saved_pct"] = {f"{s.split('_')[1]}_{int(S) // 1024}k": round(100 * (1 - kr[s][S]["gb"]["configs"][c]["total"] / kr[s][S]["gb"]["configs"]["v18wd"]["total"]), 2)
                                          for s in ("heldout_agent", "heldout_syslog") for S in ("16384", "32768")}
                r["v18wc_single_bits_pct_mean"] = wc1.get(tuple(r["drop_v18wc"]))
    rows.sort(key=lambda r: (len(r["drop"]), r["bits_pct_mean"]))
    check = {s: {S: [ref["sets"][s][S]["bpb_gb_llm"], old["sets"][s][S]["bpb_gb_llm"]] for S in ("16384", "32768")} for s in ref["sets"]}
    (OUT.parent / f"layerdrop_{BASE}.json").write_text(json.dumps(dict(
        model=MODEL, metric=f"GB-stream bits % vs {BASE} (splice_damage.py marker B, deduped, bpb_gb_llm), untrained layer drop",
        bits_pct_mean="mean of agent/syslog x 16K/32K", ref_vs_kv_dmg=check, rows=rows), indent=1) + "\n")
    print(f"{'arm':8} {'v18wc':>6} {'agent16':>8} {'agent32':>8} {'sys16':>8} {'sys32':>8} {'mean':>7} {'/layer':>7} {'KV16%':>6}")
    for r in rows:
        b = r["bits_pct"]
        print(f"{r['arm']:8} {','.join(map(str, r['drop_v18wc'])):>6} {b['agent_16k']:8.3f} {b['agent_32k']:8.3f} {b['syslog_16k']:8.3f} {b['syslog_32k']:8.3f} "
              f"{r['bits_pct_mean']:7.3f} {r['bits_pct_per_layer'] or 0:7.3f} {r['kv_saved_pct_16k']:6.2f} {r['flops_saved_pct']:5.2f} {r.get('v18wc_single_bits_pct_mean')}")


def write(src, drop, out):
    import torch
    from ilogs_research.finetune import qwen3 as Q
    cfg = json.loads((Path(src) / "config.json").read_text())
    keep = [i for i in range(cfg["num_hidden_layers"]) if i not in drop]
    m = Q.load(src, 0, 0, torch.device("cuda"), attn="fa4", keep=keep)
    Q.set_qat(",".join(f"{k}={v}" for k, v in cfg.get("ilogs_qat", {}).items()) or None)  # w=int8: also model_int8.safetensors
    Q.merge_and_save(m, src, out)
    c2 = json.loads((Path(out) / "config.json").read_text())
    assert c2["num_hidden_layers"] == len(keep) and c2.get("ilogs_windows") == [cfg["ilogs_windows"][i] for i in keep], c2.get("ilogs_windows")
    print("wrote", out, "kept", keep, "base", c2.get("ilogs_kept_layers"), "windows", c2.get("ilogs_windows"), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "write":
        write(sys.argv[2], [int(x) for x in sys.argv[3].split(",")], sys.argv[4])
    elif sys.argv[1] == "run":
        run(sys.argv[2:])
    elif sys.argv[1] == "_damage":
        damage([int(x) for x in sys.argv[2].split(",") if x], sys.argv[3:])
    elif sys.argv[1] == "table":
        table()
