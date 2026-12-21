"""Untrained KV-read probes on v17f (ilogs-main, 2026-12-09): cheap ways to cut the KV bytes read per decode step, ranked by
GB-stream bits lost (splice_damage.py, marker B, deduped GB stream, bpb_gb_llm) per KV byte saved, at S 16K and 32K.

v17f: 20 stored layers; globals stored 1, 6, 8, 14 (4 KV heads each); 16 windowed layers with 8 KV heads, windows 512 on
stored 0,2,3,4,5,7,9,10 and 1,024 on the other 8 (plus 4 sinks). Arms override windows only (splice_damage.py --windows,
qwen3.set_layer_windows; a window on a global turns it into a windowed layer with its 4 KV heads):
  a      all 16 windowed layers at 512           b      lower 8 at 256, upper 8 at 512
  c1_gG  global G at 4,096                       c2_gG  global G at 8,192
  c3_gGH globals G, H at 4,096                   c4_gGH globals G, H at 8,192
  d_gG   global G at 1,024 (3 globals instead of 4)
  s<R>_<S>[_<R>_<S>]  cross-layer KV sharing: global R attends over global S's K / V (SHARE)
KV reads per token at context S (the token at position S - 1, the steady state of an S segment): per layer KV heads x
visible positions (S for a global, min(S, W + 4 sinks) for a windowed layer), times 2 (K and V); bytes = x 128 (int8, head dim 128).
  run ARM [ARM ...]   splice_damage on each arm (S 16384 32768, marker B) -> results/v18_kv/damage_<ARM>_B.json
  table               results/v18_kv/table.json and the ranking (printed)
Run: slurm_scripts/il02_kv_probe.sbatch (ARMS="ref a b" ...)
"""
import itertools, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "/data20/chandan.singh/runs/lp03_ft/v17f_heal/merged"
OUT = ROOT / "data/benchmarks/results/v18_kv"
GLOBALS = [1, 6, 8, 14]
LO8, HI8 = [0, 2, 3, 4, 5, 7, 9, 10], [11, 12, 13, 15, 16, 17, 18, 19]
SINKS, HD = 4, 128
j = lambda xs: ",".join(map(str, xs))
ARMS = {"ref": None, "a": f"{j(HI8)}:512", "b": f"{j(LO8)}:256"}
for g in GLOBALS:
    ARMS[f"c1_g{g}"], ARMS[f"c2_g{g}"], ARMS[f"d_g{g}"] = f"{g}:4096", f"{g}:8192", f"{g}:1024"
for g, h in itertools.combinations(GLOBALS, 2):
    ARMS[f"c3_g{g}{h}"], ARMS[f"c4_g{g}{h}"] = f"{g},{h}:4096", f"{g},{h}:8192"

# cross-layer KV sharing among the globals (qwen3.set_kv_share, splice_damage.py --kv-share): {reader: source}; a reader's reads
# count as saved (it attends over the source's cache, which the engine would read once for both)
SHARE = {"s8_1": "8:1", "s14_6": "14:6", "s6_1": "6:1", "s14_8": "14:8", "s8_6": "8:6", "s8_1_14_6": "8:1,14:6", "s6_1_8_1": "6:1,8:1"}
ARMS.update({k: None for k in SHARE})


def windows_of(arm, base="v17f"):
    """(per-layer windows, KV heads) of v17f with ARMS[arm] applied (0 = global). base "v17w": the same windows with 8 KV heads
    on every layer (v17w = v15c + lower-8 512 windows, globals keep 8 KV heads; ilogs-main's new base, 2026-12-09)."""
    cfg = json.loads((Path(MODEL) / "config.json").read_text())
    w, hk = list(cfg["ilogs_windows"]), cfg["ilogs_kv_heads"] if base == "v17f" else [8] * len(cfg["ilogs_windows"])
    if ARMS[arm]:
        for grp in ARMS[arm].split(";"):
            ids, W = grp.split(":")
            for i in ids.split(","):
                w[int(i)] = int(W)
    return w, hk


def kv_reads(arm, S, base="v17f"):
    """K+V head-positions read per token at context S: (global layers, all layers)."""
    w, hk = windows_of(arm, base)
    rd = {int(x.split(":")[0]) for x in SHARE[arm].split(",")} if arm in SHARE else set()
    g = sum(2 * h * S for i, (W, h) in enumerate(zip(w, hk)) if W == 0 and i not in rd)
    return g, g + sum(2 * h * min(S, W + SINKS) for i, (W, h) in enumerate(zip(w, hk)) if W and i not in rd)


def run(arms):
    for arm in arms:
        if (OUT / f"damage_{arm}_B.json").exists():
            print("skip", arm, flush=True)
            continue
        cmd = [sys.executable, str(ROOT / "data/benchmarks/splice_damage.py"), "--model", MODEL, "--name", arm, "--marker", "B",
               "--S", "16384", "32768", "--out", str(OUT)] + (["--windows", ARMS[arm]] if ARMS[arm] else []) + (["--kv-share", SHARE[arm]] if arm in SHARE else [])
        print("arm", arm, ARMS[arm], SHARE.get(arm), flush=True)
        subprocess.run(cmd, check=False)


def table():
    ref = json.loads((OUT / "damage_ref_B.json").read_text())
    g0, t0 = kv_reads("ref", 16384)
    rows = []
    for arm in ARMS:
        f = OUT / f"damage_{arm}_B.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        bits = {f"{s.split('_')[1]}_{S // 1024}k": round(100 * (d["sets"][s][str(S)]["bpb_gb_llm"] / ref["sets"][s][str(S)]["bpb_gb_llm"] - 1), 3)
                for s in ("heldout_agent", "heldout_syslog") for S in (16384, 32768)}
        g, t = kv_reads(arm, 16384)
        g32, t32 = kv_reads(arm, 32768)
        r16 = (bits["agent_16k"] + bits["syslog_16k"]) / 2  # mean bits % at 16K (agent, syslog)
        dg, dt = 100 * (1 - g / g0), 100 * (1 - t / t0)
        rows.append(dict(arm=arm, windows=ARMS[arm], kv_share=SHARE.get(arm), bits_pct=bits, bits_pct_16k_mean=round(r16, 3),
                         global_kv_16k=g, total_kv_16k=t, global_kv_32k=g32, total_kv_32k=t32,
                         global_kv_saved_pct_16k=round(dg, 2), total_kv_saved_pct_16k=round(dt, 2),
                         total_kv_saved_pct_32k=round(100 * (1 - t32 / kv_reads("ref", 32768)[1]), 2),
                         bytes_saved_16k=(t0 - t) * HD,
                         bits_pct_per_kv_pct=round(r16 / dt, 4) if dt > 0 else None,
                         v17w_total_kv_16k=kv_reads(arm, 16384, "v17w")[1], v17w_total_kv_32k=kv_reads(arm, 32768, "v17w")[1],
                         v17w_total_kv_saved_pct_16k=round(100 * (1 - kv_reads(arm, 16384, "v17w")[1] / kv_reads("ref", 16384, "v17w")[1]), 2),
                         v17w_bits_pct_per_kv_pct=round(r16 / (100 * (1 - kv_reads(arm, 16384, "v17w")[1] / kv_reads("ref", 16384, "v17w")[1])), 4) if dt > 0 else None,
                         bits_pct_per_mib_saved=round(r16 / ((t0 - t) * HD / 2 ** 20), 4) if t < t0 else None))
    rows.sort(key=lambda r: (r["bits_pct_per_kv_pct"] is None, r["bits_pct_per_kv_pct"] or 0))
    (OUT / "table.json").write_text(json.dumps(dict(model=MODEL, ref_kv_16k=dict(global_=g0, total=t0), rows=rows), indent=1) + "\n")
    print(f"{'arm':9} {'agent16':>8} {'agent32':>8} {'sys16':>8} {'sys32':>8} {'gKV16':>8} {'tKV16':>8} {'tKV%':>6} {'bits%/KV%':>9} {'wKV%':>6} {'w b%/KV%':>9}")
    for r in rows:
        b = r["bits_pct"]
        print(f"{r['arm']:9} {b['agent_16k']:8.3f} {b['agent_32k']:8.3f} {b['syslog_16k']:8.3f} {b['syslog_32k']:8.3f} "
              f"{r['global_kv_16k']:8d} {r['total_kv_16k']:8d} {r['total_kv_saved_pct_16k']:6.2f} {r['bits_pct_per_kv_pct'] or 0:9.4f} "
              f"{r['v17w_total_kv_saved_pct_16k']:6.2f} {r['v17w_bits_pct_per_kv_pct'] or 0:9.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2:])
    elif sys.argv[1] == "table":
        table()
    else:
        print(json.dumps({k: [v, kv_reads(k, 16384)] for k, v in ARMS.items()}, indent=1))
