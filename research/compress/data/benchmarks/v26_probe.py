"""v26 step-cut probes on v24w (2026-12-11): untrained (unhealed) window cuts and layer drops of v24w's final merge, 4K segments,
GB-stream bits (splice_damage.py, marker B, heldout_agent + heldout_syslog) vs v24w unmodified. Goal: the cheapest change that
saves >= 25% of P (attention key positions per slot-step) and >= 10% of the unzip step at <= 2-3% bits after a heal.

v24w: 14 stored layers, windows [128,256,128,2048,128,256,128,256,256,128,2048,256,256,128] (globals stored 3, 10 at 2048).
P (as win_grid.py / glob_grid.py) = sum over stored layers of mean_{p=1..S} min(W, p), sinks left out; v24w at 4K: 5,317.
Step model (Fable's cost model, us per slot-step) = 2.0 + 0.94 P/1000 + rows (0.77 + 0.206 L), rows = 3, L = layers; v24w 17.96.
Bits % = mean over the two held-out sets of the % change in bpb_gb_llm vs ref (v24w unmodified, the same forward).

Cells (all indices are v24w stored indices; a drop loads with qwen3.load keep= and the overrides are renumbered):
  (a) locals: a_256to128 (the six 256s at 128), a_all64 (all 12 windowed at 64), a_n256_r128 / a_n256_r64 (the neighbours of
      the globals, stored 2, 4, 9, 11, at 256, the other windowed layers at 128 / 64), a_ncur_r128 / a_ncur_r64 (the
      neighbours keep their v24w windows), single-layer probes p64_<i> (one windowed layer at 64) and p128_<i> (one 256 at
      128), and mix25: the greedy mix over single moves (256->128, ->64, a global 2048->1024), cheapest bits per P saved
      first, until P saved >= 25% (additive estimate from the probes)
  (b) best (a) local mix + g3_1024 (stored 3 at 1024, 10 at 2048) and + g10_1024 (the reverse); g3_1024 / g10_1024 alone
  (c) d<i> (drop stored layer i, all 14), the 6 pairs d<i>_<j> with the lowest summed single cost, and the best 13L and
      the best 12L each with the best (a) mix; the best 13L with mix25 and mix_s10; k4 variant of the winner (K4 keys on the kept globals)

  mix25_loc: the same over local moves only; mix_s10: the greedy mix over all moves to P10 (the P saved that saves 10% of the
  step with 14 layers, 36%)
  python data/benchmarks/v26_probe.py submit   # every cell whose inputs exist and that has no result (one 1-GPU P4 job each)
  python data/benchmarks/v26_probe.py table    # results/v26_probe/table.json + printed table and frontier
Job: slurm_scripts/il02_v26_probe.sbatch (runs `v26_probe.py _run <cell>`).
"""
import json, os, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/benchmarks/results/v26_probe"
MODEL = "/data20/chandan.singh/runs/lp03_ft/v24w_heal/merged"
BASE = [128, 256, 128, 2048, 128, 256, 128, 256, 256, 128, 2048, 256, 256, 128]
GLOB, S, NL = [3, 10], 4096, 14
LOCAL = [i for i in range(NL) if i not in GLOB]
W256 = [i for i in LOCAL if BASE[i] == 256]
NEIGH = [2, 4, 9, 11]
QAT0 = "k=c8,q=r8,v=s8,x=int8,w=int8,h=int8,e=m63,a=s8,n=s8,d=b128"  # v24w's ilogs_qat
HEALS = ROOT / "data/benchmarks/results/v20_win/heals.json"
WIN20 = ROOT / "data/benchmarks/results/v20_win/table.json"


def mean_read(w):
    p = np.arange(1, S + 1)
    return float(np.minimum(w or S, p).mean())


def P(wins):
    return sum(map(mean_read, wins))


def step(p, L):
    return 2.0 + 0.94 * p / 1000 + 3 * (0.77 + 0.206 * L)


P0, STEP0 = P(BASE), step(P(BASE), NL)
P10 = (1 - (0.9 * STEP0 - step(0, NL)) / 0.94 * 1000 / P0) * 100  # P saved % that saves 10% of the step at 14 layers


def cell(over=None, drop=(), k4=False):
    over = {int(i): int(v) for i, v in (over or {}).items()}
    return dict(over=over, drop=sorted(drop), k4=k4)


def windows(c):
    """the kept layers' windows (v24w order, dropped layers left out)"""
    return [c["over"].get(i, w) for i, w in enumerate(BASE) if i not in c["drop"]]


def bits(name):
    f = OUT / f"damage_{name}_B.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return {s: d["sets"][s][str(S)]["bpb_gb_llm"] for s in d["sets"]}


def pct(name):
    b, r = bits(name), bits("ref")
    if not b or not r:
        return None
    per = {s: (b[s] / r[s] - 1) * 100 for s in b}
    return float(np.mean(list(per.values()))), per


def saved(c):
    w = windows(c)
    p = P(w)
    return (1 - p / P0) * 100, (1 - step(p, len(w)) / STEP0) * 100, p


# ---- cells ----
def round1():
    c = {"ref": cell()}
    c["a_256to128"] = cell({i: 128 for i in W256})
    c["a_all64"] = cell({i: 64 for i in LOCAL})
    for r in (128, 64):
        c[f"a_n256_r{r}"] = cell({**{i: r for i in LOCAL}, **{i: 256 for i in NEIGH}})
        c[f"a_ncur_r{r}"] = cell({i: r for i in LOCAL if i not in NEIGH})
    c.update({f"p64_{i}": cell({i: 64}) for i in LOCAL})
    c.update({f"p128_{i}": cell({i: 128}) for i in W256})
    c["g3_1024"], c["g10_1024"] = cell({3: 1024}), cell({10: 1024})
    c.update({f"d{i}": cell(drop=[i]) for i in range(NL)})
    return c


def moves():
    """single moves with their probe cost: (bits %, P saved, layer, new window), from v24w; 64 on a 256 layer counted as the
    increment over its 128 probe when both exist"""
    m = []
    for i in LOCAL:
        b64 = pct(f"p64_{i}")
        if BASE[i] == 256:
            b128 = pct(f"p128_{i}")
            if not b128 or not b64:
                return None
            m.append((b128[0], mean_read(256) - mean_read(128), i, 128))
            m.append((b64[0] - b128[0], mean_read(128) - mean_read(64), i, 64))
        else:
            if not b64:
                return None
            m.append((b64[0], mean_read(128) - mean_read(64), i, 64))
    for g in GLOB:
        b = pct(f"g{g}_1024")
        if not b:
            return None
        m.append((b[0], mean_read(2048) - mean_read(1024), g, 1024))
    return m


def greedy(target=25.0, glob_ok=True):
    """cheapest bits per P saved first (a 256 layer's ->64 only after its ->128), until P saved >= target %"""
    m = moves()
    if m is None:
        return None
    m = [x for x in m if glob_ok or x[2] not in GLOB]
    over, est = {}, 0.0
    while (1 - P([over.get(i, w) for i, w in enumerate(BASE)]) / P0) * 100 < target:
        ok = [x for x in m if not (x[3] == 64 and BASE[x[2]] == 256 and over.get(x[2]) != 128) and over.get(x[2]) != x[3]
              and not (x[3] == 128 and over.get(x[2]) == 64)]
        if not ok:
            return None
        x = min(ok, key=lambda x: max(x[0], 1e-4) / x[1])
        over[x[2]] = x[3]
        est += x[0]
    return over, est


def best_a(cells):
    """the local-only (a) cell (no drop, globals untouched, >= 10% P saved) with the lowest bits % per % step saved"""
    r = {}
    for n, c in cells.items():
        if n.startswith(("a_", "mix")) and not c["drop"] and not any(i in GLOB for i in c["over"]) and pct(n):
            ps, ss, _ = saved(c)
            if ps >= 10:
                r[n] = pct(n)[0] / ss
    return min(r, key=r.get) if r else None


def singles():
    return {i: pct(f"d{i}")[0] for i in range(NL) if pct(f"d{i}")}


def round2(cells):
    c = {}
    g = greedy(25.0, True)
    if g:
        c["mix25"] = cell(g[0])
    gl = greedy(25.0, False)
    if gl:
        c["mix25_loc"] = cell(gl[0])
    g10 = greedy(P10, True)
    if g10:
        c["mix_s10"] = cell(g10[0])
    s = singles()
    if len(s) == NL:
        top = sorted(s, key=s.get)[:6]
        pairs = sorted(((a, b) for k, a in enumerate(top) for b in top[k + 1:]), key=lambda ab: s[ab[0]] + s[ab[1]])[:6]
        c.update({f"d{a}_{b}": cell(drop=[a, b]) for a, b in pairs})
    ba = best_a({**cells, **c})
    if ba:
        o = cells.get(ba, c.get(ba))["over"]
        c[f"{ba}+g3_1024"] = cell({**o, 3: 1024})
        c[f"{ba}+g10_1024"] = cell({**o, 10: 1024})
        if len(s) == NL:
            d1 = min(s, key=s.get)
            c[f"d{d1}+{ba}"] = cell({k: v for k, v in o.items() if k != d1}, drop=[d1])
            for mx in ("mix25", "mix_s10"):  # the best 13L with the greedy mixes too (the drop's own override left out)
                if mx in c or mx in cells:
                    om = (cells.get(mx) or c[mx])["over"]
                    c[f"d{d1}+{mx}"] = cell({k: v for k, v in om.items() if k != d1}, drop=[d1])
        pr = {n: pct(n)[0] for n in cells if n.startswith("d") and "_" in n and "+" not in n and pct(n)}
        if len(pr) >= 6:
            d2 = min(pr, key=pr.get)
            dd = cells[d2]["drop"]
            c[f"{d2}+{ba}"] = cell({k: v for k, v in o.items() if k not in dd}, drop=dd)
    return c


def all_cells():
    cf = OUT / "cells.json"
    cells = {k: cell(v["over"], v["drop"], v["k4"]) for k, v in json.loads(cf.read_text()).items()} if cf.exists() else {}
    cells.update({k: v for k, v in round1().items() if k not in cells})
    for _ in range(3):  # round 2 cells depend on earlier ones
        cells.update({k: v for k, v in round2(cells).items() if k not in cells})
    return cells


def submit(extra_cells=None):
    OUT.mkdir(parents=True, exist_ok=True)
    cells = all_cells()
    cells.update(extra_cells or {})
    (OUT / "cells.json").write_text(json.dumps({k: dict(v, windows=windows(v)) for k, v in cells.items()}, indent=1) + "\n")
    q = subprocess.run(["squeue", "-u", os.environ.get("USER", "chandan.singh"), "-h", "-o", "%j"], capture_output=True, text=True).stdout.split()
    for name in cells:
        if (OUT / f"damage_{name}_B.json").exists() or f"il02-v26p-{name}" in q:
            continue
        j = subprocess.run(["sbatch", "--parsable", f"--job-name=il02-v26p-{name}", f"--export=ALL,CELL={name}",
                            str(ROOT / "slurm_scripts/il02_v26_probe.sbatch")], cwd=ROOT, capture_output=True, text=True)
        print(name, cells[name], "->", j.stdout.strip() or j.stderr.strip())


def run(name):
    """splice_damage on one cell: load with keep= (drops), overrides and K4 layers renumbered to the kept stack"""
    c = json.loads((OUT / "cells.json").read_text())[name]
    keep = [i for i in range(NL) if i not in c["drop"]]
    pos = {k: j for j, k in enumerate(keep)}
    sys.path.insert(0, str(ROOT / "data/benchmarks"))
    import splice_damage as SD
    load = SD.Q.load
    SD.Q.load = lambda *a, **k: load(*a, **{**k, "keep": keep})
    args = ["--model", MODEL, "--name", name, "--marker", "B", "--S", str(S), "--out", str(OUT)]
    by = {}
    for i, v in c["over"].items():
        by.setdefault(v, []).append(pos[int(i)])
    if by:
        args += ["--windows", ";".join(",".join(map(str, sorted(ix))) + f":{v}" for v, ix in by.items())]
    if c["k4"]:
        args += ["--k4-layers", ",".join(str(pos[g]) for g in GLOB if g in pos), "--qat", QAT0 + ",g=k4"]
    print("cell", name, "keep", keep, "args", args, flush=True)
    sys.argv = ["splice_damage.py"] + args
    SD.main()


def recovery():
    """healed bits / unhealed bits for the earlier window heals at 4K (v20l14 ref): d_all256 -> v23w_256, e_mix -> v23w_mix"""
    h = {(r["run"], r["S"]): r["bits_pct"] for r in json.loads(HEALS.read_text())}
    u = {r["cell"]: r["bits_pct"] for r in json.loads(WIN20.read_text())["rows"] if r["S"] == 4096}
    out = {}
    for cellname, run in (("d_all256", "v23w_256"), ("e_mix", "v23w_mix")):
        for st in ("2500", "5000"):
            out[f"{run}_s{st}"] = round(1 - h[(f"{run}_s{st}", 4096)] / u[cellname], 3)
    return out


def drop_recovery():
    """healed / unhealed bits for earlier layer-drop heals: v20l14 -> v21l12 (stored 4, 6 dropped; ld_v20 probe at 4K vs
    v21l12 5K steps vs v20l14 at 4K) and v18wc -> v18wd (stored 3, 16; layerdrop_v18wc d3_16 vs v18wd healed, 16K/32K)"""
    R = ROOT / "data/benchmarks/results"

    def bb(f, Ss):
        d = json.loads(f.read_text())
        return {(s, S): d["sets"][s][S]["bpb_gb_llm"] for s in d["sets"] for S in Ss}

    def rel(a, b):
        return float(np.mean([(a[k] / b[k] - 1) * 100 for k in a]))
    out = {}
    u = rel(bb(R / "v18_kv/ld_v20/damage_v20ld_4_6_B.json", ["4096"]), bb(R / "v18_kv/ld_v20/damage_v20ld_ref_B.json", ["4096"]))
    h = rel(bb(R / "v18_kv/damage_v21l12_s5000_B.json", ["4096"]), bb(R / "v20_win/damage_ref_B.json", ["4096"]))
    out["v21l12_s5000"] = round(1 - h / u, 3)
    u = next(r["bits_pct_mean"] for r in json.loads((R / "v18_kv/layerdrop_v18wc.json").read_text())["rows"] if r["arm"] == "d3_16")
    h = rel(bb(R / "v15_splice/damage_v18wd_B.json", ["16384", "32768"]), bb(R / "v15_splice/damage_v18wc_B.json", ["16384", "32768"]))
    out["v18wd"] = round(1 - h / u, 3)
    return out


HEALED = {f"v26s10_s{st}{k}": ("mix_s10", not k) for st in (2500, 5000) for k in ("", "_k8")}  # healed runs (drive_v26.sh evals, trained with
# K4 QAT on 3, 10): name -> (the cell whose windows they train, K4 keys in the eval); _k8: the same merge evaluated with K8 keys (v26_package.py k8_view)


def table():
    cells = json.loads((OUT / "cells.json").read_text())
    cells.update({h: dict(cells[c], k4=k4) for h, (c, k4) in HEALED.items() if bits(h)})
    rows = []
    for n, c in cells.items():
        b = pct(n)
        if not b:
            continue
        c = cell(c["over"], c["drop"], c["k4"])
        ps, ss, p = saved(c)
        rows.append(dict(cell=n, windows=windows(c), drop=c["drop"], k4=c["k4"], L=NL - len(c["drop"]), P=round(p), P_saved_pct=round(ps, 2),
                         step_us=round(step(p, NL - len(c["drop"])), 3), step_saved_pct=round(ss, 2), bits_pct=round(b[0], 3),
                         bits_pct_agent=round(b[1]["heldout_agent"], 3), bits_pct_syslog=round(b[1]["heldout_syslog"], 3),
                         bits_per_pct_step=round(b[0] / ss, 4) if ss > 0 else None))
    for r in rows:  # Pareto frontier on (step saved, bits)
        r["frontier"] = r["step_saved_pct"] > 0 and not any(o["step_saved_pct"] >= r["step_saved_pct"] and o["bits_pct"] < r["bits_pct"] and o is not r for o in rows)
    rec, drec = recovery(), drop_recovery()
    lo, hi = min(rec.values()), max(rec.values())
    dlo, dhi = min(drec.values()), max(drec.values())
    for r in rows:  # windows heal at rec, drops at drec: a cell with drops splits its bits into the drop-only cell's and the rest
        dn = "d" + "_".join(map(str, r["drop"])) if r["drop"] else None
        db = pct(dn)[0] if dn and pct(dn) else (r["bits_pct"] if dn else 0.0)
        wb = r["bits_pct"] - db
        r["healed_bits_pct_est"] = [round(db * (1 - dhi) + wb * (1 - hi), 2), round(db * (1 - dlo) + wb * (1 - lo), 2)]
    g, gl = greedy(25.0, True), greedy(25.0, False)
    res = dict(model=MODEL, S=S, base_windows=BASE, P_ref=round(P0), step_ref_us=round(STEP0, 3),
               P_formula="sum over stored layers of mean_{p=1..S} min(W, p); sinks left out",
               step_formula="us per slot-step = 2.0 + 0.94 P/1000 + 3 (0.77 + 0.206 L) (Fable's cost model)",
               bits="splice_damage marker B, heldout_agent + heldout_syslog, mean of the two sets' % change in bpb_gb_llm vs v24w unmodified, S = 4096, unhealed",
               heal_recovery=rec, drop_heal_recovery=drec,
               healed_est="window bits % x (1 - heal_recovery) + the drop-only cell's bits % x (1 - drop_heal_recovery), [best, worst] over each range",
               greedy_mix25=dict(over=g[0], est_bits_pct=round(g[1], 3)) if g else None,
               greedy_mix25_loc=dict(over=gl[0], est_bits_pct=round(gl[1], 3)) if gl else None, best_a=best_a({k: cell(v["over"], v["drop"], v["k4"]) for k, v in cells.items()}), rows=rows)
    (OUT / "table.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"P_ref {round(P0)} step_ref {STEP0:.2f} us  heal recovery {rec}  best_a {res['best_a']}")
    print(f"{'cell':<26}{'L':>3}{'P':>6}{'P sv%':>7}{'step sv%':>9}{'bits%':>8}{'agent':>8}{'syslog':>8}{'b/%step':>9}{'healed est':>14}  front")
    for r in sorted(rows, key=lambda r: r["step_saved_pct"]):
        print(f"{r['cell']:<26}{r['L']:>3}{r['P']:>6}{r['P_saved_pct']:>7.1f}{r['step_saved_pct']:>9.1f}{r['bits_pct']:>8.3f}{r['bits_pct_agent']:>8.3f}"
              f"{r['bits_pct_syslog']:>8.3f}{(r['bits_per_pct_step'] or 0):>9.3f}{str(r['healed_bits_pct_est']):>14}  {'*' if r['frontier'] else ''}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "submit":
        submit()
    elif cmd == "submit_k4":  # K4 keys on the kept globals of a named cell: submit_k4 CELL
        c = all_cells()[sys.argv[2]]
        submit({f"k4+{sys.argv[2]}": cell(c["over"], c["drop"], True)})
    elif cmd == "_run":
        run(sys.argv[2])
    elif cmd == "table":
        table()
