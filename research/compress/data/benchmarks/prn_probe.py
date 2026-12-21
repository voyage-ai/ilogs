"""il02-prn (2026-12-12): depth cut of v19 (kvw16_B/merged, 14 stored layers) to 13 and 12 layers, unhealed ranking + start dirs.
One GPU. Bits on a fixed subset of quality_diag's ev segments (scan_probe.subset: --nseg4 segments of 4,096 events and --nseg8 of
8,192 events spread over each held-out set: enwik8, pairlogs, agent, syslog; single unpacked segments, [EOS] first, markers not
counted), as % vs v19 on the same segments. "fig2a" = geometric 3/4 pairlogs + 1/4 enwik8 (Fig. 2a weighting; bytes cancel on
a fixed subset). The ranking key is the mean of fig2a at 4K and 8K.
A drop removes stored layers from model.layers after loading (as layerdrop_probes.py): every kept layer keeps its own window,
per-KV-head windows (v19: layers 3 and 10), static QAT steps and norms, so the head_windows table follows its layer.
  rank    v19, every single layer, then pairs: greedy (best single + each other layer) and all pairs of the --top best singles
          -> data/benchmarks/results/prn/probe.json
  write   start dirs for the best single (prn13_start) and the best pair (prn12_start), or --drop13 / --drop12 overrides: v19's
          tensors with the kept layers renumbered (model.safetensors and model_int8.safetensors, exact copies, no re-rounding),
          config lists subset (ilogs_kept_layers, ilogs_windows, ilogs_static_steps) and ilogs_head_windows renumbered
  write1  one start dir: --drop (stored indices) --name (dir under lp03_ft), e.g. il02-lc (2026-12-13): write1 --drop 7 --name prn13d7_start
  check   load each start dir with qwen3.load (the path train.py takes) and score the same subsets: must equal the in-memory drop
Run: sbatch slurm_scripts/il02_prn_probe.sbatch (rank, write, check in one job)
"""
import argparse, hashlib, itertools, json, shutil, sys, time
from pathlib import Path

import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "data/benchmarks")]
import scan_probe as SP

OUT = ROOT / "data/benchmarks/results/prn/probe.json"
R = Path("/data20/chandan.singh/runs/lp03_ft")
V19 = R / "kvw16_B/merged"


def load_res():
    return json.loads(OUT.read_text()) if OUT.exists() else {}


def save_res(res):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")


def setup(a, model_dir):
    import quality_diag as QD
    a.model, a.qat, a.master = str(model_dir), None, None
    model, tok, pd, spec, cfg, _ = QD.load_model(a)
    for p in model.parameters():
        p.requires_grad_(False)
    subs = {}
    for seg, n in ((4096, a.nseg4), (8192, a.nseg8)):
        a.seg, a.nseg = seg, n
        subs[seg] = SP.subset(a, tok, pd)
    return model, tok, cfg, subs


def score_all(model, subs, eos):
    return {str(seg): SP.score(model, sub, eos)[0] for seg, sub in subs.items()}


def rel_all(b, ref):
    r = {seg: SP.rel(b[seg], ref[seg]) for seg in b}
    r["key"] = round(sum(r[s]["fig2a"] for s in b) / len(b), 3)
    return r


def cmd_rank(a):
    t0 = time.time()
    model, tok, cfg, subs = setup(a, V19)
    eos = tok.eos_token_id
    full = list(model.layers)
    n = len(full)

    def drop(d):
        model.layers = nn.ModuleList([l for i, l in enumerate(full) if i not in d])
        b = score_all(model, subs, eos)
        model.layers = nn.ModuleList(full)
        return b

    res = dict(model=str(V19), nseg={"4096": a.nseg4, "8192": a.nseg8}, windows=cfg["ilogs_windows"], head_windows=cfg["ilogs_head_windows"],
               events={str(s): {k: int(sum(len(e) for e in v)) for k, v in sub.items()} for s, sub in subs.items()},
               metric="% bits vs v19 on the fixed subset; fig2a = geometric 3/4 pairlogs + 1/4 enwik8; key = mean fig2a over 4K and 8K")
    res["base"] = score_all(model, subs, eos)
    print("base", {s: {k: round(v) for k, v in b.items()} for s, b in res["base"].items()}, flush=True)
    res["single"] = {}
    for i in range(n):
        b = drop([i])
        res["single"][str(i)] = dict(window=cfg["ilogs_windows"][i], bits=b, pct=rel_all(b, res["base"]))
        print("drop", i, res["single"][str(i)]["pct"], flush=True)
    order = sorted(range(n), key=lambda i: res["single"][str(i)]["pct"]["key"])
    pairs = {tuple(sorted((order[0], j))) for j in range(n) if j != order[0]} | set(itertools.combinations(sorted(order[:a.top]), 2))
    res["pairs"] = {}
    for p in sorted(pairs):
        b = drop(list(p))
        res["pairs"][f"{p[0]},{p[1]}"] = dict(bits=b, pct=rel_all(b, res["base"]),
                                              sum_singles=round(sum(res["single"][str(i)]["pct"]["key"] for i in p), 3))
        print("drop", p, res["pairs"][f"{p[0]},{p[1]}"]["pct"], flush=True)
    res["single_order"] = order
    res["pair_order"] = sorted(res["pairs"], key=lambda k: res["pairs"][k]["pct"]["key"])
    res["best13"], res["best12"] = [order[0]], [int(x) for x in res["pair_order"][0].split(",")]
    res["wall_s"] = round(time.time() - t0)
    save_res(dict(load_res(), rank=res))
    print("best13", res["best13"], "best12", res["best12"], flush=True)


def write_start(src, drop, out):
    """v19 minus stored layers `drop`, as a merged checkpoint (exact tensor copies, renumbered)."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    src, out = Path(src), Path(out)
    cfg = json.loads((src / "config.json").read_text())
    n = cfg["num_hidden_layers"]
    keep = [i for i in range(n) if i not in drop]
    new = {old: j for j, old in enumerate(keep)}
    for k in ("ilogs_kv_heads", "ilogs_intermediate", "ilogs_k4_layers", "ilogs_stride_heads", "ilogs_kv_share", "ilogs_scan_layers", "ilogs_kv_prefix"):
        assert not cfg.get(k), f"{k} not handled"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in ("model.safetensors", "model_int8.safetensors"):
        with safe_open(str(src / f), "pt") as h:
            meta, sd = h.metadata(), {}
            for k in h.keys():
                if k.startswith("model.layers."):
                    i = int(k.split(".")[2])
                    if i in new:
                        sd[k.replace(f"model.layers.{i}.", f"model.layers.{new[i]}.", 1)] = h.get_tensor(k)
                else:
                    sd[k] = h.get_tensor(k)
        save_file(sd, str(out / f), metadata=meta)
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith((".safetensors", ".sha256")) and f.name != "config.json":
            shutil.copy2(f, out / f.name)
    c = dict(cfg)
    c["num_hidden_layers"] = len(keep)
    c["max_window_layers"] = min(c.get("max_window_layers", len(keep)), len(keep))
    if isinstance(c.get("layer_types"), list):
        c["layer_types"] = [c["layer_types"][i] for i in keep]
    c["ilogs_kept_layers"] = [cfg["ilogs_kept_layers"][i] for i in keep]
    c["ilogs_windows"] = [cfg["ilogs_windows"][i] for i in keep]
    c["ilogs_static_steps"] = {k: [v[i] for i in keep] for k, v in cfg["ilogs_static_steps"].items()}
    c["ilogs_head_windows"] = sorted([new[e[0]], *e[1:]] for e in cfg["ilogs_head_windows"] if e[0] in new)
    c["ilogs_prn"] = dict(src=str(src), dropped_stored=sorted(drop), dropped_base=[cfg["ilogs_kept_layers"][i] for i in sorted(drop)],
                          note="data/benchmarks/prn_probe.py write: exact tensor copies, layers renumbered, static steps subset (not recalibrated)")
    (out / "config.json").write_text(json.dumps(c, indent=2))
    h = hashlib.sha256((out / "model.safetensors").read_bytes()).hexdigest()
    (out / "model.safetensors.sha256").write_text(h + "  model.safetensors\n")
    for f in out.iterdir():
        f.chmod(0o644)
    out.chmod(0o755)
    print("wrote", out, "kept", keep, "base", c["ilogs_kept_layers"], "windows", c["ilogs_windows"], "head_windows", c["ilogs_head_windows"], flush=True)
    return c


def cmd_write(a):
    rk = load_res()["rank"]
    d13 = [int(x) for x in a.drop13.split(",")] if a.drop13 else rk["best13"]
    d12 = [int(x) for x in a.drop12.split(",")] if a.drop12 else rk["best12"]
    w = {}
    for name, d in (("prn13_start", d13), ("prn12_start", d12)):
        c = write_start(V19, d, R / name)
        w[name] = dict(dir=str(R / name), dropped_stored=d, kept_base=c["ilogs_kept_layers"], windows=c["ilogs_windows"],
                       head_windows=c["ilogs_head_windows"])
    save_res(dict(load_res(), write=w))


def cmd_write1(a):
    d = [int(x) for x in a.drop.split(",")]
    c = write_start(V19, d, R / a.name)
    save_res(dict(load_res(), **{f"write1_{a.name}": dict(dir=str(R / a.name), dropped_stored=d, kept_base=c["ilogs_kept_layers"],
                                                          windows=c["ilogs_windows"], head_windows=c["ilogs_head_windows"])}))


def cmd_check(a):
    res = load_res()
    rk, ck = res["rank"], {}
    for name, w in res["write"].items():
        model, tok, cfg, subs = setup(a, w["dir"])
        hw = sorted([i, h, ww, 4] for i, l in enumerate(model.layers) for h, ww in (l.head_win or {}).items())
        b = score_all(model, subs, tok.eos_token_id)
        d = w["dropped_stored"]
        mem = rk["single"][str(d[0])]["bits"] if len(d) == 1 else rk["pairs"][f"{d[0]},{d[1]}"]["bits"]
        ck[name] = dict(bits=b, pct=rel_all(b, rk["base"]), head_windows_loaded=hw, head_windows_cfg=w["head_windows"],
                        max_abs_diff_vs_probe_pct={s: max(abs(100 * (b[s][k] / mem[s][k] - 1)) for k in b[s]) for s in b})
        print(name, ck[name]["pct"], "diff vs probe %", ck[name]["max_abs_diff_vs_probe_pct"], "hw ok", hw == w["head_windows"], flush=True)
        del model
    save_res(dict(res, check=ck))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["rank", "write", "write1", "check", "all"])
    p.add_argument("--nseg4", type=int, default=32); p.add_argument("--nseg8", type=int, default=16)
    p.add_argument("--top", type=int, default=6)
    p.add_argument("--drop13", default=None); p.add_argument("--drop12", default=None)
    p.add_argument("--drop", default=None); p.add_argument("--name", default=None)  # write1
    a = p.parse_args()
    for c in (["rank", "write", "check"] if a.cmd == "all" else [a.cmd]):
        dict(rank=cmd_rank, write=cmd_write, write1=cmd_write1, check=cmd_check)[c](a)


if __name__ == "__main__":
    main()
