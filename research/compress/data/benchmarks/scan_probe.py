"""il02-scan (2026-12-12, report 01c Sec. 4): which local layer can take content-weighted sliding sums (qwen3.ScanAttn), and how
much the swap costs before healing. One GPU. Bits on a fixed subset of quality_diag's ev segments (--seg events per segment,
--nseg segments spread over each held-out set: enwik8, pairlogs, agent, syslog), as % change vs the unmodified model on the
same segments; "fig2a" = geometric 3/4 pairlogs + 1/4 enwik8 (Fig. 2a weighting; bytes cancel on a fixed subset).

drop   per 53-window layer, the cost of zeroing its attention output (o_proj input 0; residual and MLP kept)
init   build ScanAttn on --layers (--features F, --taps T), fit its parameters to the layer's softmax output through o_proj
       (MSE of o(a_scan - a) relative to o(a), on captured q / k / v / a of train-split rows, split 0 of tokens/qwen3_zip32,
       packed with the model's pair dictionary), score the swap (unhealed) and write a start checkpoint --out (the model's
       files as symlinks, config with ilogs_scan_layers, ilogs_scan.safetensors) that train.py loads as --model
score  score a checkpoint (e.g. a healed scan model) on the same subset
Results: data/benchmarks/results/scan/probe.json (one entry per run key).
Run: .venv/bin/python data/benchmarks/scan_probe.py drop --model $R/kvw16_B/merged
     .venv/bin/python data/benchmarks/scan_probe.py init --model $R/kvw16_B/merged --layers 13 --out $R/scan_S1_start
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
OUT = ROOT / "data/benchmarks/results/scan/probe.json"
SETS = ["enwik8", "pairlogs", "agent", "syslog"]
FIT_SOURCES = ["hermes_traces", "swe_chat", "ccbench", "agent_waste", "bcp_search", "codex_desktop"]
ZIP32 = Path("/data20/chandan.singh/data/agent_logs/tokens/qwen3_zip32")


def save(key, rec):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d = json.loads(OUT.read_text()) if OUT.exists() else {}
    d[key] = rec
    OUT.write_text(json.dumps(d, indent=1) + "\n")


def subset(a, tok, pd):
    import quality_diag as QD
    out = {}
    for s in SETS:
        segs, _ = QD.segments(s, tok, a.seg, "ev", pd)
        full = [e for e in segs if len(e) == a.seg] or segs
        k = max(1, len(full) // a.nseg)
        out[s] = full[::k][:a.nseg]
    return out


def score(model, sub, eos):
    import quality_diag as QD
    t0 = time.time()
    r = {s: float(sum(QD.bits_of(model, e, eos).sum() for e in segs)) for s, segs in sub.items()}
    return r, time.time() - t0


def rel(b, ref):
    d = {s: round(100 * (b[s] / ref[s] - 1), 3) for s in b}
    d["fig2a"] = round(100 * (math.exp(0.75 * math.log(b["pairlogs"] / ref["pairlogs"]) + 0.25 * math.log(b["enwik8"] / ref["enwik8"])) - 1), 3)
    return d


def setup(a):
    import quality_diag as QD
    a.qat, a.master = None, None
    model, tok, pd, spec, cfg, _ = QD.load_model(a)
    for p in model.parameters():
        p.requires_grad_(False)
    sub = subset(a, tok, pd)
    return model, tok, pd, spec, cfg, sub


def cmd_drop(a):
    model, tok, pd, spec, cfg, sub = setup(a)
    eos = tok.eos_token_id
    base, sec = score(model, sub, eos)
    rec = dict(model=a.model, seg=a.seg, nseg=a.nseg, events={s: int(sum(len(e) for e in v)) for s, v in sub.items()}, base_bits=base,
               base_seconds=round(sec, 1), drop={})
    print("base", {s: round(v) for s, v in base.items()}, f"{sec:.0f}s", flush=True)
    for L in a.layers:
        layer = model.layers[L]
        fwd = layer.o.forward
        layer.o.forward = lambda x: torch.zeros(*x.shape[:-1], model.config["hidden_size"], dtype=x.dtype, device=x.device)
        b, _ = score(model, sub, eos)
        layer.o.forward = fwd
        rec["drop"][str(L)] = dict(window=cfg["ilogs_windows"][L], bits=b, pct=rel(b, base))
        print("drop", L, rec["drop"][str(L)]["pct"], flush=True)
        save(f"drop_{Path(a.model).parent.name}_s{a.seg}", rec)


def fit_units(pd, n_units, seg, eos, seed=0):
    """n_units rows of [EOS] + seg events from split-0 docs of FIT_SOURCES (whole docs concatenated per source, then packed)."""
    rng = np.random.default_rng(seed)
    units, per = [], max(1, -(-n_units // len(FIT_SOURCES)))
    for s in FIT_SOURCES:
        files = sorted((ZIP32 / s).glob("part-*.docs.npy"))
        toks = []
        for f in rng.permutation(files):
            d = np.load(f)
            mm = np.memmap(str(f)[:-len(".docs.npy")] + ".bin", dtype=np.uint32, mode="r")
            for i in rng.permutation(np.flatnonzero(d["split"] == 0)):
                toks.append(np.asarray(mm[d["offset"][i]:d["offset"][i] + d["ntok"][i]], np.int64))
                if sum(map(len, toks)) > per * seg * 1.6:
                    break
            if sum(map(len, toks)) > per * seg * 1.6:
                break
        ev, _ = pd.pack(np.concatenate(toks))
        for j in range(per):
            if (j + 1) * seg <= len(ev):
                units.append(np.concatenate([[eos], ev[j * seg:(j + 1) * seg]]))
    return units[:n_units]


def cmd_init(a):
    from ilogs_research.finetune import qwen3 as Q
    model, tok, pd, spec, cfg, sub = setup(a)
    eos = tok.eos_token_id
    dev = torch.device("cuda")
    base, _ = score(model, sub, eos)
    # 1. capture q / k / v / softmax output of the target layers on train-split rows (QAT forward as the model runs)
    units = fit_units(pd, a.fit_units, a.seg, eos, a.seed)
    caps = {L: [] for L in a.layers}
    with torch.no_grad():
        for u in units:
            T = len(u)
            ids = torch.from_numpy(u)[None].to(dev); pos = torch.arange(T, device=dev)[None]
            doc = torch.zeros(1, T, dtype=torch.int32, device=dev)
            for L in a.layers:
                model.layers[L].capture = {}
            model.hidden(ids, pos, model.make_mask(doc, T, pos))
            for L in a.layers:
                caps[L].append((model.layers[L].capture, pos, doc)); model.layers[L].capture = None
    # 2. scan layers, fit each to its captured softmax output through o_proj
    torch.manual_seed(a.seed)
    Q.set_scan_layers(model, {L: dict(features=a.features, taps=a.taps) for L in a.layers})
    fit = {}
    for L in a.layers:
        layer = model.layers[L]
        sc = layer.scan
        for p in sc.parameters():
            p.requires_grad_(True)
        Wo = layer.o.merged_weights()[0].float()  # [d, nh * hd]
        masks = [Q.scan_mask(doc, pos, {sc.window}) for _, pos, doc in caps[L]]
        opt = torch.optim.Adam(sc.parameters(), lr=a.fit_lr / sc.GAIN)
        hist, t0 = [], time.time()

        def loss_of(i):
            c = caps[L][i][0]
            out = sc(c["q"], c["k"], c["v"], masks[i]).float()
            N = out.shape[0]
            e = (out - c["a"].float()).reshape(N, -1) @ Wo.t()
            r = c["a"].float().reshape(N, -1) @ Wo.t()
            return (e * e).sum() / (r * r).sum()
        n_fit = max(1, len(units) - 1)  # last unit held out
        for step in range(a.fit_steps):
            loss = loss_of(step % n_fit)
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 50 == 0 or step == a.fit_steps - 1:
                with torch.no_grad():
                    ho = float(loss_of(len(units) - 1)) if len(units) > 1 else float("nan")
                hist.append(dict(step=step, train=round(float(loss), 4), heldout=round(ho, 4)))
                print("fit", L, hist[-1], flush=True)
        for p in sc.parameters():
            p.requires_grad_(False)
        fit[str(L)] = dict(history=hist, seconds=round(time.time() - t0, 1), taps=sc.taps.mul(sc.GAIN).tolist())
    # 3. unhealed cost of the swap, then the start checkpoint (and a reload check)
    b, sec = score(model, sub, eos)
    rec = dict(model=a.model, layers=a.layers, features=a.features, taps=a.taps, seg=a.seg, nseg=a.nseg, fit_units=len(units),
               fit_steps=a.fit_steps, fit_lr=a.fit_lr, base_bits=base, bits=b, pct=rel(b, base), score_seconds=round(sec, 1), fit=fit,
               scan_spec=model.config["ilogs_scan_layers"])
    print("unhealed", rec["pct"], flush=True)
    if a.out:
        from safetensors.torch import save_file
        out, src = Path(a.out), Path(a.model)
        out.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.name != "config.json" and not (out / f.name).exists():
                (out / f.name).symlink_to(f)
        c2 = dict(cfg, ilogs_scan_layers=model.config["ilogs_scan_layers"])
        (out / "config.json").write_text(json.dumps(c2, indent=2))
        save_file({f"model.layers.{i}.self_attn.scan.{n}": p.detach().float().contiguous().cpu() for i, layer in enumerate(model.layers)
                   if layer.scan is not None for n, p in layer.scan.named_parameters()}, str(out / "ilogs_scan.safetensors"))
        a2 = argparse.Namespace(**vars(a)); a2.model = str(out)
        m2, *_ = setup(a2)
        e = sub["pairlogs"][0]
        import quality_diag as QD
        x1, x2 = QD.bits_of(model, e, eos).sum(), QD.bits_of(m2, e, eos).sum()
        rec["start_dir"], rec["reload_bits"] = str(out), [float(x1), float(x2)]
        print("reload check", x1, x2, flush=True)
        assert abs(x1 - x2) < 1e-6 * abs(x1) + 1e-3, (x1, x2)
    save(f"init_{a.name}", rec)


def cmd_score(a):
    model, tok, pd, spec, cfg, sub = setup(a)
    ref = json.loads(OUT.read_text())[a.ref]["base_bits"]
    b, sec = score(model, sub, tok.eos_token_id)
    rec = dict(model=a.model, seg=a.seg, nseg=a.nseg, ref=a.ref, bits=b, pct=rel(b, ref), seconds=round(sec, 1))
    print(a.name, rec["pct"], flush=True)
    save(f"score_{a.name}", rec)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("drop", "init", "score"):
        p = sp.add_parser(n)
        p.add_argument("--model", required=True)
        p.add_argument("--seg", type=int, default=16384)
        p.add_argument("--nseg", type=int, default=4)
        p.add_argument("--name", default="S1")
        p.add_argument("--layers", type=int, nargs="+", default=[0, 2, 4, 6, 7, 8, 9, 11, 13])
        if n == "init":
            p.add_argument("--features", type=int, default=4)
            p.add_argument("--taps", type=int, default=2)
            p.add_argument("--fit-units", type=int, default=9)
            p.add_argument("--fit-steps", type=int, default=400)
            p.add_argument("--fit-lr", type=float, default=3e-3)
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--out", default=None)
        if n == "score":
            p.add_argument("--ref", default="drop_kvw16_B_s16384")
    a = ap.parse_args()
    dict(drop=cmd_drop, init=cmd_init, score=cmd_score)[a.cmd](a)


if __name__ == "__main__":
    main()
