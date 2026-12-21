"""Unhealed bits of attention-window cuts on the float pair model of ilogs-gpu-v17.6-s4k (no training).

Same evaluation as moe_fication.py (pair_eval --mode ev: residual stream packed with the model's 4,096-pair dictionary, 4,096-event
segments, one row per segment, fa4 attention with per-layer windows, the checkpoint's QAT spec): bits = -log2 q(event) on the
first NE segments of enwik8, pairlogs (cached GB streams) and heldout agent. Each config replaces the per-layer windows
(config.json "ilogs_windows" = [64,128,64,1024,64,128,64,64,64,64,2048,64,128,64]; layers 3 and 10 are the long ones) through
qwen3.set_layer_windows; bits change vs the shipped windows in %.
Writes data/benchmarks/results/attn/win_bits.json (incremental). Run (1 GPU): .venv/bin/python data/benchmarks/attn_win_bits.py"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("AB_CODE", str(ROOT))); sys.path.insert(1, str(ROOT)); sys.path.insert(2, str(ROOT / "data" / "benchmarks"))
from ilogs_research.finetune import qwen3 as Q, pairs as PP  # noqa: E402
import pair_eval  # noqa: E402
from moe_fication import seg_bits, MODEL, S  # noqa: E402

OUT = ROOT / "data/benchmarks/results/attn/win_bits.json"
BASE = [64, 128, 64, 1024, 64, 128, 64, 64, 64, 64, 2048, 64, 128, 64]


def cut(l3=None, l10=None, loc=None):
    w = list(BASE)
    if l3 is not None:
        w[3] = l3
    if l10 is not None:
        w[10] = l10
    if loc:
        w = [loc.get(x, x) if i not in (3, 10) else x for i, x in enumerate(w)]
    return w


CONFIGS = {
    "base": BASE,
    "g512_1024": cut(512, 1024),            # both globals halved
    "g256_512": cut(256, 512),              # both quartered
    "l3_512": cut(l3=512), "l3_256": cut(l3=256),
    "l10_1024": cut(l10=1024), "l10_512": cut(l10=512),
    "l3_64": cut(l3=64),                    # layer 3 dropped to a local
    "l10_64": cut(l10=64),                  # layer 10 dropped to a local
    "loc32_64": cut(loc={64: 32, 128: 64}),  # locals halved
    "loc32": cut(loc={64: 32}),             # only the 64 locals halved
    "g512_1024_loc32_64": cut(512, 1024, {64: 32, 128: 64}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ne", type=int, default=32)
    ap.add_argument("--sets", nargs="+", default=["pairlogs", "enwik8", "agent"])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    a = ap.parse_args()
    from ilogs_research.finetune import prepare as P
    cfg = json.loads((Path(MODEL) / "config.json").read_text())
    assert cfg["ilogs_windows"] == BASE, cfg["ilogs_windows"]
    spec = ",".join(f"{k}={v}" for k, v in cfg.get("ilogs_qat", {}).items())
    tok = P.tokenizer(MODEL); eos = tok.eos_token_id
    model = Q.load(MODEL, 0, 0, torch.device("cuda"), attn="fa4")
    if "e=" in spec:
        Q.embed_qat(model, dict(x.split("=") for x in spec.split(","))["e"])
    pd = PP.PairDict(cfg["ilogs_pairs"]["path"])
    Q.set_qat(spec); Q.MAX_UNIT = 8193 * 2
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res.update(model=MODEL, ne=a.ne, S=S, base_windows=BASE)
    data = {}
    for name in a.sets:
        segs, _ = pair_eval.stream_of(name, tok)
        ev = pd.pack(np.concatenate(segs))[0]
        data[name] = [ev[i:i + S] for i in range(0, len(ev), S)][:a.ne]
    t0 = time.time()
    for key in a.configs:
        w = CONFIGS[key]
        Q.set_layer_windows(model, {i: x for i, x in enumerate(w)})
        assert [l.win or 1024 for l in model.layers] == w, [l.win for l in model.layers]
        r = res.setdefault("configs", {}).setdefault(key, dict(windows=w))
        for name in a.sets:
            if name in r:
                continue
            with torch.no_grad():
                b, n = seg_bits(model, data[name], eos)
            r[name] = dict(bits=b, events=n, bits_per_event=b / n)
            print(key, name, round(b / n, 4), f"{time.time() - t0:.0f}s", flush=True)
            OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps(res, indent=1) + "\n")
    base = res["configs"].get("base", {})
    for key, r in res["configs"].items():
        r["change_pct"] = {nm: round(100 * (r[nm]["bits"] / base[nm]["bits"] - 1), 3) for nm in a.sets if nm in r and nm in base}
        if r["change_pct"]:
            r["change_pct"]["mean"] = round(sum(r["change_pct"].values()) / len(r["change_pct"]), 3)
        print(key, r["change_pct"], flush=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
