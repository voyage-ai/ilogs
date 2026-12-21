"""il02-kvw (2026-12-12): per-KV-head windows in the training forward (qwen3.set_head_windows), checked against report 01c's
head-split rate diagnostic (codesign_routes.py, v27g), then an unhealed re-rank of the kept full heads on v28q.

Same clips as codesign_routes.py (10 fitting clips per CCBench / Agent Waste, 12 test clips per source of the 96 MB set, 2,047
events each), QAT path of each checkpoint. Modes on the test clips:
  v27g: dense (native fa4) | learned4_real (01c ranking, set_head_windows, real fa4 path) | learned4_patch (codesign_routes' own
        float attend, should equal routes' "learned4") | learned4_locals_real (+ locals 64 -> 53, 128 -> 117 via set_layer_windows)
  v28q: the same, plus a per-head re-rank (routes' fit: one head long at a time on the fitting clips) and arms with the re-ranked
        heads and with short = 245.
Writes data/benchmarks/results/fk/kvw_probe.json. Run on 1 H100 (slurm_scripts/il02_kvw_probe.sbatch)."""
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "data/benchmarks")]
from codesign_memory import WIDTHS, dataset, samples
from codesign_routes import measure
from passdp_bench import write
from passdp_data import corpus
from quality_diag import bits_of, load_model
from ilogs_research.finetune import qwen3 as Q
from ilogs_research.finetune.splice import MARKER

OUT = ROOT / "data/benchmarks/results/fk/kvw_probe.json"
RUNS = "/data20/chandan.singh/runs/lp03_ft"
MODELS = {"v27g": f"{RUNS}/v27g_heal/merged", "v28q": f"{RUNS}/v28q_heal/merged"}
LONG = {512: 3, 1024: 10}  # window -> stored layer
SHORT = {512: 117, 1024: 181}
LOCALS = {64: 53, 128: 117}


def real(model, eos, clips, keep, short=SHORT, locals_=False):
    """Bits per source with set_head_windows (and set_layer_windows for the locals); restores the model after."""
    old = [(l.win, l.head_win) for l in model.layers]
    cfg = {k: model.config.get(k) for k in ("ilogs_windows", "ilogs_head_windows")}
    if locals_:
        Q.set_layer_windows(model, {i: LOCALS[l.win] for i, l in enumerate(model.layers) if l.win in LOCALS})
    if keep is not None:
        Q.set_head_windows(model, [[LONG[w], h, short[w], 4] for w in WIDTHS for h in range(8) if h not in keep[w]])
    out = {}
    with torch.no_grad():
        for name, seqs in clips.items():
            vals = [float(bits_of(model, e, eos).sum()) for e in seqs]
            out[name] = dict(bits=sum(vals), per_clip=vals, events=sum(int((e != MARKER).sum()) for e in seqs))
    for l, (w, hw) in zip(model.layers, old):
        l.win, l.head_win = w, hw
    model.config.update(cfg)
    return out


def total(r):
    return sum(v["bits"] for v in r.values())


def run():
    torch.manual_seed(97)
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.perf_counter()
    routes = json.loads((ROOT / "data/benchmarks/results/fk/codesign_routes.json").read_text())
    ranked01c = {int(w): v for w, v in routes["ranked"].items()}
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res.update(job=os.environ.get("SLURM_JOB_ID"), ranked_01c=ranked01c)
    train = test = None
    for tag in sys.argv[1:] or ["v27g", "v28q"]:
        model, tok, dictionary, *_ = load_model(SimpleNamespace(model=MODELS[tag], qat=None, master=None))
        eos = tok.eos_token_id
        if test is None:
            tr, info = corpus("dev")
            train = samples(tr, {k: d["documents"] for k, d in info["sources"].items()}, dictionary, 10)
            texts, info = dataset()
            test = {k: v[12:] for k, v in samples(texts, info["sources"], dictionary, 24).items()}
        r = res.setdefault(tag, {"modes": {}})
        keep4 = {w: ranked01c[w][:4] for w in WIDTHS}
        modes = {"dense": lambda: real(model, eos, test, None),
                 "learned4_real": lambda: real(model, eos, test, keep4),
                 "learned4_patch": lambda: measure(model, eos, test, keep4),
                 "learned4_locals_real": lambda: real(model, eos, test, keep4, locals_=True),
                 "locals_real": lambda: real(model, eos, test, None, locals_=True)}
        if tag == "v28q":
            fit = {}
            for w in WIDTHS:  # routes' fit: only head h of layer w long, every other long head short (both layers)
                fit[w] = [total(measure(model, eos, train, {**{x: [] for x in WIDTHS}, w: [h]})) for h in range(8)]
            ranked = {w: sorted(range(8), key=lambda h: fit[w][h]) for w in WIDTHS}
            r.update(fit_bits=fit, ranked=ranked)
            print("RANKED", ranked, flush=True)
            keepn = {w: ranked[w][:4] for w in WIDTHS}
            modes.update({"rerank4_locals_real": lambda: real(model, eos, test, keepn, locals_=True),
                          "learned4_s245_locals_real": lambda: real(model, eos, test, keep4, {512: 245, 1024: 245}, locals_=True),
                          "rerank4_s245_locals_real": lambda: real(model, eos, test, keepn, {512: 245, 1024: 245}, locals_=True)})
        for name, fn in modes.items():
            r["modes"][name] = fn()
            d = total(r["modes"]["dense"])
            print(tag, name, round(total(r["modes"][name])), f"{100 * (total(r['modes'][name]) / d - 1):+.3f}%", flush=True)
            write(OUT, res)
        del model
        torch.cuda.empty_cache()
    res.update(complete=True, wall_s=time.perf_counter() - t0)
    write(OUT, res)


if __name__ == "__main__":
    run()
