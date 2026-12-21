"""Check of per-layer windows in the training path (qwen3.set_layer_windows, kernels.fa4_window(window=W); v15w512 heal, 2026-12-09).
On v15b under v14.1's QAT spec, 4 segments of the held-out engine sets (S 8,192 and 32,768):
  1. W = 1,024 given explicitly to the 16 windowed layers (the new kernel argument) == the unchanged model (bit-identical bits)
  2. lo8_512 through the training path == lo8_512 through v16_probes.py's flex override (eval only), bits per token
  3. a backward pass through the 512-key layers (finite gradients, nonzero on the overridden layers)
  4. config round trip: the model's config with "ilogs_windows" (no "ilogs_window") loads back with the same windows
Writes data/benchmarks/results/v16_probes/layer_windows_check.json. Run on 1 GPU (slurm_scripts/il02_v16_probe.sbatch style)."""
import json, math, shutil, sys, tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data/benchmarks"))
from ilogs_research.finetune import qwen3 as Q, kernels as K, prepare as P  # noqa: E402
import v16_probes as V  # noqa: E402

LO8 = {i: 512 for i in V.LO8}


def bits(model, segs, S, eos):
    out = []
    for s in segs:
        out.append(V.score_segments(model, [s], S, eos))
    return np.asarray(out)


def main():
    dev = torch.device("cuda")
    tok = P.tokenizer(V.MODEL)
    eos = tok.eos_token_id
    sets = V.engine_sets(tok)
    Q.set_qat(V.SPEC)
    Q.MAX_UNIT = 32769
    res = {}
    for S in (8192, 32768):
        segs = sets["agent"][S][0][:2] + sets["syslog"][S][0][:2]
        m = Q.load(V.MODEL, 0, 0, dev, attn="fa4")
        b0 = bits(m, segs, S, eos)
        Q.set_layer_windows(m, {i: 1024 for i in V.WINDOWED})
        assert "ilogs_windows" not in m.config  # 1,024 everywhere: nothing to record
        for i in V.WINDOWED:
            m.layers[i].win = 1024  # force the explicit kernel argument
        b1 = bits(m, segs, S, eos)
        for i in V.WINDOWED:
            m.layers[i].win = None
        Q.set_layer_windows(m, LO8)
        b2 = bits(m, segs, S, eos)
        cfg = dict(m.config)
        del m
        m = V.override(Q.load(V.MODEL, 0, 0, dev, attn="fa4"), "lo8_512")
        K.fa4_window = V._flex_window
        b3 = bits(m, segs, S, eos)
        K.fa4_window = V._ORIG
        del m
        ntok = sum(len(s) for s in segs)
        res[str(S)] = dict(segments=len(segs), tokens=ntok, w1024_explicit_identical=bool(np.array_equal(b0, b1)),
                           w1024_max_abs_bits=float(np.abs(b1 - b0).max()),
                           lo8_512_train_path_bits_per_token=round(float(b2.sum()) / ntok, 5), lo8_512_flex_override_bits_per_token=round(float(b3.sum()) / ntok, 5),
                           lo8_512_train_vs_flex_pct=round(100 * (b2.sum() / b3.sum() - 1), 4), lo8_512_vs_unchanged_pct=round(100 * (b2.sum() / b0.sum() - 1), 3))
        print(S, res[str(S)], flush=True)
    # 3. backward
    m = Q.load(V.MODEL, 0, 0, dev, attn="fa4")
    m.enable_full_ft()
    Q.set_layer_windows(m, LO8)
    s = sets["agent"][8192][0][0]
    T = 8320
    ids = np.full(T, eos, np.int64); ids[1:len(s) + 1] = s
    lab = np.full(T, -100, np.int64); lab[:len(s)] = s
    doc = np.zeros(T, np.int32); doc[len(s) + 1:] = 1
    pos = np.arange(T, dtype=np.int64); pos[len(s) + 1:] -= len(s) + 1
    ids_t, pos_t, doc_t, lab_t = (torch.from_numpy(x)[None].to(dev) for x in (ids, pos, doc, lab))
    h = m.hidden(ids_t, pos_t, m.make_mask(doc_t, T, pos_t))
    loss = Q.fused_ce(h[0], m.embed, lab_t[0]) / max(1, len(s))
    loss.backward()
    gn = [float(layer.qkv.weight.grad.norm()) if layer.qkv.weight.grad is not None else None for layer in m.layers]
    res["backward"] = dict(loss_nats=round(float(loss), 5), qkv_grad_norms=[round(g, 6) if g is not None else None for g in gn],
                           finite=all(g is not None and math.isfinite(g) and g > 0 for g in gn))
    # 4. config round trip
    d = Path(tempfile.mkdtemp(dir="/data20/chandan.singh/tmp"))
    for f in Path(V.MODEL).iterdir():
        if f.name != "config.json":
            (d / f.name).symlink_to(f)
    c = json.loads((Path(V.MODEL) / "config.json").read_text())
    c.pop("ilogs_window"); c["ilogs_windows"] = cfg["ilogs_windows"]
    (d / "config.json").write_text(json.dumps(c))
    m2 = Q.load(str(d), 0, 0, dev, attn="fa4")
    from ilogs.engine.qwen3 import layer_windows
    res["config"] = dict(ilogs_windows=cfg["ilogs_windows"], ilogs_window_dropped="ilogs_window" not in cfg,
                         reload_same=[(l.window, l.win) for l in m2.layers] == [(i in V.WINDOWED, LO8.get(i)) for i in range(len(m2.layers))],
                         engine_layer_windows=layer_windows(c)[0])
    shutil.rmtree(d)
    print(json.dumps({k: res[k] for k in ("backward", "config")}), flush=True)
    V.OUT.mkdir(parents=True, exist_ok=True)
    (V.OUT / "layer_windows_check.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
