"""Cheap 1-GPU probes on ilogs-gpu-v15.3 (v15b) toward faster H100 unzip (attention-bound), asked by ilogs-main 2026-12-09.
No training. Results in data/benchmarks/results/v16_probes/.

A  graded windows: some windowed layers get a shorter window W (256 / 512, plus the same 4 sinks) on v15b's weights under
   v14.1's QAT spec (the checkpoint's ilogs_qat). The model's forward is unchanged (QAT, quantized K / V, static steps); only
   the attention core of the overridden layers changes: kernels.fa4_window is replaced, for those layers, by flex attention
   with the varlen rule  same unit & k <= p & (k >= p - W + 1 or k < 4)  (kernels.window_visible with window W). Arm "w1024"
   routes every windowed layer through the same flex path with W = 1,024: it must reproduce the unchanged model.
     window ARM [--engine]   heldout_eval (the gate: bits per byte incl. copies, main view 8K and by-position view 32K, sets
                             heldout_sets_ml.json) as  win_<ARM>.json, then with --engine the held-out engine sets
                             (/data20/chandan.singh/data/heldout_engine/{agent,syslog}: minify -> hoist 64 -> dedup 48 / 192
                             per file, D.zip_units) at S 8,192 and 32,768 as engine_<ARM>.json
   Arms: ARMS below (stored layer indices of v15b's 16 windowed layers; globals are stored 1, 6, 8, 14).
C  logit lens (v15b float, no QAT) on heldout_agent / heldout_syslog, main view (S 8,192): per exit layer L (the output of the
   first L layers, then the final norm and the tied head) the share of tokens whose argmax is the target, agrees with the final
   argmax, the bits per token there; and the share of tokens with final p_max >= 0.99, with the same shares among them.
     lens
Run: slurm_scripts/il02_v16_probe.sbatch (CMD="window lo8_512 --engine" ...)
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs_research.finetune import heldout_eval as H, qwen3 as Q, kernels as K, data as D, prepare as P  # noqa: E402

MODEL = "/data20/chandan.singh/runs/lp03_ft/v15b_heal/merged"
SPEC = "k=c8,q=r8,v=s8,x=int8,w=int8,h=int8,e=m63,a=s8"  # v14.1's QAT spec (= v15b's ilogs_qat; K4 off)
OUT = ROOT / "data/benchmarks/results/v16_probes"
ENGINE = Path("/data20/chandan.singh/data/heldout_engine")
WINDOWED = [0, 2, 3, 4, 5, 7, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19]
LO8, HI8 = WINDOWED[:8], WINDOWED[8:]
ARMS = {"w1024": {i: 1024 for i in WINDOWED},
        "lo8_512": {i: 512 for i in LO8}, "lo8_256": {i: 256 for i in LO8},
        "hi8_512": {i: 512 for i in HI8}, "hi8_256": {i: 256 for i in HI8},
        "alt8_512": {i: 512 for i in WINDOWED[::2]},
        "lo4_256_lo8_512": {**{i: 512 for i in LO8}, **{i: 256 for i in LO8[:4]}},
        "all16_512": {i: 512 for i in WINDOWED}}

# ------------------------------------------------------------------ A: per-layer windows
_CUR = [None]
_ORIG = K.fa4_window
_BM = {}


def _flex_window(q, k, v, cu, max_len, scale):
    W = _CUR[0]
    if W is None:
        return _ORIG(q, k, v, cu, max_len, scale)
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    N = q.shape[0]
    key = (W, N, cu.cpu().numpy().tobytes())
    if key not in _BM:
        idx = torch.arange(N, device=q.device)
        doc = torch.searchsorted(cu[1:].long(), idx, right=True).clamp(max=len(cu) - 2)
        lp = idx - cu.long()[doc]

        def fn(b, h, qi, ki):
            return (doc[qi] == doc[ki]) & (ki <= qi) & ((ki >= qi - (W - 1)) | (lp[ki] < K.SINKS))
        if len(_BM) > 64:
            _BM.clear()
        _BM[key] = create_block_mask(fn, None, None, N, N, device=q.device, _compile=True)
    if "flex" not in _BM:
        _BM["flex"] = torch.compile(flex_attention, dynamic=False)
    t = lambda z: z.transpose(0, 1)[None]
    a = _BM["flex"](t(q), t(k), t(v), block_mask=_BM[key], enable_gqa=True, scale=scale)
    return a[0].transpose(0, 1)


def override(model, arm):
    """Windowed layers of model get ARMS[arm]'s windows (through _flex_window)."""
    win = ARMS[arm]
    for i, layer in enumerate(model.layers):
        if i in win:
            assert layer.window, f"layer {i} is not windowed"
            orig = layer.forward

            def fwd(*a, _o=orig, _w=win[i], **kw):
                _CUR[0] = _w
                try:
                    return _o(*a, **kw)
                finally:
                    _CUR[0] = None
            layer.forward = fwd
    return model


def engine_sets(tok):
    """{set: {S: (segments, bytes, copy bytes)}} of the held-out engine sets (cached as token arrays)."""
    cache = Path("/data20/chandan.singh/cache/v16_engine_sets.npz")
    out = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        for name, Ss in meta.items():
            out[name] = {}
            for S, (n, nb, cb) in Ss.items():
                out[name][int(S)] = ([z[f"{name}_{S}_{i}"] for i in range(n)], nb, cb)
        return out
    arrs, meta = {}, {}
    for name in ("agent", "syslog"):
        raws = [f.read_bytes() for f in sorted((ENGINE / name).glob("*.txt"))]
        meta[name] = {}
        out[name] = {}
        for S in (8192, 32768):
            segs, nb, cb, _ = D.zip_units(tok, raws, S=S, m_far=48, m_near=192, hoist_t=64)
            out[name][S] = (segs, nb, cb)
            meta[name][str(S)] = (len(segs), nb, cb)
            for i, s in enumerate(segs):
                arrs[f"{name}_{S}_{i}"] = np.asarray(s, np.uint32)
    np.savez(cache, meta=json.dumps(meta), **arrs)
    return out


def score_segments(model, segs, S, eos):
    """Total bits of segments ([EOS] first, one segment per row of S + 1 padded to 128)."""
    T = -(-(S + 1) // 128) * 128
    bits = 0.0
    for s in segs:
        n = len(s)
        ids = np.full(T, eos, np.int64); ids[1:n + 1] = s
        lab = np.full(T, -100, np.int64); lab[:n] = s
        doc = np.zeros(T, np.int32); doc[n + 1:] = 1
        pos = np.arange(T, dtype=np.int64); pos[n + 1:] -= n + 1
        ids_t, pos_t, doc_t, lab_t = (torch.from_numpy(x)[None].cuda() for x in (ids, pos, doc, lab))
        with torch.no_grad():
            h = model.hidden(ids_t, pos_t, model.make_mask(doc_t, T, pos_t))
            bits += float(Q.fused_ce(h[0], model.embed, lab_t[0])) / math.log(2)
    return bits


def window(a):
    OUT.mkdir(parents=True, exist_ok=True)
    K.fa4_window = _flex_window
    _load = Q.load  # heldout_eval imports qwen3.load inside main
    Q.load = lambda *x, **k: override(_load(*x, **k), a.arm)
    if not a.skip_gate:
        sys.argv = ["heldout_eval", "--models", f"win_{a.arm}={MODEL}", "--qat", SPEC, "--sets", str(H.RES / "heldout_sets_ml.json"), "--no-sens"]
        H.main()
        src = H.RES / "heldout" / f"win_{a.arm}.json"
        (OUT / src.name).write_text(src.read_text()); src.unlink()
    if a.engine:
        score_engine(MODEL, a.arm, dict(arm=a.arm, windows=ARMS[a.arm]))


def score_engine(path, tag, extra):
    """Held-out engine sets at S 8,192 / 32,768 with the model at path (its config's windows; any override already applied)
    under SPEC -> engine_<tag>.json."""
    if True:
        dev = torch.device("cuda")
        tok = P.tokenizer(MODEL)
        Q.set_qat(SPEC)
        model = Q.load(path, 0, 0, dev, attn="fa4")
        Q.MAX_UNIT = 32769
        sets = engine_sets(tok)
        res = dict(model=path, **extra, qat=SPEC, sets={})
        for name, by in sets.items():
            for S, (segs, nb, cb) in by.items():
                t0 = time.time()
                b = score_segments(model, segs, S, tok.eos_token_id)
                res["sets"].setdefault(name, {})[str(S)] = dict(bytes=nb, copy_bytes=cb, segments=len(segs), bits=round(b, 1),
                                                                bpb_copies=round((b + 8 * cb) / nb, 6), seconds=round(time.time() - t0))
                print(name, S, res["sets"][name][str(S)], flush=True)
        (OUT / f"engine_{tag}.json").write_text(json.dumps(res, indent=1) + "\n")


# ------------------------------------------------------------------ C: logit lens
def lens(a):
    import torch.nn.functional as F
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    Q.set_qat(None)
    model = Q.load(MODEL, 0, 0, dev, attn="fa4")
    tok = P.tokenizer(MODEL)
    eos = tok.eos_token_id
    sets = json.loads((H.RES / "heldout_sets_ml.json").read_text())["sets"]
    Ls = [int(x) for x in a.layers.split(",")]
    res = dict(model=MODEL, qat=None, exit_layers=Ls, view="main (S 8,192, heldout_eval.V6)", sets={})
    for name in ("heldout_agent", "heldout_syslog"):
        texts = [t for _, t in H.read_docs(sets[name]["docs"])]
        segs, nb, cb = H.units_of(tok, texts)
        acc = {L: dict(correct=0, agree=0, bits=0.0, conf_correct=0, conf_agree=0) for L in Ls + [len(model.layers)]}
        n = conf = 0
        S = 8192
        T = -(-(S + 1) // 128) * 128
        for s in segs:
            m = len(s)
            ids = np.full(T, eos, np.int64); ids[1:m + 1] = s
            doc = np.zeros(T, np.int32); doc[m + 1:] = 1
            pos = np.arange(T, dtype=np.int64); pos[m + 1:] -= m + 1
            ids_t, pos_t, doc_t = (torch.from_numpy(x)[None].to(dev) for x in (ids, pos, doc))
            y = torch.from_numpy(np.asarray(s, np.int64)).to(dev)
            with torch.no_grad():
                mask = model.make_mask(doc_t, T, pos_t)
                x = F.embedding(ids_t, model.embed)
                cos, sin = Q.rope_tables.__wrapped__(pos_t, model.inv_freq, x.dtype)
                hs = {}
                for li, layer in enumerate(model.layers):
                    x = layer(x, cos, sin, mask)
                    if li + 1 in acc:
                        hs[li + 1] = model.norm(x)[0, :m]
                outs = {}
                for L, h in hs.items():
                    am, bt, pm = [], [], []
                    for c in range(0, m, 4096):
                        lg = (h[c:c + 4096] @ model.embed.t()).float()
                        lse = torch.logsumexp(lg, -1)
                        yy = y[c:c + 4096]
                        bt.append((lse - lg.gather(1, yy[:, None])[:, 0]) / math.log(2))
                        mx, ix = lg.max(-1)
                        am.append(ix); pm.append(torch.exp(mx - lse))
                    outs[L] = (torch.cat(am), torch.cat(bt), torch.cat(pm))
                fin = outs[len(model.layers)]
                cm = fin[2] >= 0.99
                n += m; conf += int(cm.sum())
                for L, (am, bt, pm) in outs.items():
                    r = acc[L]
                    r["correct"] += int((am == y).sum()); r["agree"] += int((am == fin[0]).sum()); r["bits"] += float(bt.double().sum())
                    r["conf_correct"] += int(((am == y) & cm).sum()); r["conf_agree"] += int(((am == fin[0]) & cm).sum())
        fb = acc[len(model.layers)]["bits"]
        res["sets"][name] = dict(tokens=n, final_pmax_ge_099=round(conf / n, 4), final_bits_per_token=round(fb / n, 4), by_exit_layer={
            str(L): dict(argmax_correct=round(r["correct"] / n, 4), agrees_with_final=round(r["agree"] / n, 4), bits_per_token=round(r["bits"] / n, 4),
                         bits_vs_final_pct=round(100 * (r["bits"] / fb - 1), 1),
                         among_final_pmax_ge_099=dict(argmax_correct=round(r["conf_correct"] / max(1, conf), 4), agrees_with_final=round(r["conf_agree"] / max(1, conf), 4)))
            for L, r in acc.items()})
        print(name, json.dumps(res["sets"][name]), flush=True)
    (OUT / "lens_v15b.json").write_text(json.dumps(res, indent=1) + "\n")


def table():
    """Summary of A: % bits per byte vs v15b (unchanged, zz15h_v15b_off) on the gate sets [8K, 32K] and vs arm w1024 on the engine sets."""
    ref = json.loads((H.RES / "v11/v14_probes/zz15h_v15b_off.json").read_text())
    eref = json.loads((OUT / "engine_w1024.json").read_text()) if (OUT / "engine_w1024.json").exists() else None
    out = {}
    for arm in ARMS:
        f = OUT / f"win_{arm}.json"
        if not f.exists():
            continue
        x = json.loads(f.read_text())
        r = {}
        for g in ("sets", "secondary"):
            for s, v in x.get(g, {}).items():
                b = ref[g][s]
                r[s.replace("heldout_", "")] = [round(100 * (v["bpb_copies"] / b["bpb_copies"] - 1), 2),
                                                round(100 * (v["by_position"]["bpb_copies"] / b["by_position"]["bpb_copies"] - 1), 2) if "by_position" in v else None]
        e = OUT / f"engine_{arm}.json"
        if e.exists() and eref:
            ex = json.loads(e.read_text())["sets"]
            for s, by in ex.items():
                r["engine_" + s] = [round(100 * (by[S]["bpb_copies"] / eref["sets"][s][S]["bpb_copies"] - 1), 2) for S in ("8192", "32768")]
        out[arm] = r
        print(arm, r)
    (OUT / "window_summary.json").write_text(json.dumps(dict(note="% bits per byte incl. copies vs v15b unchanged under v14.1's spec, [S 8K, 32K]; "
                                                            "engine_* vs arm w1024 (flex path, same windows as v15b)", windows={k: ARMS[k] for k in out}, pct=out), indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["window", "lens", "table", "engine"])
    ap.add_argument("--model", default=None, help="engine: a checkpoint scored with its own config (e.g. a heal with per-layer windows)")
    ap.add_argument("arm", nargs="?")
    ap.add_argument("--engine", action="store_true")
    ap.add_argument("--skip-gate", action="store_true")
    ap.add_argument("--layers", default="6,8,12")
    a = ap.parse_args()
    {"window": window, "lens": lens, "table": lambda a: table(),
     "engine": lambda a: score_engine(a.model, a.arm, dict(windows=json.loads((Path(a.model) / "config.json").read_text()).get("ilogs_windows")))}[a.cmd](a)


if __name__ == "__main__":
    main()
