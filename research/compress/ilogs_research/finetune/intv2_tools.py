"""Research tools for the ilogs-int-v2 reference (ilogs/engine/intv2_ref.py): the builder that turns a QAT checkpoint into an
integer model file, test vectors, and bits against the float model.

    python -m ilogs_research.finetune.intv2_tools build|vector|eval ...   (see ilogs/engine/intv2_ref.py)
"""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import torch
from ilogs.engine.intv2_ref import *  # noqa: F401,F403  (the reference this builds, checks and evaluates)
from ilogs.engine import intv2_ref as _ref  # noqa: E402


# ------------------------------------------------------------------ builder
def mult(val, bits=14):
    """val float64 > 0 -> (m, sh) int64 with val ~= m 2^-sh, 2^bits <= m <= 2^(bits + 1)."""
    val = torch.as_tensor(val, dtype=F64)
    sh = bits - torch.floor(torch.log2(val))
    m = torch.round(val * torch.pow(torch.tensor(2.0, dtype=F64), sh))
    assert bool((val > 0).all()) and bool((m <= (1 << (bits + 1))).all()) and bool((sh.abs() < 62).all())
    return m.to(I64), sh.to(I64)


def pow2_exp(mx, n=127):
    """e with 2^e the smallest power-of-two step s such that mx <= n s."""
    return torch.ceil(torch.log2(torch.as_tensor(mx, dtype=F64).clamp(min=1e-20) / n)).to(I64)


def build(a):
    from safetensors.torch import load_file, save_file
    from ilogs_research.finetune import intfmt, qwen3 as Q
    src = Path(a.src)
    cfg = json.loads((src / "config.json").read_text())
    assert (cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["intermediate_size"]) == (DM, H, HK, HD, FF)
    assert not cfg.get("ilogs_kv_heads") and cfg.get("ilogs_qat", {}).get("w") == "int8", "needs a w=int8 QAT checkpoint with 8 KV heads in every layer"
    L, window = cfg["num_hidden_layers"], cfg.get("ilogs_window")
    # static scales: max |k / c|, max |q c| per layer and max |v| per channel on validation text (intfmt.calibrate)
    dev = torch.device("cuda")
    Q.Layer.forward = intfmt.layer_forward
    fm = Q.load(src, 0, 0, dev, attn="fa4")
    for i, layer in enumerate(fm.layers):
        layer._li = i
    intfmt.calibrate(fm, dev, cfg["eos_token_id"])
    stats = [dict(kc=float(s["kc"]), qc=float(s["qc"]), v=s["v"].double().cpu()) for s in intfmt.STATE["stats"]]
    del fm
    sd = {k: v.to(F64) for k, v in load_file(str(src / "model.safetensors")).items()}
    w8 = load_file(str(src / "model_int8.safetensors"))
    out, report = {}, {}

    def lin(name, keys, colscale):
        """int8 rows and scales of the QAT grid (merge_and_save's model_int8); colscale: the real factor of each output besides the row's weight scale."""
        q = torch.cat([w8[k + ".int8"] for k in keys])
        sc = torch.cat([w8[k + ".scale"].double().reshape(-1) for k in keys])
        for k in keys:  # the merged bf16 weights are these integers times their scale
            assert torch.allclose(w8[k + ".int8"].double() * w8[k + ".scale"].double(), sd[k], rtol=1e-2, atol=1e-6), k
        out[name + ".w"] = q
        out[name + ".m"], out[name + ".sh"] = mult(sc * colscale)

    for i in range(L):
        p, o = f"model.layers.{i}.", f"l{i}."
        st = stats[i]
        g1, g2 = sd[p + "input_layernorm.weight"], sd[p + "post_attention_layernorm.weight"]
        gq, gk = sd[p + "self_attn.q_norm.weight"], sd[p + "self_attn.k_norm.weight"]
        c = torch.maximum(gk[:HD // 2].abs(), gk[HD // 2:].abs()).clamp(min=1e-6).repeat(2)
        ev = pow2_exp(st["v"])                                   # [8, 128] log2 of each channel's V step
        ek = int(pow2_exp(st["kc"]))                             # log2 of the K / c step
        emin = int(ev.min())
        # one score unit = 2^-SH / 64 of a factor of two: s_q s_k 64 / (ln 2 sqrt(128)) = 2^-SH, with max |q c| / s_q <= QMAX
        SH = max(0, math.floor(math.log2(QMAX * math.log(2) * math.sqrt(HD) / (st["qc"] * 64 * 2.0 ** ek))))
        sq = 2.0 ** -SH * math.log(2) * math.sqrt(HD) / (64 * 2.0 ** ek)
        gqc = gq * c
        out[o + "G1"] = torch.round(g1 / g1.abs().max() * (1 << 14)).to(torch.int32)
        out[o + "G2"] = torch.round(g2 / g2.abs().max() * (1 << 14)).to(torch.int32)
        out[o + "Gq"] = torch.round(gqc / gqc.abs().max() * (1 << 14)).to(torch.int32)
        out[o + "Gk"] = torch.round(gk / c * (1 << 14)).to(torch.int32)
        mq, shq = mult(float(gqc.abs().max()) * math.sqrt(HD) / (TQ * sq))
        mk, shk = mult(math.sqrt(HD) / (TQ * 2.0 ** ek))
        out[o + "qk"] = torch.tensor([int(mq), int(shq), int(mk), int(shk), SH], dtype=I64)
        out[o + "ev"] = (ev - emin).to(torch.int8)
        n1 = float(g1.abs().max()) * math.sqrt(DM) / (127 * 2.0 ** 30)     # real factor of X8 * rs * 2^rs0 after norm8
        n2 = float(g2.abs().max()) * math.sqrt(DM) / (127 * 2.0 ** 30)
        vcol = torch.pow(torch.tensor(2.0, dtype=F64), -ev.double()).reshape(-1)
        lin(o + "qkv", [p + f"self_attn.{n}_proj.weight" for n in "qkv"],
            n1 * torch.cat([torch.full(((H + HK) * HD,), 2.0 ** FQK, dtype=F64), vcol]))
        lin(o + "o", [p + "self_attn.o_proj.weight"], 2.0 ** (emin - OSH + FRES) / 127)
        lin(o + "gu", [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"], n2 * 2.0 ** FACT)
        lin(o + "down", [p + "mlp.down_proj.weight"], 2.0 ** (FRES - FACT) / 127)
        report[f"l{i}"] = dict(SH=SH, k_step_log2=ek, v_step_log2=[int(ev.min()), int(ev.max())], max_kc=st["kc"], max_qc=st["qc"], q_step=sq)
    emb = sd["model.embed_tokens.weight"]
    out["emb"] = torch.round(emb * (1 << FRES)).to(torch.int32)
    Wg = emb * sd["model.norm.weight"][None]
    nrm = Wg.norm(dim=1)
    sc = (4096 - 0.5 * math.sqrt(DM)) / nrm.clamp_min(1e-300)
    Wq = torch.round(Wg * sc[:, None])
    assert int((Wq * Wq).sum(1).max()) <= 1 << 24
    out["head.w"] = Wq.to(torch.int16)
    out["head.m"], out["head.sh"] = mult(math.sqrt(DM) / T_HEAD / sc * (1 << FLOGIT), 29)
    inv = 1.0 / (cfg["rope_theta"] ** (np.arange(0, HD, 2, dtype=np.float64) / HD))
    ang = np.arange(MAXPOS, dtype=np.float64)[:, None] * inv[None]
    out["rope.cos"] = torch.from_numpy(np.round(np.cos(ang) * (1 << 14)).astype(np.int16))
    out["rope.sin"] = torch.from_numpy(np.round(np.sin(ang) * (1 << 14)).astype(np.int16))
    sig = np.round(65536.0 / (1.0 + np.exp(-np.arange(1026, dtype=np.float64) / 64.0)))
    sig[1024:] = 65536
    out["tab.sig"] = torch.from_numpy(sig.astype(np.int32))
    out["tab.exp_cdf"] = torch.from_numpy(np.floor(16777216.0 * np.exp(-np.arange(17408, dtype=np.float64) / 1024.0)).astype(np.int32))
    sha_src = (src / "model.safetensors.sha256").read_text().split()[0]
    meta = dict(format=FORMAT, source=str(src), source_sha256=sha_src, layers=L, kept_layers=cfg.get("ilogs_kept_layers"), window=window,
                **(dict(window_rule=WINDOW_RULE) if window else {}), FRES=FRES, FQK=FQK, FACT=FACT, FLOGIT=FLOGIT, TQ=TQ, T_HEAD=T_HEAD,
                QMAX=QMAX, OSH=OSH, POLY=POLY, MAXPOS=MAXPOS, qat=cfg.get("ilogs_qat"), calib="ilogs_research.finetune.intfmt.calibrate",
                calib_tokens_per_domain=intfmt.CALIB, stats=[dict(kc=s["kc"], qc=s["qc"], v=s["v"].tolist()) for s in stats])
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "model.safetensors")
    save_file({k: v.contiguous() for k, v in out.items()}, path, metadata={"ilogs": json.dumps(meta)})
    h = file_sha256(path)
    open(path + ".sha256", "w").write(h + "  model.safetensors\n")
    json.dump(report, open(os.path.join(a.out, "build_report.json"), "w"), indent=1)
    for f in os.listdir(a.out):
        os.chmod(os.path.join(a.out, f), 0o644)
    print(json.dumps(dict(out=path, sha256=h, gb=round(os.path.getsize(path) / 1e9, 3), SH=[report[f"l{i}"]["SH"] for i in range(L)])), flush=True)


# ------------------------------------------------------------------ test vector
def one_vector(m, ids):
    tok = torch.tensor(ids, device=m.dev)
    per = []
    x = m.forward(tok, per)
    lg = m.logits(x.reshape(-1, DM))
    lo, hi = m.bounds(lg, torch.roll(tok, -1, 1).reshape(-1))
    return dict(device=str(m.dev), residual_after_layers=per, logits=sha(lg, "<i4"), bounds=sha(torch.stack([lo, hi])),
                logits_row0_first8=lg[0, :8].tolist(), bounds_row0=[int(lo[0]), int(hi[0])])


def vector(a):
    from transformers import AutoTokenizer
    meta = IntV2(a.model, "cpu").meta
    tok = AutoTokenizer.from_pretrained(meta["source"])
    eos = tok.eos_token_id
    text = open(Path(__file__).resolve().parents[1] / "research" / "compress" / "data" / "sample_texts" / "HDFS_2k.log", encoding="utf-8", errors="replace").read()[:60000]
    t = tok(text, add_special_tokens=False)["input_ids"]
    short = [[eos] + t[i * 95:(i + 1) * 95] for i in range(3)]
    n = (meta["window"]["window"] if meta.get("window") else 1024) + 512
    long = [[eos] + t[:n - 1]]
    vec = dict(model=a.model, model_sha256=file_sha256(a.model), format=meta["format"], layers=meta["layers"], kept_layers=meta.get("kept_layers"),
               window=meta.get("window"), window_rule=meta.get("window_rule"), SH=[int(p["SH"]) for p in IntV2(a.model, "cpu").layers], OSH=OSH, POLY=POLY,
               note="rows are segments from position 0 ([EOS] first). residual_after_layers[i] = sha256 of the int64 (little endian) residual "
                    "[rows, T, 1024] after layer i; logits = sha256 of the int32 logits [rows * T, 151936] (Q.10); bounds = sha256 of int64 [2, rows * T] "
                    "(lo, hi) of the next token of the row (the last position wraps to the row's first token). ilogs/engine/intv2_ref.py",
               short=dict(tokens=short), long=dict(tokens=long, note=f"1 row of {n} tokens: crosses the window"))
    for d in a.devices:
        m = IntV2(a.model, d)
        for name, ids in (("short", short), ("long", long)):
            t0 = time.time()
            vec[name][d] = one_vector(m, ids)
            print(name, d, round(time.time() - t0), "s", vec[name][d]["logits"][:16], flush=True)
        del m
    keys = ("residual_after_layers", "logits", "bounds")
    if len(a.devices) > 1:
        vec["devices_agree"] = all(vec[n][a.devices[0]][k] == vec[n][d][k] for n in ("short", "long") for d in a.devices[1:] for k in keys)
        print("devices agree:", vec["devices_agree"], flush=True)
    json.dump(vec, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ bits against the float model and intfmt's simulation
def evaluate(a):
    from ilogs_research.finetune import heldout_eval as HE, intfmt, qwen3 as Q
    from ilogs_research.finetune import prepare as P
    dev = torch.device("cuda")
    m = IntV2(a.model, dev)
    tok = P.tokenizer(a.src)
    eos = tok.eos_token_id
    Q.Layer.forward = intfmt.layer_forward
    fm = Q.load(a.src, 0, 0, dev, attn="fa4")
    for i, layer in enumerate(fm.layers):
        layer._li = i
    z = lambda v: torch.tensor(v, device=dev)  # noqa: E731
    intfmt.STATE["scales"] = [dict(kc8=intfmt.pow2(z(s["kc"]), 127), qc16=intfmt.pow2(z(s["qc"]), 32767), v8=intfmt.pow2(z(s["v"]).float(), 127))
                              for s in m.meta["stats"]]
    FULL = {"kc8", "qc16", "v8", "ppoly", "x8", "a8", "d8"}
    rm = None
    if a.ref_float:  # another float checkpoint to compare with (e.g. the model the QAT run started from)
        rm = Q.load(a.ref_float, 0, 0, dev, attn="fa4")
        for i, layer in enumerate(rm.layers):
            layer._li = i
    sets = json.loads(HE.SETS.read_text())["sets"]
    res = dict(int_model=a.model, int_sha256=file_sha256(a.model), float_model=a.src, docs_per_set=a.docs, segs_per_doc=a.segs,
               sim="intfmt " + "+".join(sorted(FULL)) + " with the int model's calibration", **(dict(ref_float=a.ref_float) if a.ref_float else {}), sets={})
    with torch.no_grad():
        for name, v in sets.items():
            segs = []
            for _, tx in HE.read_docs(v["docs"][:a.docs]):
                segs += HE.units_of(tok, [tx])[0][:a.segs]
            bi = bf = bs = br = n = 0.0
            t0 = time.time()
            for s in segs:
                s = np.asarray(s, np.int64)
                ids = torch.from_numpy(np.concatenate([[eos], s])).to(dev)
                T = len(s)
                x = m.forward(ids[None, :T])[0]
                for c in range(0, T, 512):
                    lo, hi = m.bounds(m.logits(x[c:c + 512]), ids[c + 1:c + 513])
                    bi += float(-(torch.log2((hi - lo).double()) - 30).sum())
                pos = torch.arange(T, device=dev)[None]
                mask = fm.make_mask(torch.zeros(1, T, dtype=torch.int32, device=dev), T, pos)
                for mod, fmt in ((fm, set()), (fm, FULL)) + (((rm, set()),) if rm is not None else ()):
                    intfmt.STATE["fmt"] = fmt
                    h = mod.hidden(ids[None, :T], pos, mask)[0]
                    b = 0.0
                    for c in range(0, T, 1024):
                        lp = torch.log_softmax(h[c:c + 1024].float() @ mod.embed.float().T, -1)
                        b += float(-lp.gather(1, ids[c + 1:c + 1 + lp.shape[0], None]).sum()) / math.log(2)
                    if mod is rm:
                        br += b
                    elif fmt:
                        bs += b
                    else:
                        bf += b
                n += T
            res["sets"][name] = dict(tokens=int(n), segments=len(segs), int_bits_per_token=round(bi / n, 5), sim_bits_per_token=round(bs / n, 5),
                                     float_bits_per_token=round(bf / n, 5), int_vs_sim_pct=round(100 * (bi / bs - 1), 4),
                                     int_vs_float_pct=round(100 * (bi / bf - 1), 4), sim_vs_float_pct=round(100 * (bs / bf - 1), 4),
                                     **(dict(ref_float_bits_per_token=round(br / n, 5), int_vs_ref_float_pct=round(100 * (bi / br - 1), 4)) if rm is not None else {}),
                                     seconds=round(time.time() - t0))
            print(name, res["sets"][name], flush=True)
            json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--src", required=True); b.add_argument("--out", required=True)
    v = sub.add_parser("vector"); v.add_argument("--model", required=True); v.add_argument("--out", required=True)
    v.add_argument("--devices", nargs="+", default=["cpu"])
    e = sub.add_parser("eval"); e.add_argument("--model", required=True); e.add_argument("--src", required=True); e.add_argument("--out", required=True)
    e.add_argument("--ref-float", default=None, help="a second float checkpoint to compare the integer bits with")
    e.add_argument("--docs", type=int, default=3); e.add_argument("--segs", type=int, default=2)
    a = ap.parse_args()
    dict(build=build, vector=vector, evaluate=evaluate, eval=evaluate)[a.cmd](a)


if __name__ == "__main__":
    main()
