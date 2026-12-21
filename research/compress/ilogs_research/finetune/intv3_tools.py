"""Research tools for the ilogs-int-v3 reference (ilogs/engine/intv3_ref.py): the builder that turns a QAT checkpoint into an
integer model file, test vectors, and bits against the float model.

    python -m ilogs_research.finetune.intv3_tools build|vector|eval ...   (see ilogs/engine/intv3_ref.py)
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
from ilogs.engine.intv2_ref import DM, F64, FACT, FF, FLOGIT, FQK, FRES, H, HD, HK, I64, OSH, POLY, QMAX, SAT, TOTAL, TQ, WINDOW_RULE, IntV2, Lin, bitlen, file_sha256, isqrt, l2n, mm, req8, requant, rowscale, sha
from ilogs.engine.intv3_ref import *  # noqa: F401,F403  (the reference this builds, checks and evaluates)
from ilogs.engine import intv3_ref as _ref  # noqa: E402
from ilogs_research.finetune.intv2_tools import mult, pow2_exp  # noqa: E402  (the int-v2 builder's step rules)


# ------------------------------------------------------------------ builder
def qfmt_r8(a, qat):
    return bool(a.q8 or qat.get("q") == "r8")


def build(a):
    from safetensors.torch import load_file, save_file
    from ilogs_research.finetune import intfmt, qwen3 as Q
    src = Path(a.src)
    cfg = json.loads((src / "config.json").read_text())
    qat = cfg.get("ilogs_qat", {})
    assert (cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["intermediate_size"]) == (DM, H, HK, HD, FF)
    assert qat.get("w") == "int8", "needs a w=int8 QAT checkpoint"
    L, window = cfg["num_hidden_layers"], cfg.get("ilogs_window")
    ffs = [int(v) for v in cfg.get("ilogs_intermediate") or [FF] * L]  # per-layer MLP widths (mlp_prune.py: config "ilogs_intermediate")
    assert len(ffs) == L and all(0 < f <= FF and f % 128 == 0 for f in ffs), ffs  # gu.w [2 f, 1024], down.w [1024, f]
    hks = [int(v) for v in cfg.get("ilogs_kv_heads") or [HK] * L]  # per-layer KV heads (kv_merge.py: config "ilogs_kv_heads")
    assert len(hks) == L and all(H % k == 0 for k in hks), hks
    assert hks == [HK] * L or qfmt_r8(a, qat), "per-layer KV heads need int8 q (r8)"
    dblk = qat.get("d") == "b128"  # block-scaled D8 (meta d_block): no static d step, the exponents are computed per row and block
    assert not dblk or all(f % D_BLOCK == 0 for f in ffs), ffs
    keys = a.static if a.static is not None else "".join(k for k in "nad" if k in qat and qat[k] == "s8")
    assert not (dblk and "d" in keys), keys
    static = dict(x1="n" in keys, x2="n" in keys, a="a" in keys, d="d" in keys)
    qfmt = "r8" if (a.q8 or qat.get("q") == "r8") else "int16"
    steps = cfg.get("ilogs_static_steps")
    assert steps or not any(static.values()), "static sites need config ilogs_static_steps (research/compress/ilogs_research/finetune/static_steps.py)"
    # K / c, q c and V scales on validation text (intfmt.calibrate), on --calib-src when the source has another vocabulary
    # than the calibration token roots (a checkpoint with the same layer weights and the roots' vocabulary)
    dev = torch.device("cuda")
    csrc = Path(a.calib_src or a.src)
    Q.Layer.forward = intfmt.layer_forward
    fm = Q.load(csrc, 0, 0, dev, attn="fa4")
    for i, layer in enumerate(fm.layers):
        layer._li = i
    intfmt.calibrate(fm, dev, json.loads((csrc / "config.json").read_text())["eos_token_id"], prefix=a.tok_prefix)
    stats = [dict(kc=float(s["kc"]), qc=float(s["qc"]), v=s["v"].double().cpu()) for s in intfmt.STATE["stats"]]
    del fm
    sd = {k: v.to(F64) for k, v in load_file(str(src / "model.safetensors")).items()}
    w8 = load_file(str(src / "model_int8.safetensors"))
    out, report = {}, {}

    def lin(name, keys, colscale):
        q = torch.cat([w8[k + ".int8"] for k in keys])
        sc = torch.cat([w8[k + ".scale"].double().reshape(-1) for k in keys])
        for k in keys:  # the merged bf16 weights are these integers times their scale
            assert torch.allclose(w8[k + ".int8"].double() * w8[k + ".scale"].double(), sd[k], rtol=1e-2, atol=1e-6), k
        out[name + ".w"] = q
        out[name + ".m"], out[name + ".sh"] = mult(sc * colscale)

    def nstat(g, e):
        """(mN, shN) of a static norm8 site with step 2^e: X8 = (x' / n) (G / 2^14) max |g| sqrt(1024) 2^-e."""
        m, s = mult(float(g.abs().max()) * math.sqrt(DM) * 2.0 ** -e)
        assert int(s) + 28 >= 1
        return torch.tensor([int(m), int(s) + 28], dtype=I64)

    for i in range(L):
        p, o = f"model.layers.{i}.", f"l{i}."
        st = stats[i]
        g1, g2 = sd[p + "input_layernorm.weight"], sd[p + "post_attention_layernorm.weight"]
        gq, gk = sd[p + "self_attn.q_norm.weight"], sd[p + "self_attn.k_norm.weight"]
        c = torch.maximum(gk[:HD // 2].abs(), gk[HD // 2:].abs()).clamp(min=1e-6).repeat(2)
        ev = pow2_exp(st["v"])
        ek = int(pow2_exp(st["kc"]))
        emin = int(ev.min())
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
        e = {k: int(steps[k][i]) for k in SITES} if steps else {}
        out[o + "static"] = torch.tensor([int(static[k]) for k in SITES], dtype=torch.int8)
        out[o + "n1"] = nstat(g1, e["x1"]) if static["x1"] else torch.zeros(2, dtype=I64)
        out[o + "n2"] = nstat(g2, e["x2"]) if static["x2"] else torch.zeros(2, dtype=I64)
        out[o + "sa"] = torch.tensor([e["a"] - emin + OSH if static["a"] else 0], dtype=I64)   # u = o << ev is in units of 2^(emin - OSH)
        out[o + "sd"] = torch.tensor([e["d"] + FACT if static["d"] else 0], dtype=I64)         # h is Q.12
        # real factor of one unit of each GEMM input (v2's row-max sites: of X8 * rs * 2^rs0)
        n1 = 2.0 ** e["x1"] if static["x1"] else float(g1.abs().max()) * math.sqrt(DM) / (127 * 2.0 ** 30)
        n2 = 2.0 ** e["x2"] if static["x2"] else float(g2.abs().max()) * math.sqrt(DM) / (127 * 2.0 ** 30)
        fa = 2.0 ** e["a"] if static["a"] else 2.0 ** (emin - OSH) / 127
        fd = 2.0 ** e["d"] if static["d"] else 2.0 ** -FACT if dblk else 2.0 ** -FACT / 127  # d_block: D8 << e is h in Q.12
        vcol = torch.pow(torch.tensor(2.0, dtype=F64), -ev.double()).reshape(-1)
        assert sd[p + "self_attn.k_proj.weight"].shape[0] == hks[i] * HD and ev.shape == (hks[i], HD), (i, hks[i])
        lin(o + "qkv", [p + f"self_attn.{n}_proj.weight" for n in "qkv"], n1 * torch.cat([torch.full(((H + hks[i]) * HD,), 2.0 ** FQK, dtype=F64), vcol]))  # rows q | k | v: H*HD + 2*hk*HD
        lin(o + "o", [p + "self_attn.o_proj.weight"], fa * 2.0 ** FRES)
        lin(o + "gu", [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"], n2 * 2.0 ** FACT)
        lin(o + "down", [p + "mlp.down_proj.weight"], fd * 2.0 ** FRES)
        report[f"l{i}"] = dict(SH=SH, k_step_log2=ek, v_step_log2=[int(ev.min()), int(ev.max())], max_kc=st["kc"], max_qc=st["qc"], q_step=sq, static_log2=e)
    k0 = "model.embed_tokens.weight"
    if k0 + ".m" in w8:
        hw, hm, E, how = w8[k0 + ".int8"], w8[k0 + ".m"].reshape(-1), int(w8[k0 + ".log2step"]), "model_int8.safetensors (QAT e=m63)"
    else:
        hw, _, hm, E = Q.embed_rows(sd[k0].float(), "m63")
        hm, how = hm.reshape(-1), "rounded by the builder (qwen3.embed_rows m63): the checkpoint was not trained on this grid"
    assert int(hm.min()) >= 1 and int(hm.max()) <= 63 and FRES + E >= -8
    cc = cfg.get("ilogs_pair_compose")  # 1b rule c1: composer weights + a dictionary (--pair-dict) instead of pair rows
    if cc:
        assert a.pair_dict, "a compositional model needs --pair-dict (the dictionary the int file names)"
        cw = torch.load(src / cc.get("int_weights", "composer_c1.pt"))
        for k in ("F1", "F2", "G1", "G2"):
            assert int(cw[k].abs().max()) <= 127
            out[f"pair.c1.{k}"] = cw[k].to(torch.int8)
        dnp = np.load(Path(a.pair_dict) / "pairs.npy")
        pc_c1 = dict(base=151936, n=int(a.pair_n or len(dnp)), dict_path=str(a.pair_dict),
                     dict_sha256=file_sha256(Path(a.pair_dict) / "pairs.npy"), rule="c1")
        pr_c1 = dict(rule="c1", s1=int(cw["s1"]), t1=int(cw["t1"]), S2=int(cw["S2"]), T2=int(cw["T2"]), r=int(cc["r"]))
    pc = cfg.get("ilogs_pairs")  # token pairs (1b): rows base .. base + n - 1 of the checkpoint's head; input rows in ilogs.pair_in.weight
    if pc:
        pb, pn = int(pc.get("base", 151936)), int(pc["n"])
        assert k0 + ".m" in w8 and hw.shape[0] == pb + pn, "pairs need the QAT e=m63 int8 head with base + n rows"
        out["pair.out.w"], out["pair.out.m"] = hw[pb:].clone().to(torch.int8), hm[pb:].clone().to(torch.int32)
        out["pair.in.w"], out["pair.in.m"] = w8["ilogs.pair_in.weight.int8"].to(torch.int8), w8["ilogs.pair_in.weight.m"].reshape(-1).to(torch.int32)
        hw, hm = hw[:pb], hm[:pb]
        assert int(out["pair.in.m"].min()) >= 1 and int(out["pair.in.m"].max()) <= 63
    V = a.vocab or (len(np.load(src / "keep.npy")) if (src / "keep.npy").exists() else hw.shape[0])
    if a.vocab:  # e.g. 151669 for the full Qwen3 vocabulary: the checkpoint's unused rows beyond it are dropped, the padding zeroed
        rows = (V + 63) // 64 * 64
        hw, hm = hw[:rows].clone(), hm[:rows].clone()
        keep_w, keep_m = hw[a.input_rows].clone(), hm[a.input_rows].clone()
        assert all(V <= r < rows for r in a.input_rows), (a.input_rows, V, rows)
        hw[V:], hm[V:] = 0, 1
        hw[a.input_rows], hm[a.input_rows] = keep_w, keep_m  # input-only rows (--input-rows): their embedding is kept; never coded
    assert not a.input_rows or a.vocab, "--input-rows needs --vocab"
    assert hw.shape[0] % 64 == 0 or V == hw.shape[0], hw.shape
    pad = torch.ones(hw.shape[0], dtype=torch.bool); pad[:V] = False; pad[a.input_rows] = False
    assert not bool(hw[pad].any()), "padding rows must be zero"
    gf = sd["model.norm.weight"]
    out["head.w"], out["head.m"] = hw.to(torch.int8), hm.to(torch.int32)
    out["Gf"] = torch.round(gf / gf.abs().max() * (1 << 14)).to(torch.int32)
    out["head.q"] = torch.stack(mult(2.0 ** E * float(gf.abs().max()) * math.sqrt(DM) / (127 * 2.0 ** 30) * (1 << FLOGIT)))
    inv = 1.0 / (cfg["rope_theta"] ** (np.arange(0, HD, 2, dtype=np.float64) / HD))
    ang = np.arange(MAXPOS, dtype=np.float64)[:, None] * inv[None]
    out["rope.cos"] = torch.from_numpy(np.round(np.cos(ang) * (1 << 14)).astype(np.int16))
    out["rope.sin"] = torch.from_numpy(np.round(np.sin(ang) * (1 << 14)).astype(np.int16))
    sig = np.round(65536.0 / (1.0 + np.exp(-np.arange(1026, dtype=np.float64) / 64.0)))
    sig[1024:] = 65536
    out["tab.sig"] = torch.from_numpy(sig.astype(np.int32))
    out["tab.exp_cdf"] = torch.from_numpy(np.floor(16777216.0 * np.exp(-np.arange(17408, dtype=np.float64) / 1024.0)).astype(np.int32))
    sha_f = src / "model.safetensors.sha256"
    meta = dict(format=FORMAT, source=str(src), source_sha256=sha_f.read_text().split()[0] if sha_f.exists() else file_sha256(src / "model.safetensors"),
                vocab=V, vocab_rows=int(hw.shape[0]), emb_log2step=E, embedding=how, q=qfmt, layers=L, kept_layers=cfg.get("ilogs_kept_layers"), window=window,
                **(dict(window_rule=WINDOW_RULE) if window or cfg.get("ilogs_windows") else {}),
                **(dict(windows=[int(x) for x in cfg["ilogs_windows"]], window_sinks=4) if cfg.get("ilogs_windows") else {}), static=static, static_log2=steps if any(static.values()) else None,
                **(dict(input_rows=sorted(a.input_rows)) if a.input_rows else {}),
                **(dict(pairs=dict(base=pb, n=pn, dict_path=pc.get("path"), dict_sha256=pc.get("sha256"), init=pc.get("init"), tied=pc.get("tied"),
                                   rule=pc.get("rule"))) if pc else {}),
                **(dict(pairs=pc_c1, pair_rule=pr_c1) if cc else {}),
                **(dict(head_windows=[[int(x) for x in e] for e in cfg["ilogs_head_windows"]]) if cfg.get("ilogs_head_windows") else {}),  # per-KV-head windows (item 8)
                **(dict(k4_layers=[int(i) for i in cfg["ilogs_k4_layers"]]) if cfg.get("ilogs_k4_layers") else {}),  # K4 key layers (qwen3.set_k4_layers; k4_layer_list reads it)
                **(dict(num_key_value_heads=hks) if hks != [HK] * L else {}),  # per-layer list only when not uniform (uniform files unchanged: 8 everywhere)
                **(dict(intermediate=ffs) if ffs != [FF] * L else {}),  # per-layer MLP widths only when pruned (the engine reads them from gu.w)
                **(dict(d_block=D_BLOCK, d_ecap=E_CAP) if dblk else {}),  # block-scaled D8 (IntV3.down_block)
                FRES=FRES, FQK=FQK, FACT=FACT, FLOGIT=FLOGIT, TQ=TQ, QMAX=QMAX, OSH=OSH, POLY=POLY, MAXPOS=MAXPOS, qat=qat,
                calib="ilogs_research.finetune.intfmt.calibrate", calib_src=str(csrc), calib_tok_prefix=a.tok_prefix, calib_tokens_per_domain=intfmt.CALIB,
                stats=[dict(kc=s["kc"], qc=s["qc"], v=s["v"].tolist()) for s in stats], **(dict(note=a.note) if a.note else {}))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "model.safetensors")
    save_file({k: v.contiguous() for k, v in out.items()}, path, metadata={"ilogs": json.dumps(meta)})
    h = file_sha256(path)
    open(path + ".sha256", "w").write(h + "  model.safetensors\n")
    json.dump(report, open(os.path.join(a.out, "build_report.json"), "w"), indent=1)
    for f in os.listdir(a.out):
        os.chmod(os.path.join(a.out, f), 0o644)
    print(json.dumps(dict(out=path, sha256=h, gb=round(os.path.getsize(path) / 1e9, 3), vocab=V, static=static, embedding=how,
                          tensors={k: [str(v.dtype).replace("torch.", ""), list(v.shape)] for k, v in out.items() if not k.startswith("l") or k.startswith("l0.")})), flush=True)


# ------------------------------------------------------------------ test vector
def one_vector(m, ids):
    tok = torch.tensor(ids, device=m.dev)
    per = []
    x = m.forward(tok, per)
    lg = m.logits(x.reshape(-1, DM))
    lo, hi = m.bounds(lg, torch.roll(tok, -1, 1).reshape(-1))
    out = dict(device=str(m.dev), embedding=sha(m.embed(tok)), residual_after_layers=per, logits=sha(lg, "<i4"), bounds=sha(torch.stack([lo, hi])),
               logits_row0_first8=lg[0, :8].tolist(), bounds_row0=[int(lo[0]), int(hi[0])])
    if m.dblock:  # layer 0's D8 block exponents, int8 [rows, T, nb]
        out["d_exp_l0"] = sha(m.dexp0, "<i1")
        out["d_exp_max"] = m.dexp_max
        if tok.shape[1] <= 128:
            out["d_exp_l0_values"] = m.dexp0.to(torch.int8).tolist()
    return out


def vector(a):
    from transformers import AutoTokenizer
    m0 = IntV3(a.model, "cpu")
    meta = m0.meta
    tok = AutoTokenizer.from_pretrained(meta["source"])
    eos = tok.eos_token_id
    text = open(Path(__file__).resolve().parents[1] / "research" / "compress" / "data" / "sample_texts" / "HDFS_2k.log", encoding="utf-8", errors="replace").read()
    t = tok(text[:60000], add_special_tokens=False)["input_ids"]
    tw = tok(text, add_special_tokens=False)["input_ids"]
    if meta.get("pairs"):  # 1b: every row is packed with the model's dictionary (canonical rule), so the rows carry pair ids
        from ilogs_research.finetune.pairs import PairDict
        pd = PairDict(meta["pairs"]["dict_path"])
        assert pd.sha256 == meta["pairs"]["dict_sha256"]
        t, tw = pd.pack(t)[0].tolist(), pd.pack(tw)[0].tolist()
    assert len(tw) >= a.wrap_T - 1, (len(tw), a.wrap_T)
    wrap = [[eos] + tw[:a.wrap_T - 1]]  # 2026-12-10: one row of wrap_T (8,192) tokens, many window wraps (ilogs-mac found H100 / Mac
    # archives disagreeing on 1024-window models; the 1,536-token long row wraps a 1024 window only once)
    short = [[eos] + t[i * 95:(i + 1) * 95] for i in range(3)]
    n = (meta["window"]["window"] if meta.get("window") else max(meta.get("windows") or [1024])) + 512
    long = [[eos] + t[:n - 1]]
    vec = dict(model=a.model, model_sha256=file_sha256(a.model), format=meta["format"], source=meta["source"], embedding=meta["embedding"],
               **(dict(model_note=meta["note"]) if meta.get("note") else {}), vocab=meta["vocab"], vocab_rows=meta["vocab_rows"],
               emb_log2step=meta["emb_log2step"], q=meta["q"], layers=meta["layers"], kept_layers=meta.get("kept_layers"), window=meta.get("window"),
               window_rule=meta.get("window_rule"), **(dict(windows=meta["windows"]) if meta.get("windows") else {}),
               **(dict(head_windows=meta["head_windows"]) if meta.get("head_windows") else {}),
               **(dict(d_block=meta["d_block"], d_ecap=meta["d_ecap"], d_exp_note="d_exp_l0 = sha256 of layer 0's D8 block exponents int8 [rows, T, nb] "
                       "(e = max(bitlen(block absmax of clamp(h, +-127 << d_ecap)) - 7, 0)); d_exp_l0_values: the exponents (short rows)") if meta.get("d_block") else {}), static=meta["static"], static_log2=meta["static_log2"],
               **(dict(num_key_value_heads=meta["num_key_value_heads"]) if isinstance(meta.get("num_key_value_heads"), list) else {}), SH=[int(p["SH"]) for p in m0.layers], OSH=OSH, POLY=POLY,
               note="rows are segments from position 0 ([EOS] first; token ids of the tokenizer in source). embedding = sha256 of the int64 (little endian) "
                    "residual [rows, T, 1024] before layer 0; residual_after_layers[i] = the same after layer i; logits = sha256 of the int32 logits "
                    "[rows * T, vocab] (Q.10, the padding rows left out); bounds = sha256 of int64 [2, rows * T] (lo, hi) of the next token of the row "
                    "(the last position wraps to the row's first token). ilogs/engine/intv3_ref.py",
               **(dict(pairs=meta["pairs"], pair_ids_in_rows=dict(short=sum(x >= meta["pairs"]["base"] for r in short for x in r),
                                                                   long=sum(x >= meta["pairs"]["base"] for x in long[0]),
                                                                   wrap=sum(x >= meta["pairs"]["base"] for x in wrap[0]))) if meta.get("pairs") else {}),
               short=dict(tokens=short), long=dict(tokens=long, note=f"1 row of {n} tokens: crosses the window"),
               wrap=dict(tokens=wrap, note=f"1 row of {a.wrap_T} tokens (HDFS_2k.log): every windowed layer wraps its window many times; "
                         "devices: cuda unless --wrap-cpu (the same integer program as cpu)"))
    del m0
    rows = [("short", short), ("long", long), ("wrap", wrap)]
    if a.sat_npz:  # 2026-12-10: a row whose residual saturates (|x| = 2^31 - 1) at some layer: the H100 engine wrapped the int32 down
        # output there (v18wd8k AgentTrove64 archive, segment 837 position 22) while this spec saturates. Token ids live in a side file
        # (not in the vector: no document tokens in the repo); the vector keeps the file's path, the row's sha and the saturated positions.
        sat, info = sat_row(a, eos)
    if a.sat_npz and sat is not None:
        rows.append(("sat", sat))
        vec["sat"] = dict(tokens_file=a.sat_out, tokens_sha256=hashlib.sha256(np.asarray(sat, "<i8").tobytes()).hexdigest(), **info,
                          note="1 row whose residual reaches +-(2^31 - 1) (SAT): the residual adds x = clamp(x + y, +-SAT) with y = the o / down "
                               "output in int64 (no int32 wrap of y); tokens: int64 npy [1, T] in tokens_file")
    for d in a.devices:
        m = IntV3(a.model, d)
        for name, ids in rows:
            if name == "wrap" and d == "cpu" and not a.wrap_cpu:
                continue
            t0 = time.time()
            vec[name][d] = one_vector(m, ids)
            if name == "sat":
                vec[name]["tokens"] = ids  # in memory for this loop only; dropped before writing
            print(name, d, round(time.time() - t0), "s", vec[name][d]["logits"][:16], flush=True)
        del m
    if len(a.devices) > 1:
        vec["devices_agree"] = all(vec[n][a.devices[0]][k] == vec[n][d][k] for n in ("short", "long") for d in a.devices[1:]
                                   for k in ("embedding", "residual_after_layers", "logits", "bounds"))
        print("devices agree:", vec["devices_agree"], flush=True)
    if "sat" in vec:
        vec["sat"].pop("tokens", None)
    json.dump(vec, open(a.out, "w"), indent=1)


def sat_positions(m, ids):
    """[(layer, position)] where the residual after a layer has an entry at +-SAT (cuda forward, per-layer residuals)."""
    keep, sha0 = [], globals()["sha"]
    globals()["sha"] = lambda t, dt="<i8": t.clone()
    try:
        m.forward(torch.tensor(ids, device=m.dev), keep)
    finally:
        globals()["sha"] = sha0
    out = []
    for i, k in enumerate(keep):
        k = k.reshape(-1, DM)
        out += [(i, int(p)) for p in (k.abs() >= SAT).any(-1).nonzero()[:, 0].tolist()]
    return out


def sat_row(a, eos):
    """The first segment of --sat-npz (arr_<k>, the H100 zip's coded ids; --sat-segs order) whose first --sat-T positions saturate
    the residual under this model; saved as int64 [1, T] to --sat-out. Returns (row, info)."""
    z = np.load(a.sat_npz)
    m = IntV3(a.model, "cuda")
    order = a.sat_segs if a.sat_segs else list(range(len(z.files)))
    for k in order:
        q = z[f"arr_{k}"]
        if len(q) < a.sat_T - 1:
            continue
        ids = [[eos] + q[:a.sat_T - 1].tolist()]
        hit = sat_positions(m, ids)
        if hit:
            np.save(a.sat_out, np.asarray(ids, np.int64))
            del m
            return ids, dict(source_segment=int(k), T=a.sat_T, saturated=[list(h) for h in hit[:32]], saturated_count=len(hit))
    print(f"sat row: no segment of {a.sat_npz} saturates within {a.sat_T} positions; no sat row", flush=True)
    del m
    return None, None


# ------------------------------------------------------------------ bits against the float checkpoint under its QAT spec
def evaluate(a):
    from ilogs_research.finetune import heldout_eval as HE, qwen3 as Q
    from ilogs_research.finetune import prepare as P
    dev = torch.device("cuda")
    m = IntV3(a.model, dev)
    tok = P.tokenizer(a.src)
    eos, V = tok.eos_token_id, m.V
    cfg = json.loads((Path(a.src) / "config.json").read_text())
    fm = Q.load(a.src, 0, 0, dev, attn="fa4")
    spec = a.qat if a.qat is not None else ",".join(f"{k}={v}" for k, v in cfg.get("ilogs_qat", {}).items())
    if a.qat is not None and "e=" in spec:  # a checkpoint trained with e=... already stores the rounded embedding
        Q.embed_qat(fm, dict(x.split("=") for x in spec.split(","))["e"])
    sets = json.loads(Path(a.sets).read_text())["sets"]
    res = dict(int_model=a.model, int_sha256=file_sha256(a.model), float_model=a.src, float_qat=spec, docs_per_set=a.docs, segs_per_doc=a.segs,
               note="float = the checkpoint's fa4 forward under set_qat(float_qat) (float softmax in the attention, float CE over the vocab tokens)", sets={})
    with torch.no_grad():
        for name, v in sets.items():
            segs = []
            for _, tx in HE.read_docs(v["docs"][:a.docs]):
                segs += HE.units_of(tok, [tx])[0][:a.segs]
            bi = bf = bq = n = 0.0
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
                for sp in (None, spec):
                    Q.set_qat(sp)
                    h = fm.hidden(ids[None, :T], pos, mask)[0]
                    b = 0.0
                    for c in range(0, T, 1024):
                        lp = torch.log_softmax(h[c:c + 1024].float() @ fm.embed[:V].float().T, -1)
                        b += float(-lp.gather(1, ids[c + 1:c + 1 + lp.shape[0], None]).sum()) / math.log(2)
                    bq, bf = (bq + b, bf) if sp else (bq, bf + b)
                Q.set_qat(None)
                n += T
            res["sets"][name] = dict(tokens=int(n), segments=len(segs), int_bits_per_token=round(bi / n, 5), qat_bits_per_token=round(bq / n, 5),
                                     float_bits_per_token=round(bf / n, 5), int_vs_qat_pct=round(100 * (bi / bq - 1), 4),
                                     int_vs_float_pct=round(100 * (bi / bf - 1), 4), seconds=round(time.time() - t0),
                                     **(dict(d_exp_max=m.dexp_max, d_saturated=m.dsat, d_values=m.dn) if m.dblock else {}))
            print(name, res["sets"][name], flush=True)
            json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--src", required=True); b.add_argument("--out", required=True)
    b.add_argument("--calib-src", default=None, help="checkpoint with the same layer weights and the vocabulary of the calibration token roots")
    b.add_argument("--tok-prefix", default="qwen3", help="token roots of the calibration text (p1: the pruned vocabulary's roots)")
    b.add_argument("--static", default=None, help="static sites, letters of n (both norm outputs), a, d; default: the n / a / d keys of the QAT spec")
    b.add_argument("--q8", action="store_true", help="int8 q per query row even if the QAT spec has no q=r8")
    b.add_argument("--vocab", type=int, default=None, help="number of tokens (default: len(keep.npy) of a pruned checkpoint, else every embedding row); "
                   "head rows are cut to this padded to a multiple of 64, the padding rows zeroed")
    b.add_argument("--input-rows", type=int, nargs="*", default=[], help="row ids >= --vocab whose embedding is kept (input-only tokens, e.g. the "
                   "splice marker 151669): usable as input ids, outside the coded distribution like the padding; meta input_rows")
    b.add_argument("--note", default=None)
    b.add_argument("--pair-dict", default=None, help="compositional model (rule c1): dictionary dir (pairs.npy) the int file names")
    b.add_argument("--pair-n", type=int, default=0)
    v = sub.add_parser("vector"); v.add_argument("--model", required=True); v.add_argument("--out", required=True)
    v.add_argument("--devices", nargs="+", default=["cpu"])
    v.add_argument("--wrap-T", type=int, default=8192); v.add_argument("--wrap-cpu", action="store_true")
    v.add_argument("--sat-npz", default=None, help="npz of coded segments (gb_zip_vs_spec.py --segs-out) to draw a saturating row from")
    v.add_argument("--sat-segs", nargs="*", type=int, default=None); v.add_argument("--sat-T", type=int, default=64)
    v.add_argument("--sat-out", default=None, help="where the saturating row's token ids go (int64 npy)")
    e = sub.add_parser("eval"); e.add_argument("--model", required=True); e.add_argument("--src", required=True); e.add_argument("--out", required=True)
    e.add_argument("--qat", default=None, help="QAT spec of the float comparison (default: the checkpoint's ilogs_qat)")
    e.add_argument("--sets", default=str(Path(__file__).resolve().parents[1] / "research" / "compress" / "data" / "agent_logs" / "results" / "heldout_sets.json"))
    e.add_argument("--docs", type=int, default=3); e.add_argument("--segs", type=int, default=2)
    a = ap.parse_args()
    dict(build=build, vector=vector, eval=evaluate)[a.cmd](a)


if __name__ == "__main__":
    main()
