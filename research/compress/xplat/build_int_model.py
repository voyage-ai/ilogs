"""Build the ilogs-int-v1 model file from the HF Qwen/Qwen3-0.6B-Base weights.

  python xplat/build_int_model.py [--out /data20/chandan.singh/models/ilogs-int-v1]

Writes model.safetensors (integer tensors only) and model.safetensors.sha256. Floats are used here, offline, to derive
the integers; inference (intmodel.py) reads only the integers, so the file (not this script) defines the format.

Per linear layer y = W x (RMSNorm gain folded into the columns where the input is normalized):
  w  int16 [out, in]  round(W' * sc_j), integer row L2 norm <= 2^12 (checked below on the rounded integers)
  m  int64 [out], sh int64 [out]   the row's real scale as multiplier and right shift (see intmodel.Linear)
Tables: rope.cos / rope.sin (Q1.14), tab.sig (sigmoid, Q0.16, step 2^-6), tab.exp_att (2^15 e^(-i/256)),
tab.exp_cdf (floor(2^24 e^(-i/1024))). Per layer: Gq, Gk (q/k-norm gains, Q1.14 relative to max |g|), MS (score
multiplier and shift), v scale folded into v.m and o.w.
"""
import argparse, glob, hashlib, json, math, os, sys
import numpy as np, torch
from safetensors.torch import load_file, save_file

L, H, HK, HD, DM, FF = 28, 16, 8, 128, 1024, 3072
FRES, FACT, FLOGIT = 16, 12, 10          # fractional bits: residual / q,k (Q.16), gate,up,h (Q.12), logits (Q.10)
TQ = (1 << 15) - 64                      # L2 target of q and k
VLIM = (1 << 15) - 1                     # |V| saturation
VHEAD = 4.0                              # V headroom over the calibration maximum
MAXPOS = 32768
HF = "/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/"
CALIB = ["enwik8_7.xml", "swe_chat_codex.jsonl", "HDFS_2k.log"]
SAMPLES = "/data/chandan.singh/misc/ilogs/research/compress/data/sample_texts/"
D64 = torch.float64


def gemm_target(d):
    """L2 target t of a GEMM input: ||X|| <= t + sqrt(d)/2 <= 4096 - 1."""
    return 4096 - math.ceil(0.5 * math.sqrt(d)) - 1


def float_v_max(sd, ids):
    """fp64 forward of the float model; returns per layer max |v| per kv channel [1024]."""
    T = len(ids); out = []
    inv = 1.0 / (1e6 ** (torch.arange(0, HD, 2, dtype=D64) / HD))
    f = torch.arange(T, dtype=D64)[:, None] * inv[None]
    c, s = torch.cat([f, f], -1).cos()[:, None], torch.cat([f, f], -1).sin()[:, None]
    rope = lambda x: x * c + torch.cat([-x[..., HD // 2:], x[..., :HD // 2]], -1) * s
    rms = lambda x, g: x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6) * g
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    x = sd["model.embed_tokens.weight"][ids]
    for l in range(L):
        p = f"model.layers.{l}."
        h = rms(x, sd[p + "input_layernorm.weight"])
        q = rope(rms((h @ sd[p + "self_attn.q_proj.weight"].T).view(T, H, HD), sd[p + "self_attn.q_norm.weight"]))
        k = rope(rms((h @ sd[p + "self_attn.k_proj.weight"].T).view(T, HK, HD), sd[p + "self_attn.k_norm.weight"]))
        v = (h @ sd[p + "self_attn.v_proj.weight"].T)
        out.append(v.abs().amax(0))
        v = v.view(T, HK, HD)
        sc = torch.einsum("thd,shd->hts", q, k.repeat_interleave(2, 1)) / math.sqrt(HD)
        P = torch.softmax(sc.masked_fill(mask[None], -1e30), -1)
        o = torch.einsum("hts,shd->thd", P, v.repeat_interleave(2, 1)).reshape(T, -1)
        x = x + o @ sd[p + "self_attn.o_proj.weight"].T
        h = rms(x, sd[p + "post_attention_layernorm.weight"])
        g = h @ sd[p + "mlp.gate_proj.weight"].T
        x = x + (g * torch.sigmoid(g) * (h @ sd[p + "mlp.up_proj.weight"].T)) @ sd[p + "mlp.down_proj.weight"].T
    return out


def quant_rows(W):
    """W fp64 [out, K] -> (Wq int16, sc fp64 [out]) with integer row L2 <= 2^12."""
    K = W.shape[1]
    n = W.norm(dim=1)
    sc = torch.where(n > 0, (4096 - 0.5 * math.sqrt(K)) / n.clamp_min(1e-300), torch.zeros_like(n))
    Wq = torch.round(W * sc[:, None])
    return Wq, sc


def mult(val, bits):
    """val fp64 [out] >= 0 -> m, sh (int64) with val ~= m 2^-sh, m in [2^bits, 2^(bits+1)], 1 <= sh <= 62."""
    val = val.double()
    e = torch.floor(torch.log2(val.clamp_min(1e-300)))
    sh = (bits - e).clamp(max=62)
    m = torch.round(val * torch.pow(torch.tensor(2.0, dtype=D64), sh))
    m = torch.where(val > 0, m, torch.zeros_like(m))
    assert bool((sh >= 1).all()), "scale too large for the multiplier format"
    assert bool((m <= (1 << (bits + 1))).all())
    return m.to(torch.int64), sh.to(torch.int64)


def check_rows(name, Wq, report):
    wi = Wq.to(torch.int64)
    n2 = (wi * wi).sum(1)
    assert int(n2.max()) <= 1 << 24, f"{name}: row norm^2 {int(n2.max())} > 2^24"
    assert int(wi.abs().max()) <= 32767, name
    report[name] = dict(max_row_norm2_over_2p24=int(n2.max()) / (1 << 24), max_abs=int(wi.abs().max()), rows=Wq.shape[0])


def linear(out, report, name, W, gain, d_in, kind, f_out=None, f_in=None, row_scale=None):
    """kind 'n': input is normalize(x) of an RMSNorm (gain folded), y_Q = acc * sqrt(d) / (t sc) * 2^f_out [* row_scale]
       kind 'u': plain linear of an integer input in Q.f_in, y_Q = acc * s * 2^s0 * 2^(f_out - f_in) / (t sc)."""
    Wg = W * gain[None] if gain is not None else W
    Wq, sc = quant_rows(Wg)
    check_rows(name, Wq, report)
    t = gemm_target(d_in)
    inv = torch.where(sc > 0, 1.0 / sc.clamp_min(1e-300), torch.zeros_like(sc))
    if kind == "n":
        val = math.sqrt(d_in) / t * inv * (row_scale if row_scale is not None else float(1 << f_out))
        m, sh = mult(val, 29)            # |acc| <= 2^24, m <= 2^30: product < 2^55
    else:
        val = (2.0 ** (f_out - f_in)) / t * inv
        m, sh = mult(val, 13)            # |acc| <= 2^24, s < 2^24, m <= 2^14: product < 2^63
    out[name + ".w"] = Wq.to(torch.int16)
    out[name + ".m"] = m
    out[name + ".sh"] = sh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data20/chandan.singh/models/ilogs-int-v1")
    ap.add_argument("--calib-tokens", type=int, default=1024)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    snap = glob.glob(HF)[0]
    sd = {k: v.to(D64) for k, v in load_file(snap + "model.safetensors").items()}
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(snap + "tokenizer.json")
    vmax = None
    for fn in CALIB:
        ids = tok.encode(open(SAMPLES + fn, encoding="utf-8", errors="replace").read()[:200000]).ids[:a.calib_tokens - 1]
        vm = float_v_max(sd, torch.tensor([151643] + ids))
        vmax = vm if vmax is None else [torch.maximum(p, q) for p, q in zip(vmax, vm)]
        print("calibrated on", fn, flush=True)
    out, report = {}, {}
    emb = sd["model.embed_tokens.weight"]
    e = torch.round(emb * (1 << FRES))
    assert float(e.abs().max()) < 2 ** 31
    out["emb"] = e.to(torch.int32)
    report["emb_max_abs_q16"] = float(e.abs().max())
    for l in range(L):
        p, o = f"model.layers.{l}.", f"l{l}."
        g1, g2 = sd[p + "input_layernorm.weight"], sd[p + "post_attention_layernorm.weight"]
        sv = (VLIM + 1) / VHEAD / vmax[l].clamp_min(1e-9)                    # [1024] per kv channel
        linear(out, report, o + "q", sd[p + "self_attn.q_proj.weight"], g1, DM, "n", FRES)
        linear(out, report, o + "k", sd[p + "self_attn.k_proj.weight"], g1, DM, "n", FRES)
        linear(out, report, o + "v", sd[p + "self_attn.v_proj.weight"], g1, DM, "n", row_scale=sv)
        # attention output channel (head h, dim d) carries sum p V = 2^16 * sv[(h // 2), d] * real
        svq = sv.view(HK, HD).repeat_interleave(2, 0).reshape(-1)             # [2048]
        linear(out, report, o + "o", sd[p + "self_attn.o_proj.weight"] / svq[None], None, H * HD, "u", FRES, 16)
        linear(out, report, o + "gate", sd[p + "mlp.gate_proj.weight"], g2, DM, "n", FACT)
        linear(out, report, o + "up", sd[p + "mlp.up_proj.weight"], g2, DM, "n", FACT)
        linear(out, report, o + "down", sd[p + "mlp.down_proj.weight"], None, FF, "u", FRES, FACT)
        gq, gk = sd[p + "self_attn.q_norm.weight"], sd[p + "self_attn.k_norm.weight"]
        mq, mk = float(gq.abs().max()), float(gk.abs().max())
        out[o + "Gq"] = torch.round(gq / mq * (1 << 14)).to(torch.int64)
        out[o + "Gk"] = torch.round(gk / mk * (1 << 14)).to(torch.int64)
        # score = acc / (sq sk sqrt(128)), sq = TQ / (sqrt(128) max|gq|); table index = floor(d * 256 * that)
        u = 256.0 * math.sqrt(HD) * mq * mk / (TQ * TQ)
        m, sh = mult(torch.tensor([u], dtype=D64), 29)                        # d < 2^31, m <= 2^30
        out[o + "MS"] = torch.cat([m, sh])
        print("layer", l, "score mult", int(m), int(sh), flush=True)
    linear(out, report, "head", emb, sd["model.norm.weight"], DM, "n", FLOGIT)
    inv = 1.0 / (1e6 ** (np.arange(0, HD, 2, dtype=np.float64) / HD))
    ang = np.arange(MAXPOS, dtype=np.float64)[:, None] * inv[None]
    out["rope.cos"] = torch.from_numpy(np.round(np.cos(ang) * (1 << 14)).astype(np.int16))
    out["rope.sin"] = torch.from_numpy(np.round(np.sin(ang) * (1 << 14)).astype(np.int16))
    i = np.arange(1026, dtype=np.float64)
    sig = np.round(65536.0 / (1.0 + np.exp(-i / 64.0)))
    sig[1024:] = 65536
    out["tab.sig"] = torch.from_numpy(sig.astype(np.int32))
    ea = np.round(32768.0 * np.exp(-np.arange(4096, dtype=np.float64) / 256.0))
    assert ea[0] == 32768 and ea[-1] == 0
    out["tab.exp_att"] = torch.from_numpy(ea.astype(np.int32))
    ec = np.floor(16777216.0 * np.exp(-np.arange(17408, dtype=np.float64) / 1024.0))
    assert ec[0] == 16777216 and ec[-1] == 0
    out["tab.exp_cdf"] = torch.from_numpy(ec.astype(np.int32))
    meta = dict(format="ilogs-int-v1", source="Qwen/Qwen3-0.6B-Base", FRES=FRES, FACT=FACT, FLOGIT=FLOGIT, TQ=TQ, VLIM=VLIM,
                VHEAD=VHEAD, MAXPOS=MAXPOS, calib=CALIB, calib_tokens=a.calib_tokens)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "model.safetensors")
    save_file(out, path, metadata={"ilogs": json.dumps(meta)})
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    open(path + ".sha256", "w").write(h.hexdigest() + "  model.safetensors\n")
    worst = max(v["max_row_norm2_over_2p24"] for k, v in report.items() if isinstance(v, dict))
    report["worst_row_norm2_over_2p24"] = worst
    json.dump(report, open(os.path.join(a.out, "build_report.json"), "w"), indent=1)
    print("wrote", path, os.path.getsize(path) / 1e9, "GB sha256", h.hexdigest())
    print("all row-norm bounds hold; worst ||w_row||^2 / 2^24 =", worst, "emb max |q16| =", report["emb_max_abs_q16"])


if __name__ == "__main__":
    main()
