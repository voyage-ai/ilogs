"""E1 of the v11 plan: what do the integer formats of ilogs-int-v2 cost on a float checkpoint, without training?

Runs heldout_eval (main view) with every layer's attention replaced by a dense fp32 reference in which single pieces are
put on the integer grids the cross-device format would use. Scales are static powers of two, calibrated on VALIDATION
splits (prune_scan.domain_units: code, structured, syslog, multilingual and three agent sources; CALIB tokens each):
  k8 / k16   K (after q/k-norm and RoPE) as int8 / int16, one scale per layer
  v8 / v16   V as int8 / int16, one scale per layer and channel (KV head x dim)
  q8         q (after norm and RoPE) as int8, one scale per layer
  kc8, qc8 / qc16   K / c as int8 and q * c as int8 / int16, one scale per layer each, with c[d] = max(|g_k[d]|, |g_k[d + 64]|)
             the k-norm gain of the RoPE pair (the score q . k is unchanged; c commutes with the rotation; the dims with
             large gains no longer set the grid of all the others)
  qr8        q * c as int8 with one power-of-two step per query row (token x head; q is never cached, so its step only
             shifts that row's scores: SH becomes SH - e_row)
  p12 / p7   attention weights rounded to 12 / 7 bits (P = round(2^b p) / 2^b, not renormalized; 7 bits = one int8 IMMA)
  ppoly      ilogs-main's integer P (engine_int_attn): dd = floor(64 log2(e) (max - score)) = 64 e + f,
             y = 32768 - ((f (22671 - ((f (7610 - ((f 1327) >> 6))) >> 6))) >> 6), P = min(y >> 3, 4095) >> min(e, 31)
             (12 bits, a cubic for 2^(-f/64)); the output is sum(P v) / sum(P)
  x8         the two RMSNorm outputs (inputs of the q/k/v and gate/up GEMMs) as int8, one scale per row (absmax / 127)
  a8, d8     the inputs of the o and down GEMMs (attention output, SiLU(gate) * up) as int8, one scale per row
  x8s, a8s, d8s   the same inputs as int8 on one static power-of-two step per layer (two for x8: one per RMSNorm), values
             beyond 127 steps clamped; the step minimizes the squared rounding + clamping error on the calibration text.
             x8m, a8m, d8m: the smallest step that clamps nothing in calibration (absmax / 127 rounded up)
  hx8        the LM head's input (final RMSNorm output) as int8, one absmax / 127 scale per row
  e8         the tied embedding as int8 rows, one absmax / 127 scale per token (both the input lookup and the LM head)
  e8mN       e8 with the per-token scale an integer multiplier m <= N of one global step (m = ceil(scale / step); N = 63
             keeps acc * m of the int8 head in int32)
  p7r        ppoly's P cut to 7 bits relative to the row max: P7 = min((P + 16) >> 5, 127) (one int8 P . V dot)
  p7d        the same with an ordered dither instead of + 16: P7 = min((P + t) >> 5, 127), t = (13 key + 7 query) mod 32
             (the mass of the keys below 1 / 254 of the max survives on average)
  p7b        7 bits relative to the max of each block of 64 keys: sh = max(0, bitlen(block max) - 7), P7 = (P + half) >> sh
             (one int8 dot per block, the block sums shifted by sh before they are added)
  cdf        the head's integer CDF as ilogs-int-v1: logits in Q.10, d = min(row max - l, 17407), c = floor(2^24 e^(-d / 1024)),
             counts c (2^30 - 2 V) / sum(c) + 2
  cdfmW      the same without the row max: d = clamp(REF - l, 0, DMAX), c = floor(2^W e^(-d / 1024)) with REF the largest
             logit of the calibration text and DMAX where c reaches 0 (W = 24 or 31)
  gw8k       the global layers see at most 8,192 keys (counting the query) plus the 4 sink positions
  glN        the N-th global layer (0-3, in depth order) runs as a windowed layer (kernels.WINDOW + sinks)
  gk4        K / c of the global layers as int4 (one static step per layer, the one with the least squared error in calibration)
  ref        the same dense fp32 path with nothing quantized (the reference of every diff)
Variants are '+' lists, e.g. k8+v8+q8+p12. One process scores several: ILOGS_INTFMT is a comma list consumed one per
--models entry, in order. ILOGS_INTFMT_PREFIX=p1 calibrates on the token roots of
the pruned vocabulary (p1_zip32 / p1_min / p1_min_tokonly; the model's own eos). ILOGS_INTFMT_EVERY=5 scores every 5th packed row (the same rows for every variant; bits per
byte are then only comparable between variants of the same run, not with other results).

    ILOGS_INTFMT=ref,k8+v8 python -m ilogs_research.finetune.intfmt --models v9i_ref=<merged> v9i_k8v8=<merged> --main-only
"""
import math
import os

import numpy as np
import torch

from ilogs_research.finetune import qwen3 as Q

VARIANTS = [v for v in os.environ.get("ILOGS_INTFMT", "ref").split(",") if v]
EVERY = int(os.environ.get("ILOGS_INTFMT_EVERY", 1))
CALIB = int(os.environ.get("ILOGS_INTFMT_CALIB", 40000))
QCHUNK = 8192
SKEYS = ("x1", "x2", "a", "d")   # static-step statistics: the two RMSNorm outputs, the o and down GEMM inputs
SEXP = list(range(-14, 13))       # candidate log2 steps
STATE = dict(fmt=set(), calib=False, stats=None, scales=None, n=0)


def pow2(mx, n):
    """Smallest power-of-two step s with mx <= n s (elementwise)."""
    return torch.pow(2.0, torch.ceil(torch.log2(mx.clamp(min=1e-20) / n)))


def grid(x, s, n):
    return torch.round(x / s).clamp(-n, n) * s


def layer_forward(self, x, cos, sin, mask, rope32=None):
    B, T, _ = x.shape
    fmt = STATE["fmt"] if not STATE["calib"] else set()
    li = self._li

    def r8(t, tag, key=None):
        key = key or tag[0]
        if STATE["calib"]:
            st, tf = STATE["stats"][li], t.detach().float()
            st[key + "max"] = torch.maximum(st[key + "max"], tf.abs().max())
            for j, e in enumerate(SEXP):
                st[key + "err"][j] += float((grid(tf, 2.0 ** e, 127) - tf).pow(2).sum())
            return t
        if tag in fmt:
            return Q.quant(t, "int8")
        for suf in ("s", "m"):
            if tag + suf in fmt:  # the checkpoint's own static steps (config ilogs_static_steps) when it has them
                st = 2.0 ** self.steps[key] if suf == "s" and getattr(self, "steps", None) else STATE["scales"][li][key + suf]
                return grid(t.float(), st, 127).to(t.dtype)
        return t

    q, k, v = self.qkv(r8(self.input_layernorm(x), "x8", "x1")).split([self.nh * self.hd, self.nkv * self.hd, self.nkv * self.hd], -1)
    q = Q.rope(self.q_norm(q.view(B, T, self.nh, self.hd)), cos, sin).float().reshape(B * T, self.nh, self.hd)
    k = Q.rope(self.k_norm(k.view(B, T, self.nkv, self.hd)), cos, sin).float().reshape(B * T, self.nkv, self.hd)
    v = v.float().reshape(B * T, self.nkv, self.hd)
    if fmt & {"kc8", "qc8", "qc16", "qr8"} or STATE["calib"]:
        gk = self.k_norm.weight.detach().float().abs()
        c = torch.maximum(gk[:self.hd // 2], gk[self.hd // 2:]).clamp(min=1e-6).repeat(2)
    if STATE["calib"]:
        st = STATE["stats"][li]
        for j, e in enumerate(SEXP):
            st["k4err"][j] += float((grid(k / c, 2.0 ** e, 7) - k / c).pow(2).sum())
        st["k"] = torch.maximum(st["k"], k.abs().max()); st["q"] = torch.maximum(st["q"], q.abs().max())
        st["v"] = torch.maximum(st["v"], v.abs().amax(0))
        st["kc"] = torch.maximum(st["kc"], (k / c).abs().max()); st["qc"] = torch.maximum(st["qc"], (q * c).abs().max())
    else:
        sc = STATE["scales"][li]
        for name, n in (("8", 127), ("16", 32767)):
            if "k" + name in fmt:
                k = grid(k, sc["k" + name], n)
            if "v" + name in fmt:
                v = grid(v, sc["v" + name], n)
        if "q8" in fmt:
            q = grid(q, sc["q8"], 127)
        if "gk4" in fmt and not self.window:
            k = grid(k / c, sc["k4"], 7) * c
        elif "kc8" in fmt:
            k = grid(k / c, sc["kc8"], 127) * c
        for tag, n in (("qc8", 127), ("qc16", 32767)):
            if tag in fmt:
                q = grid(q * c, sc[tag], n) / c
        if "qr8" in fmt:
            qc = q * c
            q = grid(qc, pow2(qc.abs().amax(-1, keepdim=True), 127), 127) / c
    cu = mask[0].tolist()
    out = torch.empty(B * T, self.nh, self.hd, dtype=torch.float32, device=x.device)
    g, scale = self.nh // self.nkv, self.hd ** -0.5
    for a, b in zip(cu[:-1], cu[1:]):
        n = b - a
        if n <= 0:
            continue
        pk = torch.arange(n, device=x.device)
        for h0 in range(0, self.nkv, 2):  # 2 KV heads (4 query heads) at a time
            kk = k[a:b, h0:h0 + 2].transpose(0, 1).repeat_interleave(g, 0)  # [2g, n, D]
            vv = v[a:b, h0:h0 + 2].transpose(0, 1).repeat_interleave(g, 0)
            for q0 in range(0, n, QCHUNK):  # query blocks: at most 4 x 8,192 x 32,769 fp32 scores (a 32K row fits one GPU)
                q1 = min(q0 + QCHUNK, n)
                p = pk[q0:q1, None]
                ki, kq, vq = pk[:q1], kk[:, :q1], vv[:, :q1]  # the keys this query block can see
                if self.window or "gw8k" in fmt:
                    from ilogs_research.finetune.kernels import SINKS, WINDOW
                    W = WINDOW if self.window else 8192
                    if q0 - (W - 1) > SINKS:  # only the block's window and the sinks (a long row would be mostly masked scores)
                        ki = torch.cat([pk[:SINKS], pk[q0 - (W - 1):q1]])
                        kq, vq = kk[:, ki], vv[:, ki]
                vis = ki[None, :] <= p
                if self.window or "gw8k" in fmt:
                    vis = vis & ((ki[None, :] >= p - (W - 1)) | (ki[None, :] < SINKS))
                qq = q[a + q0:a + q1, h0 * g:(h0 + 2) * g].transpose(0, 1)
                sc_ = (qq @ kq.transpose(1, 2) * scale).masked_fill_(~vis, float("-inf"))
                if "ppoly" in fmt:
                    dd = torch.floor((sc_.amax(-1, keepdim=True) - sc_) * (64 / math.log(2))).clamp_(max=64 * 40).to(torch.int32)
                    del sc_
                    f = dd & 63
                    y = 32768 - ((f * (22671 - ((f * (7610 - ((f * 1327) >> 6))) >> 6))) >> 6)
                    Pi = torch.clamp(y >> 3, max=4095) >> torch.clamp(dd >> 6, max=31)
                    del f, y, dd
                    if "p7r" in fmt:
                        Pi = torch.clamp((Pi + 16) >> 5, max=127)
                    elif "p7d" in fmt:
                        Pi = torch.clamp((Pi + ((ki[None, :] * 13 + p * 7) & 31).to(torch.int32)) >> 5, max=127)
                    elif "p7b" in fmt:
                        nk = Pi.shape[-1]
                        nb = -(-nk // 64)
                        Pb = torch.nn.functional.pad(Pi, (0, nb * 64 - nk)).view(*Pi.shape[:-1], nb, 64)
                        sh = (torch.frexp(Pb.amax(-1, keepdim=True).float())[1] - 7).clamp_(min=0)
                        Pi = (((Pb + ((1 << sh) >> 1)) >> sh).clamp_(max=127) << sh).view(*Pi.shape[:-1], nb * 64)[..., :nk]
                        del Pb, sh
                    P = Pi.float()
                    del Pi
                    P /= P.sum(-1, keepdim=True)
                else:
                    P = torch.softmax(sc_, -1)
                    del sc_
                for tag, n_ in (("p12", 4096), ("p7", 128)):
                    if tag in fmt:
                        P = torch.round(P * n_) / n_
                out[a + q0:a + q1, h0 * g:(h0 + 2) * g] = (P @ vq).transpose(0, 1)
                del P, vis
    x = x + self.o(r8(out.to(x.dtype).reshape(B, T, self.nh * self.hd), "a8"))
    gt, u = self.gate_up(r8(self.post_attention_layernorm(x), "x8", "x2")).chunk(2, dim=-1)
    return x + self.down(r8(torch.nn.functional.silu(gt) * u, "d8"))


def calibrate(model, dev, eos, prefix="qwen3"):
    from ilogs_research.finetune import prune_scan as PS
    PS.DOMAINS["agent"] = ("qwen3_zip32", ["agentlogs", "agent_waste", "codex_desktop"])
    if prefix != "qwen3":  # token roots of another vocabulary (retok.py), e.g. p1_zip32 / p1_min / p1_min_tokonly
        PS.DOMAINS = {k: (r.replace("qwen3", prefix, 1), srcs) for k, (r, srcs) in PS.DOMAINS.items()}
    L = len(model.layers)
    z = lambda *s: torch.zeros(*s, device=dev)  # noqa: E731
    STATE["stats"] = [dict(k=z(()), q=z(()), kc=z(()), qc=z(()), v=z(model.layers[i].nkv, model.layers[i].hd),
                           k4err=[0.0] * len(SEXP), **{key + "max": z(()) for key in SKEYS}, **{key + "err": [0.0] * len(SEXP) for key in SKEYS}) for i in range(L)]  # v: per-layer KV heads
    STATE["lmax"] = []
    STATE["calib"], ntok = True, 0
    with torch.no_grad():
        for name in ("agent", "code", "structured", "syslog", "multilingual"):
            corpus, units = PS.domain_units(name, CALIB, "logu:512:8192")
            if corpus is None:
                continue
            for fid, off, n in units:
                n = int(min(n, 8192))
                ids = torch.from_numpy(np.concatenate([[eos], corpus.tokens(int(fid), int(off), n).astype(np.int64)]))[None].to(dev)
                pos = torch.arange(n + 1, device=dev)[None]
                doc = torch.zeros(1, n + 1, dtype=torch.int32, device=dev)
                model.hidden(ids, pos, model.make_mask(doc, n + 1, pos))
                ntok += n
    STATE["calib"] = False
    STATE["scales"] = [dict(k8=pow2(s["k"], 127), k16=pow2(s["k"], 32767), q8=pow2(s["q"], 127), kc8=pow2(s["kc"], 127), qc8=pow2(s["qc"], 127), qc16=pow2(s["qc"], 32767), v8=pow2(s["v"], 127),
                            v16=pow2(s["v"], 32767), k4=2.0 ** SEXP[int(np.argmin(s["k4err"]))], **{key + "m": pow2(s[key + "max"], 127) for key in SKEYS},
                            **{key + "s": 2.0 ** SEXP[int(np.argmin(s[key + "err"]))] for key in SKEYS}) for s in STATE["stats"]]
    print("intfmt: static steps (log2), error-minimizing | no clamping:", {key: [(SEXP[int(np.argmin(s[key + "err"]))], int(math.log2(float(pow2(s[key + "max"], 127)))))
                                                                          for s in STATE["stats"]] for key in SKEYS}, flush=True)
    lm = torch.cat(STATE["lmax"] or [torch.zeros(1, device=dev)]).double()  # empty without install() (the reference builders)
    STATE["ref"] = int(torch.ceil(lm.max() * 1024))
    print("intfmt: row max logit on the calibration text (nats): min, 0.1%, 1%, 50%, 99%, max =",
          [round(float(x), 2) for x in torch.quantile(lm[torch.randperm(len(lm))[:1_000_000]], torch.tensor([0, .001, .01, .5, .99, 1.], dtype=lm.dtype, device=lm.device))],
          "K / c int4 step (log2):", [SEXP[int(np.argmin(s["k4err"]))] for s in STATE["stats"]], flush=True)
    print(f"intfmt: calibrated on {ntok:,} validation tokens; K step per layer (log2):",
          [int(math.log2(float(s["k8"]))) for s in STATE["scales"]], "max |k|:", [round(float(s["k"]), 2) for s in STATE["stats"]],
          "max |q|:", [round(float(s["q"]), 2) for s in STATE["stats"]], "max |k / c|:", [round(float(s["kc"]), 2) for s in STATE["stats"]],
          "max |q c|:", [round(float(s["qc"]), 1) for s in STATE["stats"]], "max |v| (layer max):", [round(float(s["v"].max()), 1) for s in STATE["stats"]], flush=True)


def install():
    Q.Layer.forward = layer_forward
    _load = Q.load

    def load(path, r=64, alpha=64, device="cuda", attn="flex", keep=None):
        m = _load(path, r, alpha, device, attn=attn, keep=keep)
        for i, layer in enumerate(m.layers):
            layer._li = i
        if STATE["scales"] is None:
            STATE["fmt"] = set()
            calibrate(m, device, int(m.config.get("eos_token_id", 151643)), prefix=os.environ.get("ILOGS_INTFMT_PREFIX", "qwen3"))
        STATE["fmt"] = set(VARIANTS[STATE["n"] % len(VARIANTS)].split("+")) - {"ref"}
        if "e8" in STATE["fmt"]:
            m.embed.data.copy_(Q.quant(m.embed.data, "int8"))
        for t in STATE["fmt"]:
            if t.startswith("e8m"):
                W, N = m.embed.data.float(), int(t[3:])
                sr = W.abs().amax(1, keepdim=True) / 127
                s0 = sr.max() / N
                st = torch.ceil(sr / s0).clamp(1, N) * s0
                m.embed.data.copy_((torch.round(W / st).clamp(-127, 127) * st).to(m.embed.dtype))
            if t.startswith("gl"):
                [l for l in m.layers if not l.window][int(t[2:])].window = True
        print(f"intfmt: model {STATE['n']} scored with {sorted(STATE['fmt']) or 'ref'}", flush=True)
        STATE["n"] += 1
        return m

    Q.load = load
    _hidden = Q.Qwen3LoRA.hidden

    def hidden(self, ids, pos, mask):
        h = _hidden(self, ids, pos, mask)
        if STATE["calib"]:
            STATE["lmax"].append(torch.cat([(x.float() @ self.embed.float().t()).amax(-1) for x in h.reshape(-1, h.shape[-1]).split(2048)]))
        return Q.quant(h, "int8") if "hx8" in STATE["fmt"] and not STATE["calib"] else h

    Q.Qwen3LoRA.hidden = hidden
    _ce = Q.fused_ce

    def fused_ce(h, W, y, chunk=4096):
        """Sum of NLLs (nats) under the integer CDF of the variant (float CE when it has none)."""
        mode = next((t for t in STATE["fmt"] if t.startswith("cdf")), None)
        if mode is None:
            return _ce(h, W, y, chunk)
        h2, y2 = h.reshape(-1, h.shape[-1]), y.reshape(-1)
        h2, y2, Wf, V = h2[y2 >= 0].float(), y2[y2 >= 0], W.float(), W.shape[0]
        Wb = 24 if mode == "cdf" else int(mode[4:])
        dmax = 17407 if mode == "cdf" else int(1024 * Wb * math.log(2)) + 1
        tab = torch.floor(2.0 ** Wb * torch.exp(-torch.arange(dmax + 1, dtype=torch.float64, device=h.device) / 1024))
        nll = 0.0
        for i in range(0, len(h2), 1024):
            l = torch.round(h2[i:i + 1024] @ Wf.t() * 1024).to(torch.int64)
            d = ((l.amax(-1, keepdim=True) if mode == "cdf" else STATE["ref"]) - l).clamp_(0, dmax)
            c = tab[d]
            cnt = c.gather(1, y2[i:i + 1024, None])[:, 0] * ((1 << 30) - 2 * V) / c.sum(-1).clamp(min=1) + 2
            nll += float(-(torch.log(cnt) - 30 * math.log(2)).sum())
        return nll

    Q.fused_ce = fused_ce
    if EVERY > 1:
        from ilogs_research.finetune import train as TR
        _rows = TR.seg_rows

        def seg_rows(segs, T):
            u, rows = _rows(segs, T)
            return u, rows[::EVERY]

        TR.seg_rows = seg_rows


if __name__ == "__main__":
    install()
    from ilogs_research.finetune import heldout_eval
    heldout_eval.main()
