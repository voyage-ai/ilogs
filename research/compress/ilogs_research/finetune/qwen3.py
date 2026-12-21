"""Compact Qwen3 dense decoder for fast LoRA fine-tuning (report 02 Sec. 4): frozen bf16 base weights loaded from the HF
safetensors, LoRA adapters on every linear of every layer (q, k, v, o, gate, up, down), packed rows with positions
restarting per unit and attention masked per unit, and a chunked fused cross-entropy that never stores [tokens, vocab]
logits.

Speed: q/k/v and gate/up run as one fused matmul each (LoRA included: one A matmul for the group and a block-diagonal B,
so each original projection keeps its own rank-r update and merging is exact). Attention is either flex_attention with a
document block mask ("flex") or torch's varlen flash/cuDNN kernel over the flattened row with cu_seqlens ("varlen").
Parity with transformers' Qwen3ForCausalLM: research/compress/ilogs_research/finetune/check_model.py. merge_and_save() writes a plain HF
checkpoint (LoRA merged into the weights) that the vLLM coder can load.
"""
import json, math, os, shutil
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

GROUPS = {"qkv": ("q_proj", "k_proj", "v_proj"), "o": ("o_proj",), "gate_up": ("gate_proj", "up_proj"), "down": ("down_proj",)}
ATTN = {"q_proj", "k_proj", "v_proj", "o_proj"}
LORA_EPILOGUE = os.environ.get("ILOGS_LORA_EPILOGUE", "1") == "1"  # kernels.lora_linear (adds in the matmul epilogue); 0 = autograd path


# ------------------------------------------------------------------ fake quantization (QAT), off by default
STRIDE = 0  # default stride of a model without ilogs_stride in its config (heldout_eval --stride sets it). With model.stride > 0 the
# non-windowed (global) layers run flex attention where a query at in-unit position p sees key k iff k <= p and
# (k % s == 0 or k >= p - s + 1 or k < 4) (strided global memory; s = 1 is plain causal, a parity check); make_mask(doc, T, pos)
# then returns (cu, max_len, strided block mask) so the mask enters compiled graphs as an input
QK_DIMS = None  # eval only: [(lo, hi), ...] head dims of q kept after RoPE (the rest zeroed, so those k dims never reach a score)
_flex_c = None
QAT = {}  # set_qat("k=int8,v=fp8,w=int8"): which tensors are fake-quantized in the forward pass (straight-through gradient)


def no_qat(m):
    """Keep a model (a teacher, a reference) at full precision whatever set_qat says."""
    for mod in m.modules():
        if isinstance(mod, LoRALinear):
            mod.qat = False
    return m


def set_qat(spec):
    """spec: comma list of k=fp8, v=fp8|int4, w=int8 (empty / None: off; the engine's formats: k=fp8,v=fp8,w=int8).
    k: the keys as the engine caches them (engine_k: its norm, RoPE and e4m3 rounding, bit for bit); v: the values
    (fake_quant); w: every layer weight (int8 per output row; merge_and_save then exports the dequantized weights).
    Integer formats (ilogs-int-v2, the cross-device model; intfmt.py measures the same ones without training), spec
    k=c8,q=r8,v=s8,x=int8,w=int8:
      k=c8   K / c on an int8 grid with one power-of-two step per layer, c[d] = max(|g[d]|, |g[d + D/2]|) the k-norm gain of
             the RoPE pair; q is then multiplied by c (the scores are unchanged without rounding)
      q=r8   q * c on an int8 grid with one power-of-two step per query row (token x head; q is never cached, so the step
             only shifts that row's scores). q=c8: one step per layer (costs about 1.6% without training; intfmt.py).
             Both need k=c8; without q, q * c stays bf16 (the int16 case)
      v=s8   V on an int8 grid, one power-of-two step per layer and channel (KV head x dim)
      x=int8 the inputs of the four GEMM groups (both RMSNorm outputs, the attention output, SiLU(gate) * up) as int8 with
             one absmax / 127 scale per row
    ilogs-int-v3 additions (v14), on top of the spec above:
      h=int8 the LM head's input (the final RMSNorm output) as int8, one absmax / 127 scale per row
      e=int8 | e=m63 | e=m255   the tied embedding as int8 rows (input lookup and LM head), one scale per token: free (absmax / 127), or
             an integer multiplier m <= 63 (or 255) of one power-of-two step (with 63, acc * m of the int8 head fits int32). The
             embedding is frozen, so it is rounded once: embed_qat(model, kind) (train.py calls it at the start of a run
             whose --qat has e; merge_and_save stores the integers in model_int8.safetensors)
      d=b128 SiLU(gate) * up as int8 with one power-of-two step per (row, block of 128 channels of the MLP width),
             2^max(floor(log2 block absmax) - 6, -12), round half up, values first saturated to +-127 * 2^8 (block_grid:
             intv3_ref's d_block rule; the down GEMM applies it per K-block of 128; no static steps needed)
      n=s8, a=s8, d=s8   the RMSNorm outputs / the attention output / SiLU(gate) * up as int8 on a STATIC power-of-two step
             per layer (two for n), values beyond 127 steps clamped (no gradient there), instead of x=int8's step per row.
             The steps are config "ilogs_static_steps" {"x1", "x2", "a", "d": [log2 step per layer]} of the checkpoint
             (static_steps.py calibrates them on validation text; load() puts them on the layers)
    ilogs-int-v4 addition (v15), on top of k=c8:
      g=k4   the keys of the GLOBAL layers of a local/global hybrid (the layers set_window leaves unwindowed, from config
             "ilogs_window"; no effect on a model without windows) as intv4_k4_draft.py's K4: K / c on the layer's int8 step
             with 8 more fraction bits (X), then per (token, KV head) one exponent E and one uint8 multiplier per 32
             channels, values in [-7, 7] (k4_ints: the draft's integer rounding and ceiling rules; k4_grid: the forward
             value K4 * (m << E) on X's grid, straight-through gradient). The windowed layers keep K8. A value has up to 16
             significant bits, so the cast to bf16 for the attention kernel rounds it by at most 2^-9 relative (the K4
             step is about 2^-4 relative)
    The power-of-two steps come from the absmax of the current batch (int_grid; the builder calibrates static ones on
    validation data). The integer attention weights (12-bit P) are not simulated: the softmax runs inside the attention
    kernel."""
    QAT.clear()
    QAT.update(dict(x.split("=") for x in spec.split(",")) if spec else {})
    ok = dict(k=("fp8", "c8"), q=("c8", "r8"), v=("int8", "fp8", "int4", "s8"), w=("int8",), x=("int8",),
              h=("int8",), e=("int8", "m63", "m255"), n=("s8",), a=("s8",), d=("s8", "b128"), g=("k4",))
    assert all(v in ok.get(k, ()) for k, v in QAT.items()) and ("q" not in QAT or QAT.get("k") == "c8"), QAT
    assert "g" not in QAT or QAT.get("k") == "c8", QAT


def engine_tables(pos, inv_freq_unused=None, theta=1e6, hd=128):
    """cos / sin [..., D/2] in fp32 as the engine builds them (float64 angles, then fp32): ilogs/engine/qwen3.py."""
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float64, device=pos.device) / hd))
    ang = pos.to(torch.float64)[..., None] * inv
    return ang.cos().float(), ang.sin().float()


def engine_k(kraw, weight, cos, sin, eps):
    """The engine's cached key (kv "fp8", engine._qk_rope_cache) from the bf16 k projection kraw [..., D]: rms norm in fp32
    rounded to bf16, times the bf16 norm weight rounded to bf16, RoPE with fp32 tables (cos / sin [..., D/2]) rounded to
    bf16, cast to e4m3 without a scale. Returned widened to bf16. tests/test_qat_engine.py compares the bytes: V is identical,
    K differs in about 3 bytes per million by one e4m3 step (fp32 rounding of the kernel's fused multiply-adds and sums)."""
    x = kraw.to(torch.bfloat16).float()
    x = (x * (1.0 / torch.sqrt(x.pow(2).sum(-1, keepdim=True) / x.shape[-1] + eps))).to(torch.bfloat16).float()
    x = (x * weight.to(torch.bfloat16).float()).to(torch.bfloat16).float()
    x1, x2 = x.chunk(2, dim=-1)
    y = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(torch.bfloat16)
    return y.to(torch.float8_e4m3fn).to(torch.bfloat16)


def int8_rows(w):
    """(q int8 [out, in], scale fp32 [out, 1]) of a weight: one absmax / 127 scale per output row (fake_quant's int8)."""
    d = w.detach().float()
    s = d.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 127
    return torch.round(d / s).clamp(-127, 127).to(torch.int8), s


def quant(x, kind):
    """x (detached) with its values rounded as the cache / weight format does.
    int8: round(x / s) in [-127, 127], s = absmax / 127 over the last dim (a K / V head vector, or a weight's output row);
    fp8: rounded to e4m3 without a scale (the engine's kv_dtype float8_e4m3fn);
    int4: round(x / s) in [-7, 7], s = absmax / 7 (as fp16) per 32 values (the engine's kv "fp8v4" V format)."""
    if kind == "fp8":
        q = x.detach().float().to(torch.float8_e4m3fn).to(x.dtype)
    else:
        n = 127 if kind == "int8" else 7
        d = x.detach().float()
        g = d.unflatten(-1, (-1, 32)) if kind == "int4" else d
        s = g.abs().amax(-1, keepdim=True).clamp(min=1e-12) / n
        if kind == "int4":
            s = s.half().float()
        q = (torch.round(g / s).clamp(-n, n) * s).reshape(x.shape).to(x.dtype)
    return q


def int_grid(x, n=127, dims=None):
    """x on a symmetric integer grid [-n, n] * s in the forward pass (straight-through gradient), s the smallest power of two
    with absmax <= n s; the absmax is over every dim (one step per layer) or over dims (e.g. (0, 1): one step per trailing
    channel). An int8 value times a power of two is exact in bf16."""
    d = x.detach().float()
    mx = d.abs().amax() if dims is None else d.abs().amax(dims, keepdim=True)
    s = torch.pow(2.0, torch.ceil(torch.log2(mx.clamp(min=1e-20) / n)))
    return (torch.round(d / s).clamp(-n, n) * s).to(x.dtype) + (x - x.detach())


def block_grid(x, n=127, blk=128, emin=-12, ecap=8):
    """x on a symmetric integer grid [-n, n] * s per block of blk values along the last dim (straight-through gradient):
    QAT d=b128, matching intv3_ref's d_block path on its float grid (h in Q.12: e_int = max(bitlen(block absmax) - 7, 0),
    i.e. s = 2^max(floor(log2 absmax) - 6, -12)); values saturated to +-127 * 2^ecap first (the int's +-127 << 20 in Q.12),
    rounding half up."""
    d = x.detach().float().clamp(-127 * 2.0 ** ecap, 127 * 2.0 ** ecap)
    g = d.unflatten(-1, (-1, blk))
    _, E = torch.frexp(g.abs().amax(-1, keepdim=True))  # absmax = m 2^E, m in [0.5, 1): floor(log2 absmax) = E - 1
    s = torch.pow(2.0, (E - 7).clamp(min=emin).float())
    return (torch.floor(g / s + 0.5).clamp(-n, n) * s).reshape(x.shape).to(x.dtype) + (x - x.detach())


def static_grid(x, log2s):
    """x on the int8 grid of a static step 2^log2s in the forward pass: round(x / s) clamped to [-127, 127]; the gradient
    passes straight through inside the range and is zero for clamped values."""
    s = 2.0 ** float(log2s)
    c = x.clamp(-127 * s, 127 * s)
    return (torch.round(c.detach().float() / s) * s).to(x.dtype) + (c - c.detach())


def embed_rows(W, kind):
    """The tied embedding on its int8 grid: (q int8 [V, d], scale fp32 [V, 1], m int32 [V, 1] or None, log2 step or None).
    int8: scale = absmax / 127 per row. m63: scale = m 2^e with e = ceil(log2(max row scale / 63)) and m = ceil(scale / 2^e)
    in [1, 63] (no value is clamped; rows of zeros get m = 1)."""
    d = W.detach().float()
    s = d.abs().amax(-1, keepdim=True) / 127
    if kind == "int8":
        s = s.clamp(min=1e-12)
        return torch.round(d / s).clamp(-127, 127).to(torch.int8), s, None, None
    N = int(kind[1:])  # m63 / m255
    e = math.ceil(math.log2(float(s.max()) / N))
    m = torch.ceil(s / 2.0 ** e).clamp(1, N)
    s = m * 2.0 ** e
    return torch.round(d / s).clamp(-127, 127).to(torch.int8), s, m.to(torch.int32), e


def marker_row(w, kind=None, e=None):
    """The trainable input-only row (Qwen3LoRA.enable_marker) as hidden() uses it: w [1, d] fp32; under QAT e=... on the
    embedding's int8 grid (m63 / m255: scale = m 2^e with the embedding's own e, m = ceil(absmax / 127 / 2^e) in [1, N],
    values beyond 127 steps clamped; int8: absmax / 127), straight-through gradient. -> (value, q int8, scale, m int32 or None)"""
    d = w.detach().float()
    if kind is None:
        return w, None, None, None
    s = d.abs().amax(-1, keepdim=True) / 127
    if kind == "int8":
        s, m = s.clamp(min=1e-12), None
    else:
        m = torch.ceil(s / 2.0 ** e).clamp(1, int(kind[1:]))
        s = m * 2.0 ** e
    q = torch.round(d / s).clamp(-127, 127)
    return q * s + (w - w.detach()), q.to(torch.int8), s, None if m is None else m.to(torch.int32)


def embed_qat(model, kind):
    """Round the frozen tied embedding to its int8 rows in place. model.embed_int keeps the integers (q, scale, m, log2
    step) for merge_and_save: the bf16 embedding is q * scale rounded to bf16 (up to 1/4 step off the grid), so deriving
    the rows again from it could move a multiplier."""
    model.embed_int = embed_rows(model.embed.data, kind)
    q, s = model.embed_int[:2]
    model.embed.data.copy_((q.float() * s).to(model.embed.dtype))
    return model


K4_F, K4_GROUP = 8, 32  # intv4_k4_draft.py: fraction bits of X below the K8 step; channels per multiplier


def k4_ints(X):
    """intv4_k4_draft.k4_quant (items 2 and 3 of its docstring) without data-dependent Python: X int64 [..., D] with
    |X| <= 127 << 8 -> (K4 [..., D] in [-7, 7], m [..., D / 32] in [1, 255], E [..., 1] in [0, 5])."""
    Xg = X.unflatten(-1, (-1, K4_GROUP))
    A = Xg.abs().amax(-1)
    T = A.amax(-1, keepdim=True)
    c = (T + 1784) // 1785
    E = sum((c > (1 << j)).long() for j in range(5))  # bitlen(c - 1) for c <= 32; 0 when T = 0
    m = ((A + (7 << E) - 1) // (7 << E)).clamp(min=1)
    S = (m << E)[..., None]
    K4 = (torch.sign(Xg) * ((2 * Xg.abs() + S) // (2 * S))).clamp(-7, 7)
    return K4.flatten(-2), m, E


def k4_grid(x):
    """g=k4: x (K / c of a global layer, [..., KV heads, D]) as the K4 cache holds it, straight-through gradient. The layer's
    int8 step s is int_grid's (the smallest power of two with absmax <= 127 s over the batch); X = round half up of
    x * 2^8 / s, clamped to 127 << 8 (int-v4 item 1); the value is K4 * (m << E) * s / 2^8."""
    d = x.detach().double()
    s = torch.pow(2.0, torch.ceil(torch.log2(d.abs().amax().clamp(min=1e-20) / 127))) / (1 << K4_F)
    X = torch.floor(d / s + 0.5).clamp(-(127 << K4_F), 127 << K4_F).long()
    K4, m, E = k4_ints(X)
    y = (K4 * (m << E).repeat_interleave(K4_GROUP, -1)).double() * s
    return y.to(x.dtype) + (x - x.detach())


def pair_gain(g):
    """c [D] of k=c8: the larger |k-norm gain| of each RoPE pair (d, d + D/2), repeated for both halves."""
    a = g.detach().float().abs()
    h = a.shape[0] // 2
    return torch.maximum(a[:h], a[h:]).clamp(min=1e-6).repeat(2)


def fake_quant(x, kind):
    """quant(x, kind) in the forward pass, the gradient passed straight through. q + (x - x) is exactly q (up to the
    sign of zero); x + (q - x) would round again in bf16."""
    return quant(x, kind) + (x - x.detach())


class LoRALinear(nn.Module):
    """Fused group of projections sharing an input: y = x W^T + scale * (x A^T) blockdiag(B_1..B_k)^T.
    W [sum(outs), in] frozen bf16; A [k r, in] and B [sum(outs), r] trainable fp32 (bf16 compute)."""

    def __init__(self, in_f, outs, r, alpha):
        super().__init__()
        self.outs, self.r, self.scale = list(outs), r, alpha / max(r, 1)
        self.qat = True  # False: never fake-quantized (teachers; no_qat())
        self.fp8 = None  # (w8, sw, wt8, swt) after enable_fp8(): FP8 base matmul (kernels.fp8_linear)
        self.weight = nn.Parameter(torch.empty(sum(outs), in_f, dtype=torch.bfloat16), requires_grad=False)
        if r:
            self.lora_A = nn.Parameter(torch.empty(len(outs) * r, in_f))
            self.lora_B = nn.Parameter(torch.zeros(sum(outs), r))
            self.reset_lora()

    def reset_lora(self):
        for a in self.lora_A.data.split(self.r):
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def _bd(self):
        Bs = self.lora_B.split(self.outs)
        return torch.block_diag(*Bs) if len(Bs) > 1 else Bs[0]

    def enable_fp8(self, mode="all"):
        from ilogs_research.finetune.kernels import quant_weight
        self.fp8, self.fp8_mode = quant_weight(self.weight.data), mode

    def forward(self, x):
        if self.r and self.fp8 is None and LORA_EPILOGUE:
            from ilogs_research.finetune.kernels import lora_linear
            return lora_linear(x, self.weight, self.lora_A, self._bd(), self.scale)
        if self.fp8 is not None:
            from ilogs_research.finetune.kernels import fp8_linear
            y = fp8_linear(x, self.weight, *self.fp8, mode=self.fp8_mode)
        else:
            y = F.linear(x, (fake_quant(self.weight, QAT["w"]) if "w" in QAT and self.qat else self.weight).to(x.dtype))
        if self.r:
            y = y + F.linear(F.linear(x, self.lora_A.to(x.dtype)), (self._bd() * self.scale).to(x.dtype))
        return y

    def merged_weights(self):
        """[W_i + scale B_i A_i for each projection] in bf16."""
        Ws = self.weight.split(self.outs)
        if not self.r:
            return [W.to(torch.bfloat16) for W in Ws]
        As, Bs = self.lora_A.split(self.r), self.lora_B.split(self.outs)
        return [(W.float() + self.scale * B.float() @ A.float()).to(torch.bfloat16) for W, A, B in zip(Ws, As, Bs)]


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d, dtype=torch.bfloat16), requires_grad=False)
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


ROPE_OUTSIDE = os.environ.get("ILOGS_ROPE_OUTSIDE", "1") == "1"


def _rope_tables(pos, inv_freq, dtype):
    f = pos[:, :, None, None].float() * inv_freq  # [B, T, 1, D/2]
    emb = torch.cat((f, f), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


# cos / sin tables computed once per step outside the compiled graph: inside it, inductor fused cos() and sin() into every
# layer's q / k norm + RoPE kernels, recomputing them per head and per layer (those kernels ran 4x slower than their bytes)
rope_tables = torch.compiler.disable(_rope_tables)
rope_tables.__wrapped__ = _rope_tables


def rope(x, cos, sin):  # x [..., T, H, D] layout given by caller; cos/sin broadcast
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-x2, x1), dim=-1) * sin


SCAN_EPS = 0.01  # ScanAttn: every visible key gets weight qf . kf + SCAN_EPS (a window whose weights are all zero averages its values)
_scan_flex_c = None


def _scan_score(score, b, h, q, kv):
    """flex score_mod of ScanAttn: softmax(log s) = s / sum(s), so the kernel computes the normalized sliding sum."""
    return torch.log(score + SCAN_EPS)


class ScanAttn(nn.Module):
    """Content-weighted sliding sums in place of a windowed layer's softmax attention (2026-12-12, il02-scan; report 01c Sec. 4).
    Per KV head g, F nonnegative integer key features kf = round(15 sigmoid(Wk_g k_n + bk_g)) in [0, 15] (straight-through
    rounding); per query head h, F nonnegative query features qf = softplus(Wq_h q_n + bq_h); q_n, k_n are the layer's own
    q / k projections after q_norm / k_norm (before RoPE). Over the visible set (the last `window` positions of the unit,
    query included, plus its first `sinks` positions, each once), with S_f = sum kf_f v and Z_f = sum kf_f:
        out_h = (sum_f qf_f S_f + eps sum v) / (sum_f qf_f Z_f + eps n)   (eps = SCAN_EPS, n = visible count)
    plus T recent-position taps: sum_{t < T} w[h, t] v(p - t) (within the unit). v is the layer's v (after QAT); o_proj,
    the residual and the MLP stay. Every quantity is a sliding sum, so an integer version is an exact parallel scan.
    Training computes it with flex_attention (scores qf . kf, score_mod log(s + eps)). Parameters are stored divided by
    GAIN (forward multiplies by it): AdamW at the trunk's lr then moves them GAIN times faster."""
    GAIN = 30.0

    def __init__(self, nh, nkv, hd, features=4, taps=2, window=53, sinks=4):
        super().__init__()
        self.nh, self.nkv, self.hd, self.F, self.T, self.window, self.sinks = nh, nkv, hd, int(features), int(taps), int(window), int(sinks)
        self.wq = nn.Parameter(torch.randn(nh, self.F, hd) * (hd ** -0.5) / self.GAIN)
        self.bq = nn.Parameter(torch.zeros(nh, self.F))
        self.wk = nn.Parameter(torch.randn(nkv, self.F, hd) * (hd ** -0.5) / self.GAIN)
        self.bk = nn.Parameter(torch.zeros(nkv, self.F))
        self.taps = nn.Parameter(torch.zeros(nh, max(self.T, 1)))

    def spec(self):
        return dict(features=self.F, taps=self.T, window=self.window, sinks=self.sinks, gain=self.GAIN, eps=SCAN_EPS)

    def features(self, qn, kn):
        """qf [N, nh, F] float (>= 0), kf [N, nkv, F] integers 0..15 (straight-through)."""
        G = self.GAIN
        qf = F.softplus(torch.einsum("nhd,hfd->nhf", qn.float(), self.wq * G) + self.bq * G)
        kc = 15 * torch.sigmoid(torch.einsum("nhd,hfd->nhf", kn.float(), self.wk * G) + self.bk * G)
        return qf, kc + (torch.round(kc) - kc).detach()

    def forward(self, qn, kn, v, sm):
        """qn [N, nh, hd], kn / v [N, nkv, hd] (flattened rows); sm = make_mask's mask[3]: ({window: block mask}, pos [N])."""
        global _scan_flex_c
        qf, kf = self.features(qn, kn)
        pad = 16 - self.F  # flex needs a q / k head dim >= 16: zero features add nothing to qf . kf
        qf, kf = F.pad(qf, (0, pad)), F.pad(kf, (0, pad))
        vf = v.float()
        fx = flex_attention if torch.compiler.is_compiling() else (_scan_flex_c := _scan_flex_c or torch.compile(flex_attention, dynamic=False))
        out = fx(qf.transpose(0, 1)[None], kf.transpose(0, 1)[None], vf.transpose(0, 1)[None], score_mod=_scan_score,
                 block_mask=sm[0][self.window], scale=1.0, enable_gqa=True)[0].transpose(0, 1)  # [N, nh, hd]
        pos, G = sm[1], self.nh // self.nkv
        for t in range(self.T):  # recent-position taps (within the unit: in-unit position >= t)
            vt = vf if t == 0 else torch.cat([vf.new_zeros(t, *vf.shape[1:]), vf[:-t]])
            vt = vt * (pos >= t).to(vf.dtype)[:, None, None]
            out = out + (self.taps[:, t] * self.GAIN)[None, :, None] * vt.repeat_interleave(G, dim=1)
        return out.to(v.dtype)


class KVPrefix(nn.Module):
    """Learned constant KV prefix of one layer (2026-12-12, il02-sink; config ilogs_kv_prefix {"n": n}): per KV head, n learned
    key and value vectors that every query of every unit sees as extra always-visible keys, in addition to the unit's
    kernels.SINKS positional sinks. Position: the keys are used as they are, with no rotation, i.e. as keys at RoPE position 0
    (RoPE(k, 0) = k), so a query at in-unit position p scores them at relative distance p, like the [EOS] sink at p = 0. The
    key lives where the layer's cached keys live (after k_norm and RoPE, before QAT's / c), the value where v lives. Under QAT
    k=c8 the prefix keys / c share the layer's int8 K grid (one power-of-two step over the batch's keys and the prefix) and under
    v=s8 the prefix values share the per-channel V grid, as an int file would store them next to the cache. Parameters are
    stored divided by GAIN (forward multiplies by it), so AdamW at the trunk's lr moves them GAIN times faster.
    merge_and_save writes the effective values (fp32) to ilogs_kv_prefix.safetensors."""
    GAIN = 100.0

    def __init__(self, n, nkv, hd):
        super().__init__()
        self.n = int(n)
        self.k = nn.Parameter(torch.zeros(self.n, nkv, hd))
        self.v = nn.Parameter(torch.zeros(self.n, nkv, hd))

    def spec(self):
        return dict(n=self.n, gain=self.GAIN, position=0)

    def values(self):
        """(k, v) [n, nkv, hd] fp32, the effective values."""
        return self.k * self.GAIN, self.v * self.GAIN


def prefix_merge(q, a, lse, kp, vp, scale):
    """Window attention a [N, Hq, D] with its log-sum-exp lse [Hq, N] (fp32) merged with a softmax over the prefix keys kp / vp
    [n, Hkv, D] (query head i uses KV head i // G): the exact softmax over the union of the two key sets."""
    g = q.shape[1] // kp.shape[1]
    kq, vq = kp.float().repeat_interleave(g, 1), vp.float().repeat_interleave(g, 1)  # [n, Hq, D]
    s = torch.einsum("thd,nhd->thn", q.float(), kq) * scale  # [N, Hq, n]
    lp = torch.logsumexp(s, -1)
    op = torch.einsum("thn,nhd->thd", torch.softmax(s, -1), vq)
    lm = lse.t()
    lt = torch.logaddexp(lm, lp)
    return (a.float() * torch.exp(lm - lt)[..., None] + op * torch.exp(lp - lt)[..., None]).to(a.dtype)


class Layer(nn.Module):
    def __init__(self, c, r, alpha, attn, nkv=None, ff=None):
        """nkv: this layer's KV heads (config "ilogs_kv_heads"[layer]; default num_key_value_heads). nh / nkv query heads share one.
        ff: this layer's MLP width (config "ilogs_intermediate"[layer], a pruned MLP; default intermediate_size)."""
        super().__init__()
        d, hd, nh = c["hidden_size"], c["head_dim"], c["num_attention_heads"]
        ff = c["intermediate_size"] if ff is None else int(ff)
        self.ff = ff
        nkv = c["num_key_value_heads"] if nkv is None else int(nkv)
        assert nh % nkv == 0, (nh, nkv)
        self.nh, self.nkv, self.hd, self.attn = nh, nkv, hd, attn
        self.steps = None  # static int8 steps {"x1", "x2", "a", "d": log2 step} of this layer (config "ilogs_static_steps"; QAT n / a / d = s8)
        self.glob = False  # True: a global layer of a local/global hybrid (set_window); QAT g=k4 acts on these only
        self.window = False  # True: local attention (kernels.WINDOW keys plus kernels.SINKS sink positions); fa4 only
        self.win = None  # this windowed layer's window when it differs from kernels.WINDOW (set_layer_windows)
        self.head_win = None  # {kv_head: window} of a windowed layer whose KV heads differ (set_head_windows); None = one window
        self.stride_heads = None  # (stride, lag, [kv heads]): those heads' attention output computed every stride-th position (set_stride_heads)
        self.scan = None  # ScanAttn replacing this windowed layer's softmax attention (set_scan_layers; config ilogs_scan_layers)
        self.kv_prefix = None  # KVPrefix: learned always-visible prefix keys / values (set_kv_prefix; config ilogs_kv_prefix)
        self.capture = None  # dict: forward stores (q, k pre-norm, v post-QAT, attention output) in it (scan_probe.py init fit)
        self.qkv = LoRALinear(d, [nh * hd, nkv * hd, nkv * hd], r, alpha)
        self.o = LoRALinear(nh * hd, [d], r, alpha)
        self.gate_up = LoRALinear(d, [ff, ff], r, alpha)
        self.down = LoRALinear(ff, [d], r, alpha)
        eps = c["rms_norm_eps"]
        self.input_layernorm, self.post_attention_layernorm = RMSNorm(d, eps), RMSNorm(d, eps)
        self.q_norm, self.k_norm = RMSNorm(hd, eps), RMSNorm(hd, eps)

    def forward(self, x, cos, sin, mask, rope32=None, kv_in=None, kv_out=False):
        """kv_in: (k, v, c) of an earlier layer (cross-layer KV sharing, set_kv_share): this layer attends with its own queries
        over that layer's keys and values (post-RoPE, post-QAT; under k=c8 q is scaled by the source's c). kv_out: also
        return this layer's (k, v, c)."""
        B, T, _ = x.shape
        c = None
        xq = QAT and self.qkv.qat and "x" in QAT  # int8 GEMM inputs
        st = self.steps if QAT and self.qkv.qat and self.steps else None  # static steps replace the per-row ones where the spec says so
        sn, sa, sd_ = (st is not None and key in QAT and QAT[key] == "s8" for key in "nad")
        sdb = QAT and self.qkv.qat and QAT.get("d") == "b128"  # block-scaled d (no static step)
        h = self.input_layernorm(x)
        q, k, v = self.qkv(static_grid(h, st["x1"]) if sn else fake_quant(h, "int8") if xq else h).split([self.nh * self.hd, self.nkv * self.hd, self.nkv * self.hd], -1)
        qraw = q
        q = rope(self.q_norm(q.view(B, T, self.nh, self.hd)), cos, sin)  # [B, T, H, D], cos [B, T, 1, D]
        kraw = k.view(B, T, self.nkv, self.hd)
        k = rope(self.k_norm(kraw), cos, sin)
        v = v.view(B, T, self.nkv, self.hd)
        if self.kv_prefix is not None:  # learned prefix (KVPrefix): fp32 values, quantized with the layer's K / V below
            assert kv_in is None and not kv_out and self.scan is None and not self.stride_heads, "kv prefix: plain layers only"
            assert not (QAT and self.qkv.qat and QAT.get("k") == "fp8"), "kv prefix with k=fp8 QAT is not supported"
            kp, vp = self.kv_prefix.values()
        if QAT and self.qkv.qat:
            if QAT.get("k") == "fp8":  # the engine's cache value in the forward pass, the gradient of the unquantized key
                k = engine_k(kraw, self.k_norm.weight, *rope32, self.k_norm.eps).to(k.dtype) + (k - k.detach())
            elif QAT.get("k") == "c8":  # K / c and q * c: the same scores, K on one int8 grid per layer
                c = pair_gain(self.k_norm.weight)
                if self.kv_prefix is not None:  # prefix keys / c on the same grid (one step over the batch's keys and the prefix)
                    assert not (self.glob and QAT.get("g") == "k4"), "kv prefix with K4 keys is not supported"
                    kc = int_grid(torch.cat([(k.float() / c).to(k.dtype).reshape(B * T, self.nkv, self.hd), (kp / c).to(k.dtype)]))
                    k, kp = kc[:B * T].view(B, T, self.nkv, self.hd), kc[B * T:]
                else:
                    k = k4_grid(k.float() / c).to(k.dtype) if self.glob and QAT.get("g") == "k4" else int_grid((k.float() / c).to(k.dtype))
                q = (q.float() * (c if kv_in is None else kv_in[2])).to(q.dtype)
                q = int_grid(q, dims=None if QAT["q"] == "c8" else (-1,)) if "q" in QAT else q
            if "v" in QAT and self.kv_prefix is not None and QAT["v"] == "s8":  # prefix values on the per-channel V grid
                vc = int_grid(torch.cat([v.reshape(1, B * T, self.nkv, self.hd), vp.to(v.dtype)[None]], 1), dims=(0, 1))[0]
                v, vp = vc[:B * T].view(B, T, self.nkv, self.hd), vc[B * T:]
            elif "v" in QAT:
                v = int_grid(v, dims=(0, 1)) if QAT["v"] == "s8" else fake_quant(v, QAT["v"])
                if self.kv_prefix is not None:
                    vp = fake_quant(vp.to(v.dtype), QAT["v"])
        kv = (k, v, c)
        if kv_in is not None:  # the source layer's cache replaces this layer's keys and values
            k, v = kv_in[0], kv_in[1]
        nkv = k.shape[2]
        if QK_DIMS is not None:
            keep = torch.zeros(self.hd, dtype=q.dtype, device=q.device)
            for lo, hi in QK_DIMS:
                keep[lo:hi] = 1
            q = q * keep
        smask = mask[2] if self.attn == "fa4" and len(mask) > 2 else None
        if self.scan is not None:  # content-weighted sliding sums (ScanAttn) instead of softmax attention
            a = self.scan(self.q_norm(qraw.view(B, T, self.nh, self.hd)).reshape(B * T, self.nh, self.hd),
                          self.k_norm(kraw).reshape(B * T, self.nkv, self.hd), v.reshape(B * T, self.nkv, self.hd), mask[3]).view(B, T, self.nh, self.hd)
        elif smask is not None and not self.window:
            global _flex_c
            fx = flex_attention if torch.compiler.is_compiling() else (_flex_c := _flex_c or torch.compile(flex_attention, dynamic=False))
            a = fx(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), block_mask=smask, enable_gqa=True,
                   scale=self.hd ** -0.5).transpose(1, 2)
        elif self.attn == "fa4":
            from ilogs_research.finetune.kernels import WINDOW, fa4_varlen, fa4_window
            cu, maxlen = mask[:2]
            wk = dict(window=self.win) if self.window and self.win else {}  # per-layer window (set_layer_windows)
            if self.kv_prefix is not None:  # window attention with its lse, merged with the prefix softmax (prefix_merge)
                from ilogs_research.finetune.kernels import fa4_window_lse
                qf = q.reshape(B * T, self.nh, self.hd)
                if self.window and self.head_win:
                    a, lse = head_window_attn(qf, k.reshape(B * T, nkv, self.hd), v.reshape(B * T, nkv, self.hd),
                                              cu, maxlen, self.hd ** -0.5, self.win or WINDOW, self.head_win, with_lse=True)
                else:
                    a, lse = fa4_window_lse(qf, k.reshape(B * T, nkv, self.hd), v.reshape(B * T, nkv, self.hd), cu, maxlen,
                                            self.hd ** -0.5, (self.win or WINDOW) if self.window else 1 << 20)
                a = prefix_merge(qf, a, lse, kp.to(q.dtype), vp.to(q.dtype), self.hd ** -0.5).view(B, T, self.nh, self.hd)
            elif self.window and self.head_win:  # per-KV-head windows (set_head_windows)
                a = head_window_attn(q.reshape(B * T, self.nh, self.hd), k.reshape(B * T, nkv, self.hd), v.reshape(B * T, nkv, self.hd),
                                     cu, maxlen, self.hd ** -0.5, self.win or WINDOW, self.head_win).view(B, T, self.nh, self.hd)
            else:
                a = (fa4_window if self.window else fa4_varlen)(q.reshape(B * T, self.nh, self.hd), k.reshape(B * T, nkv, self.hd),
                                                                v.reshape(B * T, nkv, self.hd), cu, maxlen, self.hd ** -0.5, **wk).view(B, T, self.nh, self.hd)
            if self.stride_heads:  # strided long heads (set_stride_heads): reuse an earlier position's output for those query heads
                a = stride_heads_attn(a.reshape(B * T, self.nh, self.hd), cu, nkv, *self.stride_heads).view(B, T, self.nh, self.hd)
        elif self.attn == "flex":
            a = flex_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), block_mask=mask, enable_gqa=True,
                               scale=self.hd ** -0.5).transpose(1, 2)
        else:
            from torch.nn.attention.varlen import varlen_attn
            cu, maxlen = mask
            a = varlen_attn(q.reshape(B * T, self.nh, self.hd), k.reshape(B * T, nkv, self.hd),
                            v.reshape(B * T, nkv, self.hd), cu, cu, maxlen, maxlen, window_size=(-1, 0),
                            enable_gqa=True, scale=self.hd ** -0.5).view(B, T, self.nh, self.hd)
        if self.capture is not None:
            self.capture.update(q=self.q_norm(qraw.view(B, T, self.nh, self.hd)).reshape(B * T, self.nh, self.hd).detach(),
                                k=self.k_norm(kraw).reshape(B * T, self.nkv, self.hd).detach(), v=v.reshape(B * T, self.nkv, self.hd).detach(),
                                a=a.reshape(B * T, self.nh, self.hd).detach())
        a = a.reshape(B, T, self.nh * self.hd)
        x = x + self.o(static_grid(a, st["a"]) if sa else fake_quant(a, "int8") if xq else a)
        h = self.post_attention_layernorm(x)
        g, u = self.gate_up(static_grid(h, st["x2"]) if sn else fake_quant(h, "int8") if xq else h).chunk(2, dim=-1)
        h = F.silu(g) * u
        x = x + self.down(static_grid(h, st["d"]) if sd_ else block_grid(h) if sdb else fake_quant(h, "int8") if xq else h)
        return (x, kv) if kv_out else x


class Qwen3LoRA(nn.Module):
    def __init__(self, config, r=64, alpha=64, attn="flex"):
        super().__init__()
        c = self.config = config
        self.attn = attn
        self.embed = nn.Parameter(torch.empty(c["vocab_size"], c["hidden_size"], dtype=torch.bfloat16), requires_grad=False)
        kvh = c.get("ilogs_kv_heads")  # per-layer KV heads (one entry per layer of this stack); None: num_key_value_heads everywhere
        assert kvh is None or len(kvh) == c["num_hidden_layers"], (kvh, c["num_hidden_layers"])
        ffs = c.get("ilogs_intermediate")  # per-layer MLP widths (mlp_prune.py); None: intermediate_size everywhere
        assert ffs is None or len(ffs) == c["num_hidden_layers"], (ffs, c["num_hidden_layers"])
        self.layers = nn.ModuleList(Layer(c, r, alpha, attn, kvh[i] if kvh else None, ffs[i] if ffs else None) for i in range(c["num_hidden_layers"]))
        self.norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        hd = c["head_dim"]
        self.register_buffer("inv_freq", 1.0 / (c["rope_theta"] ** (torch.arange(0, hd, 2).float() / hd)), persistent=False)
        assert c.get("tie_word_embeddings", True), "untied lm_head not supported"
        self.marker, self.marker_id = None, None  # enable_marker: one trainable input-only embedding row
        self.kv_share = {}  # cross-layer KV sharing {reader layer: source layer} (set_kv_share; config "ilogs_kv_share")

    def enable_marker(self, token_id):
        """One trainable input embedding row (the splice marker, splice.MARKER): hidden() looks token_id up in self.marker
        (fp32 master, started as a copy of the frozen row) instead of the frozen tied embedding; the LM head keeps the
        frozen row during training (the id is never a target). merge_and_save writes the row into the checkpoint's
        embedding (on the int8 grid under QAT e=...), so a merged checkpoint needs no marker parameter. Call after
        embed_qat."""
        self.marker_id = int(token_id)
        self.marker = nn.Parameter(self.embed.data[self.marker_id:self.marker_id + 1].float().clone(), requires_grad=True)
        return self.marker

    def marker_value(self):
        """(value [1, d], q, scale, m) of the marker row under the current QAT spec (marker_row)."""
        on = "e" in QAT and self.layers[0].qkv.qat
        ei = getattr(self, "embed_int", None)
        return marker_row(self.marker, *((QAT["e"], ei[3]) if on and ei is not None and ei[3] is not None else (None, None)))  # no known log2 step (e.g. a merged checkpoint loaded for archive_gains): rows are already on the grid, use them as stored

    def enable_pairs(self, pairs, init="untied", rows=None):
        """Token pairs (research/compress/ilogs_research/finetune/pairs.py): ids V .. V + N - 1 are the pairs [N, 2] (V = the embedding's rows). Original
        rows stay tied and frozen; each pair gets a trainable input row (self.pair_in) and output row (self.pair_out), fp32
        masters. init "untied": input = mean of the constituents' rows, output = the first constituent's row; "tied_mean" /
        "tied_first": one row for both (pair_in is pair_out). rows: (in [N, d], out [N, d]) of a saved checkpoint instead.
        Call after embed_qat. Returns the new parameters."""
        p = torch.as_tensor(pairs, device=self.embed.device, dtype=torch.long)
        E = self.embed.data.float()
        if rows is not None:
            out, inp = rows[1].float(), rows[0].float()
        else:
            mean, first = (E[p[:, 0]] + E[p[:, 1]]) / 2, E[p[:, 0]]
            out = first if init in ("untied", "tied_first") else mean
            inp = mean
        self.pair_init, self.pair_ids = init, p
        self.pair_out = nn.Parameter(out.clone(), requires_grad=True)
        self.pair_in = self.pair_out if init.startswith("tied") else nn.Parameter(inp.clone(), requires_grad=True)
        return [self.pair_out] if self.pair_in is self.pair_out else [self.pair_in, self.pair_out]

    def pair_rows(self, which):
        """Pair input / output rows as the forward uses them: on the embedding's int8 grid under QAT e=... (marker_row:
        one m <= 63 per row with the embedding's log2 step, straight-through gradient), else the fp32 masters."""
        w = self.pair_in if which == "in" else self.pair_out
        if getattr(self, "pair_exact", False):  # rows already on the integer grid (pairs.IntComposer: exact rule c1)
            return w
        on = "e" in QAT and self.layers[0].qkv.qat
        ei = getattr(self, "embed_int", None)
        return marker_row(w, *((QAT["e"], ei[3]) if on and ei is not None and ei[3] is not None else (None, None)))[0]  # no known log2 step (e.g. a merged checkpoint loaded for archive_gains): rows are already on the grid, use them as stored

    def head_weight(self):
        """The LM head [V (+ N pairs), d] in bf16."""
        if getattr(self, "pair_out", None) is None:
            return self.embed.to(torch.bfloat16)
        return torch.cat([self.embed.to(torch.bfloat16), self.pair_rows("out").to(torch.bfloat16)])

    def hidden(self, ids, pos, mask):
        """ids/pos [B, T]; mask = make_mask(doc) -> final normed hidden states [B, T, d] (bf16)."""
        if getattr(self, "pair_in", None) is not None:  # token pairs (enable_pairs): ids >= V look up the pair input rows
            V = self.embed.shape[0]
            x = F.embedding(ids.clamp(max=V - 1), self.embed).to(torch.bfloat16)
            x = torch.where((ids >= V).unsqueeze(-1), F.embedding((ids - V).clamp(min=0), self.pair_rows("in")).to(torch.bfloat16), x)
        else:
            x = F.embedding(ids, self.embed).to(torch.bfloat16)  # a trained embedding (train.py --train-embed) is an fp32 master
        if self.marker is not None:
            x = torch.where((ids == self.marker_id).unsqueeze(-1), self.marker_value()[0].to(x.dtype), x)
        cos, sin = (rope_tables if ROPE_OUTSIDE else rope_tables.__wrapped__)(pos, self.inv_freq, x.dtype)
        rope32 = None
        if QAT.get("k") == "fp8":  # the engine's fp32 RoPE tables [B, T, 1, D/2]
            rope32 = tuple(t[:, :, None, :] for t in engine_tables(pos, theta=self.config["rope_theta"], hd=self.config["head_dim"]))
        if self.kv_share:  # cross-layer KV sharing: sources hand their (k, v, c) to their readers
            kvs, srcs = {}, set(self.kv_share.values())
            for i, layer in enumerate(self.layers):
                out = layer(x, cos, sin, mask, rope32, kv_in=kvs.get(self.kv_share.get(i)) if i in self.kv_share else None, kv_out=i in srcs)
                x, kvs[i] = out if i in srcs else (out, None)
        else:
            for layer in self.layers:
                x = layer(x, cos, sin, mask, rope32) if rope32 is not None else layer(x, cos, sin, mask)
        if QAT.get("h") and self.layers[0].qkv.qat:
            return fake_quant(self.norm(x), "int8")
        return self.norm(x)

    def make_mask(self, doc, T, pos=None):
        """pos [rows, T'] as hidden() will see it (needed for a strided model; its shape may differ from doc's under --one-layout)."""
        if self.attn == "flex":
            return doc_block_mask(doc, T)
        s = getattr(self, "stride", 0) or STRIDE
        if any(layer.scan is not None for layer in self.layers):  # scan layers: mask[3] = (window block mask, flat in-unit positions)
            assert pos is not None, "a model with scan layers needs pos in make_mask"
            return (*doc_cu_seqlens(doc), strided_block_mask(pos, s, getattr(self, "stride_near", 0)) if s else None,
                    scan_mask(doc, pos, {l.scan.window for l in self.layers if l.scan is not None}))
        if s:
            assert pos is not None, "a strided model needs pos in make_mask"
            return (*doc_cu_seqlens(doc), strided_block_mask(pos, s, getattr(self, "stride_near", 0)))
        return doc_cu_seqlens(doc)

    def enable_fp8(self, mode="all"):
        """FP8 tensor-core matmuls for every frozen base linear (LoRA stays bf16; the LM head / CE stays bf16); mode: kernels._FP8Linear."""
        for mod in self.modules():
            if isinstance(mod, LoRALinear):
                mod.enable_fp8(mode)

    def lora_parameters(self):
        return [p for n, p in self.named_parameters() if "lora_" in n]

    def enable_full_ft(self):
        """Train every layer weight and norm (fp32 master copies, bf16 compute); the tied embedding / LM head stays frozen.
        Used to heal a pruned model (keep= in load), where low-rank adapters cannot replace whole layers."""
        for layer in self.layers:
            for mod in layer.modules():
                if isinstance(mod, (LoRALinear, RMSNorm)):
                    mod.weight = nn.Parameter(mod.weight.data.float(), requires_grad=True)
        self.norm.weight = nn.Parameter(self.norm.weight.data.float(), requires_grad=True)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]


def load(model_dir, r=64, alpha=64, device="cuda", attn="flex", keep=None):
    """keep: original layer indices to keep (layer pruning); None = all."""
    from safetensors.torch import load_file
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    keep = list(range(config["num_hidden_layers"])) if keep is None else sorted(keep)
    orig = config.get("ilogs_kept_layers") or list(range(config["num_hidden_layers"]))  # base-model index of each stored layer
    config = dict(config, num_hidden_layers=len(keep), kept_layers=keep, base_layers=[orig[i] for i in keep])
    if config.get("ilogs_kv_heads"):  # one entry per stored layer -> per kept layer
        config["ilogs_kv_heads"] = [int(config["ilogs_kv_heads"][i]) for i in keep]
    if config.get("ilogs_intermediate"):  # per-layer MLP widths, one entry per stored layer -> per kept layer
        config["ilogs_intermediate"] = [int(config["ilogs_intermediate"][i]) for i in keep]
    npair = int((config.get("ilogs_pairs") or {}).get("n") or 0)  # token pairs (enable_pairs): rows V .. V + N - 1 of the head
    if npair:
        config = dict(config, vocab_size=config["vocab_size"] - npair)
    with torch.device("meta"):
        m = Qwen3LoRA(config, r, alpha, attn)
    m = m.to_empty(device=device)
    sd = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        sd.update(load_file(str(f), device=str(device)))
    with torch.no_grad():
        m.embed.copy_(sd["model.embed_tokens.weight"][:m.embed.shape[0]]); m.norm.weight.copy_(sd["model.norm.weight"])
        for i, layer in enumerate(m.layers):
            p = f"model.layers.{keep[i]}."
            for g, names in GROUPS.items():
                getattr(layer, g).weight.copy_(torch.cat([sd[p + ("self_attn." if n in ATTN else "mlp.") + n + ".weight"]
                                                         for n in names]))
            for n in ("input_layernorm", "post_attention_layernorm"):
                getattr(layer, n).weight.copy_(sd[p + n + ".weight"])
            layer.q_norm.weight.copy_(sd[p + "self_attn.q_norm.weight"]); layer.k_norm.weight.copy_(sd[p + "self_attn.k_norm.weight"])
    hd = config["head_dim"]
    m.inv_freq = 1.0 / (config["rope_theta"] ** (torch.arange(0, hd, 2, device=device).float() / hd))
    if config.get("ilogs_static_steps"):  # one entry per stored layer -> per kept layer
        ss = config["ilogs_static_steps"]
        for j, i in enumerate(keep):
            m.layers[j].steps = {key: int(v[i]) for key, v in ss.items()}
    if config.get("ilogs_window"):  # local/global hybrid: every layer but the global ones is windowed
        set_window(m, [g for g in config["ilogs_window"]["global_base_layers"] if g in config["base_layers"]])  # keep= may drop a global layer
    elif config.get("ilogs_windows"):  # per-layer windows (set_layer_windows): one entry per stored layer, 0 = global
        ws = [int(config["ilogs_windows"][i]) for i in keep]  # keep= (layer drop): the kept layers' own windows
        from ilogs_research.finetune.kernels import WINDOW
        set_window(m, [b for b, w in zip(config["base_layers"], ws) if not w])
        set_layer_windows(m, {i: w for i, w in enumerate(ws) if w and w != WINDOW})
    if config.get("ilogs_head_windows"):  # per-KV-head windows [[layer, kv_head, window, sinks], ...] (set_head_windows); keep= renumbers
        pos = {k: j for j, k in enumerate(keep)}
        set_head_windows(m, [[pos[e[0]], *e[1:]] for e in config["ilogs_head_windows"] if e[0] in pos])
    if config.get("ilogs_stride_heads"):  # strided long heads {layer: {stride, lag, heads}} (set_stride_heads); keep= renumbers
        pos = {k: j for j, k in enumerate(keep)}
        set_stride_heads(m, {pos[int(L)]: d for L, d in config["ilogs_stride_heads"].items() if int(L) in pos})
    if config.get("ilogs_k4_layers"):  # K4 keys on these stored layers (set_k4_layers); keep= renumbers them
        pos = {k: j for j, k in enumerate(keep)}
        set_k4_layers(m, [pos[i] for i in config["ilogs_k4_layers"] if i in pos])
    if config.get("ilogs_kv_share"):  # cross-layer KV sharing {reader: source} (stored layer indices; keep= renumbers them)
        pos = {k: j for j, k in enumerate(keep)}
        sh = {int(r): int(s_) for r, s_ in config["ilogs_kv_share"].items()}
        assert all(r not in pos or s_ in pos for r, s_ in sh.items()), "keep= drops a KV-share source whose reader stays"
        set_kv_share(m, {pos[r]: pos[s_] for r, s_ in sh.items() if r in pos})
    if config.get("ilogs_scan_layers"):  # ScanAttn layers (set_scan_layers); parameters from ilogs_scan.safetensors (keep= renumbers)
        assert len(keep) == len(orig), "keep= (layer drop) with scan layers is not supported"
        set_scan_layers(m, {int(i): d for i, d in config["ilogs_scan_layers"].items()})
        with torch.no_grad():
            for i, layer in enumerate(m.layers):
                if layer.scan is not None:
                    for n_, prm in layer.scan.named_parameters():
                        k_ = f"model.layers.{i}.self_attn.scan.{n_}"
                        if k_ in sd:
                            prm.copy_(sd[k_].to(prm.dtype))
    if config.get("ilogs_kv_prefix"):  # learned KV prefix (set_kv_prefix); effective values from ilogs_kv_prefix.safetensors
        assert len(keep) == len(orig), "keep= (layer drop) with a kv prefix is not supported"
        set_kv_prefix(m, int(config["ilogs_kv_prefix"]["n"]))
        with torch.no_grad():
            for i, layer in enumerate(m.layers):
                for n_ in ("k", "v"):
                    k_ = f"model.layers.{i}.self_attn.kv_prefix.{n_}"
                    if k_ in sd:
                        getattr(layer.kv_prefix, n_).copy_(sd[k_].float() / KVPrefix.GAIN)
    if npair:  # pairs: output rows from the head, input rows from ilogs.pair_in.weight (absent: tied)
        pc = config["ilogs_pairs"]
        out_rows = sd["model.embed_tokens.weight"][m.embed.shape[0]:]
        in_rows = sd.get(pc.get("input_rows_key", "ilogs.pair_in.weight"), out_rows)
        import numpy as np
        pr = torch.as_tensor(np.load(Path(pc["path"]) / "pairs.npy").astype(np.int64))
        m.enable_pairs(pr, pc.get("init", "untied"), rows=(in_rows, out_rows))
        for prm in (m.pair_in, m.pair_out):
            prm.requires_grad_(False)
    m.stride = int(config.get("ilogs_stride") or 0)  # strided global memory (see STRIDE)
    m.stride_near = int(config.get("ilogs_stride_near") or 0)  # its dense recent span D (0: the last s keys)
    for mod in m.modules():  # LoRA init (to_empty left it uninitialised)
        if isinstance(mod, LoRALinear) and mod.r:
            mod.reset_lora()
    return m


def set_window(m, global_base_layers):
    """Local/global hybrid: layers whose base-model index is not in global_base_layers get windowed attention
    (kernels.window_visible: 1,024 keys counting the query, plus 4 sink positions). Stored in the checkpoint's config."""
    from ilogs_research.finetune.kernels import SINKS, WINDOW
    assert m.attn == "fa4", "windowed layers need --attn fa4"
    base = m.config["base_layers"]
    missing = [g for g in global_base_layers if g not in base]
    assert not missing, f"global layers {missing} are not in the kept stack {base}"
    for layer, b in zip(m.layers, base):
        layer.window = b not in global_base_layers
        layer.glob = not layer.window
        layer.win = None  # per-layer windows are set after this (set_layer_windows)
    m.config.pop("ilogs_windows", None)
    m.config["ilogs_window"] = dict(window=WINDOW, sinks=SINKS, global_base_layers=sorted(global_base_layers),
                                    windowed_layers=[i for i, layer in enumerate(m.layers) if layer.window])


def set_layer_windows(m, windows):
    """Per-layer windows on a local/global hybrid (after set_window): windows {stored layer index: W}, each a windowed layer
    that gets W keys (query included) plus the same SINKS sinks instead of kernels.WINDOW (kernels.fa4_window(window=W)).
    The config then carries "ilogs_windows" (one entry per stored layer: W, 0 = global; what engine.layer_windows and
    intv3_ref build read) instead of "ilogs_window". Empty windows: no change.
    A window on a global layer (2026-12-09, KV-read cuts) turns it into a windowed layer (glob False, so QAT g=k4 no longer
    acts on it); its KV heads stay as they are (config "ilogs_kv_heads")."""
    from ilogs_research.finetune.kernels import WINDOW
    if not windows:
        return
    conv = False
    for i, w in windows.items():
        assert 4 < int(w) <= 1 << 20, w
        if not m.layers[i].window:  # a global layer becomes windowed
            assert m.attn == "fa4", "windowed layers need --attn fa4"
            m.layers[i].window, m.layers[i].glob, conv = True, False, True
        m.layers[i].win = None if int(w) == WINDOW else int(w)
    if conv or any(layer.win for layer in m.layers):  # all kernels.WINDOW and no global converted: the config keeps its uniform "ilogs_window"
        m.config["ilogs_windows"] = [0 if not layer.window else (layer.win or WINDOW) for layer in m.layers]
        m.config.pop("ilogs_window", None)


def set_head_windows(m, entries):
    """Per-KV-head windows (2026-12-12, il02-kvw; report 01c Sec. 8 head split): entries [[stored layer, kv_head, window, sinks],
    ...]; KV head h of that windowed layer (and its nh / nkv query heads h * G .. h * G + G - 1) sees `window` keys (query
    included) plus the unit's first `sinks` positions instead of the layer's window (kernels.window_visible). sinks must equal
    the layer's sinks (kernels.SINKS; the engine asserts the same). Heads not listed keep the layer window; local-window re-fits
    belong in set_layer_windows (the per-layer form takes the engine's faster kernel path), so a layer listed here should differ
    per head. Written to the config as "ilogs_head_windows" (the int builder copies it to meta "head_windows"). Call after
    set_layer_windows. Empty entries: no change."""
    from ilogs_research.finetune.kernels import SINKS, WINDOW
    if not entries:
        return
    for layer in m.layers:
        layer.head_win = None
    for li, h, w, sk in (tuple(int(x) for x in e) for e in entries):
        layer = m.layers[li]
        assert layer.window, f"layer {li} is not windowed"
        assert 0 <= h < layer.nkv and 4 < w <= 1 << 20, (li, h, w)
        assert sk == SINKS, f"head sinks {sk} must equal the layer sinks {SINKS}"
        if w != (layer.win or WINDOW):
            layer.head_win = {**(layer.head_win or {}), h: w}
    m.config["ilogs_head_windows"] = sorted([li, h, w, SINKS] for li, layer in enumerate(m.layers) for h, w in (layer.head_win or {}).items())


def set_scan_layers(m, spec):
    """Replace the softmax attention of windowed stored layers by ScanAttn (il02-scan): spec {layer: {features, taps}} (window /
    sinks: the layer's own). Written to the config as "ilogs_scan_layers" {layer: ScanAttn.spec()}; merge_and_save stores the
    parameters (fp32) in ilogs_scan.safetensors. fa4 only. Empty spec: no change."""
    from ilogs_research.finetune.kernels import SINKS, WINDOW
    for i, d in spec.items():
        layer = m.layers[int(i)]
        assert m.attn == "fa4" and layer.window and not layer.head_win, f"scan layer {i} must be a windowed layer with one window (fa4)"
        dev = layer.qkv.weight.device
        layer.scan = ScanAttn(layer.nh, layer.nkv, layer.hd, d.get("features", 4), d.get("taps", 2), layer.win or WINDOW,
                              d.get("sinks", SINKS)).to(dev)
    if spec:
        m.config["ilogs_scan_layers"] = {str(i): layer.scan.spec() for i, layer in enumerate(m.layers) if layer.scan is not None}


def set_kv_prefix(m, n):
    """Learned constant KV prefix (il02-sink, KVPrefix) of n entries on every fa4 layer; config "ilogs_kv_prefix" {"n", "gain",
    "position": 0}. Parameters start at zero (kv_prefix_init.py sets them); merge_and_save stores the effective values (fp32) in
    ilogs_kv_prefix.safetensors. n = 0: no change."""
    if not n:
        return
    for layer in m.layers:
        assert m.attn == "fa4", "kv prefix needs --attn fa4"
        layer.kv_prefix = KVPrefix(n, layer.nkv, layer.hd).to(layer.qkv.weight.device)
    m.config["ilogs_kv_prefix"] = m.layers[0].kv_prefix.spec()


def scan_mask(doc, pos, windows):
    """mask[3] of a model with scan layers: ({W: flex block mask of the windowed rule (window_visible: the last W positions of the
    unit, query included, plus its first SINKS), over the flattened row}, flat in-unit positions [N] (int64))."""
    from ilogs_research.finetune.kernels import SINKS
    B, T = doc.shape
    uid = (doc + torch.arange(B, device=doc.device, dtype=doc.dtype)[:, None] * (T + 1)).reshape(-1)  # as doc_cu_seqlens
    p = pos.reshape(-1).to(torch.int32)
    N = uid.numel()
    assert p.numel() == N, (p.shape, doc.shape)
    out = {}
    for W in sorted(windows):
        def mask_mod(b, h, q, kv, W=W):
            pq, pk = p[q], p[kv]
            return (uid[q] == uid[kv]) & (kv <= q) & ((pk >= pq - (W - 1)) | (pk < SINKS))
        out[W] = create_block_mask(mask_mod, None, None, N, N, device=doc.device, _compile=True)
    return out, pos.reshape(-1)


def set_stride_heads(m, spec):
    """Strided long heads (2026-12-12, il02-strd; decode-speed review, Arm S / L): spec {stored layer: {"stride": s, "lag": L,
    "heads": [kv heads]}}. For the query heads of the listed KV heads (h * G .. h * G + G - 1) of an fa4 layer, the attention
    output (per query head, before o_proj) at in-unit position p is the one the same head computes at position
        src(p) = max(p - (p mod s) - L, 0)
    (p counts rows within the attention unit, 0 = the unit's leading [EOS], as kernels.window_visible; the sinks are positions
    0-3 of that count). Arm S = stride 2, lag 0: even p computes, odd p reuses p - 1. Arm L = stride 2, lag 1: p in {2k, 2k + 1}
    reuses 2k - 1 (p = 0, 1 use 0). That attention is the ordinary one at src (query from src's own layer input, keys <= src
    within that head's window), so the rule is causal. K / V are computed and visible at every position; other heads and layers
    are unchanged. Gradients reach the outputs at the computing positions only. Written to the config as "ilogs_stride_heads"
    ({"layer": {"stride", "lag", "heads"}}); the int file would carry it as meta stride_heads. Empty: no change."""
    for layer in m.layers:
        layer.stride_heads = None
    for li, d in sorted((int(L), d) for L, d in (spec or {}).items()):
        layer, s_, lag, hs = m.layers[li], int(d["stride"]), int(d.get("lag", 0)), sorted(int(h) for h in d["heads"])
        assert layer.attn == "fa4" and layer.scan is None and s_ >= 1 and lag >= 0 and hs and all(0 <= h < layer.nkv for h in hs), (li, d)
        layer.stride_heads = (s_, lag, hs)
    if any(layer.stride_heads for layer in m.layers):
        m.config["ilogs_stride_heads"] = {str(li): dict(stride=l.stride_heads[0], lag=l.stride_heads[1], heads=l.stride_heads[2])
                                          for li, l in enumerate(m.layers) if l.stride_heads}
    else:
        m.config.pop("ilogs_stride_heads", None)


def stride_src(cu, n, stride, lag):
    """Flat row index each of the n flat rows reads its strided-head output from (set_stride_heads' src rule within the unit)."""
    i = torch.arange(n, device=cu.device)
    start = cu.long()[torch.searchsorted(cu.long(), i, right=True) - 1]
    p = i - start
    return start + (p - p % stride - lag).clamp(min=0)


def stride_heads_attn(a, cu, nkv, stride, lag, heads):
    """a [N, Hq, D] attention outputs, cu the varlen unit starts, nkv KV heads; the query heads of KV heads `heads` take the
    output at stride_src (others unchanged). Differentiable (index_select: the reused rows' gradients add into the source rows)."""
    g = a.shape[1] // nkv
    hm = torch.zeros(a.shape[1], dtype=torch.bool, device=a.device)
    for h in heads:
        hm[h * g:(h + 1) * g] = True
    return torch.where(hm[None, :, None], a.index_select(0, stride_src(cu, a.shape[0], stride, lag)), a)


def head_window_attn(q, k, v, cu, max_len, scale, window, head_win, with_lse=False):
    """fa4_window with a window per KV head: q [N, Hq, D], k / v [N, Hkv, D]; head_win {kv_head: window} (others: window).
    Runs one fa4_window per distinct window on the gathered heads (query head i uses KV head i // G) and puts the outputs
    back in head order. Same rule as window_visible per head; differentiable. with_lse: also the log-sum-exp [Hq, N] (fp32,
    differentiable; kernels.fa4_window_lse), for the learned KV prefix."""
    from ilogs_research.finetune.kernels import fa4_window, fa4_window_lse
    hq, hk = q.shape[1], k.shape[1]
    g = hq // hk
    groups = {}
    for h in range(hk):
        groups.setdefault(int(head_win.get(h, window)), []).append(h)
    outs, order, lses = [], [], []
    for w, hs in groups.items():
        kv = torch.tensor(hs, device=q.device)
        qi = (kv[:, None] * g + torch.arange(g, device=q.device)).flatten()
        if with_lse:
            o_, l_ = fa4_window_lse(q.index_select(1, qi).contiguous(), k.index_select(1, kv).contiguous(),
                                    v.index_select(1, kv).contiguous(), cu, max_len, scale, w)
            outs.append(o_); lses.append(l_); order.append(qi)
            continue
        outs.append(fa4_window(q.index_select(1, qi).contiguous(), k.index_select(1, kv).contiguous(),
                               v.index_select(1, kv).contiguous(), cu, max_len, scale, w))
        order.append(qi)
    inv = torch.argsort(torch.cat(order))
    if with_lse:
        return torch.cat(outs, 1).index_select(1, inv), torch.cat(lses, 0).index_select(0, inv)
    return torch.cat(outs, 1).index_select(1, inv)


def set_k4_layers(m, layers):
    """K4 keys on chosen stored layers (2026-12-11, v25k4): QAT g=k4 acts on layers with glob True; set_window marks the
    unwindowed layers, and a global windowed by set_layer_windows loses the mark. This sets it on `layers` (windowed or not)
    and writes config "ilogs_k4_layers" (stored indices; the int builder copies it to the int file's meta "k4_layers").
    Call after set_layer_windows. Empty: no change."""
    if not layers:
        return
    for i in layers:
        m.layers[int(i)].glob = True
    m.config["ilogs_k4_layers"] = sorted(int(i) for i in layers)


def set_kv_share(m, share):
    """Cross-layer KV sharing (2026-12-09, KV-read cuts): share {reader stored layer: source stored layer}; each reader attends
    with its own queries over the source's keys and values (post-RoPE, post-QAT, same positions) instead of its own (its K / V
    projection stays in the checkpoint, unused). Sources come before their readers and are not readers themselves; the two
    must have the same window rule. Written to the config as "ilogs_kv_share" ({"reader": source}). Empty: no sharing."""
    share = {int(r): int(s_) for r, s_ in dict(share).items()}
    for r, s_ in share.items():
        assert s_ < r and s_ not in share, (r, s_)
        a, b = m.layers[r], m.layers[s_]
        assert a.nh % b.nkv == 0 and a.window == b.window and a.win == b.win and a.head_win == b.head_win, (r, s_)
    m.kv_share = share
    if share:
        m.config["ilogs_kv_share"] = {str(r): s_ for r, s_ in sorted(share.items())}
    else:
        m.config.pop("ilogs_kv_share", None)


def merge_and_save(m, src_dir, out_dir):
    """HF-format checkpoint with LoRA merged (bf16); config / tokenizer files copied from src_dir (not its weights or
    *.sha256); model.safetensors.sha256 is written fresh; files are world-readable. With set_qat(w=int8) active the
    weights are the dequantized int8 ones (q * scale as bf16, what the engine's bf16 GEMMs run) and model_int8.safetensors
    holds q and the per-row scales of every layer matrix."""
    from safetensors.torch import save_file
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    sd = {"model.embed_tokens.weight": m.embed.data, "model.norm.weight": m.norm.weight.data}
    with torch.no_grad():
        for i, layer in enumerate(m.layers):
            p = f"model.layers.{i}."
            for g, names in GROUPS.items():
                for n, W in zip(names, getattr(layer, g).merged_weights()):
                    sd[p + ("self_attn." if n in ATTN else "mlp.") + n + ".weight"] = W
            sd[p + "input_layernorm.weight"] = layer.input_layernorm.weight.data
            sd[p + "post_attention_layernorm.weight"] = layer.post_attention_layernorm.weight.data
            sd[p + "self_attn.q_norm.weight"] = layer.q_norm.weight.data
            sd[p + "self_attn.k_norm.weight"] = layer.k_norm.weight.data
    mk = None
    if getattr(m, "marker", None) is not None:  # the trained input-only row goes into the checkpoint's embedding (a copy: m.embed stays)
        with torch.no_grad():
            mk = m.marker_value()
        sd["model.embed_tokens.weight"] = sd["model.embed_tokens.weight"].clone()
        sd["model.embed_tokens.weight"][m.marker_id] = mk[0][0].to(m.embed.dtype)
    if QAT.get("w") == "int8":
        q8 = {}
        for k in [k for k in sd if k.endswith("_proj.weight")]:
            q, s = int8_rows(sd[k])
            q8[k + ".int8"], q8[k + ".scale"], sd[k] = q.cpu(), s.cpu(), q.float() * s
        if "e" in QAT:  # the tied embedding's int8 rows (m63: scale = m 2^e)
            q, sc, mm, e = getattr(m, "embed_int", None) or embed_rows(sd["model.embed_tokens.weight"], QAT["e"])
            if mk is not None and mk[1] is not None:
                q, sc, mm = q.clone(), sc.clone(), None if mm is None else mm.clone()
                q[m.marker_id], sc[m.marker_id] = mk[1][0], mk[2][0]
                if mm is not None:
                    mm[m.marker_id] = mk[3][0]
            q8["model.embed_tokens.weight.int8"], q8["model.embed_tokens.weight.scale"] = q.cpu(), sc.cpu()
            if mm is not None:
                q8["model.embed_tokens.weight.m"], q8["model.embed_tokens.weight.log2step"] = mm.cpu(), torch.tensor(e)
            sd["model.embed_tokens.weight"] = (q.float() * sc).to(sd["model.embed_tokens.weight"].dtype)
        if getattr(m, "pair_out", None) is not None and "e" in QAT:  # pairs: output rows appended to the head, input rows separate
            ei = getattr(m, "embed_int", None)
            for key, w, kk in (("model.embed_tokens.weight", m.pair_out, "out"), ("ilogs.pair_in.weight", m.pair_in, "in")):
                with torch.no_grad():
                    val, pq, psc, pm = marker_row(w.detach(), QAT["e"], ei[3] if ei is not None else None)
                if kk == "out":
                    for suf, v in ((".int8", pq), (".scale", psc), (".m", pm)):
                        if key + suf in q8 and v is not None:
                            q8[key + suf] = torch.cat([q8[key + suf], v.cpu().to(q8[key + suf].dtype)])
                    sd[key] = torch.cat([sd[key], val.to(sd[key].dtype)])
                else:
                    q8[key + ".int8"], q8[key + ".scale"] = pq.cpu(), psc.cpu()
                    if pm is not None:
                        q8[key + ".m"] = pm.cpu()
                    sd[key] = val
        save_file(q8, str(out / "model_int8.safetensors"), metadata={"format": "pt", "quantizer": "int8, absmax / 127 per output row"})
    if getattr(m, "pair_out", None) is not None and not (QAT.get("w") == "int8" and "e" in QAT):  # pairs without the int8 head
        sd["model.embed_tokens.weight"] = torch.cat([sd["model.embed_tokens.weight"], m.pair_out.detach().to(sd["model.embed_tokens.weight"].dtype)])
        sd["ilogs.pair_in.weight"] = m.pair_in.detach()
    sd = {k: (v.to(torch.bfloat16) if v.dtype == torch.float32 else v) for k, v in sd.items()}
    save_file({k: v.detach().contiguous().cpu() for k, v in sd.items()}, str(out / "model.safetensors"), metadata={"format": "pt"})
    if any(layer.scan is not None for layer in m.layers):  # ScanAttn parameters, fp32 (kept out of the bf16 cast above)
        save_file({f"model.layers.{i}.self_attn.scan.{n_}": p_.detach().float().contiguous().cpu() for i, layer in enumerate(m.layers)
                   if layer.scan is not None for n_, p_ in layer.scan.named_parameters()}, str(out / "ilogs_scan.safetensors"), metadata={"format": "pt"})
    if any(layer.kv_prefix is not None for layer in m.layers):  # learned KV prefix, effective values (k, v) fp32
        save_file({f"model.layers.{i}.self_attn.kv_prefix.{n_}": t.detach().float().contiguous().cpu() for i, layer in enumerate(m.layers)
                   if layer.kv_prefix is not None for n_, t in zip("kv", layer.kv_prefix.values())},
                  str(out / "ilogs_kv_prefix.safetensors"), metadata={"format": "pt"})
    for f in os.listdir(src_dir):
        if not f.endswith((".safetensors", ".sha256")) and os.path.isfile(os.path.join(src_dir, f)):
            shutil.copy(os.path.join(src_dir, f), out / f)
    import hashlib
    h = hashlib.sha256()
    with open(out / "model.safetensors", "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    (out / "model.safetensors.sha256").write_text(h.hexdigest() + "  model.safetensors\n")
    for f in out.iterdir():
        if f.is_file():
            os.chmod(f, 0o644)
    if QAT:
        cfg_qat = dict(QAT)
    cfg = json.loads((out / "config.json").read_text())  # pruned model: layer count (and per-layer lists) of the kept stack
    n = len(m.layers)
    cfg["num_hidden_layers"] = n
    for k in ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads"):  # a narrower model (width_project.py) differs from src_dir
        cfg[k] = m.config[k]
    cfg["max_window_layers"] = min(cfg.get("max_window_layers", n), n)
    if isinstance(cfg.get("layer_types"), list):
        cfg["layer_types"] = cfg["layer_types"][:n]
    if m.config.get("kept_layers") is not None and len(m.config["kept_layers"]) != json.loads(open(os.path.join(src_dir, "config.json")).read())["num_hidden_layers"]:
        cfg["ilogs_kept_layers"] = m.config.get("base_layers", m.config["kept_layers"])
    if m.config.get("ilogs_window"):
        cfg["ilogs_window"] = m.config["ilogs_window"]
        cfg.pop("ilogs_windows", None)  # a stale per-layer list from src_dir would contradict it
    if m.config.get("ilogs_windows"):  # per-layer windows (set_layer_windows) replace the uniform "ilogs_window"
        cfg["ilogs_windows"] = m.config["ilogs_windows"]
        cfg.pop("ilogs_window", None)
    if m.config.get("ilogs_kv_heads"):  # per-layer KV heads (k_proj / v_proj of layer i have ilogs_kv_heads[i] * head_dim rows); the engine reads it
        cfg["ilogs_kv_heads"] = [layer.nkv for layer in m.layers]
    else:
        cfg.pop("ilogs_kv_heads", None)
    if any(layer.ff != m.config["intermediate_size"] for layer in m.layers):  # pruned MLPs (mlp_prune.py): gate/up/down of layer i have ilogs_intermediate[i] channels
        cfg["ilogs_intermediate"] = [layer.ff for layer in m.layers]
    else:
        cfg.pop("ilogs_intermediate", None)
    if any(layer.stride_heads for layer in m.layers):  # strided long heads (set_stride_heads)
        cfg["ilogs_stride_heads"] = m.config["ilogs_stride_heads"]
    else:
        cfg.pop("ilogs_stride_heads", None)
    if any(layer.head_win for layer in m.layers):  # per-KV-head windows (set_head_windows); the int builder copies them to meta head_windows
        cfg["ilogs_head_windows"] = m.config["ilogs_head_windows"]
    else:
        cfg.pop("ilogs_head_windows", None)
    if m.config.get("ilogs_k4_layers"):  # K4 key layers (set_k4_layers); the int builder reads it
        cfg["ilogs_k4_layers"] = m.config["ilogs_k4_layers"]
    else:
        cfg.pop("ilogs_k4_layers", None)
    if any(layer.scan is not None for layer in m.layers):
        cfg["ilogs_scan_layers"] = {str(i): layer.scan.spec() for i, layer in enumerate(m.layers) if layer.scan is not None}
    else:
        cfg.pop("ilogs_scan_layers", None)
    if any(layer.kv_prefix is not None for layer in m.layers):
        cfg["ilogs_kv_prefix"] = m.layers[0].kv_prefix.spec()
    else:
        cfg.pop("ilogs_kv_prefix", None)
    if getattr(m, "kv_share", None):
        cfg["ilogs_kv_share"] = {str(r): s_ for r, s_ in sorted(m.kv_share.items())}
    else:
        cfg.pop("ilogs_kv_share", None)
    if getattr(m, "stride", 0):
        cfg["ilogs_stride"] = m.stride
        if getattr(m, "stride_near", 0):
            cfg["ilogs_stride_near"] = m.stride_near
    if QAT:
        cfg["ilogs_qat"] = cfg_qat
    if mk is not None:
        cfg["ilogs_input_rows"] = sorted(set(cfg.get("ilogs_input_rows", [])) | {m.marker_id})  # trained rows beyond the tokenizer: input only, never coded
    if getattr(m, "pair_out", None) is not None:  # pairs: vocab grows by N; ilogs_pairs (dict path, sha, init) set by the caller (m.pair_meta)
        cfg["vocab_size"] = int(m.embed.shape[0] + m.pair_out.shape[0])
        cfg["ilogs_pairs"] = dict(getattr(m, "pair_meta", {}), n=int(m.pair_out.shape[0]), init=m.pair_init, tied=m.pair_in is m.pair_out)
    if any(layer.steps for layer in m.layers):
        cfg["ilogs_static_steps"] = {key: [int(layer.steps[key]) for layer in m.layers] for key in m.layers[0].steps}
    else:
        cfg.pop("ilogs_static_steps", None)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))


# ------------------------------------------------------------------ attention masks
def strided_block_mask(pos, s, near=0):
    """flex mask of the strided global layers (see STRIDE) from the row's in-unit positions pos [B, T] (a unit starts at pos 0).
    near = D > 0: the dense recent span is the last D keys (k >= p - D + 1) instead of the last s."""
    near = near or s
    uid = torch.cumsum((pos == 0).to(torch.int32), 1)
    pos = pos.to(torch.int32)

    def mask_mod(b, h, q, kv):
        pk, pq = pos[b, kv], pos[b, q]
        return (uid[b, q] == uid[b, kv]) & (q >= kv) & ((pk % s == 0) | (pk >= pq - near + 1) | (pk < 4))
    return create_block_mask(mask_mod, pos.shape[0], None, pos.shape[1], pos.shape[1], device=pos.device)


def doc_block_mask(doc, T):
    """flex: doc [B, T] int32 unit ids (padding gets its own id): causal within a unit, nothing across units."""
    def mask_mod(b, h, q, kv):
        return (doc[b, q] == doc[b, kv]) & (q >= kv)
    return create_block_mask(mask_mod, doc.shape[0], None, T, T, device=doc.device)


CU_LEN = 0  # > 0: doc_cu_seqlens pads the unit boundaries to this length and passes max length 0 (kernels._tight)
MAX_UNIT = 8193  # longest unit ([EOS] + 8192-token segment); data.make_row cuts padding into pieces no longer than this
# train.py raises MAX_UNIT to 16385 / 32769 when a run has 16,384- / 32,768-token units (tokens/qwen3_zip, qwen3_zip32); a batch
# without such a unit still gets 8193 (one of three static values), so its backward buffers stay as small as before


def doc_cu_seqlens(doc):
    """varlen: unit boundaries of the flattened [B*T] row as int32 cu_seqlens, padded with empty units to the next power
    of two (>= 16) so torch.compile sees few shapes, plus the max unit length. The kernel's backward allocates buffers
    that grow with (number of units) x (max length), so both are kept tight."""
    B, T = doc.shape
    flat = doc + torch.arange(B, device=doc.device, dtype=doc.dtype)[:, None] * (T + 1)  # unique ids across rows
    flat = flat.reshape(-1)
    starts = torch.nonzero(torch.cat([flat.new_ones(1, dtype=torch.bool), flat[1:] != flat[:-1]])).squeeze(1)
    n = starts.numel() + 1
    if CU_LEN:  # one compiled graph for every batch: a fixed length here, the tight arguments inside the kernel call
        assert n <= CU_LEN, (n, CU_LEN)
        cu = torch.full((CU_LEN,), B * T, dtype=torch.int32, device=doc.device)
        cu[:n - 1] = starts.to(torch.int32)
        return cu, 0
    cu = torch.full((max(16, 1 << (n - 1).bit_length()),), B * T, dtype=torch.int32, device=doc.device)
    cu[:n - 1] = starts.to(torch.int32)
    if MAX_UNIT > 8193:  # the smallest of a few static bounds that holds the batch's longest unit
        longest = int((torch.diff(starts, append=starts.new_tensor([B * T]))).max())
        return cu, next((b for b in (8193, 16385, 32769) if longest <= b <= MAX_UNIT), MAX_UNIT)
    return cu, MAX_UNIT


# ------------------------------------------------------------------ fused chunked cross-entropy
@torch.compile(dynamic=False)
def _ce_chunk(h, W, y):
    """h [n, d] bf16, W [V, d] bf16, y [n] (-100 = ignore) -> (sum of nll over valid, dL/dh [n, d] bf16)."""
    logits = (h @ W.t()).float()
    lse = torch.logsumexp(logits, dim=-1)
    valid = y >= 0
    yc = y.clamp(min=0)
    tgt = logits.gather(1, yc[:, None]).squeeze(1)
    loss = ((lse - tgt) * valid).sum()
    p = torch.exp(logits - lse[:, None])
    p = p - F.one_hot(yc, logits.shape[1]).to(p.dtype)
    p = p * valid[:, None]
    return loss, (p.to(h.dtype) @ W)


class FusedCE(torch.autograd.Function):
    """Sum of token NLLs; dL/dh is computed in the forward pass (chunk by chunk) and only scaled in backward. W is frozen."""

    @staticmethod
    def forward(ctx, h, W, y, chunk):
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        grad = torch.empty_like(h)
        for s in range(0, h.shape[0], chunk):
            l, g = _ce_chunk(h[s:s + chunk], W, y[s:s + chunk])
            loss += l
            grad[s:s + chunk] = g
        ctx.save_for_backward(grad)
        return loss

    @staticmethod
    def backward(ctx, go):
        (grad,) = ctx.saved_tensors
        return grad * go.to(grad.dtype), None, None, None


CE_IMPL = os.environ.get("ILOGS_CE", "quack")  # quack: scaled-exp linear CE (fused LSE epilogue, SM90); else FusedCE above


def fused_ce(h, W, y, chunk=4096):
    """Sum of token NLLs of h [.., d] against the tied embedding W [V, d], labels y (-100 = ignore). quack's kernel is 23%
    faster than FusedCE on a training step (research/compress/ilogs_research/finetune/bench_ce.py; loss within 4e-7, dL/dh within 0.3%)."""
    h2, y2 = h.reshape(-1, h.shape[-1]), y.reshape(-1)
    if CE_IMPL == "quack":
        from quack.linear_cross_entropy import scaled_exp_linear_cross_entropy, scaled_exp_lce_supported
        c = 4096  # chunks must be multiples of 128
        if scaled_exp_lce_supported(h2, W, c, "sum"):
            return scaled_exp_linear_cross_entropy(h2, W, y2, c, reduction="sum")
    return FusedCE.apply(h2, W, y2, chunk)


# ------------------------------------------------------------------ fused chunked distillation loss (pruned-model healing)
@torch.compile(dynamic=False)
def _kd_chunk(h, ht, W, Wt, y, alpha, want_w=False, wt=None):
    """Student h [n, d], teacher ht [n, d_t] bf16, tied W [V, d] (student), Wt [V, d_t] (teacher head: W itself unless the
    teacher is wider, width_project.py), labels y. Soft target q = (1 - alpha) onehot(y) + alpha softmax(teacher).
    Returns (sum of -q log p_student over valid, sum of the hard-label NLL, dL/dh [n, d] bf16, dL/dW [V, d] fp32 or None
    (want_w: a trained tied head, train.py --train-embed)). dL/dlogits = p - q. wt: per-token loss weights [n] (None: 1; the NLL
    stays unweighted)."""
    logits = (h @ W.t()).float()
    lse = torch.logsumexp(logits, dim=-1)
    lp = logits - lse[:, None]
    pt = torch.softmax((ht @ Wt.t()).float(), dim=-1)
    valid = (y >= 0)
    yc = y.clamp(min=0)
    oh = F.one_hot(yc, logits.shape[1]).to(lp.dtype)
    q = (1 - alpha) * oh + alpha * pt
    nll = (-lp.gather(1, yc[:, None]).squeeze(1) * valid).sum()
    if wt is not None:  # per-token weights (train.py --cold-weights)
        valid = valid * wt.float()
    loss = (-(q * lp).sum(-1) * valid).sum()
    g = (torch.exp(lp) - q) * valid[:, None]
    gb = g.to(h.dtype)
    return loss, nll, gb @ W, (gb.t() @ h).float() if want_w else None


class FusedKD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, ht, W, y, alpha, chunk, Wt=None, wt=None):
        loss = torch.zeros((), device=h.device, dtype=torch.float32); nll = torch.zeros_like(loss)
        grad = torch.empty_like(h)
        want_w = ctx.needs_input_grad[2]
        gW = torch.zeros(W.shape, dtype=torch.float32, device=W.device) if want_w else None
        for s in range(0, h.shape[0], chunk):
            l, n, g, gw = _kd_chunk(h[s:s + chunk], ht[s:s + chunk], W, W if Wt is None else Wt, y[s:s + chunk], alpha, want_w,
                                    None if wt is None else wt[s:s + chunk])
            loss += l; nll += n
            grad[s:s + chunk] = g
            if want_w:
                gW += gw
        ctx.save_for_backward(grad, *([gW.to(W.dtype)] if want_w else []))
        ctx.mark_non_differentiable(nll)
        return loss, nll

    @staticmethod
    def backward(ctx, go, gn):
        grad, *gW = ctx.saved_tensors
        return grad * go.to(grad.dtype), None, gW[0] * go.to(gW[0].dtype) if gW else None, None, None, None, None, None


def fused_kd(h, ht, W, y, alpha=0.5, chunk=2048, Wt=None, wt=None):
    """(distillation loss, hard-label NLL), both summed over tokens; teacher hidden ht carries no gradient. Wt: the teacher's
    own tied head when its width differs from the student's (default: the student's W). wt: per-token loss weights shaped like y
    (il02-sink cold-start weighting; None = the unweighted loss, unchanged)."""
    d = h.shape[-1]
    if wt is None:
        return FusedKD.apply(h.reshape(-1, d), ht.reshape(-1, ht.shape[-1]).detach(), W, y.reshape(-1), float(alpha), chunk, Wt)
    return FusedKD.apply(h.reshape(-1, d), ht.reshape(-1, ht.shape[-1]).detach(), W, y.reshape(-1), float(alpha), chunk, Wt, wt.reshape(-1).detach())
