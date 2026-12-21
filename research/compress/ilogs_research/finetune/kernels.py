"""Faster kernels for the LoRA fine-tune (report 02 Sec. 4), usable inside torch.compile.

fa4_varlen(q, k, v, cu, max_len, scale)
    Causal varlen attention through FlashAttention 4 (flash-attn-4, CuTe DSL, SM90 forward and backward kernels), wrapped
    as torch custom ops so torch.compile keeps one graph per layer stack. On the training shapes it is 14% faster than
    torch's cuDNN varlen kernel in the forward and 7% in the backward (research/compress/ilogs_research/finetune/bench_attn.py).

lora_linear(x, W, A, B, scale)
    y = x W^T + scale (x A^T) B^T with the LoRA add done in the matmul epilogue (addmm, beta = 1) in the forward and in
    dL/dx = dL/dy W + (dL/dy B) A in the backward, so no separate elementwise pass reads and writes the [tokens, out] and
    [tokens, in] tensors twice (5 passes become 3). Gradients for A and B only (W is frozen).

fp8_linear(x, w8, sw, wt8, swt)
    y = x W^T for a frozen weight W with FP8 (e4m3) tensor-core matmuls: W is quantized once with per-output-row scales
    for the forward (w8, sw) and per-input-column scales for the backward (wt8, swt: dL/dx = dL/dy W); x and dL/dy are
    quantized per row on the fly. No weight gradient (W is frozen); LoRA adapters stay in bf16 (qwen3.LoRALinear).
"""
import os

import torch

E4M3_MAX = 448.0
FA4_V_IN_REGS = os.environ.get("ILOGS_FA4_VREGS", "0") == "1"  # SM90 backward: keep V in registers (bench_attn.py)


# ------------------------------------------------------------------ FlashAttention 4, varlen causal
def _tight(cu, max_len):
    """max_len 0 (qwen3.CU_LEN, one compiled graph for every batch): cu arrives padded to a fixed length and the bound
    on the unit length is unknown to the graph. Inside the kernel call both become what qwen3.doc_cu_seqlens passes
    otherwise: cu cut to the next power of two (>= 16) of its entries and the smallest of 8193 / 16385 / 32769 that holds
    the longest unit, so the kernel sees the same arguments either way."""
    if max_len:
        return cu, max_len
    n = int((cu < cu[-1]).sum()) + 1  # unit starts, then the total
    cu = cu[:max(16, 1 << (n - 1).bit_length())]
    longest = int(torch.diff(cu).max())
    return cu, next((b for b in (8193, 16385, 32769) if longest <= b), longest)


@torch.library.custom_op("ilogs::fa4_fwd", mutates_args=())
def fa4_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu: torch.Tensor, max_len: int, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    from flash_attn.cute.interface import _flash_attn_fwd
    cu, max_len = _tight(cu, max_len)
    out, lse, *_ = _flash_attn_fwd(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max_len, max_seqlen_k=max_len,
                                   softmax_scale=scale, causal=True, return_lse=True)
    return out, lse


@fa4_fwd.register_fake
def _(q, k, v, cu, max_len, scale):
    return torch.empty_like(q), q.new_empty((q.shape[1], q.shape[0]), dtype=torch.float32)


@torch.library.custom_op("ilogs::fa4_bwd", mutates_args=())
def fa4_bwd(do: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
            cu: torch.Tensor, max_len: int, scale: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from flash_attn.cute.interface import _flash_attn_bwd
    cu, max_len = _tight(cu, max_len)
    dq, dk, dv = _flash_attn_bwd(q, k, v, out, do.contiguous(), lse, softmax_scale=scale, causal=True, cu_seqlens_q=cu,
                                 cu_seqlens_k=cu, max_seqlen_q=max_len, max_seqlen_k=max_len, V_in_regs=FA4_V_IN_REGS)[:3]
    return dq, dk, dv


@fa4_bwd.register_fake
def _(do, q, k, v, out, lse, cu, max_len, scale):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _fa4_setup(ctx, inputs, output):
    q, k, v, cu, max_len, scale = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse, cu)
    ctx.max_len, ctx.scale = max_len, scale


def _fa4_backward(ctx, do, dlse):
    q, k, v, out, lse, cu = ctx.saved_tensors
    dq, dk, dv = fa4_bwd(do, q, k, v, out, lse, cu, ctx.max_len, ctx.scale)
    return dq, dk, dv, None, None, None


fa4_fwd.register_autograd(_fa4_backward, setup_context=_fa4_setup)


def fa4_varlen(q, k, v, cu, max_len, scale):
    """q [N, Hq, D], k / v [N, Hkv, D] bf16 (GQA), cu int32 cumulative unit lengths -> [N, Hq, D]."""
    return fa4_fwd(q, k, v, cu, max_len, scale)[0]


# ------------------------------------------------------------------ FlashAttention 4, varlen, local window plus sinks
WINDOW, SINKS = 1024, 4  # the engine's windowed layers: 1,024 keys counting the query itself, plus the unit's first 4 positions


def window_visible(p, k, window=WINDOW, sinks=SINKS):
    """THE RULE of a windowed layer (positions within one unit, 0 = its [EOS]): does the query at p see the key at k?"""
    return (k <= p) & ((k >= p - (window - 1)) | (k < sinks))


_WMASK = {}


def _window_mask(window=WINDOW):
    """window_visible as a FlashAttention 4 mask_mod (compiled into the kernel; q_idx / kv_idx count within the unit), one
    per window length (per-layer windows: qwen3.set_layer_windows)."""
    if window not in _WMASK:
        import cutlass
        import cutlass.cute as cute
        from flash_attn.cute import utils
        W1 = int(window) - 1

        @cute.jit
        def window_sink_mask(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
            w = utils.scalar_to_ssa(W1, cutlass.Int32)
            s = utils.scalar_to_ssa(SINKS, cutlass.Int32)
            return (kv_idx <= q_idx) & ((kv_idx >= q_idx - w) | (kv_idx < s))

        _WMASK[window] = window_sink_mask
    return _WMASK[window]


# Block sparsity: the kernels skip the 128 x 128 tiles that the rule masks completely (at 32K tokens all but about 1 in 16),
# so a windowed layer costs less than a causal one. Same outputs as the mask alone (tests/test_window_mask.py).
_BLK, _BS = 128, {}


def _fwd_blocks(cu, max_len, window=WINDOW):
    """Varlen block lists of the forward kernel for these units (cached per window: the windowed layers of a step share cu)."""
    c = _BS.get(("fwd", window))
    if c is not None and c[0].shape == cu.shape and bool(torch.equal(c[0], cu)):
        return c[1]
    from flash_attn.cute.compute_block_sparsity import compute_block_sparsity
    nb = (torch.diff(cu) + _BLK - 1) // _BLK
    cum = torch.cat([nb.new_zeros(1), torch.cumsum(nb, 0)]).to(torch.int32)
    bs = compute_block_sparsity(_BLK, _BLK, cu.numel() - 1, 1, max_len, max_len, _window_mask(window), None, cu.device,
                                cu_seqlens_q=cu, cu_seqlens_k=cu, cu_total_m_blocks=cum)
    _BS[("fwd", window)] = (cu.clone(), bs)
    return bs


def _bwd_blocks(n, device, window=WINDOW):
    """Block lists of the backward kernel for one unit of n tokens: per key block, the query blocks that see part of it
    (mask applied) or all of it (no mask), from window_visible on the block corners."""
    nblk = (n + _BLK - 1) // _BLK
    key = nblk if window == WINDOW else (nblk, window)
    if key not in _BS:
        from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
        p0 = torch.arange(nblk, device=device)[None, :] * _BLK
        k0 = torch.arange(nblk, device=device)[:, None] * _BLK
        p1, k1 = p0 + _BLK - 1, k0 + _BLK - 1
        some = (k0 <= p1) & ((k1 >= p0 - (window - 1)) | (k0 < SINKS))   # a visible (query, key) pair exists
        full = (k1 <= p0) & ((k0 >= p1 - (window - 1)) | (k1 < SINKS))   # every pair is visible

        def lists(m):  # per key block: count and ascending indices of its query blocks
            return (m.sum(1).to(torch.int32)[None, None],
                    torch.argsort((~m).to(torch.int8), dim=1, stable=True).to(torch.int32)[None, None].contiguous())
        mc, mi = lists(some & ~full)
        fc, fi = lists(full)
        _BS[key] = BlockSparseTensorsTorch(mask_block_cnt=mc, mask_block_idx=mi, full_block_cnt=fc, full_block_idx=fi,
                                           block_size=(_BLK, _BLK))
    return _BS[key]


@torch.library.custom_op("ilogs::fa4w_fwd", mutates_args=())
def fa4w_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu: torch.Tensor, max_len: int, scale: float, window: int = WINDOW) -> tuple[torch.Tensor, torch.Tensor]:
    from flash_attn.cute.interface import _flash_attn_fwd
    cu, max_len = _tight(cu, max_len)
    kw = dict(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max_len, max_seqlen_k=max_len, softmax_scale=scale, return_lse=True)
    if int(torch.diff(cu).max()) <= window:  # no unit is longer than the window: the rule is plain causal attention
        out, lse, *_ = _flash_attn_fwd(q, k, v, causal=True, **kw)
    else:
        out, lse, *_ = _flash_attn_fwd(q, k, v, causal=False, mask_mod=_window_mask(window), block_sparse_tensors=_fwd_blocks(cu, max_len, window), **kw)
    return out, lse


@fa4w_fwd.register_fake
def _(q, k, v, cu, max_len, scale, window=WINDOW):
    return torch.empty_like(q), q.new_empty((q.shape[1], q.shape[0]), dtype=torch.float32)


@torch.library.custom_op("ilogs::fa4w_bwd", mutates_args=())
def fa4w_bwd(do: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
             cu: torch.Tensor, max_len: int, scale: float, window: int = WINDOW) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from flash_attn.cute.interface import _flash_attn_bwd
    do = do.contiguous()
    cu, max_len = _tight(cu, max_len)
    lens = torch.diff(cu).tolist()
    if max(lens) <= window:
        return tuple(_flash_attn_bwd(q, k, v, out, do, lse, softmax_scale=scale, causal=True, cu_seqlens_q=cu, cu_seqlens_k=cu,
                                     max_seqlen_q=max_len, max_seqlen_k=max_len, V_in_regs=FA4_V_IN_REGS)[:3])
    # the varlen backward has no block sparsity, so each unit goes through the fixed-length kernel on its own
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    for a, n in zip(cu[:-1].tolist(), lens):
        if n:
            s = slice(a, a + n)
            mask = dict(causal=True) if n <= window else dict(causal=False, mask_mod=_window_mask(window), block_sparse_tensors=_bwd_blocks(n, q.device, window))
            g = _flash_attn_bwd(q[s][None], k[s][None], v[s][None], out[s][None], do[s][None], lse[:, s][None].contiguous(),
                                softmax_scale=scale, **mask)
            dq[s], dk[s], dv[s] = g[0][0], g[1][0], g[2][0]
    return dq, dk, dv


@fa4w_bwd.register_fake
def _(do, q, k, v, out, lse, cu, max_len, scale, window=WINDOW):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _fa4w_setup(ctx, inputs, output):
    _fa4_setup(ctx, inputs[:6], output)
    ctx.window = inputs[6] if len(inputs) > 6 else WINDOW


def _fa4w_backward(ctx, do, dlse):
    q, k, v, out, lse, cu = ctx.saved_tensors
    dq, dk, dv = fa4w_bwd(do, q, k, v, out, lse, cu, ctx.max_len, ctx.scale, ctx.window)
    return dq, dk, dv, None, None, None, None


fa4w_fwd.register_autograd(_fa4w_backward, setup_context=_fa4w_setup)


def fa4_window(q, k, v, cu, max_len, scale, window=WINDOW):
    """fa4_varlen for a windowed layer: each query sees the last `window` positions of its unit (itself included) and the
    unit's first SINKS positions (window_visible). Checked against a dense mask in tests/test_window_mask.py."""
    return fa4w_fwd(q, k, v, cu, max_len, scale, int(window))[0]


# ------------------------------------------------------------------ fa4_window with its log-sum-exp differentiable (il02-sink)
# The learned KV prefix (qwen3.KVPrefix) merges a second softmax over the prefix keys into the window attention by their log-sum-
# exps, so the window attention's lse needs a gradient: FA4's backward takes dlse (dpsum = rowsum(dO * O) - dLSE). Same kernels and
# masks as fa4w_fwd / fa4w_bwd; separate ops so existing models keep the exact graphs they had.
@torch.library.custom_op("ilogs::fa4wl_fwd", mutates_args=())
def fa4wl_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu: torch.Tensor, max_len: int, scale: float, window: int) -> tuple[torch.Tensor, torch.Tensor]:
    return fa4w_fwd(q, k, v, cu, max_len, scale, window)


@fa4wl_fwd.register_fake
def _(q, k, v, cu, max_len, scale, window):
    return torch.empty_like(q), q.new_empty((q.shape[1], q.shape[0]), dtype=torch.float32)


@torch.library.custom_op("ilogs::fa4wl_bwd", mutates_args=())
def fa4wl_bwd(do: torch.Tensor, dlse: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
              cu: torch.Tensor, max_len: int, scale: float, window: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from flash_attn.cute.interface import _flash_attn_bwd
    do, dlse = do.contiguous(), dlse.float().contiguous()
    cu, max_len = _tight(cu, max_len)
    lens = torch.diff(cu).tolist()
    if max(lens) <= window:
        return tuple(_flash_attn_bwd(q, k, v, out, do, lse, softmax_scale=scale, causal=True, cu_seqlens_q=cu, cu_seqlens_k=cu,
                                     max_seqlen_q=max_len, max_seqlen_k=max_len, V_in_regs=FA4_V_IN_REGS, dlse=dlse)[:3])
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    for a, n in zip(cu[:-1].tolist(), lens):
        if n:
            s = slice(a, a + n)
            mask = dict(causal=True) if n <= window else dict(causal=False, mask_mod=_window_mask(window), block_sparse_tensors=_bwd_blocks(n, q.device, window))
            g = _flash_attn_bwd(q[s][None], k[s][None], v[s][None], out[s][None], do[s][None], lse[:, s][None].contiguous(),
                                softmax_scale=scale, dlse=dlse[:, s][None].contiguous(), **mask)
            dq[s], dk[s], dv[s] = g[0][0], g[1][0], g[2][0]
    return dq, dk, dv


@fa4wl_bwd.register_fake
def _(do, dlse, q, k, v, out, lse, cu, max_len, scale, window):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _fa4wl_setup(ctx, inputs, output):
    q, k, v, cu, max_len, scale, window = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse, cu)
    ctx.max_len, ctx.scale, ctx.window = max_len, scale, window


def _fa4wl_backward(ctx, do, dlse):
    q, k, v, out, lse, cu = ctx.saved_tensors
    if do is None:
        do = torch.zeros_like(out)
    if dlse is None:
        dlse = torch.zeros_like(lse)
    dq, dk, dv = fa4wl_bwd(do, dlse, q, k, v, out, lse, cu, ctx.max_len, ctx.scale, ctx.window)
    return dq, dk, dv, None, None, None, None


fa4wl_fwd.register_autograd(_fa4wl_backward, setup_context=_fa4wl_setup)


def fa4_window_lse(q, k, v, cu, max_len, scale, window=WINDOW):
    """fa4_window that also returns the log-sum-exp [Hq, N] (fp32, natural log), both differentiable. A causal layer: window
    1 << 20 (no unit is longer, so the kernel runs plain causal)."""
    return fa4wl_fwd(q, k, v, cu, max_len, scale, int(window))


# ------------------------------------------------------------------ FP8 matmul with a frozen weight
def quant_rows(x):
    """x [M, K] -> (e4m3 [M, K], fp32 dequant scale [M, 1]); one scale per row (absmax)."""
    amax = x.abs().amax(-1, keepdim=True).float().clamp(min=1e-12)
    return (x.float() * (E4M3_MAX / amax)).to(torch.float8_e4m3fn), amax / E4M3_MAX


def quant_weight(W):
    """Frozen W [N, K] bf16 -> forward operand (w8 [N, K], sw [1, N]) and backward operand (wt8 [K, N], swt [1, K])."""
    w8, sw = quant_rows(W)
    wt8, swt = quant_rows(W.t().contiguous())
    return w8, sw.reshape(1, -1).contiguous(), wt8, swt.reshape(1, -1).contiguous()


class _FP8Linear(torch.autograd.Function):
    """mode "all": FP8 forward and FP8 dL/dx; "fwd": FP8 forward, bf16 dL/dx; "bwd": bf16 forward, FP8 dL/dx."""

    @staticmethod
    def forward(ctx, x, W, w8, sw, wt8, swt, mode):
        ctx.save_for_backward(W, wt8, swt)
        ctx.mode = mode
        if mode == "bwd":
            return x @ W.t()
        x8, sx = quant_rows(x)
        return torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16)

    @staticmethod
    def backward(ctx, dy):
        W, wt8, swt = ctx.saved_tensors
        if ctx.mode == "fwd":
            return dy @ W, None, None, None, None, None, None
        dy8, sdy = quant_rows(dy)
        return torch._scaled_mm(dy8, wt8.t(), scale_a=sdy, scale_b=swt, out_dtype=torch.bfloat16), None, None, None, None, None, None


def fp8_linear(x, W, w8, sw, wt8, swt, mode="all"):
    shp = x.shape
    return _FP8Linear.apply(x.reshape(-1, shp[-1]), W, w8, sw, wt8, swt, mode).view(*shp[:-1], w8.shape[0])


# ------------------------------------------------------------------ LoRA with the adds in the matmul epilogues
class _LoRALinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, W, A, B, scale):
        Ab, Bb = A.to(x.dtype), (B * scale).to(x.dtype)
        xa = x @ Ab.t()                                    # [M, k r]
        y = torch.addmm(xa @ Bb.t(), x, W.t())             # x W^T + (x A^T)(s B)^T
        ctx.save_for_backward(x, xa, W, Ab, Bb)
        ctx.scale, ctx.dtypes = scale, (A.dtype, B.dtype)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, xa, W, Ab, Bb = ctx.saved_tensors
        dxa = dy @ Bb                                      # [M, k r]
        dx = torch.addmm(dy @ W, dxa, Ab)                  # dy W + dxa A
        dA = (dxa.t() @ x).to(ctx.dtypes[0])
        dB = ((dy.t() @ xa) * ctx.scale).to(ctx.dtypes[1])
        return dx, None, dA, dB, None


def lora_linear(x, W, A, B, scale):
    """x [..., in] bf16; W [out, in] frozen; A [k r, in], B [out, k r] (block diagonal for fused groups) -> [..., out]."""
    shp = x.shape
    return _LoRALinear.apply(x.reshape(-1, shp[-1]), W, A, B, scale).view(*shp[:-1], W.shape[0])
