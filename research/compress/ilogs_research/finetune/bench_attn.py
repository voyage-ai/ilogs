"""Attention kernel micro-benchmark for the fine-tune (report 02 Sec. 4): forward and backward time and TFLOP/s of the
varlen kernels on the training shapes (rows of 16,512 tokens = 2 units of [EOS] + 8,192 tokens, B rows flattened,
Qwen3-0.6B heads: 16 query, 8 kv, head dim 128, causal per unit), and their numerical agreement.
  cudnn  torch.nn.attention.varlen.varlen_attn (what train.py --attn varlen uses; dispatches to cuDNN SM90 flash)
  fa4    flash_attn.cute.flash_attn_varlen_func (FlashAttention 4, CuTe DSL; SM90 forward and backward kernels)
Run on 1 GPU: .venv/bin/python -m ilogs_research.finetune.bench_attn [--B 3]
"""
import argparse, json

import torch


def flops(cu, nh, hd):
    """Causal attention FLOPs (forward): 4 * nh * hd * sum over units of L (L + 1) / 2; backward is 2.5x (incl. recompute)."""
    L = (cu[1:] - cu[:-1]).double()
    return float(4 * nh * hd * (L * (L + 1) / 2).sum())


def timeit(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / n / 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=3)
    ap.add_argument("--unit", type=int, default=8193)
    a = ap.parse_args()
    nh, nkv, hd = 16, 8, 128
    T = 16512
    lens = []
    for _ in range(a.B):  # each row: 2 full units + padding (its own unit)
        lens += [a.unit, a.unit, T - 2 * a.unit]
    cu = torch.tensor([0] + lens, device="cuda").cumsum(0).to(torch.int32)
    N = int(cu[-1])
    torch.manual_seed(0)
    q = torch.randn(N, nh, hd, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(N, nkv, hd, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(N, nkv, hd, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    do = torch.randn(N, nh, hd, device="cuda", dtype=torch.bfloat16)
    F = flops(cu, nh, hd)
    scale = hd ** -0.5

    from torch.nn.attention.varlen import varlen_attn
    fns = {"cudnn": lambda: varlen_attn(q, k, v, cu, cu, a.unit, a.unit, window_size=(-1, 0), enable_gqa=True, scale=scale)}
    try:
        from flash_attn.cute import flash_attn_varlen_func
        def fa4():
            o = flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=a.unit, max_seqlen_k=a.unit,
                                       softmax_scale=scale, causal=True)
            return o[0] if isinstance(o, tuple) else o
        fns["fa4"] = fa4
        from ilogs_research.finetune import kernels as K
        fns["fa4_op"] = lambda: K.fa4_varlen(q, k, v, cu, a.unit, scale)  # the custom op train.py uses
        def fa4_vregs():
            K.FA4_V_IN_REGS = True
            try:
                return K.fa4_varlen(q, k, v, cu, a.unit, scale)
            finally:
                pass
        fns["fa4_op_vregs"] = fa4_vregs
    except Exception as e:  # noqa: BLE001
        print("fa4 unavailable:", repr(e)[:300])
    res, ref = {}, None
    for name, f in fns.items():
        try:
            o = f()
            q.grad = k.grad = v.grad = None
            o.backward(do)
            g = (o.detach().float(), q.grad.float(), k.grad.float(), v.grad.float())
            if ref is None:
                ref = g
            err = [float((x - y).abs().max() / y.abs().max()) for x, y in zip(g, ref)]
            tf = timeit(f)
            def fb():
                q.grad = k.grad = v.grad = None
                f().backward(do)
            tfb = timeit(fb)
            res[name] = dict(fwd_ms=tf * 1e3, bwd_ms=(tfb - tf) * 1e3, fwd_tflops=F / tf / 1e12, bwd_tflops=2.5 * F / (tfb - tf) / 1e12,
                             fwdbwd_tflops=3.5 * F / tfb / 1e12, max_rel_err_vs_cudnn=err)
        except Exception as e:  # noqa: BLE001
            res[name] = dict(error=repr(e)[:400])
        print(name, json.dumps(res[name]), flush=True)
    print("RESULT " + json.dumps(dict(B=a.B, tokens=N, res=res)))


if __name__ == "__main__":
    main()
