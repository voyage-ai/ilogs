"""Where one steady-state Mac unzip step goes (IV_REPLAY=<step> in iv2_unzip.decode_spec): the step's real rows (tokens, slots,
positions) and both head calls are replayed n times back to back (sync only around the batch), first as they are, then with one
kernel group skipped at a time (the engine's shader libraries wrapped in a proxy that makes the named kernels no-ops; the head
matmul through iv2_metal.ABL = "headmm"). Replays rewrite the same cache positions with the same values, so they are idempotent;
skipped runs compute garbage that is never used. The drop in ms per replay = that group's GPU time (sync-free, fixed rows).
Prints IV2_REPLAY {json} and exits."""
import json, sys, time
import torch

GROUPS = {
    "gemm": lambda k: k.startswith("gemm") or k.startswith("mpp"),
    "attn": lambda k: k.startswith("attn"),
    "qkv_post": lambda k: k.startswith("qkv_post"),
    "res_norm": lambda k: k.startswith("res_norm"),
    "gu_silu": lambda k: k.startswith("gu_silu"),
    "embed_norm": lambda k: k in ("embed8", "norm8"),
}


class _Skip:
    def __init__(self, lib, skip):
        self._lib, self._skip = lib, skip

    def __getattr__(self, k):
        f = getattr(self._lib, k)
        if callable(f) and self._skip(k):
            return lambda *a, **kw: None
        return f


def replay(e, run, rows, tokens, step, n=20):
    import iv2_metal as IM
    MK = e.MK
    libs0, lib00, lt0 = list(e.libs), e.lib0, MK.lib_t
    mpp0 = getattr(e, "_mppk", None)                 # IV_MPP8: the neural-accelerator GEMM library

    def install(skip):
        e.libs = [_Skip(L, skip) for L in libs0] if skip else list(libs0)
        e.lib0 = _Skip(lib00, skip) if skip else lib00
        t = lt0()
        MK.lib_t = (lambda: _Skip(t, skip)) if skip else lt0
        if mpp0 is not None:
            e._mppk = _Skip(mpp0, skip) if skip else mpp0

    def timed():
        for _ in range(3):
            run()
        torch.mps.synchronize(); t0 = time.perf_counter()
        for _ in range(n):
            run()
        torch.mps.synchronize()
        return (time.perf_counter() - t0) / n * 1e3

    res = {}
    install(None); res["full"] = timed()
    for g, f in GROUPS.items():
        install(f); res["skip_" + g] = timed()
    install(None)
    ab = IM.ABL
    IM.ABL = "headmm"; res["skip_head_matmul"] = timed()
    IM.ABL = "cdf"; res["skip_head_cdf"] = timed()     # the CDF / search kernel and its packed-vocabulary index ops
    IM.ABL = ab
    out = dict(step=step, rows=rows, tokens=tokens, n=n, ms_full=round(res["full"], 3),
               ms_by_group={k[5:]: round(res["full"] - v, 3) for k, v in res.items() if k.startswith("skip_")})
    g = out["ms_by_group"]
    g["layer_gemm"] = round(g["gemm"] - g["head_matmul"], 3)        # "gemm" includes the head's packed-vocabulary GEMM (_head16)
    out["ms_other"] = round(res["full"] - sum(v for k, v in g.items() if k not in ("gemm",)), 3)   # host, torch ops, launches
    print("IV2_REPLAY", json.dumps(out), flush=True)
    sys.exit(0)
