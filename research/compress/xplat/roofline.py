"""Roofline of a Mac decode (xplat/iv2_unzip.py --spec log): per 512-step trace window of the steady phase, the bytes a step must
read against the measured ms per step.

Bytes per step (int-v3, K8/V8 cache, B slots alive, mean position n per slot, layer list from the model):
  global layer, per slot:  8 KV heads x n x (128 K + 128 V + 4 scale) bytes   (dense; "sparse": K + scale + alive share of V)
  windowed layer, per slot: 8 x (W + sinks) x 260 bytes
  weights: the fp16 GEMM copies (2 bytes per weight) + the fp16 head (V x 1024 x 2), once per step
The steady phase has slots at positions spread over 0 .. S, so n = S / 2 on average (n is linear in the bytes, so the mean works).
Bandwidth: --gbps (measured 520 GB/s on the M5 Max with a streaming copy).

    python xplat/roofline.py <decode json> <model.safetensors> [--gbps 520] [--alive 0.12]
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("model")
    ap.add_argument("--gbps", type=float, default=520.0)
    ap.add_argument("--alive", type=float, default=0.12, help="share of keys with a nonzero P in a grouped global block (probe: ~0.1 at 8K+)")
    ap.add_argument("--segment", type=int, default=32768)
    a = ap.parse_args()
    from safetensors import safe_open
    with safe_open(a.model, "pt") as f:
        meta = json.loads(f.metadata()["ilogs"])
        shapes = {k: f.get_slice(k).get_shape() for k in f.keys()}
    win = meta.get("windows") or meta.get("win")
    L = sum(1 for k in shapes if k.endswith(".qkv.w") or k.endswith(".qkv.w0"))
    nw = 0
    params = 0
    for k, s in shapes.items():
        if k.split(".")[-1].startswith("w") and len(s) == 2 and not k.startswith("head"):
            params += s[0] * s[1]
    V = shapes["head.w"][0]
    r = json.load(open(a.log))
    b = r["summary"]["batches"][0]
    tr = b["trace"]
    steady_end = b.get("steady_steps") or tr[-1][0]
    # layer kinds from the int file's windows (None = global); fall back to the v15.3 layout
    import iv2
    m = iv2.load_model(a.model, "cpu")
    glob = sum(1 for w in m.win if w is None); ring = [w for w in m.win if w is not None]
    wbytes = 2 * params + 2 * V * 1024
    out = []
    prev = None
    for x in tr:
        if prev is not None and x[0] <= steady_end:
            ms = 1000 * (x[1] - prev[1]) / (x[0] - prev[0])
            slots = x[2]
            n = (x[5] + prev[5]) / 2 if len(x) > 5 and len(prev) > 5 else a.segment / 2   # mean position (traced) or S / 2
            g_dense = glob * slots * 8 * n * 260
            g_sparse = glob * slots * 8 * n * (132 + a.alive * 128)
            rg = sum(slots * 8 * (w[0] + w[1]) * 260 for w in ring)
            dense = (g_dense + rg + wbytes) / 1e9; sparse = (g_sparse + rg + wbytes) / 1e9
            out.append(dict(step=x[0], ms=round(ms, 2), slots=slots, gb_dense=round(dense, 2), gb_sparse=round(sparse, 2),
                            roof_dense_ms=round(1000 * dense / a.gbps, 2), roof_sparse_ms=round(1000 * sparse / a.gbps, 2)))
        prev = x
    if not out:
        sys.exit("no steady-phase trace windows")
    ms = sum(o["ms"] for o in out) / len(out)
    rd = sum(o["roof_dense_ms"] for o in out) / len(out); rs = sum(o["roof_sparse_ms"] for o in out) / len(out)
    res = dict(log=a.log, model=os.path.basename(os.path.dirname(a.model)), layers=len(m.win), global_layers=glob, windowed=len(ring),
               weight_gb=round(wbytes / 1e9, 2), steady_windows=len(out), mean_ms=round(ms, 2), roof_dense_ms=round(rd, 2),
               roof_sparse_ms=round(rs, 2), pct_dense=round(100 * rd / ms, 1), pct_sparse=round(100 * rs / ms, 1), gbps=a.gbps, windows=out)
    print(json.dumps({k: v for k, v in res.items() if k != "windows"}))
    return res


if __name__ == "__main__":
    main()
