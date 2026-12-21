"""c3 cost probe (report 01c Sec. 2.1 group model; per-model step costs for the Sec. 2.2 router), one H100, no training.

Engine: engine_intv3.IntV3Engine on an int-v3 file, caches for SLOTS + 1 slots x (4,096 + 2 + 7) positions, ring_rows 256 (as
EngineCoder for ilogs-gpu-v17.6-s4k). Realistic fill: 8 real 4,096-token PairLogs residual segments are prefilled into slots 0-7
(256-row calls), every other slot's KV is a copy; slot s sits at position p_s uniform in [64, 4,056]. Packed vocabulary (v17.5
vpack) with PRESENT random present ids (rate_pairlogs 64 MB: 67K present). Every timed function is one CUDA graph; median of 3 x 10
replays (CUDA events).

Timed, all at SLOTS slots:
  fwd_r{r}      eng.forward over SLOTS x r rows (r = 1: one heavy group update per slot; r = 2: today's R + K rows; r = 4/8/16: a
                heavy update that ingests the B decoded rows of a group, the "stale hidden" design)
  step_r2       forward + packed head (K = 1024) + fused CDF bounds of every row + decode of one row per slot: today's verify step
                without drafter / GpuRange bookkeeping (calibrates against the engine profile, moe/step_rate_*.json)
  drop_layer_i  step_r2 with stored layer i removed (per-layer cost; any layer drop is ref - sum of its layers' savings)
  local_*       one group-model local step per slot (1 row each): embed lookup (int8 table [P, w]) + group-vector add, L layers of
                width w (int8 GEMMs qkv / o / gate-up / down via engine_int.igemm_rq, _norm8 rms quant, local attention over a
                16-key per-slot cache in fp16 torch, SiLU requant in torch), (w = 512: a 512 -> 256 int8 projection), tied low-rank
                head: _ihead8 with K = 256 over the P packed rows, then the fused CDF decode (decode_fused: block prefix, block
                search, in-block search, interval) and a range-coder state update. Also the head + decode alone at K = 1024 (today's).
Not exact, not trained: shapes, kernels and launches are representative; weights are random int8.
Run: .venv/bin/python -P data/benchmarks/c3/cost_probe.py NAME INT_FILE MODEL_DIR OUT.json [--full] [--win-cap W]
  --full: also r = 1/4/8/16 forwards, layer drops and the local decoder variants (the reference model)."""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch
import triton

ROOT = Path(__file__).absolute().parents[3]
sys.path.insert(0, str(ROOT))
ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("int_file"); ap.add_argument("model_dir"); ap.add_argument("out")
ap.add_argument("--full", action="store_true"); ap.add_argument("--win-cap", type=int, default=0)
ap.add_argument("--slots", type=int, default=2007); ap.add_argument("--present", type=int, default=67087)
A = ap.parse_args()
if A.win_cap:  # same weights, every window > cap capped (an unhealed speed probe, as intv3_ref.win_list)
    cfg0 = json.load(open(os.path.join(A.model_dir, "config.json")))
    os.environ["ILOGS_WIN_LIST"] = ",".join(str(min(int(w), A.win_cap) if int(w) else A.win_cap) for w in cfg0["ilogs_windows"])

from ilogs.engine import intv2_coder as IC
from ilogs.engine import vllm_coder as vc  # noqa: E402
from ilogs.engine import intv3 as E3  # noqa: E402
from ilogs.engine.intv3 import IntV3Engine  # noqa: E402
from ilogs.engine.qwen3 import tiles_for  # noqa: E402
from ilogs.engine.int_kernels import igemm_rq  # noqa: E402
from ilogs.engine.intv2_fused import _norm8  # noqa: E402

SEG, SPEC = 4096, 7
S = A.slots
dev = "cuda"


def timeit(g, n=10, reps=3):
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n):
            g.replay()
        b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) / n)
    return float(np.median(ts))


def graph(fn):
    s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s_)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def tg(fn):
    g = graph(fn)
    t = timeit(g)
    del g
    return t


def main():
    cfg = json.load(open(os.path.join(A.model_dir, "config.json")))
    t0 = time.time()
    eng = IntV3Engine(A.int_file, S + 1, SEG + 2 + SPEC, cfg, windows=None, ring_rows=256)
    IC.install_fused(vc)
    res = dict(doc=__doc__, name=A.name, int=A.int_file, slots=S, win=[w[0] if w else 0 for w in eng.win], layers=len(eng.layers),
               win_cap=A.win_cap, gpu=torch.cuda.get_device_name(0), job=os.environ.get("SLURM_JOB_ID"),
               env={k: v for k, v in os.environ.items() if k.startswith("ILOGS_")})
    z = np.load("/data20/chandan.singh/runs/specx/streams/pairlogs_32_4096.npz")
    y, sg = z["y"].astype(np.int64), z["seg"]
    real = [y[sg == k] for k in range(40, 48)]  # 8 full 4,096-token segments
    real = [np.where(r >= eng.V, 0, r) for r in real]
    eos = 151643
    for k, s_ in enumerate(real):
        ids = torch.from_numpy(np.concatenate([[eos], s_[:SEG - 1]]).astype(np.int64)).to(dev)
        for a in range(0, len(ids), 256):
            n = min(256, len(ids) - a)
            rs, rp, tl_ = tiles_for([k], [a], [n], qt=16)
            eng.forward(ids[a:a + n], rs, rp, tl_, qt=16)
    for s in range(8, S + 1):
        for i in range(len(eng.kc)):
            eng.kc[i][s].copy_(eng.kc[i][s % 8]); eng.vc[i][s].copy_(eng.vc[i][s % 8])
            if eng.km[i] is not None:
                eng.km[i][s].copy_(eng.km[i][s % 8]); eng.ke[i][s].copy_(eng.ke[i][s % 8])
    torch.cuda.synchronize()
    res["fill_s"] = round(time.time() - t0, 1)
    g = torch.Generator().manual_seed(0)
    present = torch.zeros(eng.V, dtype=torch.bool)
    present[torch.randperm(eng.V, generator=g)[:A.present]] = True
    present[torch.from_numpy(np.unique(np.concatenate(real)))] = True
    eng.set_pack(present.numpy())
    P = eng.VL
    res["P"] = P
    rng = np.random.default_rng(0)
    pos_all = rng.integers(64, SEG - 40, S)
    CH = 6144
    lgbuf = torch.empty(max(CH, S), P, dtype=torch.int32, device=dev)

    def build(r, pos=None):
        pos = pos_all if pos is None else pos
        rs, rp, tl_ = tiles_for(list(range(S)), [int(p) for p in pos], [r] * S, qt=16)
        toks = torch.from_numpy(np.concatenate([real[s % 8][p:p + r] for s, p in zip(range(S), pos)]).astype(np.int64)).to(dev)
        qt = max(8, min(r, 16))
        M = S * r
        dn = torch.cat([toks[1:], toks[:1]])
        per = max(1, CH // r) * r
        chunks = [(a, min(M, a + per)) for a in range(0, M, per)]
        sel = [torch.arange(0, b - a, r, device=dev) for a, b in chunks]
        w = torch.full((S,), 1 << 30, dtype=torch.int64, device=dev)
        pp = torch.from_numpy(rng.integers(0, 1 << 30, S)).to(dev)
        st = dict(h=None)

        def fwd():
            st["h"] = eng.forward(toks, rs, rp, tl_, qt=qt)

        def ver():
            h = st["h"]; k = 0
            for (a, b), si in zip(chunks, sel):
                lg = eng.logits(h[a:b], out=lgbuf[:b - a])
                vc.bounds_rows_block(lg, dn[a:b])
                n = si.numel()
                vc.decode_rows_sel(lg, si, w[k:k + n], pp[k:k + n]); k += n
        return fwd, ver

    def row(key, fn):
        torch.cuda.empty_cache()
        try:
            res[key] = round(tg(fn), 4)
        except torch.OutOfMemoryError as e:
            res[key] = f"OOM {str(e)[:100]}"
        print(key, res[key], flush=True)

    fwd2, ver2 = build(2)
    row("fwd_r2_ms", fwd2)
    row("step_r2_ms", lambda: (fwd2(), ver2()))
    fwd1, ver1 = build(1)
    row("fwd_r1_ms", fwd1)
    row("step_r1_ms", lambda: (fwd1(), ver1()))
    if A.full:
        for r in (4, 8, 16):
            f, _ = build(r)
            row(f"fwd_r{r}_ms", f)
            del f
        # per-layer cost: step_r2 without stored layer i
        keys = ("layers", "win", "ring", "hk", "kc", "vc", "km", "ke")
        full = {k: list(getattr(eng, k)) for k in keys}
        for i in range(len(full["layers"])):
            for k in keys:
                setattr(eng, k, [v for j, v in enumerate(full[k]) if j != i])
            row(f"drop_layer_{i}_step_r2_ms", lambda: (fwd2(), ver2()))
        for k in keys:
            setattr(eng, k, full[k])
        local(eng, res, P, row)
    out = Path(A.out); out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)


def local(eng, res, P, row):
    """Group-model local step per slot (1 row per slot), widths 256 / 512, 1-2 layers, rank-256 tied head over P rows + decode."""
    I8 = dict(dtype=torch.int8, device=dev)
    i32 = lambda *s: torch.full(s, 1 << 14, dtype=torch.int32, device=dev)  # noqa: E731
    sh32 = lambda *s: torch.full(s, 20, dtype=torch.int32, device=dev)  # noqa: E731
    rnd8 = lambda *s: torch.randint(-100, 100, s, **I8)  # noqa: E731
    B = 16
    BM, BN, BK, nw, ns = E3.HEAD8_CFG
    nt = triton.cdiv(P, BN)
    lg = torch.empty(S, P, dtype=torch.int32, device=dev)
    tmx = torch.empty(S, nt, dtype=torch.int32, device=dev)
    hw = rnd8(P, 256); hm = i32(P)
    hr = torch.full((S,), 1 << 14, dtype=torch.int64, device=dev); hsh = torch.full((S,), 20, dtype=torch.int64, device=dev)
    width = torch.full((S,), 1 << 30, dtype=torch.int64, device=dev)
    rng = np.random.default_rng(1)
    posn = torch.from_numpy(rng.integers(0, 1 << 30, S)).to(dev)
    tokp = torch.randint(0, P, (S,), device=dev)
    cdf_ok = dict(v=True)

    def head256(x8):
        E3._ihead8[(triton.cdiv(S, BM), nt)](x8, hw, hm, hr, hsh, lg, tmx, S, P, 256, BM=BM, BN=BN, BK=BK, WMAX=1, num_warps=nw,
                                             num_stages=ns, VM=hm, HASM=0)
        eng.last, eng.last_tmax, eng.pref = lg, tmx, None

    st = dict(low=torch.zeros(S, dtype=torch.int64, device=dev))

    def decode():
        tok, lo, hi = vc.decode_rows_block(lg, width, posn)
        # range-coder state update (GpuRange-like: new low / width, renormalization shift)
        nw_ = ((hi - lo) * (width >> 16)).clamp(min=1)
        st["low"] = st["low"] + lo * (width >> 16)
        sh = (32 - torch.log2(nw_.double()).floor().long()).clamp(min=0)
        st["low"] = (st["low"] << sh) & ((1 << 62) - 1)
        return tok

    # today's head (K = 1024) + decode at S rows, and the K = 256 head alone
    h1024 = torch.randint(-2 ** 20, 2 ** 20, (S, 1024), dtype=torch.int64, device=dev)
    row("head1024_P_ms", lambda: eng.logits(h1024, out=lg))
    row("head1024_P_decode_ms", lambda: (eng.logits(h1024, out=lg), decode()))
    x8h = rnd8(S, 256)
    row("head256_P_ms", lambda: head256(x8h))
    row("decode_ms", lambda: (head256(x8h), decode()))
    res["decode_only_ms"] = round(res["decode_ms"] - res["head256_P_ms"], 4)
    for w in (256, 512):
        nh, hd = w // 128, 128
        emb = rnd8(P, w)
        gvec = torch.randint(-2 ** 12, 2 ** 12, (S, w), dtype=torch.int32, device=dev)
        G = torch.full((w,), 1 << 12, dtype=torch.int32, device=dev)
        LW = [dict(qkv=(rnd8(3 * w, w), i32(3 * w), sh32(3 * w)), o=(rnd8(w, w), i32(w), sh32(w)),
                   gu=(rnd8(8 * w, w), i32(8 * w), sh32(8 * w)), down=(rnd8(w, 4 * w), i32(w), sh32(w)),
                   kc=torch.zeros(S, nh, B, hd, dtype=torch.float16, device=dev), vc=torch.zeros(S, nh, B, hd, dtype=torch.float16, device=dev))
              for _ in range(2)]
        proj = (rnd8(256, w), i32(256), sh32(256))
        x8 = torch.empty(S, w, dtype=torch.int8, device=dev)
        rs = torch.empty(S, dtype=torch.int32, device=dev); rs0 = torch.empty_like(rs)
        j = 7  # position in the group (keys 0..j valid)
        msk = torch.zeros(B, device=dev, dtype=torch.float16); msk[j + 1:] = float("-inf")

        def layer(x, p):
            _norm8[(S,)](x, x, G, x8, rs, rs0, w, HAS_Y=False, BLOCK=w)
            qkv = igemm_rq(x8, p["qkv"][0], rs, rs0, p["qkv"][1], p["qkv"][2], cfg=(128, 64, 128))
            q, k, v = (qkv.view(S, 3, nh, hd).to(torch.float16) * (1.0 / 4096)).unbind(1)
            p["kc"][:, :, j].copy_(k); p["vc"][:, :, j].copy_(v)
            sc = torch.matmul(q.unsqueeze(2), p["kc"].transpose(2, 3)) * (hd ** -0.5) + msk
            o = torch.matmul(torch.softmax(sc.float(), -1).to(torch.float16), p["vc"]).reshape(S, w)
            a8 = (o * 64).round().clamp(-127, 127).to(torch.int8)
            x = x + igemm_rq(a8, p["o"][0], rs, rs0, p["o"][1], p["o"][2], cfg=(128, 64, 128))
            _norm8[(S,)](x, x, G, x8, rs, rs0, w, HAS_Y=False, BLOCK=w)
            gu = igemm_rq(x8, p["gu"][0], rs, rs0, p["gu"][1], p["gu"][2], cfg=(128, 64, 128))
            gg, uu = gu.view(S, 2, 4 * w).unbind(1)
            d8 = (torch.nn.functional.silu(gg.float() * (1.0 / 4096)) * uu.float() * (1.0 / 64)).round().clamp(-127, 127).to(torch.int8)
            return x + igemm_rq(d8, p["down"][0], rs, rs0, p["down"][1], p["down"][2], cfg=(128, 64, 128))

        for L in (1, 2):
            def body(L=L):
                x = emb[tokp].to(torch.int32) * 64 + gvec
                for li in range(L):
                    x = layer(x, LW[li])
                _norm8[(S,)](x, x, G, x8, rs, rs0, w, HAS_Y=False, BLOCK=w)
                if w == 256:
                    return x8
                y = igemm_rq(x8, proj[0], rs, rs0, proj[1], proj[2], cfg=(128, 64, 128))
                return (y >> 8).clamp(-127, 127).to(torch.int8)
            row(f"local_w{w}_L{L}_layers_ms", body)
            row(f"local_w{w}_L{L}_step_ms", lambda body=body: (head256(body()), decode()))


if __name__ == "__main__":
    main()
