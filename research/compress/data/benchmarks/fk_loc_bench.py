"""Local-attention kernel variants for the GPU-kernel design memo, timed inside a CUDA graph (20 calls per replay, no launch
gaps; data/benchmarks/results/fk/loc_bench.json). Shapes of one steady v18.2 unzip step (2,007 one-slot tiles, rows-per-tile
histogram of the profiled step, W 64 / 128, ring caches, random K / V / q). Each variant must give the engine kernel's integers:
  engine wN   ilogs.engine.int_attn._iattn_loc at num_warps N
  aux wN      window tile of exactly W keys + a 32-key tile holding the QT - 1 overflow window keys and the sinks (the engine
              uses next_power_of_2(W + QT - 1) = 2 W window keys + a 32-key sink tile)
  auxT8 wN    aux, keys as the left MMA operand, 8 query rows (tiles with <= 4 positions; the others checked on those rows only)
Also dumps the PTX load / mma instruction mix of the engine kernel. Run: .venv/bin/python data/benchmarks/fk_loc_bench.py"""
import json, os, re, sys, time
from pathlib import Path
import torch
import triton
import triton.language as tl
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(1, str(ROOT / "data/benchmarks"))
import ilogs.engine.int_attn as IA  # noqa: E402
from ilogs.engine.qwen3 import ring_sizes  # noqa: E402

OUT = ROOT / "data/benchmarks/results/fk/loc_bench.json"
POLY = (22671, 7610, 1327)
S, NKV, NH, D, G, QT, SH, OSH = 2007, 8, 16, 128, 2, 8, 6, 16
MAXLEN = 4096 + 2 + 7


def gtime(f, reps=20, n=15):
    f(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); g.replay(); torch.cuda.synchronize(); ts.append((time.perf_counter() - t) / reps * 1e3)
    return round(sorted(ts)[n // 2], 4)


@triton.jit
def _pw(dd):
    e = dd >> 6
    f = dd & 63
    y = 32768 - ((f * (22671 - ((f * (7610 - ((f * 1327) >> 6))) >> 6))) >> 6)
    return tl.minimum(y >> 3, 4095) >> tl.minimum(e, 31)


@triton.jit
def _loc_x(QH, KC, VC, O, QE, T_SLOT, T_ROW, T_N, T_POS, W, SH, OSH, sq_m, sq_h, sv_s, sv_p, sv_h, sk_s, sk_p, sk_h, so_m, so_h,
           G: tl.constexpr, QT: tl.constexpr, RT: tl.constexpr, D: tl.constexpr, KB: tl.constexpr, NSINK: tl.constexpr, NHQ: tl.constexpr,
           BN: tl.constexpr, RING=0, T: tl.constexpr = 0):
    """Window tile of KB = W keys [start, start + KB) + a 32-key aux tile: columns 0 .. QT - 2 the overflow window keys
    start + KB + i, then the NSINK sinks (those below the window). T = 0: RT = QT G query rows as the left operand (as the
    engine); T = 1: keys as the left operand, RT rows (tiles with n <= RT / G). Same visible keys as _iattn_loc, so the same
    integer max and sums."""
    t = tl.program_id(0)
    slot = tl.load(T_SLOT + t).to(tl.int64)
    row0 = tl.load(T_ROW + t)
    n = tl.load(T_N + t)
    p0 = tl.load(T_POS + t)
    r = tl.arange(0, RT)
    qi = r // G
    kh = tl.program_id(1)
    hq = kh * G + r % G
    valid = qi < n
    qpos = p0 + qi
    d = tl.arange(0, D)
    qh = tl.load(QH + (row0 + qi)[:, None] * sq_m + hq[:, None] * sq_h + d[None, :], mask=valid[:, None], other=0)
    esh = SH - tl.load(QE + (row0 + qi) * NHQ + hq, mask=valid, other=0)
    end = p0 + n
    start = tl.maximum(p0 - W + 1, 0)
    kb = KC + slot * sk_s + kh * sk_h
    vb = VC + slot * sv_s + kh * sv_h
    kp = start + tl.arange(0, KB)
    kin = kp < end
    ia = tl.arange(0, 32)
    isov = ia < QT - 1
    sk = ia - (QT - 1)
    kpa = tl.where(isov, start + KB + ia, sk)
    kina = tl.where(isov, kpa < end, (sk < NSINK) & (sk < start))
    ci = kp
    cia = kpa
    if RING > 0:
        ci = tl.where(kp < BN, kp, BN + (tl.maximum(kp - BN, 0) % RING))
        cia = tl.where(kpa < BN, kpa, BN + (tl.maximum(kpa - BN, 0) % RING))
    if T == 0:
        k = tl.load(kb + ci[:, None] * sk_p + d[None, :], mask=kin[:, None], other=0)
        k0 = tl.load(kb + cia[:, None] * sk_p + d[None, :], mask=kina[:, None], other=0)
        v = tl.load(vb + ci[:, None] * sv_p + d[None, :], mask=kin[:, None], other=0)
        v0 = tl.load(vb + cia[:, None] * sv_p + d[None, :], mask=kina[:, None], other=0)
        s = tl.dot(qh, tl.trans(k), out_dtype=tl.int32)
        s0 = tl.dot(qh, tl.trans(k0), out_dtype=tl.int32)
        vis = (kp[None, :] <= qpos[:, None]) & ((kp[None, :] >= qpos[:, None] - W + 1) | (kp[None, :] < NSINK)) & valid[:, None] & kin[None, :]
        vis0 = (kpa[None, :] <= qpos[:, None]) & ((kpa[None, :] >= qpos[:, None] - W + 1) | (kpa[None, :] < NSINK)) & valid[:, None] & kina[None, :]
        s = tl.where(vis, s, -2147483647)
        s0 = tl.where(vis0, s0, -2147483647)
        m = tl.maximum(tl.max(s, 1), tl.max(s0, 1))
        hid = s == -2147483647
        xd = m[:, None] - tl.where(hid, m[:, None], s)
        p = tl.where(hid, 0, _pw(tl.where(esh[:, None] >= 0, xd >> tl.maximum(esh, 0)[:, None], xd << tl.maximum(-esh, 0)[:, None])))
        hid0 = s0 == -2147483647
        xd0 = m[:, None] - tl.where(hid0, m[:, None], s0)
        ps = tl.where(hid0, 0, _pw(tl.where(esh[:, None] >= 0, xd0 >> tl.maximum(esh, 0)[:, None], xd0 << tl.maximum(-esh, 0)[:, None])))
        l = tl.sum(p, 1) + tl.sum(ps, 1)
        ah = tl.dot((p >> 6).to(tl.int8), v, out_dtype=tl.int32)
        ah = tl.dot((ps >> 6).to(tl.int8), v0, ah, out_dtype=tl.int32)
        al = tl.dot((p & 63).to(tl.int8), v, out_dtype=tl.int32)
        al = tl.dot((ps & 63).to(tl.int8), v0, al, out_dtype=tl.int32)
        acc = (ah.to(tl.int64) * 64 + al.to(tl.int64)) << OSH
        l64 = tl.maximum(l, 1).to(tl.int64)[:, None]
        mag = tl.where(acc < 0, -acc, acc)
        num = mag + l64 // 2
        q = tl.floor(num.to(tl.float64) * (1.0 / tl.maximum(l, 1).to(tl.float64))[:, None]).to(tl.int64)
        rr = num - q * l64
        q = tl.where(rr >= l64, q + 1, tl.where(rr < 0, q - 1, q))
        o = tl.where(acc < 0, -q, q)
        tl.store(O + (row0 + qi)[:, None] * so_m + hq[:, None] * so_h + d[None, :], o.to(tl.int32), mask=valid[:, None])
    else:
        k = tl.load(kb + ci[:, None] * sk_p + d[None, :], mask=kin[:, None], other=0)
        k0 = tl.load(kb + cia[:, None] * sk_p + d[None, :], mask=kina[:, None], other=0)
        vt = tl.load(vb + ci[None, :] * sv_p + d[:, None], mask=kin[None, :], other=0)
        v0t = tl.load(vb + cia[None, :] * sv_p + d[:, None], mask=kina[None, :], other=0)
        qt_ = tl.trans(qh)
        s = tl.dot(k, qt_, out_dtype=tl.int32)
        s0 = tl.dot(k0, qt_, out_dtype=tl.int32)
        vis = (kp[:, None] <= qpos[None, :]) & ((kp[:, None] >= qpos[None, :] - W + 1) | (kp[:, None] < NSINK)) & valid[None, :] & kin[:, None]
        vis0 = (kpa[:, None] <= qpos[None, :]) & ((kpa[:, None] >= qpos[None, :] - W + 1) | (kpa[:, None] < NSINK)) & valid[None, :] & kina[:, None]
        s = tl.where(vis, s, -2147483647)
        s0 = tl.where(vis0, s0, -2147483647)
        m = tl.maximum(tl.max(s, 0), tl.max(s0, 0))
        hid = s == -2147483647
        xd = m[None, :] - tl.where(hid, m[None, :], s)
        p = tl.where(hid, 0, _pw(tl.where(esh[None, :] >= 0, xd >> tl.maximum(esh, 0)[None, :], xd << tl.maximum(-esh, 0)[None, :])))
        hid0 = s0 == -2147483647
        xd0 = m[None, :] - tl.where(hid0, m[None, :], s0)
        ps = tl.where(hid0, 0, _pw(tl.where(esh[None, :] >= 0, xd0 >> tl.maximum(esh, 0)[None, :], xd0 << tl.maximum(-esh, 0)[None, :])))
        l = tl.sum(p, 0) + tl.sum(ps, 0)
        ah = tl.dot(vt, (p >> 6).to(tl.int8), out_dtype=tl.int32)
        ah = tl.dot(v0t, (ps >> 6).to(tl.int8), ah, out_dtype=tl.int32)
        al = tl.dot(vt, (p & 63).to(tl.int8), out_dtype=tl.int32)
        al = tl.dot(v0t, (ps & 63).to(tl.int8), al, out_dtype=tl.int32)
        acc = (ah.to(tl.int64) * 64 + al.to(tl.int64)) << OSH
        l64 = tl.maximum(l, 1).to(tl.int64)[None, :]
        mag = tl.where(acc < 0, -acc, acc)
        num = mag + l64 // 2
        q = tl.floor(num.to(tl.float64) * (1.0 / tl.maximum(l, 1).to(tl.float64))[None, :]).to(tl.int64)
        rr = num - q * l64
        q = tl.where(rr >= l64, q + 1, tl.where(rr < 0, q - 1, q))
        o = tl.where(acc < 0, -q, q)
        tl.store(O + (row0 + qi)[None, :] * so_m + hq[None, :] * so_h + d[:, None], o.to(tl.int32), mask=valid[None, :])


def ptx_mix(fn):
    try:
        mix = {}
        for dc in fn.device_caches.values():
            for kern in dc[0].values():
                ptx = kern.asm.get("ptx", "")
                for pat in (r"\bmma\.sync[\w.]*", r"\bldmatrix[\w.]*", r"\bld\.global[\w.]*", r"\bst\.global[\w.]*", r"\bld\.shared[\w.]*", r"\bst\.shared[\w.]*",
                            r"\bcp\.async[\w.]*", r"\bdiv\.[\w.]*", r"\bmul\.\w+\.s64", r"\bmul\.wide[\w.]*"):
                    for m_ in re.findall(pat, ptx):
                        mix[m_] = mix.get(m_, 0) + 1
                mix["lines"] = mix.get("lines", 0) + ptx.count("\n")
        return mix
    except Exception as ex:  # noqa: BLE001
        return dict(error=repr(ex)[:200])


hist = torch.tensor([0, 1227, 329, 291, 2, 4, 1, 2, 151], dtype=torch.float)
res = dict(job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"), cases=[])
for W in (64, 128):
    torch.manual_seed(0)
    ring = ring_sizes([W], 256, MAXLEN)[0]
    kc = torch.randint(-127, 128, (S + 1, 64 + ring, NKV, D), dtype=torch.int8, device="cuda")
    vc = torch.randint_like(kc, -127, 128)
    n = torch.multinomial(hist, S, replacement=True).to(torch.int32)
    p0 = torch.randint(0, 4096 - 8, (S,), dtype=torch.int32)
    row0 = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.int32), n[:-1]]), 0).to(torch.int32)
    tiles = torch.stack([torch.arange(S, dtype=torch.int32), row0, n, p0]).cuda()
    M = int(n.sum())
    q8 = torch.randint(-3, 4, (M, NH, D), dtype=torch.int8, device="cuda")
    qe = torch.randint(0, 4, (M, NH), dtype=torch.int32, device="cuda")
    ref = IA.iattn_loc(q8, kc, vc, tiles, SH, OSH, G, QT, W, 4, ring, POLY, qe)
    small = torch.repeat_interleave(n.long() <= 4, n.long()).cuda()
    r = dict(W=W, rows=M, ring=ring, tiles_le4=float((n <= 4).float().mean()))
    obuf = torch.zeros_like(ref)
    for w in (1, 2, 4):
        f = lambda w=w: IA.iattn_loc(q8, kc, vc, tiles, SH, OSH, G, QT, W, 4, ring, POLY, qe, warps=w)  # noqa: E731
        try:
            o = f(); r[f"engine_w{w}"] = dict(ms=gtime(f), same=bool(torch.equal(o, ref)))
        except Exception as ex:  # noqa: BLE001
            r[f"engine_w{w}"] = dict(error=repr(ex)[:200])
    for name, T, RT in (("aux", 0, QT * G), ("auxT8", 1, 8), ("auxT16", 1, 16)):
        for w in (1, 2, 4):
            def f(w=w, T=T, RT=RT):
                _loc_x[(S, NKV)](q8, kc, vc, obuf, qe, tiles[0], tiles[1], tiles[2], tiles[3], W, SH, OSH, q8.stride(0), q8.stride(1),
                                 vc.stride(0), vc.stride(1), vc.stride(2), kc.stride(0), kc.stride(1), kc.stride(2), obuf.stride(0), D,
                                 G=G, QT=QT, RT=RT, D=D, KB=W, NSINK=4, NHQ=NH, BN=64, RING=ring, T=T, num_warps=w, num_stages=1)
            try:
                obuf.zero_(); f()
                same = bool(torch.equal(obuf[small], ref[small])) if RT < QT * G else bool(torch.equal(obuf, ref))
                r[f"{name}_w{w}"] = dict(ms=gtime(f), same=same)
            except Exception as ex:  # noqa: BLE001
                r[f"{name}_w{w}"] = dict(error=repr(ex)[:200])
    r["zeros_o_ms"] = gtime(lambda: torch.zeros_like(ref))
    print(r, flush=True); res["cases"].append(r)
    del kc, vc; torch.cuda.empty_cache()
res["ptx_engine_loc"] = ptx_mix(IA._iattn_loc)
res["ptx_loc_x"] = ptx_mix(_loc_x)
print(res["ptx_engine_loc"], flush=True)
OUT.write_text(json.dumps(res, indent=1) + "\n")
