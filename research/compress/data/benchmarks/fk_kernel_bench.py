"""Kernel microbenchmarks for the GPU-kernel design memo (one H100; data/benchmarks/results/fk/kernel_bench.json).

At one steady unzip step's shapes of v18.2 at 4K (2,007 one-slot tiles, 3,010 rows, rows-per-tile histogram of the profiled
step; random K / V / q, the model's own weights for the GEMMs):
  loc      where the one-pass local attention kernel's time goes (bench copies of _iattn_loc cut after: loads, QK dots, P, P.V
           dots, full) and two exact variants checked against the engine kernel: MERGE (the sinks ride in the spare columns of
           the window tile: no sink tile, no sink dots) and T8 (keys as the left MMA operand, 8 query rows: tiles with <= 4 positions)
  long     _iattn on W 1,024 / 2,048 with position-major and head-major K / V, with dense and peaked P, with and without the
           per-key V mask (ILOGS_IATT_VKEY)
  gemm     the MLP gu kernel with and without its epilogue, qkv / o / down, torch._int_mm (cuBLAS int8) and fp16 matmul as
           references, in TMAC/s
  head     _ihead8 tile sweep at 3,010 rows over P packed ids
Run: .venv/bin/python data/benchmarks/fk_kernel_bench.py [INT_MODEL]"""
import json, os, sys
from pathlib import Path
import torch
import triton
import triton.language as tl
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(1, str(ROOT / "data/benchmarks"))
import ilogs.engine.int_attn as IA  # noqa: E402
import ilogs.engine.intv3 as E3  # noqa: E402
from ilogs.engine.int_kernels import _igemm_rq, igemm_rq  # noqa: E402
from ilogs.engine.qwen3 import ring_sizes  # noqa: E402
from iattn_check import timed  # noqa: E402

INT = sys.argv[1] if len(sys.argv) > 1 else "/data20/chandan.singh/models/ilogs-int-v3-pair_v26p4096/model.safetensors"
OUT = ROOT / "data/benchmarks/results/fk/kernel_bench.json"
POLY = (22671, 7610, 1327)
S, NKV, NH, D, G, QT, SH, OSH = 2007, 8, 16, 128, 2, 8, 6, 16
MAXLEN = 4096 + 2 + 7
RES = dict(job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"))


def save():
    OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps(RES, indent=1) + "\n")


@triton.jit
def _loc_p(QH, KC, VC, O, QE, T_SLOT, T_ROW, T_N, T_POS, W, SH, OSH, C1, C2, C3, sq_m, sq_h, sv_s, sv_p, sv_h, sk_s, sk_p, sk_h,
           so_m, so_h, G: tl.constexpr, QT: tl.constexpr, D: tl.constexpr, KB: tl.constexpr, NSINK: tl.constexpr, NHQ: tl.constexpr,
           BN: tl.constexpr, RING=0, STAGE: tl.constexpr = 5, MERGE: tl.constexpr = 0):
    """_iattn_loc (DIVM 3, HPP 1) cut after STAGE (1 loads, 2 QK dots + max, 3 P, 4 P.V dots, 5 full); MERGE: sinks in the
    last NSINK columns of the window tile (KB - (W + QT - 1) >= NSINK), no sink tile."""
    t = tl.program_id(0)
    slot = tl.load(T_SLOT + t).to(tl.int64)
    row0 = tl.load(T_ROW + t)
    n = tl.load(T_N + t)
    p0 = tl.load(T_POS + t)
    R: tl.constexpr = QT * G
    r = tl.arange(0, R)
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
    i = tl.arange(0, KB)
    if MERGE:
        iss = i >= KB - NSINK
        ks_ = i - (KB - NSINK)
        kp = tl.where(iss, ks_, start + i)
        kin = tl.where(iss, ks_ < start, kp < end)
    else:
        kp = start + i
        kin = kp < end
    ci = kp
    if RING > 0:
        ci = tl.where(kp < BN, kp, BN + (tl.maximum(kp - BN, 0) % RING))
    k = tl.load(kb + ci[:, None] * sk_p + d[None, :], mask=kin[:, None], other=0)
    v = tl.load(vb + ci[:, None] * sv_p + d[None, :], mask=kin[:, None], other=0)
    oo = O + (row0 + qi)[:, None] * so_m + hq[:, None] * so_h + d[None, :]
    if MERGE == 0:
        ks = tl.arange(0, 32)
        sin = (ks < NSINK) & (ks < start)
        k0 = tl.load(kb + ks[:, None] * sk_p + d[None, :], mask=sin[:, None], other=0)
        v0 = tl.load(vb + ks[:, None] * sv_p + d[None, :], mask=sin[:, None], other=0)
    if STAGE == 1:
        z = tl.sum(k.to(tl.int32), 0) + tl.sum(v.to(tl.int32), 0)
        if MERGE == 0:
            z += tl.sum(k0.to(tl.int32), 0) + tl.sum(v0.to(tl.int32), 0)
        tl.store(oo, qh.to(tl.int32) + z[None, :], mask=valid[:, None])
        return
    s = tl.dot(qh, tl.trans(k), out_dtype=tl.int32)
    vis = (kp[None, :] <= qpos[:, None]) & ((kp[None, :] >= qpos[:, None] - W + 1) | (kp[None, :] < NSINK)) & valid[:, None]
    if MERGE:
        vis = vis & kin[None, :]
    s = tl.where(vis, s, -2147483647)
    m = tl.max(s, 1)
    if MERGE == 0:
        s0 = tl.dot(qh, tl.trans(k0), out_dtype=tl.int32)
        s0 = tl.where(sin[None, :] & (ks[None, :] <= qpos[:, None]) & valid[:, None], s0, -2147483647)
        m = tl.maximum(m, tl.max(s0, 1))
    if STAGE == 2:
        z = tl.sum(v.to(tl.int32), 0)
        if MERGE == 0:
            z += tl.sum(v0.to(tl.int32), 0) + tl.sum(tl.sum(s0, 1), 0)
        tl.store(oo, (m + tl.sum(s, 1))[:, None] + z[None, :], mask=valid[:, None])
        return
    hid = s == -2147483647
    xd = m[:, None] - tl.where(hid, m[:, None], s)
    dd = tl.where(esh[:, None] >= 0, xd >> tl.maximum(esh, 0)[:, None], xd << tl.maximum(-esh, 0)[:, None])
    e = dd >> 6
    f = dd & 63
    y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6)
    p = tl.minimum(y >> 3, 4095) >> tl.minimum(e, 31)
    p = tl.where(hid, 0, p)
    l = tl.sum(p, 1)
    if MERGE == 0:
        hid0 = s0 == -2147483647
        xd0 = m[:, None] - tl.where(hid0, m[:, None], s0)
        dd0 = tl.where(esh[:, None] >= 0, xd0 >> tl.maximum(esh, 0)[:, None], xd0 << tl.maximum(-esh, 0)[:, None])
        e0 = dd0 >> 6
        f0 = dd0 & 63
        y0 = 32768 - ((f0 * (C1 - ((f0 * (C2 - ((f0 * C3) >> 6))) >> 6))) >> 6)
        ps = tl.minimum(y0 >> 3, 4095) >> tl.minimum(e0, 31)
        ps = tl.where(hid0, 0, ps)
        l += tl.sum(ps, 1)
    if STAGE == 3:
        z = tl.sum(v.to(tl.int32), 0)
        if MERGE == 0:
            z += tl.sum(v0.to(tl.int32), 0)
        tl.store(oo, l[:, None] + z[None, :], mask=valid[:, None])
        return
    ah = tl.dot((p >> 6).to(tl.int8), v, out_dtype=tl.int32)
    al = tl.dot((p & 63).to(tl.int8), v, out_dtype=tl.int32)
    if MERGE == 0:
        ah = tl.dot((ps >> 6).to(tl.int8), v0, ah, out_dtype=tl.int32)
        al = tl.dot((ps & 63).to(tl.int8), v0, al, out_dtype=tl.int32)
    if STAGE == 4:
        tl.store(oo, ah * 64 + al + l[:, None], mask=valid[:, None])
        return
    acc = (ah.to(tl.int64) * 64 + al.to(tl.int64)) << OSH
    l64 = tl.maximum(l, 1).to(tl.int64)[:, None]
    mag = tl.where(acc < 0, -acc, acc)
    num = mag + l64 // 2
    lf = tl.maximum(l, 1).to(tl.float64)
    q = tl.floor(num.to(tl.float64) * (1.0 / lf)[:, None]).to(tl.int64)
    rr = num - q * l64
    q = tl.where(rr >= l64, q + 1, tl.where(rr < 0, q - 1, q))
    o = tl.where(acc < 0, -q, q)
    tl.store(oo, o.to(tl.int32), mask=valid[:, None])


@triton.jit
def _loc_t(QH, KC, VC, O, QE, T_SLOT, T_ROW, T_N, T_POS, W, SH, OSH, C1, C2, C3, sq_m, sq_h, sv_s, sv_p, sv_h, sk_s, sk_p, sk_h,
           so_m, so_h, G: tl.constexpr, RT: tl.constexpr, D: tl.constexpr, KB: tl.constexpr, NSINK: tl.constexpr, NHQ: tl.constexpr,
           BN: tl.constexpr, RING=0):
    """Keys as the left MMA operand, RT query rows (RT / G positions), sinks merged: s[key, row] = K . q^T, out[d, row] = V^T . P.
    The same integers as _iattn_loc for tiles with n <= RT / G (integer sums in any order)."""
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
    qh = tl.load(QH + (row0 + qi)[:, None] * sq_m + hq[:, None] * sq_h + d[None, :], mask=valid[:, None], other=0)  # [RT, D]
    esh = SH - tl.load(QE + (row0 + qi) * NHQ + hq, mask=valid, other=0)
    end = p0 + n
    start = tl.maximum(p0 - W + 1, 0)
    kb = KC + slot * sk_s + kh * sk_h
    vb = VC + slot * sv_s + kh * sv_h
    i = tl.arange(0, KB)
    iss = i >= KB - NSINK
    ks_ = i - (KB - NSINK)
    kp = tl.where(iss, ks_, start + i)
    kin = tl.where(iss, ks_ < start, kp < end)
    ci = kp
    if RING > 0:
        ci = tl.where(kp < BN, kp, BN + (tl.maximum(kp - BN, 0) % RING))
    k = tl.load(kb + ci[:, None] * sk_p + d[None, :], mask=kin[:, None], other=0)  # [KB, D]
    vt = tl.load(vb + ci[None, :] * sv_p + d[:, None], mask=kin[None, :], other=0)  # [D, KB]
    s = tl.dot(k, tl.trans(qh), out_dtype=tl.int32)  # [KB, RT]
    vis = (kp[:, None] <= qpos[None, :]) & ((kp[:, None] >= qpos[None, :] - W + 1) | (kp[:, None] < NSINK)) & valid[None, :] & kin[:, None]
    s = tl.where(vis, s, -2147483647)
    m = tl.max(s, 0)
    hid = s == -2147483647
    xd = m[None, :] - tl.where(hid, m[None, :], s)
    dd = tl.where(esh[None, :] >= 0, xd >> tl.maximum(esh, 0)[None, :], xd << tl.maximum(-esh, 0)[None, :])
    e = dd >> 6
    f = dd & 63
    y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6)
    p = tl.minimum(y >> 3, 4095) >> tl.minimum(e, 31)
    p = tl.where(hid, 0, p)
    l = tl.sum(p, 0)
    ah = tl.dot(vt, (p >> 6).to(tl.int8), out_dtype=tl.int32)  # [D, RT]
    al = tl.dot(vt, (p & 63).to(tl.int8), out_dtype=tl.int32)
    acc = (ah.to(tl.int64) * 64 + al.to(tl.int64)) << OSH
    l64 = tl.maximum(l, 1).to(tl.int64)[None, :]
    mag = tl.where(acc < 0, -acc, acc)
    num = mag + l64 // 2
    lf = tl.maximum(l, 1).to(tl.float64)
    q = tl.floor(num.to(tl.float64) * (1.0 / lf)[None, :]).to(tl.int64)
    rr = num - q * l64
    q = tl.where(rr >= l64, q + 1, tl.where(rr < 0, q - 1, q))
    o = tl.where(acc < 0, -q, q)
    tl.store(O + (row0 + qi)[None, :] * so_m + hq[None, :] * so_h + d[:, None], o.to(tl.int32), mask=valid[None, :])


def tiles_rows(hist, pos_hi):
    n = torch.multinomial(hist, S, replacement=True).to(torch.int32)
    p0 = torch.randint(0, pos_hi, (S,), dtype=torch.int32)
    row0 = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.int32), n[:-1]]), 0).to(torch.int32)
    return torch.stack([torch.arange(S, dtype=torch.int32), row0, n, p0]).cuda(), int(n.sum())


def bench_loc():
    hist = torch.tensor([0, 1227, 329, 291, 2, 4, 1, 2, 151], dtype=torch.float)
    out = []
    for W in (64, 128):
        torch.manual_seed(0)
        ring = ring_sizes([W], 256, MAXLEN)[0]
        kc = torch.randint(-127, 128, (S + 1, 64 + ring, NKV, D), dtype=torch.int8, device="cuda")
        vc = torch.randint_like(kc, -127, 128)
        tiles, M = tiles_rows(hist, 4096 - 8)
        q8 = torch.randint(-3, 4, (M, NH, D), dtype=torch.int8, device="cuda")
        qe = torch.randint(0, 4, (M, NH), dtype=torch.int32, device="cuda")
        KB = max(16, triton.next_power_of_2(W + QT - 1))
        ref = IA.iattn_loc(q8, kc, vc, tiles, SH, OSH, G, QT, W, 4, ring, POLY, qe)
        r = dict(W=W, rows=M, KB=KB, ring=ring, ms_engine=round(timed(lambda: IA.iattn_loc(q8, kc, vc, tiles, SH, OSH, G, QT, W, 4, ring, POLY, qe), n=50), 4))
        o = torch.zeros_like(ref)

        def run(stage, merge, warps=4, o=o):
            _loc_p[(S, NKV)](q8, kc, vc, o, qe, tiles[0], tiles[1], tiles[2], tiles[3], W, SH, OSH, *POLY, q8.stride(0), q8.stride(1),
                             vc.stride(0), vc.stride(1), vc.stride(2), kc.stride(0), kc.stride(1), kc.stride(2), o.stride(0), D,
                             G=G, QT=QT, D=D, KB=KB, NSINK=4, NHQ=NH, BN=64, RING=ring, STAGE=stage, MERGE=merge, num_warps=warps, num_stages=1)
        for merge in (0, 1):
            for stage in (1, 2, 3, 4, 5):
                try:
                    o.zero_(); run(stage, merge)
                    r[f"stage{stage}_merge{merge}"] = dict(ms=round(timed(lambda: run(stage, merge), n=50), 4),
                                                           same=bool(torch.equal(o, ref)) if stage == 5 else None)
                except Exception as ex:  # noqa: BLE001
                    r[f"stage{stage}_merge{merge}"] = dict(error=repr(ex)[:300])
        r["memset_o_ms"] = round(timed(lambda: torch.zeros_like(ref), n=50), 4)
        nt = tiles[2].long()
        rowmask = torch.repeat_interleave(nt <= 4, nt)
        for RT, w in ((8, 4), (8, 2), (16, 4)):
            ot = torch.zeros_like(ref)

            def runt(ot=ot, RT=RT, w=w):
                _loc_t[(S, NKV)](q8, kc, vc, ot, qe, tiles[0], tiles[1], tiles[2], tiles[3], W, SH, OSH, *POLY, q8.stride(0), q8.stride(1),
                                 vc.stride(0), vc.stride(1), vc.stride(2), kc.stride(0), kc.stride(1), kc.stride(2), ot.stride(0), D,
                                 G=G, RT=RT, D=D, KB=KB, NSINK=4, NHQ=NH, BN=64, RING=ring, num_warps=w, num_stages=1)
            try:
                runt()
                same = bool(torch.equal(ot[rowmask], ref[rowmask])) if RT == 8 else bool(torch.equal(ot, ref))
                r[f"T{RT}_w{w}"] = dict(ms=round(timed(runt, n=50), 4), same=same, rows_checked=int(rowmask.sum()) if RT == 8 else M)
            except Exception as ex:  # noqa: BLE001
                r[f"T{RT}_w{w}"] = dict(error=repr(ex)[:300])
        print(r, flush=True); out.append(r)
        del kc, vc; torch.cuda.empty_cache()
    RES["loc"] = out; save()


def bench_long():
    hist = torch.tensor([0, 1227, 329, 291, 2, 4, 1, 2, 151], dtype=torch.float)
    out = []
    tab = torch.zeros(1, dtype=torch.int32, device="cuda")
    for W in (1024, 2048):
        torch.manual_seed(0)
        ring = ring_sizes([W], 256, MAXLEN)[0]
        L = 64 + ring
        tiles, M = tiles_rows(hist, 4096 - 8)
        qe = torch.randint(0, 4, (M, NH), dtype=torch.int32, device="cuda")
        r = dict(W=W, rows=M, ring=ring)
        scr = torch.empty(S * NKV * QT * G * (triton.cdiv(L, 64) * 64), dtype=torch.int32, device="cuda")
        base = {}
        for lay in ("pos", "head"):
            torch.manual_seed(1)
            if lay == "pos":
                kc = torch.randint(-127, 128, (S + 1, L, NKV, D), dtype=torch.int8, device="cuda")
                vc = torch.randint_like(kc, -127, 128)
            else:  # the same values, head-major storage
                kc = kc.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)
                vc = vc.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)
            for qn, qmax in (("dense", 3), ("peaked", 127)):
                torch.manual_seed(2)
                q8 = torch.randint(-qmax, qmax + 1, (M, NH, D), dtype=torch.int8, device="cuda")
                for vk in (0, 1):
                    IA.VKEY = vk
                    f = lambda: IA.iattn(q8, q8, kc, vc, tiles, tab, SH, OSH, G, QT, W=W, nsink=4, ring=ring, poly=POLY, qe=qe, scratch=scr)  # noqa: E731
                    o = f()
                    key = f"{lay}_{qn}_vkey{vk}"
                    if (qn,) not in base:
                        base[(qn,)] = o
                    r[key] = dict(ms=round(timed(f, n=30), 4), same=bool(torch.equal(o, base[(qn,)])))
                IA.VKEY = 0
        del kc, vc, scr; torch.cuda.empty_cache()
        print(r, flush=True); out.append(r)
    RES["long"] = out; save()


@triton.jit
def _gu_plain(A, W, D8, M, NI, K, sa_m, sw_n, BM: tl.constexpr, BK: tl.constexpr, DB: tl.constexpr, TWO: tl.constexpr):
    """The gu GEMM of _igemm_gu_silu_b with no epilogue (stores the low byte of ag + au): its MMA + load time. TWO = 0: g only."""
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * DB + tl.arange(0, DB)
    rk = tl.arange(0, BK)
    ag = tl.zeros([BM, DB], tl.int32)
    au = tl.zeros([BM, DB], tl.int32)
    for k in range(0, K, BK):
        kk = k + rk
        a = tl.load(A + rm[:, None] * sa_m + kk[None, :], mask=(rm[:, None] < M) & (kk[None, :] < K), other=0)
        wg = tl.load(W + rn[:, None] * sw_n + kk[None, :], mask=(rn[:, None] < NI) & (kk[None, :] < K), other=0)
        ag = tl.dot(a, tl.trans(wg), ag, out_dtype=tl.int32)
        if TWO:
            wu = tl.load(W + (NI + rn)[:, None] * sw_n + kk[None, :], mask=(rn[:, None] < NI) & (kk[None, :] < K), other=0)
            au = tl.dot(a, tl.trans(wu), au, out_dtype=tl.int32)
    tl.store(D8 + rm[:, None] * NI + rn[None, :], (ag + au).to(tl.int8), mask=(rm[:, None] < M) & (rn[None, :] < NI))


def ptx_info(fn):
    try:
        import re
        txt = []
        for dc in fn.device_caches.values():
            for kern in dc[0].values():
                txt.append(kern.asm.get("ptx", ""))
        t = "\n".join(txt)
        ops = {}
        for mm in re.findall(r"^\s*(mma\.sync[\w.]*|ldmatrix[\w.]*)", t, re.M):
            ops[mm] = ops.get(mm, 0) + 1
        return ops
    except Exception as ex:  # noqa: BLE001
        return dict(error=repr(ex)[:200])


def bench_gemm():
    eng = E3.IntV3Fast(INT, 8, 128)
    out = {}
    for M in (3010, 16384):
        torch.manual_seed(0)
        p = eng.layers[5]
        r = {}
        x8 = torch.randint(-127, 128, (M, 1024), dtype=torch.int8, device="cuda")
        a8 = torch.randint(-127, 128, (M, 2048), dtype=torch.int8, device="cuda")
        rs, rs0 = torch.ones(M, dtype=torch.int32, device="cuda"), torch.zeros(M, dtype=torch.int32, device="cuda")
        tm = lambda f, n=30: round(timed(f, n=n), 4)  # noqa: E731
        mac = lambda ms, n, k: round(M * n * k / (ms * 1e-3) / 1e12, 1)  # noqa: E731
        # qkv / o as the engine runs them (static sites)
        for site, X in (("qkv", x8), ("o", a8)):
            w = p[site + "8"][0]
            f = lambda site=site, X=X: eng._gemm(p, site, X, rs, rs0, static=True)  # noqa: E731
            f(); ms = tm(f)
            ims = tm(lambda X=X, w=w: torch._int_mm(X, w.t()))
            r[site] = dict(N=w.shape[0], K=w.shape[1], ms=ms, tmacs=mac(ms, *w.shape), int_mm_ms=ims, int_mm_tmacs=mac(ims, *w.shape))
            xh, wh = X.to(torch.float16), w.to(torch.float16).t().contiguous()
            hms = tm(lambda xh=xh, wh=wh: xh @ wh)
            r[site].update(fp16_mm_ms=hms, fp16_tmacs=mac(hms, *w.shape))
        # gu: engine kernel (EPI 1 / 0), plain two-dot and one-dot kernels
        w, mq, sh = p["gu8"]
        nI = w.shape[0] // 2; DB = 128; NB = nI // DB
        d8 = torch.empty(M, nI, dtype=torch.int8, device="cuda"); de = torch.empty(M, NB, dtype=torch.int8, device="cuda")
        BM = 64
        for epi in (1, 0):
            f = lambda epi=epi: E3._igemm_gu_silu_b[(triton.cdiv(M, BM), NB)](x8, w, rs, rs0, mq, sh, eng.sig32, d8, de, M, nI, 1024, eng.decap, x8.stride(0), w.stride(0), NB, BM=BM, BK=128, DB=DB, num_warps=8, num_stages=3, EPI=epi)  # noqa: E731
            f(); ms = tm(f); r[f"gu_epi{epi}"] = dict(ms=ms, tmacs=mac(ms, 2 * nI, 1024))
        for two in (1, 0):
            for (bm, db, nw, ns) in ((64, 128, 8, 3), (128, 128, 8, 3), (64, 128, 4, 3), (128, 64, 8, 3)):
                if two == 0 and (bm, db, nw, ns) != (64, 128, 8, 3):
                    continue
                f = lambda two=two, bm=bm, db=db, nw=nw, ns=ns: _gu_plain[(triton.cdiv(M, bm), nI // db)](x8, w, d8, M, nI, 1024, x8.stride(0), w.stride(0), BM=bm, BK=128, DB=db, TWO=two, num_warps=nw, num_stages=ns)  # noqa: E731
                f(); ms = tm(f); r[f"gu_plain_two{two}_{bm}x{db}_w{nw}s{ns}"] = dict(ms=ms, tmacs=mac(ms, (1 + two) * nI, 1024))
        ims = tm(lambda: torch._int_mm(x8, w.t())); r["gu_int_mm"] = dict(ms=ims, tmacs=mac(ims, 2 * nI, 1024))
        # gu through the plain fused-requant GEMM tile (128 x 128 x 8 warps, as qkv), no silu: what a one-dot tile reaches at N = 6,144
        y = torch.empty(M, 2 * nI, dtype=torch.int32, device="cuda")
        f = lambda: igemm_rq(x8, w, rs, rs0, mq, sh, cfg=(128, 128, 128, 8, 3), out=y, rs1=True)  # noqa: E731
        f(); ms = tm(f); r["gu_as_igemm_rq_rs1"] = dict(ms=ms, tmacs=mac(ms, 2 * nI, 1024))
        sil = lambda: E3._silureq3[(M,)](y, eng.sig32, d8, rs, rs0, p["sd"] if p["sd"] is not None else rs, N=nI, BLOCK=triton.next_power_of_2(nI), STATIC=False)  # noqa: E731
        try:
            sil(); r["silureq3_unfused_ms"] = tm(sil)
        except Exception as ex:  # noqa: BLE001
            r["silureq3_unfused_ms"] = repr(ex)[:200]
        # down
        wd, md, shd = p["down8"]
        N = wd.shape[0]
        d8.random_(-127, 128); de.random_(0, 12)
        yd = torch.empty(M, N, dtype=torch.int64, device="cuda")
        BMd, BNd, nsd = (64, 64, 3) if M < 8192 else (128, 64, 4)
        f = lambda: E3._igemm_down_b[(triton.cdiv(M, BMd), triton.cdiv(N, BNd))](d8, de, wd, md, shd, yd, M, N, nI, NB, d8.stride(0), wd.stride(0), BM=BMd, BN=BNd, DB=DB, num_warps=4, num_stages=nsd)  # noqa: E731
        f(); ms = tm(f); r["down"] = dict(ms=ms, tmacs=mac(ms, N, nI))
        ims = tm(lambda: torch._int_mm(d8, wd.t())); r["down_int_mm"] = dict(ms=ims, tmacs=mac(ims, N, nI))
        # per-row small kernels at this M (int64 element work)
        x = torch.randint(-(1 << 22), 1 << 22, (M, 1024), dtype=torch.int32, device="cuda")
        yv = torch.randint(-(1 << 20), 1 << 20, (M, 1024), dtype=torch.int64, device="cuda")
        s1 = p["static"][0]
        if s1:
            f = lambda: E3._norm8s[(M,)](x, yv, p["G132"], x8, rs, rs0, 1024, p["n1"][0], p["n1"][1], HAS_Y=True, BLOCK=1024)  # noqa: E731
            f(); r["norm8s_ms"] = tm(f)
        r["static_sites"] = [bool(v) for v in p["static"]]
        out[str(M)] = r
        print(M, r, flush=True)
    RES["gemm"] = out
    RES["gemm_ptx_igemm_rq"] = ptx_info(_igemm_rq); RES["gemm_ptx_gu"] = ptx_info(E3._igemm_gu_silu_b)
    print(RES["gemm_ptx_igemm_rq"], RES["gemm_ptx_gu"], flush=True)
    save()
    # head: tile sweep at M = 3,010 rows over P packed ids
    out = []
    M = 3010
    for P in (40000, 60000):
        torch.manual_seed(0)
        cols = torch.randperm(eng.V, device="cuda")[:P].sort().values
        hw8, hm32 = eng.hw8.index_select(0, cols).contiguous(), eng.hm32.index_select(0, cols).contiguous()
        x8 = torch.randint(-127, 128, (M, 1024), dtype=torch.int8, device="cuda")
        hr = torch.randint(1 << 14, 1 << 15, (M,), dtype=torch.int64, device="cuda")
        hs = torch.full((M,), 20, dtype=torch.int64, device="cuda")
        y = torch.empty(M, P, dtype=torch.int32, device="cuda")
        r = dict(P=P, rows=M)
        ref = None
        for cfg in ((64, 128, 128, 4, 3), (128, 128, 128, 8, 3), (64, 64, 128, 4, 3), (128, 64, 128, 8, 3), (64, 256, 128, 8, 3), (128, 128, 128, 8, 4),
                    (64, 128, 256, 4, 3), (32, 128, 128, 4, 3)):
            BM, BN, BK, nw, ns = cfg
            nt = triton.cdiv(P, BN)
            tmx = torch.empty(M, nt, dtype=torch.int32, device="cuda")
            f = lambda: E3._ihead8[(triton.cdiv(M, BM), nt)](x8, hw8, hm32, hr, hs, y, tmx, M, P, 1024, BM=BM, BN=BN, BK=BK, WMAX=1, num_warps=nw, num_stages=ns, VM=hm32, HASM=0)  # noqa: E731
            try:
                f(); ms = round(timed(f, n=20), 4)
                if ref is None:
                    ref = y.clone()
                r["x".join(map(str, cfg))] = dict(ms=ms, tmacs=round(M * P * 1024 / (ms * 1e-3) / 1e12, 1), same=bool(torch.equal(y, ref)))
            except Exception as ex:  # noqa: BLE001
                r["x".join(map(str, cfg))] = dict(error=repr(ex)[:200])
        ims = round(timed(lambda: torch._int_mm(x8, hw8.t()), n=20), 4)
        r["int_mm"] = dict(ms=ims, tmacs=round(M * P * 1024 / (ims * 1e-3) / 1e12, 1))
        r["write_int32_ms"] = round(timed(lambda: y.fill_(1), n=20), 4)
        y16 = torch.empty(M, P, dtype=torch.int16, device="cuda")
        r["write_int16_ms"] = round(timed(lambda: y16.fill_(1), n=20), 4)
        r["read_int32_amax_ms"] = round(timed(lambda: y.amax(-1), n=20), 4)
        r["read_int16_amax_ms"] = round(timed(lambda: y16.amax(-1), n=20), 4)
        print(r, flush=True); out.append(r)
        del y, y16, hw8
    RES["head"] = out; save()


if __name__ == "__main__":
    which = os.environ.get("FK_BENCH", "loc,long,gemm").split(",")
    for nme, fn in (("loc", bench_loc), ("long", bench_long), ("gemm", bench_gemm)):
        if nme in which:
            try:
                fn()
            except Exception as ex:  # noqa: BLE001
                import traceback; traceback.print_exc()
                RES[nme + "_error"] = repr(ex)[:500]; save()
