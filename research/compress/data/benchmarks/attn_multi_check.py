"""Larger zip attention tiles with the bits of 16-position tiles (report 01b Sec. 10, Fable step A3).

attn_diff_diag.py showed that tiles of 32+ positions (tl.dot with M >= 64 rows) change the q.k scores themselves (another
MMA instruction), not the softmax. Here one program loads each K/V block once for NSUB sub-tiles of 16 positions and
runs a batched tl.dot of NSUB x [32 rows]: every sub-tile's dot keeps M = 32. Rows are compared with the engine's _attn at
QT = 8 (unzip) and timed for one layer on 8 x 8,192 positions (FP8 cache, as zip_attn_check.py).
Writes data/benchmarks/results/v9_zip/attn_multi_check.json.
"""
import json, sys
from pathlib import Path

import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


@triton.jit
def _attn_multi(Q, KC, VC, O, T_SLOT, T_ROW, T_N, T_POS, scale, sq_m, sq_h, sc_s, sc_p, sc_h, so_m, so_h,
                G: tl.constexpr, NSUB: tl.constexpr, D: tl.constexpr, BN: tl.constexpr):
    """Tile of NSUB * 16 positions of one slot; sub-tile b = positions 16 b .. 16 b + 15 (rows 32 b .. 32 b + 31)."""
    t = tl.program_id(0)
    kh = tl.program_id(1)
    slot = tl.load(T_SLOT + t)
    row0 = tl.load(T_ROW + t)
    n = tl.load(T_N + t)
    p0 = tl.load(T_POS + t)
    RS: tl.constexpr = 16 * G
    b = tl.arange(0, NSUB)[:, None]
    rr = tl.arange(0, RS)[None, :]
    qi = b * 16 + rr // G  # [NSUB, RS]
    hq = kh * G + rr % G
    valid = qi < n
    qpos = p0 + qi
    d = tl.arange(0, D)[None, None, :]
    q = tl.load(Q + (row0 + qi)[:, :, None] * sq_m + hq[:, :, None] * sq_h + d, mask=valid[:, :, None], other=0.0)
    m_i = tl.full([NSUB, RS], float("-inf"), tl.float32)
    l_i = tl.zeros([NSUB, RS], tl.float32)
    acc = tl.zeros([NSUB, RS, D], tl.float32)
    end = p0 + n
    kb = KC + slot * sc_s + kh * sc_h
    vb = VC + slot * sc_s + kh * sc_h
    dd = tl.arange(0, D)
    for s in range(0, end, BN):
        kp = s + tl.arange(0, BN)
        km = kp < end
        k = tl.load(kb + kp[:, None] * sc_p + dd[None, :], mask=km[:, None], other=0.0).to(tl.bfloat16)
        kt = tl.broadcast_to(tl.trans(k)[None, :, :], [NSUB, D, BN])
        sc = tl.dot(q, kt) * scale  # [NSUB, RS, BN]
        sc = tl.where(kp[None, None, :] <= qpos[:, :, None], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 2))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, :, None])
        l_i = l_i * alpha + tl.sum(p, 2)
        v = tl.load(vb + kp[:, None] * sc_p + dd[None, :], mask=km[:, None], other=0.0).to(tl.bfloat16)
        vt = tl.broadcast_to(v[None, :, :], [NSUB, BN, D])
        acc = acc * alpha[:, :, None] + tl.dot(p.to(tl.bfloat16), vt)
        m_i = m_new
    o = acc / l_i[:, :, None]
    tl.store(O + (row0 + qi)[:, :, None] * so_m + hq[:, :, None] * so_h + d, o.to(tl.bfloat16), mask=valid[:, :, None])


def tiles(nseg, n, qt):
    ts, tr, tn, tp = [], [], [], []
    for j in range(nseg):
        for a in range(0, n, qt):
            ts.append(j); tr.append(j * n + a); tn.append(min(qt, n - a)); tp.append(a)
    return torch.tensor([ts, tr, tn, tp], dtype=torch.int32, device="cuda")


def timed(fn, n=10):
    fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return sorted(ts)[n // 2]


def main():
    from ilogs.engine import qwen3 as E
    NKV, G, D, n, nseg = 8, 2, 128, 8192, 8
    NH = NKV * G
    g = torch.Generator(device="cuda").manual_seed(0)
    kc = (torch.randn(nseg, n, NKV, D, device="cuda", generator=g) * 2).to(torch.float8_e4m3fn)
    vc = torch.randn(nseg, n, NKV, D, device="cuda", generator=g).to(torch.float8_e4m3fn)
    M = nseg * n
    q = (torch.randn(M, NH, D, device="cuda", generator=g) * 2).to(torch.bfloat16)
    scale = D ** -0.5
    res = {}

    def eng_attn(qt):
        t = tiles(nseg, n, qt); o = torch.empty(M, NH * D, dtype=torch.bfloat16, device="cuda")
        f = lambda: E._attn[(t.shape[1], NKV)](q, kc, vc, o, t[0], t[1], t[2], t[3], scale, q.stride(0), q.stride(1),  # noqa: E731
                                               kc.stride(0), kc.stride(1), kc.stride(2), o.stride(0), D, G=G, QT=qt, D=D,
                                               BN=E.BN_ATT, num_warps=4)
        return f, o
    f, ref = eng_attn(8); res["engine_qt8_ms"] = round(timed(f), 3); f()
    f, o16 = eng_attn(16); res["engine_qt16_ms"] = round(timed(f), 3); f(); torch.cuda.synchronize()
    res["engine_qt16_rows_differing"] = int((o16 != ref).any(1).sum())
    print(res, flush=True)
    for nsub in (2, 4, 8):
        for nw in (4, 8):
            t = tiles(nseg, n, 16 * nsub); o = torch.empty(M, NH * D, dtype=torch.bfloat16, device="cuda")
            f = lambda: _attn_multi[(t.shape[1], NKV)](q, kc, vc, o, t[0], t[1], t[2], t[3], scale, q.stride(0), q.stride(1),  # noqa: E731
                                                       kc.stride(0), kc.stride(1), kc.stride(2), o.stride(0), D, G=G,
                                                       NSUB=nsub, D=D, BN=E.BN_ATT, num_warps=nw)
            try:
                ms = timed(f); f(); torch.cuda.synchronize()
                r = dict(ms=round(ms, 3), rows_differing=int((o != ref).any(1).sum()))
            except Exception as e:  # noqa: BLE001
                r = dict(error=str(e)[:300])
            res[f"multi_nsub{nsub}_w{nw}"] = r
            print(f"nsub {nsub} warps {nw}", r, flush=True)
    out = ROOT / "data/benchmarks/results/v9_zip"; out.mkdir(parents=True, exist_ok=True)
    (out / "attn_multi_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
