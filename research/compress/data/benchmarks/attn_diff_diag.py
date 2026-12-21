"""Which op of ilogs.engine.qwen3._attn changes bits between tiles of 16 and 32 positions (report 01b Sec. 10, Fable step A2).

A copy of _attn that stops after the first key block and stores, per row: the scores sc of that block, the row max m,
the row sum l and the unnormalized acc. Also variants of the full kernel that change one thing:
  numw: num_warps 4 / 8 at QT = 32; sep: acc * alpha and tl.dot(p, v) computed into separate tensors before the add.
Random FP8 cache and bf16 queries, segments of 512 positions. Prints rows differing from QT = 16 for each quantity.
Writes data/benchmarks/results/v9_zip/attn_diff_diag.json.
"""
import json, sys
from pathlib import Path

import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


@triton.jit
def _attn_dbg(Q, KC, VC, O, SC, ML, T_SLOT, T_ROW, T_N, T_POS, scale, sq_m, sq_h, sc_s, sc_p, sc_h, so_m, so_h,
              G: tl.constexpr, QT: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, NB: tl.constexpr, SEP: tl.constexpr):
    t = tl.program_id(0)
    kh = tl.program_id(1)
    slot = tl.load(T_SLOT + t)
    row0 = tl.load(T_ROW + t)
    n = tl.load(T_N + t)
    p0 = tl.load(T_POS + t)
    R: tl.constexpr = QT * G
    r = tl.arange(0, R)
    qi = r // G
    hq = kh * G + r % G
    valid = qi < n
    qpos = p0 + qi
    d = tl.arange(0, D)
    q = tl.load(Q + (row0 + qi)[:, None] * sq_m + hq[:, None] * sq_h + d[None, :], mask=valid[:, None], other=0.0)
    m_i = tl.full([R], float("-inf"), tl.float32)
    l_i = tl.zeros([R], tl.float32)
    acc = tl.zeros([R, D], tl.float32)
    end = p0 + n
    kb = KC + slot * sc_s + kh * sc_h
    vb = VC + slot * sc_s + kh * sc_h
    kk = tl.arange(0, BN)
    for s in range(0, tl.minimum(end, NB * BN), BN):
        kp = s + kk
        km = kp < end
        k = tl.load(kb + kp[:, None] * sc_p + d[None, :], mask=km[:, None], other=0.0).to(tl.bfloat16)
        sc = tl.dot(q, tl.trans(k)) * scale
        if s == 0:
            tl.store(SC + (row0 + qi)[:, None] * (16 * BN) + hq[:, None] * BN + kk[None, :], sc, mask=valid[:, None])
        sc = tl.where(kp[None, :] <= qpos[:, None], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(vb + kp[:, None] * sc_p + d[None, :], mask=km[:, None], other=0.0).to(tl.bfloat16)
        if SEP:
            pv = tl.dot(p.to(tl.bfloat16), v)
            acc = acc * alpha[:, None]
            acc = acc + pv
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    tl.store(ML + (row0 + qi) * 32 + hq * 2, m_i, mask=valid)
    tl.store(ML + (row0 + qi) * 32 + hq * 2 + 1, l_i, mask=valid)
    tl.store(O + (row0 + qi)[:, None] * so_m + hq[:, None] * so_h + d[None, :], acc, mask=valid[:, None])


def tiles(nseg, n, qt):
    ts, tr, tn, tp = [], [], [], []
    for j in range(nseg):
        for a in range(0, n, qt):
            ts.append(j); tr.append(j * n + a); tn.append(min(qt, n - a)); tp.append(a)
    return torch.tensor([ts, tr, tn, tp], dtype=torch.int32, device="cuda")


def main():
    NKV, G, D, BN, n, nseg = 8, 2, 128, 64, 512, 16
    NH = NKV * G
    g = torch.Generator(device="cuda").manual_seed(0)
    kc = (torch.randn(nseg, n, NKV, D, device="cuda", generator=g) * 2).to(torch.float8_e4m3fn)
    vc = torch.randn(nseg, n, NKV, D, device="cuda", generator=g).to(torch.float8_e4m3fn)
    M = nseg * n
    q = (torch.randn(M, NH, D, device="cuda", generator=g) * 2).to(torch.bfloat16)
    scale = D ** -0.5
    res = {}

    def run(qt, nb, nw, sep):
        t = tiles(nseg, n, qt)
        o = torch.zeros(M, NH, D, device="cuda"); sc = torch.zeros(M, NH, BN, device="cuda"); ml = torch.zeros(M, NH, 2, device="cuda")
        _attn_dbg[(t.shape[1], NKV)](q, kc, vc, o, sc, ml, t[0], t[1], t[2], t[3], scale, q.stride(0), q.stride(1),
                                     kc.stride(0), kc.stride(1), kc.stride(2), o.stride(0), o.stride(1), G=G, QT=qt, D=D,
                                     BN=BN, NB=nb, SEP=sep, num_warps=nw)
        torch.cuda.synchronize()
        return sc, ml[..., 0], ml[..., 1], o

    def diff(a, b):
        return int((a.reshape(M, -1) != b.reshape(M, -1)).any(1).sum())

    for nb in (1, 8):
        ref = run(16, nb, 4, False)
        for qt, nw, sep in ((8, 4, False), (16, 4, True), (32, 4, False), (32, 8, False), (32, 4, True), (64, 4, False), (64, 8, False)):
            out = run(qt, nb, nw, sep)
            key = f"blocks{nb}_qt{qt}_w{nw}{'_sep' if sep else ''}"
            res[key] = dict(zip(["scores", "max", "sum", "acc"], [diff(a, b) for a, b in zip(out, ref)]), rows=M)
            print(key, res[key], flush=True)
    out = ROOT / "data/benchmarks/results/v9_zip"; out.mkdir(parents=True, exist_ok=True)
    (out / "attn_diff_diag.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
