"""Faster 4-bit V attention with the same cache format (report 01b Sec. 10).

ilogs.engine.qwen3._attn2 with V4 dequantizes each [BN, 64] V half in fp32 with a per-element scale gather, which made the
fp8v4 unzip step slower than FP8 (12.7 vs 7.4 ms at 32 slots x 16,384 positions). Here _attn2q runs PV as four 32-wide
dots, one per scale group: the group's per-key scale multiplies p ([R, BN]) and the int4 values go to bf16 exactly.
Checks: rows of zip tiles (QT = 16) against unzip tiles (QT = 8) of the same kernel (must be 0), the max error against an
fp32 torch reference, and decode-step time for one layer against _attn (FP8 V) and _attn2 (V4).
Writes data/benchmarks/results/v9_kv/v4_attn_check.json.
"""
import json, sys
from pathlib import Path

import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


@triton.jit
def _attn2q(Q, KC, VC, VS, O, T_SLOT, T_ROW, T_N, T_POS, scale, W, sq_m, sq_h, sc_s, sc_p, sc_h, sv_s, sv_p, sv_h,
            sb_s, sb_p, sb_h, so_m, so_h, G: tl.constexpr, QT: tl.constexpr, D: tl.constexpr, BN: tl.constexpr,
            NSINK: tl.constexpr):
    t = tl.program_id(0)
    kh = tl.program_id(1)
    slot = tl.load(T_SLOT + t)
    row0 = tl.load(T_ROW + t)
    n = tl.load(T_N + t)
    p0 = tl.load(T_POS + t)
    R: tl.constexpr = QT * G
    HALF: tl.constexpr = D // 2
    r = tl.arange(0, R)
    qi = r // G
    hq = kh * G + r % G
    valid = qi < n
    qpos = p0 + qi
    d = tl.arange(0, D)
    d32 = tl.arange(0, 32)
    q = tl.load(Q + (row0 + qi)[:, None] * sq_m + hq[:, None] * sq_h + d[None, :], mask=valid[:, None], other=0.0)
    m_i = tl.full([R], float("-inf"), tl.float32)
    l_i = tl.zeros([R], tl.float32)
    a0 = tl.zeros([R, 32], tl.float32)
    a1 = tl.zeros([R, 32], tl.float32)
    a2 = tl.zeros([R, 32], tl.float32)
    a3 = tl.zeros([R, 32], tl.float32)
    end = p0 + n
    first = 1
    if W > 0:
        first = tl.maximum((p0 - W + 1) // BN, 1)
    kb = KC + slot * sc_s + kh * sc_h
    vb = VC + slot * sv_s + kh * sv_h
    sb = VS + slot * sb_s + kh * sb_h
    nblk = tl.cdiv(end, BN)
    for j in range(0, nblk - first + 1):
        blk = tl.where(j == 0, 0, first + j - 1)
        kp = blk * BN + tl.arange(0, BN)
        km = kp < end
        k = tl.load(kb + kp[:, None] * sc_p + d[None, :], mask=km[:, None], other=0.0).to(tl.bfloat16)
        sc = tl.dot(q, tl.trans(k)) * scale
        vis = kp[None, :] <= qpos[:, None]
        if W > 0:
            vis = vis & ((kp[None, :] >= qpos[:, None] - W + 1) | (kp[None, :] < NSINK))
        sc = tl.where(vis, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        # byte i < 64 holds element i (low nibble) and i + 64 (high); scale group g covers elements 32 g .. 32 g + 31
        b0 = tl.load(vb + kp[:, None] * sv_p + d32[None, :], mask=km[:, None], other=136).to(tl.int32)
        b1 = tl.load(vb + kp[:, None] * sv_p + 32 + d32[None, :], mask=km[:, None], other=136).to(tl.int32)
        s0 = tl.load(sb + kp * sb_p + 0, mask=km, other=0.0).to(tl.float32)
        s1 = tl.load(sb + kp * sb_p + 1, mask=km, other=0.0).to(tl.float32)
        s2 = tl.load(sb + kp * sb_p + 2, mask=km, other=0.0).to(tl.float32)
        s3 = tl.load(sb + kp * sb_p + 3, mask=km, other=0.0).to(tl.float32)
        a0 = a0 * alpha[:, None] + tl.dot((p * s0[None, :]).to(tl.bfloat16), ((b0 & 15) - 8).to(tl.bfloat16))
        a1 = a1 * alpha[:, None] + tl.dot((p * s1[None, :]).to(tl.bfloat16), ((b1 & 15) - 8).to(tl.bfloat16))
        a2 = a2 * alpha[:, None] + tl.dot((p * s2[None, :]).to(tl.bfloat16), ((b0 >> 4) - 8).to(tl.bfloat16))
        a3 = a3 * alpha[:, None] + tl.dot((p * s3[None, :]).to(tl.bfloat16), ((b1 >> 4) - 8).to(tl.bfloat16))
        m_i = m_new
    ob = O + (row0 + qi)[:, None] * so_m + hq[:, None] * so_h
    tl.store(ob + d32[None, :], (a0 / l_i[:, None]).to(tl.bfloat16), mask=valid[:, None])
    tl.store(ob + 32 + d32[None, :], (a1 / l_i[:, None]).to(tl.bfloat16), mask=valid[:, None])
    tl.store(ob + HALF + d32[None, :], (a2 / l_i[:, None]).to(tl.bfloat16), mask=valid[:, None])
    tl.store(ob + HALF + 32 + d32[None, :], (a3 / l_i[:, None]).to(tl.bfloat16), mask=valid[:, None])


def tiles(nseg, n, qt, start=0):
    ts, tr, tn, tp = [], [], [], []
    for j in range(nseg):
        for a in range(start, n, qt):
            ts.append(j); tr.append(j * (n - start) + a - start); tn.append(min(qt, n - a)); tp.append(a)
    return torch.tensor([ts, tr, tn, tp], dtype=torch.int32, device="cuda")


def timed(fn, n=20):
    fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return sorted(ts)[n // 2]


def pack_v4(v):
    """v [S, L, H, D] float -> bytes [S, L, H, D/2] uint8, scales [S, L, H, D/32] fp16 (as _qk_rope_cache V4)."""
    S, L, H, D = v.shape
    g = v.float().view(S, L, H, D // 32, 32)
    s = (g.abs().amax(-1) / 7).to(torch.float16)
    q = torch.clamp(torch.floor(g / s.float().clamp(min=1e-30)[..., None] + 0.5), -7, 7).view(S, L, H, D).to(torch.int32)
    byte = ((q[..., :D // 2] + 8) | ((q[..., D // 2:] + 8) << 4)).to(torch.uint8)
    deq = (q.view(S, L, H, D // 32, 32).float() * s.float()[..., None]).view(S, L, H, D)
    return byte, s, deq


def main():
    from ilogs.engine import qwen3 as E
    NKV, G, D = 8, 2, 128
    NH = NKV * G
    gen = torch.Generator(device="cuda").manual_seed(0)
    res = {}

    def launch(kern, q, kc, vc, vs, o, t, qt, W=0, v4=True):
        if kern == "attn":
            return lambda: E._attn[(t.shape[1], NKV)](q, kc, vc, o, t[0], t[1], t[2], t[3], D ** -0.5, q.stride(0), q.stride(1),
                                                      kc.stride(0), kc.stride(1), kc.stride(2), o.stride(0), D, G=G, QT=qt,
                                                      D=D, BN=E.BN_ATT, num_warps=4)
        args = (q, kc, vc, vs, o, t[0], t[1], t[2], t[3], D ** -0.5, W, q.stride(0), q.stride(1), kc.stride(0), kc.stride(1),
                kc.stride(2), vc.stride(0), vc.stride(1), vc.stride(2), vs.stride(0), vs.stride(1), vs.stride(2), o.stride(0), D)
        if kern == "attn2":
            return lambda: E._attn2[(t.shape[1], NKV)](*args, G=G, QT=qt, D=D, BN=E.BN_ATT, V4=v4, NSINK=4, num_warps=4)
        return lambda: _attn2q[(t.shape[1], NKV)](*args, G=G, QT=qt, D=D, BN=E.BN_ATT, NSINK=4, num_warps=4)

    # exactness and error: 4 segments x 2,000 positions
    nseg, n = 4, 2000
    kc = (torch.randn(nseg, n, NKV, D, device="cuda", generator=gen) * 2).to(torch.float8_e4m3fn)
    vf = torch.randn(nseg, n, NKV, D, device="cuda", generator=gen)
    vc, vs, vdq = pack_v4(vf)
    q = (torch.randn(nseg * n, NH, D, device="cuda", generator=gen) * 2).to(torch.bfloat16)
    for W in (0, 256):
        outs = {}
        for qt in (8, 16):
            t = tiles(nseg, n, qt)
            o = torch.zeros(nseg * n, NH * D, dtype=torch.bfloat16, device="cuda")
            launch("q", q, kc, vc, vs, o, t, qt, W)(); torch.cuda.synchronize()
            outs[qt] = o
        # fp32 reference
        kf = kc.float().repeat_interleave(G, 2)  # [S, L, NH, D]
        vr = vdq.repeat_interleave(G, 2)
        qq = q.float().view(nseg, n, NH, D)
        sc = torch.einsum("slhd,skhd->shlk", qq, kf) * D ** -0.5
        i = torch.arange(n, device="cuda")
        vis = i[None, :] <= i[:, None]
        if W:
            vis &= (i[None, :] >= i[:, None] - W + 1) | (i[None, :] < 4)
        sc = sc.masked_fill(~vis, float("-inf"))
        ref = torch.einsum("shlk,skhd->slhd", sc.softmax(-1), vr).reshape(nseg * n, NH * D)
        err = (outs[8].float() - ref).abs().max().item()
        old = torch.zeros_like(outs[8]); launch("attn2", q, kc, vc, vs, old, tiles(nseg, n, 8), 8, W)(); torch.cuda.synchronize()
        res[f"w{W}"] = dict(zip_vs_unzip_rows_differing=int((outs[8] != outs[16]).any(1).sum()), max_abs_err_vs_fp32=round(err, 5),
                            max_abs_err_old_v4=round((old.float() - ref).abs().max().item(), 5))
        print(f"w{W}", res[f"w{W}"], flush=True)
    del kc, vf, vc, vs, vdq, q, sc, ref
    # speed: decode (1 row per slot) and 8 rows per slot, one layer
    for S, P in ((170, 1024), (64, 4096), (32, 16384)):
        kc = (torch.randn(S, P + 8, NKV, D, device="cuda", generator=gen) * 2).to(torch.float8_e4m3fn)
        vf = torch.randn(S, P + 8, NKV, D, device="cuda", generator=gen)
        v8 = vf.to(torch.float8_e4m3fn)
        vc, vs, _ = pack_v4(vf)
        del vf
        for rows in (1, 8):
            t = tiles(S, P + rows, 8, start=P)
            q = (torch.randn(S * rows, NH, D, device="cuda", generator=gen) * 2).to(torch.bfloat16)
            o = torch.zeros(S * rows, NH * D, dtype=torch.bfloat16, device="cuda")
            r = {k: round(timed(launch(k, q, kc, v, vs, o, t, 8)), 4) for k, v in (("attn", v8), ("attn2", vc), ("q", vc))}
            r = dict(fp8_attn_ms=r["attn"], v4_old_ms=r["attn2"], v4_quarter_ms=r["q"])
            res[f"S{S}_P{P}_rows{rows}"] = r
            print(S, P, rows, r, flush=True)
        del kc, v8, vc, vs
    out = ROOT / "data/benchmarks/results/v9_kv"; out.mkdir(parents=True, exist_ok=True)
    (out / "v4_attn_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
