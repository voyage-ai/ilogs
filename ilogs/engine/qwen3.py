"""ilogs engine: a small Qwen3 forward for the coder, without vLLM (v8 work, report 01b).

Why: with the pruned ilogs-lm models, vLLM's per-step host work (scheduler, KV block manager, request bookkeeping) costs
more than the GPU work, so unzip is host-bound (report 01b Sec. 8). Here a step is a fixed sequence of kernels that a CUDA
graph replays, and the host only launches it.

Exactness: zip (every position of a segment at once) and unzip (one position, or a few verified drafts, per step) must
give bit-identical logits rows. Every kernel computes a row from that row's inputs only, with the same constexpr tile
shapes whatever the number of rows, so a row does not depend on what else is in the batch:
  * gemm: one Triton tile config (BM, BN, BK, warps) for every M; the K loop runs in the same order.
  * attention: a program takes one tile of QPT consecutive query positions of one segment (QPT * G rows, G query heads
    per KV head) and loops over KV blocks of BN keys from 0, masking keys after each row's position. Keys a row cannot
    see contribute exact zeros, so a row gets the same result whether its tile holds 1 query (plain decode), up to QPT
    (speculative verify) or QPT (zip).
  * rms norm and q/k norm + rotary: one program per row (per row and head).
The KV cache is [slots, max_len, kv_heads, head_dim] per layer (no paging): slot s holds one segment; a windowed layer
with ring_rows set holds only block 0 and a ring of the last positions (ring_sizes).
"""
import json
import math
import os

import torch
import triton
import triton.language as tl

QPT = 8     # query positions per attention tile (also the most rows per segment in one step)
QZIP = int(os.environ.get("ILOGS_QZIP", 16))  # zip tiles: 16 positions (tl.dot M = 32) give the same bits as QPT = 8 rows (results/v9_zip), 1.35x faster attention
BN_ATT = 64  # keys per attention block
GEMM_CFG = dict(BM=128, BN=128, BK=64, GROUP_M=8, num_warps=8, num_stages=3)


# ---------------------------------------------------------------- kernels
@triton.jit(do_not_specialize=["M"])
def _gemm(A, B, C, M, N, K, sam, sbn, scm, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr):
    """C[M, N] = A[M, K] @ B[N, K]^T (bf16 in, fp32 accumulate, C's dtype out). K must be a multiple of BK."""
    pid = tl.program_id(0)
    npm, npn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    width = GROUP_M * npn
    gid = pid // width
    fm = gid * GROUP_M
    gs = tl.minimum(npm - fm, GROUP_M)
    pm = fm + (pid % width) % gs
    pn = (pid % width) // gs
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptr = A + rm[:, None] * sam + rk[None, :]
    b_ptr = B + rn[None, :] * sbn + rk[:, None]
    mm, mn = rm < M, rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr, mask=mm[:, None], other=0.0)
        b = tl.load(b_ptr, mask=mn[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptr += BK
        b_ptr += BK
    tl.store(C + rm[:, None] * scm + rn[None, :], acc.to(C.dtype.element_ty), mask=mm[:, None] & mn[None, :])


@triton.jit(do_not_specialize=["M"])
def _gemm_split(A, B, P, M, N, K, sam, sbn, KS, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr):
    """Split-K partials: P[k, M, N] = A[:, k*KS:(k+1)*KS] @ B[:, k*KS:(k+1)*KS]^T in fp32 (KS a multiple of BK)."""
    pid = tl.program_id(0)
    ks = tl.program_id(1)
    npm, npn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    width = GROUP_M * npn
    gid = pid // width
    fm = gid * GROUP_M
    gs = tl.minimum(npm - fm, GROUP_M)
    pm = fm + (pid % width) % gs
    pn = (pid % width) // gs
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = ks * KS + tl.arange(0, BK)
    a_ptr = A + rm[:, None] * sam + rk[None, :]
    b_ptr = B + rn[None, :] * sbn + rk[:, None]
    mm, mn = rm < M, rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, KS, BK):
        a = tl.load(a_ptr, mask=mm[:, None], other=0.0)
        b = tl.load(b_ptr, mask=mn[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptr += BK
        b_ptr += BK
    tl.store(P + ks * M * N + rm[:, None] * N + rn[None, :], acc, mask=mm[:, None] & mn[None, :])


@triton.jit
def _split_reduce(P, C, MN, SP: tl.constexpr, BLOCK: tl.constexpr):
    """C = sum over k of P[k] in order k = 0 .. SP - 1 (fp32), as C's dtype."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < MN
    acc = tl.load(P + i, mask=m, other=0.0)
    for k in tl.static_range(1, SP):
        acc += tl.load(P + k * MN + i, mask=m, other=0.0)
    tl.store(C + i, acc.to(C.dtype.element_ty), mask=m)


@triton.jit(do_not_specialize=["M"])
def _gemm_chunked(A, B, C, M, N, K, sam, sbn, scm, KS, SP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                  BK: tl.constexpr, GROUP_M: tl.constexpr):
    """Same bits as _gemm_split + _split_reduce in one launch (for many rows): each K chunk of KS is summed into its own
    fp32 accumulator from zero, and the chunks are added in order k = 0 .. SP - 1."""
    pid = tl.program_id(0)
    npm, npn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    width = GROUP_M * npn
    gid = pid // width
    fm = gid * GROUP_M
    gs = tl.minimum(npm - fm, GROUP_M)
    pm = fm + (pid % width) % gs
    pn = (pid % width) // gs
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptr = A + rm[:, None] * sam + rk[None, :]
    b_ptr = B + rn[None, :] * sbn + rk[:, None]
    mm, mn = rm < M, rn < N
    tot = tl.zeros((BM, BN), dtype=tl.float32)
    for ks in tl.static_range(SP):
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, KS, BK):
            a = tl.load(a_ptr, mask=mm[:, None], other=0.0)
            b = tl.load(b_ptr, mask=mn[None, :], other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptr += BK
            b_ptr += BK
        if ks == 0:
            tot = acc
        else:
            tot = tot + acc
    tl.store(C + rm[:, None] * scm + rn[None, :], tot.to(C.dtype.element_ty), mask=mm[:, None] & mn[None, :])


@triton.jit(do_not_specialize=["M"])
def _gemm_chunked1(A, B, C, M, N, K, sam, sbn, scm, KS, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   GROUP_M: tl.constexpr):
    """_gemm_chunked as one software-pipelined loop over K: at the end of each K chunk of KS the chunk's accumulator is
    added to the total (the first chunk is copied) and restarts from zero. Same bits as _gemm_split + _split_reduce."""
    pid = tl.program_id(0)
    npm, npn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    width = GROUP_M * npn
    gid = pid // width
    fm = gid * GROUP_M
    gs = tl.minimum(npm - fm, GROUP_M)
    pm = fm + (pid % width) % gs
    pn = (pid % width) // gs
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptr = A + rm[:, None] * sam + rk[None, :]
    b_ptr = B + rn[None, :] * sbn + rk[:, None]
    mm, mn = rm < M, rn < N
    tot = tl.zeros((BM, BN), dtype=tl.float32)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr, mask=mm[:, None], other=0.0)
        b = tl.load(b_ptr, mask=mn[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptr += BK
        b_ptr += BK
        if (k + BK) % KS == 0:
            tot = tl.where(k + BK == KS, acc, tot + acc)
            acc = tl.zeros((BM, BN), dtype=tl.float32)
    tl.store(C + rm[:, None] * scm + rn[None, :], tot.to(C.dtype.element_ty), mask=mm[:, None] & mn[None, :])


# per weight shape (N, K): (BM, BN, BK, split-K, warps, stages), chosen for about 256 rows (>= 128 programs) and fixed for
# every M, so a row's result never depends on the batch (split-K partials are summed in a fixed order). GEMM_SPLIT = False
# keeps the single config GEMM_CFG for every shape (the first engine bytes).
GEMM_SHAPES = {(4096, 1024): (128, 128, 64, 2, 4, 4), (1024, 2048): (128, 64, 64, 4, 4, 4),
               (6144, 1024): (128, 128, 64, 2, 4, 4), (1024, 3072): (128, 64, 64, 4, 4, 4)}
GEMM_SPLIT = [False]


def gemm_plan(N, K, M):
    """The kernel for a split_gemm GEMM of shape (N, K) with M rows: "split" (_gemm_split + _split_reduce) or
    (impl, BM, BN, warps, stages) for _gemm_chunked (impl 0) or _gemm_chunked1 (impl 1). All give the same bits (the K
    chunks of GEMM_SHAPES are summed from zero and added in order), so the choice may depend on M; picked from
    data/benchmarks/gemm_chunk_check.py on an H100 (results/v8_engine/gemm_chunk_check.json)."""
    if K == 1024:  # qkv, gate-up: 2 K chunks
        return (0, 64, 64, 4, 4) if M <= 128 else (0, 64, 128, 4, 4) if M <= 256 else (0, 128, 128, 8, 3)
    return "split" if M <= 512 else (0, 64, 64, 4, 4) if M <= 1536 else (1, 128, 128, 8, 3)  # o, down: 4 K chunks


GEMM_PLAN = [gemm_plan]  # replaceable (data/benchmarks/gemm_chunk_check.py forces each kernel)


def gemm(a, w, out=None, dtype=torch.bfloat16):
    M, K = a.shape
    N = w.shape[0]
    if out is None:
        out = torch.empty(M, N, dtype=dtype, device=a.device)
    sh = GEMM_SHAPES.get((N, K)) if GEMM_SPLIT[0] else None
    if sh is not None and M:
        BM, BN, BK, SP, nw, ns = sh
        pl = GEMM_PLAN[0](N, K, M)
        if pl != "split":
            impl, cm, cn, cw, cs = pl
            grid = (triton.cdiv(M, cm) * triton.cdiv(N, cn),)
            if impl:
                _gemm_chunked1[grid](a, w, out, M, N, K, a.stride(0), w.stride(0), out.stride(0), K // SP, BM=cm, BN=cn,
                                     BK=BK, GROUP_M=8, num_warps=cw, num_stages=cs)
            else:
                _gemm_chunked[grid](a, w, out, M, N, K, a.stride(0), w.stride(0), out.stride(0), K // SP, SP=SP, BM=cm,
                                    BN=cn, BK=BK, GROUP_M=8, num_warps=cw, num_stages=cs)
            return out
        part = torch.empty(SP, M, N, dtype=torch.float32, device=a.device)
        _gemm_split[(triton.cdiv(M, BM) * triton.cdiv(N, BN), SP)](a, w, part, M, N, K, a.stride(0), w.stride(0), K // SP,
                                                                     BM=BM, BN=BN, BK=BK, GROUP_M=8, num_warps=nw, num_stages=ns)
        assert out.stride(0) == N
        _split_reduce[(triton.cdiv(M * N, 1024),)](part, out, M * N, SP=SP, BLOCK=1024)
        return out
    c = GEMM_CFG
    grid = (triton.cdiv(M, c["BM"]) * triton.cdiv(N, c["BN"]),)
    _gemm[grid](a, w, out, M, N, K, a.stride(0), w.stride(0), out.stride(0), BM=c["BM"], BN=c["BN"], BK=c["BK"],
                GROUP_M=c["GROUP_M"], num_warps=c["num_warps"], num_stages=c["num_stages"])
    return out


@triton.jit
def _rmsnorm(X, R, W, Y, H, sx, sr, sy, eps, D: tl.constexpr, HAS_R: tl.constexpr):
    """Y = rmsnorm(X (+ R)) * W per row; with R, the sum X + R (bf16) is also written back to H (the residual)."""
    row = tl.program_id(0)
    d = tl.arange(0, D)
    x = tl.load(X + row * sx + d)
    if HAS_R:
        x = (x.to(tl.float32) + tl.load(R + row * sr + d).to(tl.float32)).to(tl.bfloat16)
        tl.store(H + row * sr + d, x)
    xf = x.to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(xf * xf, 0) / D + eps)
    y = (xf * inv).to(tl.bfloat16).to(tl.float32) * tl.load(W + d).to(tl.float32)
    tl.store(Y + row * sy + d, y.to(tl.bfloat16))


@triton.jit
def _qk_rope_cache(QKV, QN, KN, COS, SIN, POS, SLOT, Q, KC, VC, sqkv, sq_m, sq_h, sc_s, sc_p, sc_h, eps,
                   NH: tl.constexpr, NKV: tl.constexpr, D: tl.constexpr, VS=None, sv_s=0, sv_p=0, sv_h=0,
                   sb_s=0, sb_p=0, sb_h=0, V4: tl.constexpr = False, RING=0, BN: tl.constexpr = 64):
    """Per row and head of the fused qkv projection: q/k rms norm (head_dim) and rotary (neox halves, fp32 tables),
    q to Q[row, h], k and v to the cache at (slot, position); RING > 0 (windowed layers): at cache index position for
    positions < BN (block 0, the sinks), else BN + (position - BN) % RING."""
    row = tl.program_id(0)
    h = tl.program_id(1)
    pos = tl.load(POS + row)
    cp = pos
    if RING > 0:
        cp = tl.where(pos < BN, pos, BN + (pos - BN) % RING)
    slot = tl.load(SLOT + row).to(tl.int64)  # slot * stride passes 2**31 at a few hundred slots
    half: tl.constexpr = D // 2
    i = tl.arange(0, half)
    if h < NH + NKV:
        x1 = tl.load(QKV + row * sqkv + h * D + i).to(tl.float32)
        x2 = tl.load(QKV + row * sqkv + h * D + half + i).to(tl.float32)
        inv = 1.0 / tl.sqrt((tl.sum(x1 * x1, 0) + tl.sum(x2 * x2, 0)) / D + eps)
        if h < NH:
            w1 = tl.load(QN + i).to(tl.float32); w2 = tl.load(QN + half + i).to(tl.float32)
        else:
            w1 = tl.load(KN + i).to(tl.float32); w2 = tl.load(KN + half + i).to(tl.float32)
        x1 = (x1 * inv).to(tl.bfloat16).to(tl.float32) * w1
        x2 = (x2 * inv).to(tl.bfloat16).to(tl.float32) * w2
        x1 = x1.to(tl.bfloat16).to(tl.float32)
        x2 = x2.to(tl.bfloat16).to(tl.float32)
        c = tl.load(COS + pos * half + i)
        s = tl.load(SIN + pos * half + i)
        y1 = (x1 * c - x2 * s).to(tl.bfloat16)
        y2 = (x2 * c + x1 * s).to(tl.bfloat16)
        if h < NH:
            tl.store(Q + row * sq_m + h * sq_h + i, y1)
            tl.store(Q + row * sq_m + h * sq_h + half + i, y2)
        else:
            kh = h - NH
            base = KC + slot * sc_s + cp * sc_p + kh * sc_h
            tl.store(base + i, y1.to(KC.dtype.element_ty))
            tl.store(base + half + i, y2.to(KC.dtype.element_ty))
    elif V4:
        # 4-bit V (kv "fp8v4"): one fp16 scale (absmax / 7) per 32 values; byte i of the head holds value i (low nibble)
        # and value i + 64 (high nibble) as q + 8, q = round(v / scale) in [-7, 7]. Row-local, so zip and unzip agree.
        vh = h - NH - NKV
        x1 = tl.load(QKV + row * sqkv + h * D + i).to(tl.float32)
        x2 = tl.load(QKV + row * sqkv + h * D + half + i).to(tl.float32)
        a1 = tl.max(tl.reshape(tl.abs(x1), [half // 32, 32]), 1)
        a2 = tl.max(tl.reshape(tl.abs(x2), [half // 32, 32]), 1)
        s1 = (a1 / 7.0).to(tl.float16)
        s2 = (a2 / 7.0).to(tl.float16)
        g = tl.arange(0, half // 32)
        sbase = VS + slot * sb_s + cp * sb_p + vh * sb_h
        tl.store(sbase + g, s1)
        tl.store(sbase + half // 32 + g, s2)
        f1 = tl.reshape(tl.broadcast_to(s1.to(tl.float32)[:, None], [half // 32, 32]), [half])
        f2 = tl.reshape(tl.broadcast_to(s2.to(tl.float32)[:, None], [half // 32, 32]), [half])
        q1 = tl.where(f1 > 0, tl.minimum(tl.maximum(tl.floor(x1 / tl.where(f1 > 0, f1, 1.0) + 0.5), -7.0), 7.0), 0.0)
        q2 = tl.where(f2 > 0, tl.minimum(tl.maximum(tl.floor(x2 / tl.where(f2 > 0, f2, 1.0) + 0.5), -7.0), 7.0), 0.0)
        byte = (q1.to(tl.int32) + 8) | ((q2.to(tl.int32) + 8) << 4)
        tl.store(VC + slot * sv_s + cp * sv_p + vh * sv_h + i, byte.to(tl.uint8))
    else:
        vh = h - NH - NKV
        base = VC + slot * sc_s + cp * sc_p + vh * sc_h
        tl.store(base + i, tl.load(QKV + row * sqkv + h * D + i).to(VC.dtype.element_ty))
        tl.store(base + half + i, tl.load(QKV + row * sqkv + h * D + half + i).to(VC.dtype.element_ty))


@triton.jit
def _attn(Q, KC, VC, O, T_SLOT, T_ROW, T_N, T_POS, scale, sq_m, sq_h, sc_s, sc_p, sc_h, so_m, so_h,
          G: tl.constexpr, QT: tl.constexpr, D: tl.constexpr, BN: tl.constexpr):
    """Program (tile t, kv head kh): rows r = qi * G + g for the tile's queries qi < n (positions p0 + qi of one slot)
    and the G query heads of kh. Keys 0 .. p0 + n - 1 in blocks of BN; row r sees keys <= its position."""
    t = tl.program_id(0)
    kh = tl.program_id(1)
    slot = tl.load(T_SLOT + t).to(tl.int64)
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
    for s in range(0, end, BN):
        kp = s + tl.arange(0, BN)
        km = kp < end
        k = tl.load(kb + kp[:, None] * sc_p + d[None, :], mask=km[:, None], other=0.0).to(tl.bfloat16)
        sc = tl.dot(q, tl.trans(k)) * scale
        sc = tl.where(kp[None, :] <= qpos[:, None], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(vb + kp[:, None] * sc_p + d[None, :], mask=km[:, None], other=0.0).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    o = acc / l_i[:, None]
    tl.store(O + (row0 + qi)[:, None] * so_m + hq[:, None] * so_h + d[None, :], o.to(tl.bfloat16), mask=valid[:, None])


@triton.jit
def _attn2s(Q, KC, VC, PM, PL, PA, T_SLOT, T_ROW, T_N, T_POS, scale, sq_m, sq_h, sc_s, sc_p, sc_h, sv_s, sv_p, sv_h,
            G: tl.constexpr, QT: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, CHB: tl.constexpr, NC: tl.constexpr,
            RING=0):
    """Split-K attention of a global layer (no window, 8-bit or bf16 V; option attn_split of Qwen3Engine): program
    (tile, KV head, chunk c) runs _attn2's block loop over key blocks [c * CHB, (c + 1) * CHB) only, from a fresh state,
    and writes its partial max m, sum l and unnormalized output acc (fp32) to PM, PL, PA [tiles, NKV, NC, R(, D)];
    _attn_comb then merges the chunks in order. Chunks are fixed by key position, so a row gets the same bits in any
    tiling: a chunk with no key visible to a row leaves it m = -inf, l = 0, acc = 0, which the merge adds exactly as
    nothing (chunk 0 always holds key 0, so the running max is finite). Many more programs read the cache at once than in
    _attn2, which visits a long context with one program per (tile, KV head)."""
    t = tl.program_id(0)
    kh = tl.program_id(1)
    c = tl.program_id(2)
    slot = tl.load(T_SLOT + t).to(tl.int64)
    row0 = tl.load(T_ROW + t)
    n = tl.load(T_N + t)
    p0 = tl.load(T_POS + t)
    end = p0 + n
    nblk = tl.cdiv(end, BN)
    lo = c * CHB
    if lo >= nblk:
        return
    hi = tl.minimum(nblk, lo + CHB)
    R: tl.constexpr = QT * G
    HALF: tl.constexpr = D // 2
    r = tl.arange(0, R)
    qi = r // G
    hq = kh * G + r % G
    valid = qi < n
    qpos = p0 + qi
    d = tl.arange(0, D)
    dh = tl.arange(0, HALF)
    q = tl.load(Q + (row0 + qi)[:, None] * sq_m + hq[:, None] * sq_h + d[None, :], mask=valid[:, None], other=0.0)
    m_i = tl.full([R], float("-inf"), tl.float32)
    l_i = tl.zeros([R], tl.float32)
    acc1 = tl.zeros([R, HALF], tl.float32)
    acc2 = tl.zeros([R, HALF], tl.float32)
    kb = KC + slot * sc_s + kh * sc_h
    vb = VC + slot * sv_s + kh * sv_h
    for blk in range(lo, hi):
        kp = blk * BN + tl.arange(0, BN)
        km = kp < end
        ci = kp
        if RING > 0:
            ci = tl.where(blk == 0, 0, BN + ((blk - 1) * BN) % RING) + tl.arange(0, BN)
        k = tl.load(kb + ci[:, None] * sc_p + d[None, :], mask=km[:, None], other=0.0).to(tl.bfloat16)
        sc = tl.dot(q, tl.trans(k)) * scale
        vis = kp[None, :] <= qpos[:, None]
        sc = tl.where(vis, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.where(m_new == float("-inf"), 1.0, tl.exp(m_i - m_new))
        p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.exp(sc - m_new[:, None]))
        l_i = l_i * alpha + tl.sum(p, 1)
        pb = p.to(tl.bfloat16)
        v1 = tl.load(vb + ci[:, None] * sv_p + dh[None, :], mask=km[:, None], other=0.0).to(tl.bfloat16)
        v2 = tl.load(vb + ci[:, None] * sv_p + HALF + dh[None, :], mask=km[:, None], other=0.0).to(tl.bfloat16)
        acc1 = acc1 * alpha[:, None] + tl.dot(pb, v1)
        acc2 = acc2 * alpha[:, None] + tl.dot(pb, v2)
        m_i = m_new
    base = (t * tl.num_programs(1) + kh) * NC + c
    tl.store(PM + base * R + r, m_i)
    tl.store(PL + base * R + r, l_i)
    pa = PA + (base * R + r)[:, None] * D
    tl.store(pa + dh[None, :], acc1)
    tl.store(pa + HALF + dh[None, :], acc2)


@triton.jit
def _attn_comb(PM, PL, PA, O, T_ROW, T_N, T_POS, so_m, so_h, G: tl.constexpr, QT: tl.constexpr, D: tl.constexpr,
               BN: tl.constexpr, CHB: tl.constexpr, NC: tl.constexpr):
    """Merges _attn2s's chunk partials of a (tile, KV head) in chunk order and writes the normalized output (bf16)."""
    t = tl.program_id(0)
    kh = tl.program_id(1)
    row0 = tl.load(T_ROW + t)
    n = tl.load(T_N + t)
    p0 = tl.load(T_POS + t)
    nch = tl.cdiv(tl.cdiv(p0 + n, BN), CHB)
    R: tl.constexpr = QT * G
    r = tl.arange(0, R)
    qi = r // G
    hq = kh * G + r % G
    valid = qi < n
    d = tl.arange(0, D)
    m = tl.full([R], float("-inf"), tl.float32)
    l = tl.zeros([R], tl.float32)
    acc = tl.zeros([R, D], tl.float32)
    for c in range(0, nch):
        base = (t * tl.num_programs(1) + kh) * NC + c
        mc = tl.load(PM + base * R + r)
        lc = tl.load(PL + base * R + r)
        ac = tl.load(PA + (base * R + r)[:, None] * D + d[None, :])
        mn = tl.maximum(m, mc)
        a = tl.where(m == float("-inf"), 0.0, tl.exp(m - mn))
        b = tl.where(mc == float("-inf"), 0.0, tl.exp(mc - mn))
        l = l * a + lc * b
        acc = acc * a[:, None] + ac * b[:, None]
        m = mn
    o = acc / l[:, None]
    tl.store(O + (row0 + qi)[:, None] * so_m + hq[:, None] * so_h + d[None, :], o.to(tl.bfloat16), mask=valid[:, None])


@triton.jit
def _attn2(Q, KC, VC, VS, O, T_SLOT, T_ROW, T_N, T_POS, scale, W, sq_m, sq_h, sc_s, sc_p, sc_h, sv_s, sv_p, sv_h,
           sb_s, sb_p, sb_h, so_m, so_h, G: tl.constexpr, QT: tl.constexpr, D: tl.constexpr, BN: tl.constexpr,
           V4: tl.constexpr, NSINK: tl.constexpr, RING=0):
    """_attn with two options (other bytes than _attn, so only for kv "fp8v4" or windowed layers):
    W > 0: a row at position p sees keys k <= p with k >= p - W + 1 or k < NSINK (sliding window plus sinks); W = 0: all.
    Key block 0 (the sinks) comes first, then the blocks from the tile's first window block. A block that is fully masked
    for a row leaves its state exactly as it was (alpha = 1, p = 0), so rows get the same bits in any tiling.
    V4: V is 4-bit packed with fp16 scales per 32 values (see _qk_rope_cache); the PV product runs as two 64-wide halves.
    RING > 0: the layer's cache is block 0 plus a ring of RING positions (a multiple of BN, see _qk_rope_cache), so a key
    block is contiguous; the same values are read as from a full cache, so the bits do not change."""
    t = tl.program_id(0)
    kh = tl.program_id(1)
    slot = tl.load(T_SLOT + t).to(tl.int64)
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
    dh = tl.arange(0, HALF)
    q = tl.load(Q + (row0 + qi)[:, None] * sq_m + hq[:, None] * sq_h + d[None, :], mask=valid[:, None], other=0.0)
    m_i = tl.full([R], float("-inf"), tl.float32)
    l_i = tl.zeros([R], tl.float32)
    acc1 = tl.zeros([R, HALF], tl.float32)
    acc2 = tl.zeros([R, HALF], tl.float32)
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
        ci = kp
        if RING > 0:
            ci = tl.where(blk == 0, 0, BN + ((blk - 1) * BN) % RING) + tl.arange(0, BN)
        k = tl.load(kb + ci[:, None] * sc_p + d[None, :], mask=km[:, None], other=0.0).to(tl.bfloat16)
        sc = tl.dot(q, tl.trans(k)) * scale
        vis = kp[None, :] <= qpos[:, None]
        if W > 0:
            vis = vis & ((kp[None, :] >= qpos[:, None] - W + 1) | (kp[None, :] < NSINK))
        sc = tl.where(vis, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        pb = p.to(tl.bfloat16)
        if V4:
            byte = tl.load(vb + ci[:, None] * sv_p + dh[None, :], mask=km[:, None], other=136).to(tl.int32)
            s1 = tl.load(sb + ci[:, None] * sb_p + (dh // 32)[None, :], mask=km[:, None], other=0.0).to(tl.float32)
            s2 = tl.load(sb + ci[:, None] * sb_p + (HALF // 32 + dh // 32)[None, :], mask=km[:, None], other=0.0).to(tl.float32)
            v1 = (((byte & 15) - 8).to(tl.float32) * s1).to(tl.bfloat16)
            v2 = (((byte >> 4) - 8).to(tl.float32) * s2).to(tl.bfloat16)
        else:
            v1 = tl.load(vb + ci[:, None] * sv_p + dh[None, :], mask=km[:, None], other=0.0).to(tl.bfloat16)
            v2 = tl.load(vb + ci[:, None] * sv_p + HALF + dh[None, :], mask=km[:, None], other=0.0).to(tl.bfloat16)
        acc1 = acc1 * alpha[:, None] + tl.dot(pb, v1)
        acc2 = acc2 * alpha[:, None] + tl.dot(pb, v2)
        m_i = m_new
    o1 = acc1 / l_i[:, None]
    o2 = acc2 / l_i[:, None]
    ob = O + (row0 + qi)[:, None] * so_m + hq[:, None] * so_h
    tl.store(ob + dh[None, :], o1.to(tl.bfloat16), mask=valid[:, None])
    tl.store(ob + HALF + dh[None, :], o2.to(tl.bfloat16), mask=valid[:, None])


@triton.jit
def _silu_mul(GU, Y, I, sg, sy, BLOCK: tl.constexpr):
    """Y[row] = silu(G) * U (fp32 math, bf16 out) for GU = [G | U] (each I wide)."""
    row = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < I
    g = tl.load(GU + row * sg + c, mask=m, other=0.0).to(tl.float32)
    u = tl.load(GU + row * sg + I + c, mask=m, other=0.0).to(tl.float32)
    tl.store(Y + row * sy + c, (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16), mask=m)



def layer_windows(cfg, windows=None, nsink=4):
    """(per-layer window list, sinks): 0 = global layer, W = sliding window of W keys incl. the query plus nsink sinks.
    From windows if given, else the checkpoint's config.json: "ilogs_window" {window, sinks, windowed_layers} (written by
    research/compress/ilogs_research/finetune/train.py --window-global) or "ilogs_windows" (a list per layer); else all global."""
    w, ns = _layer_windows(cfg, windows, nsink)
    from ilogs.engine.intv3_ref import win_list, win_map
    if win_list():  # ILOGS_WIN_LIST speed probe (the same list as IntV3.win)
        return win_list(), ns
    wm = win_map()  # ILOGS_WIN_MAP speed probe (the same mapping as IntV3.win)
    return ([wm.get(x, x) if x else x for x in w] if wm else w), ns


def _layer_windows(cfg, windows=None, nsink=4):
    L = cfg["num_hidden_layers"]
    if windows is not None:
        return [int(x) for x in windows], nsink
    w = cfg.get("ilogs_window")
    if w:
        wl = set(int(i) for i in w["windowed_layers"])
        return [int(w["window"]) if i in wl else 0 for i in range(L)], int(w.get("sinks", nsink))
    w = cfg.get("ilogs_windows")
    return ([int(x) for x in w] if w else [0] * L), nsink


def ring_sizes(windows, ring_rows, max_len):
    """Per layer 0 (full cache of max_len positions) or the ring length R: with ring_rows > 0 a windowed layer keeps block 0
    (the sinks) and a ring of W + ring_rows - 1 positions rounded up to BN_ATT, enough while no forward call writes more
    than ring_rows positions of one slot (callers keep to that). Cache length of a ring layer: BN_ATT + R."""
    out = []
    for W in windows:
        R = -(-(W + ring_rows - 1) // BN_ATT) * BN_ATT if ring_rows and W else 0
        out.append(R if R and BN_ATT + R < max_len else 0)
    return out

# ---------------------------------------------------------------- model
class Qwen3Engine:
    """Weights of a Hugging Face Qwen3 checkpoint (bf16), a slot KV cache and the forward pass.

    forward(tokens, slots, pos, tiles) runs rows (token, slot, position): each tile (slot, first row, n, first position)
    names n <= QPT consecutive rows of one slot at consecutive positions; rows must be grouped into tiles in order.
    The rows' k/v go to the cache first, so a row attends to every earlier position of its slot (written in this or an
    earlier call) and itself. Returns the final hidden states [rows, hidden] (bf16); logits(h) gives [rows, vocab]."""

    def __init__(self, path, slots, max_len, device="cuda", kv_dtype=torch.bfloat16, fuse=False, split_gemm=False, v4=False,
                 windows=None, nsink=4, ring_rows=0, vocab=None, attn_split=0):
        from safetensors import safe_open
        cfg = json.load(open(os.path.join(path, "config.json")))
        self.cfg = cfg
        self.H, self.NH, self.NKV, self.D = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.L, self.I, self.V, self.eps = cfg["num_hidden_layers"], cfg["intermediate_size"], cfg["vocab_size"], cfg["rms_norm_eps"]
        assert self.NH % self.NKV == 0 and self.D == 128
        self.G = self.NH // self.NKV
        assert QPT * self.G >= 16
        f = safe_open(os.path.join(path, "model.safetensors"), "pt", device=device)
        g = lambda k: f.get_tensor(k).to(torch.bfloat16).contiguous()  # noqa: E731
        self.embed = g("model.embed_tokens.weight")
        self.lm_head = self.embed if cfg.get("tie_word_embeddings", True) else g("lm_head.weight")
        if vocab:  # research/compress/ilogs_research/vocab.py: logits over the first `vocab` tokens only (the input embedding keeps every row)
            self.lm_head, self.V = self.lm_head[:int(vocab)], int(vocab)
        self.norm = g("model.norm.weight")
        self.layers = []
        for i in range(self.L):
            p = f"model.layers.{i}."
            self.layers.append(dict(
                ln1=g(p + "input_layernorm.weight"), ln2=g(p + "post_attention_layernorm.weight"),
                qkv=torch.cat([g(p + "self_attn.q_proj.weight"), g(p + "self_attn.k_proj.weight"), g(p + "self_attn.v_proj.weight")]).contiguous(),
                o=g(p + "self_attn.o_proj.weight"), qn=g(p + "self_attn.q_norm.weight"), kn=g(p + "self_attn.k_norm.weight"),
                gu=torch.cat([g(p + "mlp.gate_proj.weight"), g(p + "mlp.up_proj.weight")]).contiguous(),
                down=g(p + "mlp.down_proj.weight")))
        theta = cfg.get("rope_theta", 1e6)
        inv = 1.0 / (theta ** (torch.arange(0, self.D, 2, dtype=torch.float64) / self.D))
        ang = torch.arange(max_len, dtype=torch.float64)[:, None] * inv[None]
        self.cos = ang.cos().float().to(device).contiguous()
        self.sin = ang.sin().float().to(device).contiguous()
        self.slots, self.max_len, self.device = slots, max_len, device
        self.windows, nsink = layer_windows(cfg, windows, nsink)
        assert len(self.windows) == self.L
        self.nsink = int(nsink)
        assert self.nsink <= BN_ATT
        self.ring_rows = int(ring_rows)
        self.ring = ring_sizes(self.windows, self.ring_rows, max_len)
        lens = [BN_ATT + r if r else max_len for r in self.ring]
        self.kv_dtype = kv_dtype  # bfloat16, or float8_e4m3fn (k and v rounded to e4m3, no scale; widened to bf16 in attention)
        self.kc = [torch.zeros((slots, n, self.NKV, self.D), dtype=kv_dtype, device=device) for n in lens]
        # v4: V as 4-bit pairs [slots, len, NKV, D / 2] uint8 plus fp16 scales [slots, len, NKV, D / 32]
        self.v4 = bool(v4)
        self.vc = [torch.zeros((slots, n, self.NKV, self.D // 2 if self.v4 else self.D), dtype=torch.uint8 if self.v4 else kv_dtype,
                               device=device) for n in lens]
        self.vs = [torch.zeros(slots, n, self.NKV, self.D // 32, dtype=torch.float16, device=device) for n in lens] if self.v4 else None
        # attn_split = CH > 0: global layers run split-K attention over fixed chunks of CH keys (_attn2s + _attn_comb; other
        # bytes than _attn2); windowed layers keep _attn2
        self.attn_split = int(attn_split)
        assert self.attn_split % BN_ATT == 0 and not (self.attn_split and v4)
        self.attn2 = self.v4 or any(self.windows) or bool(self.attn_split)  # other kernels and bytes than v8's _attn
        # zip tile size: a tile holds qt * G attention rows, and tl.dot of 64+ rows takes another MMA instruction (other score
        # bits, results/v9_zip), so zip tiles may only grow while unzip's and zip's rows both stay at most 32
        # unzip tiles: qdec = 16 / G positions (16 attention rows, the fewest tl.dot takes); plain decode fills one position,
        # so 8 positions at G = 4 would run twice the MMA work per key byte. Rows of at most 32 share one MMA instruction,
        # so zip tiles of up to 32 rows give the same bits (results/v9_split: 4 KV heads 1.3x to 1.5x faster attention)
        self.qdec = int(os.environ.get("ILOGS_QDEC", 0)) or max(1, 16 // self.G)  # ILOGS_QDEC: A/B timing only
        self.qzip = max(self.qdec, min(QZIP, 32 // self.G))
        assert self.qzip * self.G <= 32
        self.scale = 1.0 / math.sqrt(self.D)
        self.fuse = bool(fuse)  # fused SiLU-mul and residual add folded into the next rms norm (other bytes than fuse=False)
        GEMM_SPLIT[0] = bool(split_gemm)  # per-shape split-K GEMM configs (other bytes; one engine per process)

    def kv_bytes(self):
        b = lambda ts: sum(t.numel() * t.element_size() for t in ts) if ts else 0  # noqa: E731
        return b(self.kc) + b(self.vc) + b(self.vs)

    def _attention(self, i, qkv, lw, q, ao, slots, pos, tiles, M, T, qt):
        """Layer i: q/k norm and RoPE, k and v into the cache, attention of the rows into ao."""
        NH, NKV, D = self.NH, self.NKV, self.D
        kc, vc = self.kc[i], self.vc[i]
        if not self.attn2:  # v8's kernels and bytes
            _qk_rope_cache[(M, NH + 2 * NKV)](qkv, lw["qn"], lw["kn"], self.cos, self.sin, pos, slots, q, kc, vc,
                                              qkv.stride(0), q.stride(0), q.stride(1), kc.stride(0), kc.stride(1), kc.stride(2),
                                              self.eps, NH=NH, NKV=NKV, D=D)
            _attn[(T, NKV)](q, kc, vc, ao, tiles[0], tiles[1], tiles[2], tiles[3], self.scale, q.stride(0), q.stride(1),
                            kc.stride(0), kc.stride(1), kc.stride(2), ao.stride(0), D, G=self.G, QT=qt, D=D, BN=BN_ATT,
                            num_warps=4 if qt <= 16 else 8)
            return
        vs = self.vs[i] if self.v4 else vc
        _qk_rope_cache[(M, NH + 2 * NKV)](qkv, lw["qn"], lw["kn"], self.cos, self.sin, pos, slots, q, kc, vc,
                                          qkv.stride(0), q.stride(0), q.stride(1), kc.stride(0), kc.stride(1), kc.stride(2),
                                          self.eps, NH=NH, NKV=NKV, D=D, VS=vs, sv_s=vc.stride(0), sv_p=vc.stride(1),
                                          sv_h=vc.stride(2), sb_s=vs.stride(0), sb_p=vs.stride(1), sb_h=vs.stride(2), V4=self.v4,
                                          RING=self.ring[i], BN=BN_ATT)
        _attn2[(T, NKV)](q, kc, vc, vs, ao, tiles[0], tiles[1], tiles[2], tiles[3], self.scale, self.windows[i],
                         q.stride(0), q.stride(1), kc.stride(0), kc.stride(1), kc.stride(2), vc.stride(0), vc.stride(1),
                         vc.stride(2), vs.stride(0), vs.stride(1), vs.stride(2), ao.stride(0), D, G=self.G, QT=qt, D=D,
                         BN=BN_ATT, V4=self.v4, NSINK=self.nsink, RING=self.ring[i], num_warps=4 if qt <= 16 else 8)

    def forward(self, tokens, slots, pos, tiles, qt=QPT):
        """tiles: int32 [4, T] (slot, first row, n, first position); qt: the most positions per tile (QPT or QZIP)."""
        M = tokens.shape[0]
        H, NH, D = self.H, self.NH, self.D
        x = self.embed[tokens]  # residual stream [M, H] bf16
        hn = torch.empty_like(x)
        q = torch.empty(M, NH, D, dtype=torch.bfloat16, device=x.device)
        ao = torch.empty(M, NH * D, dtype=torch.bfloat16, device=x.device)
        T = tiles.shape[1]
        if self.fuse:
            return self._forward_fused(x, hn, q, ao, slots, pos, tiles, M, T, qt)
        for i, lw in enumerate(self.layers):
            _rmsnorm[(M,)](x, x, lw["ln1"], hn, x, x.stride(0), x.stride(0), hn.stride(0), self.eps, D=H, HAS_R=False)
            qkv = gemm(hn, lw["qkv"])
            self._attention(i, qkv, lw, q, ao, slots, pos, tiles, M, T, qt)
            a = gemm(ao, lw["o"])
            _rmsnorm[(M,)](a, x, lw["ln2"], hn, x, a.stride(0), x.stride(0), hn.stride(0), self.eps, D=H, HAS_R=True)
            gu = gemm(hn, lw["gu"])
            act = (torch.nn.functional.silu(gu[:, :self.I].float()) * gu[:, self.I:].float()).to(torch.bfloat16)
            m = gemm(act, lw["down"])
            x = (x.float() + m.float()).to(torch.bfloat16)
        out = torch.empty_like(x)
        _rmsnorm[(M,)](x, x, self.norm, out, x, x.stride(0), x.stride(0), out.stride(0), self.eps, D=H, HAS_R=False)
        return out

    def _forward_fused(self, x, hn, q, ao, slots, pos, tiles, M, T, qt=QPT):
        H = self.H
        x = x.clone()  # residual stream, updated in place by the norms
        m = None
        act = torch.empty(M, self.I, dtype=torch.bfloat16, device=x.device)
        for i, lw in enumerate(self.layers):
            if m is None:
                _rmsnorm[(M,)](x, x, lw["ln1"], hn, x, x.stride(0), x.stride(0), hn.stride(0), self.eps, D=H, HAS_R=False)
            else:  # x += m (the previous layer's MLP output), then the norm
                _rmsnorm[(M,)](m, x, lw["ln1"], hn, x, m.stride(0), x.stride(0), hn.stride(0), self.eps, D=H, HAS_R=True)
            qkv = gemm(hn, lw["qkv"])
            self._attention(i, qkv, lw, q, ao, slots, pos, tiles, M, T, qt)
            a = gemm(ao, lw["o"])
            _rmsnorm[(M,)](a, x, lw["ln2"], hn, x, a.stride(0), x.stride(0), hn.stride(0), self.eps, D=H, HAS_R=True)
            gu = gemm(hn, lw["gu"])
            _silu_mul[(M, triton.cdiv(self.I, 1024))](gu, act, self.I, gu.stride(0), act.stride(0), BLOCK=1024)
            m = gemm(act, lw["down"])
        out = torch.empty_like(x)
        _rmsnorm[(M,)](m, x, self.norm, out, x, m.stride(0), x.stride(0), out.stride(0), self.eps, D=H, HAS_R=True)
        return out

    def logits(self, h, out=None):
        return gemm(h, self.lm_head, out=out)


def tiles_for(slots, starts, counts, device="cuda", qt=QPT):
    """Rows of segments laid out in order (segment j: counts[j] rows at positions starts[j] .. of slot slots[j]):
    -> (row slot, row position, tiles int32 [4, T]) with each segment's rows cut into tiles of QPT."""
    ts, tr, tn, tp, rs, rp = [], [], [], [], [], []
    row = 0
    for s, p0, n in zip(slots, starts, counts):
        for a in range(0, n, qt):
            k = min(qt, n - a)
            ts.append(s); tr.append(row + a); tn.append(k); tp.append(p0 + a)
        rs += [s] * n; rp += list(range(p0, p0 + n)); row += n
    t = torch.tensor([ts, tr, tn, tp], dtype=torch.int32, device=device)
    return (torch.tensor(rs, dtype=torch.int32, device=device), torch.tensor(rp, dtype=torch.int32, device=device), t)
