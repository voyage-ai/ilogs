"""Static shape check of the rows-mode Metal launches without a GPU (Linux): torch.mps.compile_shader is replaced by a
mock whose kernels check, for the macros their library was compiled with (NKV, NQH, NJ, OW, HID, FFW), that every
buffer and grid of IV2Metal.step_rows / head_cdf / _gemm_h has the size the kernel indexes. The kernels do not run
(outputs are garbage); this catches host / macro mismatches only. The bit-exact check is iv2_metal.py ... rows on the Mac.

    python xplat/probes/iv2_metal_shapes.py <int-v3 model.safetensors> ...
"""
import math
import os
import re
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEF = dict(NKV=8, NQH=16, NJ=8, OW=2048, HID=1024, FFW=3072, DBLK=0)
SEEN = {}


class MockLib:
    def __init__(self, src):
        self.mac = dict(DEF)
        for k, v in re.findall(r"^#define (NKV|NQH|NJ|OW|HID|FFW|DBLK) (\d+)$", src.split("#include")[0], re.M):
            self.mac[k] = int(v)
        M = self.mac
        assert M["NJ"] * 2 == M["NQH"] and M["OW"] == M["NQH"] * 128 and M["NJ"] % M["NKV"] == 0, M

    def __getattr__(self, name):
        if name in ("gu_silub", "res_norm8b"):
            assert self.mac["DBLK"], f"{name} is compiled only with DBLK"
        return lambda *a, **kw: check(self.mac, name, a, kw)


def nel(t):
    return t.numel()


def check(M, name, a, kw):
    SEEN[name] = SEEN.get(name, 0) + 1
    th, gs = kw.get("threads"), kw.get("group_size")
    NQKV = M["NQH"] + 2 * M["NKV"]
    if name == "embed8":
        W, x = a[0], a[3]
        assert W.shape[1] == M["HID"] and x.shape[-1] == M["HID"] and th == nel(x), (W.shape, x.shape, th)
    elif name in ("norm8", "req8_rows"):
        x, G, X, prm = a[0], a[1], a[2], a[5]
        d = int(prm[0])
        assert x.shape[-1] == d and X.shape[-1] == d and G.numel() == d and th == x.shape[0] * 256, (name, x.shape, X.shape, d)
        if name == "norm8":
            assert d == M["HID"], (d, M)
        else:
            assert d == M["OW"], (d, M)
    elif name == "qkv_post_r":
        acc, m, Q, K, V = a[0], a[3], a[9], a[10], a[11]
        R = Q.shape[0]
        assert acc.shape[-1] == NQKV * 128 == m.numel() and acc.shape[1] == R, (acc.shape, NQKV)
        assert Q.shape[1:] == (M["NQH"], 128) and K.shape[1] == M["NKV"] and V.shape[1] == M["NKV"], (Q.shape, K.shape, M)
        assert th == R * NQKV * 128 and gs == 128
    elif name in ("attn_r", "attn_rv", "attn_rw"):
        Q, K, S, O, ev, A = a[0], a[1], a[3], a[4], a[11], a[12]
        R = S.shape[0]
        assert Q.shape[1] == M["NQH"] and K.shape[1] == M["NKV"] and S.shape[1:3] == (M["NJ"], 2), (Q.shape, K.shape, S.shape, M)
        assert O.shape[-1] == M["OW"] == A.shape[-1] == ev.numel() and th == R * M["NJ"] * 256, (O.shape, A.shape, ev.shape, th)
    elif name.startswith("attn_s1") or name.startswith("attn_s2"):
        Q, KV, S, Mp, pr = a[0], a[1], a[2], a[3], a[7] if name.startswith("attn_s1") else a[8]
        C = int(pr[7])
        assert Q.shape[1] == M["NQH"] and KV.shape[1] == M["NKV"] and S.shape[1] == M["NJ"] and Mp.shape[1:3] == (M["NJ"], C), (name, S.shape, Mp.shape)
        if name.startswith("attn_s2"):
            Ap = a[4]
            assert Ap.shape[1:] == (M["NJ"], C, 256)
        grouped = re.match(r"attn_s[12]g_\d", name)
        G = int(pr[14]) if grouped else S.shape[0]
        assert th == G * M["NJ"] * C * 256, (name, th, G, M["NJ"], C)
    elif name == "attn_s3":
        Ap, O, pr, ev, A = a[0], a[2], a[3], a[4], a[5]
        assert Ap.shape[1] == M["NJ"] and O.shape[-1] == M["OW"] == A.shape[-1] == ev.numel() and th == Ap.shape[0] * M["NJ"] * 256
    elif name == "res_norm8":
        acc, m, x, G, X = a[0], a[3], a[5], a[6], a[7]
        assert acc.shape[-1] == M["HID"] == m.numel() == x.shape[-1] == G.numel() == X.shape[-1], (acc.shape, x.shape, X.shape, M)
        assert th == x.shape[0] * 256
    elif name == "gu_silu":
        acc, m, h, D = a[0], a[3], a[6], a[7]
        R = D.shape[0]
        assert acc.shape[-1] == 2 * M["FFW"] == m.numel() and D.shape[-1] == M["FFW"] and h.numel() >= R * M["FFW"], (acc.shape, D.shape, M)
        assert th == R * 256
    elif name == "gu_silub":                  # block-scaled D8: D8 [R, FFW], exponents [R, FFW / DBLK]
        acc, m, E, D, pr = a[0], a[3], a[6], a[7], a[8]
        R = D.shape[0]
        assert M["FFW"] % M["DBLK"] == 0 and acc.shape == (int(pr[0]), R, 2 * M["FFW"]) and m.numel() == 2 * M["FFW"], (acc.shape, M)
        assert D.shape == (R, M["FFW"]) and E.shape == (R, M["FFW"] // M["DBLK"]) and a[9].shape == D.shape and th == R * 256 and gs == 256
    elif name == "res_norm8b":                # acc: one partial per block of DBLK inner terms
        acc, E, m, x, G, X = a[0], a[1], a[2], a[4], a[5], a[6]
        R, NB = x.shape[0], M["FFW"] // M["DBLK"]
        assert acc.shape == (NB, R, M["HID"]) and E.shape == (R, NB) and int(a[9][0]) == NB, (acc.shape, E.shape, M)
        assert m.numel() == M["HID"] == x.shape[-1] == G.numel() == X.shape[-1] and th == R * 256, (x.shape, X.shape, M)
    elif name == "gemv8":
        X, W, C, prm = a[0], a[1], a[2], a[3]
        B, N, K = (int(v) for v in prm)
        assert X.shape == (B, K) and W.shape == (N, K) and C.shape == (math.ceil(K / 1024), B, N) and N % 16 == 0 and K % 4 == 0, (X.shape, W.shape, C.shape, B, N, K)
        assert th == N // 16 * 128
    elif name.startswith("gemm_hs_"):
        A, W, C, B, N, K, Kc = a[:7]
        tm, tn = (int(v) for v in re.match(r"gemm_hs_(\d+)x(\d+)", name).groups())
        sg = int(gs[0]) // 32
        ks = C.shape[0]
        assert A.shape == (B, K) and W.shape == (N, K) and C.shape[1:] == (B, N), (name, A.shape, W.shape, C.shape, B, N, K)
        assert Kc <= 1024 and Kc % 32 == 0 and (ks - 1) * Kc < K <= ks * Kc and N % tn == 0, (name, K, Kc, ks, N)
        assert list(th) == [N // tn * 32 * sg, (B + tm - 1) // tm, ks], (name, th)
    elif name in ("head_cdf", "head_cdf2"):
        pass
    else:
        raise AssertionError(f"unchecked kernel {name}")


def run(path):
    torch.mps.compile_shader = MockLib
    import iv2_metal as IM
    import mps_kernels as MK
    import iv2
    IM._LIB.clear(); MK._LIB_T = None
    m = iv2.load_model(path, "cpu", int_mm=False)
    dev = m.dev
    m.dev = types.SimpleNamespace(type="mps")
    e = IM.IV2Metal(m, half=True)
    m.dev = e.dev = dev
    print(os.path.basename(os.path.dirname(path)), "shape", (e.nqh, e.dm), "ffs", sorted(set(e.ffs)), "hks", getattr(m, "hks", None), "d_block", e.dblk,
          "libraries", sorted(k for k in IM._LIB), flush=True)
    SEEN.clear()
    S = 9000
    c = e.new_rcache(4, S, E=4)
    cases = [                                          # (tokens, slots, positions): one row; draft groups; long global rows
        ([5], [0], [3]),
        ([5, 6, 7, 8, 9, 10, 11, 12, 13], [0, 0, 0, 0, 1, 1, 2, 2, 2], [10, 11, 12, 13, 300, 301, 40, 41, 42]),
        ([5, 6, 7, 8], [0, 0, 1, 3], [5000, 5001, 8000, 100]),
        ([1, 2, 3, 4, 5, 6, 7, 8] * 4, [0] * 32, list(range(32))),
    ]
    for half, gemv in ((True, 1), (True, 0), (False, 0)):   # half False: _gemm's torch fp32 chunks (these run on the CPU)
        IM.GEMV_MAX, e.half = gemv, half
        for tok, sl, ps in cases:
            Xh = e.step_rows(torch.tensor(tok), torch.tensor(sl), torch.tensor(ps), c)
            assert Xh.shape == (len(tok), e.dm)
            e.head_cdf(Xh, torch.tensor(tok), 1)
    if e.dblk:   # the block-scaled down GEMM's partials: block c of exactly DBLK inner terms
        R, K = 5, e.ffs[0]
        lin = m.layers[0]["down"]
        D = torch.randint(-127, 128, (R, K)).to(torch.float32)
        C, kc = e._gemm(lin, D, R, "chk", e.dblk)
        W = torch.cat(lin.wt, 0)
        assert kc == K // e.dblk and all(torch.equal(C[j], D[:, j * e.dblk:(j + 1) * e.dblk] @ W[j * e.dblk:(j + 1) * e.dblk]) for j in range(kc))
        print("  block-chunked down GEMM (torch fp32 path): partial c = block c", flush=True)
    print("  kernels checked:", dict(sorted(SEEN.items())), flush=True)
    return True


if __name__ == "__main__":
    for p in sys.argv[1:]:
        run(p)
    print("IV2_METAL_SHAPES_OK")
