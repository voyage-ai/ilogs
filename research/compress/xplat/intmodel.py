"""ilogs-int-v1: Qwen3-0.6B-Base as an integer function, one torch implementation for cpu / cuda / mps.

Every value is an integer. The big matmuls (linear layers, LM head) run as fp32 GEMMs on integer-valued operands with
||x||_2 <= 2^12 and ||w_row||_2 <= 2^12, so by Cauchy-Schwarz every product and partial sum is an integer of magnitude
<= 2^24: exact in fp32 in any order, on any IEEE backend. Attention matmuls (|q.k| < 2^30, |sum p v| < 2^31) run in
fp64 (exact below 2^53) where the device has it, else as fp32 GEMMs on 8-bit halves, each below 2^24 (mode "split").
Everything else is int64 torch (intops.py): add-then-arithmetic-shift rounding, table lookups, non-negative division.
Hence a row's result does not depend on batch size, on the other rows of a prefill, or on the device.

    m = IntModel(device="cpu")                    # reads /data20/chandan.singh/models/ilogs-int-v1/model.safetensors
    cache = m.new_cache(batch, max_len)
    hid = m.forward(tokens[B, T], cache)          # prefill (T > 1) or a decode step (T = 1); appends to the cache
    logits = m.logits(hid.reshape(-1, 1024))      # int32 [rows, V], Q.10  (-> intcdf)

Formats: residual int Q.16 (saturating at int32); q, k int16 with L2 < 2^15 (after q/k-norm and RoPE); V int16 with a
static per-channel scale; gate/up/h Q.12; logits Q.10. KV cache: K, V int16 [B, T, 8, 128] per layer.
"""
import hashlib, json, os
import torch
from safetensors import safe_open

try:
    from . import intops as O
except ImportError:  # run as a script from xplat/
    import intops as O
MK = O._mk  # mps_kernels or None

MODEL_DIR = os.environ.get("ILOGS_INT_MODEL", "/data20/chandan.singh/models/ilogs-int-v1")
L, H, HK, HD, DM, FF, V = 28, 16, 8, 128, 1024, 3072, 151936
I64, F32 = torch.int64, torch.float32
BOUND = 1 << 24
SAT = (1 << 31) - 1
ATTN_NH = os.environ.get("XPLAT_ATTN_NH", "1") != "0"   # decode: attention + normalize in one Metal launch
WS_REUSE = os.environ.get("XPLAT_WS", "1") != "0"      # decode: reuse kernel output buffers (mps_kernels._e)
NEG = -(1 << 40)


GEMM_T = {1024: 4079, 2048: 4072, 3072: 4067}   # 4096 - ceil(sqrt(d) / 2) - 1, as integer constants (no float at run time)


def gemm_target(d):
    return GEMM_T[d]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


class Cache:
    """KV cache. Modes f64 / split / int: K, V int16 [B, T, 8, 128] per layer. Mode cf32: the same integers kept in the
    form the fp32 attention GEMMs read, so no step converts the whole cache: Kt fp32 [B, 8, 128, T] (|k| < 2^15, exact)
    and V's halves Vh = (V + 128) >> 8 in [-128, 128], Vl = V - 256 Vh in [-128, 127], fp32 [B, 8, T, 128]."""

    def __init__(self, B, max_len, device, mode="f64"):
        self.mode, self.max_len, self.len = mode, max_len, 0
        if mode == "cf32":
            self.Kt = [torch.zeros(B, HK, HD, max_len, dtype=F32, device=device) for _ in range(L)]
            self.Vh = [torch.zeros(B, HK, max_len, HD, dtype=F32, device=device) for _ in range(L)]
            self.Vl = [torch.zeros(B, HK, max_len, HD, dtype=F32, device=device) for _ in range(L)]
        else:
            self.K = [torch.zeros(B, max_len, HK, HD, dtype=torch.int16, device=device) for _ in range(L)]
            self.V = [torch.zeros(B, max_len, HK, HD, dtype=torch.int16, device=device) for _ in range(L)]

    def put(self, l, pos0, k, v):
        """k int64 [B, T, 8, 128] (|k| < 2^15), v int64 [B, T, 8, 128] (|v| <= VLIM < 2^15) at positions pos0.."""
        T = k.shape[1]
        if self.mode == "cf32":
            self.Kt[l][..., pos0:pos0 + T] = k.permute(0, 2, 3, 1).to(F32)
            v = v.permute(0, 2, 1, 3)
            vh = (v + 128) >> 8
            self.Vh[l][:, :, pos0:pos0 + T] = vh.to(F32)
            self.Vl[l][:, :, pos0:pos0 + T] = (v - (vh << 8)).to(F32)
        else:
            self.K[l][:, pos0:pos0 + T] = k.to(torch.int16)
            self.V[l][:, pos0:pos0 + T] = v.to(torch.int16)


def _pin_float_env(dev):
    """The exactness proofs assume plain fp32 / fp16 matmuls. Undo or refuse what other code in the process may have
    switched on: TF32 on CUDA (torch.set_float32_matmul_precision("high") sets it globally; TF32 keeps 10 mantissa
    bits, the weights need 12), the cuBLAS TF32 override env var, and autocast (fp32 -> fp16 / bf16 matmuls)."""
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0") not in ("", "0"):
            raise RuntimeError("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE is set: fp32 matmuls may run in TF32 and break the "
                               "bit-exact integer model; unset it")
    if torch.is_autocast_enabled(dev.type):
        raise RuntimeError(f"autocast is on for {dev.type}: the integer model needs plain fp32 matmuls; call it outside "
                           "torch.autocast")


class Linear:
    """w fp32 [out, in] (integer-valued), m, sh int64 [out]. Several source layers may be concatenated along out."""
    def __init__(self, f, names, device):
        self.w = torch.cat([f.get_tensor(n + ".w") for n in names]).to(device=device, dtype=F32)
        self.m = torch.cat([f.get_tensor(n + ".m") for n in names]).to(device)
        self.sh = torch.cat([f.get_tensor(n + ".sh") for n in names]).to(device)
        self.half = (torch.ones_like(self.sh) << (self.sh - 1))


class IntModel:
    def __init__(self, device="cpu", path=None, check=False, attn=None, generic=None, verify_sha=False, attn_elems=1 << 26):
        """check: assert every bound and compare every GEMM with an fp64 CPU reference (slow).
        attn: 'fused' (alias 'mtl') | 'cf32' | 'f64' | 'split' | 'int' (int64 matmul, CPU reference); default f64 on
        cuda, 'fused' on MPS / CPU when their kernel module (mps_kernels / cpu_kernels) is available, else cf32.
        'fused': int16 cache, the forward as fused integer kernels (_forward_fused), decode attention in one kernel.
        generic: force the device-independent division / sqrt path (default: only where int64 division is not trusted)."""
        self.dev = torch.device(device)
        path = path or os.path.join(MODEL_DIR, "model.safetensors")
        if verify_sha:
            want = open(path + ".sha256").read().split()[0]
            assert file_sha256(path) == want, "model file hash mismatch"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.check, self.generic = check, generic
        # cf32 (fp32 cache, no per-step cache conversion): MPS decode step 441 -> 135 ms at B = 64, CPU 654 -> 464 ms;
        # same logits hash. CUDA keeps f64 until cf32 is timed there.
        # fused kernels (NOTES Sec. 7d): MPS step at B = 64 with 256 keys 64 -> 25 ms; cache 1/3 of cf32.
        self.kern = None if check else O.kernels(self.dev)            # same integers as the torch code
        self.metal = self.kern is not None and self.kern is O._mk
        attn = "fused" if attn == "mtl" else attn
        self.attn = attn or ("f64" if self.dev.type == "cuda" else "fused" if self.kern is not None else "cf32")
        assert self.attn != "fused" or self.kern is not None, "attn='fused' needs a kernel module and check=False"
        self.attn_elems = attn_elems
        self.stat = dict(max_acc=0, max_qk=0, max_pv=0, v_sat=0, res_sat=0, max_res=0)
        dev = self.dev
        with safe_open(path, "pt") as f:
            self.meta = json.loads(f.metadata()["ilogs"])
            assert self.meta["format"] == "ilogs-int-v1"
            self.emb = f.get_tensor("emb").to(dev)
            self.cos = f.get_tensor("rope.cos").to(dev)
            self.sin = f.get_tensor("rope.sin").to(dev)
            self.sig = f.get_tensor("tab.sig").to(dev).to(I64)
            self.exp_att = f.get_tensor("tab.exp_att").to(dev).to(I64)
            self.exp_cdf = f.get_tensor("tab.exp_cdf").to(dev).to(I64)
            self.layers = []
            for l in range(L):
                p = f"l{l}."
                MS = f.get_tensor(p + "MS")
                self.layers.append(dict(
                    qkv=Linear(f, [p + "q", p + "k", p + "v"], dev), o=Linear(f, [p + "o"], dev),
                    gu=Linear(f, [p + "gate", p + "up"], dev), down=Linear(f, [p + "down"], dev),
                    Gq=f.get_tensor(p + "Gq").to(dev), Gk=f.get_tensor(p + "Gk").to(dev), M=int(MS[0]), S=int(MS[1])))
            self.head = Linear(f, ["head"], dev)
            self.head16 = self.head.w.to(torch.int16) if self.metal else None
        # MPS: exact half GEMMs on the matrix units (mps_kernels.gemm_h) where Metal 4 tensor ops compile
        self.half = self.metal and not check and MK.lib_t() is not None
        if self.half:
            for p in self.layers:
                for n in ("qkv", "o", "gu", "down"):
                    p[n].hl = MK.HalfLin(p[n].w, MK.HOT_DIMS if n in ("qkv", "gu") else ())
            self.head.hl = MK.HalfLin(self.head.w, MK.HOT_DIMS)
        self.TQ, self.VLIM = self.meta["TQ"], self.meta["VLIM"]
        self.t_dm, self.t_o, self.t_ff = gemm_target(DM), gemm_target(H * HD), gemm_target(FF)

    def new_cache(self, B, max_len):
        return Cache(B, max_len, self.dev, "cf32" if self.attn == "cf32" else "int16")

    # ------------------------------------------------------------------ exact matmuls
    def _mx(self, k, v):
        self.stat[k] = max(self.stat[k], int(v))

    def gemm(self, X, w):
        """X int64 [..., in] with ||X|| <= 2^12, w fp32 integer-valued [out, in] with row norms <= 2^12 -> int64."""
        acc = torch.matmul(X.to(F32), w.t()).to(I64)
        if self.check:
            assert int((X * X).sum(-1).max()) <= BOUND, "GEMM input norm bound"
            ref = (X.reshape(-1, X.shape[-1]).cpu().double() @ w.cpu().double().t()).to(I64).reshape(acc.shape)
            assert bool((acc.cpu() == ref).all()), "fp32 GEMM is not exact on this device"
            self._mx("max_acc", acc.abs().max())
        return acc

    def _mm(self, a, b, mode):
        if mode == "int":
            return torch.matmul(a.to(I64), b.to(I64))
        if mode == "f64":
            return torch.matmul(a.to(torch.float64), b.to(torch.float64)).to(I64)
        return torch.matmul(a.to(F32), b.to(F32)).to(I64)

    def mm_qk(self, Q, Kt):
        """Q [.., R, 128], Kt [.., 128, S], rows / columns with L2 < 2^15 -> exact Q @ Kt (|.| < 2^30)."""
        if self.attn not in ("split", "fused"):
            return self._mm(Q, Kt, self.attn)
        Q, Kt = Q.to(I64), Kt.to(I64)
        qh, kh = Q >> 8, Kt >> 8                    # ||.h|| <= 128 + sqrt(128)
        ql, kl = Q - (qh << 8), Kt - (kh << 8)      # in [0, 255]: ||.l|| <= 255 sqrt(128) = 2885; 2885^2 < 2^24
        f = lambda a, b: self._mm(a, b, "f32")
        return (f(qh, kh) << 16) + ((f(qh, kl) + f(ql, kh)) << 8) + f(ql, kl)

    def mm_pv(self, P, Vt):
        """P [.., R, S] in [0, 2^16] with row sums <= 2^16 + S/2, Vt [.., S, 128] with |V| < 2^15 -> exact P @ Vt."""
        if self.attn not in ("split", "fused"):
            return self._mm(P, Vt, self.attn)
        S = P.shape[-1]
        assert S <= 65536
        Vt = Vt.to(I64)
        ph, pl = P >> 8, P & 255                     # sum ph <= 256 + S/512 <= 384: 384 * 32767 < 2^24
        out = self._mm(ph, Vt, "f32") << 8
        vh = (Vt + 128) >> 8                         # [-128, 128]
        vl = Vt - (vh << 8)                          # [-128, 127]
        for s in range(0, S, 512):                   # 512 * 255 * 128 < 2^24
            a = pl[..., s:s + 512]
            out = out + (self._mm(a, vh[..., s:s + 512, :], "f32") << 8) + self._mm(a, vl[..., s:s + 512, :], "f32")
        return out

    # ------------------------------------------------------------------ layers
    def lin_n(self, X, lin, int32=False):
        """Linear after an RMSNorm: y_Q = floor(acc * m / 2^sh + 1/2)."""
        if self.kern is not None:
            return self.kern.lin_n(torch.matmul(X.to(F32), lin.w.t()), lin.m, lin.sh, int32)
        y = (self.gemm(X, lin.w) * lin.m + lin.half) >> lin.sh
        return y.to(torch.int32) if int32 else y

    def lin_u(self, x, t, lin):
        """Linear of an un-normalized integer vector: normalize, GEMM, y_Q = round(acc * s * m * 2^(s0 - sh))."""
        X, s, s0 = O.normalize(x, t, self.generic)
        if self.metal:
            return MK.lin_u(torch.matmul(X.to(F32), lin.w.t()), s, s0, lin.m, lin.sh)
        return O.requant(self.gemm(X, lin.w) * s * lin.m, lin.sh - s0)

    def qk_norm(self, q, G, pos0):
        """q [B, T, h, 128] (any scale) -> int with L2 < 2^15: normalize, gain (Q1.14), RoPE (Q1.14 table)."""
        X, _, _ = O.normalize(q, self.TQ, self.generic)
        X = (X * G + (1 << 13)) >> 14
        T = q.shape[1]
        c = self.cos[pos0:pos0 + T].to(I64)[None, :, None, :]
        s = self.sin[pos0:pos0 + T].to(I64)[None, :, None, :]
        a, b = X[..., :HD // 2], X[..., HD // 2:]
        out = torch.cat([(a * c - b * s + (1 << 13)) >> 14, (b * c + a * s + (1 << 13)) >> 14], -1)
        if self.check:
            assert int((out * out).sum(-1).max()) < 1 << 30, "q/k norm bound"
        return out

    def attention(self, Q, K, Vc, pos0, M, S):
        """Q int64 [B, T, 16, 128] at positions pos0.., K, Vc int16 [B, pos0 + T, 8, 128] -> int64 [B, T, 2048]."""
        B, T = Q.shape[:2]
        Sx = K.shape[1]
        Qg = Q.view(B, T, HK, 2, HD).permute(0, 2, 3, 1, 4).reshape(B, HK, 2 * T, HD)
        Kt = K.permute(0, 2, 3, 1)                   # [B, 8, 128, S]
        Vt = Vc.permute(0, 2, 1, 3)                  # [B, 8, S, 128]
        mask = None
        if T > 1:
            mask = torch.arange(Sx, device=self.dev)[None, :] <= pos0 + torch.arange(T, device=self.dev)[:, None]
            mask = mask.repeat(2, 1)                 # rows: (j, t) -> j * T + t
        outs = []
        step = max(1, self.attn_elems // (HK * 2 * T * Sx))
        for b in range(0, B, step):
            acc = self.mm_qk(Qg[b:b + step], Kt[b:b + step])          # [b, 8, 2T, S]
            if self.check:
                self._mx("max_qk", acc.abs().max())
                assert int(acc.abs().max()) < 1 << 30
            P = self._softmax(acc, mask, M, S)
            o = self.mm_pv(P, Vt[b:b + step])        # [b, 8, 2T, 128]
            if self.check:
                assert int(P.sum(-1).max()) <= 65536 + Sx // 2
                self._mx("max_pv", o.abs().max())
                assert int(o.abs().max()) < 1 << 31
            outs.append(o)
        o = torch.cat(outs) if len(outs) > 1 else outs[0]
        return o.view(B, HK, 2, T, HD).permute(0, 3, 1, 2, 4).reshape(B, T, H * HD)

    def _softmax(self, acc, mask, M, S):
        """Integer softmax of the scores acc int64 [.., R, S]: P in [0, 2^16], row sum <= 2^16 + S/2."""
        if mask is not None:
            acc = torch.where(mask, acc, torch.full_like(acc, NEG))
        d = (acc.amax(-1, keepdim=True) - acc).clamp(max=(1 << 31) - 1)
        e = self.exp_att[((d * M) >> S).clamp(max=4095)]
        if mask is not None:
            e = e * mask
        E = e.sum(-1, keepdim=True)              # 2^15 <= E <= S 2^15
        r = O.idiv(torch.full_like(E, 1 << 44), E, self.generic, qbits=30)
        return (e * r + (1 << 27)) >> 28         # ~ e 2^16 / E

    def attention_c(self, Q, cache, l, pos0, M, S):
        """Mode cf32: the same integers as attention(), from the fp32 cache (Cache docstring). Q is cut into 5-bit
        pieces, q = q2 2^10 + q1 2^5 + q0 (||q1||, ||q0|| <= 31 sqrt(128) < 351, ||q2|| <= 2^5 + sqrt(128)), so with
        ||k|| < 2^15 every partial sum of a piece . k is below 351 * 2^15 < 2^24; P is cut into ph = P >> 8 (sum over a
        row <= 2^8 + S/512) and pl = P & 255, multiplied by Vh, Vl in blocks of 512 keys (512 * 255 * 128 < 2^24)."""
        B, T = Q.shape[:2]
        Sx = pos0 + T
        R = 2 * T
        Qg = Q.view(B, T, HK, 2, HD).permute(0, 2, 3, 1, 4).reshape(B, HK, R, HD)
        Kt, Vh, Vl = cache.Kt[l][..., :Sx], cache.Vh[l][:, :, :Sx], cache.Vl[l][:, :, :Sx]
        mask = None
        if T > 1:
            mask = torch.arange(Sx, device=self.dev)[None, :] <= pos0 + torch.arange(T, device=self.dev)[:, None]
            mask = mask.repeat(2, 1)
        outs = []
        step = max(1, self.attn_elems // (HK * R * Sx))
        for b in range(0, B, step):
            q = Qg[b:b + step]
            m = torch.matmul(torch.cat([q >> 10, (q >> 5) & 31, q & 31], 2).to(F32), Kt[b:b + step]).to(I64)
            acc = (m[:, :, :R] << 10) + (m[:, :, R:2 * R] << 5) + m[:, :, 2 * R:]
            if self.check:
                self._mx("max_qk", acc.abs().max())
                assert int(acc.abs().max()) < 1 << 30
            P = self._softmax(acc, mask, M, S)
            ph, pl = P >> 8, P & 255
            o = 0
            for s in range(0, Sx, 512):
                Pc = torch.cat([ph[..., s:s + 512], pl[..., s:s + 512]], 2).to(F32)
                A = torch.matmul(Pc, Vh[b:b + step, :, s:s + 512]).to(I64)
                C = torch.matmul(Pc, Vl[b:b + step, :, s:s + 512]).to(I64)
                o = o + (A[:, :, :R] << 16) + ((C[:, :, :R] + A[:, :, R:]) << 8) + C[:, :, R:]
            if self.check:
                assert int(P.sum(-1).max()) <= 65536 + Sx // 2
                self._mx("max_pv", o.abs().max())
                assert int(o.abs().max()) < 1 << 31
            outs.append(o)
        o = torch.cat(outs) if len(outs) > 1 else outs[0]
        return o.view(B, HK, 2, T, HD).permute(0, 3, 1, 2, 4).reshape(B, T, H * HD)

    def attention_p(self, Q, K, V, pos0, M, S, chunk=256):
        """Mode fused, T > 1 (prefill): the integers of attention() from the int16 cache K, V [B, Sx, 8, 128] with exact
        fp32 GEMMs: scores from 5-bit Q pieces (as attention_c), the scores -> P step as one kernel (kern.softmax_c),
        then P . [vh | vl] (v = 256 vh + vl, |vh| <= 2^7, -2^7 <= vl < 2^7) in one GEMM over all keys, and
        sum P v = (P vh << 8) + P vl. That GEMM is exact: sum_s P_s <= 2^16 + Sx / 2 (P_s = (e_s r + 2^27) >> 28, sum e_s r <= 2^44), so every
        partial sum is below 2^7 (2^16 + Sx / 2) < 2^24 for Sx < 2^17. Queries go in chunks of `chunk` positions, each
        against only the keys it can see (causal); rows are independent, so the integers do not depend on chunking."""
        B, T = Q.shape[:2]
        Sx = pos0 + T
        assert Sx < 1 << 17
        Kf = K[:, :Sx].permute(0, 2, 1, 3).to(F32)                       # [B, 8, Sx, 128]
        Vi = V[:, :Sx].permute(0, 2, 1, 3).to(torch.int32)               # [B, 8, Sx, 128]
        vh = (Vi + 128) >> 8
        VV = torch.cat([vh, Vi - (vh << 8)], 3).to(F32)                  # [B, 8, Sx, 256]
        del Vi, vh
        mk = self.metal
        out = torch.empty((B, T, H * HD), dtype=I64, device=Q.device) if mk else None
        outs = []
        for t0 in range(0, T, chunk):
            Tc = min(chunk, T - t0)
            n, R = pos0 + t0 + Tc, 2 * Tc
            if mk:
                Qp = MK.q_pieces(Q.reshape(B, T, H * HD), t0, Tc)
            else:
                q = Q[:, t0:t0 + Tc].reshape(B, Tc, HK, 2, HD).permute(0, 2, 3, 1, 4).reshape(B, HK, R, HD)
                Qp = torch.cat([q >> 10, (q >> 5) & 31, q & 31], 2).to(F32)
            step = max(1, self.attn_elems // (HK * R * n))
            for b in range(0, B, step):
                m = torch.matmul(Qp[b:b + step], Kf[b:b + step, :, :n].transpose(2, 3))
                Pc = self.kern.softmax_c(m, R, Tc, pos0 + t0, self.exp_att, M, S)
                del m
                D = torch.matmul(Pc, VV[b:b + step, :, :n])                 # [b, 8, R, 256]
                del Pc
                if mk:
                    MK.pv_combine(D, out, b, t0)
                    continue
                D = D.to(I64)
                o = (D[..., :HD] << 8) + D[..., HD:]
                outs.append((t0, b, o.view(-1, HK, 2, Tc, HD).permute(0, 3, 1, 2, 4).reshape(-1, Tc, H * HD)))
        if mk:
            return out
        out = torch.empty((B, T, H * HD), dtype=I64, device=Q.device)
        for t0, b, o in outs:
            out[b:b + o.shape[0], t0:t0 + o.shape[1]] = o
        return out

    def silu_mul(self, g, u):
        """Q.12 silu(g) * u: sigmoid from a Q0.16 table at step 2^-6 with linear interpolation, sigma(-g) = 1 - sigma(g)."""
        a = g.abs()
        idx = (a >> 6).clamp(max=1024)
        fr = torch.where(idx >= 1024, torch.zeros_like(a), a & 63)
        s0 = self.sig[idx]
        sg = s0 + (((self.sig[idx + 1] - s0) * fr + 32) >> 6)
        sg = torch.where(g < 0, 65536 - sg, sg)
        return (((g * sg + (1 << 15)) >> 16) * u + (1 << 11)) >> 12

    def _res(self, x):
        if self.check:
            self._mx("max_res", x.abs().max())
            self.stat["res_sat"] += int((x.abs() > SAT).sum())
        return x.clamp(-SAT, SAT)

    @torch.no_grad()
    def forward(self, tokens, cache, head=False):
        """See _forward. On devices without native int64 division the division / sqrt checks are deferred to one host
        sync per call; if any failed (not seen in practice), the call is redone with per-division checks, which fall
        back to the bitwise loops, so the result is the same either way."""
        _pin_float_env(self.dev)
        if self.check or O.native(self.dev) and not self.generic:
            return self._forward(tokens, cache, head)
        pos0 = cache.len
        O.defer(True)
        try:
            out = self._forward(tokens, cache, head)
        finally:
            bad = O.failed()
        if bad:
            self.stat["redo"] = self.stat.get("redo", 0) + 1
            cache.len = pos0
            out = self._forward(tokens, cache, head)
        return out

    def _forward_fused(self, tokens, cache, head=False):
        """_forward for attn='fused' with the fused kernels (Metal on MPS, C++ on CPU): normalize writes fp32 GEMM inputs, K / V go straight
        into the int16 cache, the residual add and clamp are in the lin_u epilogue (about 15 launches per layer
        instead of about 28). Same integers as _forward."""
        B, T = tokens.shape
        pos0 = cache.len
        assert pos0 + T <= cache.max_len <= self.cos.shape[0] and cache.mode == "int16"
        K = self.kern
        ws = self.__dict__.get("_ws") if T == 1 and WS_REUSE and self.metal else None
        if ws is not None:     # decode: no fresh allocations (mps_kernels._e)
            e = MK._e(ws, "emb", (B * T, self.emb.shape[1]), self.emb.dtype, self.dev)
            torch.index_select(self.emb, 0, tokens.to(self.dev).reshape(-1), out=e)
            x = MK._e(ws, "x0", (B, T, self.emb.shape[1]), I64, self.dev)
            x.copy_(e.view(B, T, -1))
        else:
            x = self.emb[tokens.to(self.dev)].to(I64)
        mm = (lambda X, lin: MK.gemm_h(X, lin.hl)) if self.half else (lambda X, lin: torch.matmul(X, lin.w.t()))
        if self.metal and os.environ.get("XPLAT_LAYER_FUSE", "1") != "0":
            if self.half and B * T > 1:    # one row: MPS's fp32 GEMV is faster (step 8.9 vs 10.1 ms)
                return self._forward_half(x, cache, pos0, T, head)
            return self._forward_metal(x, cache, pos0, T, lambda X, lin: torch.matmul(X, lin.w.t()))
        for l, p in enumerate(self.layers):
            X, _, _ = K.normalize(x, self.t_dm, f32=True)
            qkv = K.lin_n(mm(X, p["qkv"]), p["qkv"].m, p["qkv"].sh)
            q = K.qk_rope(qkv, 0, H, p["Gq"], self.cos, self.sin, pos0, self.TQ)
            K.kv_put(qkv, cache.K[l], cache.V[l], H * HD, p["Gk"], self.cos, self.sin, pos0, self.TQ, self.VLIM)
            if T == 1 and pos0 + 1 <= K.ATT_MAXS:
                o = K.attn_decode(q, cache.K[l], cache.V[l], self.exp_att, pos0 + 1, p["M"], p["S"])
            else:
                o = self.attention_p(q, cache.K[l][:, :pos0 + T], cache.V[l][:, :pos0 + T], pos0, p["M"], p["S"])
            X, s_, s0 = K.normalize(o, self.t_o, f32=True)
            x = K.lin_u_res(mm(X, p["o"]), s_, s0, p["o"].m, p["o"].sh, x, SAT)
            X, _, _ = K.normalize(x, self.t_dm, f32=True)
            h = K.silu_mul(K.lin_n(mm(X, p["gu"]), p["gu"].m, p["gu"].sh), self.sig)
            X, s_, s0 = K.normalize(h, self.t_ff, f32=True)
            x = K.lin_u_res(mm(X, p["down"]), s_, s0, p["down"].m, p["down"].sh, x, SAT)
        cache.len = pos0 + T
        X, _, _ = K.normalize(x, self.t_dm)
        return X

    def _forward_half(self, x, cache, pos0, T, head=False):
        """_forward_metal with the half GEMMs (mps_kernels.gemm_hx): each normalize also writes the split input of the
        next GEMM and each epilogue adds that GEMM's clamped-entry terms, so a GEMM is one launch. Same integers.
        Decode (T = 1) reuses one buffer per call site (self._ws): each is read before its site runs again (the next
        layer reads the residual / split written by this layer's down epilogue before that epilogue runs again)."""
        B = x.shape[0]
        R = B * T
        L = self.layers
        ws = None
        if T == 1 and WS_REUSE:
            ws = self.__dict__.setdefault("_ws", {})
        hx, _, _ = MK.normalize_h(x.view(R, -1), self.t_dm, L[0]["qkv"].hl, False, ws=ws, key="in")
        for l, p in enumerate(L):
            q = MK.qkv_fused_h(MK.gemm_hx(hx, ws, "g_qkv"), hx, p["qkv"].m, p["qkv"].sh, p["Gq"], p["Gk"], self.cos,
                               self.sin, cache.K[l], cache.V[l], pos0, self.TQ, self.VLIM, B, T, ws=ws)
            if T == 1 and pos0 + 1 <= MK.ATT_MAXS and ATTN_NH:     # attention + normalize in one launch
                ho, s_, s0 = MK.attn_decode_nh(q, cache.K[l], cache.V[l], self.exp_att, pos0 + 1, p["M"], p["S"],
                                               self.t_o, p["o"].hl, ws=ws)
            else:
                if T == 1 and pos0 + 1 <= MK.ATT_MAXS:
                    o = MK.attn_decode(q, cache.K[l], cache.V[l], self.exp_att, pos0 + 1, p["M"], p["S"])
                else:
                    o = MK.attention_ph(q, cache.K[l], cache.V[l], pos0, self.exp_att, p["M"], p["S"], self.attn_elems)
                ho, s_, s0 = MK.normalize_h(o.view(R, -1), self.t_o, p["o"].hl, False, ws=ws, key="no")
            x, hx = MK.lin_u_res_norm_h(MK.gemm_hx(ho, ws, "g_o"), ho, s_, s0, p["o"].m, p["o"].sh, x.view(R, -1), SAT,
                                        self.t_dm, p["gu"].hl, False, ws=ws, key="r_o")
            hh, s_, s0 = MK.gu_silu_norm_h(MK.gemm_hx(hx, ws, "g_gu"), hx, p["gu"].m, p["gu"].sh, self.sig, self.t_ff,
                                           p["down"].hl, False, ws=ws)
            nxt = self.head.hl if head and l == len(L) - 1 else L[(l + 1) % len(L)]["qkv"].hl  # split for the next GEMM
            x, hx = MK.lin_u_res_norm_h(MK.gemm_hx(hh, ws, "g_down"), hh, s_, s0, p["down"].m, p["down"].sh, x, SAT,
                                        self.t_dm, nxt, l == len(L) - 1 and not head,   # X: last layer only
                                        ws=ws, key="r_down")
        cache.len = pos0 + T
        if head:
            return hx             # the LM head's input split (step: logits straight from it)
        return hx.X.view(B, T, -1).to(I64)

    def _forward_metal(self, x, cache, pos0, T, mm):
        """_forward_fused on MPS with the layer kernels of mps_kernels (qkv_fused, lin_u_res_norm, gu_silu_norm): 10
        launches per layer (4 GEMMs, qkv epilogue + RoPE + cache write, attention, normalize, two residual epilogues
        that also normalize the new row, gate/up epilogue + SiLU + normalize). Same integers."""
        X, _, _ = MK.normalize(x, self.t_dm, f32=True)
        for l, p in enumerate(self.layers):
            q = MK.qkv_fused(mm(X, p["qkv"]), p["qkv"].m, p["qkv"].sh, p["Gq"], p["Gk"], self.cos, self.sin,
                             cache.K[l], cache.V[l], pos0, self.TQ, self.VLIM)
            if T == 1 and pos0 + 1 <= MK.ATT_MAXS:
                o = MK.attn_decode(q, cache.K[l], cache.V[l], self.exp_att, pos0 + 1, p["M"], p["S"])
            else:
                o = self.attention_p(q, cache.K[l][:, :pos0 + T], cache.V[l][:, :pos0 + T], pos0, p["M"], p["S"])
            Xo, s_, s0 = MK.normalize(o, self.t_o, f32=True)
            x, X, _, _ = MK.lin_u_res_norm(mm(Xo, p["o"]), s_, s0, p["o"].m, p["o"].sh, x, SAT, self.t_dm)
            Xh, s_, s0 = MK.gu_silu_norm(mm(X, p["gu"]), p["gu"].m, p["gu"].sh, self.sig, self.t_ff)
            x, X, _, _ = MK.lin_u_res_norm(mm(Xh, p["down"]), s_, s0, p["down"].m, p["down"].sh, x, SAT, self.t_dm)
        cache.len = pos0 + T
        return X.to(I64)          # = normalize(x, t_dm): fp32 holds these integers exactly

    def _forward(self, tokens, cache, head=False):
        """tokens int64 [B, T] at positions cache.len .. cache.len + T - 1. Returns the final normalized hidden state
        int64 [B, T, 1024] (the LM-head input) and appends K, V to the cache."""
        if self.attn == "fused":
            return self._forward_fused(tokens, cache, head)
        B, T = tokens.shape
        pos0 = cache.len
        assert pos0 + T <= cache.max_len <= self.cos.shape[0]
        assert (cache.mode == "cf32") == (self.attn == "cf32"), "cache made by a model with another attention mode"
        x = self.emb[tokens.to(self.dev)].to(I64)
        for l, p in enumerate(self.layers):
            X, _, _ = O.normalize(x, self.t_dm, self.generic)
            qkv = self.lin_n(X, p["qkv"])
            if self.metal:
                q = MK.qk_rope(qkv, 0, H, p["Gq"], self.cos, self.sin, pos0, self.TQ)
                k = MK.qk_rope(qkv, H * HD, HK, p["Gk"], self.cos, self.sin, pos0, self.TQ)
            else:
                q = self.qk_norm(qkv[..., :H * HD].reshape(B, T, H, HD), p["Gq"], pos0)
                k = self.qk_norm(qkv[..., H * HD:H * HD + HK * HD].reshape(B, T, HK, HD), p["Gk"], pos0)
            v = qkv[..., H * HD + HK * HD:]
            if self.check:
                self.stat["v_sat"] += int((v.abs() > self.VLIM).sum())
            v = v.clamp(-self.VLIM, self.VLIM)
            cache.put(l, pos0, k, v.reshape(B, T, HK, HD))
            if self.attn == "cf32":
                o = self.attention_c(q, cache, l, pos0, p["M"], p["S"])
            else:
                o = self.attention(q, cache.K[l][:, :pos0 + T], cache.V[l][:, :pos0 + T], pos0, p["M"], p["S"])
            x = self._res(x + self.lin_u(o, self.t_o, p["o"]))
            X, _, _ = O.normalize(x, self.t_dm, self.generic)
            gu = self.lin_n(X, p["gu"])
            h = MK.silu_mul(gu, self.sig) if self.metal else self.silu_mul(gu[..., :FF], gu[..., FF:])
            x = self._res(x + self.lin_u(h, self.t_ff, p["down"]))
        cache.len = pos0 + T
        X, _, _ = O.normalize(x, self.t_dm, self.generic)
        return X

    @torch.no_grad()
    def logits(self, hid, rows=1024):
        """hid int64 [R, 1024] (forward output rows) -> int32 [R, V] logits in Q.10."""
        out = []
        for i in range(0, hid.shape[0], rows):
            h = hid[i:i + rows]
            if self.metal and h.shape[0] <= 8:      # int16 GEMM: half the bytes of the fp32 head (bandwidth bound)
                out.append(MK.gemm_lin_n(h.to(torch.int16), self.head16, self.head.m, self.head.sh, int32=True))
            elif self.half:                         # half GEMM on the matrix units (exact, mps_kernels.gemm_h)
                out.append(MK.logits_h(h.to(F32), self.head.hl, self.head.m, self.head.sh))
            elif self.metal and h.shape[0] <= 32:   # matrix units from int16 weights (MPS's matmul is slow at 9-32 rows)
                out.append(MK.lin_n(MK.gemm_sm(h.to(F32), self.head16), self.head.m, self.head.sh, int32=True))
            else:
                out.append(self.lin_n(h, self.head, int32=True))
        return torch.cat(out) if len(out) > 1 else out[0]

    def prefill(self, tokens, cache=None):
        """tokens [B, T] -> (hidden [B, T, 1024], cache)."""
        cache = cache or self.new_cache(tokens.shape[0], tokens.shape[1])
        return self.forward(tokens, cache), cache

    def step(self, tokens, cache, reuse=False):
        """tokens [B] -> int32 logits [B, V] for the next position. On the half path the last layer writes the LM head's
        input split and the logits come straight from it (MK.logits_hx: no int64 / fp32 round trip, no split_x).
        reuse: return the logits in a buffer that the next step overwrites (unzip loops that consume them at once)."""
        h = self.forward(tokens[:, None], cache, head=self.half and self.metal)
        if isinstance(h, torch.Tensor):
            return self.logits(h[:, 0])
        return MK.logits_hx(h, self.head.m, self.head.sh, self.__dict__.get("_ws"), reuse_out=reuse)
