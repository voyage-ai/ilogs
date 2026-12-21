"""ilogs-int-v4 DRAFT (v15): the 4-bit key cache of the global layers, on top of ilogs-int-v3 (intv3_ref.py, read its
docstring and intv2_ref.py's first). Only the global (non-windowed) layers change; the windowed layers, q, V8, the MLP, the
head and the CDF are int-v3's, bit for bit. Exact integer program in torch int64 (float64 only as an exact matmul carrier).

    python -m ilogs_research.finetune.intv4_k4_draft vector  --model <int-v3 dir>/model.safetensors --out <json> [--devices cpu cuda]
    python -m ilogs_research.finetune.intv4_k4_draft compare --model <int-v3 dir>/model.safetensors --out <json>     # GPU, item 9

Why: at 64K-128K segments the 4 global layers' K / V reads dominate the unzip step. K4 with K / c, one uint8 multiplier
per 32 channels and one exponent per (token, KV head) cost +0.52% (32K) / +0.72% (128K) bits on the v15 long-segment
documents untrained in float (longseg_eval.py round 4, "k4g32cu8"), identical to an fp16 scale.

Symbols: P = R * mk, the key of one (token, KV head) before int-v3's K8 requant (R the 128 RoPE'd Q1.14 values of l2n(k) * Gk,
Gk = round(2^14 g_k / c), so P is K / c; mk, shk from l{i}.qk). int-v3: K8 = clamp(requant(P, shk), -127, 127).
Groups: g = 0..3 are the stored channels 32 g .. 32 g + 31 (stored order = int-v3's: dims 0..63 are the first RoPE half,
64..127 the second; a RoPE pair (d, d + 64) lies in two groups, which is fine since c already equalizes the pair).

1. Source. X = clamp(requant(P, shk - F), -(127 << F), 127 << F), F = 8: the key on int-v3's K8 grid with 8 more fraction
   bits (|X| <= 32512, int16). shk - F >= 0 in every v12 layer (shk = 22 / 23); requant is int-v2's (round half up; a
   negative shift is a left shift). Not K8: K8 already rounded to the K8 step, and K4 from K8 double-rounds (measured by
   `compare`, row "K4 from K8"). The clamp is K8's (the same saturation in both paths).
2. Scale. A_g = max over the group of |X|, T = max_g A_g. With T = 0 (every value 0): E = 0 and m_g = 1. Otherwise
       c = ceil_div(T, 1785)           (1785 = 7 * 255)
       E = bitlen(c - 1)               the smallest E >= 0 with 1785 * 2^E >= T  (0 <= E <= 5 since T <= 32512)
       m_g = max(1, ceil_div(A_g, 7 << E))   in [1, 255]; a zero group gets m_g = 1
   ceil_div(a, b) = (a + b - 1) // b for a >= 0, b > 0. The group's step is S_g = m_g << E (units: 2^-F K8 steps).
   This is the integer form of E = ceil(log2(max_g A_g / 7 / 255)), m_g = ceil(A_g / 7 / 2^E), except that E >= 0 (a step
   below 2^-8 K8 steps is never needed: such a head's K8 would be 0).
3. K4 = sign(X) * ((2 |X| + S_g) // (2 S_g)), round half away from zero; |K4| <= 7 by construction (m_g is a ceiling), the
   clamp to [-7, 7] is a no-op that an engine may keep. Stored as int4 (two's complement nibbles).
4. Score of the query row (Q8, its step e: int-v3 item 5) against a global-layer key:
       s = (sum_g m_g * (Q8_g . K4_g)) << E          (units: 2^-F of int-v3's s = Q8 . K8)
       m = max s over the visible keys,  dd = (m - s) >> (SH + F - e)
   then int-v3's P, l, acc, o unchanged. SH + F - e >= 8 + SH - 7 >= 1, so it is always a right shift (int-v3's K8 layers
   keep (m - s) >> (SH - e) or << (e - SH)). A K8 score and a K4 score are the same real number when s4 = s8 << F; the max
   is per layer, so the layers never mix scores.
5. Bounds. |Q8_g . K4_g| <= 127 * 7 * 32 = 28,448 (int16-safe products, 15 bits); times m_g <= 255: < 7.26e6 (23 bits); sum
   of 4 groups < 2.91e7 (25 bits). After << E: |K4 * S_g| <= |X| + S_g / 2 <= 32,512 + 2,338, so
   |s| <= 127 * 128 * 34,850 = 5.67e8 < 2^30 and m - s < 2^31. Everything is int32; no int64 is needed in the score path
   (the P . V path is int-v3's, with its own int32 / int64 notes).
6. V. Unchanged: int-v3's V8 (the qkv epilogue's static power-of-two step per KV head and channel, l{i}.ev, QAT-trained as
   v=s8), 128 bytes per token and KV head, no per-token scale; P . V, OSH and the o << ev of the a8 step as int-v3. (The
   float probe's per-token power-of-two V8 per 32 channels cost +0.00%, so no V change is needed; it would also need V at
   more than 8 bits, which the epilogue does not produce.)
7. Cache record of one (token, KV head) of a global layer, 200 bytes (K8 + V8 in int-v3: 256):
       bytes   0 .. 63   K4: byte j = (K4[2 j] & 15) | ((K4[2 j + 1] & 15) << 4)   (low nibble = even channel; two's complement)
       bytes  64 .. 67   m_0 .. m_3 (uint8)
       byte   68         E (uint8, 0..5)
       bytes  69 .. 71   zero (padding to a 4-byte boundary)
       bytes  72 .. 199  V8 (int8, channels 0..127)
   An engine may keep K4 | m | E and V8 in separate arrays; the record is what the test vector's raw bytes show. The cache
   is indexed by (layer, slot, KV head) with slot = the key's position in the segment (global layers have no ring: they keep
   every key; a split-K kernel splits the slots into ranges and merges (m, l, acc) as for K8 keys: E and m_g are per key,
   so no state crosses keys).
   KV bytes per token per KV head: K 64 + 5 (+3 padding) vs 128; with V8 200 vs 256 (-22%); K alone 0.54 of K8.
8. Test vector: `vector` (data/agent_logs/results/v11/int_v4_k4_test_vector.json): int-v3's test rows (the same token ids)
   on this path, per-layer residual hashes, logits and bounds hashes, raw record bytes of one token, CPU and CUDA.
   `split` adds the row set "split": 1 row of 16,384 tokens (split_tokens: int-v3's long row in seeded rotations), so a
   split-K path (from 8K keys) is exercised; logits are also hashed per 2,048 rows.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ilogs.engine.intv2_ref import F64, H, HD, HK, I64, OSH, POLY, SAT, bitlen, file_sha256, l2n, requant, req8, rowscale, sha
from ilogs.engine.intv3_ref import IntV3, TQ

F = 8        # fraction bits of X below the K8 step
KMUL = 7 * 255
GROUP = 32
REPO = Path(__file__).resolve().parents[2]


def ceil_div(a, b):
    return (a + b - 1) // b


def k4_quant(X):
    """X int64 [..., 128] (|X| <= 127 << F) -> (K4 [..., 128] in [-7, 7], m [..., 4] in [1, 255], E [..., 1] in [0, 5])."""
    Xg = X.view(*X.shape[:-1], HD // GROUP, GROUP)
    A = Xg.abs().amax(-1)                                    # [..., 4]
    T = A.amax(-1, keepdim=True)                             # [..., 1]
    c = ceil_div(T, KMUL)
    E = torch.where(T > 0, bitlen((c - 1).clamp(min=0)), torch.zeros_like(T))
    m = ceil_div(A, torch.full_like(A, 7) << E).clamp(min=1)
    S = (m << E)[..., None]                                  # [..., 4, 1]
    K4 = (torch.sign(Xg) * ((2 * Xg.abs() + S) // (2 * S))).clamp(-7, 7)
    assert int(m.max()) <= 255 and int(E.max()) <= 5
    return K4.reshape(X.shape), m, E


def record(K4, m, E, V8):
    """The 200-byte cache record of one (token, KV head): bytes (numpy uint8)."""
    k = (K4.cpu().numpy().astype(np.int64) & 15).reshape(64, 2)
    out = np.zeros(200, np.uint8)
    out[:64] = (k[:, 0] | (k[:, 1] << 4)).astype(np.uint8)
    out[64:68] = m.cpu().numpy().astype(np.uint8)
    out[68] = int(E)
    out[72:200] = V8.cpu().numpy().astype(np.int8).view(np.uint8)
    return out


class IntV4K4(IntV3):
    """int-v3 with the global layers' keys as K4 (k_src "x": from X, the spec; "k8": from K8 << F, the double-rounding variant)."""

    def __init__(self, path, device="cpu", k_src="x"):
        super().__init__(path, device)
        assert self.q8, "the K4 path is defined for int-v3's int8 q (meta q = r8)"
        self.k_src, self.k4_cache = k_src, {}

    def qk_pre(self, raw, G, mk):
        """int-v3's qk up to P = R * mk (before the requant)."""
        X = (l2n(raw, TQ) * G + (1 << 13)) >> 14
        T = raw.shape[1]
        c, s = self.cos[:T, None, :], self.sin[:T, None, :]
        a, b = X[..., :HD // 2], X[..., HD // 2:]
        R = torch.cat([(a * c - b * s + (1 << 13)) >> 14, (b * c + a * s + (1 << 13)) >> 14], -1)
        return R * mk

    def attention_k4(self, Q, K4, m, E, V, SH, chunk=256):
        """int-v3's attention (q = r8) of a global layer with K4 keys: Q [T, 16, 128] (15-bit), K4 [T, 8, 128], m [T, 8, 4],
        E [T, 8, 1], V [T, 8, 128] -> o int64 [T, 16 * 128]."""
        T, G = Q.shape[0], H // HK
        e = (bitlen(Q.abs().amax(-1, keepdim=True)) - 7).clamp(min=0)
        Q = requant(Q, e).clamp(-127, 127)
        sh = SH + F - e                                                     # >= 1
        Km = (K4 * m.repeat_interleave(GROUP, -1))                         # K4_g * m_g: |.| <= 1785, exact in the matmul
        Kt, Vt = Km.permute(1, 2, 0).to(F64), V.permute(1, 0, 2).to(F64)
        Et = E[..., 0].permute(1, 0)[:, None, :]                            # [8, 1, T]
        kk = torch.arange(T, device=Q.device)[None, :]
        out = torch.empty(T, H, HD, dtype=I64, device=Q.device)
        C1, C2, C3 = POLY
        for t0 in range(0, T, chunk):
            q = Q[t0:t0 + chunk]
            Tc = q.shape[0]
            grp = lambda t: t.view(Tc, HK, G, -1).permute(1, 2, 0, 3).reshape(HK, G * Tc, -1)  # noqa: E731
            n = t0 + Tc
            s = torch.matmul(grp(q).to(F64), Kt[:, :, :n]).to(I64) << Et[:, :, :n]
            assert int(s.abs().max()) < 1 << 30
            shg = grp(sh[t0:t0 + chunk])
            pp = (t0 + torch.arange(Tc, device=Q.device))[:, None]
            vis = (kk[:, :n] <= pp).repeat(G, 1)[None]
            mx = torch.where(vis, s, torch.full_like(s, -(1 << 62))).amax(-1, keepdim=True)
            dd = (mx - torch.where(vis, s, mx)) >> shg
            ee, f = dd >> 6, dd & 63
            y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6)
            P = ((y >> 3).clamp(max=4095) >> ee.clamp(max=31)) * vis
            del s, dd, ee, f, y
            l = P.sum(-1, keepdim=True).clamp(min=1)
            acc = (torch.matmul((P >> 6).to(F64), Vt[:, :n]).to(I64) * 64 + torch.matmul((P & 63).to(F64), Vt[:, :n]).to(I64)) << OSH
            o = torch.sign(acc) * ((acc.abs() + l // 2) // l)
            out[t0:t0 + Tc] = o.view(HK, G, Tc, HD).permute(2, 0, 1, 3).reshape(Tc, H, HD)
        return out.view(T, H * HD)

    @torch.no_grad()
    def forward(self, tokens, per_layer=None):
        """int-v3's forward with the global layers on K4 (the windowed layers call int-v3's code)."""
        B, T = tokens.shape
        x = self.embed(tokens)
        dev = self.dev
        self.k4_cache = {}
        for li, (p, win) in enumerate(zip(self.layers, self.win)):
            s1, s2, sa, sd = p["static"]
            qkv = p["qkv"](*(self.norm8s(x, p["G1"], *p["n1"]) if s1 else self.norm8(x, p["G1"])))
            q = self.qk(qkv[..., :H * HD].view(B, T, H, HD), p["Gq"], p["mq"], p["shq"], 16383)
            v = qkv[..., (H + HK) * HD:].clamp(-127, 127).view(B, T, HK, HD)
            kraw = qkv[..., H * HD:(H + HK) * HD].view(B, T, HK, HD)
            if win is None:
                Pk = self.qk_pre(kraw, p["Gk"], p["mk"])
                if self.k_src == "x":
                    X = requant(Pk, torch.tensor(p["shk"] - F, device=dev)).clamp(-(127 << F), 127 << F)
                else:
                    X = requant(Pk, torch.tensor(p["shk"], device=dev)).clamp(-127, 127) << F
                K4, m, E = k4_quant(X)
                self.k4_cache[li] = (K4, m, E, v)
                u = torch.stack([self.attention_k4(q[b], K4[b], m[b], E[b], v[b], p["SH"]) for b in range(B)]) << p["ev"]
            else:
                k = self.qk(kraw, p["Gk"], p["mk"], p["shk"], 127)
                u = torch.stack([self.attention(q[b], k[b], v[b], p["SH"], win) for b in range(B)]) << p["ev"]
            if sa:
                x = (x + p["o"](requant(u, torch.tensor(p["sa"], device=dev)).clamp(-127, 127), *self.one(x))).clamp(-SAT, SAT)
            else:
                A8, M = req8(u)
                x = (x + p["o"](A8, *rowscale(M))).clamp(-SAT, SAT)
            g, up = p["gu"](*(self.norm8s(x, p["G2"], *p["n2"]) if s2 else self.norm8(x, p["G2"]))).chunk(2, -1)
            h = self.silu_mul(g, up)
            if sd:
                x = (x + p["down"](requant(h, torch.tensor(p["sd"], device=dev)).clamp(-127, 127), *self.one(x))).clamp(-SAT, SAT)
            else:
                D8, M = req8(h)
                x = (x + p["down"](D8, *rowscale(M))).clamp(-SAT, SAT)
            if per_layer is not None:
                per_layer.append(sha(x))
        return x


# ------------------------------------------------------------------ test vector
def one_vector(m, ids, raw=None):
    tok = torch.tensor(ids, device=m.dev)
    per = []
    x = m.forward(tok, per)
    lg = m.logits(x.reshape(-1, 1024))
    lo, hi = m.bounds(lg, torch.roll(tok, -1, 1).reshape(-1))
    out = dict(device=str(m.dev), embedding=sha(m.embed(tok)), residual_after_layers=per, logits=sha(lg, "<i4"), bounds=sha(torch.stack([lo, hi])),
               logits_row0_first8=lg[0, :8].tolist(), bounds_row0=[int(lo[0]), int(hi[0])],
               k4_cache_sha256={str(li): sha(torch.cat([K4.reshape(-1), mm.reshape(-1), E.reshape(-1)])) for li, (K4, mm, E, _) in m.k4_cache.items()})
    if raw:
        li, b, t, hk = raw
        K4, mm, E, V = m.k4_cache[li]
        rec = record(K4[b, t, hk], mm[b, t, hk], E[b, t, hk, 0], V[b, t, hk])
        out["raw_record"] = dict(layer=li, row=b, position=t, kv_head=hk, hex=rec.tobytes().hex(), K4_first8=K4[b, t, hk, :8].tolist(),
                                 m=mm[b, t, hk].tolist(), E=int(E[b, t, hk, 0]))
    return out


def vector(a):
    v3 = json.loads((REPO / "data/agent_logs/results/v11/int_v3_provisional_test_vector.json").read_text())
    short, long = v3["short"]["tokens"], v3["long"]["tokens"]
    m0 = IntV4K4(a.model, "cpu")
    glob_ = [i for i, w in enumerate(m0.win) if w is None]
    vec = dict(model=a.model, model_sha256=file_sha256(a.model), format="ilogs-int-v4-k4 DRAFT (int-v3 + K4 global keys)", base_vector="data/agent_logs/results/v11/int_v3_provisional_test_vector.json",
               global_layers=glob_, F=F, group=GROUP, SH=[int(p["SH"]) for p in m0.layers], shk=[int(p["shk"]) for p in m0.layers],
               note="int-v3's rows (same token ids). Hashes as int_v3_test_vector.json; k4_cache_sha256[layer] = sha256 of int64 (little endian) "
                    "concat(K4 [rows, T, 8, 128], m [rows, T, 8, 4], E [rows, T, 8, 1]) of that global layer; raw_record = the 200-byte cache record "
                    "(docstring item 7) of one (row, position, KV head). research/compress/ilogs_research/finetune/intv4_k4_draft.py",
               short=dict(tokens=short), long=dict(tokens=long))
    del m0
    for d in a.devices:
        m = IntV4K4(a.model, d)
        for name, ids in (("short", short), ("long", long)):
            t0 = time.time()
            vec[name][d] = one_vector(m, ids, raw=(1, 0, 5, 0) if name == "short" else (14, 0, 1500, 3))
            print(name, d, round(time.time() - t0), "s", vec[name][d]["logits"][:16], flush=True)
        del m
    if len(a.devices) > 1:
        vec["devices_agree"] = all(vec[n][a.devices[0]][k] == vec[n][d][k] for n in ("short", "long") for d in a.devices[1:]
                                   for k in ("embedding", "residual_after_layers", "logits", "bounds", "k4_cache_sha256", "raw_record"))
        print("devices agree:", vec["devices_agree"], flush=True)
    vec["differs_from_int_v3"] = {n: dict(logits=vec[n][a.devices[0]]["logits"] != v3[n]["cpu"]["logits"],
                                          first_layer_differing=next((i for i, (x, y) in enumerate(zip(vec[n][a.devices[0]]["residual_after_layers"], v3[n]["cpu"]["residual_after_layers"])) if x != y), None))
                                  for n in ("short", "long")}
    json.dump(vec, open(a.out, "w"), indent=1)


def split_tokens(v3, n=16384, seed=15):
    """The "split" row (2026-12-08, for split-K kernels that start at 8K keys): [EOS] followed by blocks of int-v3's long row
    without its [EOS] (1,535 tokens), each block rotated by an offset drawn from numpy default_rng(seed).integers(0, 1535),
    concatenated and cut at n tokens in total. Deterministic; token ids of the p1 vocabulary (no held-out text)."""
    base = np.asarray(v3["long"]["tokens"][0][1:], np.int64)
    rng = np.random.default_rng(seed)
    out = [np.asarray(v3["long"]["tokens"][0][:1], np.int64)]
    while sum(len(x) for x in out) < n:
        out.append(np.roll(base, -int(rng.integers(0, len(base)))))
    return np.concatenate(out)[:n].tolist()


def split_vector(a):
    """Adds the "split" row set to an existing vector file (short / long untouched): the same hashes, plus logits per
    2,048-row chunk."""
    v3 = json.loads((REPO / "data/agent_logs/results/v11/int_v3_provisional_test_vector.json").read_text())
    vec = json.loads(Path(a.out).read_text())
    ids = split_tokens(v3, a.n)
    keep = {k: json.dumps(vec[k], sort_keys=True) for k in ("short", "long")}
    ent = dict(tokens=[ids], tokens_sha256=sha(torch.tensor(ids)), recipe=f"intv4_k4_draft.split_tokens(int_v3_provisional_test_vector.json, n={a.n}, seed=15)",
               note=f"1 row of {a.n} tokens: crosses 8K keys (split-K); token ids sha256 = sha256 of int64 little endian; logits_per_2048_rows[i] "
                    "= sha256 of the int32 logits of rows 2048 i .. 2048 i + 2047")
    for d in a.devices:
        m = IntV4K4(a.model, d)
        t0 = time.time()
        tok = torch.tensor([ids], device=m.dev)
        per = []
        x = m.forward(tok, per)
        lg = m.logits(x.reshape(-1, 1024))
        lo, hi = m.bounds(lg, torch.roll(tok, -1, 1).reshape(-1))
        K4, mm, E, V = m.k4_cache[14]
        ent[d] = dict(device=str(m.dev), embedding=sha(m.embed(tok)), residual_after_layers=per, logits=sha(lg, "<i4"),
                      logits_per_2048_rows=[sha(lg[i:i + 2048], "<i4") for i in range(0, lg.shape[0], 2048)], bounds=sha(torch.stack([lo, hi])),
                      logits_row0_first8=lg[0, :8].tolist(), bounds_row0=[int(lo[0]), int(hi[0])],
                      k4_cache_sha256={str(li): sha(torch.cat([k.reshape(-1), q.reshape(-1), e.reshape(-1)])) for li, (k, q, e, _) in m.k4_cache.items()},
                      raw_record=dict(layer=14, row=0, position=a.n - 1, kv_head=7, hex=record(K4[0, -1, 7], mm[0, -1, 7], E[0, -1, 7, 0], V[0, -1, 7]).tobytes().hex()))
        print("split", d, round(time.time() - t0), "s", ent[d]["logits"][:16], flush=True)
        del m, x, lg
    if len(a.devices) > 1:
        ent["devices_agree"] = all(ent[a.devices[0]][k] == ent[d][k] for d in a.devices[1:] for k in
                                   ("embedding", "residual_after_layers", "logits", "logits_per_2048_rows", "bounds", "k4_cache_sha256", "raw_record"))
        print("devices agree:", ent["devices_agree"], flush=True)
    vec["split"] = ent
    assert all(json.dumps(vec[k], sort_keys=True) == keep[k] for k in ("short", "long"))
    json.dump(vec, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ item 9: this exact path vs the float probe
def compare(a):
    """Bits per token on a few 32K segments: int-v3 (K8 everywhere), this path (K4 from X), K4 from K8; and the float source
    model with and without the longseg_eval probe k4g32cf16 / k4g32cu8 (K4 in the global layers only, V untouched)."""
    from ilogs_research.finetune import heldout_eval as HE, longseg_eval as LS, qwen3 as Q
    from ilogs_research.finetune import prepare as P
    dev = torch.device("cuda")
    meta_src = IntV3(a.model, "cpu").meta["source"]
    tok = P.tokenizer(meta_src)
    eos = tok.eos_token_id
    sets = json.loads(HE.SETS.read_text())["sets"]
    segs = []
    for name in a.sets:
        for _, tx in HE.read_docs(sets[name]["docs"][:a.docs]):
            u = HE.units_of(tok, [tx], (a.S, 48, 192))[0]
            segs += [(name, np.asarray(s, np.int64)) for s in u[:1]]
    res = dict(model=a.model, float_model=meta_src, S=a.S, segments=[(n, len(s)) for n, s in segs], bits={})

    def add(key, b, n):
        x = res["bits"].setdefault(key, [0.0, 0])
        x[0] += b; x[1] += n

    with torch.no_grad():
        for kind in ("v3", "x", "k8"):
            m = IntV3(a.model, dev) if kind == "v3" else IntV4K4(a.model, dev, kind)
            for name, s in segs:
                ids = torch.from_numpy(np.concatenate([[eos], s])).to(dev)
                T = len(s)
                xx = m.forward(ids[None, :T])[0]
                for c in range(0, T, 512):
                    lo, hi = m.bounds(m.logits(xx[c:c + 512]), ids[c + 1:c + 513])
                    add(f"int:{kind}", float(-(torch.log2((hi - lo).double()) - 30).sum()), lo.shape[0])
            del m
            torch.cuda.empty_cache()
        fm = Q.load(meta_src, 0, 0, dev, attn="fa4")
        V = IntV3(a.model, "cpu").V
        lay = LS.layouts(fm, "a")
        for kvq in (None, "k4g32cf16", "k4g32cu8"):
            LS.KVQ.clear()
            if kvq:
                LS.KVQ.update(LS.parse_kvq(kvq))
            for name, s in segs:
                ids = torch.from_numpy(np.concatenate([[eos], s])).to(dev)
                T = len(s)
                Tp = a.S + 128  # one fixed length (flex is compiled for one shape); the padding after the segment is never seen by it
                idp = torch.cat([ids[:T], torch.full((Tp - T,), eos, device=dev, dtype=ids.dtype)])
                h = LS.hidden(fm, idp[None], torch.arange(Tp, device=dev)[None], lay, "true")[0][:T]
                b = 0.0
                for c in range(0, T, 2048):
                    lp = torch.log_softmax(h[c:c + 2048].float() @ fm.embed[:V].float().T, -1)
                    b += float(-lp.gather(1, ids[c + 1:c + 1 + lp.shape[0], None]).sum()) / math.log(2)
                add(f"float:{kvq or 'none'}", b, T)
    out = {k: round(b / n, 5) for k, (b, n) in res["bits"].items()}
    res["bits_per_token"] = out
    res["pct"] = {"int K4 (spec, from X) vs int-v3": round(100 * (out["int:x"] / out["int:v3"] - 1), 3),
                  "int K4 from K8 vs int-v3": round(100 * (out["int:k8"] / out["int:v3"] - 1), 3),
                  "float k4g32cf16 vs float": round(100 * (out["float:k4g32cf16"] / out["float:none"] - 1), 3),
                  "float k4g32cu8 vs float": round(100 * (out["float:k4g32cu8"] / out["float:none"] - 1), 3)}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res["pct"]), json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vector"); v.add_argument("--model", required=True); v.add_argument("--out", required=True)
    v.add_argument("--devices", nargs="+", default=["cpu"])
    sp = sub.add_parser("split"); sp.add_argument("--model", required=True); sp.add_argument("--out", required=True)
    sp.add_argument("--devices", nargs="+", default=["cpu", "cuda"]); sp.add_argument("--n", type=int, default=16384)
    c = sub.add_parser("compare"); c.add_argument("--model", required=True); c.add_argument("--out", required=True)
    c.add_argument("--sets", nargs="+", default=["heldout_agent", "heldout_syslog", "heldout_json", "heldout_code2"])
    c.add_argument("--docs", type=int, default=2); c.add_argument("--S", type=int, default=32768)
    a = ap.parse_args()
    dict(vector=vector, compare=compare, split=split_vector)[a.cmd](a)


if __name__ == "__main__":
    main()
