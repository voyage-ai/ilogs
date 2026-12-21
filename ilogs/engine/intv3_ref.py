"""ilogs-int-v3 reference (v14): ilogs-int-v2 (intv2_ref.py, read that docstring first: primitives, layer steps 1-6, the
attention, conventions) with a vocabulary read from the file, an int8 tied embedding / LM head, and static power-of-two
steps for the GEMM inputs. Exact integer program in torch int64; the result does not depend on device, batch or tiling.

    python -m ilogs_research.finetune.intv3_tools build  --src <merged QAT checkpoint> --out <dir> [--calib-src <dir>] [--static nad] [--tok-prefix p1]
    python -m ilogs_research.finetune.intv3_tools vector --model <dir>/model.safetensors --out <json> [--devices cpu cuda]
    python -m ilogs_research.finetune.intv3_tools eval   --model <dir>/model.safetensors --src <merged> --out <json>      # GPU

What changes against ilogs-int-v2 (everything not listed here is unchanged: q / k norm, RoPE, K8 / Q15, the attention
with the cubic 12-bit P, V8, the residual in Q.16 saturated to int32, gate / up in Q.12, the sigmoid table, the exp_cdf table):

1. Vocabulary. meta["vocab"] = V (110,760 for the pruned vocabulary p1) is the number of tokens; head.w has
   meta["vocab_rows"] = V padded to a multiple of 64 rows (110,784); the padding rows are zero with head.m = 1. Token ids
   are those of the tokenizer next to the source checkpoint (meta["source"]; for a pruned vocabulary its keep.npy gives the
   old Qwen3 id of each id). The full Qwen3 vocabulary is build --vocab 151669 (151,680 rows). Padding rows are NOT part of the distribution: the CDF's row max, its sums and its 2-count
   floor run over ids 0 .. V - 1 only (an engine may compute the padding logits, they are 0, but must not use them).
   Input-only rows (build --input-rows, meta["input_rows"], e.g. the splice marker 151669 of a model trained with
   train.py --splice B): rows >= vocab are input-only, never coded. A listed row keeps its int8 embedding (head.w / head.m
   of that row are NOT zero), so its id is a valid input token (x0 as for any id); like the padding it is outside the
   distribution: the head, the CDF and the bounds run over ids 0 .. V - 1 only, and an engine must not assume that the
   logit of a row >= V is 0. meta["vocab"] stays the number of coded ids (151,669), so vocab < vocab_rows whenever
   input_rows is not empty. Without --input-rows the file is byte for byte what the builder wrote before the option.

1b. Token pairs (meta["pairs"] = {base, n, dict_path, dict_sha256, ...}; research/compress/ilogs_research/finetune/pairs.py, train.py --pairs): ids
   base .. base + n - 1 (base = 151,936) are packed pairs. Their rows are separate tensors: pair.in.w int8 [n, 1024] / pair.in.m
   int32 [n] (the input row: x0 as below with these) and pair.out.w / pair.out.m (the head row). The coded distribution is
   the V tokens followed by the n pairs: logits [rows, V + n], column V + r = id base + r; the CDF, its row max, sums and
   floor run over these V + n columns (bounds of id base + r = those of column V + r). Without meta["pairs"] nothing changes.
   Rule "c1" (meta["pair_rule"] = {rule "c1", s1, t1, S2, T2}; a compositional model, train.py --pair-compose): no pair.in /
   pair.out tensors; the int file holds pair.c1.F1 / G1 int8 [r, 2 * 1024] and F2 / G2 int8 [1024, r], and the rows of any
   dictionary (meta["pairs"] names one, e.g. an archive's top pairs) are computed at load by research/compress/ilogs_research/finetune/pairs.c1_rows from the
   constituents' head rows u = head.w * head.m: input rows x (x0 units, clamped to +-(2^31 - 1) as every engine embedding
   row) and head rows w int8 / m.

2. Tied int8 embedding. head.w int8 [rows, 1024] and head.m int32 [rows] (1 <= m <= 63): the embedding row of token t is
   head.w[t] * head.m[t] * 2^E with E = meta["emb_log2step"]. There is no separate embedding tensor:
       x0[t] = requant(head.w[t] * head.m[t], -(16 + E))      (the residual, Q.16; 16 + E >= 0 in practice: a left shift)

3. Static steps. l{i}.static int8 [4] says for the sites (x1, x2, a, d) of layer i whether the int8 GEMM input uses a
   static step (1) or ilogs-int-v2's rule with the row maximum (0: req8 and rowscale, exactly as v2). For a static site
   the GEMM has rs = 1 and rs0 = 0 for every row (y = requant(acc * m[col], sh[col]); the step is folded into m / sh):
     x1, x2 (norm8, the inputs of qkv and gate / up), l{i}.n1 / l{i}.n2 int64 [2] = (mN, shN), 2^14 <= mN <= 2^15:
         s0 = max(0, bitlen(max |x|) - 18), x' = x >> s0, n = isqrt(sum x'^2) + 1         (as v2)
         R = (mN << 30) // n,  y = (x' * R + 2^15) >> 16                                    (|x' R| <= 2^45, |y| < 2^30)
         X8 = clamp((y * G + 2^(shN - 1)) >> shN, -127, 127)                                (G the Q1.14 gain as v2; shN >= 1)
     a (the input of o), l{i}.sa int64 [1]:  u = o << ev[channel] (as v2), A8 = clamp(requant(u, sa), -127, 127)
     d (the input of down), l{i}.sd int64 [1]:  h = silu_mul(gate, up) (Q.12), D8 = clamp(requant(h, sd), -127, 127)
     d with meta["d_block"] = 128 (QAT d=b128; l{i}.static d = 0, sd = 0): per row and block j of 128 channels of h,
         hh = clamp(h, +-(127 << d_ecap)) (d_ecap = 20), e[row, j] = max(bitlen(max_j |hh|) - 7, 0) <= 20,
         D8 = clamp(requant(hh, e), -127, 127); the down GEMM runs K-blocks of 128: acc_j = D8_j . down.w_j (int32,
         |acc_j| <= 128 * 127^2 < 2^21), acc64 = sum_j acc_j << e[row, j] (< 2^46 for 24 blocks), y = requant(acc64 * m, sh)
         with rs = 1, rs0 = 0 (|acc64 * m| < 2^61). The exponents are not stored; the test vector has a sha of layer 0's (int8 [rows, T, nb]).
   requant(p, s) = ((p + half) >> r) << left as in v2 (round half up, arithmetic shift; s may be negative: a left shift).
   Values beyond +-127 steps are clamped. The steps come from the checkpoint's config "ilogs_static_steps"
   {"x1", "x2", "a", "d": [log2 step per layer]} (qwen3.set_qat n / a / d = s8 trains with them; static_steps.py
   calibrates them); meta["static_log2"] repeats them. Which sites are static: the QAT spec's keys (n -> x1 and x2, a, d),
   or build --static.

4. int8 head. After the last layer:
       (X8, M) = req8(x' * Gf), (rs, rs0) = rowscale((M << 16) // n)       norm8 of v2 with the final norm's Q1.14 gain Gf
       acc = X8 . head.w[t]                                                 int8 x int8, |acc| <= 127^2 * 1024 < 2^24
       t   = acc * head.m[t]                                                |t| < 2^30: int32
       hs = rs * mh, hb = max(0, bitlen(hs) - 15), hr = hs >> hb            one 15-bit multiplier per row (hs < 2^31)
       logit = clamp(requant(t * hr, shh - rs0 - hb), -2^30, 2^30)          Q.10 nats, int32; |t * hr| < 2^45
   head.q int64 [2] = (mh, shh), 2^14 <= mh <= 2^15. The product t * hr needs 64 bits (or a 32 x 32 -> 64 multiply).
   CDF (ilogs-int-v1's, over V tokens): d = min(max_{j < V} logit[j] - logit, 17407), c = tab.exp_cdf[d], P = prefix sums of
   c over ids 0 .. V - 1, C = P[V - 1], k = max(0, bitlen(C) - 32), B = 2^30 - 2 V,
       cdf[j] = ((P[j - 1] >> k) * B) // (C >> k) + 2 j  (cdf[0] = 0, cdf[V] = 2^30);  bounds(token) = (cdf[token], cdf[token + 1]).

5. int8 q (meta["q"] = "r8"; "int16" = v2's Q15 with its QH / QL halves). Q15 of a query row (one token x query head,
   128 values) as in v2, then one power-of-two step per row:
       e = max(0, bitlen(max |Q15|) - 7),  Q8 = clamp(requant(Q15, e), -127, 127)
       s = Q8 . K8  (one int8 dot),  m = max s over the visible keys,
       dd = (m - s) >> (SH - e) when SH >= e, else (m - s) << (e - SH);   the rest (e, f, P, l, acc, o) as v2.
   (0 <= e <= 7; q is never cached, so e only shifts that row's scores.) Trained with qwen3.set_qat q=r8.

6. RoPE tables have MAXPOS = 131,072 rows (v2: 32,768): same values in the first 32,768 rows.

7. K4 keys (v17.5, 2026-12-11; optional): the stored layers k4_layer_list (meta["k4_layers"], or the engine's k4 option) keep
   their keys as K4 of research/compress/ilogs_research/finetune/intv4_k4_draft.py items 1-4 (X = clamp(requant(R mk, shk - 8), +-(127 << 8)), m per 32
   channels, E per key; s = (sum_g m_g Q8_g . K4_g) << E, dd = (m - s) >> (SH + 8 - e)), windowed or not: a windowed K4
   layer has the same visibility rule as its K8 form. Every other step is unchanged. Files without "k4_layers" have none.

8. Per-KV-head windows (2026-12-12, il02-kvw; optional): meta["head_windows"] = [[layer, kv_head, window, sinks], ...] (config
   "ilogs_head_windows", qwen3.set_head_windows). KV head h of that windowed layer, and its query heads h * G .. h * G + G - 1,
   see keys k <= p with k >= p - (window - 1) or k < sinks; sinks equal the layer's sinks. Heads not listed keep the layer's
   window. Used only for the long layers' short heads; local windows stay per layer (meta "windows"). Files without
   "head_windows" have none.

v15 DRAFT, not part of ilogs-int-v3 and not implemented below: 7-bit P with a shift per block of keys ("p7b"; simulated
by intfmt.py's p7b tag: on v12 untrained +0.00% at 128K and within 0.1% at 8K / 32K against the 12-bit P). It makes
P . V one int8 dot per block instead of the (P >> 6, P & 63) pair:
   blocks   the keys of the row in blocks of 64 consecutive key positions, block b = positions 64 b .. 64 b + 63 (aligned to
            the row's position 0, so a block is a fixed set of cache slots; a windowed layer's sinks and window use the same
            grid; keys the query does not see have P = 0 and take no part in the block's minimum)
   P        the 12-bit value of v2 for every visible key: dd = (m - s) >> SH = 64 e + f, P = min(y(f) >> 3, 4095) >> min(e, 31)
   shift    per (query row, block): emin = min over the block's visible keys of min(e, 31), sh = max(0, 5 - emin).
            (y >> 3 is in [2048, 4095], so the block's largest P has exactly 12 - emin bits: sh = max(0, bitlen(max P) - 7).)
   P7       = min((P + (2^sh >> 1)) >> sh, 127)     round half up, saturate (only P >= 4064 at sh = 5 saturates)
   sums     l = sum over blocks of (sum P7) << sh;  acc = sum over blocks of (P7 . V8) << sh  (per output dim), then << OSH,
            o = sign(acc) * ((|acc| + l // 2) // l) as v2.
   headroom one block's dot: |P7 . V8| <= 127 * 127 * 64 < 2^20; (sum P7) <= 127 * 64 < 2^13.
            l <= 4064 * 131072 < 2^29 at 128K keys: int32.
            acc <= 4064 * 127 * 131072 = 6.8e10 at 128K (2.1e9 at 4K keys): NOT int32.
            CHOICE: the shifted block dots (each < 2^25 after the shift, int32) are added into an int64 accumulator per
            output dim. Six int32 accumulators, one per sh in 0..5, would hold only up to 133,144 keys
            (127 * 127 * 133144 < 2^31): a 131,072-token segment plus its [EOS] is 131,073 keys, 1.5% under the limit,
            too close for a format constant. v2's (ah, al) pair is bounded by 63 * 127 * keys (1.05e9 at 128K).
   An ordered dither instead of blocks ("p7d": P7 = min((P + t) >> 5, 127), t = (13 key + 7 query) mod 32, one shift for the
   whole row, one int32 accumulator pair as now) costs +0.01 to +0.11% at 8K / 32K and +0.04% at 128K; plain rounding
   relative to the row max ("p7r") +0.1 to +0.4%.

Tensors of an ilogs-int-v3 model.safetensors (metadata key "ilogs": JSON with format, vocab, vocab_rows, emb_log2step,
layers, kept_layers, window, static_log2, constants, calibration statistics):
   head.w int8 [rows, 1024]; head.m int32 [rows]; head.q int64 [2]; Gf int32 [1024]
   rope.cos, rope.sin int16 [131072, 64]; tab.sig int32 [1026]; tab.exp_cdf int32 [17408]
   per layer i, prefix l{i}.:
     qkv.w int8 [4096, 1024], o.w int8 [1024, 2048], gu.w int8 [6144, 1024], down.w int8 [1024, 3072]
     <group>.m int64 [out], <group>.sh int64 [out] for the four groups (m < 2^15)
     G1, G2 int32 [1024]; Gq, Gk int32 [128]; qk int64 [5] = (mq, shq, mk, shk, SH); ev int8 [8, 128]
     static int8 [4]; n1, n2 int64 [2]; sa, sd int64 [1]   (zeros where the site is not static)
The source side, model_int8.safetensors written by qwen3.merge_and_save under a QAT spec with w=int8 (the builder reads it):
   model.layers.{i}.self_attn.{q,k,v,o}_proj.weight.int8 int8 [out, in] and .scale float32 [out, 1]
   model.layers.{i}.mlp.{gate,up,down}_proj.weight.int8 int8 [out, in] and .scale float32 [out, 1]
   with e=m63 also: model.embed_tokens.weight.int8 int8 [rows, 1024], .scale float32 [rows, 1] (= m 2^E), .m int32 [rows, 1],
   .log2step int64 [] (E). Without them the builder rounds the checkpoint's embedding itself (qwen3.embed_rows, "m63")
   and says so in meta["embedding"].
"""
from ilogs import _research  # research options only (ilogs/_research.py)
import json
import os
from pathlib import Path

import numpy as np
import torch

from ilogs.engine.intv2_ref import F64, FRES, H, HD, HK, I64, OSH, POLY, QMAX, SAT, TQ, WINDOW_RULE, IntV2, Lin, bitlen, isqrt, l2n, req8, requant, rowscale, sha
from ilogs.engine.intv2_ref import file_sha256  # noqa: F401  (re-exported: research scripts call intv3_ref.file_sha256)

FORMAT = "ilogs-int-v3"
MAXPOS = 131072  # RoPE table rows (v2: 32,768): segments up to 128K tokens need no format change
SITES = ("x1", "x2", "a", "d")
D_BLOCK, E_CAP = 128, 20  # d=b128 (meta d_block): block of the MLP width per int8 step of D8; h saturated to +-127 << E_CAP first


K4F, K4GROUP = 8, 32  # K4 keys (research/compress/ilogs_research/finetune/intv4_k4_draft.py items 1-4): X has F = 8 fraction bits below the K8 step; m per 32 channels


def k4_layer_list(meta, win, k4=None):
    """Stored layers whose keys are K4 (v17.5, 2026-12-11; windowed or not). k4: a list (explicit layers), True (meta's
    "k4_layers", else every unwindowed layer: the v15 draft), None / False (meta's "k4_layers", [] when absent: every file
    without the key keeps K8 keys everywhere). ILOGS_K4_LAYERS="3,10" overrides (probes)."""
    env = os.environ.get("ILOGS_K4_LAYERS")
    if env is not None:
        return sorted(int(i) for i in env.split(",") if i != "")
    if isinstance(k4, (list, tuple)):
        return sorted(int(i) for i in k4)
    ml = meta.get("k4_layers")
    if ml is not None:
        return sorted(int(i) for i in ml)
    return [i for i, w in enumerate(win) if not w] if k4 is True else []


def k4_quant(X):
    """X int64 [..., 128] (|X| <= 127 << K4F) -> (K4 [..., 128] in [-7, 7], m [..., 4] in [1, 255], E [..., 1] in [0, 5]);
    intv4_k4_draft item 2-3: T = max_g A_g, E = bitlen(ceil(T / 1785) - 1), m_g = max(1, ceil(A_g / (7 << E))), round half away."""
    Xg = X.view(*X.shape[:-1], HD // K4GROUP, K4GROUP)
    A = Xg.abs().amax(-1)
    T = A.amax(-1, keepdim=True)
    c = (T + 1784) // 1785
    E = torch.where(T > 0, bitlen((c - 1).clamp(min=0)), torch.zeros_like(T))
    d7 = torch.full_like(A, 7) << E
    m = ((A + d7 - 1) // d7).clamp(min=1)
    S = (m << E)[..., None]
    K4 = (torch.sign(Xg) * ((2 * Xg.abs() + S) // (2 * S))).clamp(-7, 7)
    assert int(m.max()) <= 255 and int(E.max()) <= 5
    return K4.reshape(X.shape), m, E


def win_list():
    """ILOGS_WIN_LIST="256,512,...": an explicit window per layer, 0 = global (speed probes; unhealed bits). Empty: off."""
    import os
    v = os.environ.get("ILOGS_WIN_LIST", "")
    return [int(x) for x in v.split(",")] if v else []


def win_map():
    """ILOGS_WIN_MAP="1024:256,2048:512": replace each layer window W by the mapped one (speed probes; same model weights, so
    the bits are the unhealed model's). Empty: off."""
    import os
    v = os.environ.get("ILOGS_WIN_MAP", "")
    return {int(a): int(b) for a, b in (x.split(":") for x in v.split(",") if x)} if v else {}

class IntV3(IntV2):
    def __init__(self, path, device="cpu", k4=None):
        from safetensors import safe_open
        self.dev = dev = torch.device(device)
        with safe_open(path, "pt") as f:
            self.meta = json.loads(f.metadata()["ilogs"])
            assert self.meta["format"] == FORMAT and self.meta.get("window_rule", WINDOW_RULE) == WINDOW_RULE, self.meta["format"]
            g = lambda n: f.get_tensor(n).to(dev)  # noqa: E731
            self.cos, self.sin = g("rope.cos").to(I64), g("rope.sin").to(I64)
            self.sig, self.exp_cdf = g("tab.sig").to(I64), g("tab.exp_cdf").to(I64)
            self.head_w, self.head_m, self.Gf = g("head.w"), g("head.m").to(I64), g("Gf").to(I64)
            self.mh, self.shh = (int(v) for v in f.get_tensor("head.q"))
            self.V, self.E, self.q8 = int(self.meta["vocab"]), int(self.meta["emb_log2step"]), self.meta.get("q") == "r8"
            self.layers = []
            nkv = self.meta.get("num_key_value_heads")  # a list: per-layer KV heads (v15g4); absent / scalar: HK in every layer
            if isinstance(nkv, list):
                self.hk = [int(v) for v in nkv]  # read by the engine (IntV3Fast)
            hks = [int(v) for v in nkv] if isinstance(nkv, list) else [HK] * self.meta["layers"]
            for i in range(self.meta["layers"]):
                p = f"l{i}."
                qk = [int(v) for v in f.get_tensor(p + "qk")]
                self.layers.append(dict(qkv=Lin(f, p + "qkv", dev), o=Lin(f, p + "o", dev), gu=Lin(f, p + "gu", dev), down=Lin(f, p + "down", dev),
                                        G1=g(p + "G1").to(I64), G2=g(p + "G2").to(I64), Gq=g(p + "Gq").to(I64), Gk=g(p + "Gk").to(I64),
                                        ev=g(p + "ev").to(I64).repeat_interleave(H // hks[i], 0).reshape(-1), hk=hks[i],
                                        mq=qk[0], shq=qk[1], mk=qk[2], shk=qk[3], SH=qk[4],
                                        static=[int(v) for v in f.get_tensor(p + "static")], n1=[int(v) for v in f.get_tensor(p + "n1")],
                                        n2=[int(v) for v in f.get_tensor(p + "n2")], sa=int(f.get_tensor(p + "sa")[0]), sd=int(f.get_tensor(p + "sd")[0])))
        self.pairs = self.meta.get("pairs")  # token pairs (1b): separate input / output rows
        if self.pairs:
            self.pbase, self.NP = int(self.pairs["base"]), int(self.pairs["n"])
            self.pin_x = None
            if (self.meta.get("pair_rule") or {}).get("rule") == "c1":  # 1b rule c1: rows composed from the constituents
                c1_rows = _research.load('finetune.pairs').c1_rows
                pr = self.meta["pair_rule"]
                with safe_open(path, "pt") as f:
                    cw = {k: f.get_tensor(f"pair.c1.{k}").to(dev).to(I64) for k in ("F1", "F2", "G1", "G2")}
                cw.update(s1=int(pr["s1"]), t1=int(pr["t1"]))
                pp = torch.as_tensor(np.load(Path(self.pairs["dict_path"]) / "pairs.npy").astype(np.int64)[:self.NP], device=dev)
                u = lambda t: self.head_w[t].to(I64) * self.head_m[t][:, None]  # noqa: E731
                x, self.pout_w, self.pout_m = c1_rows(cw, u(pp[:, 0]), u(pp[:, 1]), FRES + self.E)
                self.pin_x_sat = int((x.abs() > 2147483647).sum())
                self.pin_x = x.clamp(-2147483647, 2147483647)
            else:
                with safe_open(path, "pt") as f:
                    self.pin_w, self.pin_m = f.get_tensor("pair.in.w").to(dev), f.get_tensor("pair.in.m").to(dev).to(I64)
                    self.pout_w, self.pout_m = f.get_tensor("pair.out.w").to(dev), f.get_tensor("pair.out.m").to(dev).to(I64)
        self.dblock = int(self.meta.get("d_block") or 0)
        self.dexp_max, self.dexp0, self.dsat, self.dn = 0, None, 0, 0  # d_block: the largest block exponent seen; layer 0's exponents of the last forward; values saturated / seen
        w = self.meta.get("window") or None
        self.win = [(w["window"], w["sinks"]) if w and i in w["windowed_layers"] else None for i in range(self.meta["layers"])]
        ws = self.meta.get("windows")  # per-layer windows (config "ilogs_windows": W per layer, 0 = global; qwen3.set_layer_windows)
        if ws:
            self.win = [(int(x), int(self.meta.get("window_sinks", 4))) if x else None for x in ws]
        wm = win_map()
        if wm:  # speed probes only (ILOGS_WIN_MAP): another window per layer than the model was healed with
            self.win = [(wm.get(w[0], w[0]), w[1]) if w else None for w in self.win]
        wl = win_list()
        if wl:  # speed probes only (ILOGS_WIN_LIST): an explicit window per layer (0 = global)
            assert len(wl) == len(self.win), (wl, self.win)
            ns = next((w[1] for w in self.win if w), 4)
            self.win = [(x, ns) if x else None for x in wl]
        self.k4_layers = k4_layer_list(self.meta, self.win, k4)
        self.head_win = {}  # {layer: {kv_head: (window, sinks)}} (meta "head_windows", item 8)
        for li, h, w, sk in (self.meta.get("head_windows") or []):
            assert self.win[li] is not None and int(sk) == self.win[li][1], (li, h, w, sk, self.win[li])
            self.head_win.setdefault(int(li), {})[int(h)] = (int(w), int(sk))

    def down_block(self, lin, h):
        """d_block path: hh = clamp(h, +-127 << E_CAP), per (row, block j of D_BLOCK channels) e = max(bitlen(block absmax) - 7, 0)
        (<= E_CAP), D8 = clamp(requant(hh, e), -127, 127); acc_j = D8_j . down.w_j (int32), acc64 = sum_j acc_j << e_j
        (|acc64| < 2^21 * 2^20 * 24 < 2^46), y = requant(acc64 * m, sh) (rs = 1, rs0 = 0). Returns (y, e int64 [..., nb])."""
        hh = h.clamp(-(127 << E_CAP), 127 << E_CAP)
        self.dsat += int((hh != h).sum()); self.dn += h.numel()
        hb = hh.unflatten(-1, (-1, D_BLOCK))
        e = (bitlen(hb.abs().amax(-1, keepdim=True)) - 7).clamp(min=0)
        d8 = requant(hb, e).clamp(-127, 127)
        nb = hb.shape[-2]
        wb = lin.w.view(nb, D_BLOCK, -1)
        acc = torch.zeros(*h.shape[:-1], wb.shape[-1], dtype=I64, device=h.device)
        for j in range(nb):
            acc += torch.matmul(d8[..., j, :].to(F64), wb[j]).to(I64) << e[..., j, :]
        e = e[..., 0]
        self.dexp_max = max(self.dexp_max, int(e.max()))
        return requant(acc * lin.m, lin.sh), e

    @staticmethod
    def one(x):
        return torch.ones_like(x[..., :1]), torch.zeros_like(x[..., :1])

    def norm8s(self, x, G, mN, shN):
        s0 = (bitlen(x.abs().amax(-1, keepdim=True)) - 18).clamp(min=0)
        xs = x >> s0
        n = isqrt((xs * xs).sum(-1, keepdim=True)) + 1
        y = (xs * ((mN << 30) // n) + (1 << 15)) >> 16
        return (((y * G + (1 << (shN - 1))) >> shN).clamp(-127, 127), *self.one(x))

    def k4_keys(self, raw, G, mk, shk):
        """K4 keys of a k4 layer: X = clamp(requant(R mk, shk - F), +-(127 << F)) (R as qk: l2n, Gk, RoPE), then k4_quant ->
        (K4 * m per group [B, T, hk, 128] (|.| <= 1785), E [B, T, hk, 1])."""
        X = (l2n(raw, TQ) * G + (1 << 13)) >> 14
        T = raw.shape[1]
        c, s = self.cos[:T, None, :], self.sin[:T, None, :]
        a, b = X[..., :HD // 2], X[..., HD // 2:]
        R = torch.cat([(a * c - b * s + (1 << 13)) >> 14, (b * c + a * s + (1 << 13)) >> 14], -1)
        X = requant(R * mk, torch.tensor(shk - K4F, device=R.device)).clamp(-(127 << K4F), 127 << K4F)
        K4, m, E = k4_quant(X)
        return K4 * m.repeat_interleave(K4GROUP, -1), E

    def attention(self, Q, K, V, SH, win, chunk=256, hwin=None):
        """Q [T, 16, 128] (15-bit), K, V [T, hk, 128] (int8 values; hk = 8, or the layer's KV heads) of one row -> o int64 [T, 16 * 128].
        K4 layer: K = (K4 * m [T, hk, 128], E [T, hk, 1]) and SH = the layer's SH + F: s = (Q8 . K4 m) << E (int32 exact)."""
        KE = None
        if isinstance(K, tuple):
            K, KE = K
        HK = K.shape[1]
        if not self.q8:
            assert HK == 8 and not hwin, "per-layer KV heads / per-head windows need int8 q"
            return IntV2.attention(self, Q, K, V, SH, win, chunk)
        T, G = Q.shape[0], H // HK
        e = (bitlen(Q.abs().amax(-1, keepdim=True)) - 7).clamp(min=0)          # [T, 16, 1]
        Q = requant(Q, e).clamp(-127, 127)
        sh = SH - e
        Kt, Vt = K.permute(1, 2, 0).to(F64), V.permute(1, 0, 2).to(F64)
        kk = torch.arange(T, device=Q.device)[None, :]
        out = torch.empty(T, H, HD, dtype=I64, device=Q.device)
        C1, C2, C3 = POLY
        for t0 in range(0, T, chunk):
            q = Q[t0:t0 + chunk]
            Tc = q.shape[0]
            grp = lambda t: t.view(Tc, HK, G, -1).permute(1, 2, 0, 3).reshape(HK, G * Tc, -1)  # noqa: E731
            n = t0 + Tc
            s = torch.matmul(grp(q).to(F64), Kt[:, :, :n]).to(I64)
            if KE is not None:
                s = s << KE[:n, :, 0].permute(1, 0)[:, None, :]
                assert int(s.abs().max()) < 1 << 30
            shg = grp(sh[t0:t0 + chunk])
            pp = (t0 + torch.arange(Tc, device=Q.device))[:, None]
            vis = kk[:, :n] <= pp
            if hwin:  # per-KV-head windows (item 8): vis [HK, G * Tc, n], the grp layout (head, g, row)
                wh = torch.tensor([hwin.get(h, win)[0] for h in range(HK)], device=Q.device)[:, None, None]
                vis = (vis[None] & ((kk[None, :, :n] >= pp[None] - (wh - 1)) | (kk[None, :, :n] < win[1]))).repeat(1, G, 1)
            else:
                if win is not None:
                    vis = vis & ((kk[:, :n] >= pp - (win[0] - 1)) | (kk[:, :n] < win[1]))
                vis = vis.repeat(G, 1)[None]
            m = torch.where(vis, s, torch.full_like(s, -(1 << 62))).amax(-1, keepdim=True)
            dd = m - torch.where(vis, s, m)
            dd = torch.where(shg >= 0, dd >> shg.clamp(min=0), dd << (-shg).clamp(min=0))
            ee, f = dd >> 6, dd & 63
            y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6)
            P = ((y >> 3).clamp(max=4095) >> ee.clamp(max=31)) * vis
            del s, dd, ee, f, y
            l = P.sum(-1, keepdim=True).clamp(min=1)
            acc = (torch.matmul((P >> 6).to(F64), Vt[:, :n]).to(I64) * 64 + torch.matmul((P & 63).to(F64), Vt[:, :n]).to(I64)) << OSH
            o = torch.sign(acc) * ((acc.abs() + l // 2) // l)
            out[t0:t0 + Tc] = o.view(HK, G, Tc, HD).permute(2, 0, 1, 3).reshape(Tc, H, HD)
        return out.view(T, H * HD)

    def embed(self, tokens):
        t = tokens.to(self.dev)
        if getattr(self, "pairs", None):  # 1b: ids >= base take the pair input rows
            isp = t >= self.pbase
            tt, tp = torch.where(isp, 0, t), (t - self.pbase).clamp(min=0)
            if self.pin_x is not None:  # rule c1: input rows already in x0 units
                x = self.head_w[tt].to(I64) * self.head_m[tt][..., None]
                return torch.where(isp[..., None], self.pin_x[tp], requant(x, torch.tensor(-(FRES + self.E), device=self.dev)))
            w = torch.where(isp[..., None], self.pin_w[tp].to(I64), self.head_w[tt].to(I64))
            m = torch.where(isp, self.pin_m[tp], self.head_m[tt])
            return requant(w * m[..., None], torch.tensor(-(FRES + self.E), device=self.dev))
        return requant(self.head_w[t].to(I64) * self.head_m[t][..., None], torch.tensor(-(FRES + self.E), device=self.dev))

    @torch.no_grad()
    def forward(self, tokens, per_layer=None):
        """tokens int64 [B, T], each row a segment from position 0 -> the residual after the last layer, int64 [B, T, 1024]."""
        B, T = tokens.shape
        x = self.embed(tokens)
        dev = self.dev
        for li, (p, win) in enumerate(zip(self.layers, self.win)):
            s1, s2, sa, sd = p["static"]
            qkv = p["qkv"](*(self.norm8s(x, p["G1"], *p["n1"]) if s1 else self.norm8(x, p["G1"])))
            q = self.qk(qkv[..., :H * HD].view(B, T, H, HD), p["Gq"], p["mq"], p["shq"], QMAX)
            hk = p["hk"]
            v = qkv[..., (H + hk) * HD:].clamp(-127, 127).view(B, T, hk, HD)
            if li in self.k4_layers:  # K4 keys (k4_layer_list; windowed or not)
                assert self.q8, "K4 keys need int8 q"
                km, ke = self.k4_keys(qkv[..., H * HD:(H + hk) * HD].view(B, T, hk, HD), p["Gk"], p["mk"], p["shk"])
                u = torch.stack([self.attention(q[b], (km[b], ke[b]), v[b], p["SH"] + K4F, win, hwin=self.head_win.get(li)) for b in range(B)]) << p["ev"]
            else:
                k = self.qk(qkv[..., H * HD:(H + hk) * HD].view(B, T, hk, HD), p["Gk"], p["mk"], p["shk"], 127)
                u = torch.stack([self.attention(q[b], k[b], v[b], p["SH"], win, hwin=self.head_win.get(li)) for b in range(B)]) << p["ev"]
            if sa:
                x = (x + p["o"](requant(u, torch.tensor(p["sa"], device=dev)).clamp(-127, 127), *self.one(x))).clamp(-SAT, SAT)
            else:
                A8, M = req8(u)
                x = (x + p["o"](A8, *rowscale(M))).clamp(-SAT, SAT)
            g, up = p["gu"](*(self.norm8s(x, p["G2"], *p["n2"]) if s2 else self.norm8(x, p["G2"]))).chunk(2, -1)
            h = self.silu_mul(g, up)
            if self.dblock:
                y, e = self.down_block(p["down"], h)
                if p is self.layers[0]:
                    self.dexp0 = e
                x = (x + y).clamp(-SAT, SAT)
            elif sd:
                x = (x + p["down"](requant(h, torch.tensor(p["sd"], device=dev)).clamp(-127, 127), *self.one(x))).clamp(-SAT, SAT)
            else:
                D8, M = req8(h)
                x = (x + p["down"](D8, *rowscale(M))).clamp(-SAT, SAT)
            if per_layer is not None:
                per_layer.append(sha(x))
        return x

    @torch.no_grad()
    def logits(self, x, rows=128):
        """x int64 [R, 1024] (forward output rows) -> int64 [R, V] logits in Q.10 (int32 values), the V real tokens only."""
        X8, rs, rs0 = self.norm8(x, self.Gf)
        hs = rs * self.mh
        hb = (bitlen(hs) - 15).clamp(min=0)
        hr, s = hs >> hb, self.shh - rs0 - hb
        W, m = self.head_w[:self.V].to(F64).t().contiguous(), self.head_m[:self.V]
        if getattr(self, "pairs", None):  # 1b: the pair head rows follow the V token rows
            W, m = torch.cat([W, self.pout_w.to(F64).t()], 1).contiguous(), torch.cat([m, self.pout_m])
        out = []
        for i in range(0, X8.shape[0], rows):
            t = torch.matmul(X8[i:i + rows].to(F64), W).to(I64) * m
            assert int(t.abs().max()) < 1 << 30
            out.append(requant(t * hr[i:i + rows], s[i:i + rows]).clamp(-(1 << 30), 1 << 30))
        return torch.cat(out)

    def bounds(self, logits, tokens):
        """(lo, hi) int64 [rows] of the token's interval in the row's CDF (total 2^30); logits [rows, V] (pairs: [rows, V + n])."""
        tok_only = logits.shape[1] == self.V and (tokens.numel() == 0 or int(tokens.max()) < self.V)  # a pair file's V-column head, no pair ids
        if getattr(self, "pairs", None) and not tok_only:
            assert logits.shape[1] == self.V + self.NP
            t = tokens.to(I64)
            return IntV2.bounds(self, logits, torch.where(t >= self.pbase, self.V + t - self.pbase, t))
        assert logits.shape[1] == self.V
        return IntV2.bounds(self, logits, tokens)
