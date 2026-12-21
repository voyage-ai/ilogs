"""Per-layer KV head counts for ilogs/engine/qwen3.py (v11 co-design; report 01b Sec. 10.2).

In the hybrid models (v10: 4 global + 14 windowed layers) the global layers read most of the KV bytes of a long-context
unzip step (results/v8_engine/engine_prof_S90_P16384_ff_split.json: attention is 88% of a v10 step at 16k context and the
4 global layers read 82% of its bytes). Fewer KV heads in just those layers cut those bytes in proportion.

GkvEngine(path, ..., kv_heads=None, pool=None): kv_heads maps layer -> KV heads (default: the checkpoint's config.json
"ilogs_kv_heads", a list per layer, else every layer keeps num_key_value_heads). pool=True builds a stand-in from a
checkpoint with more KV heads by averaging the k_proj / v_proj rows of each group of heads (timing and exactness only: the
ratio needs a trained model). A layer with G = NH / nkv query heads per KV head runs its attention on tiles of at most
32 / G positions (each engine tile cut into pieces), so zip and unzip rows of that layer stay within one MMA shape (at most 32
rows) and give the same bits.
"""
import json, os
import torch
from ilogs.engine import qwen3 as E


class GkvEngine(E.Qwen3Engine):
    def __init__(self, path, slots, max_len, kv_heads=None, pool=False, gsplit=0, **kw):
        super().__init__(path, 1, max_len, **kw)  # one slot: the caches are allocated below, per layer
        self.slots = slots
        cfg = self.cfg
        if kv_heads is None:
            kv_heads = cfg.get("ilogs_kv_heads")
        if isinstance(kv_heads, dict):
            kv_heads = [int(kv_heads.get(i, kv_heads.get(str(i), self.NKV))) for i in range(self.L)]
        self.nkv = list(kv_heads) if kv_heads else [self.NKV] * self.L
        assert len(self.nkv) == self.L
        D, NH = self.D, self.NH
        for i, n in enumerate(self.nkv):
            assert NH % n == 0 and n <= self.NKV
            ln = self.kc[i].shape[1]
            self.kc[i] = torch.zeros((slots, ln, n, D), dtype=self.kc[i].dtype, device=self.device)
            self.vc[i] = torch.zeros((slots, ln, n, self.vc[i].shape[-1]), dtype=self.vc[i].dtype, device=self.device)
            if self.v4:
                self.vs[i] = torch.zeros((slots, ln, n, D // 32), dtype=self.vs[i].dtype, device=self.device)
            if n == self.NKV:
                continue
            w = self.layers[i]["qkv"]
            if w.shape[0] == (NH + 2 * n) * D:  # a checkpoint trained with n KV heads in this layer: already in place
                continue
            q, k, v = w[:NH * D], w[NH * D:(NH + self.NKV) * D], w[(NH + self.NKV) * D:]
            if pool:
                r = self.NKV // n
                k = k.view(n, r, D, -1).float().mean(1).reshape(n * D, -1).to(w.dtype)
                v = v.view(n, r, D, -1).float().mean(1).reshape(n * D, -1).to(w.dtype)
            else:
                raise ValueError(f"layer {i}: qkv has {w.shape[0]} rows, expected {(NH + 2 * n) * D} for {n} KV heads (pool=True for a stand-in)")
            self.layers[i]["qkv"] = torch.cat([q, k, v]).contiguous()
        self.attn2 = True  # the per-layer path below always uses _attn2 (or _attn2s)
        # gsplit = CH > 0: global layers with fewer KV heads run split-K attention over fixed chunks of CH keys (_attn2s +
        # _attn_comb, zip and unzip alike, so the same bits): with 1 or 2 KV heads, _attn2 would run one program per (tile,
        # KV head) over the whole context, too few to keep the GPU's memory system busy
        self.gsplit = int(gsplit)
        assert self.gsplit % E.BN_ATT == 0
        self._cut = {}

    def _tiles_cut(self, tiles, qt, P):
        """Tiles of up to qt positions -> tiles of up to P positions (pieces with n = 0 run no rows)."""
        c = -(-qt // P)
        if c == 1:
            return tiles, qt
        j = torch.arange(c, device=tiles.device, dtype=torch.int32)
        t = tiles[:, :, None].expand(4, tiles.shape[1], c)
        n = (t[2] - j * P).clamp(0, P)
        # an empty piece gets position 0: _attn2 reads key blocks up to its position + n, so it then reads none
        out = torch.stack([t[0], t[1] + j * P, n, torch.where(n > 0, t[3] + j * P, 0)]).reshape(4, -1)
        return out, P

    def _attention(self, i, qkv, lw, q, ao, slots, pos, tiles, M, T, qt):
        NH, NKV, D = self.NH, self.nkv[i], self.D
        G = NH // NKV
        kc, vc = self.kc[i], self.vc[i]
        vs = self.vs[i] if self.v4 else vc
        E._qk_rope_cache[(M, NH + 2 * NKV)](qkv, lw["qn"], lw["kn"], self.cos, self.sin, pos, slots, q, kc, vc,
                                            qkv.stride(0), q.stride(0), q.stride(1), kc.stride(0), kc.stride(1), kc.stride(2),
                                            self.eps, NH=NH, NKV=NKV, D=D, VS=vs, sv_s=vc.stride(0), sv_p=vc.stride(1),
                                            sv_h=vc.stride(2), sb_s=vs.stride(0), sb_p=vs.stride(1), sb_h=vs.stride(2), V4=self.v4,
                                            RING=self.ring[i], BN=E.BN_ATT)
        if qt * G > 32:
            tiles, qt = self._tiles_cut(tiles, qt, max(1, 32 // G))
        T = tiles.shape[1]
        if self.gsplit and not self.windows[i] and NKV < self.NKV and not self.v4:
            CHB = self.gsplit // E.BN_ATT
            NC = -(-(-(-kc.shape[1] // E.BN_ATT)) // CHB)
            R = qt * G
            pm = torch.empty(T * NKV * NC * R, dtype=torch.float32, device=q.device)
            pl = torch.empty_like(pm)
            pa = torch.empty(T * NKV * NC * R * D, dtype=torch.float32, device=q.device)
            E._attn2s[(T, NKV, NC)](q, kc, vc, pm, pl, pa, tiles[0], tiles[1], tiles[2], tiles[3], self.scale, q.stride(0),
                                    q.stride(1), kc.stride(0), kc.stride(1), kc.stride(2), vc.stride(0), vc.stride(1),
                                    vc.stride(2), G=G, QT=qt, D=D, BN=E.BN_ATT, CHB=CHB, NC=NC, num_warps=4 if R <= 32 else 8)
            E._attn_comb[(T, NKV)](pm, pl, pa, ao, tiles[1], tiles[2], tiles[3], ao.stride(0), D, G=G, QT=qt, D=D, BN=E.BN_ATT,
                                   CHB=CHB, NC=NC, num_warps=4)
            return
        E._attn2[(T, NKV)](q, kc, vc, vs, ao, tiles[0], tiles[1], tiles[2], tiles[3], self.scale, self.windows[i],
                           q.stride(0), q.stride(1), kc.stride(0), kc.stride(1), kc.stride(2), vc.stride(0), vc.stride(1),
                           vc.stride(2), vs.stride(0), vs.stride(1), vs.stride(2), ao.stride(0), D, G=G, QT=qt, D=D,
                           BN=E.BN_ATT, V4=self.v4, NSINK=self.nsink, RING=self.ring[i], num_warps=4 if qt * G <= 32 else 8)


def global_layers(cfg):
    w = cfg.get("ilogs_window")
    if not w:
        return []
    wl = set(w["windowed_layers"])
    return [i for i in range(cfg["num_hidden_layers"]) if i not in wl]
