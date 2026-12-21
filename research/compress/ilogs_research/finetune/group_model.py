"""Group model pilot (report 01c Sec. 2.1): the 18-layer body runs once per group of B tokens, a small causal local decoder
inside each group gives every token its own distribution (the range coder stays per token and exact).

Layout of one unit (inputs x_0 = [EOS], x_1..x_n; position p predicts x_{p+1}):
  local grid   group g holds positions p = gB .. gB + B - 1 (j = p - gB, the position in the group)
  body slot g  input = pool(x_{gB-B+1} .. x_{gB}) (the B inputs ending at the group's first position; slot 0 pools x_0 alone),
               rope position g, windows of the body converted to groups (window // B, at least 5). Its output o_g depends on
               x_0 .. x_{gB} only, which every position of group g knows. In unzip terms: the local steps of group g-1 decode
               x_{gB-B+1} .. x_{gB}; that completed group is pooled into slot g (one heavy update), then the local steps of
               group g run. With the pooling at its init (last input only), slot g is x_{gB}'s embedding, so o_g starts as the
               body's own next-token prediction for position gB (on a context that keeps every B-th token).
  pooling      sum_c w[c] * E(x_c) (per position, per channel; init w[B-1] = 1, others 0) + Mix(concat_c e256(x_c)) (init 0)
  local        z_p = e256(x_p) + Cd(norm(o_g)); L causal layers of width 256 (4 heads x 64, rope over j, SwiGLU 768) that see
               x_gB .. x_p only (the group's true prefix); h_p = Out(norm(z_p)) + S(norm(o_g)) in R^r (S: a per-group skip)
  head         logits_p = h_p (E P)^T over the tied embedding E [V, 1024] through a learned P [1024, r] (the vocab GEMM's
               inner dimension is r, the knob of the cost probe: 256, 128). Init: P = the top-r right singular vectors of
               E, S = P^T, Out = 0, so the model starts at the body's rank-r prediction for every position of the group.
  e256         x -> E(x) Pe (Pe [1024, 256], a learned low-rank projection of the tied embedding)
Loss: fused KD (qwen3.fused_kd) with soft target 0.5 onehot + 0.5 softmax(v18wd_long on the same tokens); markers and padding
unscored. The body is frozen in stage 1 (gradients flow through it into the pooling); --lora R adds LoRA to the body (stage 2).

  train  torchrun -m ilogs_research.finetune.group_model train --out DIR --B 16 [--rank-head 256] [--steps N] [--lora 0]
  check  python -m ilogs_research.finetune.group_model check --B 16          (1 GPU: shapes, causality, leakage, a short timing)
  eval   python -m ilogs_research.finetune.group_model eval --run DIR        (1 GPU: every saved step; bits per token vs v18wd_long)
"""
import argparse, datetime, json, math, os, pickle, sys, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ilogs_research.finetune import data as D
from ilogs_research.finetune import qwen3 as Q

REPO = Path(__file__).resolve().parents[2]
R = Path("/data20/chandan.singh/runs/lp03_ft")
BODY = R / "v18wd_long/merged"
CACHE = R / "data_cache/db036cfd428eedd5.pkl"  # v18wd8k's entry: mix v3, qwen3_zip32, CUTS logu:512:8192, seed 29, T 16512, B 3
RES = REPO / "data/benchmarks/results/group"
QAT_SPEC = "k=c8,q=r8,v=s8,x=int8,w=int8,h=int8,e=m63,a=s8"  # v18wd_long's ilogs_qat


def now_et():
    return datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S")


class RMS(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight).to(x.dtype)


class LocalBlock(nn.Module):
    def __init__(self, d=256, heads=4, ff=768):
        super().__init__()
        self.h, self.hd = heads, d // heads
        self.n1, self.n2 = RMS(d), RMS(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.gu = nn.Linear(d, 2 * ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)
        nn.init.zeros_(self.o.weight); nn.init.zeros_(self.down.weight)

    def forward(self, z, cos, sin, prev=None):  # z [G, B, d]; causal over B
        """prev (--local-prev): bool [G], the group has a previous group in its unit; its B positions are then extra keys
        (rope positions -B .. -1 relative to the group: cos / sin carry 2B rows)."""
        G, B, d = z.shape
        q, k, v = self.qkv(self.n1(z)).view(G, B, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)  # [G, H, B, hd]
        if prev is None:
            q, k = Q.rope(q, cos, sin), Q.rope(k, cos, sin)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            sh = lambda t: torch.cat([t[:1] * 0, t[:-1]], 0)  # noqa: E731  row g-1 (row -1: zeros, masked)
            k2, v2 = torch.cat([sh(k), k], 2), torch.cat([sh(v), v], 2)
            q, k2 = Q.rope(q, cos[:, :, B:], sin[:, :, B:]), Q.rope(k2, cos, sin)
            i = torch.arange(B, device=z.device)
            m = torch.cat([prev[:, None, None].expand(G, B, B), (i[None, :] <= i[:, None])[None].expand(G, B, B)], 2)
            a = F.scaled_dot_product_attention(q, k2, v2, attn_mask=m[:, None])
        a = a.transpose(1, 2).reshape(G, B, d)
        z = z + self.o(a)
        g, u = self.gu(self.n2(z)).chunk(2, -1)
        return z + self.down(F.silu(g) * u)


class MTPBlock(nn.Module):
    """--mtp local (DeepSeek-V3 MTP depth-1 shape, inside a group): x_p = M [norm(o_g); norm(E x_p)] (2048 -> 1024, init [I; 0]
    so x starts as the stale hidden), then one full-width Qwen3 layer initialised from the body's last layer (fp32 copies,
    trained), causal over the group's true prefix (rope over j), then the body's final norm (copy, trained). Output: the
    1024 hidden for the tied head."""

    def __init__(self, body, B):
        super().__init__()
        c, L = body.config, body.layers[-1]
        D_, self.nh, self.nkv, self.hd = c["hidden_size"], L.nh, L.nkv, L.hd
        self.n_o, self.n_e = RMS(D_), RMS(D_)
        self.M = nn.Linear(2 * D_, D_, bias=False)
        with torch.no_grad():
            self.M.weight.zero_(); self.M.weight[:, :D_].copy_(torch.eye(D_))
        cp = lambda w: nn.Parameter(w.detach().float().clone())  # noqa: E731
        self.qkv, self.o, self.gu, self.down = (cp(getattr(L, n).weight) for n in ("qkv", "o", "gate_up", "down"))
        self.ln1, self.ln2, self.qn, self.kn = (cp(getattr(L, n).weight) for n in ("input_layernorm", "post_attention_layernorm", "q_norm", "k_norm"))
        self.fn = cp(body.norm.weight)
        inv = body.inv_freq.float()
        f = torch.arange(B, device=inv.device).float()[:, None] * inv
        emb = torch.cat((f, f), -1)
        self.register_buffer("cos", emb.cos()[None, None], persistent=False)
        self.register_buffer("sin", emb.sin()[None, None], persistent=False)

    @staticmethod
    def rms(x, w):
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * w

    def forward(self, o, emb):  # o [G, 1024] (stale hidden), emb [G, B, 1024] -> [G, B, 1024]
        G, B, D_ = emb.shape
        x = self.M(torch.cat([self.n_o(o.float())[:, None].expand(G, B, D_), self.n_e(emb.float())], -1))
        h = self.rms(x, self.ln1).to(torch.bfloat16)
        q, k, v = F.linear(h, self.qkv.to(torch.bfloat16)).split([self.nh * self.hd, self.nkv * self.hd, self.nkv * self.hd], -1)
        q = Q.rope(self.rms(q.view(G, B, self.nh, self.hd), self.qn).to(torch.bfloat16).transpose(1, 2), self.cos, self.sin)
        k = Q.rope(self.rms(k.view(G, B, self.nkv, self.hd), self.kn).to(torch.bfloat16).transpose(1, 2), self.cos, self.sin)
        v = v.view(G, B, self.nkv, self.hd).transpose(1, 2)
        q, k = q.to(torch.bfloat16), k.to(torch.bfloat16)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True).transpose(1, 2).reshape(G, B, -1)
        x = x + F.linear(a, self.o.to(torch.bfloat16)).float()
        g, u = F.linear(self.rms(x, self.ln2).to(torch.bfloat16), self.gu.to(torch.bfloat16)).chunk(2, -1)
        x = x + F.linear(F.silu(g) * u, self.down.to(torch.bfloat16)).float()
        return self.rms(x, self.fn)


class GroupModel(nn.Module):
    def __init__(self, body, B, r=256, d=256, layers=2, ff=768, local_prev=False, group_logits=False, full_head=False, stale=False, mtp=False):
        super().__init__()
        self.mtp = MTPBlock(body, B) if mtp else None
        self.stale = stale  # --stale (pivot, 2026-12-10): no pooling; the body runs token-level unchanged and group g's state is its
        # final hidden at the group's first position gB (unzip: the heavy update ingests the decoded group as B rows at once)
        self.local_prev, self.group_logits, self.full_head = local_prev, group_logits, full_head
        if full_head:  # --full-head: h_p = norm(o_g) + Up(local) in 1024, logits = E h_p (the tied head at full rank; no P)
            r = body.config["hidden_size"]
        self.body, self.B, self.r, self.d = body, B, r, d
        D_ = body.config["hidden_size"]
        E = body.embed.data.float()
        self.pool_w = nn.Parameter(torch.zeros(B, D_)); self.pool_w.data[B - 1] = 1
        self.pool_mix = nn.Linear(B * d, D_, bias=False); nn.init.zeros_(self.pool_mix.weight)
        self.e_down = nn.Linear(D_, d, bias=False)
        nn.init.normal_(self.e_down.weight, std=1.0 / (E.pow(2).sum(1).mean().sqrt().item()))  # e256 rows of unit scale
        self.c_down = nn.Linear(D_, d, bias=False); nn.init.normal_(self.c_down.weight, std=D_ ** -0.5)
        self.blocks = nn.ModuleList(LocalBlock(d, 4, ff) for _ in range(layers))
        self.out_norm = RMS(d)
        self.out = nn.Linear(d, r, bias=False); nn.init.zeros_(self.out.weight)
        Vh = torch.eye(D_, device=E.device) if full_head else torch.linalg.svd(E[:151669], full_matrices=False)[2]  # tokenizer rows only
        self.P = nn.Parameter(Vh[:r].t().contiguous())  # [1024, r]
        self.skip = nn.Linear(D_, r, bias=False); self.skip.weight.data.copy_(Vh[:r])
        if group_logits:  # --group-logits: logits_p = E u_g + (E P) h_p; u_g = U norm(o_g) once per group (init U = I: the body's own
            # head), the rank-r part a per-token correction (init 0). Unzip: one full-rank vocab row per group, a rank-r row per token
            self.ug = nn.Linear(D_, D_, bias=False); self.ug.weight.data.copy_(torch.eye(D_))
            nn.init.zeros_(self.skip.weight)
        hd = d // 4
        inv = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
        f = (torch.arange(2 * B) if local_prev else torch.arange(B)).float()[:, None] * inv
        emb = torch.cat((f, f), -1)
        self.register_buffer("lcos", emb.cos()[None, None], persistent=False)
        self.register_buffer("lsin", emb.sin()[None, None], persistent=False)
        if stale:  # h_p = og[j] o_g + cgain * Out(local) (j = 0: og = 1, no correction). cgain starts at the body's final-norm weights
            # so Out works on the hidden's scale (rms ~4 per dim); a zero-init Out alone needed ~500 steps to reach it (runs of 11:05 ET)
            self.og = nn.Parameter(torch.ones(B))
            self.cgain = nn.Parameter(body.norm.weight.data.float().clone())
        if not stale:
            self.set_group_windows()
        else:
            self.group_windows = None

    def set_group_windows(self):
        """The body's windows (tokens) as groups: window // B keys, at least 5 (kernels' lower bound); globals stay global."""
        from ilogs_research.finetune.kernels import WINDOW
        self.group_windows = []
        for L in self.body.layers:
            if L.window:
                L.win = max(5, (L.win or WINDOW) // self.B)
            self.group_windows.append(L.win if L.window else 0)

    def trainable(self):
        return [p for n, p in self.named_parameters() if not n.startswith("body.")]

    def state(self):
        return {n: p.detach().cpu() for n, p in self.named_parameters() if not n.startswith("body.")}

    def head(self):
        """W_r = E P [V, r] (bf16), differentiable in P; --group-logits: [E P, E] [V, r + 1024] (h carries [h_p, u_g])."""
        if self.full_head:
            return self.body.embed.to(torch.bfloat16)
        W = (self.body.embed.float() @ self.P).to(torch.bfloat16)
        return torch.cat([W, self.body.embed.to(torch.bfloat16)], 1) if self.group_logits else W

    def layout(self, pos):
        """pos [N] (flat, per-unit positions from 0) -> index tensors of the local grid and the pool grid."""
        B, dev = self.B, pos.device
        start = pos == 0
        u = torch.cumsum(start.long(), 0) - 1
        L = torch.bincount(u)
        G = (L + B - 1) // B
        gb = torch.cumsum(G, 0) - G
        NG = int(G.sum())
        lrow, lcol = gb[u] + pos // B, pos % B
        pp = pos + B - 1
        pval = pp // B < G[u]
        prow, pcol = gb[u] + pp // B, pp % B
        gunit = torch.repeat_interleave(torch.arange(len(G), device=dev), G)
        gpos = torch.arange(NG, device=dev) - gb[gunit]
        n = len(G) + 1
        cu = torch.full((max(16, 1 << (n - 1).bit_length()),), NG, dtype=torch.int32, device=dev)
        cu[1:len(G)] = torch.cumsum(G, 0)[:-1].to(torch.int32); cu[0] = 0
        return dict(NG=NG, lrow=lrow, lcol=lcol, pval=pval, prow=prow[pval], pcol=pcol[pval], gpos=gpos, cu=cu, maxlen=int(G.max()))

    def body_forward(self, v, gpos, cu, maxlen):
        """v [NG, 1024] group inputs -> normed body output [NG, 1024] (the layers' QAT forward, group windows)."""
        m = self.body
        x = v[None].to(torch.bfloat16)
        cos, sin = Q.rope_tables.__wrapped__(gpos[None], m.inv_freq, x.dtype)
        for layer in m.layers:
            x = layer(x, cos, sin, (cu, maxlen))
        return m.norm(x)[0]

    def forward(self, ids, pos, lay=None, hb=None):
        """ids, pos [N] flat (packed units, positions from 0 per unit) -> h [N, r] (bf16) for the head.
        --stale: hb [N, 1024] the body's token-level final hidden (normed); only its rows at positions gB are used."""
        lay = lay or self.layout(pos)
        B, NG = self.B, lay["NG"]
        emb = F.embedding(ids, self.body.embed).to(torch.bfloat16)  # the merged embedding holds the trained marker row
        e256 = (emb @ self.e_down.weight.t().to(torch.bfloat16))
        if self.stale:
            first = lay["lcol"] == 0
            o = hb.new_zeros(NG, hb.shape[-1]); o[lay["lrow"][first]] = hb[first]
            if self.mtp is not None:  # full-width local; j = 0 keeps the body's hidden exactly
                EG = emb.new_zeros(NG, B, emb.shape[1]); EG[lay["lrow"], lay["lcol"]] = emb
                hm = self.mtp(o, EG)
                hm = torch.where((torch.arange(B, device=hm.device) == 0)[None, :, None], o.float()[:, None], hm)
                h = hm[lay["lrow"], lay["lcol"]].to(torch.bfloat16)
                return Q.fake_quant(h, "int8") if Q.QAT.get("h") else h
            return self.local_head(e256, o, lay)
        # pooling: grid [NG, B] of the inputs ending at each group's first position
        PE = emb.new_zeros(NG, B, emb.shape[1]); PE[lay["prow"], lay["pcol"]] = emb[lay["pval"]]
        Pe = e256.new_zeros(NG, B, self.d); Pe[lay["prow"], lay["pcol"]] = e256[lay["pval"]]
        v = (PE.float() * self.pool_w).sum(1) + self.pool_mix(Pe.reshape(NG, -1).float())
        o = self.body_forward(v, lay["gpos"], lay["cu"], lay["maxlen"])  # [NG, 1024]
        return self.local_head(e256, o, lay)

    def local_head(self, e256, o, lay):
        B, NG = self.B, lay["NG"]
        z = e256.new_zeros(NG, B, self.d); z[lay["lrow"], lay["lcol"]] = e256
        z = z.float() + self.c_down(o.float())[:, None]
        prev = (lay["gpos"] > 0) if self.local_prev else None
        for blk in self.blocks:
            z = blk(z, self.lcos, self.lsin, prev)
        corr = self.out(self.out_norm(z))
        if self.stale:  # j = 0: the body's own prediction at gB, exactly v18wd_long (no local correction)
            m = (torch.arange(B, device=corr.device) > 0).to(corr.dtype)
            g = torch.where(m > 0, self.og, torch.ones_like(self.og))
            ob = o.float() if self.full_head else self.skip(o.float())
            h = corr * self.cgain * m[None, :, None] + ob[:, None] * g[None, :, None]
        else:
            h = corr + (o.float() if self.full_head else self.skip(o.float()))[:, None]  # [NG, B, r]
        h = h[lay["lrow"], lay["lcol"]].to(torch.bfloat16)
        h = Q.fake_quant(h, "int8") if Q.QAT.get("h") else h
        if self.group_logits:
            u = self.ug(o.float()).to(torch.bfloat16)
            u = Q.fake_quant(u, "int8") if Q.QAT.get("h") else u
            h = torch.cat([h, u[lay["lrow"]]], 1)
        return h


def build(B, r, layers, lora, dev, body_path=BODY, full_ft=False, local_prev=False, group_logits=False, full_head=False, stale=False, mtp=False):
    body = Q.load(body_path, lora, lora, dev, attn="fa4")
    Q.embed_qat(body, QAT_SPEC.split("e=")[1].split(",")[0])
    if full_ft:  # stage 2 (user, 2026-12-10): the body unfrozen as the heals do (fp32 master of every layer weight and norm; tied embedding frozen)
        for p in body.parameters():
            p.requires_grad_(False)
        body.enable_full_ft()
    elif lora:  # stage 2: LoRA on the body (the frozen base weights stay)
        for p in body.parameters():
            p.requires_grad_(False)
        for p in body.lora_parameters():
            p.requires_grad_(True)
    else:
        for p in body.parameters():
            p.requires_grad_(False)
    return GroupModel(body, B, r, layers=layers, local_prev=local_prev, group_logits=group_logits, full_head=full_head, stale=stale, mtp=mtp).to(dev)


# ------------------------------------------------------------------ check (1 GPU)
def check(a):
    dev = torch.device("cuda")
    torch.manual_seed(0)
    gm = build(a.B, a.rank_head, a.layers, 0, dev, local_prev=a.local_prev, group_logits=a.group_logits)
    with torch.no_grad():  # random non-zero init of the zero-initialised maps, so every path carries signal in the check
        for p in [gm.pool_mix.weight, gm.out.weight] + [b.o.weight for b in gm.blocks] + [b.down.weight for b in gm.blocks]:
            p.normal_(std=0.02)
        gm.pool_w.normal_(std=0.3)
    Q.set_qat(None)  # float: QAT's per-batch steps couple positions by design (a batch-level absmax), not by the model
    rng = np.random.default_rng(0)
    lens = [1000, 523, 37]  # three packed units
    ids = np.concatenate([np.concatenate([[151643], rng.integers(0, 151000, n - 1)]) for n in lens])
    pos = np.concatenate([np.arange(n) for n in lens])
    ids_t, pos_t = torch.from_numpy(ids).cuda(), torch.from_numpy(pos).cuda()
    with torch.no_grad():
        h0 = gm(ids_t, pos_t).float()
    out = dict(shapes=dict(N=len(ids), h=list(h0.shape), NG=gm.layout(pos_t)["NG"], group_windows=gm.group_windows), checks=[])
    starts = np.cumsum([0] + lens[:-1])
    B = a.B
    for q in [1, B - 1, B, B + 1, 3 * B - 1, 5 * B + B // 2, 999, int(starts[1]) + 2 * B, int(starts[1]) + 7, int(starts[2]) + 3]:
        ids2 = ids.copy(); ids2[q] = (ids2[q] + 12345) % 151000
        with torch.no_grad():
            h1 = gm(torch.from_numpy(ids2).cuda(), pos_t).float()
        diff = (h1 - h0).abs().amax(1).cpu().numpy()
        u = int(np.searchsorted(starts, q, side="right")) - 1
        p = q - starts[u]
        same_unit = (np.arange(len(ids)) >= starts[u]) & (np.arange(len(ids)) < starts[u] + lens[u])
        before = np.arange(len(ids)) < q
        g_end = starts[u] + min(lens[u], (p // B + 1) * B)  # end of q's group
        rec = dict(q=int(q), unit=u, pos=int(p), j=int(p % B),
                   max_diff_before=float(diff[before].max()) if before.any() else 0.0,  # must be 0: no earlier position sees x_q
                   max_diff_other_units=float(diff[~same_unit & ~before].max()) if (~same_unit & ~before).any() else 0.0,
                   diff_at_q=float(diff[q]),  # the local decoder sees x_q (true prefix)
                   min_diff_rest_of_group=float(diff[q:g_end].min()),
                   max_diff_later_groups=float(diff[g_end:starts[u] + lens[u]].max()) if g_end < starts[u] + lens[u] else None)
        rec["ok"] = rec["max_diff_before"] == 0 and rec["max_diff_other_units"] == 0 and rec["diff_at_q"] > 0
        out["checks"].append(rec)
        print(rec, flush=True)
    # dense reference: the same h from a brute-force per-position recomputation is costly; instead the leakage check above
    # covers it (a position's output may change only for x at or before it, and only within its unit)
    out["all_ok"] = all(c["ok"] for c in out["checks"])
    # timing of one training-shaped micro-batch (3 x 16512 tokens) with QAT on: forward + backward of the group model
    Q.set_qat(QAT_SPEC)
    corpus, units, batches = load_cache()
    from ilogs_research.finetune.splice import MARKER  # noqa: F401
    eos = 151643
    W = None
    spl = dict(mode="B", rate=1.0, seed=29, ctx=8192, m_far=64)
    times = []
    for i in range(6):
        kind, rs = batches[i]
        arr = [D.make_row(corpus, units, r_, 16512, eos, spl) for r_ in rs]
        ids_b, pos_b, doc_b, lab_b = (torch.from_numpy(np.stack(x)).cuda() for x in zip(*arr))
        torch.cuda.synchronize(); t0 = time.time()
        h = gm(ids_b.view(-1), pos_b.view(-1))
        W = gm.head()
        ht = h.new_zeros(h.shape[0], 1024)  # timing only (no teacher here)
        loss, nll = Q.fused_kd(h, ht, W, lab_b.view(-1), 0.5, Wt=gm.body.embed)
        loss.backward()
        torch.cuda.synchronize(); times.append(time.time() - t0)
    out["fwd_bwd_s_per_microbatch"] = [round(t, 3) for t in times]
    out["mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    print(out["fwd_bwd_s_per_microbatch"], out["mem_gb"], "all_ok", out["all_ok"], flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"check_B{a.B}{'_prev' if a.local_prev else ''}{'_gl' if a.group_logits else ''}.json").write_text(json.dumps(out, indent=1) + "\n")


def load_cache():
    from ilogs_research.finetune.train import FileCorpus
    c = pickle.loads(CACHE.read_bytes())
    return FileCorpus(c["files"], c["counts"]), c["units"], c["batches"]


# ------------------------------------------------------------------ train (torchrun, 1 node)
def train(a):
    import torch.distributed as dist
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))); torch.cuda.set_device(dev)
    torch.manual_seed(a.seed)
    torch._dynamo.config.cache_size_limit = 64
    out = Path(a.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True); (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    log = open(out / "log.jsonl", "a") if rank == 0 else None

    def emit(rec):
        if rank == 0:
            rec["time_et"] = now_et(); print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()

    corpus, units, batches = load_cache()
    T, eos = 16512, 151643
    gm = build(a.B, a.rank_head, a.layers, a.lora, dev, a.body, a.full_ft, a.local_prev, a.group_logits, a.full_head, a.stale, a.mtp)
    assert not a.mtp or (a.stale and a.full_head), "--mtp needs --stale --full-head"
    assert not (a.stale and (a.full_ft or a.lora)), "--stale keeps the body frozen (it is the teacher)"
    if a.init:
        gm.load_state_dict(torch.load(a.init, map_location=dev), strict=False)
    teacher = Q.load(BODY, 0, 0, dev, attn="fa4")
    Q.embed_qat(teacher, "m63")
    for p in teacher.parameters():
        p.requires_grad_(False)
    Q.set_qat(QAT_SPEC)
    t_hid = torch.compile(teacher.hidden, dynamic=False)
    params = gm.trainable() + (gm.body.lora_parameters() if a.lora else [])
    hp = [gm.P, gm.skip.weight] + ([gm.ug.weight] if a.group_logits else [])
    if a.stale:  # the gate on the stale hidden: lr 1e-2; --mtp: the copied layer at --lr-mtp (M and its norms at --lr)
        groups_extra = [dict(params=[gm.og], lr=1e-2)]
        if a.mtp:
            groups_extra.append(dict(params=[gm.mtp.qkv, gm.mtp.o, gm.mtp.gu, gm.mtp.down, gm.mtp.ln1, gm.mtp.ln2, gm.mtp.qn, gm.mtp.kn, gm.mtp.fn], lr=a.lr_mtp))
    else:
        groups_extra = []
    ex = [p for g_ in groups_extra for p in g_["params"]]
    groups = [dict(params=[p for p in params if all(p is not x for x in hp + ex)], lr=a.lr), dict(params=hp, lr=a.lr_head)] + groups_extra
    if a.full_ft:
        bp = gm.body.trainable_parameters()
        params = params + bp
        groups.append(dict(params=bp, lr=a.lr_body))
    if a.lora:
        lp = gm.body.lora_parameters()
        groups[0]["params"] = [p for p in groups[0]["params"] if all(p is not x for x in lp)]
        groups.append(dict(params=lp, lr=a.lr_lora))
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.99), weight_decay=0.0)
    steps = a.steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    n_par = sum(p.numel() for p in params)
    emit(dict(event="model", B=a.B, rank_head=a.rank_head, layers=a.layers, lora=a.lora, trainable=n_par, group_windows=gm.group_windows, world=world))
    mine = batches[rank::world]
    spl = dict(mode="B", rate=1.0, seed=29, ctx=8192, m_far=64)
    loader = iter(D.BatchLoader(corpus, units, mine[:steps], T, eos, splice=spl))
    from ilogs_research.finetune.kernels import WINDOW  # noqa: F401
    t0, tok_win, nll_win, n_win = time.time(), 0, 0.0, 0
    for step in range(steps):
        batch, real, pairs, kind = next(loader)
        ids, pos, doc, lab = (x.to(dev, non_blocking=True) for x in batch)
        with torch.no_grad():
            ht = t_hid(ids, pos, teacher.make_mask(doc.to(torch.int32), T, pos))
        h = gm(ids.view(-1), pos.view(-1), hb=ht.view(-1, ht.shape[-1]) if a.stale else None)
        loss, nll = Q.fused_kd(h, ht.view(-1, ht.shape[-1]), gm.head(), lab.view(-1), a.kd_alpha, Wt=teacher.embed)
        cnt = (lab >= 0).sum()
        loss.backward()
        tot = torch.stack([cnt.float(), nll.detach().float()])
        dist.all_reduce(tot)
        flat = torch.cat([p.grad.reshape(-1).float() if p.grad is not None else torch.zeros(p.numel(), device=dev) for p in params])
        dist.all_reduce(flat)
        flat /= tot[0]
        gn = flat.norm(); flat *= torch.clamp(1.0 / (gn + 1e-6), max=1.0)
        o = 0
        for p in params:
            p.grad = flat[o:o + p.numel()].view_as(p).to(p.dtype); o += p.numel()
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        tok_win += real; nll_win += tot[1].item(); n_win += tot[0].item()
        if (step + 1) % a.log_every == 0:
            dt = time.time() - t0
            emit(dict(event="train", step=step + 1, bits=nll_win / n_win / math.log(2), lr=sched.get_last_lr()[0], grad_norm=gn.item(),
                      tok_s_gpu=tok_win / dt, mem_gb=torch.cuda.max_memory_allocated() / 1e9))
            t0, tok_win, nll_win, n_win = time.time(), 0, 0.0, 0
        if (step + 1) % a.save_every == 0 or step + 1 == steps:
            if rank == 0:
                st = gm.state()
                if a.lora:
                    st.update({f"lora.{i}": p.detach().cpu() for i, p in enumerate(gm.body.lora_parameters())})
                if a.full_ft:
                    st.update({f"bodyft.{i}": p.detach().to(torch.bfloat16).cpu() for i, p in enumerate(gm.body.trainable_parameters())})
                torch.save(st, out / f"step{step + 1}.pt")
            dist.barrier()
    emit(dict(event="done", step=steps))
    dist.destroy_process_group()


# ------------------------------------------------------------------ eval (1 GPU)
def heldout_streams(tok):
    """heldout_agent / heldout_syslog as splice_damage.py builds them (GB parse m_far 64 m_near 192 at S = 8,192, marker B)."""
    from ilogs_research.finetune import heldout_eval as H
    from ilogs_research.finetune.prepare_zip import zip_tokens
    from ilogs_research.finetune.splice import MARKER
    from ilogs.archive.gb import parse
    sets = json.loads(H.SETS.read_text())["sets"]
    out = {}
    for name in ("heldout_agent", "heldout_syslog"):
        texts = [t for _, t in H.read_docs(sets[name]["docs"])]
        G = np.concatenate([np.asarray(zip_tokens(tok, t, 8192, 0, 0)[0], np.int64) for t in texts])
        keep, _ = parse(G.astype(np.int32), 8192, 64, 192)
        first = np.zeros(len(G), bool); first[1:] = keep[1:] & ~keep[:-1]
        res_ids, posk = G[keep], np.flatnonzero(keep)
        at = np.flatnonzero(first[posk])
        stream = np.insert(res_ids, at, MARKER)
        is_mk = np.zeros(len(stream), bool); is_mk[at + np.arange(len(at))] = True
        out[name] = (stream, is_mk, sum(len(t.encode("utf-8")) for t in texts))
    return out


def bench_streams(tok):
    """zbench_pairlogs / zbench_enwik8 of train.py (zip_units at S = 8,192: per-file dedup, no markers)."""
    from ilogs_research.finetune.train import BENCH
    out = {}
    for name in ("bench_pairlogs", "bench_enwik8"):
        segs, nb, cb, _ = D.zip_units(tok, [open(f, "rb").read() for f in BENCH[name]], S=8192)
        out["z" + name] = (segs, nb)
    return out


def seg_bits(fn, stream, S=8192):
    """bits per token of stream in S-token segments ([EOS] first); fn(ids, pos, seg) -> bits [n]."""
    bits = np.full(len(stream), np.nan)
    for s0 in range(0, len(stream), S):
        seg = np.asarray(stream[s0:s0 + S], np.int64)
        ids = np.concatenate([[151643], seg]); pos = np.arange(len(ids))
        bits[s0:s0 + len(seg)] = fn(ids, pos, seg)
    return bits


def nll_bits(h, W, y):
    out = []
    for c in range(0, len(y), 4096):
        lg = (h[c:c + 4096] @ W.t()).float()
        out.append(((torch.logsumexp(lg, -1) - lg.gather(1, y[c:c + 4096, None])[:, 0]) / math.log(2)).double())
    return torch.cat(out).cpu().numpy()


def evaluate(a):
    from ilogs_research.finetune import prepare as P
    dev = torch.device("cuda")
    run = Path(a.run)
    args = json.loads((run / "args.json").read_text())
    tok = P.tokenizer(str(BODY))
    Q.MAX_UNIT = 32769
    sets = heldout_streams(tok)
    segsets = bench_streams(tok) if a.bench else {}
    out_dir = RES / run.name
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = RES / "base_v18wd_long"
    base_dir.mkdir(parents=True, exist_ok=True)
    Q.set_qat(QAT_SPEC)

    def as_stream(name):
        if name in sets:
            return sets[name][0], sets[name][1], sets[name][2]
        segs, nb = segsets[name]
        return segs, None, nb

    # baseline bits (v18wd_long QAT forward, 8K segments): computed once per set
    base = {}
    names = list(sets) + list(segsets)
    for name in names:
        f = base_dir / f"{name}.npy"
        if not f.exists():
            bm = Q.load(BODY, 0, 0, dev, attn="fa4"); Q.embed_qat(bm, "m63")

            def fb(ids, pos, seg):
                T = -(-len(ids) // 128) * 128
                I = np.full(T, 151643); I[:len(ids)] = ids
                Pp = np.arange(T); dd = np.zeros(T, np.int32); dd[len(ids):] = 1
                It, Pt, Dt = (torch.from_numpy(x)[None].cuda() for x in (I, Pp, dd))
                with torch.no_grad():
                    hh = bm.hidden(It, Pt, bm.make_mask(Dt, T, Pt))[0, :len(seg)]
                    return nll_bits(hh, bm.embed, torch.from_numpy(seg).cuda())
            s, mk, nb = as_stream(name)
            b = seg_bits(fb, s) if mk is not None else np.concatenate([fb(np.concatenate([[151643], x.astype(np.int64)]), None, x.astype(np.int64)) for x in s])
            np.save(f, b)
            del bm; torch.cuda.empty_cache()
        base[name] = np.load(f)
    ft = args.get("full_ft", False)
    lp, gl, fh, sl, mt = (args.get(k, False) for k in ("local_prev", "group_logits", "full_head", "stale", "mtp"))
    gm = build(args["B"], args["rank_head"], args["layers"], args["lora"], dev, args.get("body", str(BODY)), ft, lp, gl, fh, sl, mt)
    B = args["B"]
    steps = [0] + sorted(int(p.stem[4:]) for p in run.glob("step*.pt"))  # 0: the untrained group model (build's init, seed 0)
    for st in steps:
        if all((out_dir / f"{n}_step{st}.json").exists() for n in names):
            continue
        if st == 0:
            torch.manual_seed(0)
            gm = build(args["B"], args["rank_head"], args["layers"], args["lora"], dev, args.get("body", str(BODY)), ft, lp, gl, fh, sl, mt)
            if args.get("init"):  # a stage-2 run starts from its stage-1 state
                gm.load_state_dict(torch.load(args["init"], map_location=dev), strict=False)
        sd = torch.load(run / f"step{st}.pt", map_location=dev) if st else {}
        gm.load_state_dict({k: v for k, v in sd.items() if not k.startswith(("lora.", "bodyft."))}, strict=False)
        if ft and st:
            for i, p in enumerate(gm.body.trainable_parameters()):
                p.data.copy_(sd[f"bodyft.{i}"])
        if args["lora"]:
            for i, p in enumerate(gm.body.lora_parameters()):
                p.data.copy_(sd[f"lora.{i}"])
        W = gm.head().detach()

        def fg(ids, pos, seg):
            with torch.no_grad():
                hb = None
                if sl:  # the body's token-level hidden over the segment (its own windows)
                    T = -(-len(ids) // 128) * 128
                    I = np.full(T, 151643); I[:len(ids)] = ids
                    dd = np.zeros(T, np.int32); dd[len(ids):] = 1
                    It, Pt, Dt = (torch.from_numpy(x)[None].cuda() for x in (I, np.arange(T), dd))
                    hb = gm.body.hidden(It, Pt, gm.body.make_mask(Dt, T, Pt))[0, :len(ids)]
                hh = gm(torch.from_numpy(ids).cuda(), torch.from_numpy(np.arange(len(ids))).cuda(), hb=hb)[:len(seg)]
                return nll_bits(hh, W, torch.from_numpy(seg).cuda())
        for name in names:
            t0 = time.time()
            s, mk, nb = as_stream(name)
            if mk is not None:
                g = seg_bits(fg, s); jj = np.arange(len(s)) % 8192 % B; ok = ~mk
            else:
                g = np.concatenate([fg(np.concatenate([[151643], x.astype(np.int64)]), None, x.astype(np.int64)) for x in s])
                jj = np.concatenate([np.arange(len(x)) % B for x in s]); ok = np.ones(len(g), bool)
            b0 = base[name]
            prof = {str(j): dict(tokens=int((ok & (jj == j)).sum()), bits_group=round(float(g[ok & (jj == j)].mean()), 4),
                                 bits_base=round(float(b0[ok & (jj == j)].mean()), 4)) for j in range(B)}
            r = dict(set=name, step=st, run=run.name, B=B, rank_head=args["rank_head"], tokens=int(ok.sum()),
                     bits_per_token_group=float(g[ok].mean()), bits_per_token_base=float(b0[ok].mean()),
                     bits_ratio=float(g[ok].sum() / b0[ok].sum()), bpb_group=float(g[ok].sum() / nb), bpb_base=float(b0[ok].sum() / nb),
                     by_j=prof, seconds=round(time.time() - t0, 1), time_et=now_et())
            (out_dir / f"{name}_step{st}.json").write_text(json.dumps(r, indent=1) + "\n")
            print(name, st, round(r["bits_ratio"], 4), round(r["bpb_base"], 5), round(r["bpb_group"], 5), flush=True)


def headrank(a):
    """v18wd_long with its final hidden projected onto the top-r right singular vectors of the tied embedding (h -> P P^T h,
    the init of the group head): the cost of a rank-r head alone, no grouping, on the held-out 8K streams."""
    from ilogs_research.finetune import prepare as P
    dev = torch.device("cuda")
    tok = P.tokenizer(str(BODY)); Q.MAX_UNIT = 32769
    sets = heldout_streams(tok)
    Q.set_qat(QAT_SPEC)
    bm = Q.load(BODY, 0, 0, dev, attn="fa4"); Q.embed_qat(bm, "m63")
    _, _, Vh = torch.linalg.svd(bm.embed.data.float()[:151669], full_matrices=False)
    out = {}
    for r in a.ranks:
        Pr, Sr = Vh[:r].t().contiguous(), Vh[:r].t().contiguous()
        if a.fitted:  # headfit's learned P, S
            fit = torch.load(RES / f"headfit_r{r}.pt", map_location=dev); Pr, Sr = fit["P"], fit["S"].t().contiguous()
        W = (bm.embed.float() @ Pr).to(torch.bfloat16)

        def fb(ids, pos, seg):
            T = -(-len(ids) // 128) * 128
            I = np.full(T, 151643); I[:len(ids)] = ids
            Pp = np.arange(T); dd = np.zeros(T, np.int32); dd[len(ids):] = 1
            It, Pt, Dt = (torch.from_numpy(x)[None].cuda() for x in (I, Pp, dd))
            with torch.no_grad():
                hh = bm.hidden(It, Pt, bm.make_mask(Dt, T, Pt))[0, :len(seg)]
                return nll_bits(Q.fake_quant((hh.float() @ Sr).to(torch.bfloat16), "int8"), W, torch.from_numpy(seg).cuda())
        for name, (s_, mk, nb) in sets.items():
            b = seg_bits(fb, s_)
            base = np.load(RES / "base_v18wd_long" / f"{name}.npy") if (RES / "base_v18wd_long" / f"{name}.npy").exists() else None
            out[f"{name}_r{r}"] = dict(bits_per_token=float(b[~mk].mean()), bits_ratio=float(b[~mk].sum() / base[~mk].sum()) if base is not None else None)
            print(name, r, out[f"{name}_r{r}"], flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / ("headrank_fitted.json" if a.fitted else "headrank_svd.json")).write_text(json.dumps(out, indent=1) + "\n")


def headfit(a):
    """Learned rank-r head on the frozen v18wd_long (1 GPU): logits = (E P)(S h), h the model's final hidden; P [1024, r],
    S [r, 1024] trained with the KD loss (0.5 onehot + 0.5 the model's own softmax) on the training rows. Measures the bits
    a rank-r vocab GEMM costs with no grouping, and gives the group head a data-fitted init (--head-init)."""
    dev = torch.device("cuda")
    torch.manual_seed(0)
    corpus, units, batches = load_cache()
    bm = Q.load(BODY, 0, 0, dev, attn="fa4"); Q.embed_qat(bm, "m63")
    for p in bm.parameters():
        p.requires_grad_(False)
    Q.set_qat(QAT_SPEC)
    hid = torch.compile(bm.hidden, dynamic=False)
    _, _, Vh = torch.linalg.svd(bm.embed.data.float()[:151669], full_matrices=False)
    r = a.rank_head
    P = nn.Parameter(Vh[:r].t().contiguous()); S = nn.Parameter(Vh[:r].clone())
    opt = torch.optim.AdamW([P, S], lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s_: min(1, (s_ + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s_ / a.steps)))))
    spl = dict(mode="B", rate=1.0, seed=29, ctx=8192, m_far=64)
    loader = iter(D.BatchLoader(corpus, units, batches[-a.steps:], 16512, 151643, splice=spl))
    log = []
    for step in range(a.steps):
        batch, real, pairs, kind = next(loader)
        ids, pos, doc, lab = (x.to(dev) for x in batch)
        with torch.no_grad():
            h = hid(ids, pos, bm.make_mask(doc.to(torch.int32), 16512, pos)).view(-1, 1024)
        hr = Q.fake_quant((h.float() @ S.t()).to(torch.bfloat16), "int8")
        W = (bm.embed.float() @ P).to(torch.bfloat16)
        loss, nll = Q.fused_kd(hr, h, W, lab.view(-1), 0.5, Wt=bm.embed)
        n = (lab >= 0).sum()
        (loss / n).backward()
        torch.nn.utils.clip_grad_norm_([P, S], 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if (step + 1) % 25 == 0:
            with torch.no_grad():
                ln = F.cross_entropy((h[lab.view(-1) >= 0] @ bm.embed.t()).float()[:8192], lab.view(-1)[lab.view(-1) >= 0][:8192])
            rec = dict(step=step + 1, bits=nll.item() / n.item() / math.log(2), full_head_bits_8k=ln.item() / math.log(2))
            log.append(rec); print(rec, flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    torch.save(dict(P=P.detach().cpu(), S=S.detach().cpu()), RES / f"headfit_r{r}.pt")
    (RES / f"headfit_r{r}.json").write_text(json.dumps(log, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "check", "eval", "headrank", "headfit"])
    ap.add_argument("--ranks", type=int, nargs="+", default=[128, 256, 512])
    ap.add_argument("--fitted", action="store_true", help="headrank: use headfit's learned P, S")
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--rank-head", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--lora", type=int, default=0)
    ap.add_argument("--body", default=str(BODY))
    ap.add_argument("--init", default=None, help="start from a saved group state (stage 2)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--run", default=None)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--lr-lora", type=float, default=3e-5)
    ap.add_argument("--full-ft", action="store_true", help="unfreeze the body (full fine-tune, fp32 master, as the heals)")
    ap.add_argument("--lr-body", type=float, default=1e-5)
    ap.add_argument("--mtp", action="store_true", help="with --stale --full-head: one full-width local layer from the body's last layer (MTP shape)")
    ap.add_argument("--lr-mtp", type=float, default=1e-4)
    ap.add_argument("--stale", action="store_true", help="pivot: token-level body (frozen), group state = its hidden at the group's first position")
    ap.add_argument("--full-head", action="store_true", help="head: local output up-projected to 1024 plus norm(o_g), then the tied E")
    ap.add_argument("--group-logits", action="store_true", help="head: full-rank logits of u_g once per group + a rank-r per-token correction")
    ap.add_argument("--local-prev", action="store_true", help="the local decoder also sees the previous group's B inputs (same unit)")
    ap.add_argument("--kd-alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--bench", action="store_true", help="eval: also zbench_pairlogs / zbench_enwik8")
    a = ap.parse_args()
    {"train": train, "check": check, "eval": evaluate, "headrank": headrank, "headfit": headfit}[a.cmd](a)


if __name__ == "__main__":
    main()
