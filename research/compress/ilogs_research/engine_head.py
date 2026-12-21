"""Learned draft head inside EngineCoder's speculative unzip CUDA graph (v9 work; report 01b Sec. 10).

The head of research/compress/ilogs_research/finetune/draft_head.py (inference semantics of research/compress/ilogs_research/finetune/draft_infer.Drafter, as research/compress/ilogs_research/gpu_head.py,
here with fixed shapes so that one CUDA graph holds trunk step, accept, memory update and the next drafts):
verified tokens x_0..x_n, trunk final-norm hidden h_0..h_{n-1}. A chain starts at p = n - 1 with s = W_in RMSNorm(h_p);
draft j adds the embedding of x_{p+j}, reads the memory entries g in [p - W, p - 1] (key from (h_g, x_{g+1}), value from
(h_g, x_{g+1}, x_{g+2}); ALiBi slopes per head), runs the MLP blocks and takes the argmax over the fast vocabulary plus an
escape row (escape stops the chain). W = the head's mem_window (a ring of W entries per slot), or W given.
Drafts only choose which rows a step verifies, so the head never changes the bytes; bf16 numerics only change the speed.

    head = EngineHead(head_pt, embed, slots + 1)        # slot `slots` is the engine coder's scratch slot
    head.reset(slot_index_tensor)                       # new segments (outside the graph)
    head.propose(slot, pos, D) -> drafts [R, D] int64   # inside the graph; pos = verified tokens after x_0 (n)
    head.update(slot, pos, ok, acc, h_rows, tok, forced)  # inside the graph, after accept
"""
import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

NH, DH = 8, 64
SLOPES = [0.0, 0.0, 0.0, 0.0, 2 ** -4, 2 ** -7, 2 ** -10, 2 ** -13]


def _rms(x, w, eps):
    return F.rms_norm(x, (x.shape[-1],), w, eps)


@triton.jit
def _mem_attn(Q, MK, MV, POS, SLOT, P, O, SL, scale, Wwin, sq_r, sm_s, sm_h, sm_w, sp_s, so_r,
              W: tl.constexpr, DH: tl.constexpr, BW: tl.constexpr):
    """One (row, head): softmax over the memory entries g of the row's slot with 0 <= g <= p - 1 and g >= p - Wwin of
    q.k * scale - slope * (p - g), times v; zeros when no entry is valid. Reads the ring in place (no gather)."""
    r = tl.program_id(0)
    hh = tl.program_id(1)
    slot = tl.load(SLOT + r).to(tl.int64)
    p = tl.load(P + r)
    slope = tl.load(SL + hh)
    d = tl.arange(0, DH)
    q = tl.load(Q + r * sq_r + hh * DH + d).to(tl.float32)
    m = tl.full([1], float("-inf"), tl.float32)
    l = tl.zeros([1], tl.float32)
    acc = tl.zeros([DH], tl.float32)
    for w0 in range(0, W, BW):
        w = w0 + tl.arange(0, BW)
        g = tl.load(POS + slot * sp_s + w)
        ok = (g >= 0) & (g <= p - 1) & (g >= p - Wwin)
        base = slot * sm_s + hh * sm_h + w[:, None] * sm_w + d[None, :]
        k = tl.load(MK + base, mask=ok[:, None], other=0.0).to(tl.float32)
        sc = tl.sum(k * q[None, :], 1) * scale - slope * (p - g).to(tl.float32)
        sc = tl.where(ok, sc, float("-inf"))
        mn = tl.maximum(m, tl.max(sc, 0))
        mn_safe = tl.where(mn == float("-inf"), 0.0, mn)
        al = tl.exp(m - mn_safe)
        e = tl.where(ok, tl.exp(sc - mn_safe), 0.0)
        v = tl.load(MV + base, mask=ok[:, None], other=0.0).to(tl.float32)
        l = l * al + tl.sum(e, 0)
        acc = acc * al + tl.sum(e[:, None] * v, 0)
        m = mn
    o = tl.where(l > 0, acc / tl.where(l > 0, l, 1.0), 0.0)
    tl.store(O + r * so_r + hh * DH + d, o.to(O.dtype.element_ty))


class EngineHead:
    def __init__(self, head_pt, embed, slots, W=None, dtype=torch.bfloat16):
        st = torch.load(head_pt, map_location="cpu", weights_only=False)
        a = st["args"]
        dev = embed.device
        self.dev, self.dt, self.S = dev, dtype, int(slots)
        self.W = int(W or a.get("mem_window") or 2048)  # as gpu_head (v6 simulation)
        self.nb, self.depth = int(a["blocks"]), int(a["depth"])
        self.layers = int(a.get("layers", 1))  # > 1: xl.{l}.* (draft_head.DraftHead): more memory reads + blocks per draft
        self.P = {k: v.to(dev, dtype) for k, v in st["head"].items()}
        self.eps = torch.finfo(torch.float32).eps
        self.E = embed.detach().to(dtype)
        self.keep = st["keep"].to(dev)
        self.K = len(self.keep)
        Wh = torch.cat([self.E[self.keep], st["esc"].to(dev, dtype)[None]])
        Kp = -(-(self.K + 1) // 64) * 64
        self.Wh = torch.cat([Wh, torch.zeros(Kp - self.K - 1, Wh.shape[1], device=dev, dtype=dtype)])
        self.Whb = torch.zeros(Kp, device=dev, dtype=dtype); self.Whb[self.K + 1:] = float("-inf")
        self.slopes = torch.tensor(SLOPES, device=dev, dtype=torch.float32)
        d = self.E.shape[1]
        S, W = self.S, self.W
        self.mk = torch.zeros(S, NH, W, DH, device=dev, dtype=dtype)
        self.mv = torch.zeros(S, NH, W, DH, device=dev, dtype=dtype)
        self.pos = torch.full((S, W), -1, device=dev, dtype=torch.int64)  # entry index g in each ring place (-1: empty)
        self.hlast = torch.zeros(S, d, device=dev, dtype=dtype)  # h_{n-1} of each slot

    def _lin(self, x, name):
        return F.linear(x, self.P[name + ".weight"], self.P.get(name + ".bias"))

    @torch.no_grad()
    def reset(self, slot):
        self.pos[slot] = -1

    @torch.no_grad()
    def update(self, slot, pos, ok, acc, h_rows, tok, forced):
        """After a verify step of R slots with E = D + 1 rows each: slot [R], pos [R] (= n before the step), ok [R] (slot
        decoded this step), acc [R] (accepted drafts), h_rows [R * E, d] (final-norm hidden of the step's rows; row j is
        h_{n + j}), tok [R] (x_n, the input of row 0), forced [R, E] (x_{n+1}, ..: drafts then the decoded token).
        New entries g = n - 1 .. n + acc - 1; then h_{n + acc} becomes the slot's h_last."""
        R, E = forced.shape
        P = self.P
        if getattr(self, "hfn", None) is not None:  # integer trunk: residual -> float final-norm hidden
            h_rows = self.hfn(h_rows)
        hv = h_rows.view(R, E, -1).to(self.dt)
        hprev = self.hlast[slot]  # h_{n-1}
        hh = torch.cat([hprev[:, None], hv[:, :E - 1]], 1)  # entry j' = -1 .. E - 2 uses h_{n + j'}
        x1 = torch.cat([tok[:, None], forced[:, :E - 1]], 1)  # x_{g+1}
        x2 = forced  # x_{g+2}
        jj = torch.arange(-1, E - 1, device=self.dev)
        valid = ok[:, None] & (((jj[None] == -1) & (pos[:, None] >= 1)) | ((jj[None] >= 0) & (jj[None] < acc[:, None])))
        g = pos[:, None].long() + jj[None]
        hm = _rms(hh.reshape(R * E, -1), P["nh.weight"], self.eps)
        e1 = _rms(self.E[x1.reshape(-1)], P["ne.weight"], self.eps)
        e2 = _rms(self.E[x2.reshape(-1)], P["ne.weight"], self.eps)
        k = F.linear(torch.cat([hm, e1], -1), P["mk.weight"]).view(R * E, NH, DH)
        v = F.linear(torch.cat([hm, e1, e2], -1), P["mv.weight"]).view(R * E, NH, DH)
        ws = torch.where(valid, slot[:, None], torch.full_like(slot[:, None], self.S - 1)).reshape(-1)  # invalid: scratch
        wr = (g.clamp(min=0) % self.W).reshape(-1)
        self.mk[ws, :, wr] = k
        self.mv[ws, :, wr] = v
        self.pos[ws, wr] = torch.where(valid, g, torch.full_like(g, -1)).reshape(-1)
        last = hv.gather(1, acc.clamp(max=E - 1)[:, None, None].expand(-1, 1, hv.shape[-1]))[:, 0]
        self.hlast[slot] = torch.where(ok[:, None], last, self.hlast[slot])
        self.pos[self.S - 1] = -1

    @torch.no_grad()
    def propose(self, slot, n, xlast, D):
        """Greedy drafts [R, D] for chains at p = n - 1 (n = verified tokens after x_0, xlast = x_n); rows with n == 0 or
        after an escape get arbitrary drafts (verification rejects them)."""
        P, R = self.P, slot.numel()
        n = n.long()
        p = n - 1
        s = self._lin(_rms(self.hlast[slot], P["nh.weight"], self.eps), "inp")
        x = xlast
        drafts = torch.zeros(R, D, device=self.dev, dtype=torch.int64)
        a = torch.empty(R, NH * DH, device=self.dev, dtype=self.dt)
        sl = slot.to(torch.int32)
        for j in range(D):
            s = s + F.linear(_rms(self.E[x], P["ne.weight"], self.eps), P["emb.weight"])
            q = F.linear(_rms(s, P["nq.weight"], self.eps), P["q.weight"]).contiguous()  # [R, NH * DH]
            _mem_attn[(R, NH)](q, self.mk, self.mv, self.pos, sl, p, a, self.slopes, 1.0 / math.sqrt(DH), self.W, q.stride(0),
                               self.mk.stride(0), self.mk.stride(1), self.mk.stride(2), self.pos.stride(0), a.stride(0),
                               W=self.W, DH=DH, BW=128, num_warps=4)
            s = s + F.linear(a, P["o.weight"])
            for b in range(self.nb):
                pre = f"blocks.{b}."
                u = _rms(s, P[pre + "0.weight"], self.eps)
                s = s + F.linear(F.silu(F.linear(u, P[pre + "1.weight"], P[pre + "1.bias"])), P[pre + "3.weight"], P[pre + "3.bias"])
            for li in range(self.layers - 1):
                x0 = f"xl.{li}."
                q = F.linear(_rms(s, P[x0 + "nq.weight"], self.eps), P[x0 + "q.weight"]).contiguous()
                _mem_attn[(R, NH)](q, self.mk, self.mv, self.pos, sl, p, a, self.slopes, 1.0 / math.sqrt(DH), self.W, q.stride(0),
                                   self.mk.stride(0), self.mk.stride(1), self.mk.stride(2), self.pos.stride(0), a.stride(0),
                                   W=self.W, DH=DH, BW=128, num_warps=4)
                s = s + F.linear(a, P[x0 + "o.weight"])
                for b in range(self.nb):
                    pre = f"{x0}blocks.{b}."
                    u = _rms(s, P[pre + "0.weight"], self.eps)
                    s = s + F.linear(F.silu(F.linear(u, P[pre + "1.weight"], P[pre + "1.bias"])), P[pre + "3.weight"], P[pre + "3.bias"])
            lg = F.linear(_rms(self._lin(s, "out"), P["no.weight"], self.eps), self.Wh, self.Whb)
            i = lg.argmax(-1)
            x = self.keep[i.clamp(max=self.K - 1)]
            drafts[:, j] = x
        return drafts
