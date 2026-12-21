"""gpu-head (v6 experiment): the learned draft head of research/compress/ilogs_research/finetune/draft_head.py, batched on the GPU for speculative unzip.

The head (report 02 Sec. 6.11; inference semantics of research/compress/ilogs_research/finetune/draft_infer.Drafter, which this matches row by row):
verified tokens x_0..x_n, trunk final-norm hidden states h_0..h_{n-1} (h_i predicted x_{i+1}). A chain starts at p = n - 1:
s = W_in RMSNorm(h_p); for j = 1..D: s += W_e RMSNorm(E[x_{p+j}]) (x_n first, then its own drafts), one attention read of
the memory (entries g <= p - 1: key from (h_g, x_{g+1}), value from (h_g, x_{g+1}, x_{g+2}); 4 of 8 heads with an ALiBi
bias -slope * (p - g)), 2 MLP blocks, and greedy argmax over the 32,768 fast tokens plus an escape row (escape: the chain
stops, the rest of the row is padded).

Drafts only decide how many positions one forward verifies: unzip accepts a draft only if decoding gives it, so the head
never changes the decoded bytes, and its numerics (bf16 here) only change the speed.

State is kept per vLLM request slot (at most max_num_seqs), so memory is slots x W x 2 KB (bf16 keys and values); the
memory is a ring of the last W entries (W = 2048 costs the best hybrid under 0.5% tokens per round in the offline
simulation of the v6 plan, data/agent_logs/results/spec/lm001).

GpuHead(head_pt, embed, slots, W)
  .reset(slot_idx)                      new stream in these slots (empty memory, n = 0)
  .add(slot, g, h_g, x1, x2)            memory entries g (x1 = x_{g+1}, x2 = x_{g+2}), one per element
  .set_last(slot, h, x, n)              h = h_{n-1}, x = x_n, n verified tokens after x_0
  .propose(slot, D) -> (drafts [R, D] int64, n_ok [R] int64, conf [R, D])  slot < 0 or n == 0: n_ok = 0
"""
import math

import torch
import torch.nn.functional as F

NH, DH = 8, 64
SLOPES = [0.0, 0.0, 0.0, 0.0, 2 ** -4, 2 ** -7, 2 ** -10, 2 ** -13]


def _rms(x, w, eps):
    return F.rms_norm(x, (x.shape[-1],), w, eps)


class GpuHead:
    def __init__(self, head_pt, embed, slots, W=2048, dtype=torch.bfloat16):
        st = torch.load(head_pt, map_location="cpu", weights_only=False)
        dev = embed.device
        self.dev, self.dt, self.W, self.S = dev, dtype, int(W), int(slots)
        P = {k: v.to(dev, dtype) for k, v in st["head"].items()}
        self.P = P
        self.eps = torch.finfo(torch.float32).eps  # nn.RMSNorm(eps=None) uses the input dtype's eps; draft_infer runs fp32
        self.E = embed.detach().to(dtype)
        self.keep = st["keep"].to(dev)
        self.K = len(self.keep)
        Wh = torch.cat([self.E[self.keep], st["esc"].to(dev, dtype)[None]])  # [K + 1, d]
        Kp = -(-(self.K + 1) // 64) * 64  # padded to a multiple of 64: 32,769 rows take a slow fallback GEMM (profile)
        self.Wh = torch.cat([Wh, torch.zeros(Kp - self.K - 1, Wh.shape[1], device=dev, dtype=dtype)])
        self.Whb = torch.zeros(Kp, device=dev, dtype=dtype); self.Whb[self.K + 1:] = float("-inf")
        self.slopes = torch.tensor(SLOPES, device=dev, dtype=torch.float32)
        d = self.E.shape[1]
        S, W = self.S, self.W
        self.mk = torch.zeros(S, NH, W, DH, device=dev, dtype=dtype)  # head-major, so the reads need no copies
        self.mv = torch.zeros(S, NH, W, DH, device=dev, dtype=dtype)
        self.pos = torch.full((S, W), -1, device=dev, dtype=torch.int64)  # entry index g of each ring slot (-1: empty)
        self.hlast = torch.zeros(S, d, device=dev, dtype=dtype)
        self.xlast = torch.zeros(S, device=dev, dtype=torch.int64)
        self.n = torch.zeros(S, device=dev, dtype=torch.int64)
        self.graphs = {}  # (padded R, D) -> (CUDA graph, static slot input, outputs)
        self.use_graphs = True

    def _lin(self, x, name, bias=True):
        b = self.P.get(name + ".bias") if bias else None
        return F.linear(x, self.P[name + ".weight"], b)

    @torch.no_grad()
    def reset(self, slot):
        slot = torch.as_tensor(slot, device=self.dev, dtype=torch.int64)
        self.pos[slot] = -1; self.n[slot] = 0

    @torch.no_grad()
    def add(self, slot, g, h, x1, x2):
        if slot.numel() == 0:
            return
        P = self.P
        hm = _rms(h.to(self.dt), P["nh.weight"], self.eps)
        e1 = _rms(self.E[x1], P["ne.weight"], self.eps)
        e2 = _rms(self.E[x2], P["ne.weight"], self.eps)
        k = F.linear(torch.cat([hm, e1], -1), P["mk.weight"]).view(-1, NH, DH)
        v = F.linear(torch.cat([hm, e1, e2], -1), P["mv.weight"]).view(-1, NH, DH)
        r = g % self.W
        self.mk[slot, :, r] = k; self.mv[slot, :, r] = v; self.pos[slot, r] = g

    @torch.no_grad()
    def set_last(self, slot, h, x, n):
        if slot.numel() == 0:
            return
        self.hlast[slot] = h.to(self.dt); self.xlast[slot] = x; self.n[slot] = n

    @torch.no_grad()
    def propose(self, slot, D=8):
        """Replays a CUDA graph captured per (R rounded up to a power of 2, D); slot < 0 rows are padding."""
        R = slot.numel()
        if not self.use_graphs or R == 0:
            return self._propose(slot, D)
        Rb = max(8, 1 << (R - 1).bit_length())
        key = (Rb, D)
        if key not in self.graphs:
            st = torch.full((Rb,), -1, device=self.dev, dtype=torch.int64)
            s0 = torch.cuda.Stream()
            s0.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s0):
                for _ in range(2):
                    self._propose(st, D)
            torch.cuda.current_stream().wait_stream(s0)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                out = self._propose(st, D)
            self.graphs[key] = (gr, st, out)
        gr, st, out = self.graphs[key]
        st.fill_(-1); st[:R].copy_(slot)
        gr.replay()
        return out[0][:R].clone(), out[1][:R].clone(), out[2][:R].clone()

    @torch.no_grad()
    def _propose(self, slot, D=8):
        P, R = self.P, slot.numel()
        drafts = torch.zeros(R, D, device=self.dev, dtype=torch.int64)
        conf = torch.zeros(R, D, device=self.dev, dtype=torch.float32)
        if R == 0:
            return drafts, torch.zeros(0, device=self.dev, dtype=torch.int64), conf
        sc = slot.clamp(min=0)
        n = torch.where(slot >= 0, self.n[sc], torch.zeros_like(sc))
        live = n > 0
        p = n - 1
        mk, mv, pos = self.mk.index_select(0, sc), self.mv.index_select(0, sc), self.pos[sc]  # [R, NH, W, DH], [R, W]
        valid = (pos >= 0) & (pos <= (p - 1)[:, None])
        dist = (p[:, None] - pos).clamp(min=0).float()  # [R, W]
        bias = -self.slopes[None, :, None] * dist[:, None, :]  # [R, NH, W]
        bias = bias.masked_fill(~valid[:, None, :], float("-inf"))
        anyv = valid.any(1)
        s = self._lin(_rms(self.hlast[sc], P["nh.weight"], self.eps), "inp")
        x = self.xlast[sc]
        going = live.clone()
        nok = torch.zeros(R, device=self.dev, dtype=torch.int64)
        kT = mk.transpose(-1, -2)  # [R, NH, DH, W], a strided view (batched GEMM, no copy)
        for j in range(D):
            s = s + F.linear(_rms(self.E[x], P["ne.weight"], self.eps), P["emb.weight"])
            q = F.linear(_rms(s, P["nq.weight"], self.eps), P["q.weight"]).view(R, NH, 1, DH)
            att = (torch.matmul(q, kT)[:, :, 0].float() / math.sqrt(DH) + bias)  # [R, NH, W]
            a = torch.softmax(att, -1).nan_to_num(0.0).to(self.dt)
            a = torch.matmul(a[:, :, None], mv)[:, :, 0].reshape(R, NH * DH)
            s = s + torch.where(anyv[:, None], F.linear(a, P["o.weight"]), torch.zeros_like(s))
            for b in range(2):
                pre = f"blocks.{b}."
                u = _rms(s, P[pre + "0.weight"], self.eps)
                u = F.linear(F.silu(F.linear(u, P[pre + "1.weight"], P[pre + "1.bias"])), P[pre + "3.weight"], P[pre + "3.bias"])
                s = s + u
            lg = F.linear(_rms(F.linear(s, P["out.weight"], P["out.bias"]), P["no.weight"], self.eps), self.Wh, self.Whb)
            mx, i = lg.max(-1)
            c = torch.exp(mx.float() - torch.logsumexp(lg, -1).float())
            going = going & (i != self.K)
            x = self.keep[i.clamp(max=self.K - 1)]
            drafts[:, j] = x
            conf[:, j] = torch.where(going, c, torch.zeros_like(c))
            nok += going.long()
        return drafts, nok, conf
